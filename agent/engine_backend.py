"""P一下 双模引擎后端（实时 Bridge + 无头 Headless）与会话快照管理。"""
from __future__ import annotations

import base64
import csv
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import secrets
import shutil
import struct
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import zipfile

from .turn_control import WriteScope, write_scope
from .bridge import BridgeClient, BridgeError, discover_live_bridge
from .config import REPO_ROOT, TOOLS_DIR, agent_home, find_photocraft_cli, resolve_user_path

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from batch_export import SRGB, component, resized, source_revision  # noqa: E402
from editor import Editor, staged_runner  # noqa: E402


COVERAGE_CSV = REPO_ROOT / 'docs' / 'photoshop-coverage.csv'
ACTIONS_JSON = REPO_ROOT / 'app' / 'profile' / 'actions.json'
BATCH_RECIPE_JSON = REPO_ROOT / 'tools' / 'batch_recipe.json'


class CanvasChanged(RuntimeError):
    """目标画布或版本不再匹配，不能重试当前批次。"""


def check_write() -> None:
    scope = write_scope.get()
    if scope:
        scope.check()


def checkpoint_write() -> None:
    """在提交锁外等待暂停，唤醒后重新核对停止信号和目标。"""
    scope = write_scope.get()
    if scope and scope.control and not scope.control.checkpoint():
        raise InterruptedError('已停止，未发布本次结果。')
    check_write()


@contextmanager
def staged_cli():
    """仅用于可丢弃的临时文件，禁止在实时画布命令或持有提交锁时等待。"""
    scope = write_scope.get()
    if not scope or not scope.control:
        yield
        return
    token = staged_runner.set(scope.control.run_cli)
    try:
        yield
    finally:
        staged_runner.reset(token)


def canvas_identity(info: dict[str, Any]) -> tuple[str, int | None, Any]:
    return str(info.get('document') or ''), info.get('tab_index'), info.get('document_id')


@dataclass
class SnapshotRecord:
    snapshot_id: str
    created_at: str
    label: str
    mode: str  # 'bridge' or 'headless'
    source_path: str
    backup_path: str | None = None
    history_steps: int = 1
    engine_snapshot_id: Any = None
    owner: str | None = None
    canvas: tuple[str, int | None, Any] | None = None
    before_revision: Any = None
    after_revision: Any = None
    partial: bool = False


def compact_layer_tree(layers: list[dict[str, Any]], max_depth: int = 8) -> list[dict[str, Any]]:
    """将 PhotoCraft 原始图层树压缩为高信息密度、省 Token 的结构化摘要。"""
    def _walk(items: list[dict[str, Any]], depth: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for layer in items:
            node: dict[str, Any] = {
                'id': layer.get('id'),
                'name': layer.get('name', ''),
                'kind': layer.get('kind', ''),
                'visible': bool(layer.get('visible', True)),
            }
            if layer.get('selected'):
                node['selected'] = True
            if layer.get('opacity') is not None and layer.get('opacity') != 1.0:
                node['opacity'] = round(float(layer['opacity']), 3)
            blend = layer.get('blend')
            if blend and blend != 'Normal':
                node['blend'] = blend
            if layer.get('clipped'):
                node['clipped'] = True
            if layer.get('hasMask'):
                node['hasMask'] = True
            if layer.get('artboard'):
                node['artboard'] = layer['artboard']
            if layer.get('bounds'):
                node['bounds'] = layer['bounds']
            if layer.get('text'):
                text_info = layer['text']
                node['text'] = {
                    'content': text_info.get('text', ''),
                    'fonts': sorted({
                        run.get('style', {}).get('font_family', '')
                        for run in text_info.get('runs', [])
                        if run.get('style', {}).get('font_family')
                    }),
                }
            if layer.get('adjustment'):
                adj = layer['adjustment']
                node['adjustment'] = {
                    'kind': adj.get('kind') or adj.get('type'),
                    'params': adj.get('params'),
                }
            if layer.get('smartSource'):
                node['smartSource'] = layer['smartSource']
            children = layer.get('children') or []
            if children and depth < max_depth:
                node['children'] = _walk(children, depth + 1)
            elif children:
                node['children_count'] = len(children)
            out.append(node)
        return out

    return _walk(layers, 0)


def summarize_document_info(raw_info: dict[str, Any], document_path: str | None = None) -> dict[str, Any]:
    """统一标准化 Bridge 和 Headless 返回的文档摘要。"""
    layers = raw_info.get('layers', [])
    sel_bounds = raw_info.get('selectionBounds') or raw_info.get('selection')
    summary: dict[str, Any] = {
        'document': document_path or raw_info.get('name') or raw_info.get('path') or '(当前画布)',
        'width': raw_info.get('width'),
        'height': raw_info.get('height'),
        'depth': raw_info.get('depth'),
        'mode': raw_info.get('mode'),
        'selected_layers': raw_info.get('selectedLayers', []),
        'has_selection': bool(sel_bounds or raw_info.get('hasSelection')),
        'selection': sel_bounds,
        'selection_bounds': sel_bounds,
        'warnings': raw_info.get('warnings', []),
        'layers': compact_layer_tree(layers),
    }
    if document_path and Path(document_path).suffix.lower() == '.pcraft' and Path(document_path).is_file():
        try:
            with zipfile.ZipFile(document_path) as archive:
                manifest = json.loads(archive.read('manifest.json'))
            slots = _extract_template_slot_names(manifest.get('document', {}).get('layers', []))
            if slots:
                summary['template_slots'] = slots
        except Exception:
            pass
    return summary


def _extract_template_slot_names(layers: list[dict[str, Any]]) -> list[str]:
    found: list[str] = []

    def _visit(items: list[dict[str, Any]]) -> None:
        for item in items:
            name = str(item.get('name', ''))
            if name.startswith('{{') and name.endswith('}}') and len(name) > 4:
                if name not in found:
                    found.append(name)
            content = item.get('content') or {}
            _visit(content.get('children', []))

    _visit(layers)
    return found


def _png_dimensions(raw_png: bytes) -> tuple[int | None, int | None]:
    if len(raw_png) >= 24 and raw_png[:8] == b'\x89PNG\r\n\x1a\n' and raw_png[12:16] == b'IHDR':
        w, h = struct.unpack('>II', raw_png[16:24])
        return int(w), int(h)
    return None, None


class EngineBackend:
    """统一封装 Bridge 实时桌面模式与 Headless 无头模式。"""

    def __init__(
        self,
        cli_binary: Path | None = None,
        bridge: BridgeClient | None = None,
        bridge_meta: dict[str, Any] | None = None,
        snapshot_dir: Path | None = None,
    ):
        self._cli_binary = cli_binary or find_photocraft_cli()
        self._editor: Editor | None = None
        self._bridge = bridge
        self._bridge_meta = bridge_meta or {}
        self._lock = threading.Lock()
        self._snapshot_dir = snapshot_dir or (agent_home() / 'snapshots')
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._snapshots: list[SnapshotRecord] = []
        self._commit_lock = threading.RLock()
        self._command_cache: list[dict[str, Any]] | None = None
        self._coverage_cache: list[dict[str, str]] | None = None
        self._live_doc_aliases: dict[str, str] = {}
        self._live_bound_paths: set[str] = set()
        self._last_app_save_revision: Any = None

    def refresh_bridge(self) -> bool:
        with self._lock:
            if self._bridge is not None and self._bridge.ping():
                return True
            self._bridge = None
            self._bridge_meta = {}
            found = discover_live_bridge()
            if found:
                self._bridge, self._bridge_meta = found
                return True
            return False

    @property
    def is_bridge(self) -> bool:
        if self._bridge is not None and self._bridge.ping():
            return True
        return self.refresh_bridge()

    @property
    def editor(self) -> Editor:
        if self._editor is None:
            if self._cli_binary is None:
                self._cli_binary = find_photocraft_cli()
            if self._cli_binary is None or not self._cli_binary.is_file():
                raise RuntimeError(
                    '未找到 PhotoCraft 0.23.1 CLI。请先运行 app/P一下.command 安装运行时，或设置 LAYERLIGHT_CLI。'
                )
            self._editor = Editor(self._cli_binary)
        return self._editor

    def _bridge_active_doc(self) -> dict[str, Any] | None:
        if self._bridge is None:
            return None
        try:
            if self._bridge.kind == 'desktop':
                ui_state = self._bridge.call('ui.inspect', {})
                if isinstance(ui_state, dict):
                    doc = ui_state.get('document')
                    return doc if isinstance(doc, dict) else None
            else:
                doc = self._bridge.call('doc.inspect', {})
                return doc if isinstance(doc, dict) else None
        except Exception:
            return None
        return None

    def _should_use_bridge(self, document_path: str | None, output_path: str | None = None) -> bool:
        """判断本次操作是否应直连 P一下 实时画布（含模型传入与当前打开画布相同路径的场景）。"""
        if output_path:
            return False
        if not self.is_bridge or self._bridge is None:
            return False
        if document_path is None:
            return True
        active_doc = self._bridge_active_doc()
        if not active_doc:
            return False
        req_text = str(document_path).strip()
        active_path = str(active_doc.get('path') or '').strip()
        active_name = str(active_doc.get('name') or '').strip()
        if active_path:
            if req_text == active_path:
                return True
            try:
                if resolve_user_path(req_text, must_exist=False) == Path(active_path).expanduser().resolve():
                    return True
            except Exception:
                pass
        # 只有裸文件名可匹配窗口标题。显式目录不同的同名文件必须保持独立。
        if active_name and req_text == active_name and Path(req_text).name == req_text:
            return not active_path or Path(active_path).name == req_text
        return False

    def status(self) -> dict[str, Any]:
        bridge_live = self.is_bridge
        if self._cli_binary is None or not self._cli_binary.is_file():
            self._cli_binary = find_photocraft_cli()
        cli_ok = bool(self._cli_binary and self._cli_binary.is_file())
        info: dict[str, Any] = {
            'mode': 'bridge' if bridge_live else 'headless',
            'engine_ready': bool(bridge_live or cli_ok),
            'bridge': {**self._bridge_meta, 'kind': self._bridge.kind} if (bridge_live and self._bridge) else None,
            'cli_path': str(self._cli_binary) if self._cli_binary else None,
            'cli_available': cli_ok,
            'snapshots_count': len(self._snapshots),
        }
        if cli_ok:
            try:
                info['engine_version'] = self.editor.version
            except Exception as err:
                info['cli_error'] = str(err)
                info['cli_available'] = False
                info['engine_ready'] = bridge_live
        if bridge_live and self._bridge is not None:
            try:
                if self._bridge.kind == 'desktop':
                    ui_state = self._bridge.call('ui.inspect', {})
                    if isinstance(ui_state, dict):
                        sess = ui_state.get('session')
                        if isinstance(sess, dict):
                            info['open_documents'] = sess.get('documents', [])
                else:
                    info['open_documents'] = self._bridge.call('session.list', {})
            except Exception as err:
                info['bridge_warning'] = str(err)
        return info

    # ------------------------------------------------------------------
    # 文档感知与预览渲染
    # ------------------------------------------------------------------
    def inspect(self, document_path: str | None = None) -> dict[str, Any]:
        if self._should_use_bridge(document_path) and self._bridge is not None:
            index = None
            if self._bridge.kind == 'desktop':
                ui_state = self._bridge.call('ui.inspect', {})
                raw = ui_state.get('document') if isinstance(ui_state, dict) else None
                if not isinstance(raw, dict):
                    raise ValueError('当前 P一下 窗口尚未打开任何设计稿，请先打开一份 .psd / .pcraft 或图片。')
                active = ui_state.get('session') or {}
                index = active.get('active')
                documents = active.get('documents') or []
                tab = next((d for d in documents if index is not None and d.get('index') == index), {})
                raw = {**tab, **raw}
                if 'layers' not in raw and isinstance(ui_state.get('layers'), list):
                    raw['layers'] = ui_state['layers']
            else:
                raw = self._bridge.call('doc.inspect', {})
            raw_doc_label = raw.get('path') or raw.get('name') or document_path
            doc_label = self._canonical_live_document(raw_doc_label)
            summary = summarize_document_info(raw, doc_label)
            doc_id = raw.get('documentId', raw.get('id'))
            if doc_id is not None:
                summary['document_id'] = doc_id
            if raw.get('revision') is not None:
                summary['revision'] = raw['revision']
            if index is not None:
                summary['tab_index'] = index
            return summary
        if not document_path:
            raise ValueError('当前未连接到运行中的 P一下 桌面画布，请提供 document_path（.pcraft / .psd / 图片路径）。')
        path = resolve_user_path(document_path, must_exist=True)
        raw = self.editor.info(path)
        return summarize_document_info(raw, str(path))

    def _canonical_live_document(self, raw_doc: str | None) -> str | None:
        if not raw_doc:
            return raw_doc
        key = str(raw_doc)
        if key in self._live_doc_aliases:
            return self._live_doc_aliases[key]
        base = Path(key).name
        if base in self._live_doc_aliases:
            return self._live_doc_aliases[base]
        return key

    def cleanup_live_copy(self, path: Path | None) -> None:
        """仅在临时同步文件未被 Desktop app.save 绑定为当前打开文档路径时清理它。"""
        if path is None:
            return
        if str(path) in self._live_bound_paths:
            return
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def bridge_workspace_dir(self) -> Path | None:
        raw = self._bridge_meta.get('workspace_dir') if isinstance(self._bridge_meta, dict) else None
        if isinstance(raw, str) and raw.strip():
            p = Path(raw).expanduser()
            p.mkdir(parents=True, exist_ok=True)
            now = time.time()
            last_clean = getattr(self, '_last_ws_cleanup', 0.0)
            if now - last_clean > 300.0:
                self._last_ws_cleanup = now
                for pattern in ('live-sync-*', 'genfill-*', '_place-*'):
                    for stale in p.glob(pattern):
                        if str(stale) in self._live_bound_paths:
                            continue
                        try:
                            if stale.is_file() and (now - stale.stat().st_mtime) > 600.0:
                                stale.unlink(missing_ok=True)
                        except OSError:
                            pass
            return p
        return None

    def export_live_canvas_copy(self, suffix: str = '.pcraft') -> Path | None:
        """从实时桌面画布无损导出当前状态副本（含未保存修改）到受限沙盒 workspace 目录。"""
        if not self.is_bridge or self._bridge is None or self._bridge.kind != 'desktop':
            return None
        ws = self.bridge_workspace_dir()
        if ws is None:
            return None
        stamp = f'{int(time.time() * 1000)}-{threading.get_ident()}'
        out = ws / f'live-sync-{stamp}{suffix}'
        # 1. 优先尝试不改写当前文档路径/标题的 `file.saveACopy`
        self._last_app_save_revision = None
        try:
            self._bridge.call('engine.execute', {
                'command': 'file.saveACopy',
                'params': {
                    'path': str(out),
                    'layers': suffix.lower() != '.png',
                    'overwrite': True,
                },
            })
            if out.is_file() and out.stat().st_size > 0:
                return out
        except Exception:
            out.unlink(missing_ok=True)
        # 2. 若桌面沙盒策略禁用 `file.saveACopy`，回退 `app.save`，并记录可能被改写的文档路径别名，
        #    防止 canvas_identity 误判为「画布已切换」阻断后续写入。
        before_doc_label: str | None = None
        try:
            before_info = self.inspect(None)
            before_doc_label = str(before_info.get('document') or '') or None
        except Exception:
            before_doc_label = None
        try:
            self._bridge.call('app.save', {'path': str(out), 'wait': True})
            if out.is_file() and out.stat().st_size > 0:
                try:
                    after_raw = self._bridge_active_doc() or {}
                    if after_raw.get('revision') is not None:
                        self._last_app_save_revision = after_raw.get('revision')
                    if before_doc_label:
                        after_path = str(after_raw.get('path') or '').strip()
                        after_name = str(after_raw.get('name') or '').strip()
                        if after_path == str(out) or after_name == out.name:
                            self._live_doc_aliases[str(out)] = before_doc_label
                            self._live_doc_aliases[out.name] = before_doc_label
                            self._live_bound_paths.add(str(out))
                except Exception:
                    pass
                return out
        except Exception:
            out.unlink(missing_ok=True)
        return None

    def materialize_document_path(self, document_path: str | None = None) -> tuple[Path, bool]:
        """为需要磁盘文件的工具（批量出图/字体检查/断链检查）提供最新文档路径；若实时画布有未保存改动则自动导出临时同步副本。"""
        if self._should_use_bridge(document_path) and self._bridge is not None and self._bridge.kind == 'desktop':
            live_meta: dict[str, Any] = {}
            try:
                ui_state = self._bridge.call('ui.inspect', {})
                if isinstance(ui_state, dict):
                    sess = ui_state.get('session') or {}
                    docs = sess.get('documents') or []
                    active_idx = sess.get('active')
                    if isinstance(active_idx, int) and 0 <= active_idx < len(docs):
                        live_meta = docs[active_idx]
            except Exception:
                live_meta = {}
            is_dirty = bool(live_meta.get('dirty'))
            live_path = str(live_meta.get('path') or '').strip()
            if not is_dirty and live_path and Path(live_path).expanduser().is_file():
                return Path(live_path).expanduser().resolve(), False
            if is_dirty or not live_path:
                exported = self.export_live_canvas_copy('.pcraft')
                if exported is not None:
                    return exported, True
            if live_path and Path(live_path).expanduser().is_file():
                return Path(live_path).expanduser().resolve(), False
        if not document_path:
            raise ValueError('当前未连接到运行中的 P一下 桌面画布或画布尚未保存，请提供 document_path。')
        return resolve_user_path(document_path, must_exist=True), False

    def active_selection_bounds(self, document_path: str | None = None) -> list[int] | None:
        try:
            info = self.inspect(document_path)
            bounds = info.get('selection_bounds') or info.get('selection')
            if isinstance(bounds, list) and len(bounds) == 4:
                return [int(v) for v in bounds]
        except Exception:
            pass
        return None

    def render_preview_png(
        self,
        document_path: str | None = None,
        max_side: int = 1024,
        region: tuple[int, int, int, int] | None = None,
    ) -> dict[str, Any]:
        """渲染纯净画布有界尺寸 PNG（无菜单/面板干扰，确保 VLM 像素坐标精准）。"""
        max_side = max(128, min(2048, int(max_side)))
        if self._should_use_bridge(document_path) and self._bridge is not None:
            if self._bridge.kind == 'desktop':
                # 优先检查当前文档是否干净且已落盘：干净文档直接从磁盘渲染，完全避免调用 app.save 改写文档名或触发版本变更
                try:
                    ui_state = self._bridge.call('ui.inspect', {})
                    if isinstance(ui_state, dict):
                        sess = ui_state.get('session') or {}
                        docs = sess.get('documents') or []
                        active_idx = sess.get('active')
                        tab_meta = docs[active_idx] if (isinstance(active_idx, int) and 0 <= active_idx < len(docs)) else {}
                        doc_meta = ui_state.get('document') if isinstance(ui_state.get('document'), dict) else {}
                        is_dirty = bool(tab_meta.get('dirty', doc_meta.get('dirty', True)))
                        saved_path = str(tab_meta.get('path') or doc_meta.get('path') or '').strip()
                        if not is_dirty and saved_path and Path(saved_path).expanduser().is_file():
                            return self._render_from_disk_file(
                                Path(saved_path).expanduser(),
                                max_side=max_side,
                                region=region,
                                mode_name='bridge_disk_clean',
                            )
                except Exception:
                    pass
                # 脏文档或未保存画布走受限沙盒副本导出（先 file.saveACopy，再带别名保护的 app.save）
                live_png = self.export_live_canvas_copy('.png')
                if live_png is not None:
                    try:
                        return self._render_from_disk_file(live_png, max_side=max_side, region=region, mode_name='bridge_canvas')
                    finally:
                        self.cleanup_live_copy(live_png)
                if region is None:
                    active_doc = self._bridge_active_doc() or {}
                    saved_path = str(active_doc.get('path') or '').strip()
                    if saved_path and Path(saved_path).expanduser().is_file():
                        try:
                            return self._render_from_disk_file(Path(saved_path).expanduser(), max_side=max_side, region=None, mode_name='bridge_disk_clean')
                        except Exception:
                            pass
            if region is None:
                methods = (
                    (('ui.screenshot', {'focus': False}, 'bridge_screenshot'),)
                    if self._bridge.kind == 'desktop'
                    else (('doc.render', {'maxSide': max_side}, 'bridge'), ('ui.screenshot', {'focus': False}, 'bridge_screenshot'))
                )
                last_err: Exception | str = '未返回图像数据'
                for method_name, params, mode_name in methods:
                    try:
                        res = self._bridge.call(method_name, params)
                    except BridgeError as err:
                        last_err = err
                        continue
                    if isinstance(res, dict):
                        b64 = res.get('base64') or res.get('pngBase64') or res.get('data')
                        if isinstance(b64, str) and b64:
                            raw_png = base64.b64decode(b64)
                            w, h = _png_dimensions(raw_png)
                            return {
                                'mode': mode_name,
                                'width': res.get('width') or w,
                                'height': res.get('height') or h,
                                'bytes': len(raw_png),
                                'png_base64': b64,
                                'includes_ui_chrome': mode_name == 'bridge_screenshot',
                            }
                raise RuntimeError(f'无法从实时画布渲染预览图：{last_err}')

        if not document_path:
            raise ValueError('请提供要渲染预览的 document_path，或先启动 P一下 桌面版。')
        source = resolve_user_path(document_path, must_exist=True)
        return self._render_from_disk_file(source, max_side=max_side, region=region, mode_name='headless')

    def _render_from_disk_file(
        self,
        source: Path,
        *,
        max_side: int,
        region: tuple[int, int, int, int] | None,
        mode_name: str,
    ) -> dict[str, Any]:
        # 若本身已是纯净 PNG 且无需裁剪/缩放，直接读取以节省一次 CLI 启动开销
        if source.suffix.lower() == '.png' and region is None:
            raw_direct = source.read_bytes()
            dw, dh = _png_dimensions(raw_direct)
            if dw and dh and max(dw, dh) <= max_side:
                return {
                    'mode': mode_name,
                    'source': str(source),
                    'source_size': [dw, dh],
                    'width': dw,
                    'height': dh,
                    'bytes': len(raw_direct),
                    'png_base64': base64.b64encode(raw_direct).decode('ascii'),
                    'includes_ui_chrome': False,
                }
        info = self.editor.info(source)
        src_w, src_h = int(info['width']), int(info['height'])
        steps: list[tuple[str, dict[str, Any]]] = []
        target_w, target_h = src_w, src_h
        if region is not None:
            rx, ry, rw, rh = region
            steps.append(('image.crop', {'x': rx, 'y': ry, 'width': rw, 'height': rh}))
            target_w, target_h = rw, rh
        if max(target_w, target_h) > max_side:
            scale = max_side / float(max(target_w, target_h))
            out_w = max(1, round(target_w * scale))
            out_h = max(1, round(target_h * scale))
            steps.extend(resized(target_w, target_h, out_w, out_h, 'contain'))
            target_w, target_h = out_w, out_h
        steps.append(SRGB)

        with tempfile.TemporaryDirectory(prefix='pyixia-preview-') as tmp:
            out_png = Path(tmp) / 'preview.png'
            self.editor.edit(source, steps, out_png, options=['--metadata', 'none'])
            raw_png = out_png.read_bytes()
        return {
            'mode': mode_name,
            'source': str(source),
            'source_size': [src_w, src_h],
            'width': target_w,
            'height': target_h,
            'bytes': len(raw_png),
            'png_base64': base64.b64encode(raw_png).decode('ascii'),
            'includes_ui_chrome': False,
        }

    # ------------------------------------------------------------------
    # 命令执行与安全快照
    # ------------------------------------------------------------------
    def create_snapshot(self, label: str, document_path: str | None = None) -> SnapshotRecord:
        if self._should_use_bridge(document_path) and self._bridge is not None:
            stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
            snap_id = f'snap-{stamp}-{secrets.token_hex(6)}'
            info = self.inspect()
            check_write()
            engine_snap_id: Any = None
            try:
                snap_res = self._bridge.call('engine.execute', {
                    'command': 'history.newSnapshot',
                    'params': {'name': f'AI前：{label}'},
                })
                if isinstance(snap_res, dict) and snap_res.get('snapshot') is not None:
                    engine_snap_id = snap_res['snapshot']
            except Exception:
                pass
            record = SnapshotRecord(
                snapshot_id=snap_id,
                created_at=stamp,
                label=label,
                mode='bridge',
                source_path=info['document'], canvas=canvas_identity(info),
                owner=write_scope.get().session_id if write_scope.get() else None,
                before_revision=info.get('revision'), after_revision=info.get('revision'),
                engine_snapshot_id=engine_snap_id,
            )
            with self._commit_lock:
                self._snapshots.append(record)
            return record

        if not document_path:
            raise ValueError('创建快照需要提供 document_path。')
        src = resolve_user_path(document_path, must_exist=True)
        with self._commit_lock:
            record = self._disk_backup(src, label)
            self._snapshots.append(record)
            return record

    def _disk_backup(self, src: Path, label: str) -> SnapshotRecord:
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        snap_id = f'snap-{stamp}-{secrets.token_hex(6)}'
        backup = self._snapshot_dir / f'{snap_id}-{component(src.stem)}{src.suffix}'
        try:
            revision = source_revision(src)
            shutil.copy2(src, backup)
            if source_revision(src) != revision:
                raise RuntimeError(f'备份期间目标文件已改变：{src}')
        except Exception:
            backup.unlink(missing_ok=True)
            raise
        return SnapshotRecord(
            snapshot_id=snap_id, created_at=stamp, label=label, mode='headless',
            source_path=str(src), backup_path=str(backup),
            owner=write_scope.get().session_id if write_scope.get() else None,
            before_revision=revision, after_revision=revision,
        )

    def edit_disk_file(
        self, dest: Path, label: str | None, write: Callable[[Path], dict[str, Any]],
    ) -> dict[str, Any]:
        """先完成所有步骤，再一次性替换目标文件。失败的操作不进入撤销历史。"""
        dest.parent.mkdir(parents=True, exist_ok=True)

        def version() -> tuple[int, ...] | None:
            try:
                return source_revision(dest)
            except FileNotFoundError:
                return None

        initial = version()
        with tempfile.TemporaryDirectory(prefix='.pyixia-edit-', dir=dest.parent) as tmp:
            staged = Path(tmp) / f'staged{dest.suffix or ".pcraft"}'
            with staged_cli():
                result = write(staged)
            checkpoint_write()
            with self._commit_lock:
                if version() != initial:
                    raise RuntimeError(f'编辑期间目标文件已改变，未覆盖。请重新读取：{dest}')
                # 新建副本没有旧内容。覆盖已有文件时总是备份目标，而不是输入稿。
                snap = self._disk_backup(dest, label) if initial and label else None
                try:
                    check_write()
                    if version() != initial:
                        raise RuntimeError(f'备份期间目标文件已改变，未覆盖。请重新读取：{dest}')
                    staged.replace(dest)
                except Exception:
                    if snap and snap.backup_path:
                        Path(snap.backup_path).unlink(missing_ok=True)
                    raise
                if snap:
                    snap.after_revision = source_revision(dest)
                    self._snapshots.append(snap)
        return {**result, 'mode': 'headless', 'output': str(dest),
                'snapshot_id': snap.snapshot_id if snap else None}

    def list_snapshots(self, document_path: str | None = None) -> list[dict[str, Any]]:
        path = str(resolve_user_path(document_path, must_exist=False)) if document_path else None
        return [
            {
                'snapshot_id': s.snapshot_id,
                'created_at': s.created_at,
                'label': s.label,
                'state_description': f'执行「{s.label}」之前的画布状态',
                'mode': s.mode,
                'source_path': s.source_path,
                'backup_path': s.backup_path,
                'engine_snapshot_id': s.engine_snapshot_id,
            }
            for s in self._snapshots
            if path is None or (s.mode == 'headless' and s.source_path == path)
        ]

    def undo_snapshot(
        self, snapshot_id: str | None = None, *, document_path: str | None = None,
    ) -> dict[str, Any]:
        with self._commit_lock:
            return self._undo_snapshot(snapshot_id, document_path)

    def _undo_snapshot(self, snapshot_id: str | None, document_path: str | None) -> dict[str, Any]:
        scope = write_scope.get()
        live = self._should_use_bridge(document_path)
        info = self.inspect() if live else {}
        canvas = canvas_identity(info) if live else None
        path = str(resolve_user_path(document_path, must_exist=False)) if document_path and not live else None
        if not live and not path and not snapshot_id:
            if any(s.mode == 'bridge' for s in self._snapshots):
                raise ValueError('实时画布已断开，请明确指定磁盘稿件。')
            paths = {s.source_path for s in self._snapshots if s.mode == 'headless'}
            if len(paths) > 1:
                raise ValueError('存在多份稿件，请明确指定撤销的文档或快照。')

        def matches(snap: SnapshotRecord) -> bool:
            if live:
                return snap.mode == 'bridge' and snap.canvas == canvas
            return snap.mode == 'headless' and (path is None or snap.source_path == path)

        target = next((s for s in reversed(self._snapshots)
                       if matches(s) and (not snapshot_id or s.snapshot_id == snapshot_id)), None)
        if target is None:
            raise ValueError('当前稿件没有可回退的快照。')
        history = [s for s in self._snapshots if matches(s) and s.source_path == target.source_path]
        index = history.index(target)
        undo = history[index:]
        if scope and any(s.owner is not None and s.owner != scope.session_id for s in undo):
            raise ValueError('不能撤销其他会话的修改。')
        if any(s.partial for s in undo):
            raise RuntimeError('上次回退未完整执行，请人工检查画布和快照。')
        if any(a.after_revision != b.before_revision for a, b in zip(undo, undo[1:])):
            raise RuntimeError('稿件在两次编辑之间已改变，无法跨版本撤销。')
        latest = undo[-1].after_revision
        result = {
            'mode': target.mode, 'snapshot_id': target.snapshot_id, 'label': target.label,
            'restored_to': f'执行「{target.label}」之前的画布状态',
        }
        if live:
            if info.get('revision') != latest:
                raise RuntimeError('画布版本已改变，未执行撤销。')
            assert self._bridge is not None
            if target.engine_snapshot_id is not None:
                # 命名快照失败时无法确定引擎是否已经执行，禁止盲目追加普通撤销。
                response = self._bridge.call('engine.execute', {
                    'command': 'history.selectSnapshot', 'params': {'snapshot': target.engine_snapshot_id},
                })
                if not isinstance(response, dict) or response.get('restored') is False or response.get('ok') is False:
                    raise RuntimeError('引擎未能恢复快照。')
                result['atomic_snapshot'] = True
            else:
                if len(undo) != 1:
                    raise RuntimeError('无命名快照，请逐次撤销。')
                for step in range(max(1, target.history_steps)):
                    if step and canvas_identity(self.inspect()) != canvas:
                        raise CanvasChanged('回退期间画布已切换。')
                    response = self._bridge.call('engine.execute', {'command': 'history.undo', 'params': {}})
                    if not isinstance(response, dict) or response.get('undone') is False or response.get('ok') is False:
                        raise RuntimeError('引擎未能撤销修改。')
                    target.partial = True
            target.partial = True
            after = self.inspect()
            if canvas_identity(after) != canvas:
                raise CanvasChanged('无法确认恢复后的画布。')
            restored_revision = after.get('revision')
        else:
            if not target.backup_path or not Path(target.backup_path).is_file():
                raise RuntimeError(f'快照备份文件不存在：{target.backup_path}')
            dest = Path(target.source_path)
            with tempfile.TemporaryDirectory(prefix='.pyixia-undo-', dir=dest.parent) as tmp:
                temp = Path(tmp) / dest.name
                shutil.copy2(target.backup_path, temp)
                check_write()
                if not dest.is_file() or source_revision(dest) != latest:
                    raise RuntimeError('目标文件已改变，未覆盖。原稿和快照均已保留。')
                temp.replace(dest)
                restored_revision = source_revision(dest)
            result['restored_path'] = str(dest)

        # replace 改变 inode。只有确实相邻的历史才允许继续回退，不能跨过手工保存。
        if index and history[index - 1].after_revision == target.before_revision:
            history[index - 1].after_revision = restored_revision
        consumed = {s.snapshot_id for s in undo}
        self._snapshots[:] = [s for s in self._snapshots if s.snapshot_id not in consumed]
        return {**result, 'restored': True}

    def _desktop_place_embedded(self, params: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """在桌面版 P一下 通过 capability-scoped `app.open` + 剪贴板粘贴实现无损置入图层，绕开被安全策略禁用的 `file.placeEmbedded`。"""
        assert self._bridge is not None
        raw_path = str(params.get('path') or '').strip()
        if not raw_path:
            raise ValueError('file.placeEmbedded 缺少 path 参数。')
        src = resolve_user_path(raw_path, must_exist=True)
        ws = self.bridge_workspace_dir()
        if ws is None:
            raise RuntimeError('当前 P一下 桌面画布未授权 Agent/workspace 沙盒目录，无法通过 app.open 置入素材。')

        cleanup_staged = False
        try:
            src.relative_to(ws.resolve())
            staged = src
        except ValueError:
            ws.mkdir(parents=True, exist_ok=True)
            staged = ws / f'_place-{int(time.time() * 1000)}-{threading.get_ident()}{src.suffix or ".png"}'
            shutil.copy2(src, staged)
            cleanup_staged = True

        original = canvas_identity(self.inspect())

        def ensure_asset() -> None:
            doc = self.inspect()
            if canvas_identity(doc) == original or doc['document'] not in (str(staged), staged.name):
                raise CanvasChanged('当前标签页不是临时素材，已停止复制和关闭操作。')

        try:
            check_write()
            self._bridge.call('app.open', {'path': str(staged)})
            try:
                ensure_asset()
                self._bridge.call('engine.execute', {'command': 'select.all', 'params': {}})
                ensure_asset()
                self._bridge.call('engine.execute', {'command': 'edit.copy', 'params': {}})
            finally:
                ensure_asset()
                self._bridge.call('engine.execute', {'command': 'file.close', 'params': {'save': 'discard'}})
        finally:
            if cleanup_staged:
                staged.unlink(missing_ok=True)

        if canvas_identity(self.inspect()) != original:
            raise CanvasChanged('未返回原画布，已取消粘贴。')
        check_write()
        target_steps = 0
        # 切换回图层复合通道（选中带蒙版的调整层如「主体曲线」或单通道/蒙版时，显式 as='pixels' 会报 explicit Paste requires the layer composite target）
        try:
            self._bridge.call('engine.execute', {'command': 'channel.target.composite', 'params': {}})
        except Exception:
            pass
        paste_params: dict[str, Any] = {'target': 'pixels'}
        center = params.get('center')
        if isinstance(center, (list, tuple)) and len(center) == 2:
            paste_params['center'] = [float(center[0]), float(center[1])]
        check_write()
        paste_res = self._bridge.call('engine.execute', {'command': 'edit.paste', 'params': paste_params})
        target_steps += 1

        if params.get('smartObject', True):
            check_write()
            self._bridge.call('engine.execute', {'command': 'layer.smartObjects.convertToSmartObject', 'params': {}})
            target_steps += 1

        scale = float(params.get('scale', 100.0))
        if abs(scale - 100.0) > 0.1:
            check_write()
            self._bridge.call('engine.execute', {
                'command': 'edit.transform',
                'params': {'scaleX': scale, 'scaleY': scale, 'reference': 'center'},
            })
            target_steps += 1

        return (paste_res if isinstance(paste_res, dict) else {'result': paste_res}), target_steps

    def _execute_live(
        self, commands: list[tuple[str, dict[str, Any]]], snapshot_label: str | None,
        continue_snapshot: str | None,
    ) -> dict[str, Any]:
        assert self._bridge is not None
        prior_steps = 0
        if continue_snapshot:
            # 校准和扩图的第二次提交必须仍在第一次提交产生的版本上。
            current = self.inspect()
            snap = next((s for s in reversed(self._snapshots)
                         if s.mode == 'bridge' and s.canvas == canvas_identity(current)), None)
            if (not snap or snap.snapshot_id != continue_snapshot or snap.partial
                    or snap.after_revision != current.get('revision')):
                raise CanvasChanged('后续校准前画布已改变，原修改可通过快照检查。')
            prior_steps = snap.history_steps
        else:
            snap = self.create_snapshot(snapshot_label, None) if snapshot_label else None
        if self._bridge.kind == 'desktop':
            step_results: list[dict[str, Any]] = []
            executed_count = 0
            try:
                for cmd, params in commands:
                    check_write()
                    if cmd == 'file.placeEmbedded':
                        step_res, added = self._desktop_place_embedded(params)
                        step_results.append({'ok': True, 'command': cmd, 'result': step_res})
                        executed_count += added
                    else:
                        try:
                            step_res = self._bridge.call('engine.execute', {'command': cmd, 'params': params})
                            step_results.append({'ok': True, 'command': cmd, 'result': step_res})
                            executed_count += 1
                        except Exception as step_err:
                            if cmd == 'select.deselect' and 'no selection' in str(step_err).lower():
                                step_results.append({'ok': True, 'command': cmd, 'result': {'skipped': 'no_selection'}})
                            else:
                                raise
            except Exception:
                # 切页时不能在新画布上补发 undo。没有快照时也不能猜测历史步数。
                if snap is not None and executed_count:
                    snap.history_steps = prior_steps + executed_count
                    current = self.inspect()
                    if canvas_identity(current) != snap.canvas:
                        raise CanvasChanged('操作中画布已切换，原稿可能已有部分修改。')
                    snap.after_revision = current.get('revision')
                    try:
                        self.undo_snapshot(snap.snapshot_id)
                    except Exception as exc:
                        raise RuntimeError(f'执行失败且未能完整回滚，保留快照 {snap.snapshot_id}。') from exc
                elif snap is not None and not prior_steps and snap.engine_snapshot_id is None:
                    self._snapshots.remove(snap)
                raise
        else:
            steps = [{'method': 'engine.execute', 'params': {'command': cmd, 'params': params}} for cmd, params in commands]
            check_write()
            res = self._bridge.call('batch', {'steps': steps})
            step_results = res.get('results', []) if isinstance(res, dict) else []
            if isinstance(res, dict) and res.get('failed'):
                errors = [item.get('error') for item in step_results if isinstance(item, dict) and not item.get('ok', True)]
                raise RuntimeError(f'实时画布批处理失败：{errors[0] if errors else res}')
        if snap is not None:
            current = self.inspect()
            if canvas_identity(current) != snap.canvas:
                raise CanvasChanged('操作期间画布已切换，请核对修改。')
            snap.after_revision = current.get('revision')
            # 仅统计实际改变文档状态的命令步数
            writes = sum(1 for cmd, _ in commands if not cmd.endswith('.info') and cmd != 'layer.select')
            snap.history_steps = prior_steps + max(1, writes)
        return {
            'mode': 'bridge',
            'snapshot_id': snap.snapshot_id if snap else None,
            'results': step_results,
        }

    def execute_commands(
        self,
        commands: list[tuple[str, dict[str, Any]]],
        document_path: str | None = None,
        output_path: str | None = None,
        snapshot_label: str | None = None,
        continue_snapshot: str | None = None,
    ) -> dict[str, Any]:
        """在 Bridge 实时画布或 Headless 稿件上事务化执行命令列表。"""
        if not commands:
            raise ValueError('commands 不能为空。')

        check_write()
        if self._should_use_bridge(document_path, output_path) and self._bridge is not None:
            with self._commit_lock:
                check_write()
                return self._execute_live(commands, snapshot_label, continue_snapshot)
        if not document_path:
            raise ValueError('当前未连接到运行中的 P一下 桌面画布，请提供 document_path。')
        src = resolve_user_path(document_path, must_exist=True)
        out = resolve_user_path(output_path, must_exist=False) if output_path else src

        def write(staged: Path) -> dict[str, Any]:
            return {'source': str(src), 'results': self.editor.edit(src, commands, staged)}

        # 无显式输出的独立写入仍需快照。内部校准步骤写向显式暂存路径。
        label = snapshot_label or (commands[0][0] if not output_path else None)
        return self.edit_disk_file(out, label, write)

    # ------------------------------------------------------------------
    # 命令与能力检索（融合引擎 1,009 命令 + 中文验收矩阵）
    # ------------------------------------------------------------------
    def _load_coverage_rows(self) -> list[dict[str, str]]:
        if self._coverage_cache is None:
            rows: list[dict[str, str]] = []
            if COVERAGE_CSV.is_file():
                with COVERAGE_CSV.open(encoding='utf-8-sig', newline='') as fh:
                    for row in csv.DictReader(fh):
                        rows.append({k: (v or '').strip() for k, v in row.items() if k})
            self._coverage_cache = rows
        return self._coverage_cache

    def _load_engine_commands(self) -> list[dict[str, Any]]:
        if self._command_cache is None:
            if self.is_bridge and self._bridge is not None:
                try:
                    raw = self._bridge.call('engine.commands', {})
                    if isinstance(raw, list):
                        self._command_cache = raw
                        return self._command_cache
                except Exception:
                    pass
            try:
                raw_text = self.editor.call('commands', '--json')
                parsed = json.loads(raw_text)
                if isinstance(parsed, list):
                    self._command_cache = parsed
                    return self._command_cache
            except Exception:
                self._command_cache = []
        return self._command_cache or []

    def search_commands(self, query: str, limit: int = 20) -> dict[str, Any]:
        needle = query.strip().lower()
        limit = max(1, min(50, int(limit)))

        coverage_hits: list[dict[str, str]] = []
        for row in self._load_coverage_rows():
            blob = ' '.join(row.values()).lower()
            if not needle or needle in blob:
                coverage_hits.append({
                    'ps_id': row.get('编号', ''),
                    'area': row.get('工作区', ''),
                    'feature': row.get('需求', ''),
                    'commands': row.get('候选命令', ''),
                    'status': row.get('PhotoCraft证据', ''),
                })
                if len(coverage_hits) >= limit:
                    break

        engine_hits: list[dict[str, Any]] = []
        for item in self._load_engine_commands():
            cid = str(item.get('id', ''))
            label = str(item.get('label', ''))
            menu = ' > '.join(item.get('menu', []) or [])
            blob = f'{cid} {label} {menu}'.lower()
            if not needle or needle in blob:
                engine_hits.append({
                    'id': cid,
                    'label': label,
                    'menu': menu,
                    'params': item.get('params'),
                })
                if len(engine_hits) >= limit:
                    break

        return {
            'query': query,
            'chinese_capabilities': coverage_hits,
            'engine_commands': engine_hits,
        }

    def list_presets(self) -> dict[str, Any]:
        actions = json.loads(ACTIONS_JSON.read_text(encoding='utf-8')) if ACTIONS_JSON.is_file() else {'actions': []}
        recipe = json.loads(BATCH_RECIPE_JSON.read_text(encoding='utf-8')) if BATCH_RECIPE_JSON.is_file() else {}
        return {
            'actions': actions.get('actions', []),
            'batch_recipe': recipe,
        }
