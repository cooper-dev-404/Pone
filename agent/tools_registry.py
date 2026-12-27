"""P一下 全能设计统一工具箱（内置 Agent 与外部 MCP 共享同一套工具定义与执行逻辑）。"""
from __future__ import annotations

import base64
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import secrets
import struct
import sys
import tempfile
from typing import Any, Callable

from . import brand_kit, matte
from .config import AgentConfig, TOOLS_DIR, agent_home, resolve_user_path
from .context_opt import layer_page
from .engine_backend import (
    BATCH_RECIPE_JSON, EngineBackend, CanvasChanged, canvas_identity, check_write,
    checkpoint_write, staged_cli, write_scope,
)
from .turn_harness import validate_arguments
from .visual_layout import Preview, verify_layout
from .layer_context import find_layer, walk_layers
from .milestone4_ops import (
    GRADING_RECIPES,
    build_rect_mask_png,
    compute_anchor_origin,
    cover_crop_rgba_png,
    prepare_subject_rgba_png,
)
from .model_client import OpenAICompatClient, UsageStats

if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import batch_export  # noqa: E402
import font_check  # noqa: E402
import link_handoff  # noqa: E402
import template_batch  # noqa: E402


# 禁止通过 command_batch 逃生舱直接触发的危险命令前缀
BLOCKED_COMMANDS = {
    'app.quit',
    'file.quit',
    'file.closeAll',
    'script.run',
}
DESTRUCTIVE_COMMANDS = {
    'layer.flattenImage',
    'layer.mergeVisible',
    'layer.rasterize.type',
    'layer.rasterize.smartObject',
    'layer.rasterize.allLayers',
}


def _batch_commands(args: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    raw = args.get('commands')
    if not isinstance(raw, list) or not 1 <= len(raw) <= 64:
        raise ValueError('commands 必须为含 1 到 64 条命令的列表。')
    commands = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get('id'), str) or not item['id'].strip():
            raise ValueError('每条命令必须有非空字符串 id。')
        cid = item['id'].strip()
        if cid in BLOCKED_COMMANDS:
            raise ValueError(f'安全策略禁止通过批处理执行命令：{cid}')
        params = item.get('params', {})
        if not isinstance(params, dict):
            raise ValueError(f'{cid} 的 params 必须是 JSON 对象。')
        commands.append((cid, params))
    return commands


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    risk: str  # 'safe' | 'editable_write' | 'confirm_required'
    handler: Callable[[dict[str, Any]], dict[str, Any]]

    def to_mcp_tool(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'description': self.description,
            'inputSchema': self.input_schema,
        }

    def to_openai_tool(self, compact: bool = False) -> dict[str, Any]:
        desc = self.description
        schema = self.input_schema
        if compact:
            # 保留核心短说明并精简参数描述，节省约 35%~45% 固定工具 Schema Token
            desc = desc.split('。', 1)[0].split('；', 1)[0]
            if len(desc) > 52:
                desc = desc[:52]
            schema = _compact_json_schema(schema)
        return {
            'type': 'function',
            'function': {
                'name': self.name,
                'description': desc,
                'parameters': schema,
            },
        }


_SELF_EXPLANATORY_PARAMS = frozenset({
    'document_path', 'output_path', 'output_dir', 'layer', 'text', 'font', 'size', 'color',
    'width', 'height', 'visible', 'opacity', 'blend', 'name', 'prompt', 'anchor', 'scale',
    'style', 'engine', 'mode', 'prefix', 'scales', 'sources', 'csv_path', 'template_path',
    'recipe_path', 'replacement_path', 'reference_image_path', 'query', 'limit', 'max_side',
    'question', 'locate_boxes', 'ellipse', 'feather', 'color_adaptation', 'label', 'action',
    'action_name', 'snapshot_id', 'variants', 'strength', 'clip_to_layer', 'create_kind',
    'target', 'refine_radius', 'decontaminate', 'method', 'sharpen_amount', 'primary_font',
    'colors', 'tone', 'export_sizes', 'rules', 'layer_name', 'selection_channel', 'fit',
})


def _compact_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """裁剪冗长字段描述，保留完整类型、枚举、必填项与非直观参数短提示以大幅节省 Token。"""
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k == 'additionalProperties':
            continue
        if k == 'properties' and isinstance(v, dict):
            props: dict[str, Any] = {}
            for pk, pv in v.items():
                if isinstance(pv, dict):
                    item = {ik: iv for ik, iv in pv.items() if ik != 'description'}
                    if pk not in _SELF_EXPLANATORY_PARAMS and 'enum' not in item:
                        pdesc = pv.get('description')
                        if isinstance(pdesc, str) and pdesc:
                            short = pdesc.split('；', 1)[0].split('。', 1)[0]
                            if len(short) > 28:
                                short = short[:28]
                            item['description'] = short
                    props[pk] = item
                else:
                    props[pk] = pv
            out[k] = props
        else:
            out[k] = v
    return out


_SYNTHESIS_KEYWORDS = (
    '换成', '替换成', '改为', '变成', '生成', '绘制', '画出', '画一', '画个',
    '添加', '加上', '放入', '放一', '新增', '增加', '合成', '重绘成',
    'replace with', 'change to', 'turn into', 'generate', 'create ', 'draw ', 'add ', 'insert ', 'put ',
)
_REMOVAL_KEYWORDS = (
    '移除', '去除', '去掉', '删除', '擦除', '消除', '清空', '抹去', '抹掉',
    '去杂物', '去水印', '去瑕疵', '去路人', '补背景', '修复背景', '内容识别',
    'remove', 'erase', 'delete', 'clean', 'content aware', 'content-aware', 'blemish', 'watermark',
)


def _is_removal_prompt(prompt: str) -> bool:
    """判断提示词是否仅请求移除/清除杂物（适合内容识别填充），而非绘制或替换新物体。"""
    text = prompt.strip().lower()
    if not text:
        return True
    if any(kw in text for kw in _SYNTHESIS_KEYWORDS):
        return False
    return any(kw in text for kw in _REMOVAL_KEYWORDS)


def _detect_image_ext(raw: bytes) -> str:
    """按文件魔数识别图片扩展名，避免 JPEG 被保存为 .png 导致置入失败。"""
    if len(raw) >= 3 and raw[:3] == b'\xff\xd8\xff':
        return '.jpg'
    if len(raw) >= 12 and raw[:4] == b'RIFF' and raw[8:12] == b'WEBP':
        return '.webp'
    return '.png'


def _probe_image_size(raw: bytes, default: tuple[int, int] = (1024, 1024)) -> tuple[int, int]:
    """零依赖探测 PNG / JPEG 图片宽高，未知格式回退默认尺寸。"""
    if len(raw) >= 24 and raw[:8] == b'\x89PNG\r\n\x1a\n':
        w, h = struct.unpack('>II', raw[16:24])
        if w > 0 and h > 0:
            return int(w), int(h)
    if len(raw) >= 4 and raw[:2] == b'\xff\xd8':
        i = 2
        n = len(raw)
        while i + 4 < n:
            if raw[i] != 0xFF:
                i += 1
                continue
            while i < n and raw[i] == 0xFF:
                i += 1
            if i >= n:
                break
            marker = raw[i]
            i += 1
            if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                continue
            if i + 2 > n:
                break
            seg_len = struct.unpack('>H', raw[i:i + 2])[0]
            if seg_len < 2 or i + seg_len > n:
                break
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF) and seg_len >= 7:
                h, w = struct.unpack('>HH', raw[i + 3:i + 7])
                if w > 0 and h > 0:
                    return int(w), int(h)
            i += seg_len
    return default


def _collect_all_layer_names(layers: list[dict[str, Any]]) -> set[str]:
    names: set[str] = set()
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        name = str(layer.get('name') or '').strip()
        if name:
            names.add(name)
        children = layer.get('children')
        if isinstance(children, list):
            names.update(_collect_all_layer_names(children))
    return names


def _unique_layer_name(base: str, existing: set[str]) -> str:
    if base not in existing:
        return base
    for n in range(2, 100):
        cand = f'{base} ({n})'
        if cand not in existing:
            return cand
    return f'{base} ({secrets.token_hex(2)})'


def _find_layer_entry(layers: list[dict[str, Any]], ref: Any) -> dict[str, Any] | None:
    return find_layer(layers, ref)[0]


def _box_overflow(details: dict[str, Any]) -> bool:
    if 'Box' not in str(details.get('shape', '')):
        return False
    end = max((line.get('end', 0) for line in details.get('lines') or []), default=0)
    return bool(str(details.get('text') or '')[end:].strip())


def _text_warnings(
    details: dict[str, Any], expected: str | None, frame: list[int], board_name: str | None = None,
) -> list[str]:
    """以最后一次 type.info 为准。缺失回读时不能用请求参数冒充实际排版结果。"""
    warnings = list(details.get('warnings') or [])
    if expected is not None and details.get('text') != expected:
        warnings.append('引擎回读的文案与请求不一致或缺失，请重新检查文字层。')
    if _box_overflow(details):
        warnings.append('文字排版框空间不足，部分内容未显示，建议缩小字号、加宽文本框或精简文案。')
    bounds = details.get('bounds')
    if not isinstance(bounds, list) or len(bounds) != 4:
        warnings.append('未能读取文字边界，无法确认文字是否完整显示。')
    else:
        left, top, right, bottom = bounds
        x, y, w, h = frame
        if right <= left or bottom <= top:
            warnings.append('文字没有可见面积，请检查字号和排版。')
        elif left < x or top < y or right > x + w or bottom > y + h:
            area = f'画板「{board_name}」' if board_name else '画布'
            warnings.append(f'文字可见范围 {bounds} 超出{area} {w}×{h}。')
    return warnings


def _subject_layers(layers):
    return [n['id'] for n in layers if n.get('visible') and n.get('hasMask') and n.get('name') == matte.NAME]


def _text_conflicts(layers: list[dict[str, Any]], layer_id: int, bounds: Any) -> list[str]:
    """在用户明确禁止遮挡时，按实际文字边界与其他可见文字层的矩形求交。"""
    scope = write_scope.get()
    if not scope or not scope.protect_text or not isinstance(bounds, list) or len(bounds) != 4:
        return []
    left, top, right, bottom = bounds
    for other, parents in walk_layers(layers):
        if other.get('id') == layer_id or str(other.get('kind')).lower() not in ('type', 'text'):
            continue
        if any(not p.get('visible', True) or p.get('opacity') == 0 for p in (*parents, other)):
            continue
        box = other.get('bounds')
        if not isinstance(box, list) or len(box) != 4:
            continue
        x, y, width, height = box
        if min(right, x + width) > max(left, x) and min(bottom, y + height) > max(top, y):
            return [f"文字与 #{other.get('id')}「{other.get('name')}」范围重叠，请移开后重新检查。"]
    return []


def _check_export_text(editor: Any, source: Path, info: dict[str, Any]) -> None:
    """重读当前文件的文字排版，不依赖某一次对话中的检查结果。"""
    layers = info.get('layers') or []
    boards = any(layer.get('artboard') for layer in layers)
    targets = []
    for layer, parents in walk_layers(layers):
        if layer.get('kind') != 'Type' or not (layer.get('text') or {}).get('text', '').strip():
            continue
        if any(not p.get('visible', True) or p.get('opacity') == 0 for p in (*parents, layer)):
            continue
        board = next((p for p in reversed(parents) if p.get('artboard')), None)
        if boards and board is None:
            continue  # 分画板出图不包含画板之外的根层
        targets.append((layer, board))

    # type.info 包含实际排入的字符范围。成批只读，避免每个文字层都启动一次 CLI。
    for start in range(0, len(targets), 64):
        batch = targets[start:start + 64]
        commands = [('type.info', {'layer': layer['id']}) for layer, _ in batch]
        results = editor.edit(source, commands)
        if len(results) != len(batch):
            raise ValueError(f'{source.name} 文字排版回读不完整，已暂停导出。')
        problems = []
        for (layer, board), result in zip(batch, results):
            details = result.get('result') or {}
            frame = board['artboard']['rect'] if board else [0, 0, info['width'], info['height']]
            name = board.get('name') if board else None
            warnings = _text_warnings(details, layer['text']['text'], frame, name)
            if warnings:
                label = f"{name} / " if name else ''
                problems.append(f"{label}#{layer['id']} {layer['name']}，{warnings[0]}")
        if problems:
            raise ValueError(f'{source.name} 已暂停导出。' + ' '.join(problems[:3])
                             + '请按图层 ID 修正后再导出。')


def _last_type_info(response: dict[str, Any]) -> dict[str, Any]:
    results = response.get('results') or []
    if results and isinstance(results[-1], dict) and isinstance(results[-1].get('result'), dict):
        return results[-1]['result']
    return {}


def _safe_insert_anchor_layer(layers: list[dict[str, Any]]) -> Any:
    """选择安全的插入锚点图层：位于顶部文字层下方且脱离任意剪贴蒙版组，避免新置入主体被旧调整层裁切或遮挡标题。"""
    top_layers = [l for l in layers if isinstance(l, dict) and l.get('id') is not None]
    if not top_layers:
        return None
    # 找到最上方非文字层；若上方无文字层则选最顶层（确保新图层插入在其上方且不被剪贴）
    idx = 0
    while idx < len(top_layers) and str(top_layers[idx].get('kind') or '') == 'Type':
        idx += 1
    if idx >= len(top_layers):
        return top_layers[0]['id']
    # 如果 idx 正上方一层带 clipped=True（极端情形），向上越过剪贴组
    while idx > 0 and bool(top_layers[idx - 1].get('clipped')):
        idx -= 1
    return top_layers[idx]['id']


def _normalize_transform_params(raw: dict[str, Any]) -> dict[str, Any]:
    """规范化 edit.transform 参数：自动将倍率(如 0.85/1.15)转为 PhotoCraft 百分比(85/115)，防图层坍缩消失。"""
    tx = dict(raw)
    # 兼容别名 scale / scale_x / scale_y
    if 'scale' in tx:
        sc = tx.pop('scale')
        tx.setdefault('scaleX', sc)
        tx.setdefault('scaleY', sc)
    if 'scale_x' in tx and 'scaleX' not in tx:
        tx['scaleX'] = tx.pop('scale_x')
    if 'scale_y' in tx and 'scaleY' not in tx:
        tx['scaleY'] = tx.pop('scale_y')

    for key in ('scaleX', 'scaleY'):
        if key in tx and tx[key] is not None:
            val = float(tx[key])
            sign = -1.0 if val < 0 else 1.0
            mag = abs(val)
            # LLM 常传倍率(如 0.8 / 1.15)，但 PhotoCraft edit.transform 单位为百分比(100=原尺寸)
            if 0.0 < mag <= 5.0:
                mag *= 100.0
            mag = max(10.0, min(500.0, mag))
            tx[key] = round(sign * mag, 2)

    tx.setdefault('reference', 'center')
    tx.setdefault('target', 'pixels')
    return tx


def _corner_magic_wand_cutout_commands(
    cx: float,
    cy: float,
    pw: float,
    ph: float,
    doc_w: int,
    doc_h: int,
    tolerance: int = 36,
    feather: float = 1.5,
) -> list[tuple[str, dict[str, Any]]]:
    """用四角连续魔棒选出纯色/棚拍背景，反选并羽化生成可编辑主体蒙版（比启发式 removeBackground 稳定得多）。"""
    inset = max(2, min(8, int(min(pw, ph) * 0.03)))
    x0 = max(1, min(doc_w - 2, round(cx - pw / 2.0) + inset))
    y0 = max(1, min(doc_h - 2, round(cy - ph / 2.0) + inset))
    x1 = max(1, min(doc_w - 2, round(cx + pw / 2.0) - inset))
    y1 = max(1, min(doc_h - 2, round(cy + ph / 2.0) - inset))
    corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
    cmds: list[tuple[str, dict[str, Any]]] = []
    for i, (px, py) in enumerate(corners):
        cmds.append(('select.magicWand', {
            'x': px,
            'y': py,
            'tolerance': tolerance,
            'contiguous': True,
            'antiAlias': True,
            'sampleAllLayers': False,
            'mode': 'replace' if i == 0 else 'add',
        }))
    cmds.append(('select.inverse', {}))
    if feather > 0:
        cmds.append(('select.modify.feather', {'radius': feather}))
    cmds.append(('layer.layerMask.revealSelection', {}))
    cmds.append(('select.deselect', {}))
    return cmds


def _bounds_collapsed(bounds: Any, expected_w: float, expected_h: float, min_ratio: float = 0.16) -> bool:
    """判断抠图/蒙版后的图层可见尺寸是否异常坍缩（如 6×6 像素黑蒙版故障）。"""
    if not isinstance(bounds, list) or len(bounds) != 4:
        return False
    bw, bh = float(bounds[2]), float(bounds[3])
    if bw <= 0 or bh <= 0:
        return True
    return bw < max(20.0, expected_w * min_ratio) or bh < max(20.0, expected_h * min_ratio)


CORE_RESIDENT_TOOLS = (
    'adjust_layer_color',
    'command_batch',
    'create_text_layer',
    'doc_summary',
    'edit_text_layer',
    'resize_canvas',
    'retouch_region',
    'set_layer_props',
    'snapshot_undo',
)


def _progressive_meta_tools() -> list[dict[str, Any]]:
    return [
        {
            'type': 'function',
            'function': {
                'name': 'describe_tool',
                'description': '查询专业扩展工具的精确参数定义（调用 run_tool 前按需查询）',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'names': {'type': 'array', 'items': {'type': 'string'}},
                    },
                    'required': ['names'],
                },
            },
        },
        {
            'type': 'function',
            'function': {
                'name': 'run_tool',
                'description': '执行系统提示词目录中列出的专业扩展工具（如批量导出、字体/断链检查、生成式填充/扩图、抠图、超分、品牌规范等）',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'name': {'type': 'string'},
                        'arguments': {'type': 'object'},
                    },
                    'required': ['name', 'arguments'],
                },
            },
        },
    ]


class DesignToolRegistry:
    """统一管理 P一下 的核心设计工具，提供 MCP 与 OpenAI Function Calling 双视图。"""

    def __init__(
        self,
        backend: EngineBackend,
        model_client: OpenAICompatClient,
        config: AgentConfig,
    ):
        self.backend = backend
        self.model_client = model_client
        self.config = config
        self._tools: dict[str, ToolSpec] = {}
        self._register_all()

    def list_specs(self) -> list[ToolSpec]:
        # 固定字母序排序，保证 DeepSeek Prefix Cache 稳定命中。
        return [self._tools[k] for k in sorted(self._tools)]

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def openai_tools(
        self,
        *,
        compact: bool = False,
        include_vision: bool = True,
        include_image_gen: bool = True,
    ) -> list[dict[str, Any]]:
        specs = self.list_specs()
        if not include_vision:
            specs = [s for s in specs if s.name != 'canvas_observe']
        if not include_image_gen:
            specs = [s for s in specs if s.name != 'place_generated_layer']
        return [spec.to_openai_tool(compact=compact) for spec in specs]

    def openai_tools_progressive(self, *, include_vision: bool = True) -> list[dict[str, Any]]:
        """渐进披露静态工具前缀：仅常驻 7~8 个高频核心工具 + describe_tool/run_tool，砍 ~75% 工具 Token 且全程不破坏 KV-Cache。"""
        resident_names = list(CORE_RESIDENT_TOOLS)
        if include_vision and 'canvas_observe' in self._tools:
            resident_names.append('canvas_observe')
        resident_names.sort()
        tools = [self._tools[n].to_openai_tool(compact=True) for n in resident_names if n in self._tools]
        tools.extend(_progressive_meta_tools())
        return tools

    def specialist_catalog_prompt(self) -> str:
        """生成固定字母序的一行式专业扩展工具目录（嵌入静态系统提示词，保证 KV-Cache 前缀 100% 稳定）。"""
        excluded = set(CORE_RESIDENT_TOOLS) | {'canvas_observe'}
        lines: list[str] = []
        for spec in self.list_specs():
            if spec.name in excluded:
                short_desc = spec.description.split('。', 1)[0].split('（', 1)[0]
                if len(short_desc) > 34:
                    short_desc = short_desc[:34]
                req = spec.input_schema.get('required') or []
                req_s = f' 必填:{",".join(req)}' if req else ''
                lines.append(f'- `{spec.name}`: {short_desc}{req_s}')
        return '\n'.join(lines)

    def describe_tools(self, names: list[str]) -> dict[str, Any]:
        found: dict[str, Any] = {}
        missing: list[str] = []
        for raw in names[:10]:
            name = str(raw).strip()
            spec = self.get(name)
            if spec is None:
                missing.append(name)
            else:
                found[name] = spec.to_openai_tool(compact=True)['function']
        out: dict[str, Any] = {'tools': found}
        if missing:
            out['unknown_tools'] = missing
            out['available_specialist_tools'] = [s.name for s in self.list_specs() if s.name not in CORE_RESIDENT_TOOLS]
        return out

    def mcp_tools(self) -> list[dict[str, Any]]:
        return [spec.to_mcp_tool() for spec in self.list_specs()]

    def switch_variant_layers(
        self,
        variants: list[str],
        active: str,
        document_path: str | None = None,
    ) -> dict[str, Any]:
        """一键切换多版本候选图层的可见性（只显示 active，隐藏其余版本）。"""
        clean = [str(v).strip() for v in variants if str(v).strip()]
        if not clean or active not in clean:
            raise ValueError('无效的候选版本列表或目标版本名称。')
        layers = self.backend.inspect(document_path).get('layers') or []
        commands = []
        for name in clean:
            entry = _find_layer_entry(layers, name)
            target_ref = entry['id'] if (entry and entry.get('id') is not None) else name
            commands.append(('layer.setProps', {'layer': target_ref, 'visible': name == active}))
        exec_res = self.backend.execute_commands(
            commands,
            document_path=document_path,
            snapshot_label=f'切换候选版本：{active}',
        )
        return {'mode': exec_res['mode'], 'active_variant': active, 'variants': clean}

    def uses_image_api(self, name: str, args: dict[str, Any]) -> bool:
        """审批、调用上限和实际执行共享同一份路由规则。"""
        if name == 'place_generated_layer':
            return True
        if name not in ('generative_fill', 'generative_expand'):
            return False
        engine = str(args.get('engine') or 'auto')
        if engine != 'auto':
            return engine == 'api'
        if name == 'generative_expand' and 'siliconflow' in self.config.image_gen.base_url.lower():
            return False
        return self.config.image_gen.is_configured()

    def needs_confirmation(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        spec = self.get(name)
        if not spec:
            return False, ''
        if not self.config.require_approval_for_destructive:
            return False, ''
        if name == 'semantic_matte' and args.get('visual_review') and args.get('target') != 'sky':
            return True, '视觉验收会向已配置的视觉模型发送原图层（含蒙版遮挡部分）和候选缩略图（含局部放大及可能的合并方案），可能产生费用。'
        if spec.risk == 'confirm_required':
            return True, f'工具 {name} 涉及外部付费生成或高风险写操作，请确认执行。'
        if self.uses_image_api(name, args):
            return True, f'工具 {name} 将调用外部生成式图像 API（可能产生费用），请确认执行。'
        if name == 'command_batch':
            for cid, _ in _batch_commands(args):
                if cid in DESTRUCTIVE_COMMANDS:
                    return True, f'批处理中包含破坏性不可逆命令 `{cid}`（如拼合或栅格化），请确认执行。'
        return False, ''

    def call(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        usage_sink: UsageStats | None = None,
    ) -> dict[str, Any]:
        spec = self.get(name)
        if spec is None:
            raise KeyError(f'未知工具：{name}')
        args = args or {}
        validate_arguments(spec.input_schema, args, name)
        # 文字校准、纵向定位和外部扩图可能需要多次调用引擎。只提交最终成稿。
        multi_step = name in ('edit_text_layer', 'create_text_layer') or (
            name == 'generative_expand' and self.uses_image_api(name, args)
        )
        source = args.get('document_path')
        output = args.get('output_path')
        if name == 'semantic_matte' and args.get('target') != 'sky':
            return self._semantic_matte(args, usage_sink)
        if multi_step and source and not self.backend._should_use_bridge(source, output):
            dest = resolve_user_path(output or source, must_exist=False)
            label = {
                'edit_text_layer': f'修改文字图层 {args.get("layer")}',
                'create_text_layer': f'新建文字图层：{str(args.get("layer_name") or args.get("text"))[:32]}',
                'generative_expand': '生成式扩图(API)',
            }[name]
            result = self.backend.edit_disk_file(
                dest, label, lambda staged: spec.handler({**args, 'output_path': str(staged)}),
            )
        elif name in ('batch_export', 'template_batch', 'render_preview', 'canvas_observe'):
            with staged_cli():
                result = spec.handler(args)
        else:
            result = spec.handler(args)
        if usage_sink is not None and isinstance(result, dict):
            vlm_usage = result.get('_vision_usage')
            if isinstance(vlm_usage, dict):
                usage_sink.add(str(vlm_usage.get('model') or self.config.vision.model), vlm_usage.get('usage'))
        return result

    def _add(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    # ------------------------------------------------------------------
    # 工具注册表
    # ------------------------------------------------------------------
    def _register_all(self) -> None:
        self._add(ToolSpec(
            name='engine_status',
            description='查看 P一下 引擎当前运行模式（bridge 实时桌面 / headless 无头）、版本、已打开文档、快照数及模型配置状态。',
            input_schema={'type': 'object', 'properties': {}, 'additionalProperties': False},
            risk='safe',
            handler=self._engine_status,
        ))

        self._add(ToolSpec(
            name='doc_summary',
            description='读取图层树与画板，可用 query 查名称、文案或 #ID，按 next_offset 续读。省略查询时返回文档摘要、模板槽位与告警。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件绝对或相对路径；连接实时桌面画布时可省略以读取当前打开文档。'},
                    'query': {'type': 'string', 'description': '按画板、名称、文字内容查找，或用 #ID 精确查找。'},
                    'offset': {'type': 'integer', 'minimum': 0, 'description': '传入上一页的 next_offset，保留原 query。'},
                },
                'additionalProperties': False,
            },
            risk='safe',
            handler=self._doc_summary,
        ))

        self._add(ToolSpec(
            name='render_preview',
            description='将当前画布或指定设计稿渲染为有界尺寸 PNG 预览图（支持局部裁剪区域），返回尺寸与 base64 PNG。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'max_side': {'type': 'integer', 'description': '最长边像素上限（默认 1024，范围 128~2048）。'},
                    'region': {
                        'type': 'array',
                        'items': {'type': 'integer'},
                        'minItems': 4,
                        'maxItems': 4,
                        'description': '可选局部裁剪矩形 [x, y, width, height]。',
                    },
                },
                'additionalProperties': False,
            },
            risk='safe',
            handler=self._render_preview,
        ))

        self._add(ToolSpec(
            name='canvas_observe',
            description='调用低价开源视觉模型（VLM）查看画布画面，用于审图（检查文字遮挡、构图、边缘溢色、色调）或定位杂物/主体的像素矩形坐标。',
            input_schema={
                'type': 'object',
                'properties': {
                    'question': {'type': 'string', 'description': '希望视觉模型回答的具体问题，例如“标题是否遮挡商品主体？”或“找出画面中红色纸屑的位置”。'},
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'locate_boxes': {'type': 'boolean', 'description': '为 true 时返回目标对象的像素矩形坐标 [x, y, width, height]。'},
                    'max_side': {'type': 'integer', 'description': '送审图最长边（默认 1024）。'},
                },
                'required': ['question'],
                'additionalProperties': False,
            },
            risk='safe',
            handler=self._canvas_observe,
        ))

        self._add(ToolSpec(
            name='command_search',
            description='按中英文关键词检索 PhotoCraft 1,009 条底层引擎命令及 P一下 中文能力映射，用于查询冷门滤镜/变形/选区命令的准确 ID 与参数。',
            input_schema={
                'type': 'object',
                'properties': {
                    'query': {'type': 'string', 'description': '中英文关键词，例如 curves、mask、内容识别、模糊、warp。'},
                    'limit': {'type': 'integer', 'description': '返回条数上限（默认 15，最大 50）。'},
                },
                'required': ['query'],
                'additionalProperties': False,
            },
            risk='safe',
            handler=self._command_search,
        ))

        self._add(ToolSpec(
            name='list_presets',
            description='列出 P一下 内置的动作预设（内容识别填充、细化边缘去边色等）与批量出图尺寸预设。',
            input_schema={'type': 'object', 'properties': {}, 'additionalProperties': False},
            risk='safe',
            handler=lambda _a: self.backend.list_presets(),
        ))

        self._add(ToolSpec(
            name='check_fonts',
            description='检查 PSD/PSB/.pcraft 源稿中所有可编辑文字图层（含隐藏图层）的缺失字体，只读不改源文件。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '设计稿文件路径；实时画布模式可省略。'},
                },
                'additionalProperties': False,
            },
            risk='safe',
            handler=self._check_fonts,
        ))

        self._add(ToolSpec(
            name='check_links',
            description='检查设计稿内所有外部链接智能对象，返回原路径、图层位置与断链读取状态，只读不改源文件。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '设计稿文件路径；实时画布模式可省略。'},
                },
                'additionalProperties': False,
            },
            risk='safe',
            handler=self._check_links,
        ))

        self._add(ToolSpec(
            name='edit_text_layer',
            description='非破坏修改可编辑文字图层的内容、字体、字号、颜色、对齐与水平居中/位置，并自动按文档 DPI 换算像素字号与核验越界。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径；省略时在原路径快照后更新。'},
                    'layer': {'description': '目标文字图层的整数 ID 或唯一名称。'},
                    'text': {'type': 'string', 'description': '新的文字内容。'},
                    'retry_of': {'type': 'string', 'description': '仅更换图层引用重试同一修改时填原 failed_call_id。'},
                    'font': {'type': 'string', 'description': '可选新字体家族名。'},
                    'size_px': {'type': 'number', 'description': '推荐：直观画布像素字号（自动按文档 DPI 换算 pt）。'},
                    'size': {'type': 'number', 'description': '可选新字号（引擎 pt 单位；300DPI 文档 1pt≈4.17px，请优先用 size_px）。'},
                    'bold': {'type': 'boolean', 'description': '是否加粗（自动设置 weight=700 与 fauxBold，无需猜测粗体字体名）。'},
                    'color': {'type': 'string', 'description': '可选新颜色（如 #FFFFFF）。'},
                    'align': {'type': 'string', 'enum': ['left', 'center', 'right'], 'description': '段落对齐方式。center 默认在所属画板或画布水平居中。'},
                    'center_horizontal': {'type': 'boolean', 'description': '是否水平居中到所属画板，无画板时居中到画布。'},
                    'auto_fit': {'type': 'boolean', 'description': '超出所属画板或画布 90% 宽度、单行文案未排完时自动缩小字号（默认 true）。'},
                    'y': {'type': 'number', 'description': '可选目标顶部 Y 像素位置。'},
                    'dx': {'type': 'number', 'description': '可选水平位移像素。'},
                    'dy': {'type': 'number', 'description': '可选垂直位移像素。'},
                },
                'required': ['layer'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._edit_text_layer,
        ))

        self._add(ToolSpec(
            name='create_text_layer',
            description='一步新建可编辑文字图层（副标题/祝福语/角标/水印）：自动继承稿件中文字体与 DPI 精确像素字号、自动水平居中与防超出画布，置于图层栈顶层。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'text': {'type': 'string', 'description': '文字内容。'},
                    'layer_name': {'type': 'string', 'description': '可选图层名称（默认取文字前 16 字）。'},
                    'position': {
                        'type': 'string',
                        'enum': ['bottom', 'top', 'center', 'custom'],
                        'description': '快捷摆放位置（默认 bottom 底部居中，top 顶部居中，center 画面居中，custom 使用 x/y）。',
                    },
                    'margin': {'type': 'number', 'description': 'position 为 top/bottom 时距画布边缘的像素留白（默认 44）。'},
                    'x': {'type': 'number', 'description': '文字可见左边缘 X，省略时水平居中。'},
                    'y': {'type': 'number', 'description': '文字可见顶部 Y 像素坐标。'},
                    'size_px': {'type': 'number', 'description': '直观画布像素字号（小字推荐 22~28，标题推荐 48~68；自动按文档 DPI 换算，绝不因 300DPI 放大爆框）。'},
                    'size': {'type': 'number', 'description': '可选 pt 单位字号（若不确定 DPI 请直接传 size_px）。'},
                    'bold': {'type': 'boolean', 'description': '是否加粗（默认 false）。'},
                    'font': {'type': 'string', 'description': '可选字体家族名（省略则自动继承稿件现有中文字体）。'},
                    'color': {'type': 'string', 'description': '可选文字颜色 #rrggbb（省略则继承稿件文字色或深色）。'},
                    'align': {'type': 'string', 'enum': ['left', 'center', 'right'], 'description': '文字对齐（默认 center）。'},
                    'center_horizontal': {'type': 'boolean', 'description': '强制水平居中时忽略 x。'},
                },
                'required': ['text'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._create_text_layer,
        ))

        self._add(ToolSpec(
            name='resize_canvas',
            description='一步调整画布尺寸（加高/加宽/改比例）并可选自动延展底层背景图层无缝填满新画布，无需手动查命令拼装。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'width': {'type': 'integer', 'description': '新画布目标宽度（像素；省略则保持原宽）。'},
                    'height': {'type': 'integer', 'description': '新画布目标高度（像素；省略则保持原高）。'},
                    'delta_width': {'type': 'integer', 'description': '相对宽度增量像素（如 +120）。'},
                    'delta_height': {'type': 'integer', 'description': '相对高度增量像素（如 +140 表示加高 140px）。'},
                    'anchor': {
                        'type': 'string',
                        'enum': ['top', 'center', 'bottom', 'left', 'right', 'topLeft', 'topRight', 'bottomLeft', 'bottomRight'],
                        'description': '原内容锚点（默认 top，向下加高时顶部标题与主体自然保持原位）。',
                    },
                    'extend_background': {'type': 'boolean', 'description': '是否自动无缝延展底层背景图层填满新画布（默认 true）。'},
                    'extension_color': {'type': 'string', 'description': '画布底色：transparent/white/black/#rrggbb（默认 transparent）。'},
                },
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._resize_canvas,
        ))

        self._add(ToolSpec(
            name='adjust_layer_color',
            description='非破坏调色与纯色/渐变填充：修改已有调整层，或新建曲线/色阶/色相饱和度/色彩平衡调整层，或新建纯色(solidColor)/渐变(gradient)背景填充层。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'layer': {'description': '已有调整层的 ID 或名称；若新建调整/填充层可省略。'},
                    'create_kind': {
                        'type': 'string',
                        'enum': ['curves', 'levels', 'hueSaturation', 'colorBalance', 'exposure', 'brightnessContrast', 'solidColor', 'gradient'],
                        'description': '新建类型：调色层或纯色(solidColor)/渐变(gradient)填充层。',
                    },
                    'clip_to_layer': {'description': '可选，新建调整层时选中该目标图层并剪贴到其上方。'},
                    'params': {'type': 'object', 'description': '参数，例如纯色 {"color": "#1a2f23"}、渐变 {"from": "#0f2027", "to": "#2c5364", "angle": 90} 或曲线 {"points": [[0,0],[128,155],[255,255]]}。'},
                },
                'required': ['params'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._adjust_layer_color,
        ))

        self._add(ToolSpec(
            name='replace_smart_object',
            description='替换智能对象图层的内部图像内容，完整保留原有位置、缩放、旋转变换与蒙版。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'layer': {'description': '智能对象图层的 ID 或名称。'},
                    'replacement_path': {'type': 'string', 'description': '替换图片文件路径。'},
                },
                'required': ['layer', 'replacement_path'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._replace_smart_object,
        ))

        self._add(ToolSpec(
            name='set_layer_props',
            description='修改图层的名称、显隐、不透明度、混合模式，或对其执行非破坏位移/缩放/旋转变换。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'layer': {'description': '图层 ID 或名称。'},
                    'name': {'type': 'string'},
                    'visible': {'type': 'boolean'},
                    'opacity': {'type': 'number', 'description': '0 到 1 之间，或 0~100 百分比（>1 自动按百分比换算）。'},
                    'blend': {'type': 'string', 'description': '混合模式，例如 normal、multiply、screen、overlay。'},
                    'transform': {
                        'type': 'object',
                        'properties': {
                            'dx': {'type': 'number', 'description': '水平位移像素（右正左负）。'},
                            'dy': {'type': 'number', 'description': '垂直位移像素（下正上负）。'},
                            'scaleX': {'type': 'number', 'description': '水平缩放百分比（100=原尺寸，如放大15%传115，缩小15%传85；传0.1~5.0倍率会自动×100换算）。'},
                            'scaleY': {'type': 'number', 'description': '垂直缩放百分比（100=原尺寸，如放大15%传115，缩小15%传85；传0.1~5.0倍率会自动×100换算）。'},
                            'rotate': {'type': 'number', 'description': '旋转角度（度）。'},
                        },
                    },
                },
                'required': ['layer'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._set_layer_props,
        ))

        self._add(ToolSpec(
            name='apply_preset_action',
            description='执行 P一下 内置的动作预设（来自 app/profile/actions.json，如“当前选区 · 填充到新层”“细化并去边色 · 蒙版副本”）。',
            input_schema={
                'type': 'object',
                'properties': {
                    'action_name': {'type': 'string', 'description': '动作名称，可通过 list_presets 查看。'},
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'selection_channel': {'type': 'string', 'description': '可选，执行前先从 Alpha 通道载入选区。'},
                },
                'required': ['action_name'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._apply_preset_action,
        ))

        self._add(ToolSpec(
            name='retouch_region',
            description='移除杂物/瑕疵：在指定像素矩形或椭圆区域（或直接复用当前画布选区）执行内容识别填充，强制输出到独立修复图层，不破坏原图。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'rect': {
                        'type': 'array',
                        'items': {'type': 'integer'},
                        'minItems': 4,
                        'maxItems': 4,
                        'description': '待修复区域 [x, y, width, height]；若当前画布已有选区可省略以直接复用选区。',
                    },
                    'ellipse': {'type': 'boolean', 'description': '是否使用椭圆选区（默认 true，边缘更自然）。'},
                    'feather': {'type': 'number', 'description': '选区羽化像素（默认 2）。'},
                    'color_adaptation': {'type': 'string', 'enum': ['none', 'default', 'high', 'veryHigh']},
                },
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._retouch_region,
        ))

        self._add(ToolSpec(
            name='command_batch',
            description='受控事务批处理：按顺序一次性执行多条 PhotoCraft 引擎命令（先通过 command_search 查准 ID 与参数），减少调用轮次。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'label': {'type': 'string', 'description': '用于快照与撤销记录的中文操作说明。'},
                    'commands': {
                        'type': 'array',
                        'minItems': 1,
                        'maxItems': 64,
                        'items': {
                            'type': 'object',
                            'properties': {
                                'id': {'type': 'string'},
                                'params': {'type': 'object'},
                            },
                            'required': ['id'],
                        },
                    },
                },
                'required': ['commands'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._command_batch,
        ))

        self._add(ToolSpec(
            name='batch_export',
            description='批量交付出图：按单画布多尺寸预设、多画板、标记图层（导出:）或图像切片导出 sRGB 位图，并自动核验尺寸、透明度与 ICC 色彩配置。',
            input_schema={
                'type': 'object',
                'properties': {
                    'sources': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'description': '输入设计稿路径列表；实时画布模式可省略以直接导出当前画布。'},
                    'output_dir': {'type': 'string', 'description': '输出父目录（每次自动新建带时间戳的交付文件夹）。'},
                    'mode': {'type': 'string', 'enum': ['document', 'layers', 'slices', 'assets']},
                    'scales': {'type': 'string', 'description': '素材倍率（用于 layers/slices/assets），如 "1,2"。'},
                    'prefix': {'type': 'string', 'description': '素材文件名前缀。'},
                    'protect_text': {'type': 'boolean', 'description': '默认核对整稿和画板文字，保护单画布裁切。仅有意裁字时设为 false。'},
                    'recipe_path': {'type': 'string', 'description': '自定义尺寸预设 JSON 路径，默认使用 tools/batch_recipe.json。'},
                },
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._batch_export,
        ))

        self._add(ToolSpec(
            name='template_batch',
            description='多画板批量套版：按 CSV 文件或内联行数据批量替换 .pcraft 模板中的 {{字段}} 文字与智能对象，输出可编辑源稿、成品图与溢出告警清单。',
            input_schema={
                'type': 'object',
                'properties': {
                    'template_path': {'type': 'string', 'description': '含 {{字段}} 占位图层的 .pcraft 模板路径。'},
                    'csv_path': {'type': 'string', 'description': 'UTF-8 CSV 文件路径（与 rows 二选一）。'},
                    'rows': {
                        'type': 'array',
                        'items': {'type': 'object'},
                        'description': '内联数据行数组（每行含 name 与模板字段，与 csv_path 二选一）。',
                    },
                    'output_dir': {'type': 'string', 'description': '输出父目录。'},
                    'fit': {'type': 'string', 'enum': ['contain', 'cover']},
                },
                'required': ['template_path'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._template_batch,
        ))

        self._add(ToolSpec(
            name='package_links',
            description='将含外部链接素材的设计稿打包为可搬移的 .pcraft + Links 交接包（支持同时重链断链素材）。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '源稿路径。'},
                    'output_dir': {'type': 'string', 'description': '输出交接目录。'},
                    'relinks': {
                        'type': 'array',
                        'items': {
                            'type': 'object',
                            'properties': {
                                'layer_id': {'type': 'integer'},
                                'file_path': {'type': 'string'},
                            },
                            'required': ['layer_id', 'file_path'],
                        },
                        'description': '可选重链映射列表。',
                    },
                },
                'required': ['document_path'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._package_links,
        ))

        self._add(ToolSpec(
            name='place_generated_layer',
            description='调用外部低价开源生图 API（如硅基流动 Kolors / Qwen-Image）生成素材或主体，自动适配画布/选区尺寸、支持一键去白底抠图与隐藏旧主体层，置入独立可编辑图层。',
            input_schema={
                'type': 'object',
                'properties': {
                    'prompt': {'type': 'string', 'description': '生图提示词（建议描述主体、视角、柔和光影）。'},
                    'document_path': {'type': 'string', 'description': '目标设计稿路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'layer_name': {'type': 'string', 'description': '新图层名称（默认 AI生成素材）。'},
                    'rect': {
                        'type': 'array',
                        'items': {'type': 'integer'},
                        'minItems': 4,
                        'maxItems': 4,
                        'description': '可选目标放置区域 [x, y, width, height]；省略时自动居中适配画布约 65% 高度。',
                    },
                    'remove_background': {'type': 'boolean', 'description': '是否自动用四角魔棒抠出独立主体透明底（默认 true；画全屏背景时设 false）。'},
                    'hide_layer': {'type': ['integer', 'string'], 'description': '可选同时隐藏的旧主体图层 ID 或名称（如 "商品原图"）。'},
                    'size': {'type': 'string', 'description': '生成分辨率，例如 1024x1024。'},
                    'scale': {'type': 'number', 'description': '可选显式置入缩放百分比；省略时按画布或 rect 自动计算。'},
                },
                'required': ['prompt'],
                'additionalProperties': False,
            },
            risk='confirm_required',
            handler=self._place_generated_layer,
        ))

        self._add(ToolSpec(
            name='generative_fill',
            description='生成式填充与多版本切换（PS-62）：在指定矩形区域（或直接复用当前画布选区）生成内容或移除杂物，支持参考图约束与多版本（1~3个可切换独立图层）；选区外像素逐一保持不变。未配置生图 API 时自动退回非破坏内容识别填充。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'rect': {
                        'type': 'array',
                        'items': {'type': 'integer'},
                        'minItems': 4,
                        'maxItems': 4,
                        'description': '目标填充区域 [x, y, width, height]；若当前画布已有选区可省略以直接复用选区。',
                    },
                    'prompt': {'type': 'string', 'description': '填充提示词；留空表示自然移除并补全背景。'},
                    'variants': {'type': 'integer', 'description': '生成候选版本数量（1~3，默认 1），多版本以可切换独立图层保存。'},
                    'reference_image_path': {'type': 'string', 'description': '可选参考图路径，用于风格或材质约束。'},
                    'feather': {'type': 'number', 'description': '选区蒙版羽化像素（默认 2）。'},
                    'remove_background': {'type': 'boolean', 'description': '是否自动去白底抠主体（满幅海报/整图背景请传 false；省略时按区域占比与提示词智能判定）。'},
                    'engine': {'type': 'string', 'enum': ['auto', 'api', 'content_aware'], 'description': 'auto 优先外部生图编辑 API，未配置则用内置内容识别填充。'},
                },
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._generative_fill,
        ))

        self._add(ToolSpec(
            name='generative_expand',
            description='生成式扩图（PS-62）：按目标宽高与锚点扩展画布，保留原图层完整不动，仅对新增外延区域生成/填充独立扩展层，方便对照检查与继续编辑。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'width': {'type': 'integer', 'description': '扩图后的目标宽度（须大于等于原宽）。'},
                    'height': {'type': 'integer', 'description': '扩图后的目标高度（须大于等于原高）。'},
                    'anchor': {
                        'type': 'string',
                        'enum': ['center', 'top', 'bottom', 'left', 'right', 'topLeft', 'topRight', 'bottomLeft', 'bottomRight'],
                        'description': '原图在新画布中的锚点位置（默认 center）。',
                    },
                    'prompt': {'type': 'string', 'description': '可选外延场景描述提示词。'},
                    'engine': {'type': 'string', 'enum': ['auto', 'api', 'content_aware']},
                },
                'required': ['width', 'height'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._generative_expand,
        ))

        self._add(ToolSpec(
            name='semantic_matte',
            description='语义主体抠图、去背景与天空蒙版/替换。主体抠图从原层对比本地候选，只提交一个可编辑蒙版。可用 visual_review 做语义验收。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'target': {'type': 'string', 'enum': ['subject', 'remove_background', 'sky'], 'description': '抠取目标：subject 主体、remove_background 去背景、sky 语义天空。'},
                    'layer': {'description': '可选，指定目标图层 ID 或名称。'},
                    'refine_radius': {'type': 'number', 'description': '细化边缘智能半径（默认 4，0 表示不额外细化）。'},
                    'decontaminate': {'type': 'boolean', 'description': '只对像素副本执行去边色，智能对象保留原始内容。'},
                    'decontaminate_amount': {'type': 'number', 'minimum': 0, 'maximum': 100, 'description': '去边色强度 0~100（默认 75）。'},
                    'visual_review': {'type': 'boolean', 'description': '使用已配置的视觉模型比较原片和候选拼图。仅在允许发送原图层预览时启用。'},
                    'sky_threshold': {'type': 'integer', 'description': 'target=sky 时的阈值 0~100（默认 50）。'},
                    'replace_sky_path': {'type': 'string', 'description': '可选，target=sky 时将此天空图作为带天空蒙版的独立智能对象置入。'},
                },
                'required': ['target'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._semantic_matte,
        ))

        self._add(ToolSpec(
            name='upscale_document',
            description='高保真超分辨率放大（PS-63）：按倍率或目标尺寸无损快照放大文档（默认 Preserve Details 2.0 重采样 + 可选轻度细节锐化），随时可一键回退原图。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'scale': {'type': 'number', 'description': '放大倍率（例如 2.0；与 width/height 二选一）。'},
                    'width': {'type': 'integer', 'description': '目标宽度（像素）。'},
                    'height': {'type': 'integer', 'description': '目标高度（像素）。'},
                    'method': {'type': 'string', 'enum': ['preserveDetails', 'lanczos', 'bicubicSmoother', 'bicubicSharper'], 'description': '重采样算法（默认 preserveDetails）。'},
                    'sharpen_amount': {'type': 'number', 'description': '可选放大后细节锐化强度 0~200（默认 0 不额外锐化）。'},
                },
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._upscale_document,
        ))

        self._add(ToolSpec(
            name='smart_relight_and_grade',
            description='智能光色与风格调色（PS-63）：以 100% 可回改调整层（LUT/曲线/曝光/色相/滤镜）一键应用电商提亮、暖调胶片、冷灰棚拍、低光提暗保亮或自定义光色，支持剪贴到指定主体层与强度调节。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '稿件路径；实时画布模式可省略。'},
                    'output_path': {'type': 'string', 'description': '可选另存路径。'},
                    'style': {
                        'type': 'string',
                        'enum': ['ecommerce_bright', 'warm_film', 'cool_studio', 'shadow_recovery', 'teal_orange', 'custom'],
                        'description': '预设光色风格，或 custom 自定义参数。',
                    },
                    'clip_to_layer': {'description': '可选，剪贴到指定主体图层 ID 或名称（不改背景）。'},
                    'strength': {'type': 'number', 'description': '整体效果强度 0.1~1.0（通过调整层不透明度实现，默认 1.0）。'},
                    'custom_lut': {'type': 'string', 'enum': ['warm', 'cool', 'tealOrange', 'bleachBypass', 'fadedFilm', 'dayForNight', 'monoContrast', 'crossProcess']},
                    'custom_exposure': {'type': 'number', 'description': '自定义曝光补偿（-5~5）。'},
                    'custom_saturation': {'type': 'number', 'description': '自定义饱和度（-100~100）。'},
                },
                'required': ['style'],
                'additionalProperties': False,
            },
            risk='editable_write',
            handler=self._smart_relight_and_grade,
        ))

        self._add(ToolSpec(
            name='manage_brand_kit',
            description='管理品牌视觉规范与设计记忆（主/辅字体、品牌色板、视觉调性、常用渠道尺寸与文案禁忌），保存后会在后续设计会话中自动遵循。',
            input_schema={
                'type': 'object',
                'properties': {
                    'action': {'type': 'string', 'enum': ['get', 'list', 'upsert', 'set_active', 'delete']},
                    'name': {'type': 'string', 'description': '品牌/店铺规范名称。'},
                    'primary_font': {'type': 'string'},
                    'secondary_font': {'type': 'string'},
                    'colors': {'type': 'array', 'items': {'type': 'string'}},
                    'tone': {'type': 'string'},
                    'export_sizes': {'type': 'array', 'items': {'type': 'string'}},
                    'rules': {'type': 'array', 'items': {'type': 'string'}},
                },
                'required': ['action'],
                'additionalProperties': False,
            },
            risk='safe',
            handler=self._manage_brand_kit,
        ))

        self._add(ToolSpec(
            name='snapshot_undo',
            description='查看本次会话的操作快照列表，或一键回退画布。重要：每个写工具返回的 snapshot_id 都是「该工具执行之前」的画布状态；若只需撤销刚才最近一步修改，请直接省略 snapshot_id（切勿传入更早步骤的 snapshot_id，否则会把更早完成的图层一并撤销）。',
            input_schema={
                'type': 'object',
                'properties': {
                    'document_path': {'type': 'string', 'description': '仅查看或回退指定磁盘稿件的快照。'},
                    'action': {'type': 'string', 'enum': ['list', 'undo'], 'description': 'list 查看快照，undo 回退。'},
                    'snapshot_id': {'type': 'string', 'description': '可选，指定回退到该快照记录的「执行前」状态；仅撤销上一步时请务必省略此参数。'},
                },
                'required': ['action'],
                'additionalProperties': False,
            },
            risk='safe',
            handler=self._snapshot_undo,
        ))

    # ------------------------------------------------------------------
    # 工具实现
    # ------------------------------------------------------------------
    def _engine_status(self, _args: dict[str, Any]) -> dict[str, Any]:
        status = self.backend.status()
        status['models'] = {
            'preset': self.config.provider_preset,
            'planner': self.config.planner.public_dict(),
            'vision': self.config.vision.public_dict(),
            'image_gen': self.config.image_gen.public_dict(),
        }
        return status

    def _doc_summary(self, args: dict[str, Any]) -> dict[str, Any]:
        doc = self.backend.inspect(args.get('document_path'))
        if 'query' in args or 'offset' in args:
            return layer_page(doc, args.get('query', ''), args.get('offset', 0))
        return doc

    def _render_preview(self, args: dict[str, Any]) -> dict[str, Any]:
        region_raw = args.get('region')
        region = tuple(int(v) for v in region_raw) if region_raw else None
        max_side = int(args.get('max_side') or self.config.preview_max_side)
        return self.backend.render_preview_png(
            document_path=args.get('document_path'),
            max_side=max_side,
            region=region,
        )

    def _canvas_observe(self, args: dict[str, Any]) -> dict[str, Any]:
        question = str(args['question']).strip()
        locate = bool(args.get('locate_boxes', False))
        max_side = int(args.get('max_side') or self.config.preview_max_side)
        rendered = self.backend.render_preview_png(
            document_path=args.get('document_path'),
            max_side=max_side,
        )
        scope = write_scope.get()
        vision = self.model_client.vision_inspect(
            png_base64=rendered['png_base64'],
            question=question,
            width=rendered.get('width'),
            height=rendered.get('height'),
            locate_boxes=locate,
            cancel_event=scope.control if scope else None,
        )
        # 若原图做了缩放，把预览像素坐标自动映射回原图坐标系
        src_size = rendered.get('source_size')
        if locate and src_size and rendered.get('width') and rendered.get('height') and vision.get('pixel_boxes'):
            sx = src_size[0] / float(rendered['width'])
            sy = src_size[1] / float(rendered['height'])
            for box in vision['pixel_boxes']:
                x, y, w, h = box['rect']
                box['document_rect'] = [round(x * sx), round(y * sy), max(1, round(w * sx)), max(1, round(h * sy))]
        return {
            'model': vision['model'],
            'preview_size': [rendered.get('width'), rendered.get('height')],
            'source_size': src_size,
            'analysis': vision['analysis'],
            'pixel_boxes': vision.get('pixel_boxes', []),
            '_vision_usage': {'model': vision['model'], 'usage': vision.get('usage')},
        }

    def _command_search(self, args: dict[str, Any]) -> dict[str, Any]:
        return self.backend.search_commands(str(args.get('query', '')), int(args.get('limit', 15)))

    def _check_fonts(self, args: dict[str, Any]) -> dict[str, Any]:
        src, is_temp = self.backend.materialize_document_path(args.get('document_path'))
        try:
            total, affected, unlocated = font_check.inspect_fonts(self.backend.editor, src)
        finally:
            if is_temp:
                src.unlink(missing_ok=True)
        return {
            'document': args.get('document_path') or ('(实时画布)' if is_temp else str(src)),
            'synced_from_live_canvas': is_temp,
            'total_text_layers': total,
            'missing_count': len(affected),
            'affected_layers': [
                {
                    'path': list(path),
                    'layer_id': layer_id,
                    'visible': visible,
                    'missing_fonts': families,
                }
                for path, layer_id, visible, families in affected
            ],
            'unlocated_missing_fonts': unlocated,
        }

    def _check_links(self, args: dict[str, Any]) -> dict[str, Any]:
        src, is_temp = self.backend.materialize_document_path(args.get('document_path'))
        try:
            assets = link_handoff.inspect_links(self.backend.editor, src)
        finally:
            if is_temp:
                src.unlink(missing_ok=True)
        broken = [item for item in assets if item['issue']]
        return {
            'document': args.get('document_path') or ('(实时画布)' if is_temp else str(src)),
            'synced_from_live_canvas': is_temp,
            'source_count': len(assets),
            'broken_count': len(broken),
            'assets': assets,
        }

    def _probe_type_info_readonly(self, doc_path: str | None, layer_id: Any) -> dict[str, Any]:
        """只读获取文字图层的 type.info（pxPerPt、字体、颜色、bounds），不修改原文档、不创建快照。"""
        try:
            if self.backend._should_use_bridge(doc_path) and self.backend._bridge is not None:
                res = self.backend._bridge.call('engine.execute', {
                    'command': 'type.info',
                    'params': {'layer': layer_id},
                })
                return res if isinstance(res, dict) else {}
            if doc_path:
                src = resolve_user_path(doc_path, must_exist=True)
                items = self.backend.editor.edit(src, [('type.info', {'layer': layer_id})])
                if items and isinstance(items[-1].get('result'), dict):
                    return items[-1]['result']
        except Exception:
            pass
        return {}

    def _probe_doc_type_defaults(
        self,
        doc_path: str | None,
        layers: list[dict[str, Any]],
        preferred_layer_id: Any = None,
    ) -> tuple[float, str | None, str | None]:
        """探测文档当前文字排版的 (pxPerPt, 默认中文字体, 默认文字色 #rrggbb)。"""
        target_id = preferred_layer_id
        if target_id is None:
            for l in layers:
                if isinstance(l, dict) and str(l.get('kind') or '') == 'Type' and l.get('id') is not None:
                    target_id = l['id']
                    break
        if target_id is None:
            return 1.0, None, None
        ti = self._probe_type_info_readonly(doc_path, target_id)
        px_per_pt = float(ti.get('pxPerPt') or 1.0)
        if px_per_pt <= 0:
            px_per_pt = 1.0
        font: str | None = None
        color_hex: str | None = None
        runs = ti.get('runs') or []
        if runs and isinstance(runs[0], dict):
            st = runs[0].get('style') or {}
            if isinstance(st, dict):
                if st.get('font_family'):
                    font = str(st['font_family'])
                col = st.get('color')
                if isinstance(col, dict) and isinstance(col.get('c'), list) and len(col['c']) >= 3:
                    r, g, b = [max(0, min(255, round(float(v) * 255))) for v in col['c'][:3]]
                    color_hex = f'#{r:02x}{g:02x}{b:02x}'
        return px_per_pt, font, color_hex

    def _edit_text_layer(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_path = args.get('document_path')
        layer = args['layer']
        pre_info = self.backend.inspect(doc_path)
        doc_w, doc_h = int(pre_info['width']), int(pre_info['height'])
        pre_layers = pre_info.get('layers') or []
        entry, parents = find_layer(pre_layers, layer)
        if not entry or entry.get('id') is None:
            raise ValueError(f'找不到图层「{layer}」，请重新读取文档。')
        resolved_ref = entry['id']
        board = next((p for p in reversed(parents) if p.get('artboard')), None)
        frame = board['artboard']['rect'] if board else [0, 0, doc_w, doc_h]
        x0, _, frame_w, _ = frame

        px_per_pt = 1.0
        if args.get('size_px') is not None or args.get('size') is not None:
            px_per_pt, _, _ = self._probe_doc_type_defaults(doc_path, pre_layers, preferred_layer_id=resolved_ref)

        commands: list[tuple[str, dict[str, Any]]] = [
            ('layer.select', {'layer': resolved_ref}),
            ('channel.target.composite', {}),
        ]
        if 'text' in args:
            commands.append(('type.edit', {'layer': resolved_ref, 'text': str(args['text'])}))
        style: dict[str, Any] = {'layer': resolved_ref}
        if args.get('font'):
            style['font'] = str(args['font'])
        if args.get('size_px') is not None:
            style['size'] = round(max(1.0, float(args['size_px']) / px_per_pt), 2)
        elif args.get('size') is not None:
            style['size'] = float(args['size'])
        if 'bold' in args and args['bold'] is not None:
            is_bold = bool(args['bold'])
            style['weight'] = 700 if is_bold else 400
            style['fauxBold'] = is_bold
        if args.get('color'):
            style['color'] = str(args['color'])
        if args.get('align'):
            style['align'] = str(args['align'])
        if len(style) > 1:
            commands.append(('type.setStyle', style))

        want_center_h = args.get('center_horizontal')
        if want_center_h is None and str(args.get('align') or '').lower() == 'center':
            want_center_h = True
        dx = int(round(float(args.get('dx') or 0)))
        dy = int(round(float(args.get('dy') or 0)))

        def position_commands(vertical: int) -> list[tuple[str, dict[str, Any]]]:
            steps = []
            horizontal = dx
            if want_center_h:
                # 引擎只提供相对整张画布的居中，补上画板中心与画布中心的差值。
                steps.append(('layer.align.horizontalCenters', {'to': 'canvas'}))
                horizontal += round(x0 + (frame_w - doc_w) / 2)
            if horizontal or vertical:
                steps.append(('layer.translate', {'layer': resolved_ref, 'dx': horizontal, 'dy': vertical}))
            return steps

        commands.extend(position_commands(dy))
        commands.append(('type.info', {'layer': resolved_ref}))

        exec_res = self.backend.execute_commands(
            commands,
            document_path=doc_path,
            output_path=args.get('output_path'),
            snapshot_label=f'修改文字图层 {layer}',
        )

        # 读取真实排版结果：自动防溢出缩字号（解决 300DPI pt/px 误传 72pt 爆框切边）+ 可选纵向定位
        target_doc = exec_res.get('output') if exec_res['mode'] == 'headless' else None
        type_details = _last_type_info(exec_res)

        auto_fitted = False
        if (
            bool(args.get('auto_fit', True))
            and frame_w > 0
            and isinstance(type_details.get('bounds'), list)
            and len(type_details['bounds']) == 4
        ):
            cur_w = float(type_details['bounds'][2] - type_details['bounds'][0])
            scale = (frame_w * 0.86) / cur_w if cur_w > frame_w * 0.90 else 1.0
            # 框内文字可能已被截掉，此时可见宽度仍在画板内。单行、单样式时按实际排入的字数估算。
            lines = type_details.get('lines') or []
            text = str(type_details.get('text') or '').rstrip()
            if (
                _box_overflow(type_details) and len(lines) == 1 and len(text.splitlines()) == 1
                and len(type_details.get('runs') or []) == 1 and lines[0].get('end', 0) > 0
            ):
                scale = min(scale, 0.96 * lines[0]['end'] / len(text))
            if scale < 1:
                runs = type_details.get('runs') or []
                cur_pt = None
                if runs and isinstance(runs[0], dict):
                    cur_pt = (runs[0].get('style') or {}).get('size_pt')
                if cur_pt is None and 'size' in style:
                    cur_pt = style['size']
                if cur_pt and float(cur_pt) > 1.0:
                    fit_pt = round(max(1.0, float(cur_pt) * scale), 2)
                    fit_cmds: list[tuple[str, dict[str, Any]]] = [
                        ('layer.select', {'layer': resolved_ref}),
                        ('type.setStyle', {'layer': resolved_ref, 'size': fit_pt}),
                    ]
                    if want_center_h:
                        fit_cmds.extend(position_commands(0))
                    fit_cmds.append(('type.info', {'layer': resolved_ref}))
                    fit_res = self.backend.execute_commands(
                        fit_cmds,
                        document_path=target_doc,
                        output_path=target_doc,
                        continue_snapshot=exec_res.get('snapshot_id'),
                    )
                    type_details = _last_type_info(fit_res)
                    auto_fitted = bool(type_details)

        if args.get('y') is not None and isinstance(type_details.get('bounds'), list) and len(type_details['bounds']) == 4:
            cur_top = float(type_details['bounds'][1])
            delta_y = int(round(float(args['y']) - cur_top))
            if abs(delta_y) >= 1:
                adj = self.backend.execute_commands(
                    [
                        ('layer.select', {'layer': resolved_ref}),
                        ('layer.translate', {'layer': resolved_ref, 'dx': 0, 'dy': delta_y}),
                        ('type.info', {'layer': resolved_ref}),
                    ],
                    document_path=target_doc,
                    output_path=target_doc,
                    continue_snapshot=exec_res.get('snapshot_id'),
                )
                type_details = _last_type_info(adj)

        visual = {}
        scope = write_scope.get()
        if scope and scope.auto_layout and target_doc and doc_path:
            if any(not p.get('visible', True) or p.get('opacity') == 0 for p in (*parents, entry)):
                raise ValueError('文字层或父组不可见，取消暂存修改。')
            # 隐去原文字层再测量。直接拿旧版文字作底图会把旧字消失误判为新字可见。
            canvas = (doc_w, doc_h)
            with tempfile.TemporaryDirectory(prefix='pyixia-layout-') as folder:
                hidden = Path(folder) / 'background.pcraft'
                self.backend.editor.edit(Path(target_doc), [
                    ('layer.setProps', {'layer': resolved_ref, 'visible': False}),
                ], hidden)
                background = Preview.render(self.backend, str(hidden), canvas, subjects=_subject_layers(pre_layers))

            def move(dx, dy):
                response = self.backend.execute_commands([
                    ('layer.select', {'layer': resolved_ref}),
                    ('layer.translate', {'layer': resolved_ref, 'dx': dx, 'dy': dy}),
                    ('type.info', {'layer': resolved_ref}),
                ], document_path=target_doc, output_path=target_doc, continue_snapshot=exec_res.get('snapshot_id'))
                return _last_type_info(response)

            expected_copy = args.get('text', type_details.get('text'))
            type_details, visual['visual_review'] = verify_layout(
                background, lambda: Preview.render(self.backend, target_doc, canvas),
                type_details, resolved_ref, frame, lambda box: bool(_text_conflicts(pre_layers, resolved_ref, box)),
                move, lambda info: _text_warnings(info, expected_copy, frame, board.get('name') if board else None))

        expected = str(args['text']) if 'text' in args else None
        warnings = _text_warnings(type_details, expected, frame, board.get('name') if board else None)
        warnings.extend(_text_conflicts(pre_layers, resolved_ref, type_details.get('bounds')))
        if any(not p.get('visible', True) or p.get('opacity') == 0 for p in (*parents, entry)):
            warnings.append('文字层或父组不可见，请确认显隐和不透明度后重新检查文字层。')
        return {
            'mode': exec_res['mode'],
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            **visual,
            'layer_id': resolved_ref,
            'layer_name': entry.get('name'),
            'artboard': {'name': board.get('name'), 'rect': frame} if board else None,
            'text': type_details.get('text'),
            'bounds': type_details.get('bounds'),
            'canvas_size': [doc_w, doc_h] if (doc_w and doc_h) else None,
            'px_per_pt': type_details.get('pxPerPt', px_per_pt),
            'auto_fitted': auto_fitted,
            'verification_warnings': warnings,
        }

    def _create_text_layer(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_path = args.get('document_path')
        text = str(args['text']).strip()
        if not text:
            raise ValueError('text 不能为空。')

        info = self.backend.inspect(doc_path)
        doc_w, doc_h = int(info['width']), int(info['height'])
        layers = info.get('layers') or []
        existing_names = _collect_all_layer_names(layers)
        raw_name = str(args.get('layer_name') or text[:16]).strip() or '文字图层'
        layer_name = _unique_layer_name(raw_name, existing_names)

        px_per_pt, inherited_font, inherited_color = self._probe_doc_type_defaults(doc_path, layers)
        font = str(args['font']).strip() if args.get('font') else (
            inherited_font or ('PingFang SC' if sys.platform == 'darwin' else 'Noto Sans CJK SC')
        )
        color = str(args['color']).strip() if args.get('color') else (inherited_color or '#1E3329')
        align = str(args.get('align') or 'center')
        position = str(args.get('position') or ('custom' if args.get('y') is not None else 'bottom'))
        margin = max(8.0, float(args.get('margin', 44.0)))
        center_h = bool(args.get('center_horizontal', args.get('x') is None))

        size_px_req = float(args['size_px']) if args.get('size_px') is not None else None
        if size_px_req is not None:
            size_pt = round(max(1.0, size_px_req / px_per_pt), 2)
        elif args.get('size') is not None:
            size_pt = max(1.0, float(args['size']))
        else:
            size_px_req = max(18.0, min(32.0, round(min(doc_w, doc_h) * 0.036)))
            size_pt = round(max(1.0, size_px_req / px_per_pt), 2)

        x_pos = float(args['x']) if args.get('x') is not None else (doc_w / 2.0)
        if args.get('y') is not None:
            y_pos = float(args['y'])
        elif position == 'top':
            y_pos = margin + (size_px_req or size_pt * px_per_pt)
        elif position == 'center':
            y_pos = doc_h / 2.0
        else:
            y_pos = max(margin, doc_h - margin)

        commands: list[tuple[str, dict[str, Any]]] = []
        # 选定最顶层图层再新建文字，确保文字稳稳落在最上方不被遮挡或剪贴
        top_id = next((l.get('id') for l in layers if isinstance(l, dict) and l.get('id') is not None), None)
        if top_id is not None:
            commands.append(('layer.select', {'layer': top_id}))
        commands.append(('channel.target.composite', {}))
        create_params: dict[str, Any] = {
            'x': round(x_pos, 1),
            'y': round(y_pos, 1),
            'text': text,
            'name': layer_name,
            'font': font,
            'size': size_pt,
            'color': color,
            'align': align,
        }
        if args.get('bold'):
            create_params['weight'] = 700
            create_params['fauxBold'] = True
        commands.append(('type.create', create_params))
        if center_h:
            commands.append(('layer.align.horizontalCenters', {'to': 'canvas'}))
        commands.append(('type.info', {}))

        exec_res = self.backend.execute_commands(
            commands,
            document_path=doc_path,
            output_path=args.get('output_path'),
            snapshot_label=f'新建文字图层：{layer_name}',
        )

        target_doc = exec_res.get('output') if exec_res['mode'] == 'headless' else None
        type_details = _last_type_info(exec_res)

        new_layer_id = type_details.get('layer')
        real_px_per_pt = float(type_details.get('pxPerPt') or px_per_pt or 1.0)
        bounds = type_details.get('bounds') if isinstance(type_details.get('bounds'), list) else None

        # 根据实际字形同时校准 DPI 和横纵空间。避免校准 DPI 后跳过防溢出。
        requested_pt = max(1.0, size_px_req / real_px_per_pt) if size_px_req is not None else size_pt
        eff_size_pt = round(requested_pt, 2)
        if bounds and len(bounds) == 4:
            width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
            max_h = doc_h - margin if position in ('top', 'bottom') else doc_h
            if width > 0 and height > 0 and max_h > 0:
                limit_pt = size_pt * min(doc_w * 0.90 / width, max_h / height)
                if eff_size_pt > limit_pt:
                    eff_size_pt = round(max(1.0, limit_pt * 0.98), 2)

        def calibrate(steps: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
            if new_layer_id is not None:
                steps.insert(0, ('layer.select', {'layer': new_layer_id}))
            steps.append(('type.info', {}))
            response = self.backend.execute_commands(
                steps, document_path=target_doc, output_path=target_doc, continue_snapshot=exec_res.get('snapshot_id'),
            )
            return _last_type_info(response)

        if eff_size_pt != size_pt and type_details:
            steps = [('type.setStyle', {'size': eff_size_pt})]
            if center_h:
                steps.append(('layer.align.horizontalCenters', {'to': 'canvas'}))
            type_details = calibrate(steps)
            bounds = type_details.get('bounds')

        # type.create 的坐标是排版锚点。用实测可见边界兑现用户指定的左、上坐标。
        if bounds and len(bounds) == 4:
            left, top, right, bottom = bounds
            dx = round(x_pos - left) if args.get('x') is not None and not center_h else 0
            dy = 0
            if args.get('y') is not None:
                dy = round(y_pos - top)
            elif position == 'bottom':
                dy = round(doc_h - margin - bottom)
            elif position == 'top':
                dy = round(margin - top)
            elif position == 'center':
                dy = round((doc_h - top - bottom) / 2)
            if dx or dy:
                type_details = calibrate([('layer.translate', {'dx': dx, 'dy': dy})])
                bounds = type_details.get('bounds')

        visual = {}
        scope = write_scope.get()
        if scope and scope.auto_layout and target_doc and doc_path:
            if any(node.get('artboard') for node in layers):
                raise ValueError('多画板稿请指定画板与文字位置，已取消自动排版。')
            if type(new_layer_id) is not int or not bounds or len(bounds) != 4:
                raise ValueError('未能读取新文字层，已取消自动排版。')
            canvas = (doc_w, doc_h)
            background = Preview.render(self.backend, doc_path, canvas, subjects=_subject_layers(layers))

            frame = [0, 0, doc_w, doc_h]
            type_details, visual['visual_review'] = verify_layout(
                background, lambda: Preview.render(self.backend, target_doc, canvas),
                type_details, new_layer_id, frame, lambda box: bool(_text_conflicts(layers, new_layer_id, box)),
                lambda dx, dy: calibrate([('layer.translate', {'dx': dx, 'dy': dy})]),
                lambda info: _text_warnings(info, text, frame))
            bounds = type_details['bounds']

        return {
            **visual,
            'mode': exec_res['mode'],
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'layer_id': new_layer_id,
            'layer_name': layer_name,
            'text': type_details.get('text'),
            'auto_fitted': eff_size_pt < round(requested_pt, 2),
            'verification_warnings': (
                _text_warnings(type_details, text, [0, 0, doc_w, doc_h])
                + _text_conflicts(layers, new_layer_id, bounds)
            ),
            'font_used': font,
            'color_used': color,
            'size_pt': eff_size_pt,
            'size_px_effective': round(eff_size_pt * real_px_per_pt, 1),
            'px_per_pt': real_px_per_pt,
            'bounds': bounds,
            'canvas_size': [doc_w, doc_h],
        }

    def _resize_canvas(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_path = args.get('document_path')
        info = self.backend.inspect(doc_path)
        old_w, old_h = int(info['width']), int(info['height'])
        layers = info.get('layers') or []

        if args.get('width') is not None:
            new_w = int(args['width'])
        elif args.get('delta_width') is not None:
            new_w = old_w + int(args['delta_width'])
        else:
            new_w = old_w

        if args.get('height') is not None:
            new_h = int(args['height'])
        elif args.get('delta_height') is not None:
            new_h = old_h + int(args['delta_height'])
        else:
            new_h = old_h

        if new_w < 16 or new_h < 16:
            raise ValueError(f'目标画布尺寸 {new_w}×{new_h} 过小。')
        if new_w == old_w and new_h == old_h:
            raise ValueError(f'目标画布尺寸与当前画布 {old_w}×{old_h} 相同，请传入 width/height 或 delta_width/delta_height。')

        anchor = str(args.get('anchor') or ('top' if new_h > old_h and new_w == old_w else 'center'))
        ext_color = str(args.get('extension_color') or 'transparent')
        extend_bg = bool(args.get('extend_background', True))

        commands: list[tuple[str, dict[str, Any]]] = [
            ('image.canvasSize', {
                'width': new_w,
                'height': new_h,
                'anchor': anchor,
                'extensionColor': ext_color,
            }),
        ]

        bg_extended_layer: str | None = None
        if extend_bg and (new_w > old_w or new_h > old_h):
            # 查找最底层可见像素背景层（覆盖原画布 >=85% 面积），无缝拉伸铺满新画布
            bg_candidate: dict[str, Any] | None = None
            for l in reversed(layers):
                if not isinstance(l, dict) or not l.get('visible', True) or l.get('id') is None:
                    continue
                kind = str(l.get('kind') or '')
                if kind in ('Pixel', 'Background', 'SmartObject') and not l.get('hasMask'):
                    b = l.get('bounds')
                    if isinstance(b, list) and len(b) == 4 and b[2] >= old_w * 0.85 and b[3] >= old_h * 0.85:
                        bg_candidate = l
                        break
            if bg_candidate is not None:
                bg_id = bg_candidate['id']
                bw = max(1.0, float(bg_candidate['bounds'][2]))
                bh = max(1.0, float(bg_candidate['bounds'][3]))
                sx = round(max(100.0, (new_w / bw) * 100.0), 2)
                sy = round(max(100.0, (new_h / bh) * 100.0), 2)
                commands.extend([
                    ('layer.select', {'layer': bg_id}),
                    ('channel.target.composite', {}),
                    ('edit.transform', {'scaleX': sx, 'scaleY': sy, 'reference': 'center', 'target': 'pixels'}),
                    ('layer.align.horizontalCenters', {'to': 'canvas'}),
                    ('layer.align.verticalCenters', {'to': 'canvas'}),
                ])
                bg_extended_layer = str(bg_candidate.get('name') or bg_id)

        exec_res = self.backend.execute_commands(
            commands,
            document_path=doc_path,
            output_path=args.get('output_path'),
            snapshot_label=f'调整画布尺寸 {old_w}x{old_h}->{new_w}x{new_h}',
        )
        # 请求尺寸不能作为验收凭据。回读失败时保留已提交的写入及快照，交给编排器暂停交付。
        try:
            actual = self.backend.inspect(exec_res.get('output') or doc_path)
            canvas_size = [int(actual['width']), int(actual['height'])]
        except Exception:
            canvas_size = None
        return {
            'mode': exec_res['mode'],
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'canvas_size': canvas_size,
            'old_size': [old_w, old_h],
            'new_size': [new_w, new_h],
            'anchor': anchor,
            'background_extended': bg_extended_layer,
            'steps_executed': len(commands),
        }

    def _resolve_layer_id(self, document_path: str | None, ref: Any) -> int:
        if type(ref) is int:
            return ref
        layers = self.backend.inspect(document_path).get('layers') or []
        entry = _find_layer_entry(layers, ref)
        if not entry or entry.get('id') is None:
            raise ValueError(f'找不到图层「{ref}」，请重新读取文档。')
        return entry['id']

    def _adjust_layer_color(self, args: dict[str, Any]) -> dict[str, Any]:
        params = dict(args.get('params') or {})
        commands: list[tuple[str, dict[str, Any]]] = []
        create_kind = args.get('create_kind')
        if create_kind:
            if args.get('clip_to_layer') is not None:
                target = self._resolve_layer_id(args.get('document_path'), args['clip_to_layer'])
                commands.append(('layer.select', {'layer': target}))
            if create_kind in ('solidColor', 'gradient'):
                if create_kind == 'solidColor' and 'color' not in params:
                    params['color'] = '#1a2f23'
                commands.append((f'layer.newFillLayer.{create_kind}', params))
                label = f'新建 {create_kind} 填充层'
            else:
                commands.append((f'layer.newAdjustmentLayer.{create_kind}', params))
                label = f'新建 {create_kind} 调整层'
            if args.get('clip_to_layer') is not None:
                commands.append(('layer.createClippingMask', {}))
        else:
            layer = args.get('layer')
            if layer is None:
                raise ValueError('修改已有调整层需要提供 layer，或通过 create_kind 新建调整层。')
            set_params = {**params, 'layer': self._resolve_layer_id(args.get('document_path'), layer)}
            commands.append(('layer.setAdjustment', set_params))
            label = f'调整图层 {layer} 调色参数'
        exec_res = self.backend.execute_commands(
            commands,
            document_path=args.get('document_path'),
            output_path=args.get('output_path'),
            snapshot_label=label,
        )
        return {
            'mode': exec_res['mode'],
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'steps_executed': len(commands),
        }

    def _replace_smart_object(self, args: dict[str, Any]) -> dict[str, Any]:
        replacement = resolve_user_path(args['replacement_path'], must_exist=True)
        layer = self._resolve_layer_id(args.get('document_path'), args['layer'])
        commands = [
            ('layer.select', {'layer': layer}),
            ('layer.smartObjects.replaceContents', {'layer': layer, 'path': str(replacement)}),
        ]
        exec_res = self.backend.execute_commands(
            commands,
            document_path=args.get('document_path'),
            output_path=args.get('output_path'),
            snapshot_label=f'替换智能对象 {layer}',
        )
        return {
            'mode': exec_res['mode'],
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'replacement': str(replacement),
        }

    def _set_layer_props(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_path = args.get('document_path')
        layer = args['layer']
        pre_info = self.backend.inspect(doc_path)
        entry = _find_layer_entry(pre_info.get('layers') or [], layer)
        if not entry or entry.get('id') is None:
            raise ValueError(f'找不到图层「{layer}」，请重新读取文档。')
        resolved_ref = entry['id']

        commands: list[tuple[str, dict[str, Any]]] = [('layer.select', {'layer': resolved_ref})]
        props: dict[str, Any] = {}
        if isinstance(resolved_ref, int):
            props['layer'] = resolved_ref
        if 'name' in args:
            props['name'] = str(args['name'])
        if 'visible' in args:
            props['visible'] = bool(args['visible'])
        if 'opacity' in args:
            op = float(args['opacity'])
            props['opacity'] = op / 100.0 if op > 1.0 else op
        if 'blend' in args:
            props['blend'] = str(args['blend'])
        if any(k != 'layer' for k in props):
            commands.append(('layer.setProps', props))
        norm_tx: dict[str, Any] | None = None
        if isinstance(args.get('transform'), dict) and args['transform']:
            norm_tx = _normalize_transform_params(args['transform'])
            commands.append(('channel.target.composite', {}))
            commands.append(('edit.transform', norm_tx))
        exec_res = self.backend.execute_commands(
            commands,
            document_path=doc_path,
            output_path=args.get('output_path'),
            snapshot_label=f'修改图层属性 {layer}',
        )
        out: dict[str, Any] = {
            'mode': exec_res['mode'],
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'steps_executed': len(commands),
        }
        if norm_tx is not None:
            out['applied_transform'] = norm_tx
        try:
            after_info = self.backend.inspect(args.get('output_path') or doc_path)
            after_entry = _find_layer_entry(after_info.get('layers') or [], resolved_ref)
            if after_entry is not None:
                if isinstance(after_entry.get('bounds'), list):
                    out['layer_bounds'] = after_entry['bounds']
                out['layer_id'] = after_entry.get('id')
                out['layer_name'] = entry.get('name')
                out['layer_visible'] = after_entry.get('visible')
            if after_info.get('width') and after_info.get('height'):
                out['canvas_size'] = [int(after_info['width']), int(after_info['height'])]
        except Exception:
            pass
        return out

    def _apply_preset_action(self, args: dict[str, Any]) -> dict[str, Any]:
        presets = self.backend.list_presets()['actions']
        target_name = str(args['action_name']).strip()
        action = next((item for item in presets if item.get('name') == target_name), None)
        if action is None:
            names = [item.get('name') for item in presets]
            raise ValueError(f'未找到动作预设「{target_name}」。可用预设：{names}')
        commands: list[tuple[str, dict[str, Any]]] = []
        if args.get('selection_channel'):
            commands.append(('select.loadSelection', {'channel': str(args['selection_channel'])}))
        for step in action.get('steps', []):
            commands.append((str(step[0]), dict(step[1] or {})))
        exec_res = self.backend.execute_commands(
            commands,
            document_path=args.get('document_path'),
            output_path=args.get('output_path'),
            snapshot_label=f'播放动作 {target_name}',
        )
        return {
            'mode': exec_res['mode'],
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'action': target_name,
            'steps_executed': len(commands),
        }

    def _retouch_region(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_path = args.get('document_path')
        raw_rect = args.get('rect')
        use_existing_selection = False
        rect_list: list[int] | None = None
        if raw_rect is not None:
            x, y, w, h = [int(v) for v in raw_rect]
            if w <= 0 or h <= 0:
                raise ValueError('rect 宽高必须大于 0。')
            rect_list = [x, y, w, h]
        else:
            sel = self.backend.active_selection_bounds(doc_path)
            if sel is None:
                raise ValueError('未提供 rect 且当前画布无选区。请在画布上先框选/套索目标区域，或传入 rect [x, y, width, height]。')
            use_existing_selection = True
            rect_list = sel

        ellipse = bool(args.get('ellipse', True))
        feather = float(args.get('feather', 2.0))
        color_adapt = str(args.get('color_adaptation', 'default'))
        commands: list[tuple[str, dict[str, Any]]] = [
            ('layer.new.layer', {'name': '内容识别修复层'}),
        ]
        if not use_existing_selection and rect_list is not None:
            x, y, w, h = rect_list
            commands.append(('select.rect', {'x': x, 'y': y, 'width': w, 'height': h, 'ellipse': ellipse}))
        if feather > 0:
            commands.append(('select.modify.feather', {'radius': feather}))
        commands.append(('edit.contentAwareFill', {
            'sampling': 'rectangular',
            'sampleAllLayers': True,
            'colorAdaptation': color_adapt,
            'rotationAdaptation': 'none',
            'scale': False,
            'mirror': False,
            'output': 'current',
        }))
        commands.append(('select.deselect', {}))
        label_area = '当前选区' if use_existing_selection else f'({rect_list[0]},{rect_list[1]},{rect_list[2]}x{rect_list[3]})'
        exec_res = self.backend.execute_commands(
            commands,
            document_path=doc_path,
            output_path=args.get('output_path'),
            snapshot_label=f'内容识别修复 {label_area}',
        )
        return {
            'mode': exec_res['mode'],
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'rect': rect_list,
            'used_canvas_selection': use_existing_selection,
            'non_destructive_new_layer': True,
        }

    def _command_batch(self, args: dict[str, Any]) -> dict[str, Any]:
        commands = _batch_commands(args)
        exec_res = self.backend.execute_commands(
            commands,
            document_path=args.get('document_path'),
            output_path=args.get('output_path'),
            snapshot_label=str(args.get('label') or f'批量命令({len(commands)}步)'),
        )
        return {
            'mode': exec_res['mode'],
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'steps_executed': len(commands),
            'results': exec_res.get('results'),
        }

    def _batch_export(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_sources = args.get('sources') or []
        temp_files: list[Path] = []
        resolved_inputs: list[Path] = []
        live_stamp = None

        def before_publish():
            checkpoint_write()
            if live_stamp is not None:
                current = self.backend.inspect(None)
                if (canvas_identity(current), current.get('revision')) != live_stamp:
                    raise CanvasChanged('导出期间实时画布已改变，已丢弃暂存成品。')

        try:
            for item in raw_sources or [None]:
                path = str(item) if item is not None else None
                if path is None or self.backend._should_use_bridge(path):
                    current = self.backend.inspect(None)
                    stamp = canvas_identity(current), current.get('revision')
                    if live_stamp is not None and live_stamp != stamp:
                        raise CanvasChanged('导出来源发生变化。')
                    live_stamp = stamp
                    src, is_temp = self.backend.materialize_document_path(path)
                    resolved_inputs.append(src)
                    if is_temp:
                        temp_files.append(src)
                else:
                    resolved_inputs.append(resolve_user_path(item, must_exist=True))
            sources = batch_export.sources_from(resolved_inputs)
            recipe = resolve_user_path(args.get('recipe_path') or BATCH_RECIPE_JSON, must_exist=True)
            variants, formats = batch_export.load_recipe(recipe)
            out_dir = resolve_user_path(args['output_dir'], must_exist=False) if args.get('output_dir') else (batch_export.state_path() / 'Exports')
            mode = str(args.get('mode') or 'document')
            scope = write_scope.get()
            if (scope and scope.requested_count is not None and mode == 'document' and len(sources) == 1
                    and len({(w, h) for _, w, h, _, _ in variants}) != scope.requested_count
                    and not any(layer.get('artboard') for layer in self.backend.editor.info(sources[0])['layers'])):
                raise ValueError(f'预设尺寸与要求的 {scope.requested_count} 个尺寸不一致，未发布交付目录。')
            scales = batch_export.asset_scales(args['scales']) if args.get('scales') else (1, 2)
            prefix = str(args.get('prefix') or '')
            protect_text = args.get('protect_text', True)
            if not isinstance(protect_text, bool):
                raise ValueError('protect_text 必须是布尔值。')
            final = batch_export.deliver(
                self.backend.editor, sources, variants, formats, out_dir,
                mode=mode, scales=scales, prefix=prefix, protect_text=protect_text,
                preflight=_check_export_text if protect_text else None, before_publish=before_publish,
            )
            manifest = json.loads((final / '交付清单.json').read_text(encoding='utf-8'))
            return {
                'delivery_dir': str(final),
                'warnings': [
                    f"{doc['source']} / {item['file']}：{item['warning']}"
                    for doc in manifest['documents'] for item in doc['outputs'] if item.get('warning')
                ],
                'synced_from_live_canvas': bool(temp_files),
                'manifest': manifest,
            }
        finally:
            for tf in temp_files:
                tf.unlink(missing_ok=True)

    def _template_batch(self, args: dict[str, Any]) -> dict[str, Any]:
        template = resolve_user_path(args['template_path'], must_exist=True)
        recipe = resolve_user_path(args.get('recipe_path') or BATCH_RECIPE_JSON, must_exist=True)
        _, formats = batch_export.load_recipe(recipe)
        out_dir = resolve_user_path(args['output_dir'], must_exist=False) if args.get('output_dir') else (batch_export.state_path() / 'Exports')
        fit = str(args.get('fit') or 'contain')

        if args.get('csv_path'):
            csv_path = resolve_user_path(args['csv_path'], must_exist=True)
            final, warnings = template_batch.deliver(self.backend.editor, template, csv_path, out_dir, formats, fit,
                                                      before_publish=checkpoint_write)
        elif args.get('rows'):
            rows = args['rows']
            if not isinstance(rows, list) or not rows:
                raise ValueError('rows 必须是非空对象数组。')
            headers = list(dict.fromkeys(k for row in rows for k in row.keys()))
            with tempfile.TemporaryDirectory(prefix='pyixia-csv-') as tmp:
                csv_path = Path(tmp) / 'inline.csv'
                with csv_path.open('w', encoding='utf-8', newline='') as fh:
                    writer = csv.DictWriter(fh, fieldnames=headers)
                    writer.writeheader()
                    for row in rows:
                        writer.writerow({k: '' if row.get(k) is None else str(row.get(k)) for k in headers})
                final, warnings = template_batch.deliver(self.backend.editor, template, csv_path, out_dir, formats, fit,
                                                          before_publish=checkpoint_write)
        else:
            raise ValueError('请提供 csv_path 或 rows 之一。')

        manifest = json.loads((final / '套版清单.json').read_text(encoding='utf-8'))
        return {'delivery_dir': str(final), 'warnings_count': warnings, 'manifest': manifest}

    def _package_links(self, args: dict[str, Any]) -> dict[str, Any]:
        src = resolve_user_path(args['document_path'], must_exist=True)
        out_dir = resolve_user_path(args['output_dir'], must_exist=False) if args.get('output_dir') else (batch_export.state_path() / 'Packages')
        relinks = [
            (int(item['layer_id']), str(resolve_user_path(item['file_path'], must_exist=True)))
            for item in (args.get('relinks') or [])
        ]
        final = link_handoff.package(self.backend.editor, src, out_dir, relinks)
        manifest = json.loads((final / '链接清单.json').read_text(encoding='utf-8'))
        return {'package_dir': str(final), 'manifest': manifest}

    def _generation_guard(self, path: str | None, info: dict[str, Any]) -> Callable[[], None]:
        """等待外部服务时不能沿用已过期的图层、选区和尺寸。"""
        live = self.backend.is_bridge and (not path or self.backend._should_use_bridge(path))
        source = resolve_user_path(path, must_exist=True) if path and not live else None
        revision = batch_export.source_revision(source) if source else info.get('revision')

        def verify() -> None:
            checkpoint_write()
            if source:
                same = source.is_file() and batch_export.source_revision(source) == revision
            else:
                current = self.backend.inspect(path)
                same = canvas_identity(current) == canvas_identity(info) and current.get('revision') == revision
            if not same:
                raise CanvasChanged('生图期间画布或版本已改变，未置入素材。')

        return verify

    @staticmethod
    def _pick_generation_size(w: int, h: int) -> str:
        """按目标区域纵横比选择开源生图模型原生支持的分辨率，避免竖版海报强行生 1:1 方图。"""
        ratio = max(1, int(w)) / float(max(1, int(h)))
        if ratio <= 0.68:
            return '720x1280'
        if ratio <= 0.85:
            return '768x1024'
        if ratio <= 1.18:
            return '1024x1024'
        if ratio <= 1.48:
            return '1024x768'
        return '1280x720'

    @staticmethod
    def _should_cutout_generation(
        explicit_flag: Any,
        prompt: str,
        rw: int,
        rh: int,
        doc_w: int,
        doc_h: int,
        layers: list[dict[str, Any]],
    ) -> bool:
        """判定生图结果是否需要去白底抠主体：整幅海报/满幅背景绝不抠底，避免咬穿雪花/高光。"""
        if explicit_flag is not None:
            return bool(explicit_flag)
        if max(rw, rh) < 120:
            return False
        cover_ratio = (rw * rh) / float(max(1, doc_w * doc_h))
        if cover_ratio >= 0.72:
            return False
        low = prompt.lower()
        wants_isolated = any(k in low for k in ('纯白', '白底', '抠图', '去背景', '透明底', 'isolated', 'cutout', 'png sticker'))
        if not wants_isolated:
            is_scene = any(k in low for k in ('海报', '背景', '场景', '壁纸', '封面', '满幅', '底图', '氛围', 'poster', 'background', 'wallpaper', 'banner', 'full bleed', 'scene'))
            if is_scene:
                return False
            only_bg = len(layers) <= 1 and all(
                str(l.get('name') or '').lower() in ('background', '背景', '图层 0', 'layer 0')
                for l in layers if isinstance(l, dict)
            )
            if only_bg and cover_ratio >= 0.55:
                return False
        return True

    def _place_generated_layer(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_path = args.get('document_path')
        prompt = str(args['prompt']).strip()
        default_name = re.split(r'[，,。.;；\n]', prompt)[0].strip()[:12] or 'AI生成素材'
        raw_name = str(args.get('layer_name') or default_name).strip()

        info = self.backend.inspect(doc_path)
        verify_target = self._generation_guard(doc_path, info)
        doc_w, doc_h = int(info['width']), int(info['height'])
        layers = info.get('layers') or []
        existing_names = _collect_all_layer_names(layers)
        layer_name = _unique_layer_name(raw_name, existing_names)

        explicit_cutout = args.get('remove_background') if 'remove_background' in args else None
        raw_rect = args.get('rect')
        hide_entry = _find_layer_entry(layers, args['hide_layer']) if args.get('hide_layer') is not None else None
        if isinstance(raw_rect, list) and len(raw_rect) == 4:
            rx, ry, rw, rh = [int(v) for v in raw_rect]
            if rw <= 0 or rh <= 0:
                raise ValueError('rect 宽高必须大于 0。')
        elif (
            hide_entry is not None
            and isinstance(hide_entry.get('bounds'), list)
            and len(hide_entry['bounds']) == 4
            and hide_entry['bounds'][2] >= 64
            and hide_entry['bounds'][3] >= 64
            and (hide_entry['bounds'][2] < doc_w * 0.92 or hide_entry['bounds'][3] < doc_h * 0.92)
        ):
            rx, ry, rw, rh = [int(v) for v in hide_entry['bounds']]
        else:
            full_bleed = not self._should_cutout_generation(explicit_cutout, prompt, doc_w, doc_h, doc_w, doc_h, layers) and (
                explicit_cutout is False
                or any(k in prompt.lower() for k in ('海报', '背景', '场景', '壁纸', '封面', '满幅', '底图', 'poster', 'background', 'wallpaper', 'banner'))
            )
            if full_bleed:
                rx, ry, rw, rh = 0, 0, doc_w, doc_h
            else:
                target_side = max(120, round(min(doc_w, doc_h) * 0.68))
                rw, rh = target_side, target_side
                rx = max(0, round((doc_w - rw) / 2.0))
                ry = max(0, round((doc_h - rh) / 2.0))

        want_cutout = self._should_cutout_generation(explicit_cutout, prompt, rw, rh, doc_w, doc_h, layers)
        size = str(args.get('size') or self._pick_generation_size(rw, rh))

        t2i_prompt = prompt
        if want_cutout and not any(k in t2i_prompt.lower() for k in ('background', '背景', '纯白', '白底', 'isolated')):
            t2i_prompt = f'{t2i_prompt}，单个独立主体居中，纯白无缝棚拍背景(#FFFFFF)，无漂浮花瓣粒子彩屑，无多余装饰杂物与投影，边缘清晰完整'

        scope = write_scope.get()
        cache = scope.generated_assets if scope else {}
        key = (t2i_prompt, size)
        if key not in cache:
            cache[key] = self.model_client.generate_image(t2i_prompt, size=size)
        img_bytes = cache[key]
        checkpoint_write()
        gw, gh = _probe_image_size(img_bytes)
        cx, cy = rx + rw / 2.0, ry + rh / 2.0

        if want_cutout:
            if 'scale' in args and args['scale'] is not None:
                sc_val = float(args['scale'])
                if 0.0 < sc_val <= 5.0:
                    sc_val *= 100.0
                ratio = max(0.05, min(2.5, sc_val / 100.0))
            else:
                ratio = min(rw / gw, rh / gh)
            pw = max(32, min(doc_w, round(gw * ratio)))
            ph = max(32, min(doc_h, round(gh * ratio)))
            rgba_png, matte_meta = prepare_subject_rgba_png(
                img_bytes,
                pw,
                ph,
                remove_bg=True,
                cli_editor=self.backend.editor,
            )
        else:
            pw, ph = max(32, min(doc_w, rw)), max(32, min(doc_h, rh))
            rgba_png = cover_crop_rgba_png(
                img_bytes,
                pw,
                ph,
                gw,
                gh,
                cli_editor=self.backend.editor,
            )
            matte_meta = {'width': pw, 'height': ph, 'cutout_mode': 'full_bleed_cover', 'fg_ratio': 1.0}

        gen_dir = self.backend.bridge_workspace_dir() or (agent_home() / 'generated')
        gen_dir.mkdir(parents=True, exist_ok=True)
        asset_path = gen_dir / f'genfill-{secrets.token_hex(4)}.png'
        asset_path.write_bytes(rgba_png)

        commands: list[tuple[str, dict[str, Any]]] = []
        if hide_entry is not None and hide_entry.get('id') is not None:
            commands.append(('layer.setProps', {'layer': hide_entry['id'], 'visible': False}))
        anchor_id = _safe_insert_anchor_layer(layers)
        if anchor_id is not None:
            commands.append(('layer.select', {'layer': anchor_id}))
        commands.append(('file.placeEmbedded', {
            'path': str(asset_path),
            'center': [cx, cy],
            'scale': 100.0,
            'smartObject': False,
        }))
        commands.append(('layer.setProps', {'name': layer_name, 'visible': True}))

        try:
            verify_target()
            exec_res = self.backend.execute_commands(
                commands,
                document_path=doc_path,
                output_path=args.get('output_path'),
                snapshot_label=f'置入 AI 生成层：{layer_name}',
            )
            layer_bounds: list[int] | None = None
            try:
                after_info = self.backend.inspect(args.get('output_path') or doc_path)
                entry = _find_layer_entry(after_info.get('layers') or [], layer_name)
                if entry and isinstance(entry.get('bounds'), list):
                    layer_bounds = entry['bounds']
            except Exception:
                pass
        finally:
            if self.backend.is_bridge and self.backend._bridge is not None and self.backend._bridge.kind == 'desktop':
                asset_path.unlink(missing_ok=True)

        return {
            'mode': exec_res['mode'],
            'engine_used': 'api',
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'layer_name': layer_name,
            'layer_bounds': layer_bounds,
            'estimated_bounds': [round(cx - pw / 2.0), round(cy - ph / 2.0), pw, ph],
            'placement_verified': layer_bounds is not None,
            'canvas_size': [doc_w, doc_h],
            'generation_size': size,
            'auto_cutout': want_cutout,
            'cutout_mode': matte_meta['cutout_mode'],
            'fg_ratio': matte_meta['fg_ratio'],
            'non_destructive': True,
            'tip': '已回读新图层边界。' if layer_bounds else '置入命令已提交，未能回读新图层，请检查画布。',
        }

    def _generative_fill(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_path = args.get('document_path')
        raw_rect = args.get('rect')
        use_existing_selection = False
        if raw_rect is not None:
            x, y, w, h = [int(v) for v in raw_rect]
            if w <= 0 or h <= 0:
                raise ValueError('rect 宽高必须大于 0。')
        else:
            sel = self.backend.active_selection_bounds(doc_path)
            if sel is None:
                raise ValueError('未提供 rect 且当前画布无选区。请在画布上先框选/套索区域，或传入 rect [x, y, width, height]。')
            x, y, w, h = sel
            use_existing_selection = True

        prompt = str(args.get('prompt') or '').strip()
        variants = max(1, min(3, int(args.get('variants') or 1)))
        feather = float(args.get('feather', 2.0))
        if not self.uses_image_api('generative_fill', args):
            # 重要防呆：内容识别填充只能「去杂物/补背景」，即使显式传 engine="content_aware" 也绝不能用来「画新主体（如圣诞树）」！
            if prompt and not _is_removal_prompt(prompt):
                raise ValueError(
                    f'无法用内容识别填充生成新物体「{prompt[:40]}」：内置「内容识别填充」仅支持移除杂物并补全周围背景，不能凭空绘制新主体。'
                    '请确认：1) 若要生成新主体，请使用 engine="api"（需已配置 image_gen，如硅基流动 Kwai-Kolors/Kolors 或 Qwen/Qwen-Image-Edit-2509）；'
                    '2) 若仅需去掉当前主体留出背景，请将 prompt 设为「移除当前主体」或留空。'
                )
            # 非破坏退回：先新建独立空白像素层，再跨可见层取样填充（兼容当前选中文字/调整/智能对象层）
            commands: list[tuple[str, dict[str, Any]]] = [
                ('layer.new.layer', {'name': '生成式填充 · 内容识别层'}),
            ]
            if not use_existing_selection:
                commands.append(('select.rect', {'x': x, 'y': y, 'width': w, 'height': h, 'ellipse': False}))
            if feather > 0:
                commands.append(('select.modify.feather', {'radius': feather}))
            commands.append(('edit.contentAwareFill', {
                'sampling': 'rectangular',
                'sampleAllLayers': True,
                'colorAdaptation': 'default',
                'rotationAdaptation': 'none',
                'scale': False,
                'mirror': False,
                'output': 'current',
            }))
            commands.append(('select.deselect', {}))
            exec_res = self.backend.execute_commands(
                commands,
                document_path=doc_path,
                output_path=args.get('output_path'),
                snapshot_label=f'生成式填充(内容识别) ({x},{y},{w}x{h})',
            )
            return {
                'mode': exec_res['mode'],
                'engine_used': 'content_aware',
                'output': exec_res.get('output'),
                'snapshot_id': exec_res.get('snapshot_id'),
                'rect': [x, y, w, h],
                'used_canvas_selection': use_existing_selection,
                'variants_created': ['生成式填充 · 内容识别层'],
                'non_destructive': True,
            }

        # 外部低价开源生图编辑 API：硅基流动直走 /v1/images/generations；其他供应商优先 /v1/images/edits，遇 400/404/405/501 自动回退 /v1/images/generations
        info = self.backend.inspect(doc_path)
        verify_target = self._generation_guard(doc_path, info)
        doc_w, doc_h = int(info['width']), int(info['height'])
        layers = info.get('layers') or []
        existing_names = _collect_all_layer_names(layers)
        is_siliconflow = 'siliconflow' in self.config.image_gen.base_url.lower()
        explicit_cutout = args.get('remove_background') if 'remove_background' in args else None
        want_cutout = self._should_cutout_generation(explicit_cutout, prompt, w, h, doc_w, doc_h, layers)
        gen_size = self._pick_generation_size(w, h)

        if is_siliconflow:
            is_sf_edit = 'edit' in self.config.image_gen.model.lower()
            if is_sf_edit:
                rendered = self.backend.render_preview_png(document_path=doc_path, max_side=max(doc_w, doc_h))
                canvas_png = base64.b64decode(rendered['png_base64'])
                api_mode = 'edits'
                images = self.model_client.generate_images(
                    prompt or 'seamlessly remove the selected object and restore natural background',
                    size=f'{rendered["width"]}x{rendered["height"]}',
                    n=variants,
                    source_image_png=canvas_png,
                )
            else:
                api_mode = 'generations'
                t2i_prompt = prompt or 'clean natural background texture matching studio lighting'
                if want_cutout and not any(k in t2i_prompt.lower() for k in ('background', '背景', '纯白', '白底', 'isolated')):
                    t2i_prompt = f'{t2i_prompt}，单个独立主体居中，纯白无缝棚拍背景(#FFFFFF)，无漂浮花瓣粒子彩屑，无多余装饰杂物与投影，边缘清晰完整'
                images = self.model_client.generate_images(
                    t2i_prompt,
                    size=gen_size,
                    n=variants,
                )
        else:
            rendered = self.backend.render_preview_png(document_path=doc_path, max_side=max(doc_w, doc_h))
            canvas_png = base64.b64decode(rendered['png_base64'])
            mask_png = build_rect_mask_png(int(rendered['width']), int(rendered['height']), (x, y, w, h), invert=False)
            ref_png = None
            if args.get('reference_image_path'):
                ref_png = resolve_user_path(args['reference_image_path'], must_exist=True).read_bytes()

            api_mode = 'edits'
            try:
                images = self.model_client.edit_image(
                    canvas_png,
                    mask_png,
                    prompt or 'seamlessly remove object and restore natural background texture',
                    size=f'{rendered["width"]}x{rendered["height"]}',
                    n=variants,
                    reference_png=ref_png,
                )
            except Exception as edit_err:
                err_s = str(edit_err)
                if prompt and any(code in err_s for code in ('HTTP 400', 'HTTP 404', 'HTTP 405', 'HTTP 501')):
                    api_mode = 'generations'
                    t2i_prompt = prompt
                    if want_cutout and not any(k in t2i_prompt.lower() for k in ('background', '背景', '纯白', '白底', 'isolated')):
                        t2i_prompt = f'{t2i_prompt}, isolated centered subject on clean solid white studio background, full object visible'
                    verify_target()
                    images = self.model_client.generate_images(t2i_prompt, size=gen_size, n=variants)
                else:
                    raise

        checkpoint_write()
        use_subject_cutout = (api_mode == 'generations') and want_cutout
        gen_dir = self.backend.bridge_workspace_dir() or (agent_home() / 'generated')
        gen_dir.mkdir(parents=True, exist_ok=True)
        run_tag = secrets.token_hex(4)
        created_layers: list[str] = []
        created_assets: list[Path] = []
        cutout_meta: dict[str, Any] = {}
        commands = []
        anchor_id = _safe_insert_anchor_layer(layers)
        if anchor_id is not None:
            commands.append(('layer.select', {'layer': anchor_id}))

        for idx, img_bytes in enumerate(images, 1):
            layer_name = _unique_layer_name(f'生成式填充 · 版本{idx}', existing_names)
            existing_names.add(layer_name)
            if use_subject_cutout:
                gw, gh = _probe_image_size(img_bytes)
                ratio = min(w / gw, h / gh)
                pw = max(32, min(doc_w, round(gw * ratio)))
                ph = max(32, min(doc_h, round(gh * ratio)))
                rgba_png, meta = prepare_subject_rgba_png(
                    img_bytes,
                    pw,
                    ph,
                    remove_bg=True,
                    cli_editor=self.backend.editor,
                )
                if idx == 1:
                    cutout_meta = meta
                asset = gen_dir / f'genfill-{run_tag}-v{idx}.png'
                asset.write_bytes(rgba_png)
                created_assets.append(asset)
                commands.append(('file.placeEmbedded', {
                    'path': str(asset),
                    'center': [x + w / 2.0, y + h / 2.0],
                    'scale': 100.0,
                    'smartObject': False,
                }))
                commands.append(('layer.setProps', {'name': layer_name, 'visible': idx == 1}))
            elif api_mode == 'generations' and w >= doc_w * 0.90 and h >= doc_h * 0.90:
                # 满幅海报/整图背景填充：等比居中裁剪到精确 w × h 直接平铺置入，零白边、零抠洞、零选区回滚
                gw, gh = _probe_image_size(img_bytes)
                pw, ph = max(32, min(doc_w, w)), max(32, min(doc_h, h))
                cover_png = cover_crop_rgba_png(
                    img_bytes,
                    pw,
                    ph,
                    gw,
                    gh,
                    cli_editor=self.backend.editor,
                )
                if idx == 1:
                    cutout_meta = {'width': pw, 'height': ph, 'cutout_mode': 'full_bleed_cover', 'fg_ratio': 1.0}
                asset = gen_dir / f'genfill-{run_tag}-v{idx}.png'
                asset.write_bytes(cover_png)
                created_assets.append(asset)
                commands.append(('file.placeEmbedded', {
                    'path': str(asset),
                    'center': [x + w / 2.0, y + h / 2.0],
                    'scale': 100.0,
                    'smartObject': False,
                }))
                commands.append(('layer.setProps', {'name': layer_name, 'visible': idx == 1}))
            else:
                asset = gen_dir / f'genfill-{run_tag}-v{idx}{_detect_image_ext(img_bytes)}'
                asset.write_bytes(img_bytes)
                created_assets.append(asset)
                if api_mode == 'generations':
                    gw, gh = _probe_image_size(img_bytes)
                    place_center = [x + w / 2.0, y + h / 2.0]
                    place_scale = max(10.0, min(250.0, round(max(w / gw, h / gh) * 100.0, 1)))
                else:
                    place_center = [doc_w / 2.0, doc_h / 2.0]
                    place_scale = 100.0
                commands.append(('file.placeEmbedded', {
                    'path': str(asset),
                    'center': place_center,
                    'scale': place_scale,
                    'smartObject': True,
                }))
                commands.append(('select.rect', {'x': x, 'y': y, 'width': w, 'height': h, 'ellipse': False}))
                if feather > 0:
                    commands.append(('select.modify.feather', {'radius': feather}))
                commands.append(('layer.layerMask.revealSelection', {}))
                commands.append(('select.deselect', {}))
                commands.append(('layer.setProps', {'name': layer_name, 'visible': idx == 1}))
            created_layers.append(layer_name)

        try:
            verify_target()
            exec_res = self.backend.execute_commands(
                commands,
                document_path=doc_path,
                output_path=args.get('output_path'),
                snapshot_label=f'生成式填充({len(created_layers)}版本)',
            )
            active_bounds: list[int] | None = None
            try:
                after_info = self.backend.inspect(args.get('output_path') or doc_path)
                entry = _find_layer_entry(after_info.get('layers') or [], created_layers[0])
                if entry and isinstance(entry.get('bounds'), list):
                    active_bounds = entry['bounds']
            except Exception:
                pass
        finally:
            if self.backend.is_bridge and self.backend._bridge is not None and self.backend._bridge.kind == 'desktop':
                for asset in created_assets:
                    asset.unlink(missing_ok=True)

        payload: dict[str, Any] = {
            'mode': exec_res['mode'],
            'engine_used': 'api',
            'api_mode': api_mode,
            'auto_cutout': use_subject_cutout,
            'cutout_mode': cutout_meta.get('cutout_mode'),
            'fg_ratio': cutout_meta.get('fg_ratio'),
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'rect': [x, y, w, h],
            'layer_bounds': active_bounds,
            'variants_created': created_layers,
            'active_variant': created_layers[0],
            'non_destructive': True,
        }
        if api_mode == 'generations':
            payload['tip'] = (
                '已生成独立透明底图层并精确缩放置入。若原画布存在独立旧主体层请用 set_layer_props(visible=false) 隐藏，'
                '无需再次调 semantic_matte 或重调生图。'
                if use_subject_cutout
                else '已生成独立带蒙版图层。若原画布存在独立旧主体层请用 set_layer_props(visible=false) 隐藏，切勿再次重调生图。'
            )
        return payload

    def _generative_expand(self, args: dict[str, Any]) -> dict[str, Any]:
        target_w = int(args['width'])
        target_h = int(args['height'])
        anchor = str(args.get('anchor') or 'center')
        prompt = str(args.get('prompt') or '').strip()
        doc_path = args.get('document_path')

        info = self.backend.inspect(doc_path)
        src_w, src_h = int(info['width']), int(info['height'])
        if target_w < src_w or target_h < src_h or (target_w == src_w and target_h == src_h):
            raise ValueError(f'扩图目标尺寸 {target_w}×{target_h} 必须大于原画布 {src_w}×{src_h}。')
        ox, oy = compute_anchor_origin(src_w, src_h, target_w, target_h, anchor)
        if not self.uses_image_api('generative_expand', args):
            # 1. 无损扩画布（透明扩展区）；2. 新建独立像素外延层；3. 选中原图区反选得到纯外延区并跨层取样填充
            commands: list[tuple[str, dict[str, Any]]] = [
                ('image.canvasSize', {
                    'width': target_w,
                    'height': target_h,
                    'anchor': anchor,
                    'extensionColor': 'transparent',
                }),
                ('layer.new.layer', {'name': '生成式扩图 · 外延修复层'}),
                ('select.rect', {'x': ox, 'y': oy, 'width': src_w, 'height': src_h, 'ellipse': False}),
                ('select.inverse', {}),
                ('edit.contentAwareFill', {
                    'sampling': 'rectangular',
                    'sampleAllLayers': True,
                    'colorAdaptation': 'default',
                    'rotationAdaptation': 'none',
                    'scale': False,
                    'mirror': False,
                    'output': 'current',
                }),
                ('select.deselect', {}),
            ]
            exec_res = self.backend.execute_commands(
                commands,
                document_path=doc_path,
                output_path=args.get('output_path'),
                snapshot_label=f'生成式扩图 {src_w}x{src_h}->{target_w}x{target_h}',
            )
            return {
                'mode': exec_res['mode'],
                'engine_used': 'content_aware',
                'output': exec_res.get('output'),
                'snapshot_id': exec_res.get('snapshot_id'),
                'original_rect': [ox, oy, src_w, src_h],
                'expanded_size': [target_w, target_h],
                'non_destructive': True,
            }

        # 先扩画布并渲染，再用外部生图编辑 API 对外延区做 outpainting，写回为带外延蒙版的独立智能对象层
        stage_out = args.get('output_path')
        expand_res = self.backend.execute_commands(
            [('image.canvasSize', {
                'width': target_w,
                'height': target_h,
                'anchor': anchor,
                'extensionColor': 'transparent',
            })],
            document_path=doc_path,
            output_path=stage_out,
            snapshot_label=f'生成式扩图(API) {src_w}x{src_h}->{target_w}x{target_h}',
        )
        working_doc = expand_res.get('output')
        rendered = self.backend.render_preview_png(document_path=working_doc, max_side=max(target_w, target_h))
        canvas_png = base64.b64decode(rendered['png_base64'])
        mask_png = build_rect_mask_png(int(rendered['width']), int(rendered['height']), (ox, oy, src_w, src_h), invert=True)
        [expanded_bytes] = self.model_client.edit_image(
            canvas_png,
            mask_png,
            prompt or 'seamlessly extend the scene background and lighting beyond the original borders',
            size=f'{rendered["width"]}x{rendered["height"]}',
            n=1,
        )
        check_write()
        gen_dir = agent_home() / 'generated'
        gen_dir.mkdir(parents=True, exist_ok=True)
        asset = gen_dir / f'expand-{secrets.token_hex(4)}.png'
        asset.write_bytes(expanded_bytes)
        place_commands: list[tuple[str, dict[str, Any]]] = [
            ('file.placeEmbedded', {
                'path': str(asset),
                'center': [target_w / 2.0, target_h / 2.0],
                'scale': 100.0,
                'smartObject': True,
            }),
            ('select.rect', {'x': ox, 'y': oy, 'width': src_w, 'height': src_h, 'ellipse': False}),
            ('select.inverse', {}),
            ('layer.layerMask.revealSelection', {}),
            ('select.deselect', {}),
            ('layer.setProps', {'name': '生成式扩图 · AI外延层'}),
        ]
        final_res = self.backend.execute_commands(
            place_commands,
            document_path=working_doc,
            output_path=working_doc,
            continue_snapshot=expand_res.get('snapshot_id'),
        )
        return {
            'mode': final_res['mode'],
            'engine_used': 'api',
            'output': final_res.get('output'),
            'snapshot_id': expand_res.get('snapshot_id'),
            'original_rect': [ox, oy, src_w, src_h],
            'expanded_size': [target_w, target_h],
            'non_destructive': True,
        }

    def _semantic_matte(self, args: dict[str, Any], usage: UsageStats | None = None) -> dict[str, Any]:
        if args['target'] != 'sky':
            endpoint = self.config.vision if args.get('visual_review') else None
            if endpoint and not endpoint.is_configured():
                raise ValueError('尚未配置视觉模型，无法进行语义验收。')
            return matte.run(self.backend, args, self.model_client, endpoint, usage)

        doc_path = args.get('document_path')
        refine_radius = float(args.get('refine_radius', 4.0))
        commands = []
        if args.get('layer') is not None:
            commands.append(('layer.select', {'layer': self._resolve_layer_id(doc_path, args['layer'])}))
        threshold = int(args.get('sky_threshold', 50))
        commands.append(('select.sky', {'sampleAllLayers': True, 'threshold': threshold, 'softness': 50}))
        if args.get('replace_sky_path'):
            sky_asset = resolve_user_path(args['replace_sky_path'], must_exist=True)
            commands.append(('file.placeEmbedded', {'path': str(sky_asset), 'smartObject': True}))
            commands.append(('layer.layerMask.revealSelection', {}))
            commands.append(('layer.setProps', {'name': '天空替换 · 可编辑蒙版'}))
            commands.append(('select.deselect', {}))
        else:
            commands.append(('select.refineEdge', {
                'radius': refine_radius,
                'smartRadius': refine_radius > 0,
                'output': 'newLayerWithMask',
                'sampleAllLayers': False,
            }))
            commands.append(('layer.setProps', {'name': '语义天空 · 可编辑蒙版'}))
        result = self.backend.execute_commands(commands, document_path=doc_path,
                                               output_path=args.get('output_path'), snapshot_label='天空蒙版')
        return {'mode': result['mode'], 'output': result.get('output'), 'snapshot_id': result.get('snapshot_id'),
                'target': 'sky', 'editable_mask_preserved': True, 'steps_executed': len(commands)}

    def _upscale_document(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_path = args.get('document_path')
        info = self.backend.inspect(doc_path)
        src_w, src_h = int(info['width']), int(info['height'])

        if args.get('width') and args.get('height'):
            target_w, target_h = int(args['width']), int(args['height'])
        elif args.get('scale'):
            scale = float(args['scale'])
            if not 1.0 < scale <= 8.0:
                raise ValueError('超分辨率放大倍率 scale 需介于 1.0（不含）到 8.0 之间。')
            target_w = max(1, round(src_w * scale))
            target_h = max(1, round(src_h * scale))
        else:
            target_w, target_h = src_w * 2, src_h * 2

        method = str(args.get('method') or 'preserveDetails')
        sharpen_amount = float(args.get('sharpen_amount') or 0.0)
        commands: list[tuple[str, dict[str, Any]]] = [
            ('image.imageSize', {'width': target_w, 'height': target_h, 'resample': method}),
        ]
        if sharpen_amount > 0:
            commands.append(('filter.sharpen.unsharpMask', {
                'amount': min(200.0, sharpen_amount),
                'radius': 1.0,
                'threshold': 2,
            }))
        exec_res = self.backend.execute_commands(
            commands,
            document_path=doc_path,
            output_path=args.get('output_path'),
            snapshot_label=f'超分辨率放大 {src_w}x{src_h}->{target_w}x{target_h}',
        )
        return {
            'mode': exec_res['mode'],
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'before_size': [src_w, src_h],
            'after_size': [target_w, target_h],
            'method': method,
        }

    def _smart_relight_and_grade(self, args: dict[str, Any]) -> dict[str, Any]:
        style = str(args['style'])
        strength = max(0.1, min(1.0, float(args.get('strength', 1.0))))
        clip_target = args.get('clip_to_layer')
        commands: list[tuple[str, dict[str, Any]]] = []
        if clip_target is not None:
            clip_target = self._resolve_layer_id(args.get('document_path'), clip_target)
            commands.append(('layer.select', {'layer': clip_target}))

        layer_specs: list[tuple[str, dict[str, Any]]] = []
        if style == 'custom':
            if args.get('custom_lut'):
                layer_specs.append(('layer.newAdjustmentLayer.colorLookup', {
                    'name': f'智能光色 · {args["custom_lut"]} LUT',
                    'lut': str(args['custom_lut']),
                }))
            if args.get('custom_exposure') is not None:
                layer_specs.append(('layer.newAdjustmentLayer.exposure', {
                    'name': '智能光色 · 自定义曝光',
                    'exposure': float(args['custom_exposure']),
                }))
            if args.get('custom_saturation') is not None:
                layer_specs.append(('layer.newAdjustmentLayer.hueSaturation', {
                    'name': '智能光色 · 自定义饱和度',
                    'saturation': float(args['custom_saturation']),
                }))
            if not layer_specs:
                raise ValueError('style=custom 时至少需要提供 custom_lut、custom_exposure 或 custom_saturation 之一。')
        else:
            recipe = GRADING_RECIPES.get(style)
            if recipe is None:
                raise ValueError(f'未知的光色风格：{style}')
            layer_specs = list(recipe['layers'])

        created_names: list[str] = []
        for cmd_id, base_params in layer_specs:
            p = dict(base_params)
            base_op = float(p.get('opacity', 1.0))
            p['opacity'] = round(max(0.05, min(1.0, base_op * strength)), 3)
            if clip_target is not None:
                p['clipToPrevious'] = True
            commands.append((cmd_id, p))
            created_names.append(str(p.get('name', cmd_id)))

        exec_res = self.backend.execute_commands(
            commands,
            document_path=args.get('document_path'),
            output_path=args.get('output_path'),
            snapshot_label=f'智能光色({style})',
        )
        return {
            'mode': exec_res['mode'],
            'output': exec_res.get('output'),
            'snapshot_id': exec_res.get('snapshot_id'),
            'style': style,
            'strength': strength,
            'clipped_to': clip_target,
            'layers_created': created_names,
            'non_destructive': True,
        }

    def _manage_brand_kit(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args['action'])
        if action in ('get', 'list'):
            return brand_kit.load_brand_store()
        if action == 'upsert':
            return brand_kit.upsert_profile(
                str(args.get('name') or ''),
                primary_font=args.get('primary_font'),
                secondary_font=args.get('secondary_font'),
                colors=args.get('colors'),
                tone=args.get('tone'),
                export_sizes=args.get('export_sizes'),
                rules=args.get('rules'),
            )
        if action == 'set_active':
            return brand_kit.set_active_profile(args.get('name'))
        if action == 'delete':
            return brand_kit.delete_profile(str(args.get('name') or ''))
        raise ValueError(f'未知品牌规范操作：{action}')

    def _snapshot_undo(self, args: dict[str, Any]) -> dict[str, Any]:
        action = args.get('action')
        if action == 'list':
            return {'snapshots': self.backend.list_snapshots(args.get('document_path'))}
        if action == 'undo':
            res = self.backend.undo_snapshot(args.get('snapshot_id'), document_path=args.get('document_path'))
            try:
                doc_ref = res.get('restored_path') if res.get('mode') == 'headless' else None
                after = self.backend.inspect(doc_ref)
                res['current_layers'] = [
                    {
                        'id': l.get('id'),
                        'name': l.get('name'),
                        'visible': l.get('visible'),
                        'bounds': l.get('bounds'),
                    }
                    for l in (after.get('layers') or [])[:30]
                    if isinstance(l, dict)
                ]
            except Exception:
                pass
            return res
        raise ValueError(f'未知快照动作：{action}')
