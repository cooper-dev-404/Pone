"""单轮工具调用协议及执行限制。所有计数仅在本轮有效。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import secrets
from typing import Any

from .config import resolve_user_path
from .task_plan import TaskPlan, instructions
from .context_opt import compact_json


def normalize_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把供应商的返回值转换为可回放的 function 消息，先补 ID，再写入历史。"""
    normalized = []
    seen: set[str] = set()
    for raw in calls:
        tc = raw if isinstance(raw, dict) else {}
        cid = tc.get('id')
        if not isinstance(cid, str) or not cid.strip() or cid in seen:
            cid = f'call-{secrets.token_hex(8)}'
        seen.add(cid)
        fn = tc.get('function') if tc.get('type', 'function') == 'function' else None
        fn = fn if isinstance(fn, dict) else {}
        name = fn.get('name')
        if not isinstance(name, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', name):
            name = 'invalid_tool'
        args = fn.get('arguments')
        normalized.append({
            'id': cid,
            'type': 'function',
            'function': {'name': name, 'arguments': args if isinstance(args, str) else compact_json(args)},
        })
    return normalized


class InvalidToolArguments(ValueError):
    def __init__(self, tool_name: str, message: str):
        super().__init__(message)
        self.tool_name = tool_name


def parse_call(fn: dict[str, str]) -> tuple[str, dict[str, Any]]:
    """拒绝不完整参数，避免把解析失败的写操作当作默认参数执行。"""
    name = fn['name']
    try:
        args = json.loads(fn['arguments'])
    except (ValueError, RecursionError) as exc:
        raise ValueError(f'工具参数 JSON 解析失败：{exc}') from exc
    if not isinstance(args, dict):
        raise ValueError('工具参数必须是 JSON 对象。')
    if name == 'run_tool':
        name = args.get('name')
        args = args.get('arguments')
        if not isinstance(name, str) or not name.strip():
            raise ValueError('run_tool 需要非空 name。')
        name = name.strip()
        if not isinstance(args, dict):
            raise InvalidToolArguments(name, 'run_tool 的 arguments 必须是对象。')
    if name == 'describe_tool':
        names = args.get('names')
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ValueError('describe_tool 需要 names 字符串列表。')
        args = {'names': names}
    return name, args


def validate_arguments(schema: dict[str, Any], value: Any, path: str) -> None:
    """校验工具表声明的参数类型，避免 Python 将字符串 false 转为真。"""
    types = schema.get('type')
    actual = {str: 'string', int: 'integer', float: 'number', bool: 'boolean',
              list: 'array', dict: 'object'}.get(type(value), 'null')
    allowed = types if isinstance(types, list) else [types]
    if types and actual not in allowed and not (actual == 'integer' and 'number' in allowed):
        raise ValueError(f'{path} 参数类型应为 {types}。')
    if 'enum' in schema and value not in schema['enum']:
        raise ValueError(f'{path} 必须是 {schema["enum"]} 之一。')
    if actual in ('number', 'integer'):
        if (actual == 'number' and not math.isfinite(value)) or not (
            schema.get('minimum', -math.inf) <= value <= schema.get('maximum', math.inf)
        ):
            raise ValueError(f'{path} 数值超出允许范围。')
    if isinstance(value, dict):
        missing = [k for k in schema.get('required', []) if k not in value]
        if missing:
            raise ValueError(f'工具 {path} 缺少必填参数：{", ".join(missing)}')
        for key, sub in schema.get('properties', {}).items():
            if key in value:
                validate_arguments(sub, value[key], f'{path}.{key}')
    elif isinstance(value, list):
        if not schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', math.inf):
            raise ValueError(f'{path} 数组长度不正确。')
        if 'items' in schema:
            for index, item in enumerate(value):
                validate_arguments(schema['items'], item, f'{path}[{index}]')


def action_signature(name: str, args: dict[str, Any], external: bool) -> str:
    if external and isinstance(args.get('prompt'), str):
        args = {**args, 'prompt': args['prompt'].strip().rstrip('。.!！?？')}
    return f'{name}:{compact_json(args)}'


_CALL_LIMITS = {'canvas_observe': 2, 'command_search': 3, 'command_batch': 6}


@dataclass
class TurnGuard:
    attempts: Counter[str] = field(default_factory=Counter)
    failures: Counter[str] = field(default_factory=Counter)
    repeats: Counter[str] = field(default_factory=Counter)
    declined: set[str] = field(default_factory=set)
    generated: bool = False
    relative_writes: set[str] = field(default_factory=set)
    last_write: str | None = None

    def check(self, name: str, signature: str, external: bool) -> str | None:
        if signature in self.declined:
            return '本轮此操作已被拒绝，请勿再次申请。'
        if signature in self.relative_writes:
            return '本轮已执行相同的相对变换，不重复累加。请回读图层确认位置。'
        if name == 'create_text_layer' and signature == self.last_write:
            return '已创建相同文字层，请用 edit_text_layer 调整现有图层，避免叠字。'
        if external and self.generated:
            return '本轮已成功生图，请基于现有图层精修，避免重复扣费。'
        if self.failures[name] >= (2 if external else 3):
            return f'工具 {name} 已连续失败 {self.failures[name]} 次，请说明错误并停止重试。'
        if self.repeats[signature] >= 2:
            return f'工具 {name} 已使用相同参数重复调用 2 次，请根据已有结果调整策略。'
        if name in _CALL_LIMITS and self.attempts[name] >= _CALL_LIMITS[name]:
            return f'{name} 已达到单轮上限，请利用已有结果或直接调用排版、图层等高阶工具。'
        return None

    def started(self, name: str, signature: str) -> None:
        self.attempts[name] += 1
        self.repeats[signature] += 1

    def succeeded(self, name: str, signature: str, *, write: bool, generated: bool, args: dict[str, Any]) -> None:
        self.failures[name] = 0
        if write:
            if name == 'snapshot_undo':
                self.relative_writes.clear()
            elif ((name == 'edit_text_layer' and (args.get('dx') or args.get('dy')))
                  or (name == 'set_layer_props' and args.get('transform'))):
                self.relative_writes.add(signature)
            self.last_write = signature
            self.repeats.clear()
        self.generated |= generated


def _document_key(path: Any) -> str:
    if not path:
        return '(当前画布)'
    try:
        return str(resolve_user_path(str(path), must_exist=False))
    except (OSError, RuntimeError, ValueError):
        return str(path)


def requests_export(text: str) -> bool:
    """只提取明确的导出请求。保留普通问答和否定指令。"""
    if re.search(r'怎么|如何|能否|是否|什么|为什么|教我|告诉我|[?？]', text):
        return False
    return any(re.search(r'导出|批量出图|\bexport\b', part, re.I)
               and not re.search(r'(?:不|别|无需|取消|暂缓|不要|不用|do not|don.t)\s*(?:再|立即|自动|批量)?(?:导出|出图|export)', part, re.I)
               for part in re.split(r'[，。！？,\n]', text))


def export_count(text: str) -> int | None:
    count = re.search(r'导出(?:了|为)?\s*(\d+|[一二两三四五六七八九十])\s*(?:个|种)?尺寸', text)
    if not count:
        return None
    value = count[1].replace('两', '二')
    return int(value) if value.isdecimal() else '〇一二三四五六七八九十'.index(value)


def verified_outputs(result: dict[str, Any], counts: set[int]) -> int:
    """引擎已解码验证尺寸。完成判定还需核实清单所列文件已发布。"""
    folder = result.get('delivery_dir')
    manifest = result.get('manifest')
    docs = manifest.get('documents') if isinstance(manifest, dict) else None
    if not folder or not docs:
        return 0
    files = set()
    try:
        for doc in docs:
            if not doc.get('outputs'):
                return 0
            if counts and counts != {len({tuple(item['pixels']) for item in doc['outputs']})}:
                return 0
            for item in doc['outputs']:
                file = Path(folder) / item['file']
                if not file.is_file() or file.stat().st_size != item['bytes'] or item['bytes'] <= 0:
                    return 0
                files.add(file)
    except (OSError, KeyError, TypeError, AttributeError):
        return 0
    return len(files)


@dataclass
class TurnReview:
    """只跟踪本轮未解决的写入、排版及交付问题。只读查询不能消除写入错误。"""
    live_document: str | None = None
    plan: TaskPlan = field(default_factory=TaskPlan)
    export_requested: bool = False
    require_text_edit: bool = False
    edited_text: set[str] = field(default_factory=set)
    before_edit: dict[str, bool] = field(default_factory=dict)
    requested_count: int | None = None
    output_count: int = 0
    performed: set[str] = field(default_factory=set)
    missing: list[str] = field(default_factory=list)
    delivered: dict[tuple[str, ...], dict[str, Any]] = field(default_factory=dict)
    observation_error: str | None = None
    refused_layout: dict[str, tuple[tuple[str, str, str], str]] = field(default_factory=dict)
    failed_targets: dict[str, tuple[tuple[str, str, str], str | None]] = field(default_factory=dict)
    failures: dict[tuple[str, str, str], str] = field(default_factory=dict)
    warnings: dict[tuple[str, int], str] = field(default_factory=dict)
    exports: dict[tuple[str, ...], str] = field(default_factory=dict)
    failed_exports: set[tuple[str, ...]] = field(default_factory=set)
    deferred_exports: set[tuple[str, ...]] = field(default_factory=set)
    before: dict[str, tuple[str, dict[int, str]]] = field(default_factory=dict)

    def _document(self, path: Any) -> str:
        if self.live_document and (not path or path == Path(self.live_document).name):
            path = self.live_document
        return _document_key(path)

    def _sources(self, args: dict[str, Any]) -> tuple[str, ...]:
        sources = args.get('sources') or [self.live_document]
        if not isinstance(sources, list):
            sources = [sources]
        return tuple(sorted(self._document(path) for path in sources))

    def exports_live_canvas(self, args: dict[str, Any]) -> bool:
        return not args.get('sources') or self._document(None) in self._sources(args)

    def progress(self, *, for_planner: bool = False) -> list[dict[str, Any]]:
        files = self.output_count
        if for_planner and self.plan.goals and self.delivered:
            counts = {self.requested_count} if self.requested_count is not None else set()
            files = sum(verified_outputs(result, counts) for sources, result in self.delivered.items()
                        if self.plan.document in sources)
        return self.plan.progress(self.export_requested, self.requested_count, files)

    def export_blocker(self, args: dict[str, Any]) -> str | None:
        sources = self._sources(args)
        for (doc, tool, _), error in self.failures.items():
            if doc in sources:
                return f'{tool} 未成功，已暂停导出。请先修正写入再重试导出。{error}'
        for (doc, layer), warning in self.warnings.items():
            if doc in sources:
                return f'图层 #{layer} 尚未通过校验。请用 edit_text_layer 修正该层后再导出。{warning}'
        pending = self.plan.pending(sources)
        if pending:
            return '已暂停导出，请先完成并核实：' + '、'.join(pending)
        if self.require_text_edit and self.export_requested and not self.edited_text.intersection(sources):
            return '尚未执行要求的文字修改，已暂停导出。'
        return None

    def record(self, tool: str, args: dict[str, Any], result: dict[str, Any], ok: bool,
               call_id: str = '') -> None:
        error = str(result.get('error') or result.get('message') or '未执行')[:300]
        if tool == 'canvas_observe':
            self.observation_error = None if ok else error
            return
        if tool == 'batch_export':
            sources = self._sources(args)
            self.deferred_exports.discard(sources)
            if result.get('deferred'):
                if sources not in self.failed_exports:
                    self.deferred_exports.add(sources)
            elif not ok:
                self.failed_exports.add(sources)
            if ok:
                self.failed_exports.discard(sources)
                self.exports.pop(sources, None)
                self.delivered[sources] = result
            else:
                self.exports[sources] = '修正后需要重新导出。' if result.get('deferred') else error
            return

        src = self._document(args.get('document_path'))
        dest = result.get('output') or args.get('output_path')
        doc = _document_key(dest) if dest else src
        ref = args.get('layer', args.get('clip_to_layer'))
        if tool == 'create_text_layer':
            ref = args.get('layer_name') or args.get('text')
        key = (doc, tool, compact_json(ref))
        if not ok:
            # 新失败替代同一目标的旧证据，防止把状态未知的写入当成上一次安全拒绝。
            for records in (self.failed_targets, self.refused_layout):
                for cid, (old_key, _) in list(records.items()):
                    if old_key == key:
                        del records[cid]
            self.failures[key] = error
            if call_id and result.get('layout_rejected') and args.get('text'):
                self.refused_layout[call_id] = (key, args['text'])
            if tool == 'edit_text_layer' and call_id and ('找不到图层' in error or '同名项' in error):
                self.failed_targets[call_id] = (key, args.get('text'))
            return

        previous = self.plan.document
        self.plan.record(src, doc, tool, result)
        # 单稿抠图或另存切换工作文件时，尚未执行的导出随目标迁移。真实失败与多稿请求不能移除。
        if src != doc and previous == src and self.plan.document == doc and (src,) in self.deferred_exports:
            self.deferred_exports.remove((src,))
            error = self.exports.pop((src,), None)
            if (doc,) not in self.exports:
                self.deferred_exports.add((doc,))
                if error:
                    self.exports[(doc,)] = error
        self.performed.add(tool)
        self.failures.pop(key, None)
        self.failures.pop((doc, tool, 'null'), None)
        if result.get('placement_verified') is False:
            self.failures[key] = '置入命令已提交，未能回读新图层边界。请先查看画布，避免重复置入。'
        # 文案相同不能证明是同一目标。换引用重试必须指明失败的调用。
        retry_id = args.get('retry_of')
        retry = (self.failed_targets.get(retry_id) or self.refused_layout.get(retry_id)) if isinstance(retry_id, str) else None
        if retry and retry[0][:2] == (doc, tool) and retry[1] == args.get('text'):
            self.failures.pop(retry[0], None)
        for sources in list(self.delivered):
            if doc in sources:
                del self.delivered[sources]
                self.deferred_exports.add(sources)
                self.exports[sources] = '导出后又修改了源稿，请重新导出。'

        # 同一稿件内按 ID 跟踪排版状态。另存继承源图层告警，撤销恢复快照前的告警。
        snapshot = result.get('snapshot_id')
        if tool == 'snapshot_undo':
            if snapshot in self.before:
                path, restored = self.before[snapshot]
                self._replace_warnings(path, restored)
                if not self.before_edit.get(snapshot):
                    self.edited_text.discard(path)
                # 引擎在恢复快照时也会丢弃同一文件更晚的快照。
                for sid in reversed(list(self.before)):
                    if self.before[sid][0] == path:
                        del self.before[sid]
                        self.before_edit.pop(sid, None)
                    if sid == snapshot:
                        break
            return
        if snapshot:
            self.before[snapshot] = (doc, self._layer_warnings(doc))
            self.before_edit[snapshot] = doc in self.edited_text
        if tool == 'edit_text_layer' or src in self.edited_text:
            self.edited_text.add(doc)
        if doc != src:
            self._replace_warnings(doc, self._layer_warnings(src))
        if tool in ('edit_text_layer', 'create_text_layer') and 'verification_warnings' in result:
            layer = result.get('layer_id')
            if type(layer) is not int:
                self.failures[key] = '未能回读文字图层 ID，请重新检查文档。'
            elif result['verification_warnings']:
                self.warnings[doc, layer] = ' '.join(map(str, result['verification_warnings']))[:300]
            else:
                self.warnings.pop((doc, layer), None)

    def _layer_warnings(self, doc: str) -> dict[int, str]:
        return {layer: text for (path, layer), text in self.warnings.items() if path == doc}

    def _replace_warnings(self, doc: str, restored: dict[int, str]) -> None:
        for layer in self._layer_warnings(doc):
            del self.warnings[doc, layer]
        for layer, warning in restored.items():
            self.warnings[doc, layer] = warning

    @property
    def latest_snapshot(self) -> str | None:
        return next(reversed(self.before), None)

    def finalize(self, active: str | None, reply: str) -> None:
        reply = instructions(reply)
        self.missing = self.plan.pending((self._document(active),))
        if (not self.plan.goals and self.require_text_edit and self.export_requested and not self.failures
                and not self.exports and self._document(active) not in self.edited_text):
            self.missing.append('未核实要求的文字修改。')
        elif not self.missing and not self.performed and not self.failures and re.search(r'已(?:经)?(?:帮你|为你)?(?:修改|改好|编辑|调整|移动|隐藏|置入)了?', reply):
            self.missing.append('未记录到成功的稿件修改，请检查目标文档。')
        claimed = re.search(r'(?:已|成功|帮你)[^。！？\n]{0,18}(?<!未)(?<!不)导出|导出(?:了|成功|完成)', reply)
        if not (self.export_requested or claimed or self.delivered) or self.exports:
            return
        doc = self._document(active)
        receipts = [res for sources, res in self.delivered.items()
                    if doc in sources or (not active and not self.live_document)]
        counts = {n for n in (self.requested_count, export_count(reply)) if n is not None}
        self.output_count = sum(verified_outputs(result, counts) for result in receipts)
        if not self.output_count and (self.export_requested or claimed):
            self.exports[(doc,)] = '没有核实当前稿件的文件或尺寸，请检查交付清单并按需重新导出。'

    def has_issues(self) -> bool:
        return bool(self.failures or self.warnings or self.exports or self.observation_error or self.missing)

    def issues(self) -> list[dict[str, Any]]:
        return [
            *({'kind': 'missing_action', 'message': error} for error in self.missing),
            *([{'kind': 'observation_failed', 'message': self.observation_error}] if self.observation_error else []),
            *({'kind': 'write_failed', 'document': doc, 'tool': tool, 'message': error}
              for (doc, tool, _), error in self.failures.items()),
            *({'kind': 'text_layout', 'document': doc, 'layer_id': layer, 'message': warning}
              for (doc, layer), warning in self.warnings.items()),
            *({'kind': 'export_failed', 'sources': list(sources), 'message': error}
              for sources, error in self.exports.items()),
        ]


def diagnostic_summary(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """从实际测量生成简短诊断。中途被舍弃的试排结果与最终提交结果分开。"""
    diagnostics = []
    for entry in trace:
        payload = entry.get('result') if entry.get('ok') else entry
        if not isinstance(payload, dict):
            continue
        common = {'tool': entry['tool'], 'call_id': entry['tool_call_id'], 'committed': entry['ok']}
        layout = payload.get('visual_review')
        if isinstance(layout, dict) and layout.get('initial'):
            diagnostics.append({**common, 'kind': 'layout', 'layer_id': payload.get('layer_id'),
                                'problems': layout['initial'].get('problems', []),
                                'trials': len(layout.get('trials', [])),
                                'before': layout['initial'].get('bounds'), 'after': (layout.get('final') or {}).get('bounds'),
                                'verified': layout.get('verified') is True})
        matte = payload.get('matte_review')
        if isinstance(matte, dict):
            diagnostics.append({**common, 'kind': 'matte', 'selected': matte.get('selected'),
                                'verified': matte.get('verified') is True, 'regions': matte.get('regions', []),
                                'failed': matte.get('failed', [])})
    return diagnostics


def review_message(issues: list[dict[str, Any]]) -> str:
    lines = []
    for issue in issues[:4]:
        if issue['kind'] == 'missing_action':
            label = '修改未核实'
        elif issue['kind'] == 'observation_failed':
            label = '未能观察画布，无法确认画面'
        elif issue['kind'] == 'export_failed':
            name = '、'.join(Path(path).name for path in issue['sources'])
            label = f'{name} 未导出或未核实'
        else:
            name = Path(issue['document']).name
            label = f"{name} 图层 #{issue['layer_id']}" if 'layer_id' in issue else f"{name} 的 {issue['tool']} 未成功"
        lines.append(f"{label}。{issue['message']}")
    if len(issues) > 4:
        lines.append(f'另有 {len(issues) - 4} 项待检查。')
    return '\n'.join(lines)
