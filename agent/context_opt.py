"""Context Engineering v2：面向低成本高缓存命中率的上下文工程模块。

核心技术（对齐 Manus / Anthropic Advanced Tool Use / Claude Code / DeepSeek Disk KV-Cache 最佳实践）：
1. 紧凑画布 DSL（format_layer_tree_dsl）：相比嵌套 JSON 节省 ~65% 图层树 Token；
2. 零额外轮次微摘要预热（build_inline_canvas_outline）：≤30 层画布直接内联骨架与 doc_revision，省掉第 1 轮 doc_summary 往返并防切页错改；
3. 观察外置卸载（offload_large_tool_result）：超长工具输出落盘到 Agent/offload/，仅将精简摘要 + artifact_id 注入上下文；
4. 严格 Append-Only + 高水位纪元压缩（maybe_compact_epoch）：避免逐轮改写旧消息击穿 DeepSeek KV-Cache，仅超阈值时做一次纪元压缩；
5. 确定性序列化与前缀哈希监控（compact_json / compute_prefix_hash）：消除空白符与键序抖动，实时观测缓存稳定性；
6. 工具报错自愈提示（enrich_tool_error）：图层名拼错时自动附带模糊匹配候选名，1 步自愈。
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
from typing import Any

from .config import agent_home
from .layer_context import layer_path, walk_layers


OFFLOAD_CHAR_THRESHOLD = 1400
EPOCH_COMPACT_CHAR_THRESHOLD = 28000  # ~12k-15k tokens（中英混合）


def compact_json(obj: Any) -> str:
    """确定性无多余空白的 JSON 序列化（sort_keys=True 保证 KV-Cache 前缀字节稳定）。"""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def estimate_tokens(text: str) -> int:
    """快速估算中英混合文本 Token 数（仅用于高水位触发与诊断）。"""
    if not text:
        return 0
    ascii_n = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_n
    return max(1, int(ascii_n / 4.0 + non_ascii * 0.65))


def compute_prefix_hash(system_prompt: str, tools_schema: list[dict[str, Any]]) -> str:
    """计算静态前缀（系统提示词 + 工具列表）的短 SHA-256 哈希，用于监控 KV-Cache 稳定性。"""
    blob = system_prompt + '\n' + compact_json(tools_schema)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()[:12]


def _flatten_layers(layers: list[dict[str, Any]], depth: int = 0) -> list[tuple[int, dict[str, Any]]]:
    out: list[tuple[int, dict[str, Any]]] = []
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        out.append((depth, layer))
        children = layer.get('children')
        if isinstance(children, list) and children:
            out.extend(_flatten_layers(children, depth + 1))
    return out


def format_layer_tree_dsl(layers: list[dict[str, Any]], max_layers: int = 60) -> str:
    """将图层树压缩为紧凑可读的单行 DSL，比嵌套 JSON 节省约 60%~70% Token。"""
    flat = _flatten_layers(layers)
    lines: list[str] = []
    for idx, (depth, layer) in enumerate(flat):
        if idx >= max_layers:
            lines.append(f'...(+{len(flat) - max_layers} more layers; use doc_summary if needed)')
            break
        indent = '  ' * depth
        lid = layer.get('id')
        sel = '*' if layer.get('selected') else ''
        vis = '' if layer.get('visible', True) else ' [hidden]'
        kind = str(layer.get('kind') or '?')
        name = str(layer.get('name') or '')
        parts = [f'{indent}#{lid}{sel} {kind} "{name}"{vis}']

        flags: list[str] = []
        if layer.get('clipped'):
            flags.append('clip')
        if layer.get('hasMask'):
            flags.append('mask')
        op = layer.get('opacity')
        if op is not None and float(op) < 0.999:
            flags.append(f'op={round(float(op), 2)}')
        blend = layer.get('blend')
        if blend and blend != 'Normal':
            flags.append(f'blend={blend}')
        if flags:
            parts.append('[' + ','.join(flags) + ']')

        bounds = layer.get('bounds')
        ab = layer.get('artboard')
        if isinstance(ab, dict) and ab.get('rect'):
            r = ab['rect']
            parts.append(f'ab={r[2]}x{r[3]}' if r[0] == 0 and r[1] == 0 else f'ab=({r[0]},{r[1]},{r[2]}x{r[3]})')
        elif isinstance(bounds, list) and len(bounds) == 4:
            parts.append(f'({bounds[0]},{bounds[1]},{bounds[2]}x{bounds[3]})')

        txt = layer.get('text')
        if isinstance(txt, dict):
            content = str(txt.get('content') or '').replace('\n', '\\n')
            if len(content) > 36:
                content = content[:36] + '…'
            fonts = txt.get('fonts') or []
            font_s = f' font={",".join(fonts[:2])}' if fonts else ''
            parts.append(f'text="{content}"{font_s}')

        adj = layer.get('adjustment')
        if isinstance(adj, dict) and adj.get('kind'):
            parts.append(f'adj={adj["kind"]}')

        smart = layer.get('smartSource')
        if isinstance(smart, dict):
            src_label = smart.get('path') or smart.get('name') or smart.get('kind') or 'smart'
            parts.append(f'src={Path(str(src_label)).name if "/" in str(src_label) else src_label}')
        elif smart:
            parts.append(f'src={smart}')

        lines.append(' '.join(parts))
    return '\n'.join(lines)


def build_inline_canvas_outline(
    doc_summary: dict[str, Any],
    *,
    revision: Any = None,
    max_layers: int = 30,
) -> tuple[str, str]:
    """为中小型活跃画布（≤30 层）生成 ~60~150 Token 的微摘要与文档指纹，消除多余的 doc_summary 轮次。"""
    layers = doc_summary.get('layers') or []
    flat = _flatten_layers(layers)
    doc_name = str(doc_summary.get('document') or '(当前画布)')
    w = doc_summary.get('width')
    h = doc_summary.get('height')
    # 部分引擎没有 revision，选区、文字、图层顺序等也能在图层总数不变时改变。
    digest = hashlib.sha256(compact_json(doc_summary).encode('utf-8')).hexdigest()[:24]
    fingerprint = f'{doc_name}|{w}x{h}|n={len(flat)}|rev={revision}|state={digest}'

    header = f'画布 {Path(doc_name).name if "/" in doc_name else doc_name} {w}x{h}'
    if revision is not None:
        header += f' rev={revision}'
    selected = doc_summary.get('selected_layers')
    if selected:
        header += f' 选中图层={selected}'
    if doc_summary.get('selection_bounds'):
        header += f' 选区={doc_summary["selection_bounds"]}'
    elif doc_summary.get('has_selection'):
        header += ' 有选区'
    else:
        header += ' 无选区'
    if len(flat) <= max_layers and flat:
        dsl = format_layer_tree_dsl(layers, max_layers=max_layers)
        return f'{header}（可直接按图层ID/名称操作，无需再调 doc_summary）：\n{dsl}', fingerprint
    return f'{header}（共 {len(flat)} 个图层，可用 doc_summary(query=名称或文案) 定位）', fingerprint


def layer_page(
    document: dict[str, Any], query: str = '', offset: int = 0, threshold: int = OFFLOAD_CHAR_THRESHOLD,
) -> dict[str, Any]:
    """按完整图层行分页。偏移量相对于当前查询结果，保持父组和同名图层可区分。"""
    if not isinstance(query, str) or type(offset) is not int or offset < 0:
        raise ValueError('query 必须是字符串，offset 必须是非负整数。')
    needle = query.strip().casefold()
    rows = []
    for layer, parents in walk_layers(document.get('layers') or []):
        path = layer_path(parents)
        if needle:
            text = (layer.get('text') or {}).get('content') or ''
            if needle.startswith('#') and needle[1:].isdigit():
                if needle[1:] != str(layer.get('id')):
                    continue
            elif needle not in f"{path} / {layer.get('name')} / {text}".casefold():
                continue
        rows.append((layer, path))
    page = {
        'document': document.get('document'),
        'size': [document.get('width'), document.get('height')],
        'has_selection': document.get('has_selection', False),
        'match_count': len(rows),
        'offset': offset,
    }
    for key in ('selected_layers', 'selection_bounds', 'template_slots', 'warnings'):
        if document.get(key):
            page[key] = document[key]
    if 'tab_index' in document:
        page['tab_index'] = document['tab_index']
    if needle:
        page['query'] = query
    # 为索引和后续查询提示留出空间，避免通用结果卸载把整棵树截成 200 字。
    page['hint'] = 'doc_summary 可用 query 查画板、图层名、文案或 #ID，offset 续读。'
    lines = []
    for idx in range(offset, len(rows)):
        layer, path = rows[idx]
        if needle:
            item = {k: v for k, v in layer.items() if k != 'children'}
            line = format_layer_tree_dsl([item])
        else:
            selected = '*' if layer.get('selected') else ''
            hidden = ' [hidden]' if not layer.get('visible', True) else ''
            line = f"#{layer.get('id')}{selected} {layer.get('kind')} {layer.get('name')}{hidden}"
        if path:
            line = f'{path} / {line}'
        candidate = '\n'.join([*lines, line])
        if lines and len(compact_json({**page, 'layers_dsl': candidate, 'next_offset': idx + 1})) > threshold:
            page['next_offset'] = idx
            break
        lines.append(line)
    page['layers_dsl'] = '\n'.join(lines)
    return page


def offload_dir() -> Path:
    override = os.environ.get('PYIXIA_OFFLOAD_DIR')
    if override:
        return Path(override).expanduser()
    return agent_home() / 'offload'


def offload_large_tool_result(tool_name: str, result: Any, threshold: int = OFFLOAD_CHAR_THRESHOLD) -> Any:
    """Filter-Before-Ingestion：超长工具结果落盘到 Agent/offload/，仅向 LLM 返回精简结构化摘要与 artifact_id。"""
    if isinstance(result, dict):
        # 查询和分页结果已按图层边界精简，保留完整索引与续读位置。
        if tool_name == 'doc_summary' and 'layers_dsl' in result:
            return result
        if tool_name == 'doc_summary' and isinstance(result.get('layers'), list):
            raw_len = len(compact_json(result))
            if raw_len > 600:
                dsl = format_layer_tree_dsl(result['layers'], max_layers=80)
                compact_doc: dict[str, Any] = {
                    'document': result.get('document'),
                    'size': [result.get('width'), result.get('height')],
                    'depth': result.get('depth'),
                    'has_selection': result.get('has_selection'),
                    'layers_dsl': dsl,
                }
                if result.get('selected_layers'):
                    compact_doc['selected_layers'] = result['selected_layers']
                if result.get('selection_bounds'):
                    compact_doc['selection_bounds'] = result['selection_bounds']
                if result.get('warnings'):
                    compact_doc['warnings'] = result['warnings']
                if result.get('template_slots'):
                    compact_doc['template_slots'] = result['template_slots']
                if len(compact_json(compact_doc)) <= threshold and len(_flatten_layers(result['layers'])) <= 80:
                    return compact_doc
                return layer_page(result, threshold=threshold)

    serialized = compact_json(result)
    if len(serialized) <= threshold:
        return result

    # 超长结果落盘卸载，返回高信息密度摘要
    artifact_id = f'art-{secrets.token_hex(5)}'
    out_path: str | None = None
    try:
        odir = offload_dir()
        odir.mkdir(parents=True, exist_ok=True)
        target = odir / f'{artifact_id}-{tool_name}.json'
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        out_path = str(target)
    except Exception:
        out_path = None

    summary: dict[str, Any] = {
        'offloaded': True,
        'artifact_id': artifact_id,
        'tool': tool_name,
        'original_chars': len(serialized),
    }
    if out_path:
        summary['artifact_path'] = out_path

    if isinstance(result, dict):
        # 保留所有标量关键字段与截断预览
        for k, v in result.items():
            if k in ('png_base64', 'manifest', 'results', 'matches', 'layers', 'assets'):
                if isinstance(v, list):
                    summary[f'{k}_count'] = len(v)
                    summary[f'{k}_sample'] = v[:5]
                elif isinstance(v, dict):
                    summary[f'{k}_keys'] = list(v.keys())[:10]
                    if 'files' in v and isinstance(v['files'], list):
                        summary['exported_files_count'] = len(v['files'])
                        summary['exported_files_sample'] = v['files'][:5]
                    if 'warnings' in v:
                        summary['warnings'] = v['warnings']
            elif isinstance(v, (str, int, float, bool)) or v is None:
                summary[k] = v[:200] + '…' if isinstance(v, str) and len(v) > 200 else v
            elif isinstance(v, list) and len(v) <= 8:
                summary[k] = v
    else:
        summary['preview'] = serialized[:400] + '…'

    return summary


def maybe_compact_epoch(
    messages: list[dict[str, Any]],
    *,
    char_threshold: int = EPOCH_COMPACT_CHAR_THRESHOLD,
    keep_recent_user_turns: int = 2,
) -> bool:
    """高水位纪元压缩（Epoch Compaction）：平时严格 Append-Only 保 KV-Cache；仅超阈值时做一次纪元摘要。"""
    user_indices = [
        idx for idx, m in enumerate(messages)
        if m.get('role') == 'user' and not str(m.get('content')).startswith('[系统续接]')
    ]
    if len(user_indices) <= keep_recent_user_turns:
        return False
    if sum(len(str(m.get('content') or '')) for m in messages) < char_threshold:
        return False

    cutoff = user_indices[-keep_recent_user_turns]
    if cutoff <= 1:
        return False

    old_slice = messages[1:cutoff]
    user_goals: list[str] = []
    constraints: list[str] = []
    constraint_prefix = '- 较早的保留与限制要求（以当前稿件和最新指令为准） '
    tool_events: list[str] = []
    snapshots: list[str] = []

    for msg in old_slice:
        role = msg.get('role')
        content = str(msg.get('content') or '')
        if role == 'assistant' and content.startswith('[历史纪元摘要'):
            # 仅合并结构化的用户约束，避免将上一份摘要递归塞入新摘要。
            for line in content.splitlines():
                if line.startswith(constraint_prefix):
                    try:
                        earlier = json.loads(line[len(constraint_prefix):])
                    except ValueError:
                        continue
                    if isinstance(earlier, list):
                        constraints.extend(x[:200] for x in earlier if isinstance(x, str))
        elif role == 'user':
            # 去掉画布上下文前缀，只保留核心用户诉求
            if content.startswith('[系统续接]'):
                continue
            clean = content.partition(']\n')[2] if content.startswith('[画布上下文') else content
            user_goals.append(clean.strip()[:80])
            document = re.search(r'当前文档：([^；\]\n]+)', content) if content.startswith('[画布上下文') else None
            label = f'[{document[1][:60]}] ' if document else ''
            for part in re.split(r'[。！\n]', clean):
                if re.search(r'保留|保持|禁止|不能|不要|不可|不得|必须|避免|不许|不动|勿|别改', part):
                    constraints.append((label + part.strip())[:200])
        elif role == 'assistant' and msg.get('tool_calls'):
            for tc in msg.get('tool_calls') or []:
                fn = (tc.get('function') or {}).get('name')
                if fn:
                    tool_events.append(str(fn))
        elif role == 'tool':
            if 'snapshot_id' in content:
                try:
                    parsed = json.loads(content)
                    if isinstance(parsed, dict) and parsed.get('snapshot_id'):
                        snapshots.append(str(parsed['snapshot_id']))
                except Exception:
                    pass

    checkpoint_lines = [
        '[历史纪元摘要 — 以下为较早轮次压缩结果，最新画布状态以当前上下文为准]',
        f'- 历史用户需求({len(user_goals)}轮)：' + ' → '.join(user_goals[-6:]),
    ]
    if constraints:
        recent = list(dict.fromkeys(reversed(constraints)))[:12]
        checkpoint_lines.append(constraint_prefix + compact_json(recent[::-1]))
    if tool_events:
        checkpoint_lines.append(f'- 历史工具请求({len(tool_events)}次)：' + ', '.join(tool_events[-12:]))
    if snapshots:
        checkpoint_lines.append('- 最近快照ID：' + ', '.join(snapshots[-4:]))

    compacted_msg = {'role': 'assistant', 'content': '\n'.join(checkpoint_lines)}
    messages[1:cutoff] = [compacted_msg]
    return True


def maybe_compact_intra_turn(
    messages: list[dict[str, Any]],
    turn_user_idx: int,
    *,
    char_threshold: int = EPOCH_COMPACT_CHAR_THRESHOLD,
    keep_recent_messages: int = 6,
) -> bool:
    """单轮长链条（≥8 步且上下文超阈值）的轮内工作记忆压缩：折叠本轮已完成早期步骤，保留首尾与最近工具往返。"""
    if turn_user_idx < 0 or turn_user_idx + 1 >= len(messages):
        return False
    total_chars = sum(len(str(m.get('content') or '')) for m in messages)
    if total_chars < char_threshold:
        return False

    # 从尾部保留 keep_recent_messages 条，并确保切分点落在 assistant（非 tool）边界，绝不制造悬空 tool_call_id
    cut = len(messages) - keep_recent_messages
    while cut > turn_user_idx + 1 and messages[cut].get('role') == 'tool':
        cut -= 1
    if cut <= turn_user_idx + 3:
        return False

    mid_slice = messages[turn_user_idx + 1:cut]
    done_tools: list[str] = []
    failed_tools: list[str] = []
    snapshots: list[str] = []
    for msg in mid_slice:
        role = msg.get('role')
        if role == 'assistant' and msg.get('tool_calls'):
            for tc in msg.get('tool_calls') or []:
                fn = (tc.get('function') or {}).get('name')
                if fn:
                    done_tools.append(str(fn))
        elif role == 'tool':
            content = str(msg.get('content') or '')
            try:
                parsed = json.loads(content)
            except Exception:
                parsed = None
            if isinstance(parsed, dict):
                if parsed.get('snapshot_id'):
                    snapshots.append(str(parsed['snapshot_id']))
                if parsed.get('error'):
                    failed_tools.append(str(parsed['error'])[:60])

    lines = ['[本轮工作记忆检查点 — 早期步骤已折叠以防上下文膨胀与注意力漂移]']
    if done_tools:
        lines.append(f'- 本轮已调用({len(done_tools)}次)：' + ', '.join(done_tools[-12:]))
    if snapshots:
        lines.append('- 本轮快照：' + ', '.join(snapshots[-4:]))
    if failed_tools:
        lines.append('- 近期失败提示：' + '；'.join(failed_tools[-3:]))
    messages[turn_user_idx + 1:cut] = [
        {'role': 'assistant', 'content': '\n'.join(lines)},
        {'role': 'user', 'content': '[系统续接] 请基于上述本轮工作记忆与最新工具结果继续完成当前设计任务。'},
    ]
    return True


def enrich_tool_error(
    tool_name: str,
    err_text: str,
    *,
    args: dict[str, Any] | None = None,
    layer_names: list[str] | None = None,
    required_params: list[str] | None = None,
    command_suggester: Any = None,
) -> dict[str, Any]:
    """为工具报错补充自愈线索（精确区分未知命令、图层缺失、智能对象类型冲突与必填参数），避免误导性重试。"""
    payload: dict[str, Any] = {'error': err_text}
    low = err_text.lower()
    if 'did you mean' in low:
        return payload
    if 'unknown command' in low:
        m = re.search(r"unknown command\s+[`'\"]([^`'\"]+)[`'\"]", err_text, re.IGNORECASE)
        bad_cmd = m.group(1) if m else ''
        suggestions: list[dict[str, str]] = []
        if callable(command_suggester) and bad_cmd:
            try:
                # 拆分驼峰与点号关键词检索真实 PhotoCraft 命令（如 createSolidFillLayer -> solid, fill）
                tokens = [t.lower() for t in re.findall(r'[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+', bad_cmd) if len(t) >= 3]
                tokens = [t for t in tokens if t not in ('create', 'make', 'add', 'set', 'get', 'the', 'layer')] or [bad_cmd.lower()]
                seen_ids: set[str] = set()
                for tok in tokens[:3]:
                    res = command_suggester(tok, limit=5) or {}
                    for item in (res.get('engine_commands') or []):
                        cid = str(item.get('id') or '')
                        if cid and cid not in seen_ids:
                            seen_ids.add(cid)
                            suggestions.append({'id': cid, 'params': str(item.get('params') or '')[:160]})
                            if len(suggestions) >= 6:
                                break
                    if len(suggestions) >= 6:
                        break
            except Exception:
                pass
        if suggestions:
            payload['suggested_commands'] = suggestions
        if any(k in bad_cmd.lower() for k in ('fill', 'solid', 'color', 'gradient', 'bg', 'background')):
            payload['hint'] = '请直接用常驻工具 adjust_layer_color(create_kind="solidColor"|"gradient", params=...) 新建纯色/渐变填充层，或从 suggested_commands 中选择精确命令 ID，切勿盲猜命令名。'
        else:
            payload['hint'] = '请从 suggested_commands 中选择精确命令 ID，或先调一次 command_search 查询，切勿继续盲猜不存在的命令名。'
        return payload
    if 'smart object' in low and 'pixel layer' in low:
        payload['hint'] = '目标图层是智能对象而非像素层；可先通过 layer.rasterize.layer 栅格化，或使用支持自动栅格化的 semantic_matte。'
        return payload
    is_layer_missing = any(
        kw in low
        for kw in ('not found', 'no layer', 'unknown layer', 'no such layer', '找不到图层', '未找到图层', '不存在该图层')
    )
    if is_layer_missing and args and 'layer' in args and layer_names:
        target = str(args['layer'])
        close = difflib.get_close_matches(target, layer_names, n=5, cutoff=0.3)
        payload['available_layers'] = close or layer_names[:10]
        payload['hint'] = '请从 available_layers 中选择精确图层名或图层 ID 重试。'
    elif required_params:
        missing = [p for p in required_params if not args or p not in args]
        if missing:
            payload['missing_required_params'] = missing
            payload['hint'] = f'缺少必填参数 {missing}，如需完整参数定义可调用 describe_tool。'
    return payload
