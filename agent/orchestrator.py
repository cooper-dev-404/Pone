"""P一下 全能设计 Agent 编排器（See → Plan → Act → Verify 闭环 + 上下文压缩 + 会话持久化 + 中断取消 + 审批门禁）。"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import secrets
import threading
import time
from typing import Any, Callable

from . import brand_kit
from .config import AgentConfig, sessions_dir
from .model_client import OpenAICompatClient, UsageStats
from .tools_registry import DesignToolRegistry


# 固定在首条消息的系统提示词：不含动态时间戳，确保 DeepSeek Prefix Cache 高命中率。
STATIC_SYSTEM_PROMPT = """你是「P一下 AI 设计助手」，内置在专业位图编辑器 P一下（PhotoCraft 0.23.1 引擎）中的全能设计师搭档。

你的核心工作准则（必须严格遵守）：
1. **非破坏性优先**：始终保留真实可编辑图层、文字图层、调整层、蒙版与智能对象。绝不随意拼合或栅格化文字，修复与生成结果一律输出到独立新图层。
2. **先看稿再动手（See → Plan → Act → Verify）**：
   - 修改前先用 `doc_summary` 了解图层、文字、蒙版和选区结构；若用户已在画布上框选区域，可直接调用 `retouch_region` 或 `generative_fill` 并省略 `rect` 复用选区。
   - 优先使用高层工具（`edit_text_layer`、`adjust_layer_color`、`replace_smart_object`、`retouch_region`、`generative_fill`、`smart_relight_and_grade`、`batch_export`、`check_fonts`、`check_links`）。
   - 需要底层冷门操作时，先用 `command_search` 查准命令 ID 与参数，再用 `command_batch` 一次批量执行以节省轮次。
3. **自动验收与自愈**：
   - 修改文字后，检查返回的 `verification_warnings`（如溢出或超画板）；若出现问题，主动调整字号/文案重试。
   - 若配置了视觉模型，在涉及构图/杂物坐标定位或最终复核时按需调用 `canvas_observe`。
4. **遇到环境或文件缺失立即停止汇报**：如果工具返回「找不到文件」或「未找到 PhotoCraft 0.23.1 CLI」，**不要**反复猜路径重试，直接停止并向用户说明缺失的路径或安装命令。
5. **中文简洁汇报**：完成任务后用清晰的中文汇报改了哪些图层、校验结果及如何撤销回退。
"""

MAX_PERSISTED_UI_ITEMS = 80
OLD_TOOL_FOLD_THRESHOLD = 480


@dataclass
class PendingApproval:
    approval_id: str
    session_id: str
    tool_name: str
    arguments: dict[str, Any]
    reason: str
    created_at: float
    event: threading.Event = field(default_factory=threading.Event)
    approved: bool | None = None


@dataclass
class AgentSession:
    session_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    ui_items: list[dict[str, Any]] = field(default_factory=list)
    usage: UsageStats = field(default_factory=UsageStats)
    active_document: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not self.messages:
            self.messages = [{'role': 'system', 'content': STATIC_SYSTEM_PROMPT}]


class AgentOrchestrator:
    """管理多会话状态、DeepSeek+VLM 编排循环、上下文裁剪、持久化、取消与人类审批。"""

    def __init__(
        self,
        config: AgentConfig,
        registry: DesignToolRegistry,
        model_client: OpenAICompatClient,
        persist_dir: Path | None = None,
    ):
        self.config = config
        self.registry = registry
        self.model_client = model_client
        self._persist_dir = persist_dir or sessions_dir()
        self._sessions: dict[str, AgentSession] = {}
        self._approvals: dict[str, PendingApproval] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def _session_file(self, session_id: str) -> Path:
        safe = ''.join(ch for ch in session_id if ch.isalnum() or ch in ('-', '_')) or 'default'
        return self._persist_dir / f'{safe}.json'

    def _latest_pointer(self) -> Path:
        return self._persist_dir / 'latest.json'

    def _save_session(self, session: AgentSession) -> None:
        try:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                'session_id': session.session_id,
                'active_document': session.active_document,
                'created_at': session.created_at,
                'updated_at': session.updated_at,
                'usage': {
                    'prompt_tokens': session.usage.prompt_tokens,
                    'cache_hit_tokens': session.usage.cache_hit_tokens,
                    'completion_tokens': session.usage.completion_tokens,
                    'estimated_cost_cny': session.usage.estimated_cost_cny,
                    'calls': session.usage.calls,
                },
                'messages': session.messages[-60:],
                'ui_items': session.ui_items[-MAX_PERSISTED_UI_ITEMS:],
            }
            target = self._session_file(session.session_id)
            _atomic_write_json(target, payload)
            _atomic_write_json(self._latest_pointer(), {'session_id': session.session_id, 'updated_at': session.updated_at})
        except Exception:
            pass

    def _load_session_from_disk(self, session_id: str) -> AgentSession | None:
        path = self._session_file(session_id)
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(raw, dict):
                return None
            msgs = raw.get('messages')
            if not isinstance(msgs, list) or not msgs:
                msgs = [{'role': 'system', 'content': STATIC_SYSTEM_PROMPT}]
            else:
                # 保证系统提示词始终与当前版本一致
                if msgs[0].get('role') == 'system':
                    msgs[0] = {'role': 'system', 'content': STATIC_SYSTEM_PROMPT}
                else:
                    msgs.insert(0, {'role': 'system', 'content': STATIC_SYSTEM_PROMPT})
            u = raw.get('usage') if isinstance(raw.get('usage'), dict) else {}
            usage = UsageStats(
                prompt_tokens=int(u.get('prompt_tokens') or 0),
                cache_hit_tokens=int(u.get('cache_hit_tokens') or 0),
                completion_tokens=int(u.get('completion_tokens') or 0),
                estimated_cost_cny=float(u.get('estimated_cost_cny') or 0.0),
                calls=int(u.get('calls') or 0),
            )
            return AgentSession(
                session_id=str(raw.get('session_id') or session_id),
                messages=msgs,
                ui_items=list(raw.get('ui_items') or [])[-MAX_PERSISTED_UI_ITEMS:],
                usage=usage,
                active_document=raw.get('active_document'),
                created_at=float(raw.get('created_at') or time.time()),
                updated_at=float(raw.get('updated_at') or time.time()),
            )
        except Exception:
            return None

    def get_or_create_session(self, session_id: str | None = None) -> AgentSession:
        with self._lock:
            sid = session_id or f'sess-{secrets.token_hex(6)}'
            if sid not in self._sessions:
                loaded = self._load_session_from_disk(sid) if session_id else None
                self._sessions[sid] = loaded or AgentSession(session_id=sid)
            return self._sessions[sid]

    def new_session(self) -> dict[str, Any]:
        """创建全新空白会话并更新 latest 指针。"""
        session = self.get_or_create_session(None)
        self._save_session(session)
        return {
            'session_id': session.session_id,
            'ui_items': [],
            'usage': session.usage.to_dict(),
        }

    def latest_session(self) -> dict[str, Any] | None:
        """恢复最近一次持久化的对话会话，供 P一下.app 启动时还原历史记录。"""
        ptr = self._latest_pointer()
        sid: str | None = None
        if ptr.is_file():
            try:
                meta = json.loads(ptr.read_text(encoding='utf-8'))
                if isinstance(meta, dict) and meta.get('session_id'):
                    sid = str(meta['session_id'])
            except Exception:
                sid = None
        if not sid:
            return None
        session = self.get_or_create_session(sid)
        return {
            'session_id': session.session_id,
            'active_document': session.active_document,
            'ui_items': session.ui_items[-MAX_PERSISTED_UI_ITEMS:],
            'usage': session.usage.to_dict(),
            'updated_at': session.updated_at,
        }

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    'session_id': s.session_id,
                    'active_document': s.active_document,
                    'turns': sum(1 for m in s.messages if m.get('role') == 'user'),
                    'usage': s.usage.to_dict(),
                    'updated_at': s.updated_at,
                }
                for s in self._sessions.values()
            ]

    def cancel_session(self, session_id: str | None = None) -> dict[str, Any]:
        """立即中断正在进行的流式生成、工具循环或等待中的审批。"""
        cancelled_ids: list[str] = []
        with self._lock:
            targets = [session_id] if session_id else list(self._cancel_events.keys())
            for sid in targets:
                ev = self._cancel_events.get(sid)
                if ev is not None:
                    ev.set()
                    cancelled_ids.append(sid)
            for apr in self._approvals.values():
                if not session_id or apr.session_id == session_id:
                    apr.approved = False
                    apr.event.set()
        return {'cancelled': bool(cancelled_ids), 'session_ids': cancelled_ids}

    def resolve_approval(self, approval_id: str, approved: bool) -> dict[str, Any]:
        with self._lock:
            item = self._approvals.get(approval_id)
            if not item:
                raise KeyError(f'未找到待审批项：{approval_id}')
            item.approved = bool(approved)
            item.event.set()
            return {'approval_id': approval_id, 'approved': item.approved}

    def run_turn(
        self,
        user_message: str,
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
        emit: Callable[[str, dict[str, Any]], None] | None = None,
        auto_approve: bool = False,
    ) -> dict[str, Any]:
        """执行一轮用户指令（支持多步 Tool Calling、上下文折叠、中断取消、流式事件与高风险审批）。"""
        def _emit(event_type: str, data: dict[str, Any]) -> None:
            if emit is not None:
                emit(event_type, data)

        session = self.get_or_create_session(session_id)
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_events[session.session_id] = cancel_ev

        try:
            return self._run_turn_inner(session, user_message, context, _emit, auto_approve, cancel_ev)
        finally:
            with self._lock:
                if self._cancel_events.get(session.session_id) is cancel_ev:
                    self._cancel_events.pop(session.session_id, None)
            self._save_session(session)

    def _run_turn_inner(
        self,
        session: AgentSession,
        user_message: str,
        context: dict[str, Any] | None,
        _emit: Callable[[str, dict[str, Any]], None],
        auto_approve: bool,
        cancel_ev: threading.Event,
    ) -> dict[str, Any]:
        ctx = context or {}
        if ctx.get('document_path'):
            session.active_document = str(ctx['document_path'])

        raw_user_text = user_message.strip()
        user_content = raw_user_text
        ctx_lines: list[str] = []
        if ctx:
            if ctx.get('document_path'):
                ctx_lines.append(f'当前文档：{ctx["document_path"]}')
            if ctx.get('selected_layer'):
                ctx_lines.append(f'当前选中图层：{ctx["selected_layer"]}')
            sel_bounds = ctx.get('selection_bounds')
            if isinstance(sel_bounds, list) and len(sel_bounds) == 4:
                ctx_lines.append(f'当前画布选区坐标：{sel_bounds}（调用 retouch_region / generative_fill 可省略 rect 直接复用选区）')
            elif ctx.get('has_selection'):
                live_sel = self.registry.backend.active_selection_bounds(ctx.get('document_path'))
                if live_sel:
                    ctx_lines.append(f'当前画布选区坐标：{live_sel}（调用 retouch_region / generative_fill 可省略 rect 直接复用选区）')
                else:
                    ctx_lines.append('当前画布存在选区（调用 retouch_region / generative_fill 可省略 rect 直接复用选区）')
            if ctx.get('reference_image_path'):
                ctx_lines.append(f'用户附带参考图：{ctx["reference_image_path"]}')
        brand_summary = brand_kit.active_brand_summary()
        if brand_summary:
            ctx_lines.append(f'品牌规范：{brand_summary}')
        if self.registry.backend.is_bridge:
            ctx_lines.append('引擎状态：已直连 P一下 实时画布（编辑当前打开的画布时可省略 document_path，修改会实时反映在屏幕上）')
        if not self.config.vision.is_configured():
            ctx_lines.append('视觉模型：未配置（无需调用 canvas_observe，直接依据工具返回的结构化图层和边界校验汇报）')
        if ctx_lines:
            user_content = f'[画布上下文：{"；".join(ctx_lines)}]\n{user_content}'

        # 仅在进入新用户轮次前折叠更早已完成轮次的冗长 tool JSON，兼顾省 Token 与轮内 Prefix Cache 命中率
        _fold_old_tool_messages(session.messages)

        session.messages.append({'role': 'user', 'content': user_content})
        session.ui_items.append({'kind': 'user', 'text': raw_user_text})
        session.updated_at = time.time()
        _emit('session', {'session_id': session.session_id})

        tools_schema = self.registry.openai_tools(
            compact=self.config.compact_tool_schemas,
            include_vision=self.config.vision.is_configured(),
            include_image_gen=self.config.image_gen.is_configured(),
        )
        tool_trace: list[dict[str, Any]] = []
        final_text = ''
        cancelled = False

        for step in range(1, self.config.max_steps_per_turn + 1):
            if cancel_ev.is_set():
                cancelled = True
                break
            _emit('step_start', {'step': step, 'max_steps': self.config.max_steps_per_turn})

            def _on_delta(kind: str, piece: str) -> None:
                if not cancel_ev.is_set():
                    _emit('delta', {'kind': kind, 'text': piece})

            turn = self.model_client.chat(
                messages=session.messages,
                tools=tools_schema,
                on_delta=_on_delta if _emit is not None else None,
                cancel_event=cancel_ev,
            )
            session.usage.add(turn.model, turn.usage)
            _emit('usage', session.usage.to_dict())

            if cancel_ev.is_set() or turn.finish_reason == 'cancelled':
                cancelled = True
                final_text = (turn.content + '\n\n（已停止生成）').strip() if turn.content else '已停止生成。'
                break

            assistant_msg: dict[str, Any] = {'role': 'assistant', 'content': turn.content or ''}
            if turn.tool_calls:
                assistant_msg['tool_calls'] = turn.tool_calls
            session.messages.append(assistant_msg)
            session.updated_at = time.time()

            if not turn.tool_calls:
                final_text = turn.content
                break

            for tc in turn.tool_calls:
                if cancel_ev.is_set():
                    cancelled = True
                    break
                tc_id = tc.get('id') or f'call-{secrets.token_hex(4)}'
                fn = tc.get('function') or {}
                tool_name = str(fn.get('name') or '')
                raw_args = fn.get('arguments') or '{}'
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError as err:
                    parsed_args = {}
                    tool_output = {'error': f'工具参数 JSON 解析失败：{err}'}
                    _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': tool_output})
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': json.dumps(tool_output, ensure_ascii=False),
                    })
                    continue

                if (
                    session.active_document
                    and 'document_path' not in parsed_args
                    and tool_name in {
                        'doc_summary', 'render_preview', 'canvas_observe', 'edit_text_layer',
                        'adjust_layer_color', 'replace_smart_object', 'set_layer_props',
                        'apply_preset_action', 'retouch_region', 'command_batch', 'check_fonts',
                        'check_links', 'package_links', 'place_generated_layer',
                        'generative_fill', 'generative_expand', 'semantic_matte',
                        'upscale_document', 'smart_relight_and_grade',
                    }
                    and not self.registry.backend.is_bridge
                ):
                    parsed_args['document_path'] = session.active_document

                _emit('tool_call', {'tool': tool_name, 'arguments': parsed_args})

                needs_confirm, reason = self.registry.needs_confirmation(tool_name, parsed_args)
                if needs_confirm and not auto_approve:
                    approval = PendingApproval(
                        approval_id=f'apr-{secrets.token_hex(6)}',
                        session_id=session.session_id,
                        tool_name=tool_name,
                        arguments=parsed_args,
                        reason=reason,
                        created_at=time.time(),
                    )
                    with self._lock:
                        self._approvals[approval.approval_id] = approval
                    _emit('approval_required', {
                        'approval_id': approval.approval_id,
                        'tool': tool_name,
                        'arguments': parsed_args,
                        'reason': reason,
                    })
                    approved = approval.event.wait(timeout=300.0) and bool(approval.approved)
                    with self._lock:
                        self._approvals.pop(approval.approval_id, None)
                    if cancel_ev.is_set():
                        cancelled = True
                        break
                    if not approved:
                        tool_output = {'cancelled': True, 'message': '用户取消了此高风险操作。'}
                        tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': False, 'cancelled': True})
                        _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': tool_output})
                        session.messages.append({
                            'role': 'tool',
                            'tool_call_id': tc_id,
                            'content': json.dumps(tool_output, ensure_ascii=False),
                        })
                        continue

                try:
                    result = self.registry.call(tool_name, parsed_args, usage_sink=session.usage)
                    compact_for_llm = _strip_large_blobs(result)
                    tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': True, 'result': compact_for_llm})
                    _emit('tool_result', {'tool': tool_name, 'ok': True, 'result': compact_for_llm})
                    session.ui_items.append({
                        'kind': 'tool',
                        'tool': tool_name,
                        'ok': True,
                        'detail': json.dumps(compact_for_llm, ensure_ascii=False)[:400],
                        'variants': compact_for_llm.get('variants_created') if isinstance(compact_for_llm, dict) else None,
                    })
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': json.dumps(compact_for_llm, ensure_ascii=False),
                    })
                except Exception as err:
                    err_payload = {'error': str(err)}
                    tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': False, 'error': str(err)})
                    _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': err_payload})
                    session.ui_items.append({
                        'kind': 'tool',
                        'tool': tool_name,
                        'ok': False,
                        'detail': str(err)[:300],
                    })
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': json.dumps(err_payload, ensure_ascii=False),
                    })
            if cancelled:
                break
        else:
            if not cancelled:
                final_text = final_text or f'已达到单轮最大工具步数上限（{self.config.max_steps_per_turn} 步），请查看以上执行结果或继续指示下一步。'

        if cancelled and not final_text:
            final_text = '已停止生成。'
        if final_text:
            session.ui_items.append({'kind': 'assistant', 'text': final_text})

        summary = {
            'session_id': session.session_id,
            'reply': final_text,
            'cancelled': cancelled,
            'tool_trace': tool_trace,
            'usage': session.usage.to_dict(),
        }
        _emit('done', summary)
        return summary


def _fold_old_tool_messages(messages: list[dict[str, Any]], keep_recent_user_turns: int = 2) -> int:
    """将较早已完成用户轮次中过长的 tool 返回 JSON 折叠为简短摘要，防止多轮上下文膨胀。"""
    user_indices = [idx for idx, msg in enumerate(messages) if msg.get('role') == 'user']
    if len(user_indices) < keep_recent_user_turns:
        return 0
    cutoff = user_indices[-keep_recent_user_turns]
    folded = 0
    for idx in range(1, cutoff):
        msg = messages[idx]
        if msg.get('role') != 'tool':
            continue
        content = str(msg.get('content') or '')
        if len(content) <= OLD_TOOL_FOLD_THRESHOLD or '"folded": true' in content:
            continue
        preview = content[:180].replace('\n', ' ')
        msg['content'] = json.dumps(
            {'folded': True, 'original_chars': len(content), 'summary': preview + '…'},
            ensure_ascii=False,
        )
        folded += 1
    return folded


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + '\n'
    tmp = target.with_suffix('.tmp')
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, text.encode('utf-8'))
    finally:
        os.close(fd)
    tmp.replace(target)


def _strip_large_blobs(obj: Any) -> Any:
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k.startswith('_'):
                continue
            if k == 'png_base64' and isinstance(v, str) and len(v) > 200:
                cleaned[k] = f'<omitted png base64 ({len(v)} chars); use canvas_observe to inspect visually>'
            else:
                cleaned[k] = _strip_large_blobs(v)
        return cleaned
    if isinstance(obj, list):
        return [_strip_large_blobs(item) for item in obj]
    return obj
