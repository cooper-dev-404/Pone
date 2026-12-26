"""P一下 全能设计 Agent 编排器（Context Engineering v2：静态渐进披露 + 微摘要预热 + Append-Only 纪元压缩 + 观察卸载 + 报错自愈）。"""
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
from .context_opt import (
    build_inline_canvas_outline,
    compact_json,
    compute_prefix_hash,
    enrich_tool_error,
    maybe_compact_epoch,
    maybe_compact_intra_turn,
    offload_large_tool_result,
)
from .model_client import OpenAICompatClient, UsageStats
from .tools_registry import DesignToolRegistry


# 固定在首条消息的系统提示词模板：不含动态时间戳，确保 DeepSeek Disk KV-Cache 高命中率。
STATIC_SYSTEM_PROMPT_HEADER = """你是「P一下 AI 设计助手」，内置在专业位图编辑器 P一下（PhotoCraft 0.23.1 引擎）中的全能设计师搭档。

核心准则：
1. **非破坏性优先**：保留可编辑文字/调整/蒙版/智能对象层；修复与生成一律输出到独立新图层。
2. **减少无效往返**：
   - 若画布上下文已内联图层微摘要，直接按图层 ID 或名称执行修改，**无需再调 `doc_summary`**。
   - 若画布已有选区，调 `retouch_region` 或 `generative_fill` 可省略 `rect` 直接复用选区。
   - 常见排版直接用常驻高阶工具一步完成：画布加高/改尺寸用 `resize_canvas`（自动无缝延展底层背景），改标题/加粗/居中用 `edit_text_layer(size_px, bold, align="center")`，新增副标题/祝福语用 `create_text_layer(text, position="bottom", size_px=26)`，**严禁绕路多次调 `command_search` 和 `command_batch` 猜底层命令**。
   - 无先后依赖的多个检查或修改请**单步并行调用**。
3. **分层换主体与生图防循环**：
   - 若原主体是独立图层（如 `商品原图`），直接一次调用 `place_generated_layer(prompt, rect, hide_layer="商品原图", remove_background=true)`（或 `generative_fill`）一步完成隐藏旧层、居中缩放与自动去白底抠图，**无需再调 `semantic_matte` 或手动栅格化/解剪贴**。
   - 外部生图工具（`generative_fill` / `place_generated_layer` / `generative_expand`）**每轮最多成功调用 1 次**；生成后仅做位置/明暗微调或直接向用户汇报，严禁看图后循环重调生图！
4. **专业扩展工具**：高频核心工具已直接挂载；下方目录中的扩展工具可通过 `run_tool(name, arguments)` 调用（不确定参数时直接调 `describe_tool(names)` 查询，不要把 `describe_tool` 包在 `run_tool` 里）：
{specialist_catalog}
5. **遇缺失立即停**：工具返回「找不到文件」或「未找到 CLI」时不要盲目猜路径重试，直接汇报原因。
6. **极简中文汇报**：完成后仅用 3~5 行清晰中文总结改了哪层、校验告警与撤销方式，不复述冗长过程。
"""

MAX_PERSISTED_UI_ITEMS = 80
IMAGE_GEN_TOOLS = frozenset({'generative_fill', 'generative_expand', 'place_generated_layer'})
READ_ONLY_TOOLS = frozenset({'doc_summary', 'render_preview', 'canvas_observe', 'check_fonts', 'check_links', 'list_presets', 'brand_kit_get', 'describe_tool', 'command_search'})
MAX_IMAGE_GEN_SUCCESS_PER_TURN = 1
MAX_VISION_OBSERVE_PER_TURN = 2
MAX_COMMAND_SEARCH_PER_TURN = 3
MAX_COMMAND_BATCH_PER_TURN = 6
MAX_CONSECUTIVE_PAID_FAILURES = 2
MAX_CONSECUTIVE_LOCAL_FAILURES = 3
MAX_DUPLICATE_CALL_REPEATS = 2
DOC_PATH_AUTO_FILL_TOOLS = frozenset({
    'doc_summary', 'render_preview', 'canvas_observe', 'edit_text_layer',
    'create_text_layer', 'resize_canvas',
    'adjust_layer_color', 'replace_smart_object', 'set_layer_props',
    'apply_preset_action', 'retouch_region', 'command_batch', 'check_fonts',
    'check_links', 'package_links', 'place_generated_layer',
    'generative_fill', 'generative_expand', 'semantic_matte',
    'upscale_document', 'smart_relight_and_grade',
})


def build_static_system_prompt(specialist_catalog: str) -> str:
    return STATIC_SYSTEM_PROMPT_HEADER.format(specialist_catalog=specialist_catalog)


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
    system_prompt: str = ''
    messages: list[dict[str, Any]] = field(default_factory=list)
    ui_items: list[dict[str, Any]] = field(default_factory=list)
    usage: UsageStats = field(default_factory=UsageStats)
    active_document: str | None = None
    last_doc_fingerprint: str = ''
    last_layer_names: list[str] = field(default_factory=list)
    frozen_tools_schema: list[dict[str, Any]] | None = None
    prefix_hash: str = ''
    epoch_compactions: int = 0
    offloaded_count: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not self.messages:
            self.messages = [{'role': 'system', 'content': self.system_prompt}]


class AgentOrchestrator:
    """管理多会话状态、Context Engineering v2（渐进披露+Append-Only 纪元压缩+卸载+自愈）、取消与审批。"""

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
        self._system_prompt = build_static_system_prompt(registry.specialist_catalog_prompt())
        self._sessions: dict[str, AgentSession] = {}
        self._approvals: dict[str, PendingApproval] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def _build_session_tools(self) -> list[dict[str, Any]]:
        include_vision = self.config.vision.is_configured()
        if self.config.compact_tool_schemas:
            return self.registry.openai_tools_progressive(include_vision=include_vision)
        return self.registry.openai_tools(
            compact=False,
            include_vision=include_vision,
            include_image_gen=self.config.image_gen.is_configured(),
        )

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
                'last_doc_fingerprint': session.last_doc_fingerprint,
                'prefix_hash': session.prefix_hash,
                'epoch_compactions': session.epoch_compactions,
                'offloaded_count': session.offloaded_count,
                'created_at': session.created_at,
                'updated_at': session.updated_at,
                'usage': {
                    'prompt_tokens': session.usage.prompt_tokens,
                    'cache_hit_tokens': session.usage.cache_hit_tokens,
                    'completion_tokens': session.usage.completion_tokens,
                    'estimated_cost_cny': session.usage.estimated_cost_cny,
                    'calls': session.usage.calls,
                },
                'messages': session.messages[-80:],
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
                msgs = [{'role': 'system', 'content': self._system_prompt}]
            else:
                if msgs[0].get('role') == 'system':
                    msgs[0] = {'role': 'system', 'content': self._system_prompt}
                else:
                    msgs.insert(0, {'role': 'system', 'content': self._system_prompt})
                _close_dangling_tool_calls(msgs)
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
                system_prompt=self._system_prompt,
                messages=msgs,
                ui_items=list(raw.get('ui_items') or [])[-MAX_PERSISTED_UI_ITEMS:],
                usage=usage,
                active_document=raw.get('active_document'),
                last_doc_fingerprint=str(raw.get('last_doc_fingerprint') or ''),
                prefix_hash=str(raw.get('prefix_hash') or ''),
                epoch_compactions=int(raw.get('epoch_compactions') or 0),
                offloaded_count=int(raw.get('offloaded_count') or 0),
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
                self._sessions[sid] = loaded or AgentSession(session_id=sid, system_prompt=self._system_prompt)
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
            'prefix_hash': session.prefix_hash,
            'epoch_compactions': session.epoch_compactions,
            'offloaded_count': session.offloaded_count,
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
                    'prefix_hash': s.prefix_hash,
                    'epoch_compactions': s.epoch_compactions,
                    'offloaded_count': s.offloaded_count,
                    'updated_at': s.updated_at,
                }
                for s in self._sessions.values()
            ]

    def context_telemetry(self) -> dict[str, Any]:
        tools = self._build_session_tools()
        return {
            'progressive_disclosure': bool(self.config.compact_tool_schemas),
            'resident_tool_count': len(tools),
            'total_registered_tools': len(self.registry.list_specs()),
            'prefix_hash': compute_prefix_hash(self._system_prompt, tools),
            'system_prompt_chars': len(self._system_prompt),
            'tools_schema_chars': len(compact_json(tools)),
            'active_sessions': len(self._sessions),
        }

    def cancel_session(self, session_id: str | None = None) -> dict[str, Any]:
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
        def _emit(event_type: str, data: dict[str, Any]) -> None:
            if emit is not None:
                emit(event_type, data)

        session = self.get_or_create_session(session_id)
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_events[session.session_id] = cancel_ev

        try:
            return self._run_turn_inner(session, user_message, context, _emit, emit is not None, auto_approve, cancel_ev)
        finally:
            with self._lock:
                if self._cancel_events.get(session.session_id) is cancel_ev:
                    self._cancel_events.pop(session.session_id, None)
            self._save_session(session)

    def _collect_live_canvas_outline(self, session: AgentSession, ctx: dict[str, Any]) -> str | None:
        """在实时 Bridge 模式下自动内联 ≤30 层画布微摘要，并用 doc_revision 防切页/手动修改后的脏上下文。"""
        backend = self.registry.backend
        if not backend.is_bridge:
            return None
        try:
            revision: Any = None
            raw_doc: dict[str, Any] | None = None
            if backend._bridge is not None and backend._bridge.kind == 'desktop':
                ui_state = backend._bridge.call('ui.inspect', {})
                if isinstance(ui_state, dict):
                    raw_doc = ui_state.get('document') if isinstance(ui_state.get('document'), dict) else None
                    if raw_doc:
                        revision = raw_doc.get('revision')
            if raw_doc is not None:
                from .engine_backend import summarize_document_info
                doc_sum = summarize_document_info(raw_doc, raw_doc.get('path') or ctx.get('document_path'))
            else:
                doc_sum = backend.inspect(None)
            outline, fp = build_inline_canvas_outline(doc_sum, revision=revision, max_layers=30)
            session.last_layer_names = _collect_layer_names(doc_sum.get('layers') or [])
            if fp == session.last_doc_fingerprint:
                return None  # 画布未变动，不重复灌入相同图层骨架，进一步省 Token
            changed_tag = '（画布/标签页已更新，请以以下最新图层为准）' if session.last_doc_fingerprint else ''
            session.last_doc_fingerprint = fp
            return f'{changed_tag}{outline}'
        except Exception:
            return None

    def _run_turn_inner(
        self,
        session: AgentSession,
        user_message: str,
        context: dict[str, Any] | None,
        _emit: Callable[[str, dict[str, Any]], None],
        streaming_enabled: bool,
        auto_approve: bool,
        cancel_ev: threading.Event,
    ) -> dict[str, Any]:
        ctx = context or {}
        if ctx.get('document_path'):
            session.active_document = str(ctx['document_path'])

        # 冻结本会话的工具前缀，严格遵守 Manus KV-Cache 静态前缀铁律（会话中途绝不动态增删 tools）
        if session.frozen_tools_schema is None:
            session.frozen_tools_schema = self._build_session_tools()
            session.prefix_hash = compute_prefix_hash(self._system_prompt, session.frozen_tools_schema)
        tools_schema = session.frozen_tools_schema

        # 严格 Append-Only：仅在触达高水位阈值时触发一次纪元压缩（绝不每轮原地改写旧消息！）
        if maybe_compact_epoch(session.messages):
            session.epoch_compactions += 1

        raw_user_text = user_message.strip()
        user_content = raw_user_text
        ctx_lines: list[str] = []
        if ctx:
            if ctx.get('document_path') and not self.registry.backend.is_bridge:
                ctx_lines.append(f'当前文档：{ctx["document_path"]}')
            if ctx.get('selected_layer'):
                ctx_lines.append(f'选中图层：{ctx["selected_layer"]}')
            sel_bounds = ctx.get('selection_bounds')
            if isinstance(sel_bounds, list) and len(sel_bounds) == 4:
                ctx_lines.append(f'画布选区：{sel_bounds}（可省略 rect 直接复用）')
            elif ctx.get('has_selection'):
                live_sel = self.registry.backend.active_selection_bounds(ctx.get('document_path'))
                if live_sel:
                    ctx_lines.append(f'画布选区：{live_sel}（可省略 rect 直接复用）')
                else:
                    ctx_lines.append('画布已有选区（可省略 rect 直接复用）')
            if ctx.get('reference_image_path'):
                ctx_lines.append(f'参考图：{ctx["reference_image_path"]}')

        brand_summary = brand_kit.active_brand_summary()
        if brand_summary:
            ctx_lines.append(f'品牌规范：{brand_summary}')
        if self.registry.backend.is_bridge:
            ctx_lines.append('实时画布已直连（编辑当前画布省略 document_path）')
            live_outline = self._collect_live_canvas_outline(session, ctx)
            if live_outline:
                ctx_lines.append(live_outline)
        if not self.config.vision.is_configured():
            ctx_lines.append('视觉模型未配（无需调 canvas_observe）')
        if not self.config.image_gen.is_configured():
            ctx_lines.append('生图模型未配（无法凭空生成或替换新主体，遇到生成新物体需求直接引导用户配置开源生图 Key 或提供本地素材图，切勿用内容识别填充冒充生图）')
        if ctx_lines:
            user_content = f'[画布上下文：{"；".join(ctx_lines)}]\n{user_content}'

        _close_dangling_tool_calls(session.messages)
        turn_user_idx = len(session.messages)
        session.messages.append({'role': 'user', 'content': user_content})
        session.ui_items.append({'kind': 'user', 'text': raw_user_text})
        session.updated_at = time.time()
        _emit('session', {'session_id': session.session_id})

        tool_trace: list[dict[str, Any]] = []
        final_text = ''
        cancelled = False
        budget_stopped = False
        image_gen_success_count = 0
        vision_observe_count = 0
        command_search_count = 0
        command_batch_count = 0
        consecutive_failures: dict[str, int] = {}
        recent_signatures: dict[str, int] = {}
        turn_start_cost = session.usage.estimated_cost_cny
        max_steps = max(1, int(self.config.max_steps_per_turn))
        max_turn_cost = max(0.05, float(getattr(self.config, 'max_turn_cost_cny', 0.80)))

        for step in range(1, max_steps + 1):
            if cancel_ev.is_set():
                cancelled = True
                break
            turn_cost = round(session.usage.estimated_cost_cny - turn_start_cost, 6)
            if turn_cost >= max_turn_cost:
                budget_stopped = True
                break
            # 长链条（≥6 步）触发轮内工作记忆检查点压缩，防止长上下文膨胀与注意力漂移
            if step >= 6 and step % 3 == 0:
                if maybe_compact_intra_turn(session.messages, turn_user_idx, char_threshold=24_000):
                    session.epoch_compactions += 1
            _emit('step_start', {'step': step, 'max_steps': max_steps})

            def _on_delta(kind: str, piece: str) -> None:
                if not cancel_ev.is_set():
                    _emit('delta', {'kind': kind, 'text': piece})

            turn = self.model_client.chat(
                messages=session.messages,
                tools=tools_schema,
                on_delta=_on_delta if streaming_enabled else None,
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

            remaining_steps = max_steps - step
            turn_cost = round(session.usage.estimated_cost_cny - turn_start_cost, 6)
            budget_notice: str | None = None
            if remaining_steps <= 3:
                budget_notice = f'本轮剩余 {remaining_steps} 步，请优先收尾并向用户清晰汇报已完成项与下一步建议。'
            elif turn_cost >= max_turn_cost * 0.8:
                budget_notice = f'本轮估算费用已达 ¥{turn_cost:.3f}（接近预算上限 ¥{max_turn_cost:.2f}），请立即收敛并向用户汇报。'

            for tc in turn.tool_calls:
                if cancel_ev.is_set():
                    cancelled = True
                    break
                tc_id = tc.get('id') or f'call-{secrets.token_hex(4)}'
                fn = tc.get('function') or {}
                raw_tool_name = str(fn.get('name') or '')
                raw_args = fn.get('arguments') or '{}'
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError as err:
                    tool_output = {'error': f'工具参数 JSON 解析失败：{err}'}
                    _emit('tool_result', {'tool': raw_tool_name, 'ok': False, 'result': tool_output})
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': compact_json(tool_output),
                    })
                    continue

                # 渐进披露元工具 1：run_tool 透明解包（先解包再识别 describe_tool，彻底避免 run_tool(name="describe_tool") 报错）
                tool_name = raw_tool_name
                if raw_tool_name == 'run_tool':
                    tool_name = str(parsed_args.get('name') or '').strip()
                    inner = parsed_args.get('arguments')
                    parsed_args = dict(inner) if isinstance(inner, dict) else {}

                # 渐进披露元工具 2：describe_tool（只读零风险，直接返回精简参数定义）
                if tool_name == 'describe_tool':
                    names = parsed_args.get('names') or []
                    if isinstance(names, str):
                        names = [names]
                    desc_res = self.registry.describe_tools([str(n) for n in names])
                    tool_trace.append({'tool': 'describe_tool', 'args': parsed_args, 'ok': True, 'result': desc_res})
                    _emit('tool_call', {'tool': 'describe_tool', 'arguments': parsed_args})
                    _emit('tool_result', {'tool': 'describe_tool', 'ok': True, 'result': desc_res})
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': compact_json(desc_res),
                    })
                    continue

                if (
                    session.active_document
                    and 'document_path' not in parsed_args
                    and tool_name in DOC_PATH_AUTO_FILL_TOOLS
                    and not self.registry.backend.is_bridge
                ):
                    parsed_args['document_path'] = session.active_document

                # 防循环硬熔断 1：外部生图工具每轮最多成功调用 1 次（防止审图后无限重绘扣费）
                is_external_img_gen = (
                    tool_name in IMAGE_GEN_TOOLS
                    and str(parsed_args.get('engine') or 'auto') != 'content_aware'
                )
                if is_external_img_gen and image_gen_success_count >= MAX_IMAGE_GEN_SUCCESS_PER_TURN:
                    block_payload = {
                        'blocked': True,
                        'error': '本轮已成功调用 1 次外部生图并置入图层，为避免重复扣费与死循环，禁止同轮再次重新生图。',
                        'hint': '请直接基于已生成图层精修（如用 set_layer_props 隐藏旧主体层、或用 adjust_layer_color 统一色调），然后直接向用户汇报结果。',
                    }
                    tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': False, 'blocked': True, 'error': block_payload['error']})
                    _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': block_payload})
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': compact_json(block_payload),
                    })
                    continue

                # 防循环硬熔断 2：连续失败熔断（付费外部工具连续失败 2 次 / 本地工具连续失败 3 次立即停止重试）
                fail_limit = MAX_CONSECUTIVE_PAID_FAILURES if is_external_img_gen else MAX_CONSECUTIVE_LOCAL_FAILURES
                if consecutive_failures.get(tool_name, 0) >= fail_limit:
                    block_payload = {
                        'blocked': True,
                        'doom_loop': True,
                        'error': f'工具 {tool_name} 已连续失败 {consecutive_failures[tool_name]} 次，已触发死循环熔断，停止盲目重试。',
                        'hint': '请直接向用户说明刚才报错的具体原因与建议操作（不要再反复尝试同一个失败工具）。',
                    }
                    tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': False, 'blocked': True, 'error': block_payload['error']})
                    _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': block_payload})
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': compact_json(block_payload),
                    })
                    continue

                # 防循环硬熔断 3：相同工具与完全相同参数在画布未变化时重复调用
                call_sig = f'{tool_name}:{compact_json(parsed_args)}'
                if recent_signatures.get(call_sig, 0) >= MAX_DUPLICATE_CALL_REPEATS:
                    block_payload = {
                        'blocked': True,
                        'doom_loop': True,
                        'error': f'工具 {tool_name} 使用完全相同的参数已重复调用 {recent_signatures[call_sig]} 次且画布未推进，已自动拦截。',
                        'hint': '请改变策略或直接向用户汇报当前状态。',
                    }
                    tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': False, 'blocked': True, 'error': block_payload['error']})
                    _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': block_payload})
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': compact_json(block_payload),
                    })
                    continue

                # 防循环硬熔断 4：视觉看图每轮最多 2 次（修改前定位 1 次 + 修改后验收 1 次）
                if tool_name == 'canvas_observe' and vision_observe_count >= MAX_VISION_OBSERVE_PER_TURN:
                    block_payload = {
                        'blocked': True,
                        'error': f'本轮已看图 {vision_observe_count} 次，达到单轮上限。请直接根据已有观察完成调整或向用户汇报当前结果。',
                    }
                    tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': False, 'blocked': True, 'error': block_payload['error']})
                    _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': block_payload})
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': compact_json(block_payload),
                    })
                    continue

                # 防循环硬熔断 5：禁止反复查命令 / 零散拼装底层 command_batch 消耗 20+ 步
                if tool_name == 'command_search' and command_search_count >= MAX_COMMAND_SEARCH_PER_TURN:
                    block_payload = {
                        'blocked': True,
                        'doom_loop': True,
                        'error': f'本轮已检索引擎命令 {command_search_count} 次，达到上限。',
                        'hint': '常见画布/文字/图层操作请直接使用常驻高阶工具（resize_canvas / edit_text_layer / create_text_layer / set_layer_props / place_generated_layer），无需再查底层命令。',
                    }
                    tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': False, 'blocked': True, 'error': block_payload['error']})
                    _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': block_payload})
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': compact_json(block_payload),
                    })
                    continue

                if tool_name == 'command_batch' and command_batch_count >= MAX_COMMAND_BATCH_PER_TURN:
                    block_payload = {
                        'blocked': True,
                        'doom_loop': True,
                        'error': f'本轮已调用底层 command_batch {command_batch_count} 次，达到单轮上限。',
                        'hint': '请改用高阶常驻工具（resize_canvas / edit_text_layer / create_text_layer / set_layer_props）一步完成，或直接向用户汇报当前进展。',
                    }
                    tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': False, 'blocked': True, 'error': block_payload['error']})
                    _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': block_payload})
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': compact_json(block_payload),
                    })
                    continue

                recent_signatures[call_sig] = recent_signatures.get(call_sig, 0) + 1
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
                        tool_output = {'cancelled': True, 'message': '用户已停止本次生成。'}
                        tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': False, 'cancelled': True})
                        _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': tool_output})
                        session.messages.append({
                            'role': 'tool',
                            'tool_call_id': tc_id,
                            'content': compact_json(tool_output),
                        })
                        break
                    if not approved:
                        tool_output = {'cancelled': True, 'message': '用户取消了此高风险操作。'}
                        tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': False, 'cancelled': True})
                        _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': tool_output})
                        session.messages.append({
                            'role': 'tool',
                            'tool_call_id': tc_id,
                            'content': compact_json(tool_output),
                        })
                        continue

                try:
                    result = self.registry.call(tool_name, parsed_args, usage_sink=session.usage)
                    consecutive_failures[tool_name] = 0
                    if tool_name not in READ_ONLY_TOOLS:
                        recent_signatures.clear()
                    if is_external_img_gen and isinstance(result, dict) and result.get('engine_used', 'api') == 'api':
                        image_gen_success_count += 1
                    if tool_name == 'canvas_observe':
                        vision_observe_count += 1
                    if tool_name == 'command_search':
                        command_search_count += 1
                    if tool_name == 'command_batch':
                        command_batch_count += 1
                    if tool_name == 'doc_summary' and isinstance(result, dict) and isinstance(result.get('layers'), list):
                        session.last_layer_names = _collect_layer_names(result['layers'])
                    stripped = _strip_large_blobs(result)
                    for_llm = offload_large_tool_result(tool_name, stripped)
                    if isinstance(for_llm, dict) and for_llm.get('offloaded'):
                        session.offloaded_count += 1
                    if budget_notice and isinstance(for_llm, dict):
                        for_llm = dict(for_llm)
                        for_llm['_budget_notice'] = budget_notice
                    tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': True, 'result': stripped})
                    _emit('tool_result', {'tool': tool_name, 'ok': True, 'result': stripped})
                    session.ui_items.append({
                        'kind': 'tool',
                        'tool': tool_name,
                        'ok': True,
                        'detail': compact_json(for_llm)[:400],
                        'variants': stripped.get('variants_created') if isinstance(stripped, dict) else None,
                    })
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': compact_json(for_llm),
                    })
                except Exception as err:
                    consecutive_failures[tool_name] = consecutive_failures.get(tool_name, 0) + 1
                    spec = self.registry.get(tool_name)
                    req_params = list((spec.input_schema.get('required') or [])) if spec else None
                    err_payload = enrich_tool_error(
                        tool_name,
                        str(err),
                        args=parsed_args,
                        layer_names=session.last_layer_names,
                        required_params=req_params,
                    )
                    if budget_notice:
                        err_payload['_budget_notice'] = budget_notice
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
                        'content': compact_json(err_payload),
                    })
            if cancelled:
                _close_dangling_tool_calls(session.messages)
                break
        else:
            if not cancelled:
                budget_stopped = True

        _close_dangling_tool_calls(session.messages)
        if budget_stopped and not final_text:
            ok_steps = [t['tool'] for t in tool_trace if t.get('ok')]
            snaps = [
                t['result']['snapshot_id']
                for t in tool_trace
                if t.get('ok') and isinstance(t.get('result'), dict) and t['result'].get('snapshot_id')
            ]
            snap_hint = f'；最近快照 `{snaps[-1]}` 可一键撤销' if snaps else ''
            final_text = (
                f'已达到本轮安全执行预算（共执行 {len(tool_trace)} 次工具调用，成功 {len(ok_steps)} 步{snap_hint}）。\n'
                '当前画布改动已完整保留，你可以直接回复 **「继续」** 从当前状态无缝接力，或指示下一步调整。'
            )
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
            'context_stats': {
                'prefix_hash': session.prefix_hash,
                'epoch_compactions': session.epoch_compactions,
                'offloaded_count': session.offloaded_count,
            },
        }
        _emit('done', summary)
        return summary


def _close_dangling_tool_calls(messages: list[dict[str, Any]]) -> bool:
    """补齐历史消息中所有悬空未回应的 tool_calls（例如点「停止」中断审批后），彻底杜绝 OpenAI/DeepSeek HTTP 400。"""
    repaired = False
    i = 0
    while i < len(messages):
        msg = messages[i]
        if msg.get('role') == 'assistant' and isinstance(msg.get('tool_calls'), list) and msg['tool_calls']:
            expected_ids = [
                str(tc.get('id'))
                for tc in msg['tool_calls']
                if isinstance(tc, dict) and tc.get('id')
            ]
            j = i + 1
            answered_ids: set[str] = set()
            while j < len(messages) and messages[j].get('role') == 'tool':
                tid = messages[j].get('tool_call_id')
                if tid:
                    answered_ids.add(str(tid))
                j += 1
            missing = [tid for tid in expected_ids if tid not in answered_ids]
            if missing:
                repaired = True
                for offset, tid in enumerate(missing):
                    messages.insert(j + offset, {
                        'role': 'tool',
                        'tool_call_id': tid,
                        'content': '{"cancelled":true,"message":"该工具调用已中断"}',
                    })
                i = j + len(missing)
                continue
            i = j
            continue
        i += 1
    return repaired


def _collect_layer_names(layers: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        name = str(layer.get('name') or '').strip()
        if name:
            names.append(name)
        children = layer.get('children')
        if isinstance(children, list):
            names.extend(_collect_layer_names(children))
    return names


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
