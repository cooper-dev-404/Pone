"""P一下 全能设计 Agent 编排器（Context Engineering v2：静态渐进披露 + 微摘要预热 + Append-Only 纪元压缩 + 观察卸载 + 报错自愈）。"""
from __future__ import annotations

from dataclasses import dataclass, field
from http.client import HTTPException
import json
import os
import re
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
from .delivery_task import DeliveryTask, action_key, revision, wants_resume
from .engine_backend import CanvasChanged, WriteScope, canvas_identity, write_scope
from .matte_review import MatteRejected
from .visual_layout import LayoutRejected
from .model_client import ChatTurnResult, ModelAPIError, OpenAICompatClient, UsageStats
from .tools_registry import DesignToolRegistry
from .replanning import Replanner, recovery_action
from .task_plan import TaskPlan, instructions, local_matte_only
from .turn_control import TurnControl
from .turn_harness import (
    InvalidToolArguments, TurnGuard, TurnReview, diagnostic_summary, normalize_calls, parse_call, review_message,
    _document_key, action_signature, export_count, requests_export, validate_arguments,
)


# 固定在首条消息的系统提示词模板：不含动态时间戳，确保 DeepSeek Disk KV-Cache 高命中率。
STATIC_SYSTEM_PROMPT_HEADER = """你是「P一下 AI 设计助手」，内置在专业位图编辑器 P一下（PhotoCraft 0.23.1 引擎）中的全能设计师搭档。

核心准则：
1. **非破坏性优先**：保留可编辑文字/调整/蒙版/智能对象层；修复与生成一律输出到独立新图层。
2. **减少无效往返**：
   - 若画布上下文已提供目标图层，直接按整数 ID 修改。多画板同名图层须核对所属画板，不确定时用 `doc_summary(query="名称或文案")`，必要时问用户要改哪一版。
   - 若画布已有选区，调 `retouch_region` 或 `generative_fill` 可省略 `rect` 直接复用选区。
   - 常见排版直接用常驻高阶工具一步完成：画布加高/改尺寸用 `resize_canvas`（自动无缝延展底层背景），新建纯色/渐变背景填充层用 `adjust_layer_color(create_kind="solidColor"|"gradient", params=...)`，改标题/加粗/居中用 `edit_text_layer(size_px, bold, align="center")`，新增副标题/祝福语用 `create_text_layer(text, position="bottom", size_px=26)`，**严禁绕路多次调 `command_search` 和 `command_batch` 猜底层命令**。
   - 磁盘稿另存成功后，后续编辑、读稿、撤销及导出默认使用新稿，省略 document_path 和 sources 即可。只有明确要操作其他文件时才传路径。
   - 抠图或重新抠图只调用一次 semantic_matte，目标 subject 或 remove_background。工具从原图层比较候选，失败不要在旧蒙版上叠加。用户要求视觉验收或希望重抠缺损的主体时，如已配置视觉模型可申请 visual_review=true。只有 matte_review.verified 和 matte_review.semantic 同时为真才能声称通过视觉验收。存在 differences 但未做视觉验收时，提示复查有分歧的区域，不能据此断言缺损或背景残留。未安装本地分割模型且结果不佳时，可提示运行 app/安装本地抠图.command。
   - 互不依赖的操作可合并到同一步。依赖前一步成功的操作应先检查结果，失败时不要继续改原稿。
   - 写入失败或 verification_warnings 非空时先查明原因。按 layer_id 修正原文字层并核对回读，不能重复创建。若因找不到图层而更换引用重试，edit_text_layer 的 retry_of 填原失败调用的 ID。因未通过校验而暂停的 batch_export 需在修正后重新调用。未收到交付目录时不能声称已导出。
3. **分层换主体、整幅海报与生图防循环**：
   - 在空白画布（仅 `Background`）设计整幅海报/满幅背景时，传 `remove_background=false`（或让工具自动铺满整张画布），再用 `create_text_layer` 叠加可编辑标题与副标题，**不要对空白画布反复调 `doc_summary` / `canvas_observe`**。
   - 若原主体是独立图层（如 `商品原图`），直接一次调用 `place_generated_layer(prompt, rect, hide_layer="商品原图", remove_background=true)`（或 `generative_fill`）一步完成隐藏旧层、居中缩放与自动去白底抠图，**无需再调 `semantic_matte` 或手动栅格化/解剪贴**。
   - 外部生图工具（`generative_fill` / `place_generated_layer` / `generative_expand`）**每轮最多成功调用 1 次**；生成后仅做位置/明暗微调或直接向用户汇报，严禁看图后循环重调生图！
4. **专业扩展工具**：高频核心工具已直接挂载；下方目录中的扩展工具可通过 `run_tool(name, arguments)` 调用（不确定参数时直接调 `describe_tool(names)` 查询，不要把 `describe_tool` 包在 `run_tool` 里）：
{specialist_catalog}
5. **遇缺失立即停**：工具返回「找不到文件」或「未找到 CLI」时不要盲目猜路径重试，直接汇报原因。
6. **极简中文汇报**：完成后仅用 3~5 行清晰中文总结改了哪层、校验告警与撤销方式，不复述冗长过程。
"""

ConfirmTool = Callable[[str, dict[str, Any], str], bool]

MAX_PERSISTED_UI_ITEMS = 80
DOC_PATH_AUTO_FILL_TOOLS = frozenset({
    'doc_summary', 'render_preview', 'canvas_observe', 'edit_text_layer',
    'create_text_layer', 'resize_canvas', 'snapshot_undo',
    'adjust_layer_color', 'replace_smart_object', 'set_layer_props',
    'apply_preset_action', 'retouch_region', 'command_batch', 'check_fonts',
    'check_links', 'package_links', 'place_generated_layer',
    'generative_fill', 'generative_expand', 'semantic_matte',
    'upscale_document', 'smart_relight_and_grade',
})


def _use_active_document(tool: str, args: dict[str, Any], document: str | None) -> None:
    if not document:
        return
    if tool in DOC_PATH_AUTO_FILL_TOOLS and not args.get('document_path'):
        args['document_path'] = document
    if tool == 'batch_export' and not args.get('sources'):
        args['sources'] = [document]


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
    deliveries: dict[str, DeliveryTask] = field(default_factory=dict)
    live_task: DeliveryTask | None = None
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
        self._controls: dict[str, TurnControl] = {}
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

    def _save_session(self, session: AgentSession) -> bool:
        try:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                'session_id': session.session_id,
                'active_document': session.active_document,
                'deliveries': [t.serialize() for t in session.deliveries.values()],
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
                    'missing_usage_calls': session.usage.missing_usage_calls,
                },
                'messages': _history_tail(session.messages),
                'ui_items': session.ui_items[-MAX_PERSISTED_UI_ITEMS:],
            }
            target = self._session_file(session.session_id)
            _atomic_write_json(target, payload)
            _atomic_write_json(self._latest_pointer(), {'session_id': session.session_id, 'updated_at': session.updated_at})
            return True
        except (OSError, TypeError, ValueError):
            return False

    def _load_session_from_disk(self, session_id: str) -> AgentSession | None:
        path = self._session_file(session_id)
        if not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(raw, dict) or raw.get('session_id', session_id) != session_id:
                return None
            msgs = raw.get('messages')
            if not isinstance(msgs, list) or not msgs:
                msgs = [{'role': 'system', 'content': self._system_prompt}]
            else:
                if msgs[0].get('role') == 'system':
                    msgs[0] = {'role': 'system', 'content': self._system_prompt}
                else:
                    msgs.insert(0, {'role': 'system', 'content': self._system_prompt})
                msgs = _history_tail(msgs)
                _close_dangling_tool_calls(msgs)
            u = raw.get('usage') if isinstance(raw.get('usage'), dict) else {}
            usage = UsageStats(
                prompt_tokens=int(u.get('prompt_tokens') or 0),
                cache_hit_tokens=int(u.get('cache_hit_tokens') or 0),
                completion_tokens=int(u.get('completion_tokens') or 0),
                estimated_cost_cny=float(u.get('estimated_cost_cny') or 0.0),
                calls=int(u.get('calls') or 0),
                missing_usage_calls=int(u.get('missing_usage_calls') or 0),
            )
            deliveries = {}
            for entry in raw.get('deliveries') or []:
                try:
                    task = DeliveryTask(**entry)
                    deliveries[task.document] = task
                except (TypeError, ValueError):
                    continue
            return AgentSession(
                deliveries=deliveries,
                session_id=str(raw.get('session_id') or session_id),
                system_prompt=self._system_prompt,
                messages=msgs,
                ui_items=list(raw.get('ui_items') or [])[-MAX_PERSISTED_UI_ITEMS:],
                usage=usage,
                active_document=raw.get('active_document'),
                # 持久化只保留部分消息，重启后下一次读取必须重新提供最新画布。
                last_doc_fingerprint='',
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

    def _live_version(self, expected_id=None) -> list[Any] | None:
        try:
            current = self.registry.backend.inspect(None)
        except Exception:
            return None
        identity = canvas_identity(current)
        if (expected_id and identity != expected_id) or identity[2] is None or current.get('revision') is None:
            return None
        return [*identity, current['revision']]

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
        pending = session.live_task if self.registry.backend.is_bridge else session.deliveries.get(
            _document_key(session.active_document))
        resumable = pending and self.turn_status(sid)['state'] == 'idle' and not pending.conflict(
            self._live_version() if pending.live else None)
        return {
            'session_id': session.session_id,
            'active_document': session.active_document,
            'resume_task_id': pending.task_id if resumable else None,
            'pending_deliveries': [t.summary() for t in session.deliveries.values()],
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

    def turn_status(self, session_id: str) -> dict[str, Any]:
        with self._lock:
            control = self._controls.get(session_id)
        return control.status() if control else {'session_id': session_id, 'state': 'idle'}

    def control_session(self, session_id: str, action: str, turn_id: str | None = None) -> dict[str, Any]:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError('任务控制需要 session_id。')
        with self._lock:
            control = self._controls.get(session_id)
        if not control or (turn_id is not None and control.turn_id != turn_id):
            return {'accepted': False, 'state': 'stale', 'session_id': session_id}
        result = control.request(action)
        if action == 'cancel' and result['accepted']:
            with self._lock:
                if self._controls.get(session_id) is control:
                    for apr in self._approvals.values():
                        if apr.session_id == session_id:
                            apr.approved = False
                            apr.event.set()
        return result

    def cancel_session(self, session_id: str, turn_id: str | None = None) -> dict[str, Any]:
        result = self.control_session(session_id, 'cancel', turn_id)
        return {**result, 'cancelled': result['accepted'], 'session_ids': [session_id] if result['accepted'] else []}

    def resolve_approval(self, approval_id: str, approved: bool) -> dict[str, Any]:
        with self._lock:
            item = self._approvals.get(approval_id)
            if not item or item.event.is_set():
                raise KeyError(f'未找到待审批项：{approval_id}')
            if not isinstance(approved, bool):
                raise ValueError('approved 必须是布尔值。')
            item.approved = approved
            item.event.set()
            return {'approval_id': approval_id, 'approved': item.approved}

    def _request_approval(
        self, session: AgentSession, name: str, arguments: dict[str, Any], reason: str,
        emit: Callable[[str, dict[str, Any]], None], cancel_ev: TurnControl,
    ) -> bool:
        approval = PendingApproval(
            approval_id=f'apr-{secrets.token_hex(6)}', session_id=session.session_id,
            tool_name=name, arguments=arguments, reason=reason, created_at=time.time(),
        )
        with self._lock:
            if cancel_ev.is_set():
                return False
            self._approvals[approval.approval_id] = approval
        try:
            emit('approval_required', {
                'approval_id': approval.approval_id, 'tool': name, 'arguments': arguments, 'reason': reason,
            })
            remaining = 300.0
            while remaining > 0 and cancel_ev.checkpoint():
                start = time.monotonic()
                if approval.event.wait(timeout=min(remaining, 0.1)):
                    return bool(approval.approved)
                remaining -= time.monotonic() - start
            return False
        finally:
            with self._lock:
                self._approvals.pop(approval.approval_id, None)

    def run_turn(
        self,
        user_message: str,
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
        emit: Callable[[str, dict[str, Any]], None] | None = None,
        auto_approve: bool = False,
        confirm: ConfirmTool | None = None,
    ) -> dict[str, Any]:
        def _emit(event_type: str, data: dict[str, Any]) -> None:
            if emit is not None:
                emit(event_type, data)

        session = self.get_or_create_session(session_id)
        cancel_ev = TurnControl(session.session_id, _emit)
        with self._lock:
            if session.session_id in self._controls:
                raise RuntimeError('当前会话正在执行任务，请等待结束或先停止。')
            self._controls[session.session_id] = cancel_ev

        try:
            _emit('session', cancel_ev.status())
            result = self._run_turn_inner(
                session, user_message, context, _emit, emit is not None, auto_approve, cancel_ev, confirm,
            )
        finally:
            try:
                cancel_ev.finish()
                _close_dangling_tool_calls(session.messages)
                self._save_session(session)
            finally:
                with self._lock:
                    self._controls.pop(session.session_id, None)
        result['turn_id'] = cancel_ev.turn_id
        _emit('done', result)
        return result

    def _collect_live_canvas_outline(
        self, session: AgentSession,
    ) -> tuple[str | None, tuple[str, int | None, Any] | None]:
        """在实时 Bridge 模式下自动内联 ≤30 层画布微摘要，并用 doc_revision 防切页/手动修改后的脏上下文。"""
        try:
            doc_sum = self.registry.backend.inspect(None)
            outline, fp = build_inline_canvas_outline(doc_sum, revision=doc_sum.get('revision'), max_layers=30)
            session.last_layer_names = _collect_layer_names(doc_sum.get('layers') or [])
            identity = canvas_identity(doc_sum)
            if fp == session.last_doc_fingerprint:
                return None, identity  # 画布未变动，不重复灌入相同图层骨架，进一步省 Token
            changed_tag = '（画布已更新，以当前图层及选区为准）' if session.last_doc_fingerprint else ''
            session.last_doc_fingerprint = fp
            return f'{changed_tag}{outline}', identity
        except Exception:
            session.last_doc_fingerprint = ''
            session.last_layer_names = []
            return '暂时无法获取画布，请先用 doc_summary 重新确认，勿沿用旧图层 ID。', None

    def _run_turn_inner(
        self,
        session: AgentSession,
        user_message: str,
        context: dict[str, Any] | None,
        _emit: Callable[[str, dict[str, Any]], None],
        streaming_enabled: bool,
        auto_approve: bool,
        cancel_ev: TurnControl,
        confirm: ConfirmTool | None,
    ) -> dict[str, Any]:
        ctx = context or {}
        if ctx.get('document_path') and str(ctx['document_path']) != session.active_document:
            session.active_document = str(ctx['document_path'])
            session.last_layer_names = []
            session.last_doc_fingerprint = ''

        # 冻结本会话的工具前缀，严格遵守 Manus KV-Cache 静态前缀铁律（会话中途绝不动态增删 tools）
        if session.frozen_tools_schema is None:
            session.frozen_tools_schema = self._build_session_tools()
            session.prefix_hash = compute_prefix_hash(self._system_prompt, session.frozen_tools_schema)
        tools_schema = session.frozen_tools_schema

        # 严格 Append-Only：仅在触达高水位阈值时触发一次纪元压缩（绝不每轮原地改写旧消息！）
        if maybe_compact_epoch(session.messages):
            session.epoch_compactions += 1
            session.last_doc_fingerprint = ''

        raw_user_text = user_message.strip()
        user_content = raw_user_text
        ctx_lines: list[str] = []
        live = self.registry.backend.is_bridge
        canvas_id = None
        if not live:
            session.last_doc_fingerprint = ''
        if session.active_document and not live:
            ctx_lines.append(f'当前文档：{session.active_document}')
        if ctx:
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
        if live:
            ctx_lines.append('实时画布已直连（编辑当前画布省略 document_path）')
            live_outline, canvas_id = self._collect_live_canvas_outline(session)
            if live_outline:
                ctx_lines.append(live_outline)
        if not self.config.vision.is_configured():
            ctx_lines.append('视觉模型未配（无需调 canvas_observe）')
        if not self.config.image_gen.is_configured():
            ctx_lines.append('生图模型未配（无法凭空生成或替换新主体，遇到生成新物体需求直接引导用户配置开源生图 Key 或提供本地素材图，切勿用内容识别填充冒充生图）')
        intent = instructions(raw_user_text)
        protect_text = bool(re.search(r'(?:不(?:要|能|可|许)?|避免|别|禁止|勿).{0,6}(?:遮|挡|重叠|叠字|盖住)', intent))
        review = TurnReview(
            live_document=canvas_id[0] if canvas_id else None,
            export_requested=requests_export(intent),
            requested_count=export_count(intent),
            require_text_edit=bool(re.search(
                r'(?:^|[，、。]|请|帮我|先)(?:修改|改|更换)(?:主|海报)?(?:标题|文案|字)(?:并|再|后|为|成|[，、])',
                intent,
            )),
        )
        active = _document_key(session.active_document)
        target = review._document(None) if live else (active if session.active_document else '')
        review.plan = TaskPlan.parse(raw_user_text, target)
        protect_text = protect_text or review.plan.auto_layout
        if live and review.plan.auto_layout:
            review.plan.auto_layout = False
            ctx_lines.append('实时画布不支持本地自动移位验收，请检查排版并说明限制。')
        resume = wants_resume(raw_user_text, ctx)
        resumed = False
        conflict = None
        task = None

        def task_conflict() -> str | None:
            return task.conflict(self._live_version(canvas_id) if live else None) if task else None

        if resume and (session.deliveries or session.live_task or ctx.get('resume_task') is True
                       or '任务' in raw_user_text or '抠图' in raw_user_text):
            task = session.live_task if live else session.deliveries.get(active)
            if not task or (ctx.get('task_id') and ctx['task_id'] != task.task_id):
                conflict = '当前稿件没有匹配的待交付任务。请切回原稿，或明确说明新的操作。'
            else:
                conflict = task_conflict()
                if not conflict:
                    resumed = True
                    protect_text = protect_text or task.protect_text
                    ctx_lines.append(task.restore(review))
        elif not live:
            task = DeliveryTask.start(session.active_document, raw_user_text, review, protect_text)
        elif len(review.plan.goals) > 1 or any(g.tool == 'semantic_matte' for g in review.plan.goals):
            stamp = self._live_version(canvas_id) if canvas_id else None
            if stamp:
                task = DeliveryTask(target, stamp, raw_user_text[:800], live=True,
                                    export_requested=review.export_requested, requested_count=review.requested_count,
                                    protect_text=protect_text, require_text_edit=review.require_text_edit)

        # 写前记录未决状态，写后再记录结果。进程异常退出时不会把未知结果当成未执行。
        def checkpoint() -> bool:
            if task is None:
                return True
            if task.live:
                session.live_task = task
                return True
            for path, previous in list(session.deliveries.items()):
                if previous is task:
                    del session.deliveries[path]
            session.deliveries[task.document] = task
            return self._save_session(session)

        if review.plan.goals:
            ctx_lines.append('逐项验收，按依赖顺序执行。仅补做未通过的项目，已通过的不要重复写入。'
                             + compact_json(review.progress(for_planner=True)))
        if ctx_lines:
            user_content = f'[画布上下文：{"；".join(ctx_lines)}]\n{user_content}'

        _close_dangling_tool_calls(session.messages)
        turn_user_idx = len(session.messages)
        session.messages.append({'role': 'user', 'content': user_content})
        session.ui_items.append({'kind': 'user', 'text': raw_user_text})
        session.updated_at = time.time()

        tool_trace: list[dict[str, Any]] = []
        final_text = ''
        cancelled = False
        stop_reason = 'completed'
        stalled_batches = 0
        replanner = Replanner()
        local_execution = False
        local_trigger = 'early_finish'
        rejected_mattes = set()
        failed_output = task.failed_output if task and resumed else None
        task_intent = instructions(task.goal) if resumed and task else intent
        local_only = local_matte_only(intent) or local_matte_only(task_intent)
        replay_keys = set(task.actions) if task and resumed else set()
        guard = TurnGuard(generated=bool(resumed and task and task.generated))
        generated_assets: dict[tuple[str, str], bytes] = {}
        cached_request = None
        turn_start_cost = session.usage.estimated_cost_cny
        missing_usage_before = session.usage.missing_usage_calls
        dispatched = writes = 0
        max_steps = max(1, int(self.config.max_steps_per_turn))
        max_turn_cost = max(0.05, float(getattr(self.config, 'max_turn_cost_cny', 0.80)))

        def cost_limit_reached() -> bool:
            return round(session.usage.estimated_cost_cny - turn_start_cost, 6) >= max_turn_cost

        def check_target() -> None:
            if task and not task.live and revision(task.document) != task.version:
                raise CanvasChanged('交付任务的源稿已改变，已停止提交。')
            if cancel_ev.is_set():
                raise InterruptedError('已停止，取消后续写入。')
            backend = self.registry.backend
            if live != backend.is_bridge:
                raise CanvasChanged('画布连接已改变，已停止写入。')
            if live:
                try:
                    current = canvas_identity(backend.inspect(None))
                except Exception as exc:
                    raise CanvasChanged('无法读取当前画布。') from exc
                if current != canvas_id:
                    raise CanvasChanged('画布已切换，已停止写入。')
            if cancel_ev.is_set():
                raise InterruptedError('已停止，取消后续写入。')

        scope = WriteScope(session.session_id, check_target, generated_assets, protect_text,
                           review.plan.auto_layout, cost_limit_reached, cancel_ev, review.requested_count)
        for step in range(1, max_steps + 1):
            if conflict:
                stop_reason = 'resume_conflict'
                break
            if not cancel_ev.checkpoint():
                cancelled = True
                break
            if cost_limit_reached():
                stop_reason = 'cost_limit'
                break
            # 长链条（≥6 步）触发轮内工作记忆检查点压缩，防止长上下文膨胀与注意力漂移
            if step >= 6 and step % 3 == 0:
                if maybe_compact_intra_turn(session.messages, turn_user_idx, char_threshold=24_000):
                    session.epoch_compactions += 1
            _emit('step_start', {'step': step, 'max_steps': max_steps})

            if not cancel_ev.checkpoint():
                cancelled = True
                break
            # 导出声明须等完整回复和交付记录核对后才能发给用户。
            buffered: list[str] = []

            def _on_delta(kind: str, piece: str) -> None:
                if cancel_ev.is_set():
                    return
                if kind == 'content':
                    buffered.append(piece)
                else:
                    _emit('delta', {'kind': kind, 'text': piece})

            try:
                turn = ChatTurnResult() if local_execution else self.model_client.chat(
                    messages=session.messages,
                    tools=tools_schema,
                    on_delta=_on_delta if streaming_enabled else None,
                    cancel_event=cancel_ev,
                )
            except (ModelAPIError, OSError, HTTPException, json.JSONDecodeError):
                if cancel_ev.is_set():
                    cancelled = True
                    break
                if (task and not live and not guard.declined and not failed_output
                        and review.plan.auto_layout and review.plan.explicit_plan(task.goal)):
                    # 无法取得下一步时，仅允许从明确的本地目标和当前稿件回读继续。
                    local_execution = True
                    local_trigger = 'planner_error'
                    turn = ChatTurnResult()
                elif tool_trace:
                    stop_reason = 'planner_error'
                    break
                else:
                    raise
            if not local_execution:
                session.usage.add(turn.model, turn.usage)
                _emit('usage', session.usage.to_dict())

            if not cancel_ev.checkpoint() or turn.finish_reason == 'cancelled':
                cancelled = True
                final_text = '已停止生成。'
                break

            if turn.finish_reason in ('incomplete', 'length', 'content_filter') or (
                turn.tool_calls and turn.finish_reason not in ('', 'tool_calls', 'stop', 'function_call')
            ):
                stop_reason = 'incomplete'
                break
            if task:
                conflict = task_conflict()
                if conflict:
                    stop_reason = 'resume_conflict'
                    break
            calls = normalize_calls(turn.tool_calls)
            if not calls:
                if task and task.delivery_dir:
                    task.refresh_receipt(review)
                can_continue = (step < max_steps and not cost_limit_reached() and not guard.declined
                                and not failed_output and not cancel_ev.is_set()
                                and dispatched < self.config.max_tool_calls_per_turn
                                and writes < self.config.max_writes_per_turn)

                def inspect_active():
                    return self.registry.backend.inspect(None if live else session.active_document)

                local = replanner.local_action(review, task, turn.content, inspect_active) if can_continue else None
                if local:
                    update, request = local
                    local_execution = True
                    update['trigger'] = local_trigger
                    local_trigger = 'verified_progress'
                    _emit('replan', update)
                    calls = normalize_calls([request])
                    turn.content = ''
                else:
                    update = None
                    if not local_execution and can_continue and step + 1 < max_steps:
                        update = replanner.propose(review, turn.content, inspect_active)
                    if update:
                        _emit('replan', update)
                        session.messages.append({'role': 'user', 'content': '[系统验收反馈] 尚有未完成目标。'
                                                 '仅补齐以下项目，按需重新导出。不得重复已通过的修改。'
                                                 + compact_json(update)})
                        continue
                    review.finalize(None if live else session.active_document, turn.content)
                    if review.has_issues():
                        stop_reason = 'needs_review'
                        break
                    if local_execution:
                        turn.content = '已逐项核实。' + '、'.join(g.label() for g in review.plan.goals) + '。'
                    if ((resumed or local_execution) and task and review.output_count
                            and task.delivery_dir not in turn.content):
                        turn.content = (turn.content + f'\n已核实 {review.output_count} 份文件，交付目录为 `{task.delivery_dir}`。').strip()
                    if buffered or local_execution:
                        _emit('delta', {'kind': 'content', 'text': turn.content})
            assistant_msg: dict[str, Any] = {'role': 'assistant', 'content': turn.content or ''}
            if calls:
                assistant_msg['tool_calls'] = calls
            session.messages.append(assistant_msg)
            session.updated_at = time.time()

            if not calls:
                final_text = turn.content
                break

            remaining_steps = max_steps - step
            turn_cost = round(session.usage.estimated_cost_cny - turn_start_cost, 6)
            budget_notice: str | None = None
            if remaining_steps <= 3:
                budget_notice = f'本轮剩余 {remaining_steps} 步，请优先收尾并向用户清晰汇报已完成项与下一步建议。'
            elif turn_cost >= max_turn_cost * 0.8:
                budget_notice = f'本轮估算费用已达 ¥{turn_cost:.3f}（接近预算上限 ¥{max_turn_cost:.2f}），请立即收敛并向用户汇报。'

            trace_start = len(tool_trace)
            for tc in calls:
                tool_name = tc['function']['name']
                parsed_args: dict[str, Any] = {}
                spec = None
                tracked = False

                def record(payload: dict[str, Any], *, ok: bool = False, model_result: Any = None,
                           reused: bool = False) -> None:
                    nonlocal failed_output, conflict
                    if (not payload.get('cancelled') and not payload.get('unrequested') and not live
                            and parsed_args.get('output_path') and tool_name in DOC_PATH_AUTO_FILL_TOOLS):
                        failed_output = None if ok else parsed_args['output_path']
                    entry = {'tool': tool_name, 'args': parsed_args, 'ok': ok, 'tool_call_id': tc['id'], 'step': step}
                    if local_execution:
                        entry['executor'] = 'harness'
                    if reused:
                        entry['reused'] = True
                    if ok:
                        entry['result'] = payload
                    else:
                        entry.update(payload)
                    tool_trace.append(entry)
                    doc_write = tool_name in DOC_PATH_AUTO_FILL_TOOLS and (
                        (spec is not None and spec.risk != 'safe')
                        or (tool_name == 'snapshot_undo' and parsed_args.get('action') == 'undo')
                    )
                    if not (reused or payload.get('cancelled') or payload.get('unrequested')) and (
                        tool_name in ('batch_export', 'canvas_observe') or (doc_write and not payload.get('blocked'))
                    ):
                        review.record(tool_name, parsed_args, payload, ok, tc['id'])
                        if ok and local_execution and tool_name == 'create_text_layer':
                            retry = replanner.history[-1].get('retry_of')
                            if retry in review.refused_layout:
                                review.failures.pop(review.refused_layout[retry][0], None)
                    if task and tracked:
                        if ok:
                            task.committed(tool_name, parsed_args, payload)
                            if task.live and tool_name != 'batch_export':
                                task.version = self._live_version(canvas_id) or []
                            if tool_name == 'snapshot_undo':
                                replay_keys.clear()
                        task.in_flight = ''
                        task.save_review(review, failed_output)
                    feedback = payload if model_result is None else model_result
                    if review.plan.goals and (doc_write or tool_name == 'batch_export') and isinstance(feedback, dict):
                        feedback = {**feedback, '_goals': review.progress(for_planner=True),
                                    '_ready': review.plan.next_actions()}
                        recovery = recovery_action(review)
                        if recovery and recovery['strategy'] in ('resolve_layer', 'repair_text'):
                            feedback['_repair'] = recovery
                    if budget_notice and isinstance(feedback, dict):
                        feedback = {**feedback, '_budget_notice': budget_notice}
                    content = compact_json(feedback)
                    session.messages.append({'role': 'tool', 'tool_call_id': tc['id'], 'content': content})
                    session.ui_items.append({
                        'kind': 'tool', 'tool': tool_name, 'ok': ok, 'detail': content[:400],
                        'cancelled': bool(payload.get('cancelled')),
                        'variants': payload.get('variants_created'),
                    })
                    if tracked and not checkpoint():
                        conflict = '无法保存工具执行记录，已停止后续操作，请检查稿件。'
                    _emit('tool_result', {'tool': tool_name, 'ok': ok, 'result': payload, 'tool_call_id': tc['id']})

                if conflict:
                    record({'blocked': True, 'error': conflict})
                    continue
                if not cancel_ev.checkpoint():
                    record({'cancelled': True, 'message': '用户已停止本次生成。'})
                    continue
                # 同一批中的视觉调用也会产生用量，每次审批和执行前重新计算。
                if cost_limit_reached():
                    record({'blocked': True, 'error': '本轮估算费用已达到上限，未执行此工具。'})
                    continue

                if stop_reason == 'tool_limit' or dispatched >= self.config.max_tool_calls_per_turn:
                    stop_reason = 'tool_limit'
                    record({'blocked': True, 'error': '本轮工具调用或写入已达上限。'})
                    continue
                if stop_reason == 'canvas_changed':
                    record({'blocked': True, 'error': '画布已切换或断开，跳过本批剩余请求。'})
                    continue
                try:
                    tool_name, parsed_args = parse_call(tc['function'])
                    if failed_output and not parsed_args.get('output_path') and (
                        (tool_name in DOC_PATH_AUTO_FILL_TOOLS and not parsed_args.get('document_path'))
                        or (tool_name == 'batch_export' and not parsed_args.get('sources'))
                    ):
                        if tool_name == 'batch_export':
                            parsed_args['sources'] = [failed_output]
                        record({'blocked': True, 'error': '先前另存未成功，未自动使用原稿。请修正另存请求后再继续。'})
                        continue
                    if not live:
                        _use_active_document(tool_name, parsed_args, session.active_document)
                    spec = self.registry.get(tool_name)
                    if spec is None and tool_name != 'describe_tool':
                        raise ValueError(f'未知工具：{tool_name}')
                    if spec:
                        validate_arguments(spec.input_schema, parsed_args, tool_name)
                    is_undo = tool_name == 'snapshot_undo' and parsed_args.get('action') == 'undo'
                    is_write = is_undo or (spec is not None and spec.risk != 'safe')
                    if local_only and tool_name == 'canvas_observe':
                        record({'blocked': True, 'unrequested': True, 'error': '用户要求本地处理，不能发送画布预览。'})
                        continue
                    if is_write and replanner.history and not local_execution:
                        reason = replanner.blocker(review, tool_name, parsed_args)
                        if reason:
                            record({'blocked': True, 'unrequested': True, 'error': reason})
                            continue
                    if task and resumed and is_write and not task.allows_resume(tool_name, parsed_args):
                        conflict = '恢复期间请求写入其他稿件，已暂停。请明确指定新的工作稿。'
                        record({'blocked': True, 'error': conflict})
                        continue
                    if tool_name == 'batch_export':
                        if resumed and task and not task.export_requested:
                            record({'blocked': True, 'unrequested': True, 'error': '原任务没有要求导出，请只完成剩余修改。'})
                            continue
                        if task and task.matches(tool_name, parsed_args):
                            if replanner.history and task.export_options:
                                parsed_args = {'sources': parsed_args.get('sources'), **task.export_options}
                                if not parsed_args['sources']:
                                    parsed_args.pop('sources')
                            elif resumed:
                                parsed_args = {**task.export_options, **parsed_args}
                            task.export_options = {k: v for k, v in parsed_args.items()
                                                   if k in spec.input_schema['properties'] and k != 'sources'}
                        blocker = review.export_blocker(parsed_args)
                        if blocker:
                            record({'blocked': True, 'deferred': True, 'error': blocker})
                            continue
                    if tool_name == 'semantic_matte' and parsed_args.get('target') != 'sky':
                        if review._document(parsed_args.get('document_path')) in rejected_mattes:
                            record({'blocked': True, 'error': '本稿的抠图候选已被否决，禁止重复发送或降级验收。请报告缺损并保留原稿。'})
                            continue
                        if any(g.tool == tool_name and g.verified for g in review.plan.goals):
                            record({'blocked': True, 'error': '原图已完成候选择优，请勿在结果上重复叠加蒙版。'})
                            continue
                        if local_only:
                            parsed_args['visual_review'] = False
                        elif any(g.tool == tool_name and g.expected for g in review.plan.goals):
                            parsed_args['visual_review'] = True
                    if task and is_write and task.matches(tool_name, parsed_args):
                        key = action_key(tool_name, parsed_args)
                        if key in replay_keys:
                            record({'reused': True, 'message': '此前已提交相同操作，未再次执行。'},
                                   ok=True, reused=True)
                            continue
                        if tool_name == 'batch_export' and task.delivery_key == key and task.refresh_receipt(review):
                            record({'reused': True, 'delivery_dir': task.delivery_dir}, ok=True, reused=True)
                            continue
                    if ((resumed or review.plan.auto_layout) and review.plan.protects_verified(tool_name, parsed_args)):
                        record({'blocked': True, 'unrequested': True, 'error': '该文字目标已经验收，保留原结果。'})
                        continue
                    prerequisite = review.plan.blocker(tool_name, parsed_args)
                    if prerequisite:
                        record({'blocked': True, 'deferred': True, 'error': prerequisite})
                        continue
                    external = self.registry.uses_image_api(tool_name, parsed_args)
                    signature = action_signature(tool_name, parsed_args, external)
                    blocked = guard.check(tool_name, signature, external)
                    if external and generated_assets and (
                        tool_name != 'place_generated_layer' or cached_request != compact_json(parsed_args)
                    ):
                        blocked = '已生成素材，请重试原置入请求以复用素材，不能再次生图。'
                    needs_confirm, reason = (False, '') if blocked else self.registry.needs_confirmation(tool_name, parsed_args)
                    if needs_confirm and generated_assets and tool_name == 'place_generated_layer':
                        reason = '已生成素材，本次只重试置入，不会再次请求生图。'
                except (ValueError, RecursionError) as err:
                    if isinstance(err, InvalidToolArguments):
                        tool_name = err.tool_name
                    if spec is None:
                        spec = self.registry.get(tool_name)
                        if not live:
                            _use_active_document(tool_name, parsed_args, session.active_document)
                    record({'error': str(err), 'invalid_arguments': True,
                            'hint': '请检查参数类型，必要时调用 describe_tool 查询定义。'})
                    continue
                if blocked:
                    record({'blocked': True, 'error': blocked})
                    continue

                if is_write and writes >= self.config.max_writes_per_turn:
                    stop_reason = 'tool_limit'
                    record({'blocked': True, 'error': '本轮写入已达上限，未执行后续请求。'})
                    continue
                _emit('tool_call', {'tool': tool_name, 'arguments': parsed_args, 'tool_call_id': tc['id']})
                if not cancel_ev.checkpoint():
                    record({'cancelled': True, 'message': '用户已停止本次生成。'})
                    continue
                if needs_confirm and auto_approve is not True:
                    approved = False
                    if confirm and not cancel_ev.is_set():
                        approved = confirm(tool_name, parsed_args, reason) is True
                    elif streaming_enabled:
                        approved = self._request_approval(session, tool_name, parsed_args, reason, _emit, cancel_ev)
                    if not approved and not cancel_ev.is_set():
                        guard.declined.add(signature)
                        record({'cancelled': True, 'message': '操作未获批准，请勿重复请求。'})
                        continue
                if not cancel_ev.checkpoint():
                    record({'cancelled': True, 'message': '用户已停止本次生成。'})
                    continue

                live_export = live and tool_name == 'batch_export' and review.exports_live_canvas(parsed_args)
                if is_write and (tool_name in DOC_PATH_AUTO_FILL_TOOLS or live_export):
                    # 模型规划和人工审批都可能耗时。分派前核对标签页，禁止掉线后隐式改写磁盘稿。
                    same_target = live == self.registry.backend.is_bridge
                    if live and same_target:
                        try:
                            same_target = canvas_id == canvas_identity(self.registry.backend.inspect(None))
                        except Exception:
                            same_target = False
                    if not same_target:
                        stop_reason = 'canvas_changed'
                        session.last_doc_fingerprint = ''
                        session.last_layer_names = []
                        record({'blocked': True, 'error': '无法确认仍是原画布，未执行本次写入。'})
                        continue
                if not cancel_ev.checkpoint():
                    record({'cancelled': True, 'message': '用户已停止本次生成。'})
                    continue
                if task and is_write and task.matches(tool_name, parsed_args):
                    conflict = task_conflict()
                    if conflict:
                        record({'blocked': True, 'error': conflict})
                        continue
                    task.in_flight = tool_name
                    if not checkpoint():
                        task.in_flight = ''
                        conflict = '无法保存任务进度，本次写入未执行。请检查会话目录。'
                        record({'blocked': True, 'error': conflict})
                        continue
                    tracked = True
                dispatched += 1
                writes += int(is_write)
                guard.started(tool_name, signature)
                try:
                    if tool_name == 'describe_tool':
                        result = self.registry.describe_tools(parsed_args['names'])
                    else:
                        token = write_scope.set(scope)
                        try:
                            result = self.registry.call(tool_name, parsed_args, usage_sink=session.usage)
                        finally:
                            write_scope.reset(token)
                            if generated_assets and tool_name == 'place_generated_layer':
                                cached_request = compact_json(parsed_args)
                except CanvasChanged as err:
                    stop_reason = 'canvas_changed'
                    session.last_doc_fingerprint = ''
                    session.last_layer_names = []
                    record({'blocked': True, 'error': str(err)})
                    continue
                except Exception as err:
                    if isinstance(err, InterruptedError) and cancel_ev.is_set():
                        record({'cancelled': True, 'message': '已停止，未提交本次操作。'})
                        continue
                    if isinstance(err, MatteRejected):
                        rejected_mattes.add(review._document(parsed_args.get('document_path')))
                    guard.failures[tool_name] += 1
                    failure = enrich_tool_error(
                        tool_name, str(err), args=parsed_args, layer_names=session.last_layer_names,
                        required_params=list(spec.input_schema.get('required') or []) if spec else None,
                        command_suggester=getattr(self.registry.backend, 'search_commands', None),
                    )
                    if isinstance(err, LayoutRejected):
                        failure.update(layout_rejected=True, visual_review=err.report)
                    if isinstance(err, MatteRejected) and err.report:
                        failure['matte_review'] = err.report
                    if tool_name == 'edit_text_layer':
                        failure['failed_call_id'] = tc['id']
                    record(failure)
                    continue

                guard.succeeded(
                    tool_name, signature, write=is_write, args=parsed_args,
                    generated=external and result.get('engine_used', 'api') == 'api',
                )
                # 只有已提交的编辑结果才能切换工作稿，不能把预览、导出目录或失败的另存当作下一步输入。
                if (
                    spec and spec.risk != 'safe' and result.get('mode') == 'headless'
                    and result.get('output') and 'output_path' in spec.input_schema.get('properties', {})
                ):
                    output = str(result['output'])
                    if output != session.active_document:
                        session.active_document = output
                        session.last_layer_names = []
                if tool_name == 'doc_summary' and not session.active_document and not live:
                    session.active_document = parsed_args.get('document_path')
                if tool_name == 'doc_summary' and isinstance(result.get('layers'), list):
                    session.last_layer_names = _collect_layer_names(result['layers'])
                    if live and canvas_id is None and not parsed_args.get('document_path'):
                        canvas_id = canvas_identity(result)
                        review.live_document = canvas_id[0]
                stripped = _strip_large_blobs(result)
                for_llm = stripped if tool_name == 'describe_tool' else offload_large_tool_result(tool_name, stripped)
                if isinstance(for_llm, dict) and for_llm.get('offloaded'):
                    session.offloaded_count += 1
                record(stripped, ok=True, model_result=for_llm)

            if not cancel_ev.checkpoint():
                cancelled = True
                break
            if cost_limit_reached():
                stop_reason = 'cost_limit'
                break
            if conflict:
                stop_reason = 'resume_conflict'
                break
            if stop_reason in ('canvas_changed', 'tool_limit'):
                break
            # 允许模型根据错误自纠一次，连续两批都未进入执行则收尾。
            batch = tool_trace[trace_start:]
            if all(t.get('blocked') or t.get('invalid_arguments') or t.get('cancelled')
                   or t.get('reused') for t in batch):
                stalled_batches += 1
                if stalled_batches >= 2:
                    if (not local_execution and task and not live and not guard.declined and not failed_output
                            and review.plan.auto_layout and review.plan.explicit_plan(task.goal)):
                        local_execution = True
                        local_trigger = 'stalled'
                    else:
                        stop_reason = 'no_progress'
                        break
            else:
                stalled_batches = 0
        else:
            stop_reason = 'step_limit'

        if task and task.delivery_dir and stop_reason != 'completed' and not conflict:
            if task.refresh_receipt(review):
                review.finalize(task.document, '')
        issues = review.issues()
        if cancelled:
            stop_reason = 'cancelled'
            final_text = final_text or '已停止生成。'
            if review.latest_snapshot:
                final_text += f'停止前已有修改，最近快照为 {review.latest_snapshot}。'
        elif stop_reason != 'completed':
            reason = {
                'resume_conflict': conflict or '无法安全恢复交付任务',
                'step_limit': '已达到本轮步数上限',
                'cost_limit': '已达到本轮估算费用上限',
                'tool_limit': '已达到本轮工具调用或写入上限',
                'no_progress': '连续两批工具调用未能执行，已停止重试',
                'incomplete': '模型响应不完整，该批操作未执行',
                'planner_error': '后续模型请求失败，已停止规划。已执行的操作没有自动回滚',
                'needs_review': '本轮仍有未完成或需检查的操作',
                'canvas_changed': '无法确认仍是原画布，已停止后续操作。请确认当前文档后重新发起修改',
            }[stop_reason]
            successes = [t for t in tool_trace if t['ok']]
            deliveries = [t['result']['delivery_dir'] for t in successes if t['result'].get('delivery_dir')]
            final_text = f'{reason.rstrip("。")}。本轮 {len(tool_trace)} 个工具请求中有 {len(successes)} 个成功。'
            if stop_reason == 'needs_review':
                final_text = reason + '。'
            if stop_reason == 'resume_conflict' and not tool_trace:
                final_text = reason
            if issues:
                final_text += '\n' + review_message(issues)
            elif stop_reason == 'no_progress':
                last = tool_trace[-1]
                final_text += '\n' + (last.get('error') or last.get('message') or '')
            for folder in deliveries[-3:]:
                final_text += f'\n已生成交付目录 `{folder}`。'
            if review.latest_snapshot:
                final_text += f'\n最近快照 `{review.latest_snapshot}` 可用于撤销。'
        if stop_reason != 'completed':
            session.messages.append({'role': 'assistant', 'content': final_text})
        if final_text:
            session.ui_items.append({'kind': 'assistant', 'text': final_text})

        if task and not conflict:
            if task.live:
                task.save_review(review, failed_output)
                session.live_task = None if stop_reason == 'completed' else task
            elif stop_reason == 'completed':
                session.deliveries.pop(task.document, None)
            else:
                task.save_review(review, failed_output)
                session.deliveries[task.document] = task

        summary = {
            'session_id': session.session_id,
            'active_document': session.active_document if not live else None,
            'reply': final_text,
            'cancelled': cancelled,
            'stop_reason': stop_reason,
            'pending_issues': issues,
            'task_progress': {
                'task_id': task.task_id if task else None,
                'can_resume': bool(task and not conflict and stop_reason not in ('completed', 'canvas_changed')
                                   and task.version and not task.in_flight),
                'resumed': resumed,
                'reused_calls': sum(bool(t.get('reused')) for t in tool_trace),
                'successful_actions': sorted(review.performed),
                'goals': review.progress(),
                'replans': replanner.history,
                'diagnostics': diagnostic_summary(tool_trace),
                'export_requested': review.export_requested,
                'verified_files': review.output_count,
                'delivery_dir': task.delivery_dir if task and review.output_count else None,
            },
            'tool_calls_dispatched': dispatched,
            'write_calls_dispatched': writes,
            'turn_usage_complete': session.usage.missing_usage_calls == missing_usage_before,
            'turn_cost_cny': round(session.usage.estimated_cost_cny - turn_start_cost, 6),
            'tool_trace': tool_trace,
            'usage': session.usage.to_dict(),
            'context_stats': {
                'prefix_hash': session.prefix_hash,
                'epoch_compactions': session.epoch_compactions,
                'offloaded_count': session.offloaded_count,
            },
        }
        return summary


def _history_tail(messages: list[dict[str, Any]], limit: int = 80) -> list[dict[str, Any]]:
    """保留系统提示及最近完整轮次，单轮超长时仍保留最后一轮。兼容旧版截断记录。"""
    start = max(1, len(messages) - limit + 1)
    if start == 1 and (len(messages) == 1 or messages[1].get('role') != 'tool'):
        return messages
    users = [
        i for i, msg in enumerate(messages)
        if msg.get('role') == 'user' and not str(msg.get('content')).startswith('[系统续接]')
    ]
    if users:
        start = next((i for i in users if i >= start), users[-1])
    else:
        while start < len(messages) and messages[start].get('role') == 'tool':
            start += 1
    prefix = messages[:1]
    if start > 1 and str(messages[1].get('content') or '').startswith('[历史纪元摘要'):
        prefix = messages[:2]
    return prefix + messages[start:]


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
    tmp = target.with_suffix(f'.{secrets.token_hex(6)}.tmp')
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            fh.write(text)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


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
