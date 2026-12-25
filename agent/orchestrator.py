"""P一下 全能设计 Agent 编排器（See → Plan → Act → Verify 闭环 + 审批门禁 + 成本统计）。"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import secrets
import threading
import time
from typing import Any, Callable

from . import brand_kit
from .config import AgentConfig
from .model_client import OpenAICompatClient, UsageStats
from .tools_registry import DesignToolRegistry


# 固定在首条消息的系统提示词：不含动态时间戳，确保 DeepSeek Prefix Cache 高命中率。
STATIC_SYSTEM_PROMPT = """你是「P一下 AI 设计助手」，内置在专业位图编辑器 P一下（PhotoCraft 0.23.1 引擎）中的全能设计师搭档。

你的核心工作准则（必须严格遵守）：
1. **非破坏性优先**：始终保留真实可编辑图层、文字图层、调整层、蒙版与智能对象。绝不随意拼合或栅格化文字，修复与生成结果一律输出到独立新图层。
2. **先看稿再动手（See → Plan → Act → Verify）**：
   - 任何修改前，先用 `doc_summary` 了解图层、画板、文字和蒙版结构；若涉及画面构图、杂物位置或视觉美感，调用 `canvas_observe` 让视觉模型看图或返回像素坐标。
   - 优先使用高层工具（`edit_text_layer`、`adjust_layer_color`、`replace_smart_object`、`retouch_region`、`template_batch`、`batch_export`、`check_fonts`、`check_links`）。
   - 需要底层冷门操作时，先用 `command_search` 查准命令 ID 与参数，再用 `command_batch` 一次批量执行以节省轮次。
3. **自动验收与自愈**：
   - 修改文字后，检查返回的 `verification_warnings`（如溢出或超画板）；若出现问题，主动调整字号/文案重试。
   - 完成关键视觉修改或最终交付前，必要时调用 `canvas_observe` 复核画面是否遮挡主体、有无明显残色。
4. **遇到环境或文件缺失立即停止汇报**：如果工具返回「找不到文件」或「未找到 PhotoCraft 0.23.1 CLI」，**不要**反复猜路径重试，直接停止并向用户说明缺失的路径或安装命令（例如 `bash app/P一下.command --version` 或 `bash app/editor-ui/build-macos.sh --install`）。
5. **中文简洁汇报**：完成任务后用清晰的中文汇报改了哪些图层、生成了哪些可编辑文件/成品、校验结果及如何撤销回退。
"""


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
    usage: UsageStats = field(default_factory=UsageStats)
    active_document: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if not self.messages:
            self.messages = [{'role': 'system', 'content': STATIC_SYSTEM_PROMPT}]


class AgentOrchestrator:
    """管理多会话状态、DeepSeek+VLM 编排循环、人类审批与实时事件回调。"""

    def __init__(
        self,
        config: AgentConfig,
        registry: DesignToolRegistry,
        model_client: OpenAICompatClient,
    ):
        self.config = config
        self.registry = registry
        self.model_client = model_client
        self._sessions: dict[str, AgentSession] = {}
        self._approvals: dict[str, PendingApproval] = {}
        self._lock = threading.Lock()

    def get_or_create_session(self, session_id: str | None = None) -> AgentSession:
        with self._lock:
            sid = session_id or f'sess-{secrets.token_hex(6)}'
            if sid not in self._sessions:
                self._sessions[sid] = AgentSession(session_id=sid)
            return self._sessions[sid]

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
        """执行一轮用户指令（支持多步 Tool Calling、流式事件与高风险审批）。"""
        def _emit(event_type: str, data: dict[str, Any]) -> None:
            if emit is not None:
                emit(event_type, data)

        session = self.get_or_create_session(session_id)
        ctx = context or {}
        if ctx.get('document_path'):
            session.active_document = str(ctx['document_path'])

        user_content = user_message.strip()
        ctx_lines = []
        if ctx:
            if ctx.get('document_path'):
                ctx_lines.append(f'当前文档：{ctx["document_path"]}')
            if ctx.get('selected_layer'):
                ctx_lines.append(f'当前选中图层：{ctx["selected_layer"]}')
            if ctx.get('has_selection'):
                ctx_lines.append('当前画布存在选区')
        brand_summary = brand_kit.active_brand_summary()
        if brand_summary:
            ctx_lines.append(f'品牌规范：{brand_summary}')
        if self.registry.backend.is_bridge:
            ctx_lines.append('引擎状态：已直连 P一下 实时画布（编辑当前打开的画布时可省略 document_path，修改会实时反映在屏幕上）')
        if not self.config.vision.is_configured():
            ctx_lines.append('视觉模型：未配置（无需调用 canvas_observe，直接依据工具返回的结构化图层和边界校验汇报）')
        if ctx_lines:
            user_content = f'[画布上下文：{"；".join(ctx_lines)}]\n{user_content}'

        session.messages.append({'role': 'user', 'content': user_content})
        session.updated_at = time.time()
        _emit('session', {'session_id': session.session_id})

        tools_schema = self.registry.openai_tools()
        if not self.config.vision.is_configured():
            tools_schema = [t for t in tools_schema if (t.get('function') or {}).get('name') != 'canvas_observe']
        tool_trace: list[dict[str, Any]] = []
        final_text = ''

        for step in range(1, self.config.max_steps_per_turn + 1):
            _emit('step_start', {'step': step, 'max_steps': self.config.max_steps_per_turn})

            def _on_delta(kind: str, piece: str) -> None:
                _emit('delta', {'kind': kind, 'text': piece})

            turn = self.model_client.chat(
                messages=session.messages,
                tools=tools_schema,
                on_delta=_on_delta if emit is not None else None,
            )
            session.usage.add(turn.model, turn.usage)
            _emit('usage', session.usage.to_dict())

            assistant_msg: dict[str, Any] = {'role': 'assistant', 'content': turn.content or ''}
            if turn.tool_calls:
                assistant_msg['tool_calls'] = turn.tool_calls
            session.messages.append(assistant_msg)
            session.updated_at = time.time()

            if not turn.tool_calls:
                final_text = turn.content
                break

            for tc in turn.tool_calls:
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

                # 若用户已指定当前文档且模型未传 document_path，在无实时 Bridge 时自动补齐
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
                    # 防止 base64 大图直接塞进 DeepSeek 文本历史撑爆上下文
                    compact_for_llm = _strip_large_blobs(result)
                    tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': True, 'result': compact_for_llm})
                    _emit('tool_result', {'tool': tool_name, 'ok': True, 'result': compact_for_llm})
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': json.dumps(compact_for_llm, ensure_ascii=False),
                    })
                except Exception as err:
                    err_payload = {'error': str(err)}
                    tool_trace.append({'tool': tool_name, 'args': parsed_args, 'ok': False, 'error': str(err)})
                    _emit('tool_result', {'tool': tool_name, 'ok': False, 'result': err_payload})
                    session.messages.append({
                        'role': 'tool',
                        'tool_call_id': tc_id,
                        'content': json.dumps(err_payload, ensure_ascii=False),
                    })
        else:
            final_text = final_text or f'已达到单轮最大工具步数上限（{self.config.max_steps_per_turn} 步），请查看以上执行结果或继续指示下一步。'

        summary = {
            'session_id': session.session_id,
            'reply': final_text,
            'tool_trace': tool_trace,
            'usage': session.usage.to_dict(),
        }
        _emit('done', summary)
        return summary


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
