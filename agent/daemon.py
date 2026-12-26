"""P一下 本地守护进程：同时服务内嵌 AI 助手面板（/api/*）、外部 MCP（/mcp）与可视化控制台（/）。"""
from __future__ import annotations

from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import sys
import threading
from typing import Any
from urllib.parse import urlparse

from . import brand_kit
from .config import (
    AgentConfig,
    PROVIDER_PRESETS,
    apply_planner_mode,
    apply_preset,
    daemon_log_path,
    save_config,
    share_same_provider_keys,
)
from .engine_backend import EngineBackend
from .mcp_server import PyixiaMcpServer, generate_mcp_client_config
from .model_client import OpenAICompatClient
from .orchestrator import AgentOrchestrator
from .tools_registry import DesignToolRegistry


CONSOLE_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>P一下 · AI 设计助手与 MCP 控制台</title>
<style>
:root { --bg:#16191d; --panel:#1f242b; --line:#303843; --text:#e8edf2; --muted:#97a3b3; --accent:#4ea1ff; --ok:#3fb950; --warn:#d29922; --err:#f85149; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text); font:14px/1.5 -apple-system,BlinkMacSystemFont,'PingFang SC',system-ui,sans-serif; display:grid; grid-template-columns:300px 1fr; height:100vh; }
aside { background:var(--panel); border-right:1px solid var(--line); padding:16px; overflow:auto; display:flex; flex-direction:column; gap:14px; }
main { display:flex; flex-direction:column; height:100vh; overflow:hidden; }
h1 { margin:0; font-size:17px; }
h2 { margin:0 0 8px; font-size:13px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
.card { border:1px solid var(--line); border-radius:10px; padding:12px; background:#191d23; }
label { display:block; font-size:12px; color:var(--muted); margin:6px 0 3px; }
input, select, textarea, button { font:inherit; color:var(--text); background:#111418; border:1px solid var(--line); border-radius:8px; padding:7px 9px; width:100%; }
button { cursor:pointer; background:#26303d; border-color:#3a4a5e; width:auto; }
button.primary { background:var(--accent); color:#0b1117; border-color:var(--accent); font-weight:600; }
button.danger { background:#3a1f22; border-color:var(--err); color:#ffb3ae; }
.row { display:flex; gap:8px; align-items:center; }
.badge { display:inline-block; padding:2px 8px; border-radius:99px; font-size:12px; border:1px solid var(--line); }
.badge.ok { border-color:var(--ok); color:var(--ok); }
.badge.err { border-color:var(--err); color:var(--err); }
#engineBanner { display:none; padding:10px 18px; background:#3a1f22; border-bottom:1px solid var(--err); color:#ffd2ce; font-size:13px; }
#log { flex:1; overflow:auto; padding:18px; display:flex; flex-direction:column; gap:12px; }
.msg { max-width:860px; padding:12px 14px; border-radius:12px; border:1px solid var(--line); white-space:pre-wrap; word-break:break-word; }
.msg.user { align-self:flex-end; background:#1c2d42; border-color:#2d4a6e; }
.msg.assistant { align-self:flex-start; background:var(--panel); }
.msg.tool { align-self:flex-start; background:#171c22; font-size:12px; color:var(--muted); font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
.composer { border-top:1px solid var(--line); padding:14px 18px; background:var(--panel); display:flex; flex-direction:column; gap:8px; }
.chips { display:flex; gap:6px; flex-wrap:wrap; }
.chips button { font-size:12px; padding:3px 9px; }
pre { margin:6px 0 0; overflow:auto; font-size:12px; background:#111418; padding:8px; border-radius:8px; }
</style>
</head>
<body>
<aside>
  <div class="row" style="justify-content:space-between">
    <h1>P一下 AI 助手</h1>
    <span id="modeBadge" class="badge">连接中…</span>
  </div>
  <div class="card">
    <h2>低成本开源模型配置</h2>
    <label>供应商预设</label>
    <select id="preset" onchange="onPresetChange()"></select>
    <label>主脑模型（DeepSeek 等）</label>
    <input id="plannerModel" placeholder="deepseek-chat">
    <label>主脑 API Key</label>
    <input id="plannerKey" type="password" placeholder="留空表示保持当前密钥">
    <label>视觉模型（Qwen-VL 等，按需看图）</label>
    <input id="visionModel" placeholder="Qwen/Qwen2.5-VL-72B-Instruct">
    <label>视觉 API Key（同厂商可留空）</label>
    <input id="visionKey" type="password" placeholder="留空复用主脑或保持不变">
    <div class="row" style="margin-top:10px">
      <button class="primary" onclick="saveCfg()">保存配置</button>
      <button onclick="undoLast()">撤销上一步</button>
    </div>
  </div>
  <div class="card">
    <h2>用量与成本估算</h2>
    <div id="usageBox" style="font-size:12px;color:var(--muted)">尚未发起对话</div>
  </div>
  <div class="card">
    <h2>外部智能体 MCP 接入</h2>
    <button onclick="copyMcp()">复制 MCP 配置 JSON</button>
    <pre id="mcpBox" style="max-height:180px"></pre>
  </div>
</aside>
<main>
  <div id="engineBanner"></div>
  <div id="log"></div>
  <div class="composer">
    <div class="chips">
      <button onclick="setDoc('examples/practice/产品合成.psd')">示例：产品合成.psd</button>
      <button onclick="setDoc('examples/practice/内容识别填充练习.pcraft')">示例：去杂物练习.pcraft</button>
      <button onclick="setDoc('examples/templates/商品上新模板.pcraft')">示例：上新模板.pcraft</button>
    </div>
    <div class="row">
      <input id="docPath" placeholder="可选：稿件路径（未连桌面画布时填写，支持 ~/Desktop/... 或 examples/practice/产品合成.psd）">
    </div>
    <div class="row">
      <textarea id="prompt" rows="2" placeholder="输入设计需求（⌘/Ctrl+Enter 发送），例如：把标题改成「周末上新」，给商品提亮一点"></textarea>
      <button id="sendBtn" class="primary" onclick="send()">发送</button>
      <button id="pauseBtn" hidden onclick="controlTurn(this.dataset.action)">暂停</button>
      <button id="stopBtn" hidden class="danger" onclick="controlTurn('cancel')">停止</button>
      <button id="continueBtn" hidden onclick="send(true)">继续任务</button>
    </div>
  </div>
</main>
<script>
const TOKEN = __TOKEN_JSON__;
const PRESET_MODELS = {
  deepseek: ['deepseek-chat', 'Qwen/Qwen2.5-VL-72B-Instruct'],
  siliconflow: ['deepseek-ai/DeepSeek-V3', 'Qwen/Qwen2.5-VL-72B-Instruct'],
  dashscope: ['deepseek-v3', 'qwen-vl-plus'],
  openrouter: ['deepseek/deepseek-chat-v3-0324', 'qwen/qwen2.5-vl-72b-instruct'],
  ollama: ['qwen2.5:14b', 'qwen2.5vl:7b']
};
let sessionId = null, turnId = null, resumeId = null, busy = false;
function renderControls(state) {
  const pause = document.getElementById('pauseBtn');
  const stop = document.getElementById('stopBtn');
  document.getElementById('sendBtn').hidden = busy;
  document.getElementById('continueBtn').hidden = busy || !resumeId;
  pause.hidden = stop.hidden = !busy;
  pause.disabled = !turnId || state === 'stopping' || state === 'pausing';
  stop.disabled = !turnId || state === 'stopping';
  pause.dataset.action = state === 'paused' ? 'resume' : 'pause';
  pause.textContent = state === 'paused' ? '继续' : state === 'pausing' ? '暂停中…' : '暂停';
  stop.textContent = state === 'stopping' ? '停止中…' : '停止';
}
async function controlTurn(action) {
  if (!turnId || !sessionId) return;
  try {
    const response = await fetch('/api/chat/' + action, { method:'POST', headers:headers(),
      body:JSON.stringify({session_id:sessionId, turn_id:turnId}) });
    const data = await response.json();
    if (!data.accepted && busy) addMsg('tool', data.error || '本次运行已经结束。');
  } catch (err) { addMsg('tool', '控制请求失败，任务可能仍在运行。' + err); }
}
const headers = () => ({ 'Content-Type': 'application/json', 'Authorization': 'Bearer ' + TOKEN });
function setDoc(p) { document.getElementById('docPath').value = p; }
function onPresetChange() {
  const m = PRESET_MODELS[document.getElementById('preset').value];
  if (m) {
    document.getElementById('plannerModel').value = m[0];
    document.getElementById('visionModel').value = m[1];
  }
}
function addMsg(cls, text) {
  const el = document.createElement('div');
  el.className = 'msg ' + cls;
  el.textContent = text;
  document.getElementById('log').appendChild(el);
  el.scrollIntoView({ behavior: 'smooth', block: 'end' });
  return el;
}
async function refresh() {
  const [st, cfg, mcp] = await Promise.all([
    fetch('/api/status', { headers: headers() }).then(r => r.json()),
    fetch('/api/config', { headers: headers() }).then(r => r.json()),
    fetch('/api/mcp-config', { headers: headers() }).then(r => r.json()),
  ]);
  const b = document.getElementById('modeBadge');
  const banner = document.getElementById('engineBanner');
  if (st.mode === 'bridge') {
    b.textContent = 'Bridge 实时画布';
    b.className = 'badge ok';
    banner.style.display = 'none';
  } else if (st.cli_available) {
    b.textContent = 'Headless 无头引擎';
    b.className = 'badge ok';
    banner.style.display = 'none';
  } else {
    b.textContent = '未找到引擎 CLI';
    b.className = 'badge err';
    banner.style.display = 'block';
    banner.textContent = '⚠ 尚未检测到 PhotoCraft 0.23.1 引擎（cli_available=false）。请先在终端执行：bash app/P一下.command --version（或 bash app/editor-ui/build-macos.sh --install）安装运行时后刷新本页。';
  }
  const sel = document.getElementById('preset');
  sel.innerHTML = Object.entries(cfg.presets).map(([k, v]) => `<option value="${k}">${v}</option>`).join('');
  sel.value = cfg.provider_preset;
  document.getElementById('plannerModel').value = cfg.planner.model;
  document.getElementById('visionModel').value = cfg.vision.model;
  document.getElementById('mcpBox').textContent = JSON.stringify(mcp.stdio_config, null, 2);
}
async function saveCfg() {
  const body = {
    provider_preset: document.getElementById('preset').value,
    planner: { model: document.getElementById('plannerModel').value },
    vision: { model: document.getElementById('visionModel').value },
  };
  const pk = document.getElementById('plannerKey').value.trim();
  const vk = document.getElementById('visionKey').value.trim();
  if (pk) body.planner.api_key = pk;
  if (vk) body.vision.api_key = vk;
  await fetch('/api/config', { method: 'POST', headers: headers(), body: JSON.stringify(body) });
  addMsg('tool', '模型配置已保存。');
  refresh();
}
async function undoLast() {
  const res = await fetch('/api/undo', { method: 'POST', headers: headers(),
    body: JSON.stringify({document_path: document.getElementById('docPath').value.trim() || undefined}) }).then(r => r.json());
  addMsg('tool', '撤销结果：' + JSON.stringify(res, null, 2));
}
async function copyMcp() {
  await navigator.clipboard.writeText(document.getElementById('mcpBox').textContent);
  addMsg('tool', '已复制 MCP 配置到剪贴板。');
}
document.getElementById('prompt').addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); send(); }
});
async function send(resume = false) {
  if (busy) return;
  const input = document.getElementById('prompt');
  const text = resume ? '继续任务' : input.value.trim();
  if (!text) return;
  if (!resume) input.value = '';
  busy = true;
  renderControls('starting');
  const approvals = [];
  addMsg('user', text);
  let currentEl = addMsg('assistant', '思考中…');
  let currentBuf = '';
  try {
  const docField = document.getElementById('docPath');
  const startPath = docField.value.trim();
  const resp = await fetch('/api/chat', {
    method: 'POST',
    headers: headers(),
    body: JSON.stringify({
      session_id: sessionId,
      message: text,
      context: { document_path: startPath || undefined,
        ...(resume ? { resume_task:true, task_id:resumeId } : {}) },
    }),
  });
  if (!resp.ok) throw new Error('HTTP ' + resp.status);
  let terminal = false;
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let rem = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    rem += decoder.decode(value, { stream: true });
    const parts = rem.split('\\n\\n');
    rem = parts.pop() || '';
    for (const part of parts) {
      const lines = part.split('\\n');
      const ev = (lines.find(l => l.startsWith('event:')) || '').slice(6).trim();
      const dataStr = (lines.find(l => l.startsWith('data:')) || '').slice(5).trim();
      if (!dataStr) continue;
      const data = JSON.parse(dataStr);
      if (ev === 'session') {
        sessionId = data.session_id;
        turnId = data.turn_id;
        resumeId = null;
        renderControls(data.state);
      }
      if (ev === 'task_state' && data.turn_id === turnId) renderControls(data.state);
      if (ev === 'delta' && data.kind === 'content') {
        if (!currentEl) { currentEl = addMsg('assistant', ''); currentBuf = ''; }
        currentBuf += data.text;
        currentEl.textContent = currentBuf;
      }
      if (ev === 'tool_call') {
        if (currentEl && !currentBuf) currentEl.remove();
        currentEl = null; currentBuf = '';
        addMsg('tool', '▶ 调用工具 ' + data.tool + ' ' + JSON.stringify(data.arguments));
      }
      if (ev === 'tool_result') {
        if (currentEl && !currentBuf) currentEl.remove();
        currentEl = null; currentBuf = '';
        const status = data.result?.cancelled ? '已取消 ' : data.ok ? '✓ ' : '✗ ';
        addMsg('tool', status + data.tool + ' ' + JSON.stringify(data.result));
      }
      if (ev === 'usage') {
        document.getElementById('usageBox').textContent =
          `输入 ${data.prompt_tokens}（缓存命中 ${Math.round(data.cache_hit_rate*100)}%）· 输出 ${data.completion_tokens} · 估算 ¥${data.estimated_cost_cny}`;
      }
      if (ev === 'approval_required') {
        currentEl = null; currentBuf = '';
        const card = addMsg('tool', '⚠ 需要确认：' + data.reason + '\\n');
        const okBtn = document.createElement('button'); okBtn.className = 'primary'; okBtn.textContent = '确认执行';
        const noBtn = document.createElement('button'); noBtn.className = 'danger'; noBtn.textContent = '取消';
        approvals.push(okBtn, noBtn);
        const approve = async approved => {
          okBtn.disabled = noBtn.disabled = true;
          try {
            const r = await fetch('/api/approve', { method:'POST', headers:headers(),
              body:JSON.stringify({approval_id:data.approval_id, approved}) });
            if (!r.ok) throw new Error('HTTP ' + r.status);
          } catch (err) {
            if (busy && !terminal) okBtn.disabled = noBtn.disabled = false;
            addMsg('tool', '审批提交失败 ' + err);
          }
        };
        okBtn.onclick = () => approve(true);
        noBtn.onclick = () => approve(false);
        card.appendChild(okBtn); card.appendChild(noBtn);
      }
      if (ev === 'done') {
        terminal = true;
        resumeId = data.task_progress?.can_resume ? data.task_progress.task_id : null;
        if (data.active_document && docField.value.trim() === startPath) setDoc(data.active_document);
        if (currentEl && !currentBuf) { currentEl.textContent = data.reply || '完成'; }
        else if (data.reply) { addMsg('assistant', data.reply); }
      }
      if (ev === 'error') {
        terminal = true;
        if (currentEl && !currentBuf) currentEl.textContent = '出错：' + data.message;
        else addMsg('assistant', '出错：' + data.message);
      }
    }
  }
  if (!terminal) throw new Error('连接中断，请检查稿件与任务状态。');
  } catch (err) {
    if (currentEl && !currentBuf) currentEl.remove();
    addMsg('tool', String(err));
  } finally {
    approvals.forEach(btn => { btn.disabled = true; });
    busy = false;
    turnId = null;
    renderControls('idle');
  }
}
refresh();
</script>
</body>
</html>
"""


_LOG_LOCK = threading.Lock()
MAX_LOG_BYTES = 512 * 1024


def append_daemon_log(level: str, message: str) -> None:
    """将守护进程关键事件与错误写入 Agent/daemon.log（自动截断上限 512 KiB）。"""
    path = daemon_log_path()
    stamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{stamp}] [{level}] {message}\n'
    with _LOG_LOCK:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file() and path.stat().st_size > MAX_LOG_BYTES:
                tail = path.read_bytes()[-MAX_LOG_BYTES // 2:]
                path.write_bytes(tail)
            with path.open('a', encoding='utf-8') as fh:
                fh.write(line)
        except Exception:
            pass


def read_daemon_log_tail(max_lines: int = 80) -> str:
    path = daemon_log_path()
    if not path.is_file():
        return '(尚无诊断日志)'
    try:
        lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
        return '\n'.join(lines[-max(1, min(300, max_lines)):])
    except Exception as err:
        return f'(读取日志失败：{err})'


class AgentRuntime:
    """聚合后端、模型客户端、工具箱、编排器与 MCP 服务的统一运行时。"""

    def __init__(self, config: AgentConfig, backend: EngineBackend | None = None):
        self.config = config
        self.backend = backend or EngineBackend()
        self.model_client = OpenAICompatClient(config)
        self.registry = DesignToolRegistry(self.backend, self.model_client, config)
        self.orchestrator = AgentOrchestrator(config, self.registry, self.model_client)
        self.mcp = PyixiaMcpServer(self.registry, config)
        append_daemon_log('INFO', f'runtime initialized (python={sys.executable}, preset={config.provider_preset}, mode={config.planner_mode})')

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        preset = patch.get('provider_preset')
        if isinstance(preset, str) and preset in PROVIDER_PRESETS and preset != self.config.provider_preset:
            apply_preset(self.config, preset)
        planner_mode = patch.get('planner_mode')
        if isinstance(planner_mode, str) and planner_mode.strip():
            apply_planner_mode(self.config, planner_mode)
        for section in ('planner', 'vision', 'image_gen'):
            sub = patch.get(section)
            if isinstance(sub, dict):
                ep = getattr(self.config, section)
                if 'base_url' in sub and sub['base_url'] is not None:
                    ep.base_url = str(sub['base_url']).strip().rstrip('/')
                if 'model' in sub and sub['model'] is not None:
                    ep.model = str(sub['model']).strip()
                if 'api_key' in sub and str(sub['api_key']).strip():
                    ep.api_key = str(sub['api_key']).strip()
        if 'allow_external_mcp' in patch:
            self.config.allow_external_mcp = bool(patch['allow_external_mcp'])
        if 'require_approval_for_destructive' in patch:
            self.config.require_approval_for_destructive = bool(patch['require_approval_for_destructive'])
        if 'compact_tool_schemas' in patch:
            self.config.compact_tool_schemas = bool(patch['compact_tool_schemas'])
        if 'ssl_verify' in patch:
            self.config.ssl_verify = bool(patch['ssl_verify'])
        if 'ca_bundle' in patch and patch['ca_bundle'] is not None:
            self.config.ca_bundle = str(patch['ca_bundle']).strip()
        if 'max_steps_per_turn' in patch:
            self.config.max_steps_per_turn = max(1, min(60, int(patch['max_steps_per_turn'])))
        for key in ('max_tool_calls_per_turn', 'max_writes_per_turn'):
            if key in patch:
                setattr(self.config, key, max(1, min(256, int(patch[key]))))
        if 'max_turn_cost_cny' in patch:
            self.config.max_turn_cost_cny = max(0.05, min(20.0, float(patch['max_turn_cost_cny'])))
        share_same_provider_keys(self.config)
        save_config(self.config)
        append_daemon_log('INFO', f'config updated (preset={self.config.provider_preset}, mode={self.config.planner_mode}, model={self.config.planner.model})')
        return self.config.to_public_dict()


def build_http_server(runtime: AgentRuntime, host: str | None = None, port: int | None = None) -> ThreadingHTTPServer:
    bind_host = host or runtime.config.daemon_host or '127.0.0.1'
    if bind_host not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError(f'出于安全原因，本地助手服务仅允许绑定回环地址，拒绝：{bind_host}')
    bind_port = runtime.config.daemon_port if port is None else int(port)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _is_authorized(self) -> bool:
            auth = self.headers.get('Authorization', '')
            if auth.startswith('Bearer ') and auth[7:].strip() == runtime.config.daemon_token:
                return True
            if self.headers.get('X-Pyixia-Token', '').strip() == runtime.config.daemon_token:
                return True
            return False

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get('Content-Length') or 0)
            if length > 4 * 1024 * 1024:
                raise ValueError('请求体超过 4 MiB 上限。')
            raw = self.rfile.read(length) if length else b'{}'
            data = json.loads(raw.decode('utf-8'))
            if not isinstance(data, dict):
                raise ValueError('请求体必须是 JSON 对象。')
            return data

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == '/health':
                self._send_json(HTTPStatus.OK, {'ok': True, 'mode': runtime.backend.status()['mode']})
                return
            if path == '/':
                html = CONSOLE_HTML.replace('__TOKEN_JSON__', json.dumps(runtime.config.daemon_token)).encode('utf-8')
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Content-Length', str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if not self._is_authorized():
                self._send_json(HTTPStatus.UNAUTHORIZED, {'error': 'Unauthorized'})
                return
            if path == '/api/status':
                self._send_json(HTTPStatus.OK, runtime.backend.status())
                return
            if path == '/api/config':
                self._send_json(HTTPStatus.OK, runtime.config.to_public_dict())
                return
            if path == '/api/mcp-config':
                self._send_json(HTTPStatus.OK, generate_mcp_client_config(runtime.config))
                return
            if path == '/api/sessions':
                self._send_json(HTTPStatus.OK, {'sessions': runtime.orchestrator.list_sessions()})
                return
            if path == '/api/sessions/latest':
                latest = runtime.orchestrator.latest_session()
                self._send_json(HTTPStatus.OK, latest or {'session_id': None, 'ui_items': [], 'usage': {}})
                return
            if path == '/api/brand-kit':
                self._send_json(HTTPStatus.OK, brand_kit.load_brand_kits())
                return
            if path == '/api/diagnostics':
                self._send_json(HTTPStatus.OK, {
                    'python': sys.executable,
                    'python_version': sys.version.split()[0],
                    'platform': sys.platform,
                    'log_path': str(daemon_log_path()),
                    'log_tail': read_daemon_log_tail(80),
                    'status': runtime.backend.status(),
                    'config': runtime.config.to_public_dict(),
                    'context_telemetry': runtime.orchestrator.context_telemetry(),
                })
                return
            if path == '/api/tools':
                self._send_json(HTTPStatus.OK, {'tools': runtime.registry.mcp_tools()})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {'error': 'Not Found'})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if not self._is_authorized():
                self._send_json(HTTPStatus.UNAUTHORIZED, {'error': 'Unauthorized'})
                return
            try:
                body = self._read_json()
            except Exception as err:
                self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(err)})
                return

            if path == '/mcp':
                if not runtime.config.allow_external_mcp:
                    self._send_json(HTTPStatus.FORBIDDEN, {'error': '外部 MCP 接入已在 P一下 设置中关闭。'})
                    return
                reply = runtime.mcp.handle_message(body)
                if reply is None:
                    self.send_response(HTTPStatus.ACCEPTED)
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                self._send_json(HTTPStatus.OK, reply)
                return

            if path == '/api/config':
                try:
                    updated = runtime.update_config(body)
                    self._send_json(HTTPStatus.OK, updated)
                except Exception as err:
                    append_daemon_log('ERROR', f'/api/config failed: {err}')
                    self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(err)})
                return

            if path == '/api/test-connection':
                target = str(body.get('target') or 'planner')
                ep = getattr(runtime.config, target, None)
                if ep is None:
                    self._send_json(HTTPStatus.BAD_REQUEST, {'ok': False, 'error': f'未知端点：{target}'})
                    return
                try:
                    turn = runtime.model_client.chat(
                        messages=[{'role': 'user', 'content': 'ping'}],
                        tools=None,
                        endpoint=ep,
                        temperature=0.0,
                    )
                    self._send_json(HTTPStatus.OK, {'ok': True, 'model': turn.model, 'reply': turn.content[:60]})
                except Exception as err:
                    append_daemon_log('ERROR', f'/api/test-connection({target}) failed: {err}')
                    self._send_json(HTTPStatus.OK, {'ok': False, 'error': str(err)})
                return

            if path == '/api/sessions/new':
                self._send_json(HTTPStatus.OK, runtime.orchestrator.new_session())
                return

            if path in ('/api/chat/cancel', '/api/chat/pause', '/api/chat/resume'):
                action = path.rsplit('/', 1)[1]
                sid, tid = body.get('session_id'), body.get('turn_id')
                try:
                    if action == 'cancel':
                        res = runtime.orchestrator.cancel_session(sid, tid)
                    else:
                        if not isinstance(tid, str) or not tid:
                            raise ValueError('暂停和继续需要 turn_id。')
                        res = runtime.orchestrator.control_session(sid, action, tid)
                except ValueError as err:
                    self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(err)})
                    return
                self._send_json(HTTPStatus.OK, res)
                return

            if path == '/api/variant':
                try:
                    res = runtime.registry.switch_variant_layers(
                        variants=list(body.get('variants') or []),
                        active=str(body.get('active') or ''),
                        document_path=body.get('document_path'),
                    )
                    self._send_json(HTTPStatus.OK, res)
                except Exception as err:
                    self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(err)})
                return

            if path == '/api/brand-kit':
                try:
                    action = str(body.get('action') or 'upsert')
                    res = runtime.registry.call('manage_brand_kit', {**body, 'action': action})
                    self._send_json(HTTPStatus.OK, res)
                except Exception as err:
                    self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(err)})
                return

            if path == '/api/approve':
                try:
                    res = runtime.orchestrator.resolve_approval(str(body['approval_id']), body['approved'])
                    self._send_json(HTTPStatus.OK, res)
                except Exception as err:
                    self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(err)})
                return

            if path == '/api/undo':
                try:
                    res = runtime.backend.undo_snapshot(body.get('snapshot_id'), document_path=body.get('document_path'))
                    self._send_json(HTTPStatus.OK, res)
                except Exception as err:
                    self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(err)})
                return

            if path == '/api/preview':
                try:
                    res = runtime.backend.render_preview_png(
                        document_path=body.get('document_path'),
                        max_side=int(body.get('max_side') or runtime.config.preview_max_side),
                    )
                    self._send_json(HTTPStatus.OK, res)
                except Exception as err:
                    self._send_json(HTTPStatus.BAD_REQUEST, {'error': str(err)})
                return

            if path == '/api/chat':
                self._handle_chat_sse(body)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {'error': 'Not Found'})

        def _handle_chat_sse(self, body: dict[str, Any]) -> None:
            message = str(body.get('message') or '').strip()
            if not message:
                self._send_json(HTTPStatus.BAD_REQUEST, {'error': 'message 不能为空。'})
                return
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Connection', 'close')
            self.end_headers()

            events: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue()

            def _worker() -> None:
                try:
                    runtime.orchestrator.run_turn(
                        user_message=message,
                        session_id=body.get('session_id'),
                        context=body.get('context') if isinstance(body.get('context'), dict) else None,
                        emit=lambda ev, data: events.put((ev, data)),
                        auto_approve=body.get('auto_approve') is True,
                    )
                except Exception as err:
                    append_daemon_log('ERROR', f'/api/chat error: {err}')
                    events.put(('error', {'message': str(err)}))
                finally:
                    events.put(None)

            threading.Thread(target=_worker, daemon=True).start()
            streamed_in_step = False
            active = None
            while True:
                try:
                    item = events.get(timeout=5)
                except queue.Empty:
                    item = ('heartbeat', {})
                if item is None:
                    break
                ev, data = item
                if ev == 'session':
                    active = data
                if ev in ('step_start', 'tool_call', 'tool_result'):
                    streamed_in_step = False
                elif ev == 'delta' and data.get('kind') == 'content' and data.get('text'):
                    streamed_in_step = True
                elif ev == 'done' and streamed_in_step and data.get('stop_reason') not in ('incomplete', 'planner_error'):
                    data = {**data, 'full_reply': data.get('reply', ''), 'reply': ''}
                frame = f'event: {ev}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'.encode('utf-8')
                try:
                    self.wfile.write(frame)
                    self.wfile.flush()
                except OSError:
                    if active and active.get('turn_id'):
                        runtime.orchestrator.cancel_session(active['session_id'], active['turn_id'])
                    break

    return ThreadingHTTPServer((bind_host, bind_port), Handler)
