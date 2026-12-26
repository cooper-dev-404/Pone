//! P一下 原生 egui「AI 助手」可停靠侧栏面板。
//!
//! 特点：
//! - 零新增 Cargo 依赖：基于 `std::net::TcpStream` 实现本机回环 HTTP/1.1 与 SSE 流式解析；
//! - 零阻塞渲染线程：所有网络与模型调用都在后台线程完成，通过 `mpsc` 通道增量推送到 egui；
//! - 实时感知画布上下文：自动读取当前文档名、路径、激活图层与精确选区坐标 `[x, y, w, h]`；
//! - 设计师友好交互：折叠式中文工具步骤卡、轻量 Markdown 渲染、一键停止/新对话/会话持久化恢复、
//!   极速/深度模式切换、多版本候选层切换、完整设置页（含生图/SSL/Brand Kit/MCP/诊断日志）。

use std::sync::mpsc::{self, Receiver, Sender};

use egui::text::LayoutJob;
use egui::{Color32, CornerRadius, FontId, RichText, Stroke, TextFormat, Vec2};
use serde_json::{Value, json};

use crate::PhotocraftApp;
use crate::theme::{self, Tokens};

#[cfg(not(target_arch = "wasm32"))]
use std::io::{BufRead, BufReader, Read, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::net::TcpStream;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

const PRESET_OPTIONS: &[(&str, &str)] = &[
    ("deepseek", "DeepSeek 官方（主脑极低价）"),
    ("siliconflow", "硅基流动（单 Key 含 DeepSeek + Qwen-VL + FLUX）"),
    ("dashscope", "阿里云百炼（DeepSeek + Qwen-VL）"),
    ("openrouter", "OpenRouter 聚合"),
    ("ollama", "本机 Ollama（零费用离线）"),
];

#[derive(Debug, Clone, Default)]
pub struct CanvasContext {
    pub document_path: Option<String>,
    pub document_name: Option<String>,
    pub selected_layer: Option<String>,
    pub has_selection: bool,
    pub selection_bounds: Option<[i32; 4]>,
}

#[derive(Debug, Clone)]
pub enum ChatItem {
    User(String),
    Assistant(String),
    ToolStep {
        tool: String,
        label: String,
        detail: String,
        ok: Option<bool>,
        expanded: bool,
        variants: Vec<String>,
        active_variant: Option<String>,
    },
    Approval {
        approval_id: String,
        reason: String,
        resolved: Option<bool>,
    },
    Notice(String),
    Error(String),
}

#[derive(Debug, Clone, Default)]
pub struct UsageSummary {
    pub prompt_tokens: u64,
    pub cache_hit_rate: f64,
    pub completion_tokens: u64,
    pub estimated_cost_cny: f64,
}

#[derive(Debug, Clone)]
pub struct ConfigSnapshot {
    pub preset: String,
    pub planner_mode: String,
    pub planner_model: String,
    pub planner_base_url: String,
    pub planner_has_key: bool,
    pub vision_model: String,
    pub vision_base_url: String,
    pub vision_has_key: bool,
    pub image_model: String,
    pub image_base_url: String,
    pub image_has_key: bool,
    pub allow_external_mcp: bool,
    pub compact_tool_schemas: bool,
    pub ssl_verify: bool,
    pub ca_bundle: String,
}

#[derive(Debug, Clone)]
pub enum AgentUiEvent {
    Session(String),
    Started(String, String),
    TaskState(String, String),
    StreamError(String),
    SessionRestored {
        session_id: String,
        items: Vec<ChatItem>,
        resume_id: Option<String>,
        usage: UsageSummary,
    },
    DeltaContent(String),
    ToolCall { tool: String, detail: String },
    ToolCancelled(String),
    ToolResult { tool: String, ok: bool, detail: String, variants: Vec<String> },
    ApprovalRequired { approval_id: String, reason: String },
    Usage(UsageSummary),
    Done(String, Option<String>),
    Notice(String),
    Error(String),
    ConfigLoaded(Box<ConfigSnapshot>),
    McpConfigLoaded(String),
    DiagnosticsLoaded(String),
    BrandKitLoaded {
        name: String,
        font: String,
        colors: String,
        tone: String,
    },
    StatusLoaded { mode: String },
}

pub struct AgentPanelState {
    pub open: bool,
    pub show_settings: bool,
    pub show_ref_input: bool,
    pub daemon_host: String,
    pub daemon_port: u16,
    pub daemon_token: String,
    pub engine_mode: String,
    pub session_id: Option<String>,
    pub input: String,
    pub reference_image_path: String,
    pub busy: bool,
    turn_id: Option<String>,
    task_state: String,
    resume_id: Option<String>,
    pub items: Vec<ChatItem>,
    pub usage: UsageSummary,
    pub preset: String,
    pub planner_mode: String,
    pub planner_base_url: String,
    pub planner_model: String,
    pub planner_key_input: String,
    pub planner_has_key: bool,
    pub vision_base_url: String,
    pub vision_model: String,
    pub vision_key_input: String,
    pub vision_has_key: bool,
    pub image_base_url: String,
    pub image_model: String,
    pub image_key_input: String,
    pub image_has_key: bool,
    pub allow_external_mcp: bool,
    pub compact_tool_schemas: bool,
    pub ssl_verify: bool,
    pub ca_bundle: String,
    pub brand_name: String,
    pub brand_font: String,
    pub brand_colors: String,
    pub brand_tone: String,
    pub mcp_snippet: String,
    pub diagnostics_text: String,
    initialized: bool,
    rx: Receiver<AgentUiEvent>,
    tx: Sender<AgentUiEvent>,
}

impl Default for AgentPanelState {
    fn default() -> Self {
        let (tx, rx) = mpsc::channel();
        let mut state = Self {
            open: true,
            show_settings: false,
            show_ref_input: false,
            daemon_host: "127.0.0.1".into(),
            daemon_port: 18421,
            daemon_token: String::new(),
            engine_mode: "连接中…".into(),
            session_id: None,
            input: String::new(),
            reference_image_path: String::new(),
            busy: false,
            turn_id: None,
            task_state: String::new(),
            resume_id: None,
            items: vec![welcome_item()],
            usage: UsageSummary::default(),
            preset: "deepseek".into(),
            planner_mode: "fast".into(),
            planner_base_url: "https://api.deepseek.com/v1".into(),
            planner_model: "deepseek-chat".into(),
            planner_key_input: String::new(),
            planner_has_key: false,
            vision_base_url: "https://api.siliconflow.cn/v1".into(),
            vision_model: "Qwen/Qwen2.5-VL-72B-Instruct".into(),
            vision_key_input: String::new(),
            vision_has_key: false,
            image_base_url: "https://api.siliconflow.cn/v1".into(),
            image_model: "black-forest-labs/FLUX.1-schnell".into(),
            image_key_input: String::new(),
            image_has_key: false,
            allow_external_mcp: true,
            compact_tool_schemas: true,
            ssl_verify: true,
            ca_bundle: String::new(),
            brand_name: String::new(),
            brand_font: String::new(),
            brand_colors: String::new(),
            brand_tone: String::new(),
            mcp_snippet: String::new(),
            diagnostics_text: String::new(),
            initialized: false,
            rx,
            tx,
        };
        state.reload_local_credentials();
        state
    }
}

fn welcome_item() -> ChatItem {
    ChatItem::Assistant(
        "你好，我是 **P一下 AI 设计助手**。可以直接让我改标题、调主体曲线、按画布选区去杂物或批量出图；所有修改均保留可编辑图层，并支持一键原子撤销。".into(),
    )
}

impl AgentPanelState {
    fn reload_local_credentials(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some((host, port, token)) = read_local_credentials() {
            self.daemon_host = host;
            self.daemon_port = port;
            self.daemon_token = token;
        }
    }

    fn ensure_connected(&mut self, ctx: &egui::Context) {
        if self.initialized {
            return;
        }
        self.initialized = true;
        self.reload_local_credentials();
        let ctx = ctx.clone();

        #[cfg(not(target_arch = "wasm32"))]
        {
            let fallback_host = self.daemon_host.clone();
            let fallback_port = self.daemon_port;
            let fallback_token = self.daemon_token.clone();
            let should_restore = self.session_id.is_none() && self.items.len() <= 1;
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                // 等待随包启动的 Python 助手守护进程完成绑定与 config.json 写入（最多 6 秒）
                let mut connected: Option<(String, u16, String, Value)> = None;
                for _ in 0..20 {
                    let (host, port, token) = read_local_credentials()
                        .unwrap_or_else(|| (fallback_host.clone(), fallback_port, fallback_token.clone()));
                    if !token.is_empty()
                        && let Ok(st) = http_json(&host, port, "GET", "/api/status", &token, None)
                    {
                        connected = Some((host, port, token, st));
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(300));
                }
                let Some((host, port, token, st)) = connected else {
                    let _ = tx.send(AgentUiEvent::StatusLoaded { mode: "offline".into() });
                    ctx.request_repaint();
                    return;
                };
                let mode = st.get("mode").and_then(Value::as_str).unwrap_or("headless").to_string();
                let _ = tx.send(AgentUiEvent::StatusLoaded { mode });
                if let Ok(cfg) = http_json(&host, port, "GET", "/api/config", &token, None) {
                    let _ = tx.send(AgentUiEvent::ConfigLoaded(Box::new(parse_config_snapshot(&cfg))));
                }
                if let Ok(mcp) = http_json(&host, port, "GET", "/api/mcp-config", &token, None)
                    && let Some(stdio) = mcp.get("stdio_config")
                    && let Ok(pretty) = serde_json::to_string_pretty(stdio)
                {
                    let _ = tx.send(AgentUiEvent::McpConfigLoaded(pretty));
                }
                if let Ok(bk) = http_json(&host, port, "GET", "/api/brand-kit", &token, None) {
                    emit_brand_kit_loaded(&bk, &tx);
                }
                if should_restore
                    && let Ok(latest) = http_json(&host, port, "GET", "/api/sessions/latest", &token, None)
                    && let Some(sid) = latest.get("session_id").and_then(Value::as_str)
                    && !sid.is_empty()
                {
                    let restored = parse_persisted_ui_items(&latest);
                    if !restored.is_empty() {
                        let u = parse_usage_summary(latest.get("usage"));
                        let _ = tx.send(AgentUiEvent::SessionRestored {
                            session_id: sid.to_string(),
                            items: restored,
                            resume_id: latest["resume_task_id"].as_str().map(str::to_string),
                            usage: u,
                        });
                    }
                }
                ctx.request_repaint();
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = ctx;
    }

    fn poll_events(&mut self) {
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                AgentUiEvent::Session(sid) => {
                    if !self.busy && self.session_id.is_none() {
                        self.session_id = Some(sid);
                    }
                }
                AgentUiEvent::Started(sid, tid) => {
                    self.session_id = Some(sid);
                    self.turn_id = Some(tid);
                    self.task_state = "running".into();
                }
                AgentUiEvent::TaskState(tid, state) => {
                    if self.turn_id.as_ref() == Some(&tid) {
                        self.task_state = state;
                    }
                }
                AgentUiEvent::SessionRestored { session_id, items, usage, resume_id } => {
                    if self.busy || self.session_id.is_some() { continue; }
                    self.session_id = Some(session_id);
                    self.items = items;
                    self.resume_id = resume_id;
                    self.usage = usage;
                }
                AgentUiEvent::DeltaContent(delta) => {
                    if let Some(ChatItem::Assistant(buf)) = self.items.last_mut() {
                        buf.push_str(&delta);
                    } else {
                        self.items.push(ChatItem::Assistant(delta));
                    }
                }
                AgentUiEvent::ToolCancelled(tool) => {
                    let message = ChatItem::Notice(format!("已取消 · {}", friendly_tool_label(&tool, false, None)));
                    if let Some(item) = self.items.iter_mut().rev().find(|item|
                        matches!(item, ChatItem::ToolStep { tool: name, ok: None, .. } if name == &tool)
                    ) {
                        *item = message;
                    } else {
                        self.items.push(message);
                    }
                }
                AgentUiEvent::ToolCall { tool, detail } => {
                    self.clear_placeholder();
                    let label = friendly_tool_label(&tool, false, None);
                    self.items.push(ChatItem::ToolStep {
                        tool,
                        label,
                        detail,
                        ok: None,
                        expanded: false,
                        variants: Vec::new(),
                        active_variant: None,
                    });
                }
                AgentUiEvent::ToolResult { tool, ok, detail, variants } => {
                    let label = friendly_tool_label(&tool, true, Some(ok));
                    let active_variant = variants.first().cloned();
                    // 优先合并到同工具的进行中步骤卡，减少刷屏
                    let merged = self.items.iter_mut().rev().take(3).find_map(|item| match item {
                        ChatItem::ToolStep { tool: t, label: lbl, detail: det, ok: status, variants: vars, active_variant: act, .. }
                            if *t == tool && status.is_none() =>
                        {
                            *lbl = label.clone();
                            *det = detail.clone();
                            *status = Some(ok);
                            *vars = variants.clone();
                            *act = active_variant.clone();
                            Some(())
                        }
                        _ => None,
                    });
                    if merged.is_none() {
                        self.items.push(ChatItem::ToolStep {
                            tool,
                            label,
                            detail,
                            ok: Some(ok),
                            expanded: !ok,
                            variants,
                            active_variant,
                        });
                    }
                }
                AgentUiEvent::ApprovalRequired { approval_id, reason } => {
                    self.items.push(ChatItem::Approval {
                        approval_id,
                        reason,
                        resolved: None,
                    });
                }
                AgentUiEvent::Usage(u) => self.usage = u,
                AgentUiEvent::Done(reply, resume_id) => {
                    self.end_turn();
                    self.resume_id = resume_id;
                    match self.items.last_mut() {
                        Some(ChatItem::Assistant(_)) => {}
                        _ if !reply.is_empty() => self.items.push(ChatItem::Assistant(reply)),
                        _ => {}
                    }
                }
                AgentUiEvent::Notice(msg) => self.items.push(ChatItem::Notice(msg)),
                AgentUiEvent::Error(msg) => self.items.push(ChatItem::Error(msg)),
                AgentUiEvent::StreamError(msg) => {
                    self.end_turn();
                    self.items.push(ChatItem::Error(msg));
                }
                AgentUiEvent::ConfigLoaded(cfg) => {
                    self.preset = cfg.preset;
                    self.planner_mode = cfg.planner_mode;
                    self.planner_model = cfg.planner_model;
                    self.planner_base_url = cfg.planner_base_url;
                    self.planner_has_key = cfg.planner_has_key;
                    self.vision_model = cfg.vision_model;
                    self.vision_base_url = cfg.vision_base_url;
                    self.vision_has_key = cfg.vision_has_key;
                    self.image_model = cfg.image_model;
                    self.image_base_url = cfg.image_base_url;
                    self.image_has_key = cfg.image_has_key;
                    self.allow_external_mcp = cfg.allow_external_mcp;
                    self.compact_tool_schemas = cfg.compact_tool_schemas;
                    self.ssl_verify = cfg.ssl_verify;
                    self.ca_bundle = cfg.ca_bundle;
                }
                AgentUiEvent::McpConfigLoaded(snippet) => self.mcp_snippet = snippet,
                AgentUiEvent::DiagnosticsLoaded(text) => self.diagnostics_text = text,
                AgentUiEvent::BrandKitLoaded { name, font, colors, tone } => {
                    self.brand_name = name;
                    self.brand_font = font;
                    self.brand_colors = colors;
                    self.brand_tone = tone;
                }
                AgentUiEvent::StatusLoaded { mode } => {
                    self.reload_local_credentials();
                    self.engine_mode = match mode.as_str() {
                        "bridge" => "Bridge 实时画布".into(),
                        "offline" => "守护进程未连接（点设置/MCP诊断）".into(),
                        _ => "Headless 引擎".into(),
                    };
                }
            }
        }
    }

    fn clear_placeholder(&mut self) {
        self.items.retain(|item| !matches!(item, ChatItem::Assistant(text) if text.is_empty()));
    }

    fn end_turn(&mut self) {
        self.clear_placeholder();
        self.busy = false;
        self.turn_id = None;
        self.task_state.clear();
        for item in &mut self.items {
            if let ChatItem::Approval { resolved, .. } = item {
                resolved.get_or_insert(false);
            } else if let ChatItem::ToolStep { tool, ok: None, .. } = item {
                *item = ChatItem::Notice(format!("结果未确认 · {}", friendly_tool_label(tool, false, None)));
            }
        }
    }

    fn send_prompt(&mut self, prompt: String, canvas: CanvasContext, ctx: egui::Context) {
        let trimmed = prompt.trim().to_string();
        if trimmed.is_empty() || self.busy {
            return;
        }
        self.reload_local_credentials();
        if self.daemon_token.is_empty() {
            self.items.push(ChatItem::Error("未检测到本机 AI 助手服务，请重开应用或查看「设置/MCP → 诊断日志」。".into()));
            return;
        }
        self.busy = true;
        self.task_state = "starting".into();
        self.items.push(ChatItem::User(trimmed.clone()));
        self.items.push(ChatItem::Assistant(String::new()));

        let mut context_obj = json!({
            "document_path": canvas.document_path,
            "document_name": canvas.document_name,
            "selected_layer": canvas.selected_layer,
            "has_selection": canvas.has_selection,
            "selection_bounds": canvas.selection_bounds,
        });
        if trimmed == "继续任务" && let Some(id) = self.resume_id.as_ref() {
            context_obj["resume_task"] = json!(true);
            context_obj["task_id"] = json!(id);
        }
        self.resume_id = None;
        let ref_img = self.reference_image_path.trim().to_string();
        if !ref_img.is_empty()
            && let Some(obj) = context_obj.as_object_mut()
        {
            obj.insert("reference_image_path".into(), Value::String(ref_img));
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let session_id = self.session_id.clone();
            let tx = self.tx.clone();
            let payload = json!({
                "message": trimmed,
                "session_id": session_id,
                "context": context_obj,
            });
            std::thread::spawn(move || {
                if let Err(err) = stream_chat_sse(&host, port, &token, &payload, &tx, &ctx) {
                    let _ = tx.send(AgentUiEvent::StreamError(err));
                    ctx.request_repaint();
                }
            });
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (canvas, ctx, context_obj);
            self.busy = false;
            self.items.push(ChatItem::Error("Web 版本暂不支持连接本机 AI 助手守护进程。".into()));
        }
    }

    fn control_turn(&mut self, action: &'static str, ctx: egui::Context) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (Some(sid), Some(tid)) = (self.session_id.clone(), self.turn_id.clone()) else { return; };
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                let path = format!("/api/chat/{action}");
                let payload = json!({"session_id": sid, "turn_id": tid});
                match http_json(&host, port, "POST", &path, &token, Some(&payload)) {
                    Ok(data) if data["accepted"].as_bool() == Some(true) => {}
                    Ok(_) => { let _ = tx.send(AgentUiEvent::Notice("该次任务已结束或无法操作。".into())); }
                    Err(err) => { let _ = tx.send(AgentUiEvent::Error(format!("操作请求失败，请核对任务状态。{err}"))); }
                }
                ctx.request_repaint();
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (action, ctx);
    }

    fn start_new_session(&mut self, ctx: egui::Context) {
        if self.busy { return; }
        self.resume_id = None;
        self.reload_local_credentials();
        self.session_id = None;
        self.busy = false;
        self.items = vec![welcome_item()];
        self.usage = UsageSummary::default();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                if let Ok(res) = http_json(&host, port, "POST", "/api/sessions/new", &token, Some(&json!({})))
                    && let Some(sid) = res.get("session_id").and_then(Value::as_str)
                {
                    let _ = tx.send(AgentUiEvent::Session(sid.to_string()));
                }
                ctx.request_repaint();
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = ctx;
    }

    fn toggle_planner_mode(&mut self, mode: &str, ctx: egui::Context) {
        self.planner_mode = mode.to_string();
        self.reload_local_credentials();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let mode_str = self.planner_mode.clone();
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                if let Ok(cfg) = http_json(&host, port, "POST", "/api/config", &token, Some(&json!({ "planner_mode": mode_str }))) {
                    let _ = tx.send(AgentUiEvent::ConfigLoaded(Box::new(parse_config_snapshot(&cfg))));
                }
                ctx.request_repaint();
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = ctx;
    }

    fn switch_variant(&mut self, variants: Vec<String>, active: String, doc_path: Option<String>, ctx: egui::Context) {
        self.reload_local_credentials();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                match http_json(
                    &host,
                    port,
                    "POST",
                    "/api/variant",
                    &token,
                    Some(&json!({ "variants": variants, "active": active, "document_path": doc_path })),
                ) {
                    Ok(_) => {
                        let _ = tx.send(AgentUiEvent::Notice(format!("已切换显示候选版本：{active}")));
                    }
                    Err(err) => {
                        let _ = tx.send(AgentUiEvent::Error(format!("切换版本失败：{err}")));
                    }
                }
                ctx.request_repaint();
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (variants, active, doc_path, ctx);
    }

    fn send_approval(&mut self, approval_id: String, approved: bool, ctx: egui::Context) {
        self.reload_local_credentials();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                let res = http_json(
                    &host,
                    port,
                    "POST",
                    "/api/approve",
                    &token,
                    Some(&json!({ "approval_id": approval_id, "approved": approved })),
                );
                if let Err(err) = res {
                    let _ = tx.send(AgentUiEvent::Error(format!("审批提交失败：{err}")));
                }
                ctx.request_repaint();
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (approval_id, approved, ctx);
    }

    fn trigger_undo(&mut self, ctx: egui::Context) {
        self.reload_local_credentials();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                match http_json(&host, port, "POST", "/api/undo", &token, Some(&json!({}))) {
                    Ok(res) => {
                        let atomic = res.get("atomic_snapshot").and_then(Value::as_bool).unwrap_or(false);
                        let msg = if atomic { "已按快照原子撤销整轮 AI 修改。" } else { "已撤销最近一步 AI 修改。" };
                        let _ = tx.send(AgentUiEvent::Notice(msg.into()));
                    }
                    Err(err) => {
                        let _ = tx.send(AgentUiEvent::Error(format!("撤销失败：{err}")));
                    }
                }
                ctx.request_repaint();
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = ctx;
    }

    fn fetch_diagnostics(&mut self, ctx: egui::Context) {
        self.reload_local_credentials();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                match http_json(&host, port, "GET", "/api/diagnostics", &token, None) {
                    Ok(v) => {
                        let py = v.get("python").and_then(Value::as_str).unwrap_or("-");
                        let pyv = v.get("python_version").and_then(Value::as_str).unwrap_or("-");
                        let mode = v.pointer("/status/mode").and_then(Value::as_str).unwrap_or("-");
                        let log_path = v.get("log_path").and_then(Value::as_str).unwrap_or("-");
                        let tail = v.get("log_tail").and_then(Value::as_str).unwrap_or("(无日志)");
                        let report = format!("Python: {py} ({pyv})\n模式: {mode}\n日志: {log_path}\n---\n{tail}");
                        let _ = tx.send(AgentUiEvent::DiagnosticsLoaded(report));
                    }
                    Err(err) => {
                        let _ = tx.send(AgentUiEvent::DiagnosticsLoaded(format!("读取诊断失败：{err}")));
                    }
                }
                ctx.request_repaint();
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = ctx;
    }

    fn save_brand_kit(&mut self, ctx: egui::Context) {
        if self.brand_name.trim().is_empty() {
            self.items.push(ChatItem::Error("请填写品牌名称后再保存 Brand Kit。".into()));
            return;
        }
        self.reload_local_credentials();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let colors: Vec<String> = self
                .brand_colors
                .split([',', '，', ' '])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            let payload = json!({
                "action": "upsert",
                "name": self.brand_name.trim(),
                "primary_font": self.brand_font.trim(),
                "colors": colors,
                "tone": self.brand_tone.trim(),
            });
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                match http_json(&host, port, "POST", "/api/brand-kit", &token, Some(&payload)) {
                    Ok(_) => {
                        let _ = tx.send(AgentUiEvent::Notice("品牌规范（Brand Kit）已保存并生效。".into()));
                    }
                    Err(err) => {
                        let _ = tx.send(AgentUiEvent::Error(format!("保存 Brand Kit 失败：{err}")));
                    }
                }
                ctx.request_repaint();
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = ctx;
    }

    fn save_settings(&mut self, ctx: egui::Context) {
        self.reload_local_credentials();
        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let tx = self.tx.clone();
            let mut planner = json!({
                "base_url": self.planner_base_url,
                "model": self.planner_model,
            });
            if !self.planner_key_input.trim().is_empty()
                && let Some(obj) = planner.as_object_mut()
            {
                obj.insert("api_key".into(), Value::String(self.planner_key_input.trim().to_string()));
            }
            let mut vision = json!({
                "base_url": self.vision_base_url,
                "model": self.vision_model,
            });
            if !self.vision_key_input.trim().is_empty()
                && let Some(obj) = vision.as_object_mut()
            {
                obj.insert("api_key".into(), Value::String(self.vision_key_input.trim().to_string()));
            }
            let mut image_gen = json!({
                "base_url": self.image_base_url,
                "model": self.image_model,
            });
            if !self.image_key_input.trim().is_empty()
                && let Some(obj) = image_gen.as_object_mut()
            {
                obj.insert("api_key".into(), Value::String(self.image_key_input.trim().to_string()));
            }
            let payload = json!({
                "provider_preset": self.preset,
                "planner_mode": self.planner_mode,
                "planner": planner,
                "vision": vision,
                "image_gen": image_gen,
                "allow_external_mcp": self.allow_external_mcp,
                "compact_tool_schemas": self.compact_tool_schemas,
                "ssl_verify": self.ssl_verify,
                "ca_bundle": self.ca_bundle,
            });
            self.planner_key_input.clear();
            self.vision_key_input.clear();
            self.image_key_input.clear();
            std::thread::spawn(move || {
                match http_json(&host, port, "POST", "/api/config", &token, Some(&payload)) {
                    Ok(cfg) => {
                        let _ = tx.send(AgentUiEvent::ConfigLoaded(Box::new(parse_config_snapshot(&cfg))));
                        let _ = tx.send(AgentUiEvent::Notice("模型、SSL 与 MCP 配置已保存。".into()));
                    }
                    Err(err) => {
                        let _ = tx.send(AgentUiEvent::Error(format!("保存配置失败：{err}")));
                    }
                }
                ctx.request_repaint();
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = ctx;
    }
}

fn capture_canvas_context(app: &PhotocraftApp) -> CanvasContext {
    let Some(active) = app.session.active() else {
        return CanvasContext::default();
    };
    let selected_layer = active
        .active_layer
        .and_then(|id| active.doc.layer(id))
        .map(|layer| layer.name.clone());
    let selection_bounds = active.doc.selection.as_ref().map(|s| {
        let r = s.content_bounds();
        [r.x0, r.y0, r.width() as i32, r.height() as i32]
    });
    CanvasContext {
        document_path: active.path.clone(),
        document_name: Some(active.doc.name.clone()),
        selected_layer,
        has_selection: active.doc.selection.is_some(),
        selection_bounds,
    }
}

/// 在主编辑器框架内渲染右侧可伸缩的原生「AI 助手」面板。
pub fn show(app: &mut PhotocraftApp, ui: &mut egui::Ui) {
    if !app.agent_panel.open {
        return;
    }
    let ctx = ui.ctx().clone();
    let canvas_ctx = capture_canvas_context(app);
    let t = Tokens::get(&ctx);

    app.agent_panel.ensure_connected(&ctx);
    app.agent_panel.poll_events();

    egui::Panel::right("pyixia_agent_panel")
        .resizable(true)
        .default_size(350.0)
        .size_range(290.0..=540.0)
        .frame(egui::Frame::NONE.fill(t.card).inner_margin(egui::Margin::same(10)))
        .show(ui, |ui| {
            let state = &mut app.agent_panel;
            // 顶部标题栏
            ui.horizontal(|ui| {
                ui.label(RichText::new("P一下 AI 助手").font(theme::medium(14.0)).color(t.text));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("×").on_hover_text("收起 AI 助手 (⌘⇧A)").clicked() {
                        state.open = false;
                    }
                    let toggle_label = if state.show_settings { "对话" } else { "设置/MCP" };
                    if ui.small_button(toggle_label).clicked() {
                        state.show_settings = !state.show_settings;
                        if state.show_settings {
                            state.initialized = false;
                            state.ensure_connected(&ctx);
                            state.fetch_diagnostics(ctx.clone());
                        }
                    }
                    if ui.add_enabled(!state.busy, egui::Button::new("撤销").small()).on_hover_text("原子撤销最近一轮 AI 修改").clicked() {
                        state.trigger_undo(ctx.clone());
                    }
                    if ui.add_enabled(!state.busy, egui::Button::new("新对话").small()).on_hover_text("清空当前对话并开启新会话").clicked() {
                        state.start_new_session(ctx.clone());
                    }
                });
            });

            // 引擎模式与画布上下文条
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 2.0);
                let mode_color = if state.engine_mode.contains("Bridge") {
                    Color32::from_rgb(80, 195, 105)
                } else {
                    t.accent
                };
                ui.label(RichText::new(&state.engine_mode).size(11.0).color(mode_color));
                let doc = canvas_ctx.document_name.as_deref().unwrap_or("未打开文档");
                ui.label(RichText::new(format!("· {doc}")).size(11.0).color(t.text_dim));
                if let Some(layer) = &canvas_ctx.selected_layer {
                    ui.label(RichText::new(format!("· 图层:{layer}")).size(11.0).color(t.text_dim));
                }
                if let Some([x, y, w, h]) = canvas_ctx.selection_bounds {
                    ui.label(RichText::new(format!("· 选区 {w}×{h} @({x},{y})")).size(11.0).color(Color32::from_rgb(235, 175, 65)));
                } else if canvas_ctx.has_selection {
                    ui.label(RichText::new("· 已有选区").size(11.0).color(Color32::from_rgb(235, 175, 65)));
                }
            });
            ui.separator();

            if state.show_settings {
                show_settings_view(state, ui, &ctx, &t);
                return;
            }

            // 快捷设计意图
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
                let retouch_prompt = if canvas_ctx.has_selection {
                    "请直接复用当前画布选区，用独立修复层移除选区内杂物"
                } else {
                    "请先分析当前画面并定位杂物，再用独立修复层移除"
                };
                for (label, prompt) in [
                    ("查字体/断链", "请检查当前文档的缺失字体和链接素材状态"),
                    ("选区去杂物", retouch_prompt),
                    ("批量出图", "请按默认渠道尺寸批量导出当前文档，并核验尺寸和 sRGB"),
                ] {
                    if ui.add_enabled(!state.busy, egui::Button::new(RichText::new(label).size(11.5))).clicked() {
                        state.send_prompt(prompt.to_string(), canvas_ctx.clone(), ctx.clone());
                    }
                }
            });
            ui.add_space(4.0);

            // 消息滚动区
            let footer_h = if state.show_ref_input { 148.0 } else { 122.0 };
            let scroll_h = (ui.available_height() - footer_h).max(120.0);
            let mut pending_approval: Option<(String, bool)> = None;
            let mut pending_variant: Option<(Vec<String>, String)> = None;

            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .max_height(scroll_h)
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 7.0;
                    for item in &mut state.items {
                        match item {
                            ChatItem::User(text) => {
                                bubble(ui, t.chrome, t.separator, |ui| {
                                    ui.label(RichText::new("你").size(11.0).color(t.accent));
                                    ui.label(RichText::new(text.as_str()).size(12.5).color(t.text));
                                });
                            }
                            ChatItem::Assistant(text) => {
                                bubble(ui, t.canvas, t.separator, |ui| {
                                    ui.label(RichText::new("P一下 助手").size(11.0).color(t.text_dim));
                                    if text.is_empty() {
                                        ui.label(RichText::new("思考与分析中…").size(12.5).color(t.text_dim));
                                    } else {
                                        render_markdown(ui, text.as_str(), &t);
                                    }
                                });
                            }
                            ChatItem::ToolStep { tool, label, detail, ok, expanded, variants, active_variant } => {
                                let (prefix, col) = match ok {
                                    None => ("⏳", t.accent),
                                    Some(true) => ("✓", Color32::from_rgb(80, 195, 105)),
                                    Some(false) => ("✗", Color32::from_rgb(240, 95, 85)),
                                };
                                egui::Frame::NONE
                                    .fill(t.dock)
                                    .stroke(Stroke::new(1.0, t.separator))
                                    .corner_radius(CornerRadius::same(6))
                                    .inner_margin(egui::Margin::symmetric(8, 5))
                                    .show(ui, |ui| {
                                        ui.set_width(ui.available_width());
                                        ui.horizontal(|ui| {
                                            ui.label(RichText::new(format!("{prefix} {label}")).size(11.5).color(col));
                                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                                let arrow = if *expanded { "收起 ▾" } else { "详情 ▸" };
                                                if ui.small_button(RichText::new(arrow).size(10.5)).clicked() {
                                                    *expanded = !*expanded;
                                                }
                                            });
                                        });
                                        if variants.len() > 1 {
                                            ui.horizontal_wrapped(|ui| {
                                                ui.label(RichText::new("候选版本:").size(10.5).color(t.text_dim));
                                                for (idx, vname) in variants.iter().enumerate() {
                                                    let is_cur = active_variant.as_deref() == Some(vname.as_str());
                                                    let btn_text = format!("版本{}", idx + 1);
                                                    let btn = if is_cur {
                                                        egui::Button::new(RichText::new(btn_text).size(10.5).color(Color32::from_rgb(12, 16, 22))).fill(t.accent)
                                                    } else {
                                                        egui::Button::new(RichText::new(btn_text).size(10.5))
                                                    };
                                                    if ui.add(btn).clicked() {
                                                        *active_variant = Some(vname.clone());
                                                        pending_variant = Some((variants.clone(), vname.clone()));
                                                    }
                                                }
                                            });
                                        }
                                        if *expanded && !detail.is_empty() {
                                            ui.add_space(3.0);
                                            ui.label(
                                                RichText::new(format!("[{tool}] {}", truncate_chars(detail, 360)))
                                                    .font(FontId::monospace(10.5))
                                                    .color(t.text_dim),
                                            );
                                        }
                                    });
                            }
                            ChatItem::Approval { approval_id, reason, resolved } => {
                                bubble(ui, Color32::from_rgb(50, 38, 20), Color32::from_rgb(210, 153, 34), |ui| {
                                    ui.label(RichText::new(format!("⚠ 需要确认：{reason}")).size(12.0).color(Color32::from_rgb(245, 200, 95)));
                                    match *resolved {
                                        None => {
                                            ui.horizontal(|ui| {
                                                if ui.button("确认执行").clicked() {
                                                    *resolved = Some(true);
                                                    pending_approval = Some((approval_id.clone(), true));
                                                }
                                                if ui.button("取消").clicked() {
                                                    *resolved = Some(false);
                                                    pending_approval = Some((approval_id.clone(), false));
                                                }
                                            });
                                        }
                                        Some(true) => {
                                            ui.label(RichText::new("已批准执行").size(11.0).color(Color32::from_rgb(80, 195, 105)));
                                        }
                                        Some(false) => {
                                            ui.label(RichText::new("已取消").size(11.0).color(t.text_dim));
                                        }
                                    }
                                });
                            }
                            ChatItem::Notice(msg) => {
                                ui.label(RichText::new(msg.as_str()).size(11.5).color(Color32::from_rgb(80, 195, 105)));
                            }
                            ChatItem::Error(err) => {
                                ui.label(RichText::new(format!("错误：{err}")).size(11.5).color(Color32::from_rgb(240, 95, 85)));
                            }
                        }
                    }
                });

            if let Some((aid, approved)) = pending_approval {
                state.send_approval(aid, approved, ctx.clone());
            }
            if let Some((vars, active)) = pending_variant {
                state.switch_variant(vars, active, canvas_ctx.document_path.clone(), ctx.clone());
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!(
                        "输入 {}（缓存 {:.0}%）· 输出 {} · ¥{:.4}",
                        state.usage.prompt_tokens,
                        state.usage.cache_hit_rate * 100.0,
                        state.usage.completion_tokens,
                        state.usage.estimated_cost_cny
                    ))
                    .size(10.5)
                    .color(t.text_dim),
                );
            });

            if state.show_ref_input {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("参考图:").size(11.0).color(t.text_dim));
                    ui.add(
                        egui::TextEdit::singleline(&mut state.reference_image_path)
                            .desired_width(ui.available_width() - 36.0)
                            .hint_text("粘贴参考图路径（用于生图/风格约束）"),
                    );
                    if ui.small_button("×").clicked() {
                        state.reference_image_path.clear();
                        state.show_ref_input = false;
                    }
                });
            }

            ui.add_space(3.0);
            let resp = ui.add(
                egui::TextEdit::multiline(&mut state.input)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    .hint_text("输入设计需求，例如：把标题改成「周末上新」并提亮主体…（⌘/Ctrl+Enter 发送）"),
            );
            let shortcut_send = resp.has_focus() && ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Enter));
            ui.horizontal(|ui| {
                // 极速 / 深度模式一键切换
                let is_deep = state.planner_mode == "deep";
                let mode_btn_label = if is_deep { "深度思考" } else { "极速低价" };
                if ui
                    .add_enabled(!state.busy, egui::Button::new(RichText::new(mode_btn_label).size(11.0)))
                    .on_hover_text("切换主脑模型：极速低价（deepseek-chat） / 深度思考（deepseek-reasoner）")
                    .clicked()
                {
                    let next = if is_deep { "fast" } else { "deep" };
                    state.toggle_planner_mode(next, ctx.clone());
                }
                if ui
                    .small_button(if state.reference_image_path.is_empty() { "+参考图" } else { "参考图✓" })
                    .on_hover_text("附带风格或构图参考图路径")
                    .clicked()
                {
                    state.show_ref_input = !state.show_ref_input;
                }
                if !state.planner_has_key {
                    ui.label(RichText::new("未填 Key").size(10.5).color(Color32::from_rgb(235, 175, 65)));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if state.busy {
                        let enabled = state.turn_id.is_some() && state.task_state != "stopping";
                        let stop = if state.task_state == "stopping" { "停止中…" } else { "停止" };
                        let stop_btn = egui::Button::new(RichText::new(stop).color(Color32::WHITE))
                            .fill(Color32::from_rgb(190, 58, 52));
                        if ui.add_enabled(enabled, stop_btn).clicked() {
                            state.control_turn("cancel", ctx.clone());
                        }
                        let (label, action) = match state.task_state.as_str() {
                            "paused" => ("继续", "resume"),
                            "pausing" => ("暂停中…", "pause"),
                            _ => ("暂停", "pause"),
                        };
                        if ui.add_enabled(enabled && state.task_state != "pausing", egui::Button::new(label)).clicked() {
                            state.control_turn(action, ctx.clone());
                        }
                    } else {
                        if state.resume_id.is_some() && ui.button("继续任务").clicked() {
                            state.send_prompt("继续任务".into(), canvas_ctx.clone(), ctx.clone());
                        }
                        let btn = ui.add_enabled(!state.input.trim().is_empty(), egui::Button::new("发送"));
                        if btn.clicked() || (shortcut_send && !state.input.trim().is_empty()) {
                            let text = std::mem::take(&mut state.input);
                            state.send_prompt(text, canvas_ctx.clone(), ctx.clone());
                        }
                    }
                });
            });
        });
}

fn show_settings_view(state: &mut AgentPanelState, ui: &mut egui::Ui, ctx: &egui::Context, t: &Tokens) {
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        ui.spacing_mut().item_spacing.y = 6.0;
        ui.label(RichText::new("低成本开源模型设置").font(theme::medium(13.0)).color(t.text));
        egui::ComboBox::from_id_salt("pyixia_agent_preset")
            .selected_text(
                PRESET_OPTIONS
                    .iter()
                    .find(|(k, _)| *k == state.preset)
                    .map_or(state.preset.as_str(), |(_, label)| *label),
            )
            .width(ui.available_width())
            .show_ui(ui, |ui| {
                for (id, label) in PRESET_OPTIONS {
                    if ui.selectable_value(&mut state.preset, (*id).to_string(), *label).changed() {
                        apply_preset_defaults(state, id);
                    }
                }
            });

        ui.label(RichText::new("主脑 API Base URL").size(11.5).color(t.text_dim));
        ui.text_edit_singleline(&mut state.planner_base_url);
        ui.label(RichText::new("主脑模型（deepseek-chat / deepseek-reasoner）").size(11.5).color(t.text_dim));
        ui.text_edit_singleline(&mut state.planner_model);
        let key_hint = if state.planner_has_key { "已配置（留空保持不变）" } else { "输入 DeepSeek 或开源平台 API Key" };
        ui.label(RichText::new("主脑 API Key").size(11.5).color(t.text_dim));
        ui.add(egui::TextEdit::singleline(&mut state.planner_key_input).password(true).hint_text(key_hint));

        ui.separator();
        ui.label(RichText::new("视觉模型（VLM，按需看图/定位，如 Qwen-VL）").size(11.5).color(t.text_dim));
        ui.text_edit_singleline(&mut state.vision_base_url);
        ui.text_edit_singleline(&mut state.vision_model);
        let vkey_hint = if state.vision_has_key { "已配置（留空保持不变）" } else { "同供应商可留空自动复用" };
        ui.add(egui::TextEdit::singleline(&mut state.vision_key_input).password(true).hint_text(vkey_hint));

        ui.separator();
        ui.label(RichText::new("生图/重绘模型（可选，如硅基流动 FLUX.1-schnell）").size(11.5).color(t.text_dim));
        ui.text_edit_singleline(&mut state.image_base_url);
        ui.text_edit_singleline(&mut state.image_model);
        let ikey_hint = if state.image_has_key { "已配置（留空保持不变）" } else { "同供应商可留空自动复用" };
        ui.add(egui::TextEdit::singleline(&mut state.image_key_input).password(true).hint_text(ikey_hint));

        ui.separator();
        ui.checkbox(&mut state.compact_tool_schemas, "精简工具 Schema（大幅省 Token，推荐开启）");
        ui.checkbox(&mut state.allow_external_mcp, "允许外部智能体通过 MCP 连接本窗口");
        ui.checkbox(&mut state.ssl_verify, "校验 HTTPS 证书（仅本机自签名代理冲突时关闭）");
        ui.label(RichText::new("自定义代理根证书 PEM 路径（可选）").size(11.0).color(t.text_dim));
        ui.add(egui::TextEdit::singleline(&mut state.ca_bundle).hint_text("例如 ~/proxy-ca.pem，留空自动读 macOS 钥匙串"));

        ui.horizontal(|ui| {
            if ui.button("保存全部配置").clicked() {
                state.save_settings(ctx.clone());
            }
            if ui.button("刷新连接").clicked() {
                state.initialized = false;
                state.ensure_connected(ctx);
            }
        });

        ui.separator();
        ui.label(RichText::new("品牌规范记忆（Brand Kit）").font(theme::medium(13.0)).color(t.text));
        ui.add(egui::TextEdit::singleline(&mut state.brand_name).hint_text("品牌名称，如：山野咖啡"));
        ui.add(egui::TextEdit::singleline(&mut state.brand_font).hint_text("主字体，如：Noto Sans CJK SC"));
        ui.add(egui::TextEdit::singleline(&mut state.brand_colors).hint_text("品牌主色，逗号分隔：#2C3E2D, #D99B52"));
        ui.add(egui::TextEdit::singleline(&mut state.brand_tone).hint_text("视觉调性，如：极简暖调自然风"));
        if ui.button("保存并启用 Brand Kit").clicked() {
            state.save_brand_kit(ctx.clone());
        }

        ui.separator();
        ui.label(RichText::new("外部智能体 MCP 接入配置").font(theme::medium(13.0)).color(t.text));
        if ui.button("复制 MCP 配置 JSON").clicked() && !state.mcp_snippet.is_empty() {
            ctx.copy_text(state.mcp_snippet.clone());
            state.items.push(ChatItem::Notice("已复制 MCP 配置 JSON 到剪贴板。".into()));
        }
        if !state.mcp_snippet.is_empty() {
            let mut preview = state.mcp_snippet.clone();
            ui.add(
                egui::TextEdit::multiline(&mut preview)
                    .font(egui::TextStyle::Monospace)
                    .desired_rows(5)
                    .desired_width(f32::INFINITY)
                    .interactive(false),
            );
        }

        ui.separator();
        ui.label(RichText::new("诊断日志（Agent/daemon.log）").font(theme::medium(13.0)).color(t.text));
        ui.horizontal(|ui| {
            if ui.button("刷新诊断").clicked() {
                state.fetch_diagnostics(ctx.clone());
            }
            if ui.button("复制诊断日志").clicked() && !state.diagnostics_text.is_empty() {
                ctx.copy_text(state.diagnostics_text.clone());
                state.items.push(ChatItem::Notice("已复制诊断日志到剪贴板。".into()));
            }
        });
        if !state.diagnostics_text.is_empty() {
            let mut diag = state.diagnostics_text.clone();
            ui.add(
                egui::TextEdit::multiline(&mut diag)
                    .font(egui::TextStyle::Monospace)
                    .desired_rows(6)
                    .desired_width(f32::INFINITY)
                    .interactive(false),
            );
        }
    });
}

fn friendly_tool_label(tool: &str, done: bool, ok: Option<bool>) -> String {
    let base = match tool {
        "engine_status" => "检查引擎连接状态",
        "doc_summary" => "读取画布图层结构",
        "render_preview" => "渲染画布预览图",
        "canvas_observe" => "视觉模型看图分析",
        "command_search" => "检索 PhotoCraft 引擎命令",
        "list_presets" => "列出动作与出图预设",
        "check_fonts" => "检查缺失字体",
        "check_links" => "检查链接素材状态",
        "edit_text_layer" => "修改可编辑文字图层",
        "adjust_layer_color" => "非破坏调色",
        "replace_smart_object" => "替换智能对象内容",
        "set_layer_props" => "调整图层属性与变换",
        "apply_preset_action" => "执行动作预设",
        "retouch_region" => "内容识别去杂物",
        "command_batch" => "批量执行引擎命令",
        "batch_export" => "批量交付导出成品",
        "template_batch" => "批量套版生成",
        "package_links" => "打包设计稿与外部链接",
        "place_generated_layer" => "置入 AI 生成素材层",
        "generative_fill" => "生成式填充",
        "generative_expand" => "生成式扩图",
        "semantic_matte" => "语义抠图与蒙版细化",
        "upscale_document" => "超分辨率放大",
        "smart_relight_and_grade" => "智能光色调色",
        "manage_brand_kit" => "更新品牌规范记忆",
        "snapshot_undo" => "快照回退撤销",
        other => other,
    };
    if !done {
        format!("正在{base}…")
    } else if ok == Some(false) {
        format!("{base}失败")
    } else {
        base.to_string()
    }
}

/// 零依赖轻量 Markdown 渲染：支持 ### 标题、列表、代码块、**加粗** 与 `行内代码`。
fn render_markdown(ui: &mut egui::Ui, text: &str, t: &Tokens) {
    let mut in_code_block = false;
    let mut code_buf = String::new();
    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            if in_code_block {
                egui::Frame::NONE
                    .fill(t.dock)
                    .stroke(Stroke::new(1.0, t.separator))
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(code_buf.trim_end()).font(FontId::monospace(11.0)).color(t.text));
                    });
                code_buf.clear();
                in_code_block = false;
            } else {
                in_code_block = true;
            }
            continue;
        }
        if in_code_block {
            code_buf.push_str(raw_line);
            code_buf.push('\n');
            continue;
        }
        if trimmed.is_empty() {
            ui.add_space(3.0);
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("### ").or_else(|| trimmed.strip_prefix("## ")).or_else(|| trimmed.strip_prefix("# ")) {
            ui.label(RichText::new(h).font(theme::medium(13.0)).color(t.text));
            continue;
        }
        let line_text = if let Some(rest) = trimmed.strip_prefix("- ").or_else(|| trimmed.strip_prefix("* ")) {
            format!("• {rest}")
        } else {
            raw_line.to_string()
        };
        let job = build_inline_markdown_job(&line_text, t);
        ui.label(job);
    }
    if in_code_block && !code_buf.is_empty() {
        ui.label(RichText::new(code_buf.trim_end()).font(FontId::monospace(11.0)).color(t.text));
    }
}

fn build_inline_markdown_job(line: &str, t: &Tokens) -> LayoutJob {
    let mut job = LayoutJob::default();
    let normal = TextFormat::simple(FontId::proportional(12.5), t.text);
    let bold = TextFormat::simple(theme::medium(12.5), t.text);
    let mut code = TextFormat::simple(FontId::monospace(11.5), t.accent);
    code.background = t.dock;

    let chars: Vec<char> = line.chars().collect();
    let len = chars.len();
    let mut i = 0;
    let mut seg = String::new();
    let flush = |job: &mut LayoutJob, buf: &mut String, fmt: &TextFormat| {
        if !buf.is_empty() {
            job.append(buf, 0.0, fmt.clone());
            buf.clear();
        }
    };

    while i < len {
        if i + 1 < len && chars[i] == '*' && chars[i + 1] == '*' {
            if let Some(end) = find_double_star(&chars, i + 2) {
                flush(&mut job, &mut seg, &normal);
                let inner: String = chars[i + 2..end].iter().collect();
                job.append(&inner, 0.0, bold.clone());
                i = end + 2;
                continue;
            }
        }
        if chars[i] == '`' {
            if let Some(end) = find_char(&chars, i + 1, '`') {
                flush(&mut job, &mut seg, &normal);
                let inner: String = chars[i + 1..end].iter().collect();
                job.append(&format!(" {inner} "), 0.0, code.clone());
                i = end + 1;
                continue;
            }
        }
        seg.push(chars[i]);
        i += 1;
    }
    flush(&mut job, &mut seg, &normal);
    job
}

fn find_double_star(chars: &[char], from: usize) -> Option<usize> {
    let mut idx = from;
    while idx + 1 < chars.len() {
        if chars[idx] == '*' && chars[idx + 1] == '*' {
            return Some(idx);
        }
        idx += 1;
    }
    None
}

fn find_char(chars: &[char], from: usize, needle: char) -> Option<usize> {
    (from..chars.len()).find(|&idx| chars[idx] == needle)
}

fn parse_config_snapshot(cfg: &Value) -> ConfigSnapshot {
    ConfigSnapshot {
        preset: cfg.get("provider_preset").and_then(Value::as_str).unwrap_or("deepseek").to_string(),
        planner_mode: cfg.get("planner_mode").and_then(Value::as_str).unwrap_or("fast").to_string(),
        planner_model: cfg.pointer("/planner/model").and_then(Value::as_str).unwrap_or("deepseek-chat").to_string(),
        planner_base_url: cfg.pointer("/planner/base_url").and_then(Value::as_str).unwrap_or("").to_string(),
        planner_has_key: cfg.pointer("/planner/has_api_key").and_then(Value::as_bool).unwrap_or(false),
        vision_model: cfg.pointer("/vision/model").and_then(Value::as_str).unwrap_or("").to_string(),
        vision_base_url: cfg.pointer("/vision/base_url").and_then(Value::as_str).unwrap_or("").to_string(),
        vision_has_key: cfg.pointer("/vision/has_api_key").and_then(Value::as_bool).unwrap_or(false),
        image_model: cfg.pointer("/image_gen/model").and_then(Value::as_str).unwrap_or("").to_string(),
        image_base_url: cfg.pointer("/image_gen/base_url").and_then(Value::as_str).unwrap_or("").to_string(),
        image_has_key: cfg.pointer("/image_gen/has_api_key").and_then(Value::as_bool).unwrap_or(false),
        allow_external_mcp: cfg.get("allow_external_mcp").and_then(Value::as_bool).unwrap_or(true),
        compact_tool_schemas: cfg.get("compact_tool_schemas").and_then(Value::as_bool).unwrap_or(true),
        ssl_verify: cfg.get("ssl_verify").and_then(Value::as_bool).unwrap_or(true),
        ca_bundle: cfg.get("ca_bundle").and_then(Value::as_str).unwrap_or("").to_string(),
    }
}

fn parse_usage_summary(v: Option<&Value>) -> UsageSummary {
    let Some(data) = v else {
        return UsageSummary::default();
    };
    UsageSummary {
        prompt_tokens: data.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
        cache_hit_rate: data.get("cache_hit_rate").and_then(Value::as_f64).unwrap_or(0.0),
        completion_tokens: data.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0),
        estimated_cost_cny: data.get("estimated_cost_cny").and_then(Value::as_f64).unwrap_or(0.0),
    }
}

fn parse_persisted_ui_items(latest: &Value) -> Vec<ChatItem> {
    let Some(arr) = latest.get("ui_items").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for entry in arr {
        match entry.get("kind").and_then(Value::as_str) {
            Some("user") => {
                if let Some(t) = entry.get("text").and_then(Value::as_str) {
                    items.push(ChatItem::User(t.to_string()));
                }
            }
            Some("assistant") => {
                if let Some(t) = entry.get("text").and_then(Value::as_str) {
                    items.push(ChatItem::Assistant(t.to_string()));
                }
            }
            Some("tool") => {
                let tool = entry.get("tool").and_then(Value::as_str).unwrap_or("tool").to_string();
                if entry["cancelled"] == true {
                    items.push(ChatItem::Notice(format!("已取消 · {}", friendly_tool_label(&tool, false, None))));
                    continue;
                }
                let ok = entry.get("ok").and_then(Value::as_bool).unwrap_or(true);
                let detail = entry.get("detail").and_then(Value::as_str).unwrap_or("").to_string();
                let variants: Vec<String> = entry
                    .get("variants")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
                    .unwrap_or_default();
                let active_variant = variants.first().cloned();
                let label = friendly_tool_label(&tool, true, Some(ok));
                items.push(ChatItem::ToolStep {
                    tool,
                    label,
                    detail,
                    ok: Some(ok),
                    expanded: false,
                    variants,
                    active_variant,
                });
            }
            _ => {}
        }
    }
    items
}

#[cfg(not(target_arch = "wasm32"))]
fn emit_brand_kit_loaded(bk: &Value, tx: &Sender<AgentUiEvent>) {
    let active = bk.get("active_profile").and_then(Value::as_str).unwrap_or("");
    if active.is_empty() {
        return;
    }
    let Some(profile) = bk.pointer(&format!("/profiles/{active}")) else {
        return;
    };
    let font = profile.get("primary_font").and_then(Value::as_str).unwrap_or("").to_string();
    let tone = profile.get("tone").and_then(Value::as_str).unwrap_or("").to_string();
    let colors = profile
        .get("colors")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", "))
        .unwrap_or_default();
    let _ = tx.send(AgentUiEvent::BrandKitLoaded {
        name: active.to_string(),
        font,
        colors,
        tone,
    });
}

fn apply_preset_defaults(state: &mut AgentPanelState, preset: &str) {
    match preset {
        "deepseek" => {
            state.planner_base_url = "https://api.deepseek.com/v1".into();
            state.planner_model = "deepseek-chat".into();
            state.vision_base_url = "https://api.siliconflow.cn/v1".into();
            state.vision_model = "Qwen/Qwen2.5-VL-72B-Instruct".into();
            state.image_base_url = "https://api.siliconflow.cn/v1".into();
            state.image_model = "black-forest-labs/FLUX.1-schnell".into();
        }
        "siliconflow" => {
            state.planner_base_url = "https://api.siliconflow.cn/v1".into();
            state.planner_model = "deepseek-ai/DeepSeek-V3".into();
            state.vision_base_url = "https://api.siliconflow.cn/v1".into();
            state.vision_model = "Qwen/Qwen2.5-VL-72B-Instruct".into();
            state.image_base_url = "https://api.siliconflow.cn/v1".into();
            state.image_model = "black-forest-labs/FLUX.1-schnell".into();
        }
        "dashscope" => {
            state.planner_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1".into();
            state.planner_model = "deepseek-v3".into();
            state.vision_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1".into();
            state.vision_model = "qwen-vl-plus".into();
        }
        "openrouter" => {
            state.planner_base_url = "https://openrouter.ai/api/v1".into();
            state.planner_model = "deepseek/deepseek-chat-v3-0324".into();
            state.vision_base_url = "https://openrouter.ai/api/v1".into();
            state.vision_model = "qwen/qwen2.5-vl-72b-instruct".into();
        }
        "ollama" => {
            state.planner_base_url = "http://127.0.0.1:11434/v1".into();
            state.planner_model = "qwen2.5:14b".into();
            state.vision_base_url = "http://127.0.0.1:11434/v1".into();
            state.vision_model = "qwen2.5vl:7b".into();
        }
        _ => {}
    }
}

fn bubble(ui: &mut egui::Ui, fill: Color32, stroke: Color32, body: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::NONE
        .fill(fill)
        .stroke(Stroke::new(1.0, stroke))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(egui::Margin::same(8))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            body(ui);
        });
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (idx, ch) in text.chars().enumerate() {
        if idx >= max_chars {
            out.push('…');
            break;
        }
        out.push(ch);
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn agent_config_path() -> Option<PathBuf> {
    if let Ok(override_path) = std::env::var("PYIXIA_AGENT_CONFIG")
        && !override_path.trim().is_empty()
    {
        return Some(PathBuf::from(override_path));
    }
    if let Ok(home_override) = std::env::var("LAYERLIGHT_HOME")
        && !home_override.trim().is_empty()
    {
        return Some(PathBuf::from(home_override).join("Agent").join("config.json"));
    }
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    if cfg!(target_os = "macos") {
        Some(home.join("Library").join("Application Support").join("Layerlight Workbench").join("Agent").join("config.json"))
    } else {
        Some(home.join(".local").join("share").join("layerlight-workbench").join("Agent").join("config.json"))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn read_local_credentials() -> Option<(String, u16, String)> {
    let path = agent_config_path()?;
    let text = std::fs::read_to_string(path).ok()?;
    let v = serde_json::from_str::<Value>(&text).ok()?;
    let host = v
        .get("daemon_host")
        .and_then(Value::as_str)
        .filter(|h| matches!(*h, "127.0.0.1" | "localhost" | "::1"))
        .unwrap_or("127.0.0.1")
        .to_string();
    let port = v
        .get("daemon_port")
        .and_then(Value::as_u64)
        .and_then(|p| u16::try_from(p).ok())
        .filter(|p| *p > 0)
        .unwrap_or(18421);
    let token = v.get("daemon_token").and_then(Value::as_str)?.to_string();
    if token.is_empty() {
        return None;
    }
    Some((host, port, token))
}

#[cfg(not(target_arch = "wasm32"))]
fn http_json(host: &str, port: u16, method: &str, path: &str, token: &str, body: Option<&Value>) -> Result<Value, String> {
    let mut stream = TcpStream::connect((host, port)).map_err(|e| format!("无法连接本机 AI 服务 ({host}:{port}): {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let payload = match body {
        Some(v) => serde_json::to_vec(v).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    if !payload.is_empty() {
        stream.write_all(&payload).map_err(|e| e.to_string())?;
    }
    stream.flush().map_err(|e| e.to_string())?;

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&raw);
    let Some((head, body_str)) = text.split_once("\r\n\r\n") else {
        return Err("服务端响应格式无效".into());
    };
    let status_code = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(500);
    if status_code >= 400 {
        return Err(format!("HTTP {status_code}: {}", truncate_chars(body_str.trim(), 200)));
    }
    serde_json::from_str::<Value>(body_str).map_err(|e| format!("解析 JSON 失败：{e}"))
}

#[cfg(not(target_arch = "wasm32"))]
fn stream_chat_sse(
    host: &str,
    port: u16,
    token: &str,
    payload: &Value,
    tx: &Sender<AgentUiEvent>,
    ctx: &egui::Context,
) -> Result<(), String> {
    let mut stream = TcpStream::connect((host, port)).map_err(|e| format!("无法连接本机 AI 服务 ({host}:{port}): {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(180)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));

    let body = serde_json::to_vec(payload).map_err(|e| e.to_string())?;
    let req = format!(
        "POST /api/chat HTTP/1.1\r\nHost: {host}:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    stream.write_all(&body).map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader.read_line(&mut status_line).map_err(|e| e.to_string())?;
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|c| c.parse::<u16>().ok())
        .unwrap_or(500);
    loop {
        let mut hdr = String::new();
        let n = reader.read_line(&mut hdr).map_err(|e| e.to_string())?;
        if n == 0 || hdr == "\r\n" || hdr == "\n" {
            break;
        }
    }
    if status_code >= 400 {
        let mut err_body = String::new();
        let _ = reader.read_to_string(&mut err_body);
        return Err(format!("HTTP {status_code}: {}", truncate_chars(err_body.trim(), 200)));
    }

    let mut event_name = String::new();
    let mut data_buf = String::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("服务连接提前中断，请检查原稿及任务状态。".into());
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            if !data_buf.is_empty() {
                dispatch_sse_event(&event_name, &data_buf, tx);
                ctx.request_repaint();
                if event_name == "done" || event_name == "error" { return Ok(()); }
            }
            event_name.clear();
            data_buf.clear();
            continue;
        }
        if let Some(ev) = trimmed.strip_prefix("event:") {
            event_name = ev.trim().to_string();
        } else if let Some(d) = trimmed.strip_prefix("data:") {
            if !data_buf.is_empty() {
                data_buf.push('\n');
            }
            data_buf.push_str(d.trim());
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn dispatch_sse_event(event: &str, data_str: &str, tx: &Sender<AgentUiEvent>) {
    let Ok(data) = serde_json::from_str::<Value>(data_str) else {
        return;
    };
    match event {
        "session" => {
            if let Some(sid) = data.get("session_id").and_then(Value::as_str) {
                if let Some(tid) = data["turn_id"].as_str() {
                    let _ = tx.send(AgentUiEvent::Started(sid.into(), tid.into()));
                } else {
                    let _ = tx.send(AgentUiEvent::Session(sid.into()));
                }
            }
        }
        "task_state" => {
            if let (Some(tid), Some(status)) = (data["turn_id"].as_str(), data["state"].as_str()) {
                let _ = tx.send(AgentUiEvent::TaskState(tid.into(), status.into()));
            }
        }
        "delta" => {
            if data.get("kind").and_then(Value::as_str) == Some("content")
                && let Some(text) = data.get("text").and_then(Value::as_str)
            {
                let _ = tx.send(AgentUiEvent::DeltaContent(text.to_string()));
            }
        }
        "tool_call" => {
            let tool = data.get("tool").and_then(Value::as_str).unwrap_or("tool").to_string();
            let detail = data.get("arguments").map(Value::to_string).unwrap_or_default();
            let _ = tx.send(AgentUiEvent::ToolCall { tool, detail });
        }
        "tool_result" => {
            let tool = data.get("tool").and_then(Value::as_str).unwrap_or("tool").to_string();
            let ok = data.get("ok").and_then(Value::as_bool).unwrap_or(false);
            if data["result"]["cancelled"] == true {
                let _ = tx.send(AgentUiEvent::ToolCancelled(tool));
                return;
            }
            let res_val = data.get("result");
            let detail = res_val.map(Value::to_string).unwrap_or_default();
            let variants: Vec<String> = res_val
                .and_then(|v| v.get("variants_created"))
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect())
                .unwrap_or_default();
            let _ = tx.send(AgentUiEvent::ToolResult { tool, ok, detail, variants });
        }
        "approval_required" => {
            let approval_id = data.get("approval_id").and_then(Value::as_str).unwrap_or("").to_string();
            let reason = data.get("reason").and_then(Value::as_str).unwrap_or("请确认高风险操作").to_string();
            let _ = tx.send(AgentUiEvent::ApprovalRequired { approval_id, reason });
        }
        "usage" => {
            let _ = tx.send(AgentUiEvent::Usage(parse_usage_summary(Some(&data))));
        }
        "done" => {
            let reply = data.get("reply").and_then(Value::as_str).unwrap_or("").to_string();
            let progress = &data["task_progress"];
            let resume = progress["task_id"].as_str().filter(|_| progress["can_resume"] == true).map(str::to_string);
            let _ = tx.send(AgentUiEvent::Done(reply, resume));
        }
        "error" => {
            let msg = data.get("message").and_then(Value::as_str).unwrap_or("未知错误").to_string();
            let _ = tx.send(AgentUiEvent::StreamError(msg));
        }
        _ => {}
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod turn_control_tests {
    use super::*;

    #[test]
    fn pause_and_cancel_close_only_the_active_turn() {
        let mut panel = AgentPanelState::default();
        panel.busy = true;
        panel.items.push(ChatItem::Assistant(String::new()));
        dispatch_sse_event("session", r#"{"session_id":"a","turn_id":"b"}"#, &panel.tx);
        dispatch_sse_event("tool_call", r#"{"tool":"semantic_matte"}"#, &panel.tx);
        dispatch_sse_event("approval_required", r#"{"approval_id":"x"}"#, &panel.tx);
        dispatch_sse_event("task_state", r#"{"turn_id":"b","state":"paused"}"#, &panel.tx);
        dispatch_sse_event("task_state", r#"{"turn_id":"old","state":"running"}"#, &panel.tx);
        panel.poll_events();
        assert!(panel.busy);
        assert_eq!(panel.task_state, "paused");
        assert_eq!(panel.session_id.as_deref(), Some("a"));
        dispatch_sse_event("tool_result", r#"{"tool":"semantic_matte","ok":false,"result":{"cancelled":true}}"#, &panel.tx);
        dispatch_sse_event("done", r#"{"reply":"已停止","task_progress":{"can_resume":true,"task_id":"t"}}"#, &panel.tx);
        panel.poll_events();
        assert!(!panel.busy && panel.turn_id.is_none());
        assert_eq!(panel.resume_id.as_deref(), Some("t"));
        assert!(panel.items.iter().any(|i| matches!(i, ChatItem::Approval { resolved: Some(false), .. })));
        assert!(!panel.items.iter().any(|i| matches!(i, ChatItem::ToolStep { .. })));
        assert!(!panel.items.iter().any(|i| matches!(i, ChatItem::Assistant(text) if text.is_empty())));
    }

    #[test]
    fn stream_failure_clears_busy_but_config_error_keeps_controls() {
        let mut panel = AgentPanelState::default();
        panel.busy = true;
        panel.items.push(ChatItem::Assistant(String::new()));
        panel.tx.send(AgentUiEvent::Error("配置读取失败".into())).unwrap();
        panel.poll_events();
        assert!(panel.busy);
        panel.tx.send(AgentUiEvent::StreamError("断开连接".into())).unwrap();
        panel.poll_events();
        assert!(!panel.busy);
        assert!(!panel.items.iter().any(|i| matches!(i, ChatItem::Assistant(text) if text.is_empty())));
    }
}
