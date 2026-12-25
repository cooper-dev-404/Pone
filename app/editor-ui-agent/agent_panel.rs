//! P一下 原生 egui「AI 助手」可停靠侧栏面板。
//!
//! 特点：
//! - 零新增 Cargo 依赖：基于 `std::net::TcpStream` 实现本机回环 HTTP/1.1 与 SSE 流式解析；
//! - 零阻塞渲染线程：所有网络与模型调用都在后台线程完成，通过 `mpsc` 通道增量推送到 egui；
//! - 实时感知画布上下文：自动读取当前文档名、路径、激活图层与选区状态；
//! - 完整工作流闭环：快捷设计指令、工具步骤流、高风险内联审批卡、一键撤销、低价开源模型配置与外部 MCP 一键复制。

use std::sync::mpsc::{self, Receiver, Sender};

use egui::{Color32, CornerRadius, RichText, Stroke, Vec2};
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
    ("siliconflow", "硅基流动（单 Key 含 DeepSeek + Qwen-VL）"),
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
}

#[derive(Debug, Clone)]
pub enum ChatItem {
    User(String),
    Assistant(String),
    ToolStep {
        tool: String,
        detail: String,
        ok: Option<bool>,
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
pub enum AgentUiEvent {
    Session(String),
    DeltaContent(String),
    ToolCall { tool: String, detail: String },
    ToolResult { tool: String, ok: bool, detail: String },
    ApprovalRequired { approval_id: String, reason: String },
    Usage(UsageSummary),
    Done(String),
    Notice(String),
    Error(String),
    ConfigLoaded {
        preset: String,
        planner_model: String,
        planner_base_url: String,
        planner_has_key: bool,
        vision_model: String,
        vision_base_url: String,
        vision_has_key: bool,
        allow_external_mcp: bool,
    },
    McpConfigLoaded(String),
    StatusLoaded { mode: String },
}

pub struct AgentPanelState {
    pub open: bool,
    pub show_settings: bool,
    pub daemon_host: String,
    pub daemon_port: u16,
    pub daemon_token: String,
    pub engine_mode: String,
    pub session_id: Option<String>,
    pub input: String,
    pub busy: bool,
    pub items: Vec<ChatItem>,
    pub usage: UsageSummary,
    pub preset: String,
    pub planner_base_url: String,
    pub planner_model: String,
    pub planner_key_input: String,
    pub planner_has_key: bool,
    pub vision_base_url: String,
    pub vision_model: String,
    pub vision_key_input: String,
    pub vision_has_key: bool,
    pub allow_external_mcp: bool,
    pub mcp_snippet: String,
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
            daemon_host: "127.0.0.1".into(),
            daemon_port: 18421,
            daemon_token: String::new(),
            engine_mode: "连接中…".into(),
            session_id: None,
            input: String::new(),
            busy: false,
            items: vec![ChatItem::Assistant(
                "你好，我是 P一下 AI 设计助手。可以直接让我改标题、调主体曲线、去杂物、查缺字体或批量出图，所有修改都会保留可编辑图层并支持一键撤销。".into(),
            )],
            usage: UsageSummary::default(),
            preset: "deepseek".into(),
            planner_base_url: "https://api.deepseek.com/v1".into(),
            planner_model: "deepseek-chat".into(),
            planner_key_input: String::new(),
            planner_has_key: false,
            vision_base_url: "https://api.siliconflow.cn/v1".into(),
            vision_model: "Qwen/Qwen2.5-VL-72B-Instruct".into(),
            vision_key_input: String::new(),
            vision_has_key: false,
            allow_external_mcp: true,
            mcp_snippet: String::new(),
            initialized: false,
            rx,
            tx,
        };
        state.reload_local_credentials();
        state
    }
}

impl AgentPanelState {
    /// 读取 `Agent/config.json` 中由守护进程持久化的端口与本机鉴权 Token。
    pub fn reload_local_credentials(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some((host, port, token)) = read_local_credentials() {
                self.daemon_host = host;
                self.daemon_port = port;
                self.daemon_token = token;
            }
        }
    }

    fn ensure_connected(&mut self, ctx: &egui::Context) {
        if self.initialized {
            return;
        }
        self.initialized = true;
        self.fetch_remote_state(ctx.clone());
    }

    fn fetch_remote_state(&self, ctx: egui::Context) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let fallback_host = self.daemon_host.clone();
            let fallback_port = self.daemon_port;
            let fallback_token = self.daemon_token.clone();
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
                    let _ = tx.send(AgentUiEvent::ConfigLoaded {
                        preset: cfg.get("provider_preset").and_then(Value::as_str).unwrap_or("deepseek").to_string(),
                        planner_model: cfg.pointer("/planner/model").and_then(Value::as_str).unwrap_or("deepseek-chat").to_string(),
                        planner_base_url: cfg.pointer("/planner/base_url").and_then(Value::as_str).unwrap_or("").to_string(),
                        planner_has_key: cfg.pointer("/planner/has_api_key").and_then(Value::as_bool).unwrap_or(false),
                        vision_model: cfg.pointer("/vision/model").and_then(Value::as_str).unwrap_or("").to_string(),
                        vision_base_url: cfg.pointer("/vision/base_url").and_then(Value::as_str).unwrap_or("").to_string(),
                        vision_has_key: cfg.pointer("/vision/has_api_key").and_then(Value::as_bool).unwrap_or(false),
                        allow_external_mcp: cfg.get("allow_external_mcp").and_then(Value::as_bool).unwrap_or(true),
                    });
                }
                if let Ok(mcp) = http_json(&host, port, "GET", "/api/mcp-config", &token, None)
                    && let Some(stdio) = mcp.get("stdio_config")
                    && let Ok(pretty) = serde_json::to_string_pretty(stdio)
                {
                    let _ = tx.send(AgentUiEvent::McpConfigLoaded(pretty));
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
                AgentUiEvent::Session(sid) => self.session_id = Some(sid),
                AgentUiEvent::DeltaContent(delta) => {
                    if let Some(ChatItem::Assistant(buf)) = self.items.last_mut() {
                        buf.push_str(&delta);
                    } else {
                        self.items.push(ChatItem::Assistant(delta));
                    }
                }
                AgentUiEvent::ToolCall { tool, detail } => {
                    self.items.push(ChatItem::ToolStep { tool, detail, ok: None });
                }
                AgentUiEvent::ToolResult { tool, ok, detail } => {
                    self.items.push(ChatItem::ToolStep { tool, detail, ok: Some(ok) });
                }
                AgentUiEvent::ApprovalRequired { approval_id, reason } => {
                    self.items.push(ChatItem::Approval {
                        approval_id,
                        reason,
                        resolved: None,
                    });
                }
                AgentUiEvent::Usage(u) => self.usage = u,
                AgentUiEvent::Done(reply) => {
                    self.busy = false;
                    match self.items.last_mut() {
                        Some(ChatItem::Assistant(buf)) if buf.is_empty() => {
                            *buf = if reply.is_empty() { "已完成。".into() } else { reply };
                        }
                        Some(ChatItem::Assistant(_)) => {}
                        _ if !reply.is_empty() => self.items.push(ChatItem::Assistant(reply)),
                        _ => {}
                    }
                }
                AgentUiEvent::Notice(msg) => self.items.push(ChatItem::Notice(msg)),
                AgentUiEvent::Error(msg) => {
                    self.busy = false;
                    self.items.push(ChatItem::Error(msg));
                }
                AgentUiEvent::ConfigLoaded {
                    preset,
                    planner_model,
                    planner_base_url,
                    planner_has_key,
                    vision_model,
                    vision_base_url,
                    vision_has_key,
                    allow_external_mcp,
                } => {
                    self.preset = preset;
                    self.planner_model = planner_model;
                    self.planner_base_url = planner_base_url;
                    self.planner_has_key = planner_has_key;
                    self.vision_model = vision_model;
                    self.vision_base_url = vision_base_url;
                    self.vision_has_key = vision_has_key;
                    self.allow_external_mcp = allow_external_mcp;
                }
                AgentUiEvent::McpConfigLoaded(snippet) => self.mcp_snippet = snippet,
                AgentUiEvent::StatusLoaded { mode } => {
                    self.reload_local_credentials();
                    self.engine_mode = match mode.as_str() {
                        "bridge" => "Bridge 实时画布".into(),
                        "offline" => "守护进程未连接（点设置/MCP刷新）".into(),
                        _ => "Headless 引擎".into(),
                    };
                }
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
            self.items.push(ChatItem::Error("未检测到本机 AI 助手服务，请运行 app/P一下-助手.command 或重开应用。".into()));
            return;
        }
        self.items.push(ChatItem::User(trimmed.clone()));
        self.items.push(ChatItem::Assistant(String::new()));
        self.busy = true;

        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let session_id = self.session_id.clone();
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                let mut ctx_obj = serde_json::Map::new();
                if let Some(p) = canvas.document_path {
                    ctx_obj.insert("document_path".into(), Value::String(p));
                }
                if let Some(l) = canvas.selected_layer {
                    ctx_obj.insert("selected_layer".into(), Value::String(l));
                }
                ctx_obj.insert("has_selection".into(), Value::Bool(canvas.has_selection));
                let payload = json!({
                    "session_id": session_id,
                    "message": trimmed,
                    "context": Value::Object(ctx_obj),
                });
                if let Err(err) = stream_chat_sse(&host, port, &token, &payload, &tx, &ctx) {
                    let _ = tx.send(AgentUiEvent::Error(err));
                    ctx.request_repaint();
                }
            });
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (canvas, ctx);
            self.busy = false;
            self.items.push(ChatItem::Error("Web 版本暂不支持连接本机 AI 助手守护进程。".into()));
        }
    }

    fn send_approval(&self, approval_id: String, approved: bool, ctx: egui::Context) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                let payload = json!({"approval_id": approval_id, "approved": approved});
                if let Err(err) = http_json(&host, port, "POST", "/api/approve", &token, Some(&payload)) {
                    let _ = tx.send(AgentUiEvent::Error(format!("审批提交失败：{err}")));
                }
                ctx.request_repaint();
            });
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (approval_id, approved, ctx);
    }

    fn trigger_undo(&self, ctx: egui::Context) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let host = self.daemon_host.clone();
            let port = self.daemon_port;
            let token = self.daemon_token.clone();
            let tx = self.tx.clone();
            std::thread::spawn(move || {
                match http_json(&host, port, "POST", "/api/undo", &token, Some(&json!({}))) {
                    Ok(_) => {
                        let _ = tx.send(AgentUiEvent::Notice("已撤销最近一步 AI 修改。".into()));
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
            let payload = json!({
                "provider_preset": self.preset,
                "planner": planner,
                "vision": vision,
                "allow_external_mcp": self.allow_external_mcp,
            });
            self.planner_key_input.clear();
            self.vision_key_input.clear();
            std::thread::spawn(move || {
                match http_json(&host, port, "POST", "/api/config", &token, Some(&payload)) {
                    Ok(cfg) => {
                        let _ = tx.send(AgentUiEvent::ConfigLoaded {
                            preset: cfg.get("provider_preset").and_then(Value::as_str).unwrap_or("deepseek").to_string(),
                            planner_model: cfg.pointer("/planner/model").and_then(Value::as_str).unwrap_or("").to_string(),
                            planner_base_url: cfg.pointer("/planner/base_url").and_then(Value::as_str).unwrap_or("").to_string(),
                            planner_has_key: cfg.pointer("/planner/has_api_key").and_then(Value::as_bool).unwrap_or(false),
                            vision_model: cfg.pointer("/vision/model").and_then(Value::as_str).unwrap_or("").to_string(),
                            vision_base_url: cfg.pointer("/vision/base_url").and_then(Value::as_str).unwrap_or("").to_string(),
                            vision_has_key: cfg.pointer("/vision/has_api_key").and_then(Value::as_bool).unwrap_or(false),
                            allow_external_mcp: cfg.get("allow_external_mcp").and_then(Value::as_bool).unwrap_or(true),
                        });
                        let _ = tx.send(AgentUiEvent::Notice("模型与 MCP 配置已保存。".into()));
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
    CanvasContext {
        document_path: active.path.clone(),
        document_name: Some(active.doc.name.clone()),
        selected_layer,
        has_selection: active.doc.selection.is_some(),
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
        .default_size(340.0)
        .size_range(280.0..=520.0)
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
                        }
                    }
                    if ui.small_button("撤销").on_hover_text("撤销最近一步 AI 修改").clicked() {
                        state.trigger_undo(ctx.clone());
                    }
                });
            });

            // 引擎模式与画布上下文条
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(6.0, 2.0);
                ui.label(RichText::new(&state.engine_mode).size(11.0).color(t.accent));
                let doc = canvas_ctx.document_name.as_deref().unwrap_or("未打开文档");
                ui.label(RichText::new(format!("· {doc}")).size(11.0).color(t.text_dim));
                if let Some(layer) = &canvas_ctx.selected_layer {
                    ui.label(RichText::new(format!("· 图层:{layer}")).size(11.0).color(t.text_dim));
                }
                if canvas_ctx.has_selection {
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
                for (label, prompt) in [
                    ("查字体/断链", "请检查当前文档的缺失字体和链接素材状态"),
                    ("去杂物精修", "请先看图定位当前画面的瑕疵或杂物，再用独立修复层移除"),
                    ("批量出图", "请按默认渠道尺寸批量导出当前文档，并核验尺寸和 sRGB"),
                ] {
                    if ui.add_enabled(!state.busy, egui::Button::new(RichText::new(label).size(11.5))).clicked() {
                        state.send_prompt(prompt.to_string(), canvas_ctx.clone(), ctx.clone());
                    }
                }
            });
            ui.add_space(4.0);

            // 消息滚动区
            let footer_h = 112.0;
            let scroll_h = (ui.available_height() - footer_h).max(120.0);
            let mut pending_approval: Option<(String, bool)> = None;
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .stick_to_bottom(true)
                .max_height(scroll_h)
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.y = 8.0;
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
                                    let display = if text.is_empty() { "思考与分析中…" } else { text.as_str() };
                                    ui.label(RichText::new(display).size(12.5).color(t.text));
                                });
                            }
                            ChatItem::ToolStep { tool, detail, ok } => {
                                let (prefix, col) = match ok {
                                    None => ("▶", t.accent),
                                    Some(true) => ("✓", Color32::from_rgb(80, 195, 105)),
                                    Some(false) => ("✗", Color32::from_rgb(240, 95, 85)),
                                };
                                let short = truncate_chars(detail, 140);
                                ui.label(RichText::new(format!("{prefix} {tool}: {short}")).size(11.0).color(col));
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

            ui.separator();
            ui.label(
                RichText::new(format!(
                    "用量：输入 {}（缓存 {:.0}%）· 输出 {} · 估算 ¥{:.4}",
                    state.usage.prompt_tokens,
                    state.usage.cache_hit_rate * 100.0,
                    state.usage.completion_tokens,
                    state.usage.estimated_cost_cny
                ))
                .size(11.0)
                .color(t.text_dim),
            );

            ui.add_space(4.0);
            let resp = ui.add(
                egui::TextEdit::multiline(&mut state.input)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    .hint_text("输入设计需求，例如：把标题改成「周末上新」并把主体提亮一点…（⌘/Ctrl+Enter 发送）"),
            );
            let shortcut_send = resp.has_focus() && ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Enter));
            ui.horizontal(|ui| {
                if !state.planner_has_key {
                    ui.label(RichText::new("请先在「设置/MCP」填写 DeepSeek Key").size(11.0).color(Color32::from_rgb(235, 175, 65)));
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let btn = ui.add_enabled(!state.busy && !state.input.trim().is_empty(), egui::Button::new("发送"));
                    if btn.clicked() || (shortcut_send && !state.busy && !state.input.trim().is_empty()) {
                        let text = std::mem::take(&mut state.input);
                        state.send_prompt(text, canvas_ctx.clone(), ctx.clone());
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
        ui.label(RichText::new("主脑模型（如 deepseek-chat / deepseek-reasoner）").size(11.5).color(t.text_dim));
        ui.text_edit_singleline(&mut state.planner_model);
        let key_hint = if state.planner_has_key { "已配置（留空保持不变）" } else { "输入 DeepSeek 或开源平台 API Key" };
        ui.label(RichText::new("主脑 API Key").size(11.5).color(t.text_dim));
        ui.add(egui::TextEdit::singleline(&mut state.planner_key_input).password(true).hint_text(key_hint));

        ui.separator();
        ui.label(RichText::new("视觉眼睛模型（按需看图/找坐标，如 Qwen-VL）").size(11.5).color(t.text_dim));
        ui.text_edit_singleline(&mut state.vision_base_url);
        ui.text_edit_singleline(&mut state.vision_model);
        let vkey_hint = if state.vision_has_key { "已配置（留空保持不变）" } else { "同供应商可留空自动复用" };
        ui.add(egui::TextEdit::singleline(&mut state.vision_key_input).password(true).hint_text(vkey_hint));

        ui.checkbox(&mut state.allow_external_mcp, "允许外部智能体通过 MCP 连接本窗口");

        ui.horizontal(|ui| {
            if ui.button("保存配置").clicked() {
                state.save_settings(ctx.clone());
            }
            if ui.button("刷新连接").clicked() {
                state.initialized = false;
                state.ensure_connected(ctx);
            }
        });

        ui.separator();
        ui.label(RichText::new("外部智能体 MCP 接入配置").font(theme::medium(13.0)).color(t.text));
        ui.label(RichText::new("复制下方 JSON 粘贴到 Claude Desktop / Cursor / Antigravity 等 MCP 客户端：").size(11.0).color(t.text_dim));
        if ui.button("复制 MCP 配置 JSON").clicked() && !state.mcp_snippet.is_empty() {
            ctx.copy_text(state.mcp_snippet.clone());
            state.items.push(ChatItem::Notice("已复制 MCP 配置 JSON 到剪贴板。".into()));
        }
        if !state.mcp_snippet.is_empty() {
            let mut preview = state.mcp_snippet.clone();
            ui.add(
                egui::TextEdit::multiline(&mut preview)
                    .font(egui::TextStyle::Monospace)
                    .desired_rows(7)
                    .desired_width(f32::INFINITY)
                    .interactive(false),
            );
        }
    });
}

fn apply_preset_defaults(state: &mut AgentPanelState, preset: &str) {
    match preset {
        "deepseek" => {
            state.planner_base_url = "https://api.deepseek.com/v1".into();
            state.planner_model = "deepseek-chat".into();
            state.vision_base_url = "https://api.siliconflow.cn/v1".into();
            state.vision_model = "Qwen/Qwen2.5-VL-72B-Instruct".into();
        }
        "siliconflow" => {
            state.planner_base_url = "https://api.siliconflow.cn/v1".into();
            state.planner_model = "deepseek-ai/DeepSeek-V3".into();
            state.vision_base_url = "https://api.siliconflow.cn/v1".into();
            state.vision_model = "Qwen/Qwen2.5-VL-72B-Instruct".into();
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
    // 跳过响应头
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
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            if !data_buf.is_empty() {
                dispatch_sse_event(&event_name, &data_buf, tx);
                ctx.request_repaint();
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
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn dispatch_sse_event(event: &str, data_str: &str, tx: &Sender<AgentUiEvent>) {
    let Ok(data) = serde_json::from_str::<Value>(data_str) else {
        return;
    };
    match event {
        "session" => {
            if let Some(sid) = data.get("session_id").and_then(Value::as_str) {
                let _ = tx.send(AgentUiEvent::Session(sid.to_string()));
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
            let detail = data.get("result").map(Value::to_string).unwrap_or_default();
            let _ = tx.send(AgentUiEvent::ToolResult { tool, ok, detail });
        }
        "approval_required" => {
            let approval_id = data.get("approval_id").and_then(Value::as_str).unwrap_or("").to_string();
            let reason = data.get("reason").and_then(Value::as_str).unwrap_or("请确认高风险操作").to_string();
            let _ = tx.send(AgentUiEvent::ApprovalRequired { approval_id, reason });
        }
        "usage" => {
            let _ = tx.send(AgentUiEvent::Usage(UsageSummary {
                prompt_tokens: data.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
                cache_hit_rate: data.get("cache_hit_rate").and_then(Value::as_f64).unwrap_or(0.0),
                completion_tokens: data.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0),
                estimated_cost_cny: data.get("estimated_cost_cny").and_then(Value::as_f64).unwrap_or(0.0),
            }));
        }
        "done" => {
            let reply = data.get("reply").and_then(Value::as_str).unwrap_or("").to_string();
            let _ = tx.send(AgentUiEvent::Done(reply));
        }
        "error" => {
            let msg = data.get("message").and_then(Value::as_str).unwrap_or("未知错误").to_string();
            let _ = tx.send(AgentUiEvent::Error(msg));
        }
        _ => {}
    }
}
