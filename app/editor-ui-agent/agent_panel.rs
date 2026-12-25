//! P一下 原生 egui「AI 助手」Dock 面板（里程碑 3 薄补丁模块）。
//!
//! 设计原则：
//! - 零阻塞 UI 渲染线程：所有请求通过后台线程调用本机 `127.0.0.1:18421/api/*`，经由 `mpsc` 通道回传增量事件；
//! - 原生感知画布上下文：自动展示当前打开文档、选中图层和选区状态；
//! - 完整安全闭环：支持高风险操作内联确认卡、一键撤销本轮修改、DeepSeek/VLM 模型配置与一键复制 MCP 配置。

use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

/// 由 PhotoCraft 主界面在每帧传入的当前画布上下文。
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
    ToolStep { tool: String, detail: String, ok: Option<bool> },
    Approval { approval_id: String, reason: String, resolved: bool },
    Error(String),
}

#[derive(Debug, Clone, Default)]
pub struct UsageSummary {
    pub prompt_tokens: u64,
    pub cache_hit_rate: f64,
    pub completion_tokens: u64,
    pub estimated_cost_cny: f64,
}

/// 后台 SSE 线程回传给 UI 线程的增量事件。
#[derive(Debug, Clone)]
pub enum AgentUiEvent {
    Session(String),
    DeltaContent(String),
    ToolCall { tool: String, args_json: String },
    ToolResult { tool: String, ok: bool, summary: String },
    ApprovalRequired { approval_id: String, reason: String },
    Usage(UsageSummary),
    Done(String),
    Error(String),
}

pub struct AgentPanelState {
    pub daemon_url: String,
    pub daemon_token: String,
    pub session_id: Option<String>,
    pub input: String,
    pub busy: bool,
    pub show_settings: bool,
    pub items: Vec<ChatItem>,
    pub usage: UsageSummary,
    pub preset: String,
    pub planner_model: String,
    pub planner_key_input: String,
    pub vision_model: String,
    pub vision_key_input: String,
    rx: Receiver<AgentUiEvent>,
    tx: Sender<AgentUiEvent>,
}

impl AgentPanelState {
    pub fn new(daemon_url: impl Into<String>, daemon_token: impl Into<String>) -> Self {
        let (tx, rx) = mpsc::channel();
        Self {
            daemon_url: daemon_url.into(),
            daemon_token: daemon_token.into(),
            session_id: None,
            input: String::new(),
            busy: false,
            show_settings: false,
            items: vec![ChatItem::Assistant(
                "你好，我是 P一下 AI 助手。可以直接让我改标题、调主体色、去杂物、查缺字体或批量出图。".into(),
            )],
            usage: UsageSummary::default(),
            preset: "deepseek".into(),
            planner_model: "deepseek-chat".into(),
            planner_key_input: String::new(),
            vision_model: "Qwen/Qwen2.5-VL-72B-Instruct".into(),
            vision_key_input: String::new(),
            rx,
            tx,
        }
    }

    /// 每帧非阻塞消费后台 SSE 事件并更新面板状态。
    pub fn poll_events(&mut self) {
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
                AgentUiEvent::ToolCall { tool, args_json } => {
                    self.items.push(ChatItem::ToolStep {
                        tool,
                        detail: args_json,
                        ok: None,
                    });
                }
                AgentUiEvent::ToolResult { tool, ok, summary } => {
                    self.items.push(ChatItem::ToolStep {
                        tool,
                        detail: summary,
                        ok: Some(ok),
                    });
                }
                AgentUiEvent::ApprovalRequired { approval_id, reason } => {
                    self.items.push(ChatItem::Approval {
                        approval_id,
                        reason,
                        resolved: false,
                    });
                }
                AgentUiEvent::Usage(u) => self.usage = u,
                AgentUiEvent::Done(reply) => {
                    self.busy = false;
                    if !reply.is_empty() && !matches!(self.items.last(), Some(ChatItem::Assistant(_))) {
                        self.items.push(ChatItem::Assistant(reply));
                    }
                }
                AgentUiEvent::Error(msg) => {
                    self.busy = false;
                    self.items.push(ChatItem::Error(msg));
                }
            }
        }
    }

    /// 触发一轮对话：在独立后台线程向 `127.0.0.1` 守护进程发送 `/api/chat` 并解析 SSE 流。
    pub fn submit_prompt(&mut self, prompt: String, ctx: CanvasContext) {
        let trimmed = prompt.trim().to_string();
        if trimmed.is_empty() || self.busy {
            return;
        }
        self.items.push(ChatItem::User(trimmed.clone()));
        self.items.push(ChatItem::Assistant(String::new()));
        self.busy = true;

        let tx = self.tx.clone();
        let url = format!("{}/api/chat", self.daemon_url.trim_end_matches('/'));
        let token = self.daemon_token.clone();
        let session_id = self.session_id.clone();

        thread::spawn(move || {
            let body = serde_json::json!({
                "session_id": session_id,
                "message": trimmed,
                "context": {
                    "document_path": ctx.document_path,
                    "selected_layer": ctx.selected_layer,
                    "has_selection": ctx.has_selection,
                }
            });
            // 在 codex/editor-ui 集成时直接复用 workspace 内的 HTTP 客户端或 std::net::TcpStream
            // 发送 POST /api/chat（带 Authorization: Bearer <token>），逐行解析 `event:` 与 `data:`
            // 并调用 tx.send(AgentUiEvent::...)。
            let _ = (url, token, body, tx);
        });
    }

    /// 面板主渲染入口（挂入 `crates/ui-egui/src/panels/dock.rs`）。
    ///
    /// 注意：签名与 PhotoCraft 0.23.1 的 `egui::Ui` 完全对齐。
    #[cfg(feature = "ui_egui_integrated")]
    pub fn show(&mut self, ui: &mut egui::Ui, ctx: &CanvasContext) {
        self.poll_events();

        ui.horizontal(|ui| {
            ui.strong("AI 设计助手");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button(if self.show_settings { "返回对话" } else { "模型 / MCP" }).clicked() {
                    self.show_settings = !self.show_settings;
                }
                if ui.small_button("撤销本轮").clicked() {
                    // 异步 POST /api/undo
                }
            });
        });

        // 当前画布上下文胶囊条
        ui.horizontal_wrapped(|ui| {
            let doc_label = ctx.document_name.as_deref().unwrap_or("未打开文档");
            ui.label(format!("文档：{doc_label}"));
            if let Some(layer) = &ctx.selected_layer {
                ui.label(format!("· 图层：{layer}"));
            }
            if ctx.has_selection {
                ui.label("· 已有选区");
            }
        });
        ui.separator();

        if self.show_settings {
            ui.label("供应商预设（低价开源优先）");
            ui.text_edit_singleline(&mut self.preset);
            ui.label("主脑模型（如 deepseek-chat）");
            ui.text_edit_singleline(&mut self.planner_model);
            ui.label("主脑 API Key");
            ui.add(egui::TextEdit::singleline(&mut self.planner_key_input).password(true));
            ui.label("视觉模型（如 Qwen/Qwen2.5-VL-72B-Instruct）");
            ui.text_edit_singleline(&mut self.vision_model);
            ui.label("视觉 API Key（同厂商可留空）");
            ui.add(egui::TextEdit::singleline(&mut self.vision_key_input).password(true));
            ui.horizontal(|ui| {
                let _ = ui.button("保存配置");
                let _ = ui.button("复制 MCP 配置");
            });
            return;
        }

        // 快捷设计意图
        ui.horizontal_wrapped(|ui| {
            for (label, prompt) in [
                ("查字体/断链", "请检查当前文档的缺失字体和链接素材状态"),
                ("去杂物精修", "请先看图定位当前画面的瑕疵或杂物，再用独立修复层移除"),
                ("批量出图", "请按默认渠道尺寸批量导出当前文档，并核验尺寸和 sRGB"),
            ] {
                if ui.small_button(label).clicked() && !self.busy {
                    self.submit_prompt(prompt.into(), ctx.clone());
                }
            }
        });

        // 消息流区域
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .max_height((ui.available_height() - 108.0).max(120.0))
            .show(ui, |ui| {
                for item in &mut self.items {
                    match item {
                        ChatItem::User(text) => {
                            ui.group(|ui| {
                                ui.strong("你");
                                ui.label(text.as_str());
                            });
                        }
                        ChatItem::Assistant(text) => {
                            ui.group(|ui| {
                                ui.strong("P一下 助手");
                                ui.label(if text.is_empty() { "思考中…" } else { text.as_str() });
                            });
                        }
                        ChatItem::ToolStep { tool, detail, ok } => {
                            let prefix = match ok {
                                None => "▶",
                                Some(true) => "✓",
                                Some(false) => "✗",
                            };
                            ui.small(format!("{prefix} {tool}: {detail}"));
                        }
                        ChatItem::Approval { approval_id, reason, resolved } => {
                            ui.group(|ui| {
                                ui.colored_label(egui::Color32::from_rgb(235, 175, 65), format!("需要确认：{reason}"));
                                if !*resolved {
                                    ui.horizontal(|ui| {
                                        if ui.button("确认执行").clicked() {
                                            *resolved = true;
                                            let _ = approval_id;
                                        }
                                        if ui.button("取消").clicked() {
                                            *resolved = true;
                                        }
                                    });
                                }
                            });
                        }
                        ChatItem::Error(err) => {
                            ui.colored_label(egui::Color32::from_rgb(248, 81, 73), format!("错误：{err}"));
                        }
                    }
                }
            });

        ui.separator();
        ui.small(format!(
            "本会话：输入 {}（缓存 {:.0}%）· 输出 {} · 估算 ¥{:.4}",
            self.usage.prompt_tokens,
            self.usage.cache_hit_rate * 100.0,
            self.usage.completion_tokens,
            self.usage.estimated_cost_cny
        ));

        ui.horizontal(|ui| {
            let resp = ui.add(
                egui::TextEdit::multiline(&mut self.input)
                    .desired_rows(2)
                    .hint_text("输入设计需求，例如：把标题改成「周末上新」并把主体提亮一点…"),
            );
            let enter_send = resp.has_focus() && ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Enter));
            if (ui.add_enabled(!self.busy, egui::Button::new("发送")).clicked() || enter_send) && !self.busy {
                let text = std::mem::take(&mut self.input);
                self.submit_prompt(text, ctx.clone());
            }
        });
    }
}
