# 将「AI 助手」原生嵌入 `P一下.app`（`codex/editor-ui` 分支集成指南）

本目录提供里程碑 3 的**薄补丁集成套件**，用于在 `codex/editor-ui` 分支构建 `P一下.app` 时将 AI 助手作为原生 egui Dock 面板直接嵌入编辑器，同时保持上游 `photocraft-0.23.1.patch` 极薄、易于升级。

## 只需 3 处极薄接入点

### 1. 启动时开启内置 Control Server 并写入 `control.json`
在 `apps/photocraft/src/main.rs` 启动初始化阶段：
- 若未手动指定 `PHOTOCRAFT_CONTROL_PORT`，自动绑定 `127.0.0.1:0`（系统分配空闲端口）并生成 64 位随机十六进制 token；
- 以 `0600` 权限写入 `~/Library/Application Support/Layerlight Workbench/control.json`：
  ```json
  {
    "pid": 12345,
    "host": "127.0.0.1",
    "port": 54321,
    "token": "<64-hex>",
    "version": "0.23.1"
  }
  ```
- 随应用拉起 `P一下.app/Contents/Resources/agent`（`python3 -m agent serve`），应用退出时清理 `control.json` 并终止子进程。
- 在 `app/editor-ui/build-macos.sh` 中一并构建 `-p photocraft-cli` 并安装到 `P一下.app/Contents/MacOS/photocraft-cli`，以及复制仓库 `agent/`、`tools/`、`app/profile/` 到 `Contents/Resources/`。

### 2. 注册原生「AI 助手」Dock 面板
1. 将本目录的 [`agent_panel.rs`](agent_panel.rs) 复制到 `crates/ui-egui/src/panels/agent_panel.rs` 并在 `panels/mod.rs` 声明 `pub mod agent_panel;`；
2. 在 `crates/ui-egui/src/panels/dock.rs` 的面板枚举 `PanelId` 中新增 `AgentAssistant`，默认停靠在右侧工作区（或通过「窗口 → AI 助手」/ `Cmd+K` 唤出）；
3. 每帧渲染时把当前文档路径、激活图层名与是否存在选区构造成 `CanvasContext`，传入 `agent_panel.ui(ui, &canvas_ctx)`。

### 3. 架构隔离保障
- `agent_panel.rs` **绝不在 egui 渲染线程做阻塞网络 I/O**：所有 HTTP/SSE 请求在后台线程中通过 `std::sync::mpsc` 通道推回主 UI 线程，确保画布 60/120fps 笔刷流畅度不受影响；
- 外部智能体（Claude Desktop / Cursor / Antigravity 等）可通过面板内的「复制 MCP 配置」按钮直接接入运行中的 `P一下.app`（Streamable HTTP 或 stdio Bridge）。
