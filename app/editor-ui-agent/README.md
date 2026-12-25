# `P一下.app` 原生「AI 助手」面板与内置 Control Server 集成说明

本目录保留已合入 [`app/editor-ui/photocraft-0.23.1.patch`](../editor-ui/photocraft-0.23.1.patch) 的两份核心 Rust 源码副本，方便直接审阅与后续维护：

- [`agent_panel.rs`](agent_panel.rs)：`crates/ui-egui/src/panels/agent_panel.rs` — 原生 egui 右侧可伸缩「AI 助手」面板（零新增 Cargo 依赖、纯 `std::net::TcpStream` 后台 SSE 流式客户端、实时感知当前文档/图层/选区、高风险审批卡、一键撤销、DeepSeek/Qwen-VL 低价模型配置、外部 MCP 配置一键复制）。
- [`agent_bridge.rs`](agent_bridge.rs)：`apps/photocraft/src/agent_bridge.rs` — 启动时自动绑定 `127.0.0.1:0` Control Server 并以 `0600` 权限写入 `control.json`，自动拉起随包内置的 `agent` 守护进程，退出时通过 RAII 自动清理。

## 在 Mac 上一键构建带原生 AI 助手的 `P一下.app`

```sh
git checkout feat/editor-ui-agent
rustup toolchain install 1.95.0 --profile minimal
bash app/editor-ui/build-macos.sh --install
```

构建产物 `P一下.app` 已同时内置：
1. `Contents/MacOS/photocraft`（带原生标题栏「AI 助手」按钮与 `⌘⇧A` 快捷键）；
2. `Contents/MacOS/photocraft-cli`（同版本本地 CLI 引擎）；
3. `Contents/Resources/bin/pyixia-mcp`（供 Claude Desktop / Cursor / Antigravity 等外部智能体直接调用的 stdio MCP 入口，运行中自动连 Bridge 实时画布，未运行时自动走 Headless）；
4. `Contents/Resources/{agent,tools,app/profile,docs}`（完整零依赖 Python 运行时与预设）。
