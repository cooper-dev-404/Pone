# P一下 智能体与统一 MCP 架构设计

## 1. 目标与核心定位

将 **P一下** 升级为**“内嵌原生界面 + 统一对外 MCP 能力”**的全能位图设计智能体，同时保持 P一下 的核心差异化优势：

1. **非破坏性可编辑交付**：所有修图、文字、调色、合成、生成式填充都保留真实图层、蒙版、调整层、智能对象与可编辑中文字体，产出 `.pcraft` / `.psd` 可随时由设计师接手微调。
2. **一核双端（内嵌界面 + 外部 MCP）**：
   - **内置 AI 助手面板**：作为原生 egui Dock 面板直接嵌入 `P一下.app`，实时感知当前打开的文档、选中图层与选区，支持流式步骤展示、风险审批与一键撤销。
   - **外部智能体 MCP 接入**：支持 `stdio`（供 Claude Desktop、Cursor、Antigravity 等自动拉起）和本机 `Streamable HTTP`（`/mcp`），运行桌面版时自动走 **Bridge 实时协同模式**，未开桌面版时自动降级 **Headless 无头引擎模式**。
3. **低成本开源模型优先**：以 **DeepSeek**（`deepseek-chat` / `deepseek-reasoner`）作为主规划与工具编排大脑，充分利用 Prefix Cache 压低成本；视觉审图与坐标定位按需路由给低价开源 VLM（如 Qwen-VL / GLM-4V）；生成式像素/语义分割作为可选外部能力接入并写回独立图层。

---

## 2. 总体系统架构

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                             P一下.app (macOS)                             │
│                                                                          │
│  ┌────────────────────────────────┐  ┌────────────────────────────────┐  │
│  │  PhotoCraft 原生画布与引擎      │  │  AI 助手 Dock 面板 (ui-egui)   │  │
│  │  • 真实图层/蒙版/撤销历史栈     │  │  • 对话流 / 快捷设计意图        │  │
│  │  • 内置 Control Server (127.0) │  │  • 当前文档/图层/选区上下文     │  │
│  │  • 挑战握手鉴权 (HMAC-SHA256)  │  │  • 执行步骤卡片 / 审批 / 撤销   │  │
│  └───────────────┬────────────────┘  └───────────────┬────────────────┘  │
│                  │ Loopback TCP (JSON-lines)         │ HTTP / SSE        │
│                  ▼                                   ▼                   │
│  ┌────────────────────────────────────────────────────────────────────┐  │
│  │               P一下 Agent Runtime & 统一 MCP 服务 (agent/)          │  │
│  │  • 双模后端：Bridge (直连实时画布) / Headless (photocraft-cli)      │  │
│  │  • 统一工具箱：精简读稿、视觉观测、原子编辑、批量套版/出图/检查      │  │
│  │  • See → Plan → Act → Verify 闭环 + 快照栈 + 风险审批门禁           │  │
│  │  • OpenAI 兼容三角色模型路由 (DeepSeek + 低价 VLM + 可选生图)        │  │
│  │  • 统一对外 MCP (stdio / Streamable HTTP /mcp)                      │  │
│  └────────────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────────┘
                                      ▲
                                      │ MCP (stdio / http://127.0.0.1:<port>/mcp)
                 ┌────────────────────┴────────────────────┐
                 │  外部智能体（Claude / Cursor / 其他 Agent）│
                 └─────────────────────────────────────────┘
```

### 关键架构决策

- **薄补丁原则**：`codex/editor-ui` 分支的 `photocraft-0.23.1.patch` 只做两件轻量改动：
  1. 启动时自动开启 PhotoCraft 原生 Control Server（绑定 `127.0.0.1` 随机空闲端口，写入 `0600` 权限的 `control.json`），并按需拉起随包内置的 `agent` 守护进程；
  2. 在 `crates/ui-egui/src/panels/` 新增一个轻量 `agent_panel.rs` Dock 面板（仅负责 UI 交互与 SSE 渲染，不含模型逻辑）。
- **零外部依赖 Python 标准库核心**：与仓库现有 [`tools/`](../tools/) 保持完全一致的零第三方依赖风格（纯 Python 3.9+ 标准库实现 HMAC Bridge 客户端、OpenAI SSE 流式客户端、MCP JSON-RPC 2.0 双传输服务器、本地 HTTP 守护进程），直接复用 [`batch_export.py`](../tools/batch_export.py)、[`template_batch.py`](../tools/template_batch.py)、[`font_check.py`](../tools/font_check.py)、[`link_handoff.py`](../tools/link_handoff.py) 和 [`actions.json`](../app/profile/actions.json)，无需 `pip install` 即可在 macOS 与 Linux 直接运行。

---

## 3. 低成本开源模型路由策略（Model Router）

全部通过 **OpenAI 兼容接口（`/v1/chat/completions`、`/v1/images/generations`）** 接入，内置以下低价供应商预设：

| 预设 ID | 主大脑默认模型 | 视觉眼睛默认模型 | 适用场景 |
| --- | --- | --- | --- |
| `deepseek`（默认） | `deepseek-chat`（规划/调用）<br>`deepseek-reasoner`（复杂任务） | 可独立配置百炼/硅基流动 Qwen-VL | 成本最低、中文与工具调用最稳 |
| `siliconflow` | `deepseek-ai/DeepSeek-V3` | `Qwen/Qwen2.5-VL-72B-Instruct` | 单 Key 同时覆盖 DeepSeek + Qwen-VL + FLUX |
| `dashscope` | `deepseek-v3` | `qwen-vl-plus` / `qwen2.5-vl-72b-instruct` | 阿里云百炼一站式低价调用 |
| `openrouter` | `deepseek/deepseek-chat-v3-0324` | `qwen/qwen2.5-vl-72b-instruct` | 海外多模型统一入口 |
| `ollama` | `qwen2.5:14b` / `deepseek-r1:14b` | `qwen2.5vl:7b` | 本机零费用离线运行 |

### 成本控制机制

1. **Prefix Cache 最大化**：System Prompt、核心工具定义按固定顺序序列化在消息前缀，不把动态时间或易变文档 JSON 插在系统提示词里，使 DeepSeek 多轮工具调用稳定命中缓存。
2. **按需视觉调用**：只有当工具 `canvas_observe` 被触发（首次看无分层素材、找瑕疵/主体像素坐标、交付前审图）时才调用 VLM，且渲染图默认限制在 `<= 1024px`。
3. **批量事务执行**：鼓励模型使用 `command_batch` 一次提交多条引擎命令，减少 LLM 往返轮次。
4. **用量与预算透明**：每轮会话实时记录 `prompt_tokens`、`cache_hit_tokens`、`completion_tokens` 与估算人民币费用，并设置最大步数护栏（默认 12 步）。

---

## 4. 统一工具清单（MCP 与内置助手共享）

按「感知 → 原子编辑 → 业务流水线 → 安全回滚」四类组织，共 19 个高频强 Schema 工具 + 1 个全量命令检索入口：

### A. 感知与诊断（只读，低风险）
| 工具名 | 说明 |
| --- | --- |
| `engine_status` | 查看当前运行模式（`bridge` 实时桌面 / `headless` 无头）、引擎版本、已打开文档与模型配置摘要 |
| `doc_summary` | 读取文档精简图层树（ID、名称、类型、画板、bounds、文字内容、蒙版/剪贴/智能对象状态与警告），控制 Token 体积 |
| `render_preview` | 渲染当前画布或指定稿件为有界 PNG 预览图（支持 Bridge 实时画布截图或 Headless 渲染），供用户或外部多模态智能体查看 |
| `canvas_observe` | 内部视觉代理：渲染缩略图后调用配置的低价 VLM，回答画面构图/遮挡/溢色问题或返回目标对象的像素坐标 `[x, y, width, height]` |
| `check_fonts` | 调用 [`font_check.py`](../tools/font_check.py) 定位缺失字体及所在画板/图层路径 |
| `check_links` | 调用 [`link_handoff.py`](../tools/link_handoff.py) 检查所有外部链接智能对象及断链状态 |
| `command_search` | 检索 PhotoCraft 1,009 条引擎命令及 [`photoshop-coverage.csv`](photoshop-coverage.csv) 中文能力说明 |
| `list_presets` | 列出 [`actions.json`](../app/profile/actions.json) 动作预设和 [`batch_recipe.json`](../tools/batch_recipe.json) 交付尺寸预设 |

### B. 精细非破坏编辑（写入副本或实时画布，执行前自动快照）
| 工具名 | 说明 |
| --- | --- |
| `edit_text_layer` | 修改指定文字图层内容、字体、字号、颜色，并自动执行 `type.info` **硬核验文字是否溢出排版框或超出画板** |
| `adjust_layer_color` | 修改或新建曲线/色阶/色相饱和度等调整图层（支持剪贴到主体层，保留可回改参数） |
| `replace_smart_object` | 替换智能对象内容并保持原有位置/缩放/旋转变换 |
| `set_layer_props` | 修改图层名称、显隐、不透明度、混合模式或执行位移/缩放/旋转变换 |
| `apply_preset_action` | 执行 [`actions.json`](../app/profile/actions.json) 预设动作（如「当前选区 · 填充到新层」「细化并去边色 · 蒙版副本」） |
| `retouch_region` | 对指定像素矩形或选区执行内容识别填充/移除，**强制输出到独立修复图层**并校验选区外像素不被破坏 |
| `command_batch` | 受控逃生舱：在安全白名单校验下批量执行 `photocraft` 命令序列（单次最多 64 步） |
| `place_generated_layer` | （可选，高风险需确认）调用外部低价生图 API 生成素材/背景，作为**独立可编辑智能对象/图层**置入画布 |

### C. 批量交付与交接流水线
| 工具名 | 说明 |
| --- | --- |
| `batch_export` | 调用 [`batch_export.py`](../tools/batch_export.py) 批量导出多尺寸图、画板、标记图层或切片，自动核验像素尺寸与 sRGB ICC |
| `template_batch` | 调用 [`template_batch.py`](../tools/template_batch.py) 按 CSV 或内联表格数据批量套版，输出可编辑 `.pcraft` 与成品图，并汇报溢出告警 |
| `package_links` | 调用 [`link_handoff.py`](../tools/link_handoff.py) 执行重链并生成可搬移的 `.pcraft + Links` 交接包 |

### D. 快照、撤销与安全（事务护栏）
| 工具名 | 说明 |
| --- | --- |
| `snapshot_undo` | 列出或回退到本次会话中任意一步修改前的快照（Headless 恢复 `.pcraft` 快照副本；Bridge 触发 `history.undo` / 快照还原） |

---

## 5. 双模通信与安全设计

1. **实时桌面发现协议（`control.json`）**：
   - `P一下.app` 启动后在工作台状态目录（macOS：`~/Library/Application Support/Layerlight Workbench/control.json`，Linux：`~/.local/share/layerlight-workbench/control.json`）写入 `0600` 权限 JSON：`{"pid": ..., "host": "127.0.0.1", "port": ..., "token": "<64-hex>", "version": "0.23.1"}`。
   - `agent/bridge.py` 按 PhotoCraft `crates/automation/src/security.rs` 规范实现 **HMAC-SHA256 双向挑战握手（`auth.challenge` → 校验 `serverProof` → `auth {proof}`）**，Token 永不明文传输。
2. **写操作安全分级**：
   - `safe`（只读/预览/诊断）：自动执行；
   - `editable_write`（改副本/新建独立层/非破坏编辑）：执行前自动打快照，允许一键回退；
   - `confirm_required`（覆盖源文件、拼合/栅格化、调用外部计费生图 API）：在交互模式下暂停并返回 `approval_id`，待用户在 `P一下.app` 面板点击「确认」后继续执行。
3. **对外 MCP 接入方式**：
   - **Stdio**：`python3 -m agent mcp`（或 `bash app/P一下-MCP.command`），自动探测运行中的 `P一下.app` 决定走 Bridge 还是 Headless。
   - **Streamable HTTP**：`python3 -m agent serve` 启动本地守护进程，监听 `http://127.0.0.1:18421/mcp`（需要 `Authorization: Bearer <token>`），同时在同端口提供给 `P一下.app` 内置面板使用的 `/api/*` 对话接口。

---

## 6. 仓库目录与里程碑规划

```text
Pone/
├── agent/                          # 智能体与统一 MCP 核心（纯 Python 标准库）
│   ├── __init__.py
│   ├── __main__.py                 # CLI: mcp / serve / chat / doctor / mcp-config
│   ├── config.py                   # 多模型配置、低价预设、费用估算与持久化
│   ├── bridge.py                   # PhotoCraft Control Protocol (HMAC-SHA256) 客户端
│   ├── engine_backend.py           # Bridge + Headless 双模引擎与快照撤销管理
│   ├── model_client.py             # OpenAI 兼容客户端（DeepSeek 缓存 + VLM + 生图）
│   ├── tools_registry.py           # 20 个全能设计工具 + 硬校验逻辑
│   ├── orchestrator.py             # See→Plan→Act→Verify 编排循环、审批与 SSE 事件
│   ├── mcp_server.py               # MCP JSON-RPC 2.0 (stdio + Streamable HTTP)
│   └── daemon.py                   # 本地服务（供 P一下.app 面板 + /mcp + 调试页）
├── app/
│   ├── P一下-MCP.command            # Mac/外部智能体一键 MCP stdio 入口
│   ├── P一下-助手.command           # 启动本地助手服务并在浏览器/面板打开
│   └── editor-ui-agent/            # Milestone 3: 嵌入 codex/editor-ui 的 Rust/egui 面板蓝图与代码
│       ├── README.md
│       └── agent_panel.rs
├── docs/
│   └── agent-architecture.md       # 本文档
└── tests/
    └── test_agent.py               # 真实引擎（Headless + TCP Bridge + MCP + 编排）集成测试
```

### 里程碑状态
- **里程碑 1（本次落地）**：统一 MCP 服务（Bridge + Headless 双模）+ 全量 P一下 业务工具封装 + 真实引擎集成测试。
- **里程碑 2（本次落地）**：DeepSeek 主脑 + 低价开源 VLM 视觉工具路由 + `See → Plan → Act → Verify` 编排、审批门禁、会话快照与本地 HTTP/SSE 守护进程（附带可视化调试台）。
- **里程碑 3（提供即插即用面板模块，待在 `codex/editor-ui` 上合入 Mac 编译实测）**：`P一下.app` 原生 egui `AI 助手` Dock 面板（`app/editor-ui-agent/agent_panel.rs`）与自启动集成。
- **里程碑 4（按需扩展）**：接入更多开源分割/生图模型（SAM2/BiRefNet CoreML 本地抠图、FLUX/Qwen-Image 局部重绘）并对照 [`photoshop-coverage.md`](photoshop-coverage.md) 第四阶段逐项验收。
