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
4. **单轮预算**。默认最多规划 30 步、分派 40 次工具、其中最多 12 次写入类调用，估算费用上限为 0.80 元。可通过 `max_tool_calls_per_turn` 和 `max_writes_per_turn` 调整后两项，配置范围为 1 到 256。计数单位是工具请求，一次 `command_batch` 可包含多条引擎命令。失败也消耗次数，审批前被拦截的请求不计。每次发起规划、分派工具前都会检查本轮累计费用。估算依赖规划和视觉模型返回的用量，无法预知在途请求费用，也不包含外部图片服务的实际账单。未上报用量的请求仍计入 `usage.calls`，并增加 `usage.missing_usage_calls`。当 `turn_usage_complete=false` 时，费用只含已知用量。外部生图工具每轮最多成功一次，一次工具调用可能请求多个版本。若 `place_generated_layer` 已生图但首次置入失败，本轮同参数重试沿用已生成的字节，仍按配置确认置入。

---

## 4. 统一工具清单（MCP 与内置助手共享）

按「感知 → 原子编辑 → 视觉与生成式非破坏能力 → 批量交付 → 安全与品牌记忆」五类组织，共 **28 个**高频强 Schema 工具：

### A. 感知与诊断（只读，低风险）
| 工具名 | 说明 |
| --- | --- |
| `engine_status` | 查看当前运行模式（`bridge` 实时桌面 / `headless` 无头）、引擎版本、已打开文档与模型配置摘要 |
| `doc_summary` | 读取文档精简图层树（ID、名称、类型、画板、bounds、文字内容、蒙版/剪贴/智能对象状态与警告），支持 `query` 查找和 `offset` 分页 |
| `render_preview` | 渲染当前画布或指定稿件为有界 PNG 预览图（支持 Bridge 实时画布截图或 Headless 渲染），供用户或外部多模态智能体查看 |
| `canvas_observe` | 内部视觉代理：渲染缩略图后调用配置的低价 VLM，回答画面构图/遮挡/溢色问题或返回目标对象的像素坐标 `[x, y, width, height]` |
| `check_fonts` | 调用 [`font_check.py`](../tools/font_check.py) 定位缺失字体及所在画板/图层路径 |
| `check_links` | 调用 [`link_handoff.py`](../tools/link_handoff.py) 检查所有外部链接智能对象及断链状态 |
| `command_search` | 检索 PhotoCraft 1,009 条引擎命令及 [`photoshop-coverage.csv`](photoshop-coverage.csv) 中文能力说明 |
| `list_presets` | 列出 [`actions.json`](../app/profile/actions.json) 动作预设和 [`batch_recipe.json`](../tools/batch_recipe.json) 交付尺寸预设 |

### B. 精细非破坏编辑（写入副本或实时画布，执行前自动快照）
| 工具名 | 说明 |
| --- | --- |
| `edit_text_layer` | 修改文字内容、字体、DPI 精确像素字号（`size_px`）、一键加粗（`bold`）、颜色、水平居中与自动防爆框缩字号（`auto_fit`），并自动 `type.info` 硬核验 |
| `create_text_layer` | 一步新建顶部可编辑文字层（副标题/祝福语/角标）：自动继承中文字体与配色、按文档 DPI 精确换算像素字号、自动居中与防超出画布 |
| `resize_canvas` | 一步调整画布尺寸（加高/加宽/相对增量）并可选自动无缝延展底层背景图层铺满新画布 |
| `adjust_layer_color` | 修改或新建曲线/色阶/色相饱和度等调整图层（支持剪贴到主体层，保留可回改参数） |
| `replace_smart_object` | 替换智能对象内容并保持原有位置/缩放/旋转变换 |
| `set_layer_props` | 修改图层名称、显隐、不透明度、混合模式或执行位移/缩放/旋转变换（自动兼容倍率与百分比） |
| `apply_preset_action` | 执行 [`actions.json`](../app/profile/actions.json) 预设动作（如「当前选区 · 填充到新层」「细化并去边色 · 蒙版副本」） |
| `retouch_region` | 对指定像素矩形或选区执行内容识别填充/移除，**强制输出到独立修复图层**并校验选区外像素不被破坏 |
| `command_batch` | 受控逃生舱：在安全白名单校验下批量执行 `photocraft` 命令序列（单次最多 64 步） |

### C. 视觉与生成式非破坏能力（里程碑 4 · 对齐 PS-62 / PS-63）
| 工具名 | 说明 |
| --- | --- |
| `generative_fill` | 生成式填充与多版本切换：支持外部 `/v1/images/edits` 局部重绘（1~3 个带蒙版可切换版本层、参考图约束），未配置生图 API 时自动退回独立层内容识别填充，选区外像素逐一保持不变 |
| `generative_expand` | 生成式扩图：按目标宽高与锚点扩展画布，保留原图完整不动，仅对新增外延区域生成/填充独立扩展层 |
| `semantic_matte` | 语义主体抠图、去背景与天空蒙版/替换：输出带可编辑灰阶蒙版的独立图层，支持智能边缘半径与去边色 |
| `upscale_document` | 高保真超分辨率放大：默认 Preserve Details 2.0 重采样 + 可选轻度细节锐化，前置快照支持一键回退原图 |
| `smart_relight_and_grade` | 智能光色与风格调色：提供电商通透提亮、暖调胶片、冷灰棚拍、低光提暗保亮、青橙氛围或自定义光色，全部落地为可剪贴、可调透明度的真实调整层 |
| `place_generated_layer` | 调用外部低价生图 API 生成素材/背景，作为**独立可编辑智能对象/图层**置入画布（需人工确认） |

### D. 批量交付与交接流水线
| 工具名 | 说明 |
| --- | --- |
| `batch_export` | 调用 [`batch_export.py`](../tools/batch_export.py) 批量导出多尺寸图、画板、标记图层或切片，自动核验像素尺寸与 sRGB ICC |
| `template_batch` | 调用 [`template_batch.py`](../tools/template_batch.py) 按 CSV 或内联表格数据批量套版，输出可编辑 `.pcraft` 与成品图，并汇报溢出告警 |
| `package_links` | 调用 [`link_handoff.py`](../tools/link_handoff.py) 执行重链并生成可搬移的 `.pcraft + Links` 交接包 |

### E. 快照、撤销与品牌规范记忆
| 工具名 | 说明 |
| --- | --- |
| `snapshot_undo` | 列出或回退到本次会话中任意一步修改前的快照（Headless 恢复 `.pcraft` 快照副本；Bridge 触发 `history.undo` / 快照还原） |
| `manage_brand_kit` | 管理品牌视觉规范（主/辅字体、色板、调性、渠道尺寸、文案规范），并同步暴露为 `pyixia://brand-kit` MCP 资源，在后续会话自动遵循 |

---

## 5. 双模通信与安全设计

1. **实时桌面发现协议（`control.json`）**：
   - `P一下.app` 启动后在工作台状态目录（macOS：`~/Library/Application Support/Layerlight Workbench/control.json`，Linux：`~/.local/share/layerlight-workbench/control.json`）写入 `0600` 权限 JSON：`{"pid": ..., "host": "127.0.0.1", "port": ..., "token": "<64-hex>", "version": "0.23.1"}`。
   - `agent/bridge.py` 按 PhotoCraft `crates/automation/src/security.rs` 规范实现 **HMAC-SHA256 双向挑战握手（`auth.challenge` → 校验 `serverProof` → `auth {proof}`）**，Token 永不明文传输。
2. **写操作安全分级**：
   - `safe`（只读/预览/诊断/品牌规范管理）：自动执行；
   - `editable_write`（改副本/新建独立层/非破坏编辑）：执行前自动打快照，允许一键回退；
   - `confirm_required`（覆盖源文件、拼合/栅格化、调用外部计费生图/重绘 API）：在交互模式下暂停并返回 `approval_id`，待用户在 `P一下.app` 面板点击「确认」后继续执行。
3. **对外 MCP 接入方式**：
   - **Stdio**：`/Applications/P一下.app/Contents/Resources/bin/pyixia-mcp` 或 `python3 -m agent mcp`（`bash app/P一下-MCP.command`），自动探测运行中的 `P一下.app` 决定走 Bridge 还是 Headless。
   - **Streamable HTTP**：`python3 -m agent serve` 启动本地守护进程，监听 `http://127.0.0.1:18421/mcp`（需要 `Authorization: Bearer <token>`），同时在同端口提供给 `P一下.app` 内置面板使用的 `/api/*` 对话接口。

---

## 6. 仓库目录与里程碑状态

```text
Pone/
├── agent/                          # 智能体与统一 MCP 核心（纯 Python 标准库）
│   ├── __init__.py
│   ├── __main__.py                 # CLI: mcp / serve / chat / doctor / mcp-config
│   ├── brand_kit.py                # 品牌视觉规范与持久化设计记忆
│   ├── bridge.py                   # PhotoCraft Control Protocol (HMAC-SHA256) 客户端
│   ├── config.py                   # 多模型配置、低价预设、费用估算与持久化
│   ├── daemon.py                   # 本地服务（供 P一下.app 面板 + /mcp + 调试页）
│   ├── task_plan.py                # 明确的稿件目标、依赖和验收凭据
│   ├── visual_layout.py            # 本地预览差分、背景测量与文字位置选择
│   ├── delivery_task.py            # 单稿交付进度、版本核对与中断恢复
│   ├── engine_backend.py           # Bridge + Headless 双模引擎与快照撤销管理
│   ├── mcp_server.py               # MCP JSON-RPC 2.0 (stdio + Streamable HTTP)
│   ├── milestone4_ops.py           # 纯标准库 PNG 蒙版编码、扩图锚点与光色配方
│   ├── model_client.py             # OpenAI 兼容客户端（DeepSeek 缓存 + VLM + 生图/重绘）
│   ├── orchestrator.py             # See→Plan→Act→Verify 编排循环、审批与 SSE 事件
│   ├── turn_harness.py             # 调用协议、重试与单轮执行限制
│   └── tools_registry.py           # 28 个设计工具与审批规则
├── app/
│   ├── P一下-MCP.command            # 外部智能体一键 MCP stdio 入口
│   ├── P一下-助手.command           # 启动本地助手服务并在浏览器打开控制台
│   ├── editor-ui/                  # Mac 打包脚本与含原生 AI 助手面板的 0.23.1 补丁
│   └── editor-ui-agent/            # 原生 egui 面板与 Control 自启动源码可读副本
├── docs/
│   └── agent-architecture.md       # 本文档
└── tests/
    ├── test_turn_harness.py        # 无需引擎与 API Key 的离线回放
    └── test_agent.py               # 真实引擎（Headless + TCP Bridge + MCP + 里程碑 1~4）集成测试
```

### 里程碑完成情况
- **里程碑 1（工程通过）**：统一 MCP 服务（Bridge + Headless 双模）+ 全量 P一下 业务工具封装 + 真实引擎集成测试。
- **里程碑 2（工程通过）**：DeepSeek 主脑 + 低价开源 VLM 视觉工具路由 + `See → Plan → Act → Verify` 编排、审批门禁、会话快照与本地 HTTP/SSE 守护进程。
- **里程碑 3（工程与 Rust 编译通过，待 Mac 实机补验）**：原生 egui「AI 助手」面板与 Control Server 自启动已合入 `app/editor-ui/photocraft-0.23.1.patch` 与 `build-macos.sh`。
- **里程碑 4（工程通过）**：生成式填充与多版本切换、生成式扩图、语义主体/天空抠图与去边色、高保真超分辨率、智能光色可回改调整层与品牌规范记忆全部通过真实引擎回归。

## 7. 工具执行与回放测试

同一会话只允许一轮任务在运行。模型返回的一批工具请求按顺序执行。直接调用和通过 `run_tool` 调用共享审批、计数与去重逻辑。

- **协议与恢复**。补齐同一批中缺失或重复的调用 ID。参数不是对象、缺少必填项或批处理格式错误时，将错误反馈给模型。同批其他有效请求仍可执行。流式响应中断且未收到结束标记时，整批工具均不执行。持久化历史从用户消息开始截取，避免从工具结果中间恢复。
- **审批与停止**。终端交互模式逐条询问高风险操作。默认拒绝，只有明确确认才执行。没有审批回调或事件监听者时直接拒绝。若明确开启自动审批，沿用配置。取消会阻止后续调用，已经进入引擎的操作可能仍会完成。
- **重试**。一次成功写入会重置只读请求的重复计数。连续新建同一文字层时，只读检查不解除去重，成功撤销或其他写入后可重新创建。连续两批所有请求都因参数、审批或执行限制未能进入工具时停止，避免空转。
- **结果**。`done` 事件与 `run_turn` 结果提供 `turn_cost_cny` 和 `stop_reason`。正常结束为 `completed`，其余情况为 `cancelled`、`step_limit`、`tool_limit`、`cost_limit`、`no_progress`、`incomplete`、`canvas_changed`、`resume_conflict`、`needs_review` 或 `planner_error`。用 `tool_trace` 的 `step` 和 `tool_call_id` 对照实际结果。正常结束只代表规划器结束本轮，逐项成功与否以 `ok` 为准。

### 本地复现

在仓库根目录运行离线回放。测试使用固定的规划响应代替联网模型，检查工具分派次数、确认与拒绝、消息配对、快照、预算及恢复。修改编排逻辑时，可以在 [test_turn_harness.py](../tests/test_turn_harness.py) 用 `batch(call(...), ...)` 描述新场景。GitHub Actions 对相关 PR 运行同一命令。独立的 `engine` 作业安装中文字体，校验 PhotoCraft 发布包的 SHA-256 并运行 `test_agent.py`。

```sh
python3 -m unittest discover -s tests -p test_turn_harness.py -v
```

完整回归还需要 [PhotoCraft CLI 0.23.1](https://github.com/storytold/photocraft/releases/tag/v0.23.1)。将 `LAYERLIGHT_CLI` 指向该可执行文件。下列命令检查版本并隔离测试状态。未安装 CLI 时直接运行 unittest 会跳过引擎集成测试。

```sh
"${LAYERLIGHT_CLI:?请指定 photocraft-cli 路径}" --version | grep -F 'photocraft-cli 0.23.1' &&
LAYERLIGHT_HOME="$(mktemp -d)" python3 -m unittest discover -s tests -v
```

### 磁盘稿的另存、续改与撤销

- 在没有实时画布时，`context.document_path` 选定工作稿。成功写入后，返回的 `active_document` 指向实际输出文件。当前批次的后续工具和不传新上下文的后续轮次沿用该文件。导出可省略 `sources`。显式路径优先，客户端切换文件时再提交新路径。
- 本轮另存失败后，依赖默认稿件的调用会收到阻止原因。模型可以修正 `output_path` 再试。批量导出的交付目录不会成为工作稿。
- 新建文字、编辑文字和外部扩图在目标目录暂存中间结果。所有步骤成功后再替换目标。覆盖已有文件时保留操作前的目标快照，创建全新副本不产生覆盖快照。操作期间检测到目标版本变化时，保留外部修改并返回错误。
- `snapshot_undo` 支持传入 `document_path`，将列出和撤销的范围限定到该磁盘文件。智能体会自动填充当前工作稿。直接使用 MCP 时请显式指定。快照索引仅保存在当前运行进程中。恢复前核对写入后的文件版本，禁止跨越外部保存。实时画布按标签页、路径或标题、可用的文档 ID 匹配快照。无匹配记录时不猜测撤销步数。命名快照失败时保留记录，不再盲发普通撤销。部分回退后需要人工检查。

### 中断后继续单稿交付

对话开始时已选定存在的磁盘稿，且用户明确要求导出时，编排器会建立交付任务。任务按会话和规范化文件路径区分，保存在会话文件的 `deliveries` 中，独立于对话历史的截断和压缩。成功另存后跟随工作副本。每份稿件保留当前待交付任务，完成后移除。

- 同一会话中发送“继续”“继续导出”或“重试”等简短指令即可恢复。调用方也可传 `context.resume_task=true` 明确恢复，传 `false` 禁止恢复。明确提出新要求时按新一轮执行，例如“再右移 20 像素”。查询 `/api/sessions/latest` 的 `pending_deliveries` 可查看待交付稿件、目标、已提交操作与未确认的工具。
- 工作稿和交付任务匹配时，写入前先保存未决工具，写入后再保存操作结果。检测到版本变化、未确认的写入、恢复时改指其他稿件或原交付目录发生变更时，返回 `resume_conflict`，先核对实际文件再明确提出新要求。此流程不能使引擎操作和会话文件构成原子事务。
- 继续时保留目标尺寸数、文字修改记录、文字避让要求、未解决的图层错误、排版告警与已知导出参数。工作稿版本未变且参数匹配的已提交工具会返回 `reused=true`，不再次分派。编辑文字由名称换成第一次回读的图层 ID 也可匹配。语义相同但参数不同的操作仍可能再次执行。未保存审批许可，新的高风险请求仍按原规则审批。
- 复用已有导出前重读交付清单，核对源稿名、目录范围、输出文件版本和尺寸数量。删除或替换成品后须重新出图。文件版本依据设备、inode、大小、修改和元数据时间判断。跨进程不恢复撤销索引。多源批量任务、实时画布与未选定源稿的操作不享有这项单稿恢复保证。
- `task_progress` 提供 `task_id`、`resumed`、`reused_calls`、`delivery_dir`、`verified_files`。实际分派次数见 `tool_calls_dispatched` 和 `write_calls_dispatched`。中断原因与已核实的成果可同时存在，例如 `planner_error` 时仍可能有三份已发布文件。

### 智能体出图的文字保护

智能体和 MCP 的 `batch_export` 默认启用 `protect_text`。整稿和画板出图时，在渲染每个源文件前检查实际参与输出的可见文字层。每批最多读取 64 个图层的 `type.info`，核对文案、文本框是否截字、实际边界是否越出画布或所属画板。源文件有问题时返回文件名、图层 ID 和原因，整批不发布。重试会重新读取文件，因此重启后仍能发现问题，也能识别会话外的修正。

单画布使用 `cover` 时，先检查居中裁切能否完整包含所有可见文字层的画布内边界。必要时平移裁切框，清单中的 `source_crop` 记录原图像素坐标 `[x, y, width, height]`。若仍放不下，改用 `contain` 并在 `warnings` 中提示可能留边。只有设计需要保留裁字效果时才传入 `protect_text: false`，这会关闭源文件文字检查，并让单画布保持居中裁切。本轮已有写入错误和排版告警仍受编排器约束。

此检查依赖可编辑文字图层的边界，不识别已经栅格化的文字，也不能保证主体不会被裁切。独立批量出图脚本、图层素材和切片导出的默认行为保持不变。

### 多轮读稿与多画板修改

- 实时模式每轮读取一次画布摘要。标签页、版本、图层内容、选择状态等发生变化时重新提供摘要。未变化时省略重复信息。会话重载或历史压缩后也会重新提供摘要。跨轮历史累计到 28,000 个内容字符才尝试压缩，保留最近两轮完整对话。旧摘要会延续最多 12 条包含“保留”“禁止”“必须”等明确约束的历史片段，每条最多 200 字符。按历史提示使用，仍需服从当前稿件和更新的指令。
- 智能体在分派画布写入和撤销前再次核对连接、活动标签页编号与文档路径或名称。等待审批期间切页、断连或复核失败会触发 `canvas_changed`，本批余下请求不再执行。已完成的写入和快照会保留。外部生图返回后、连续校准、发布交付目录和磁盘提交前也有检查。实时画布检查与引擎执行是两次调用，无法中止已提交的命令。引擎未提供文档 ID 时，仍难以区分复用同一标签编号和名称的无路径文档。
- `doc_summary` 无查询参数时，MCP 仍返回结构化文档摘要。规划器收到的图层树过长时会换成带父组路径的图层索引。用 `query` 搜索画板、组、图层名、文案或精确的 `#37`。有 `next_offset` 时将它作为下一次的 `offset`，并保留原查询。每次调用都重读当前稿件，修改后应从头查起。
- 以 [商品上新模板](../examples/templates/商品上新模板.pcraft) 为例，`doc_summary(query="{{title}}")` 会返回三个候选。方图标题使用 `edit_text_layer(layer=37, text="春日新品", align="center")`。改字、修改图层属性和替换智能对象遇到同名层时会列出候选 ID，避免默认选第一层。直接传给 `command_batch` 的底层命令仍由引擎解析。
- 修改已有文字时，水平居中、宽度限制和越界告警以所属画板为准。未分画板的稿件使用画布。单行、单样式文案在文本框中截断时，默认按实际排入的字符比例缩小字号一次，再读取排版结果。用 `auto_fit=false` 可保留字号。仍有截字或越界时查看 `verification_warnings`。

### 写入结果与交付检查

在同一轮对话里，编排器按文档路径记录写入错误，并按文档和图层 ID 记录文字校验告警。出现问题时，仍可读取画布、修正图层、撤销，或导出其他独立文件。导出列表包含有问题的稿件时，`batch_export` 返回 `blocked=true` 和 `deferred=true`，不会创建交付目录。修正后需重新请求导出。可在一批中按顺序请求修改和导出，编排器在真正导出前检查最新结果。

- 新建文字时，`x` 和 `y` 分别表示文字可见范围的左边和顶部，单位为像素。省略 `x` 时默认水平居中，显式设置 `center_horizontal=true` 会覆盖 `x`。工具根据实测 DPI、文字宽高和可用空间校准字号，并返回 `auto_fitted`。
- 新建和编辑文字都会检查最后一次 `type.info` 返回的文案、排版框和边界。工具成功写入仍可有 `verification_warnings`。应使用返回的 `layer_id` 修正原层。仅读稿或修改其他图层不能消除该告警。另存继承源稿的排版告警，本轮内按快照撤销会恢复此前的告警状态。
- 规划器准备结束时，如果写入、排版或交付仍有问题，返回 `needs_review`，并根据工具记录汇报。正文在整段回复通过核验后一次发出，工具进度仍按事件发送。后续模型请求失败时，`planner_error` 保留工具记录、已生成目录和可用快照，不会自动重放写入。首个模型请求失败时沿用原错误处理。
- 本轮的 `pending_issues` 区分 `write_failed`、`text_layout`、`export_failed`、`missing_action` 和 `observation_failed`。独立的新任务不会继承历史告警。明确恢复同一交付任务时会重新载入尚未解决的检查项。实际出图还会独立检查当前文件，见[智能体出图的文字保护](#智能体出图的文字保护)。直接调用 MCP 的客户端需自行检查工具返回值。排版检查不判断文字与商品之间的遮挡关系，也不核实模型自由回答中的所有陈述。

- 对明确的“改标题并导出”等常见表达，编排器检查文字修改和交付记录。导出后再次改动原稿需重新导出。交付清单列出的文件须存在且与记录字节数一致，明确提到几种尺寸时按每份文档的像素宽高组合核对。最终摘要的 `task_progress` 包含执行成功的操作类型、导出请求识别结果和核实的文件数。规则仅覆盖部分表达，不能替代对复杂需求的理解。
- 更换文字图层引用修复“找不到图层”或“同名项”时，在 `edit_text_layer.retry_of` 中传入失败反馈的 `failed_call_id`。相同文案本身不能消除另一个目标的失败。相同参数的相对位移和变换在同一轮内会被拦截，撤销后可重新发起。
- 编辑隐藏文字或其父组不可见时，修复显隐后应再检查一次原文字层。用户明确要求不能遮挡时，按可见文字的矩形边界检查交叠，需人工区分有意叠字和字形周围的空白。仅有估算位置的生成图层会返回 `placement_verified=false`。


### 复合任务的逐项验收

例如用户要求“把 #5 改成「夏日新品」，新增副标题「限时优惠」，自动排版，导出三个尺寸”。编排器将验收项放进首轮上下文，随后通过工具反馈的 `_goals` 更新规划器。最终结果见 `task_progress.goals`。每项有编号、工具、验收条件、依赖编号和状态，文字目标另有解析后的图层 ID。

| 序号 | 验收条件 | 前置项 |
| --- | --- | --- |
| 1 | #5 回读为“夏日新品”，文字校验无告警 | 无 |
| 2 | 新增独立文字层，回读为“限时优惠”，自动排版通过 | 1 |
| 3 | 当前稿的清单和实际文件通过核验，尺寸组合数为 3 | 1、2 |

- `pending` 表示等待核实，`blocked` 表示依赖未满足，`verified` 表示已有凭据。提前发起的依赖操作会返回 `deferred`。规划器须补齐前置项，再请求执行。漏项会阻止报告完成。
- 规则识别部分中文指令，包括按图层编号、名称或常见标题称谓改字，新增文字、显隐、明确画布宽高和导出。引号内的文案不参与操作识别。通常先核实画布尺寸，再处理文字，自动排版的新文字还依赖已有文字修改。明确的“先…再…”按给定顺序处理。未覆盖的表达继续由规划模型理解。
- 验收绑定单份工作稿。另存后目标跟随新稿，改写同层会更新状态，本轮撤销时恢复快照前的状态。单稿交付任务还会保存目标和验收进度，恢复前仍需核对源稿版本。通用命令批处理和预设会使已有验收失效。

### 新增文字的本地视觉复查

用户明确要求“自动排版”或“自动避让”等操作时，单画布磁盘稿的 `create_text_layer` 在临时稿上执行。明确固定位置或给定 x、y 坐标时关闭自动移位。规划器提供的坐标可作为试排起点。未开启时保留原有手动定位和告警流程。

1. 渲染原稿和试排稿，最长边 384 像素。按实际文字边界测量背景亮度跳变和加入字形后的显著变化，并检查已有可见文字层的矩形交叠。
2. 发现问题时，保持横坐标、文案和样式，在同一列最多搜索 64 个位置。排除碰到文字或背景边缘过密的位置，综合移动距离和背景边缘占比选择一个候选。
3. 最多移动一次，再次回读图层并渲染。通过时在 `visual_review` 返回初检、终检及是否移动，整次新增只提交一个撤销快照。找不到可用位置或复查失败时丢弃临时稿，先前已提交的其他操作保留。

这一流程无需在线视觉模型。亮度阈值和矩形相交属于启发式检查，透明背景按白底测量，细小文字、低对比度画面和有意叠字可能误判。它无法识别商品语义或评估整体审美。多画板稿不自动搜索位置，实时画布不执行上述本地复查。
