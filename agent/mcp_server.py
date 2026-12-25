"""P一下 统一 MCP 服务器（JSON-RPC 2.0，同时支持 stdio 与 Streamable HTTP）。"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, TextIO

from . import __version__, brand_kit
from .config import AgentConfig, REPO_ROOT
from .tools_registry import DesignToolRegistry


SUPPORTED_PROTOCOLS = ('2025-03-26', '2024-11-05')

BUILTIN_PROMPTS: dict[str, dict[str, Any]] = {
    'ecommerce_poster_revise': {
        'name': 'ecommerce_poster_revise',
        'description': '电商海报/主图非破坏改稿工作流（改标题、调主体曲线、查溢出并多尺寸交付）',
        'arguments': [
            {'name': 'document_path', 'description': '源稿路径（.psd / .pcraft）', 'required': True},
            {'name': 'new_title', 'description': '新的主标题文案', 'required': True},
            {'name': 'output_dir', 'description': '成品输出目录', 'required': False},
        ],
        'template': (
            '请处理设计稿 {document_path}：\n'
            '1. 先调用 doc_summary 查看图层结构，找到标题图层与主体调色层；\n'
            '2. 用 edit_text_layer 将标题改为「{new_title}」，并确认无溢出告警；\n'
            '3. 若有需要可调用 canvas_observe 确认标题未遮挡商品主体；\n'
            '4. 若指定了输出目录（{output_dir}），调用 batch_export 输出多尺寸 sRGB 成品，并保留可编辑源稿。'
        ),
    },
    'retouch_cleanup': {
        'name': 'retouch_cleanup',
        'description': '素材去杂物非破坏精修（视觉定位瑕疵 → 独立修复层内容识别填充 → 复核对比）',
        'arguments': [
            {'name': 'document_path', 'description': '待精修素材路径', 'required': True},
            {'name': 'target', 'description': '需要移除的瑕疵或杂物描述', 'required': True},
        ],
        'template': (
            '请对 {document_path} 执行非破坏精修：\n'
            '1. 调用 canvas_observe（locate_boxes=true）定位「{target}」的精确像素坐标；\n'
            '2. 调用 retouch_region 对该区域执行内容识别填充，输出到独立修复图层；\n'
            '3. 再次调用 canvas_observe 复核修复边界是否自然，向用户汇报结果与撤销快照 ID。'
        ),
    },
    'handoff_preflight': {
        'name': 'handoff_preflight',
        'description': '交付前体检（缺失字体检查 + 断链检查 + 画板/切片交付准备）',
        'arguments': [
            {'name': 'document_path', 'description': '源稿路径', 'required': True},
        ],
        'template': (
            '请对 {document_path} 执行交付前全面体检：\n'
            '1. 调用 doc_summary、check_fonts 与 check_links；\n'
            '2. 汇总所有缺失字体、断链素材和图层告警；\n'
            '3. 给出明确的修复或打包建议。'
        ),
    },
}


class PyixiaMcpServer:
    """不依赖第三方 SDK 的标准 MCP 协议处理器。"""

    def __init__(self, registry: DesignToolRegistry, config: AgentConfig):
        self.registry = registry
        self.config = config

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(message, dict) or message.get('jsonrpc') != '2.0':
            return _jsonrpc_error(None, -32600, 'Invalid Request: expected JSON-RPC 2.0 object')

        req_id = message.get('id')
        method = str(message.get('method') or '')
        params = message.get('params') if isinstance(message.get('params'), dict) else {}

        # 通知类消息不返回响应
        if req_id is None and method.startswith('notifications/'):
            return None

        try:
            if method == 'initialize':
                client_proto = str(params.get('protocolVersion') or SUPPORTED_PROTOCOLS[0])
                proto = client_proto if client_proto in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[0]
                return _jsonrpc_ok(req_id, {
                    'protocolVersion': proto,
                    'capabilities': {
                        'tools': {'listChanged': False},
                        'resources': {'subscribe': False, 'listChanged': False},
                        'prompts': {'listChanged': False},
                    },
                    'serverInfo': {
                        'name': 'pyixia-design-agent',
                        'version': __version__,
                    },
                    'instructions': (
                        'P一下 专业位图设计 MCP 服务。优先调用 doc_summary 了解图层，'
                        '所有编辑均保留可编辑图层/蒙版/文字并在执行前自动创建撤销快照。'
                    ),
                })

            if method == 'ping':
                return _jsonrpc_ok(req_id, {})

            if method == 'tools/list':
                return _jsonrpc_ok(req_id, {'tools': self.registry.mcp_tools()})

            if method == 'tools/call':
                name = str(params.get('name') or '')
                arguments = params.get('arguments') if isinstance(params.get('arguments'), dict) else {}
                return _jsonrpc_ok(req_id, self._call_tool(name, arguments))

            if method == 'resources/list':
                return _jsonrpc_ok(req_id, {
                    'resources': [
                        {
                            'uri': 'pyixia://status',
                            'name': 'P一下 引擎与连接状态',
                            'mimeType': 'application/json',
                            'description': '实时查询当前是桌面 Bridge 模式还是 Headless 无头模式。',
                        },
                        {
                            'uri': 'pyixia://presets/actions',
                            'name': 'P一下 内置动作预设',
                            'mimeType': 'application/json',
                            'description': 'app/profile/actions.json 动作列表（内容识别填充、边缘精修去边色等）。',
                        },
                        {
                            'uri': 'pyixia://presets/batch-recipe',
                            'name': 'P一下 批量出图尺寸预设',
                            'mimeType': 'application/json',
                            'description': 'tools/batch_recipe.json 渠道交付尺寸与格式配置。',
                        },
                        {
                            'uri': 'pyixia://brand-kit',
                            'name': 'P一下 品牌视觉规范',
                            'mimeType': 'application/json',
                            'description': '已保存的品牌字体、色板、调性与交付规范记忆。',
                        },
                    ],
                })

            if method == 'resources/read':
                uri = str(params.get('uri') or '')
                return _jsonrpc_ok(req_id, self._read_resource(uri))

            if method == 'prompts/list':
                prompts = [
                    {
                        'name': item['name'],
                        'description': item['description'],
                        'arguments': item['arguments'],
                    }
                    for item in BUILTIN_PROMPTS.values()
                ]
                return _jsonrpc_ok(req_id, {'prompts': prompts})

            if method == 'prompts/get':
                name = str(params.get('name') or '')
                prompt = BUILTIN_PROMPTS.get(name)
                if not prompt:
                    return _jsonrpc_error(req_id, -32602, f'Unknown prompt: {name}')
                args = params.get('arguments') if isinstance(params.get('arguments'), dict) else {}
                filled = prompt['template'].format(
                    document_path=args.get('document_path', '<设计稿路径>'),
                    new_title=args.get('new_title', '<新标题>'),
                    output_dir=args.get('output_dir', '默认交付目录'),
                    target=args.get('target', '<待移除杂物>'),
                )
                return _jsonrpc_ok(req_id, {
                    'description': prompt['description'],
                    'messages': [
                        {'role': 'user', 'content': {'type': 'text', 'text': filled}},
                    ],
                })

            return _jsonrpc_error(req_id, -32601, f'Method not found: {method}')
        except KeyError as err:
            return _jsonrpc_error(req_id, -32602, str(err))
        except Exception as err:
            return _jsonrpc_error(req_id, -32000, str(err))

    def _call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.registry.get(name) is None:
            return {
                'isError': True,
                'content': [{'type': 'text', 'text': f'未知工具：{name}'}],
            }
        try:
            result = self.registry.call(name, arguments)
        except Exception as err:
            return {
                'isError': True,
                'content': [{'type': 'text', 'text': f'工具 {name} 执行失败：{err}'}],
            }

        # 对 render_preview 返回原生 MCP image content block，方便外部多模态智能体直接“看图”
        if name == 'render_preview' and isinstance(result, dict) and result.get('png_base64'):
            png_b64 = result['png_base64']
            meta = {k: v for k, v in result.items() if k != 'png_base64'}
            return {
                'isError': False,
                'content': [
                    {'type': 'image', 'data': png_b64, 'mimeType': 'image/png'},
                    {'type': 'text', 'text': json.dumps(meta, ensure_ascii=False, indent=2)},
                ],
            }

        cleaned = {k: v for k, v in result.items() if not k.startswith('_')} if isinstance(result, dict) else result
        return {
            'isError': False,
            'content': [
                {'type': 'text', 'text': json.dumps(cleaned, ensure_ascii=False, indent=2)},
            ],
        }

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == 'pyixia://status':
            data = self.registry.backend.status()
        elif uri == 'pyixia://presets/actions':
            data = self.registry.backend.list_presets()['actions']
        elif uri == 'pyixia://presets/batch-recipe':
            data = self.registry.backend.list_presets()['batch_recipe']
        elif uri == 'pyixia://brand-kit':
            data = brand_kit.load_brand_store()
        else:
            raise KeyError(f'Unknown resource URI: {uri}')
        return {
            'contents': [
                {
                    'uri': uri,
                    'mimeType': 'application/json',
                    'text': json.dumps(data, ensure_ascii=False, indent=2),
                },
            ],
        }

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
        """按 MCP stdio 规范以换行分隔的 JSON-RPC 2.0 行协议运行。"""
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as err:
                reply = _jsonrpc_error(None, -32700, f'Parse error: {err}')
            else:
                reply = self.handle_message(msg)
            if reply is not None:
                out.write(json.dumps(reply, ensure_ascii=False) + '\n')
                out.flush()


def generate_mcp_client_config(config: AgentConfig, python_bin: str | None = None) -> dict[str, Any]:
    """生成可直接粘贴进 Claude Desktop / Cursor / Antigravity 等宿主的 MCP 配置。"""
    bundled_shim = REPO_ROOT / 'bin' / 'pyixia-mcp'
    if not bundled_shim.is_file():
        bundled_shim = REPO_ROOT.parent / 'MacOS' / 'pyixia-mcp'
    if bundled_shim.is_file():
        stdio_entry: dict[str, Any] = {'command': str(bundled_shim)}
    else:
        py = python_bin or sys.executable
        stdio_entry = {
            'command': py,
            'args': ['-m', 'agent', 'mcp'],
            'cwd': str(REPO_ROOT),
        }
    return {
        'stdio_config': {
            'mcpServers': {
                'pyixia': stdio_entry,
            },
        },
        'http_config': {
            'mcpServers': {
                'pyixia-live': {
                    'url': f'http://{config.daemon_host}:{config.daemon_port}/mcp',
                    'headers': {
                        'Authorization': f'Bearer {config.daemon_token}',
                    },
                },
            },
        },
    }


def _jsonrpc_ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {'jsonrpc': '2.0', 'id': req_id, 'result': result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {'jsonrpc': '2.0', 'id': req_id, 'error': {'code': code, 'message': message}}
