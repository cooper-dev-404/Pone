"""P一下 AI 设计智能体命令行入口（mcp / serve / chat / doctor / mcp-config）。"""
from __future__ import annotations

import argparse
import json
import sys

from .config import load_config, save_config
from .daemon import AgentRuntime, build_http_server
from .mcp_server import generate_mcp_client_config


def _confirm_tool(name: str, arguments: dict, reason: str) -> bool:
    print(f'\n{name}  {reason}')
    print(json.dumps(arguments, ensure_ascii=False, indent=2))
    try:
        return input('确认执行？[y/N] ').strip().lower() in ('y', 'yes', '是')
    except (EOFError, KeyboardInterrupt):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='python3 -m agent',
        description='P一下 全能设计智能体与统一 MCP 服务（支持实时 Bridge 与无头 Headless 双模式）。',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    sub.add_parser('mcp', help='以标准 stdio MCP Server 模式启动（供 Claude/Cursor/Antigravity 等外部智能体调用）。')

    p_serve = sub.add_parser('serve', help='启动本地守护进程（同时服务 P一下.app 内置面板、/mcp HTTP 端点与 Web 控制台）。')
    p_serve.add_argument('--host', default=None, help='绑定地址（仅允许回环地址，默认 127.0.0.1）。')
    p_serve.add_argument('--port', type=int, default=None, help='监听端口（默认读取配置 18421）。')

    p_chat = sub.add_parser('chat', help='在终端启动交互式设计助手会话。')
    p_chat.add_argument('--doc', default=None, help='默认操作的源稿路径（.pcraft / .psd / 图片）。')
    p_chat.add_argument('--auto-approve', action='store_true', help='自动批准高风险操作。')

    sub.add_parser('doctor', help='检查 PhotoCraft 引擎、Bridge 连接与模型 API 配置。')
    sub.add_parser('mcp-config', help='打印外部智能体一键接入所需的 MCP 配置 JSON。')

    args = parser.parse_args(argv)
    cfg = load_config()
    save_config(cfg)  # 持久化默认 token，确保内外连接一致
    runtime = AgentRuntime(cfg)

    if args.command == 'mcp':
        runtime.mcp.serve_stdio()
        return 0

    if args.command == 'doctor':
        report = {
            'engine': runtime.backend.status(),
            'config': cfg.to_public_dict(),
            'tools_count': len(runtime.registry.list_specs()),
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.command == 'mcp-config':
        print(json.dumps(generate_mcp_client_config(cfg), ensure_ascii=False, indent=2))
        return 0

    if args.command == 'serve':
        server = build_http_server(runtime, host=args.host, port=args.port)
        host, port = server.server_address
        print(f'P一下 AI 助手服务已启动：http://{host}:{port}/', file=sys.stderr)
        print(f'外部 MCP HTTP 端点：http://{host}:{port}/mcp', file=sys.stderr)
        print(f'运行模式：{runtime.backend.status()["mode"]}', file=sys.stderr)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0

    if args.command == 'chat':
        session_id = None
        document = args.doc
        print('P一下 终端设计助手（输入 exit 退出，输入 /undo 撤销上一步）')
        while True:
            try:
                line = input('\n你> ').strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line or line.lower() in ('exit', 'quit'):
                break
            if line == '/undo':
                try:
                    restored = runtime.backend.undo_snapshot(document_path=document)
                    print(json.dumps(restored, ensure_ascii=False, indent=2))
                except (ValueError, RuntimeError, OSError) as err:
                    print(f'无法撤销：{err}')
                continue
            res = runtime.orchestrator.run_turn(
                user_message=line,
                session_id=session_id,
                context={'document_path': document} if document else None,
                auto_approve=args.auto_approve,
                confirm=_confirm_tool,
            )
            session_id = res['session_id']
            document = res.get('active_document')
            print(f'\nP一下> {res["reply"]}')
            u = res['usage']
            print(f'[用量：输入 {u["prompt_tokens"]}（缓存命中 {u["cache_hit_tokens"]}），输出 {u["completion_tokens"]}，估算 ¥{u["estimated_cost_cny"]}]')
        return 0

    return 1


if __name__ == '__main__':
    raise SystemExit(main())
