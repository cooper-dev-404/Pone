#!/usr/bin/env python3
"""P一下 智能体与统一 MCP 服务真实引擎集成测试。"""
from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from agent.bridge import BridgeClient, BridgeError  # noqa: E402
from agent.config import AgentConfig, ModelEndpoint, find_photocraft_cli  # noqa: E402
from agent.daemon import AgentRuntime, build_http_server  # noqa: E402
from agent.engine_backend import EngineBackend  # noqa: E402


PRACTICE = REPO / 'examples' / 'practice'
TEMPLATES = REPO / 'examples' / 'templates'


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def wait_tcp(port: int, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=0.3):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f'Port {port} did not become ready within {timeout}s')


class MockOpenAIServer:
    """模拟 DeepSeek（含 Prefix Cache 统计与多步工具调用）与低价开源 VLM 服务。"""

    def __init__(self, target_doc: Path):
        self.target_doc = target_doc
        self.turn_count = 0
        self.vision_calls = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get('Content-Length') or 0)
                body = json.loads(self.rfile.read(length).decode('utf-8'))
                model = body.get('model', '')
                messages = body.get('messages') or []

                # 视觉模型分支
                if 'VL' in model or 'vl' in model:
                    outer.vision_calls += 1
                    reply = {
                        'id': 'chatcmpl-vlm-1',
                        'model': model,
                        'choices': [{
                            'index': 0,
                            'finish_reason': 'stop',
                            'message': {
                                'role': 'assistant',
                                'content': json.dumps({
                                    'summary': '标题位于上方，未遮挡商品主体，构图清晰。',
                                    'issues': [],
                                    'boxes': [{'label': '商品主体', 'box_1000': [200, 220, 780, 860]}],
                                }, ensure_ascii=False),
                            },
                        }],
                        'usage': {'prompt_tokens': 420, 'completion_tokens': 64},
                    }
                    self._reply_json(reply)
                    return

                # DeepSeek 主脑多步工具编排分支
                outer.turn_count += 1
                is_stream = bool(body.get('stream'))
                if outer.turn_count == 1:
                    tool_calls = [{
                        'id': 'call_1',
                        'type': 'function',
                        'function': {
                            'name': 'doc_summary',
                            'arguments': json.dumps({'document_path': str(outer.target_doc)}, ensure_ascii=False),
                        },
                    }]
                    usage = {'prompt_tokens': 1600, 'prompt_cache_hit_tokens': 0, 'completion_tokens': 48}
                    self._reply_chat(model, '', tool_calls, usage, is_stream)
                elif outer.turn_count == 2:
                    tool_calls = [
                        {
                            'id': 'call_2',
                            'type': 'function',
                            'function': {
                                'name': 'edit_text_layer',
                                'arguments': json.dumps({
                                    'document_path': str(outer.target_doc),
                                    'layer': '海报标题',
                                    'text': '双十二上新',
                                }, ensure_ascii=False),
                            },
                        },
                        {
                            'id': 'call_3',
                            'type': 'function',
                            'function': {
                                'name': 'canvas_observe',
                                'arguments': json.dumps({
                                    'document_path': str(outer.target_doc),
                                    'question': '确认标题是否遮挡商品主体',
                                    'locate_boxes': True,
                                }, ensure_ascii=False),
                            },
                        },
                    ]
                    usage = {'prompt_tokens': 2100, 'prompt_cache_hit_tokens': 1550, 'completion_tokens': 92}
                    self._reply_chat(model, '', tool_calls, usage, is_stream)
                else:
                    usage = {'prompt_tokens': 2500, 'prompt_cache_hit_tokens': 2050, 'completion_tokens': 85}
                    self._reply_chat(
                        model,
                        '已将海报标题非破坏修改为「双十二上新」，并通过视觉模型复核无遮挡，原稿已自动打快照支持一键撤销。',
                        [],
                        usage,
                        is_stream,
                    )

            def _reply_json(self, payload: dict) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _reply_chat(self, model: str, content: str, tool_calls: list, usage: dict, stream: bool) -> None:
                if not stream:
                    self._reply_json({
                        'id': f'chatcmpl-{outer.turn_count}',
                        'model': model,
                        'choices': [{
                            'index': 0,
                            'finish_reason': 'tool_calls' if tool_calls else 'stop',
                            'message': {
                                'role': 'assistant',
                                'content': content,
                                **({'tool_calls': tool_calls} if tool_calls else {}),
                            },
                        }],
                        'usage': usage,
                    })
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                if tool_calls:
                    for idx, tc in enumerate(tool_calls):
                        chunk = {
                            'model': model,
                            'choices': [{
                                'index': 0,
                                'delta': {'tool_calls': [{'index': idx, **tc}]},
                                'finish_reason': None,
                            }],
                        }
                        self.wfile.write(f'data: {json.dumps(chunk, ensure_ascii=False)}\n\n'.encode('utf-8'))
                if content:
                    chunk = {
                        'model': model,
                        'choices': [{'index': 0, 'delta': {'content': content}, 'finish_reason': None}],
                    }
                    self.wfile.write(f'data: {json.dumps(chunk, ensure_ascii=False)}\n\n'.encode('utf-8'))
                end_chunk = {
                    'model': model,
                    'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls' if tool_calls else 'stop'}],
                    'usage': usage,
                }
                self.wfile.write(f'data: {json.dumps(end_chunk, ensure_ascii=False)}\n\n'.encode('utf-8'))
                self.wfile.write(b'data: [DONE]\n\n')
                self.wfile.flush()

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.base_url = f'http://127.0.0.1:{self.server.server_address[1]}/v1'
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> 'MockOpenAIServer':
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.server.shutdown()
        self.server.server_close()


class PyixiaAgentIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = find_photocraft_cli()
        if cls.cli is None:
            raise unittest.SkipTest('未找到 PhotoCraft 0.23.1 CLI，跳过真实引擎集成测试。')

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix='pyixia-test-'))
        self.cfg = AgentConfig(daemon_token=secrets.token_hex(32))
        self.backend = EngineBackend(cli_binary=self.cli, snapshot_dir=self.tmp / 'snapshots')
        self.runtime = AgentRuntime(self.cfg, backend=self.backend)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_headless_tools_edit_verify_and_undo(self) -> None:
        work_psd = self.tmp / '产品合成.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', work_psd)
        original_bytes = work_psd.read_bytes()

        # 1. 文档精简摘要与预览渲染
        summary = self.runtime.registry.call('doc_summary', {'document_path': str(work_psd)})
        self.assertEqual(summary['width'], 960)
        self.assertEqual(summary['height'], 720)
        layer_names = [layer['name'] for layer in summary['layers']]
        self.assertIn('海报标题', layer_names)
        self.assertIn('主体曲线', layer_names)

        preview = self.runtime.registry.call('render_preview', {'document_path': str(work_psd), 'max_side': 480})
        self.assertEqual(preview['width'], 480)
        self.assertEqual(preview['height'], 360)
        self.assertGreater(preview['bytes'], 1000)

        # 2. 命令搜索（融合中文验收表 + 1,009 引擎命令）
        found = self.runtime.registry.call('command_search', {'query': '内容识别', 'limit': 10})
        self.assertTrue(found['chinese_capabilities'])
        found_cmd = self.runtime.registry.call('command_search', {'query': 'type.edit', 'limit': 10})
        self.assertTrue(any(c['id'] == 'type.edit' for c in found_cmd['engine_commands']))

        # 3. 非破坏文字修改 + 自动核验 + 快照回退
        edited = self.runtime.registry.call('edit_text_layer', {
            'document_path': str(work_psd),
            'layer': '海报标题',
            'text': '周末上新',
        })
        self.assertEqual(edited['text'], '周末上新')
        self.assertIsNotNone(edited['snapshot_id'])
        after_edit = self.runtime.registry.call('doc_summary', {'document_path': str(work_psd)})
        title_layer = next(l for l in after_edit['layers'] if l['name'] == '海报标题')
        self.assertEqual(title_layer['text']['content'], '周末上新')

        # 4. 调色（修改剪贴曲线）
        adj = self.runtime.registry.call('adjust_layer_color', {
            'document_path': str(work_psd),
            'layer': '主体曲线',
            'params': {'points': [[0, 0], [128, 160], [255, 255]]},
        })
        self.assertEqual(adj['steps_executed'], 1)

        # 5. 回退到第一次修改前的快照，原文件逐字节恢复
        undone = self.runtime.registry.call('snapshot_undo', {
            'action': 'undo',
            'snapshot_id': edited['snapshot_id'],
        })
        self.assertTrue(undone['restored'])
        self.assertEqual(work_psd.read_bytes(), original_bytes)

    def test_retouch_batch_export_and_template_batch(self) -> None:
        # 1. 内容识别填充到独立修复层
        retouch_doc = self.tmp / 'fill.pcraft'
        shutil.copy2(PRACTICE / '内容识别填充练习.pcraft', retouch_doc)
        before_layers = len(self.runtime.registry.call('doc_summary', {'document_path': str(retouch_doc)})['layers'])
        retouch_res = self.runtime.registry.call('retouch_region', {
            'document_path': str(retouch_doc),
            'rect': [620, 260, 80, 80],
            'ellipse': True,
            'feather': 2,
        })
        self.assertTrue(retouch_res['non_destructive_new_layer'])
        after_layers = len(self.runtime.registry.call('doc_summary', {'document_path': str(retouch_doc)})['layers'])
        self.assertEqual(after_layers, before_layers + 1)

        # 2. 批量画板出图 + sRGB 与尺寸校验
        export_res = self.runtime.registry.call('batch_export', {
            'sources': [str(PRACTICE / '横竖版交付.pcraft')],
            'output_dir': str(self.tmp / 'exports'),
        })
        self.assertTrue(Path(export_res['delivery_dir']).is_dir())
        self.assertEqual(export_res['manifest']['color_space'], 'sRGB')
        self.assertGreaterEqual(len(export_res['manifest']['documents'][0]['outputs']), 2)

        # 3. 模板槽位识别 + 内联数据批量套版
        tpl = TEMPLATES / '商品上新模板.pcraft'
        tpl_summary = self.runtime.registry.call('doc_summary', {'document_path': str(tpl)})
        self.assertIn('{{title}}', tpl_summary.get('template_slots', []))
        tpl_res = self.runtime.registry.call('template_batch', {
            'template_path': str(tpl),
            'rows': [{
                'name': '智能体测试款',
                'title': 'AI 套版',
                'detail': '自动交付 · 保留可编辑源稿',
                'product': str((TEMPLATES / '琥珀款.png').resolve()),
            }],
            'output_dir': str(self.tmp / 'tpl-out'),
        })
        self.assertTrue(Path(tpl_res['delivery_dir']).is_dir())
        self.assertEqual(len(tpl_res['manifest']['variants']), 1)

        # 4. 字体与链接只读诊断
        font_res = self.runtime.registry.call('check_fonts', {'document_path': str(PRACTICE / '产品合成.psd')})
        self.assertGreaterEqual(font_res['total_text_layers'], 1)
        link_res = self.runtime.registry.call('check_links', {'document_path': str(PRACTICE / '产品合成.psd')})
        self.assertEqual(link_res['broken_count'], 0)

    def test_live_tcp_bridge_hmac_handshake_and_editing(self) -> None:
        port = free_port()
        token = secrets.token_hex(32)
        proc = subprocess.Popen(
            [
                str(self.cli), 'serve',
                '--port', str(port),
                '--control-token', token,
                '--automation-read-root', str(PRACTICE),
                '--automation-write-root', str(self.tmp),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            wait_tcp(port)
            # 错误 token 必须握手失败
            bad_client = BridgeClient('127.0.0.1', port, secrets.token_hex(32))
            with self.assertRaises(BridgeError):
                bad_client.call('methods', {})
            bad_client.close()

            # 正确 token 完成 HMAC-SHA256 双向挑战握手并驱动实时会话
            bridge = BridgeClient('127.0.0.1', port, token)
            try:
                methods = bridge.call('methods', {})
                self.assertIn('engine.execute', methods)
                opened = bridge.call('doc.open', {'path': str(PRACTICE / '产品合成.psd')})
                self.assertIn('width', opened)

                live_backend = EngineBackend(cli_binary=self.cli, bridge=bridge, bridge_meta={'address': bridge.address})
                live_runtime = AgentRuntime(self.cfg, backend=live_backend)
                self.assertEqual(live_backend.status()['mode'], 'bridge')

                live_summary = live_runtime.registry.call('doc_summary', {})
                self.assertEqual(live_summary['width'], 960)
                live_preview = live_runtime.registry.call('render_preview', {'max_side': 320})
                self.assertEqual(live_preview['mode'], 'bridge')
                self.assertGreater(live_preview['bytes'], 500)

                live_runtime.registry.call('edit_text_layer', {'layer': '海报标题', 'text': '实时画布修改'})
                updated = live_runtime.registry.call('doc_summary', {})
                title = next(l for l in updated['layers'] if l['name'] == '海报标题')
                self.assertEqual(title['text']['content'], '实时画布修改')

                # 撤销实时画布修改
                live_runtime.registry.call('snapshot_undo', {'action': 'undo'})
                reverted = live_runtime.registry.call('doc_summary', {})
                title_after = next(l for l in reverted['layers'] if l['name'] == '海报标题')
                self.assertNotEqual(title_after['text']['content'], '实时画布修改')
            finally:
                bridge.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()

    def test_mcp_stdio_and_streamable_http_and_agent_orchestrator(self) -> None:
        # 1. 真实子进程测试标准 MCP stdio 协议
        env = dict(os.environ, LAYERLIGHT_CLI=str(self.cli), PYIXIA_AGENT_CONFIG=str(self.tmp / 'cfg.json'))
        mcp_proc = subprocess.Popen(
            [sys.executable, '-m', 'agent', 'mcp'],
            cwd=str(REPO),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert mcp_proc.stdin and mcp_proc.stdout
            requests = [
                {'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-03-26'}},
                {'jsonrpc': '2.0', 'method': 'notifications/initialized', 'params': {}},
                {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list', 'params': {}},
                {
                    'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call',
                    'params': {'name': 'render_preview', 'arguments': {'document_path': str(PRACTICE / '产品合成.psd'), 'max_side': 256}},
                },
                {'jsonrpc': '2.0', 'id': 4, 'method': 'resources/read', 'params': {'uri': 'pyixia://presets/actions'}},
                {'jsonrpc': '2.0', 'id': 5, 'method': 'prompts/list', 'params': {}},
            ]
            for req in requests:
                mcp_proc.stdin.write(json.dumps(req, ensure_ascii=False) + '\n')
            mcp_proc.stdin.flush()
            mcp_proc.stdin.close()

            replies = [json.loads(line) for line in mcp_proc.stdout.read().splitlines() if line.strip()]
            by_id = {r['id']: r for r in replies}
            self.assertEqual(by_id[1]['result']['serverInfo']['name'], 'pyixia-design-agent')
            self.assertEqual(len(by_id[2]['result']['tools']), 28)
            preview_blocks = by_id[3]['result']['content']
            self.assertEqual(preview_blocks[0]['type'], 'image')
            self.assertEqual(preview_blocks[0]['mimeType'], 'image/png')
            self.assertIn('当前选区 · 填充到新层', by_id[4]['result']['contents'][0]['text'])
            self.assertGreaterEqual(len(by_id[5]['result']['prompts']), 3)
        finally:
            if mcp_proc.stdout:
                mcp_proc.stdout.close()
            if mcp_proc.stderr:
                mcp_proc.stderr.close()
            mcp_proc.wait(timeout=5)

        # 2. Streamable HTTP MCP + Agent SSE 对话（配对本地 Mock DeepSeek + Qwen-VL）
        work_psd = self.tmp / 'agent_work.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', work_psd)

        with MockOpenAIServer(work_psd) as mock_llm:
            cfg = AgentConfig(
                provider_preset='deepseek',
                planner=ModelEndpoint(base_url=mock_llm.base_url, api_key='sk-test', model='deepseek-chat'),
                vision=ModelEndpoint(base_url=mock_llm.base_url, api_key='sk-test', model='Qwen/Qwen2.5-VL-72B-Instruct'),
                daemon_token=secrets.token_hex(32),
            )
            runtime = AgentRuntime(cfg, backend=self.backend)
            http_server = build_http_server(runtime, host='127.0.0.1', port=0)
            http_port = http_server.server_address[1]
            t = threading.Thread(target=http_server.serve_forever, daemon=True)
            t.start()
            try:
                base = f'http://127.0.0.1:{http_port}'
                # 未带 token 访问 /mcp 必须 401
                req_unauth = urllib.request.Request(
                    f'{base}/mcp',
                    data=b'{"jsonrpc":"2.0","id":1,"method":"ping","params":{}}',
                    headers={'Content-Type': 'application/json'},
                    method='POST',
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_unauth)
                self.assertEqual(ctx.exception.code, 401)

                auth_headers = {
                    'Content-Type': 'application/json',
                    'Authorization': f'Bearer {cfg.daemon_token}',
                }
                # 带 token 调 HTTP /mcp
                req_mcp = urllib.request.Request(
                    f'{base}/mcp',
                    data=json.dumps({'jsonrpc': '2.0', 'id': 9, 'method': 'tools/list', 'params': {}}).encode('utf-8'),
                    headers=auth_headers,
                    method='POST',
                )
                with urllib.request.urlopen(req_mcp) as resp:
                    mcp_data = json.loads(resp.read().decode('utf-8'))
                self.assertEqual(len(mcp_data['result']['tools']), 28)

                # 通过 /api/chat SSE 跑通多步 DeepSeek + Qwen-VL 真实修图闭环
                req_chat = urllib.request.Request(
                    f'{base}/api/chat',
                    data=json.dumps({
                        'message': '把海报标题改成双十二上新并帮我看一下有没有遮挡主体',
                        'context': {'document_path': str(work_psd)},
                    }, ensure_ascii=False).encode('utf-8'),
                    headers=auth_headers,
                    method='POST',
                )
                events = []
                with urllib.request.urlopen(req_chat, timeout=30) as resp:
                    raw_sse = resp.read().decode('utf-8')
                for block in raw_sse.strip().split('\n\n'):
                    lines = block.splitlines()
                    ev = next((l[6:].strip() for l in lines if l.startswith('event:')), '')
                    data_str = next((l[5:].strip() for l in lines if l.startswith('data:')), '')
                    if ev and data_str:
                        events.append((ev, json.loads(data_str)))

                event_names = [e[0] for e in events]
                self.assertIn('tool_call', event_names)
                self.assertIn('tool_result', event_names)
                self.assertIn('done', event_names)
                done_payload = next(d for e, d in events if e == 'done')
                streamed_text = ''.join(d.get('text', '') for e, d in events if e == 'delta' and d.get('kind') == 'content')
                self.assertIn('双十二上新', streamed_text)
                self.assertIn('双十二上新', done_payload.get('full_reply') or done_payload.get('reply', ''))
                self.assertGreater(done_payload['usage']['cache_hit_tokens'], 0)
                self.assertEqual(mock_llm.vision_calls, 1)

                # 核验磁盘上的真实 PSD 确实已经被非破坏修改为「双十二上新」
                final_summary = self.backend.inspect(str(work_psd))
                title_layer = next(l for l in final_summary['layers'] if l['name'] == '海报标题')
                self.assertEqual(title_layer['text']['content'], '双十二上新')
            finally:
                http_server.shutdown()
                http_server.server_close()

    def test_milestone4_generative_fill_expand_and_multivariant(self) -> None:
        import base64 as _b64

        # 1. 内容识别模式生成式填充（独立修复层 + 选区外像素一致）
        fill_doc = self.tmp / 'genfill_ca.pcraft'
        shutil.copy2(PRACTICE / '内容识别填充练习.pcraft', fill_doc)
        outside_before = self.backend.editor.pixel(fill_doc, 40, 40)
        res_ca = self.runtime.registry.call('generative_fill', {
            'document_path': str(fill_doc),
            'rect': [695, 305, 80, 56],
            'engine': 'content_aware',
        })
        self.assertEqual(res_ca['engine_used'], 'content_aware')
        self.assertEqual(self.backend.editor.pixel(fill_doc, 40, 40), outside_before)

        # 2. 外部生图编辑 API 多版本模式（/v1/images/edits multipart + 2 个带蒙版可切换版本层）
        sample_png_b64 = _b64.b64encode((PRACTICE / '精修素材.png').read_bytes()).decode('ascii')
        received_multipart = {'count': 0, 'has_mask': False}

        class MockEditHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get('Content-Length') or 0)
                raw = self.rfile.read(length)
                received_multipart['count'] += 1
                received_multipart['has_mask'] = b'name="mask"' in raw and b'name="image"' in raw
                payload = json.dumps({
                    'data': [{'b64_json': sample_png_b64}, {'b64_json': sample_png_b64}],
                }).encode('utf-8')
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        srv = ThreadingHTTPServer(('127.0.0.1', 0), MockEditHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            api_cfg = AgentConfig(
                image_gen=ModelEndpoint(
                    base_url=f'http://127.0.0.1:{srv.server_address[1]}/v1',
                    api_key='sk-img-test',
                    model='black-forest-labs/FLUX.1-Fill-dev',
                ),
            )
            api_runtime = AgentRuntime(api_cfg, backend=self.backend)
            api_doc = self.tmp / 'genfill_api.pcraft'
            shutil.copy2(PRACTICE / '内容识别填充练习.pcraft', api_doc)
            outside_api_before = self.backend.editor.pixel(api_doc, 40, 40)

            res_api = api_runtime.registry.call('generative_fill', {
                'document_path': str(api_doc),
                'rect': [680, 300, 90, 60],
                'prompt': 'clean woven fabric texture',
                'variants': 2,
                'engine': 'api',
            })
            self.assertEqual(res_api['engine_used'], 'api')
            self.assertEqual(len(res_api['variants_created']), 2)
            self.assertTrue(received_multipart['has_mask'])
            # 验证 2 个独立带蒙版图层存在且只有版本1默认可见、选区外像素保持逐一一致
            summary = self.backend.inspect(str(api_doc))
            by_name = {l['name']: l for l in summary['layers']}
            self.assertTrue(by_name['生成式填充 · 版本1']['visible'])
            self.assertTrue(by_name['生成式填充 · 版本1']['hasMask'])
            self.assertFalse(by_name['生成式填充 · 版本2']['visible'])
            self.assertTrue(by_name['生成式填充 · 版本2']['hasMask'])
            self.assertEqual(self.backend.editor.pixel(api_doc, 40, 40), outside_api_before)
        finally:
            srv.shutdown()
            srv.server_close()

        # 3. 生成式扩图（960x720 -> 1160x720）+ 快照回退恢复原尺寸
        exp_doc = self.tmp / 'expand.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', exp_doc)
        res_exp = self.runtime.registry.call('generative_expand', {
            'document_path': str(exp_doc),
            'width': 1160,
            'height': 720,
            'anchor': 'center',
            'engine': 'content_aware',
        })
        self.assertEqual(res_exp['expanded_size'], [1160, 720])
        self.assertEqual(res_exp['original_rect'], [100, 0, 960, 720])
        expanded_info = self.backend.inspect(str(exp_doc))
        self.assertEqual((expanded_info['width'], expanded_info['height']), (1160, 720))
        self.assertIn('生成式扩图 · 外延修复层', [l['name'] for l in expanded_info['layers']])
        # 快照撤销恢复 960x720
        self.runtime.registry.call('snapshot_undo', {'action': 'undo', 'snapshot_id': res_exp['snapshot_id']})
        reverted_info = self.backend.inspect(str(exp_doc))
        self.assertEqual((reverted_info['width'], reverted_info['height']), (960, 720))

    def test_matte_bridge_rechecks_version_and_recovers_pixels_under_old_masks(self):
        from unittest.mock import Mock, patch
        from agent import matte
        from agent.engine_backend import CanvasChanged

        doc = self.tmp / '旧蒙版.pcraft'
        self.backend.editor.edit(PRACTICE / '半透明边缘练习.pcraft', [
            ('layer.layerMask.hideAll', {}),
            ('layer.duplicate', {'name': matte.NAME}),
            ('layer.duplicate', {'name': matte.NAME}),
            ('layer.setProps', {'visible': False}),
        ], doc)
        original = doc.read_bytes()
        bridge = Mock(wraps=self.backend)
        bridge._should_use_bridge.return_value = True
        bridge.export_live_canvas_copy.side_effect = lambda: shutil.copy2(doc, self.tmp / 'live-copy.pcraft')
        info = self.backend.inspect(str(doc))
        bridge.inspect.side_effect = [{**info, 'revision': 4}, {**info, 'revision': 5}]
        args = {'target': 'remove_background'}
        with patch('agent.matte.agent_home', return_value=self.tmp):
            with self.assertRaises(CanvasChanged):
                matte.run(bridge, args, None, None, None)
            bridge.execute_commands.assert_not_called()
            self.assertFalse((self.tmp / 'live-copy.pcraft').exists())
            bridge.inspect.side_effect = lambda _: self.backend.inspect(str(doc))
            bridge.execute_commands.side_effect = lambda steps, **kw: self.backend.execute_commands(
                steps, document_path=str(doc), **kw)
            bridge.render_preview_png.side_effect = lambda path, **kw: self.backend.render_preview_png(
                path or str(doc), **kw)
            result = matte.run(bridge, args, None, None, None)
        self.assertEqual(result['source_layer_id'], 7)
        self.assertGreater(result['matte_review']['render_iou'], 0.96)
        visible = [l for l in self.backend.inspect(str(doc))['layers'] if l['visible']]
        self.assertEqual([l['id'] for l in visible], [result['layer_id']])
        self.backend.undo_snapshot(result['snapshot_id'])
        self.assertEqual(doc.read_bytes(), original)

    def test_matte_retries_from_original_and_checks_render_before_commit(self):
        from unittest.mock import patch
        from agent.matte import NAME

        doc = self.tmp / '重复抠图.pcraft'
        shutil.copy2(PRACTICE / '半透明边缘练习.pcraft', doc)
        registry = self.runtime.registry
        original = doc.read_bytes()
        a = registry.call('semantic_matte', {'document_path': str(doc), 'target': 'subject'})
        self.assertTrue(a['editable_mask_preserved'])
        self.assertGreater(a['matte_review']['render_iou'], 0.96)
        self.assertGreaterEqual(len(a['matte_review']['candidates']), 2)
        first = doc.read_bytes()
        b = registry.call('semantic_matte', {'document_path': str(doc), 'target': 'remove_background'})
        self.assertEqual(b['source_layer_id'], a['source_layer_id'])
        layers = self.backend.inspect(str(doc))['layers']
        self.assertEqual([l['id'] for l in layers if l['name'] == NAME and l['visible']], [b['layer_id']])
        self.backend.undo_snapshot(b['snapshot_id'])
        self.assertEqual(doc.read_bytes(), first)
        self.backend.undo_snapshot(a['snapshot_id'])
        self.assertEqual(doc.read_bytes(), original)
        with patch('agent.matte.verify_render', side_effect=ValueError('透明度错位')):
            with self.assertRaisesRegex(ValueError, '错位'):
                registry.call('semantic_matte', {'document_path': str(doc), 'target': 'subject'})
        self.assertEqual(doc.read_bytes(), original)
        self.assertFalse(self.backend.list_snapshots(str(doc)))

    def test_matte_complementary_masks_reviewed_once_and_verified_over_background(self):
        from unittest.mock import Mock, patch
        from agent.engine_backend import SRGB
        from agent.matte_review import Candidate, inspect_mask, MatteRejected
        from agent.milestone4_ops import _decode_png_to_rgba, _rgba_to_png_bytes
        from agent.model_client import ChatTurnResult

        source = self.tmp / '原片.png'
        rgb = bytearray([20, 90, 220, 255] * (128*96))
        source.write_bytes(_rgba_to_png_bytes(128, 96, rgb))
        doc = self.tmp / '带底图.pcraft'
        self.backend.editor.edit(source, [SRGB, ('layer.duplicate', {'name': '主体'})], doc)
        original = doc.read_bytes()
        layers = self.backend.inspect(str(doc))['layers']
        self.assertTrue(len(layers) == 2 and all(n['visible'] for n in layers))

        def trials(backend, root, original, args):
            result = []
            for method in ('subject', 'background'):
                pixels = rgb.copy()
                for y in range(96):
                    for x in range(128):
                        body = 16 <= x < 92 and 10 <= y < 82
                        ear = 23 <= x < 33 and 1 <= y < 10
                        tail = 92 <= x < 114 and 60 <= y < 67
                        if not (body or (ear if method == 'subject' else tail)):
                            pixels[(128*y+x)*4+3] = 0
                path = root / (method + '.png')
                png = _rgba_to_png_bytes(128, 96, pixels)
                path.write_bytes(png)
                result.append(Candidate(method, path, png, inspect_mask(128, 96, pixels)))
            return result, []

        registry = self.runtime.registry
        registry.config.vision.api_key = 'mock'
        client = Mock()
        args = {'document_path': str(doc), 'layer': layers[0]['id'], 'target': 'subject'}
        rows = [{'id': key, 'complete': True, 'clean': True, 'score': 99,
                 'reason': '缺损', 'regions': ['damage', 'damage']}
                for key in ['subject', 'background', 'union', 'intersection']]
        with patch.object(registry, 'model_client', client), patch('agent.matte.candidates_for', side_effect=trials):
            local = registry.call('semantic_matte', args)
            self.assertIsNone(local['matte_review']['combined_from'])
            self.assertEqual(len(local['matte_review']['candidates']), 2)
            client.chat.assert_not_called()
            self.backend.undo_snapshot(local['snapshot_id'])
            client.chat.return_value = ChatTurnResult(content=json.dumps(rows))
            with self.assertRaises(MatteRejected) as rejected:
                registry.call('semantic_matte', {**args, 'visual_review': True})
            self.assertEqual(len(rejected.exception.report['regions']), 2)
            self.assertEqual(doc.read_bytes(), original)
            client.chat.assert_called_once()
            client.chat.reset_mock()
            rows[2].update(score=83, regions=['intact', 'intact'], reason='保留耳朵和尾巴')
            client.chat.return_value = ChatTurnResult(content=json.dumps(rows))
            result = registry.call('semantic_matte', {**args, 'visual_review': True})
        client.chat.assert_called_once()
        review = result['matte_review']
        self.assertEqual(review['selected'], 'union')
        self.assertEqual(review['render_iou'], 1)
        self.assertEqual(tuple(review['combined_from']), ('subject', 'background'))
        self.assertEqual(len(review['differences']), 2)
        self.assertTrue(self.backend.inspect(str(doc))['layers'][-1]['visible'])
        check = self.tmp / '落稿.png'
        self.backend.editor.edit(doc, [('layer.setProps', {'layer': layers[-1]['id'], 'visible': False})], check)
        _, _, pixels = _decode_png_to_rgba(check.read_bytes())
        self.assertEqual(sum(a == 255 for a in pixels[3::4]), 76*72 + 10*9 + 22*7)
        self.backend.undo_snapshot(result['snapshot_id'])
        self.assertEqual(doc.read_bytes(), original)

    def test_matte_semantic_rejection_never_commits(self):
        from unittest.mock import Mock, patch
        from agent.model_client import ChatTurnResult, UsageStats

        doc = self.tmp / '待验收.pcraft'
        shutil.copy2(PRACTICE / '半透明边缘练习.pcraft', doc)
        original = doc.read_bytes()
        registry = self.runtime.registry
        registry.config.vision.api_key = 'mock'
        answers = [{'id': key, 'complete': False, 'clean': True, 'reason': '主体有缺损', 'score': 15}
                   for key in ['subject', 'background']]
        usage = UsageStats()
        client = Mock()
        client.chat.return_value = ChatTurnResult(content=json.dumps(answers), model='vision')
        with patch.object(registry, 'model_client', client), patch('agent.matte.agent_home', return_value=self.tmp):
            with self.assertRaisesRegex(ValueError, '主体有缺损'):
                registry.call('semantic_matte', {'document_path': str(doc), 'target': 'subject',
                                                  'visual_review': True}, usage_sink=usage)
        self.assertEqual(usage.calls, 1)
        self.assertEqual(doc.read_bytes(), original)
        self.assertFalse(self.backend.list_snapshots(str(doc)))

    def test_milestone4_matte_upscale_grade_and_brand_kit(self) -> None:
        # 1. 语义抠图输出带可编辑蒙版的独立层
        matte_doc = self.tmp / 'matte.pcraft'
        shutil.copy2(PRACTICE / '半透明边缘练习.pcraft', matte_doc)
        res_matte = self.runtime.registry.call('semantic_matte', {
            'document_path': str(matte_doc),
            'target': 'subject',
            'refine_radius': 4,
            'decontaminate': True,
        })
        self.assertTrue(res_matte['editable_mask_preserved'])
        self.assertTrue(res_matte['decontaminate_applied'])
        matte_layers = {l['name']: l for l in self.backend.inspect(str(matte_doc))['layers']}
        self.assertIn('语义主体 · 可编辑蒙版', matte_layers)
        self.assertTrue(matte_layers['语义主体 · 可编辑蒙版']['hasMask'])

        # 2. 超分辨率放大（2x Preserve Details）+ 撤销回原图
        up_doc = self.tmp / 'upscale.png'
        shutil.copy2(PRACTICE / '精修素材.png', up_doc)
        before_info = self.backend.inspect(str(up_doc))
        res_up = self.runtime.registry.call('upscale_document', {
            'document_path': str(up_doc),
            'scale': 2.0,
            'method': 'preserveDetails',
            'sharpen_amount': 35,
        })
        self.assertEqual(res_up['after_size'], [before_info['width'] * 2, before_info['height'] * 2])
        after_up = self.backend.inspect(str(up_doc))
        self.assertEqual([after_up['width'], after_up['height']], res_up['after_size'])
        self.runtime.registry.call('snapshot_undo', {'action': 'undo', 'snapshot_id': res_up['snapshot_id']})
        restored_up = self.backend.inspect(str(up_doc))
        self.assertEqual([restored_up['width'], restored_up['height']], [before_info['width'], before_info['height']])

        # 3. 智能光色调色（剪贴到商品原图的可回改调整层）
        grade_doc = self.tmp / 'grade.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', grade_doc)
        res_grade = self.runtime.registry.call('smart_relight_and_grade', {
            'document_path': str(grade_doc),
            'style': 'ecommerce_bright',
            'clip_to_layer': '商品原图',
            'strength': 0.8,
        })
        self.assertEqual(len(res_grade['layers_created']), 2)
        grade_layers = {l['name']: l for l in self.backend.inspect(str(grade_doc))['layers']}
        for lname in res_grade['layers_created']:
            self.assertIn(lname, grade_layers)
            self.assertTrue(grade_layers[lname]['clipped'])

        # 4. 品牌规范持久化记忆 + pyixia://brand-kit MCP 资源
        old_env = os.environ.get('PYIXIA_BRAND_KIT')
        os.environ['PYIXIA_BRAND_KIT'] = str(self.tmp / 'brand_kit.json')
        try:
            saved = self.runtime.registry.call('manage_brand_kit', {
                'action': 'upsert',
                'name': '山野咖啡',
                'primary_font': 'PingFang SC',
                'colors': ['#2C3E2D', '#D99B52'],
                'tone': '自然暖调极简',
                'export_sizes': ['1080x1080', '1080x1350'],
                'rules': ['主标题不超过8个字'],
            })
            self.assertEqual(saved['active_profile'], '山野咖啡')
            mcp_res = self.runtime.mcp.handle_message({
                'jsonrpc': '2.0', 'id': 99, 'method': 'resources/read',
                'params': {'uri': 'pyixia://brand-kit'},
            })
            self.assertIn('山野咖啡', mcp_res['result']['contents'][0]['text'])
            deleted = self.runtime.registry.call('manage_brand_kit', {'action': 'delete', 'name': '山野咖啡'})
            self.assertEqual(deleted['deleted'], '山野咖啡')
        finally:
            if old_env is None:
                os.environ.pop('PYIXIA_BRAND_KIT', None)
            else:
                os.environ['PYIXIA_BRAND_KIT'] = old_env

    def test_destructive_approval_gate(self) -> None:
        needs, reason = self.runtime.registry.needs_confirmation('place_generated_layer', {'prompt': 'studio light'})
        self.assertTrue(needs)
        self.assertIn('确认', reason)
        needs_api_fill, _ = self.runtime.registry.needs_confirmation(
            'generative_fill', {'rect': [0, 0, 100, 100], 'engine': 'api'},
        )
        self.assertTrue(needs_api_fill)
        needs_ca_fill, _ = self.runtime.registry.needs_confirmation(
            'generative_fill', {'rect': [0, 0, 100, 100], 'engine': 'content_aware'},
        )
        self.assertFalse(needs_ca_fill)
        needs_flat, _ = self.runtime.registry.needs_confirmation(
            'command_batch',
            {'commands': [{'id': 'layer.flattenImage', 'params': {}}]},
        )
        self.assertTrue(needs_flat)
        needs_safe, _ = self.runtime.registry.needs_confirmation('doc_summary', {})
        self.assertFalse(needs_safe)

    def test_overridden_home_path_and_cli_discovery(self) -> None:
        from unittest.mock import patch
        from agent.config import resolve_user_path

        # 独立模拟已安装的 CLI，不写入真实用户目录，也不依赖机器的安装布局。
        home = self.tmp / 'user'
        state = (home / 'Library' / 'Application Support' / 'Layerlight Workbench'
                 if sys.platform == 'darwin' else home / '.local' / 'share' / 'layerlight-workbench')
        cli = state / 'runtimes' / '0.23.1' / 'bin' / 'photocraft-cli'
        cli.parent.mkdir(parents=True)
        cli.symlink_to(self.cli)
        probe = home / 'probe'
        probe.write_text('ok', encoding='utf-8')
        with patch('agent.config.real_user_home', return_value=home), patch.dict(
            os.environ, HOME=str(self.tmp / 'fake-sandbox-home'), LAYERLIGHT_CLI='', LAYERLIGHT_HOME='',
        ):
            self.assertEqual(resolve_user_path('~/probe', must_exist=True), probe.resolve())
            self.assertEqual(find_photocraft_cli(), self.cli.resolve())
            repo_rel = resolve_user_path('examples/practice/产品合成.psd', must_exist=True)
            self.assertEqual(repo_rel, (PRACTICE / '产品合成.psd').resolve())

    def test_ssl_context_and_proxy_cert_handling(self) -> None:
        import ssl
        import urllib.error
        from agent.config import load_config
        from agent.model_client import _build_ssl_context, _format_network_error, _load_pem_blocks_safely

        ctx_verified = _build_ssl_context(verify=True)
        self.assertEqual(ctx_verified.verify_mode, ssl.CERT_REQUIRED)
        ctx_unverified = _build_ssl_context(verify=False)
        self.assertEqual(ctx_unverified.verify_mode, ssl.CERT_NONE)

        # 含异常证书块时应安全跳过，不崩溃
        bad_pem = '-----BEGIN CERTIFICATE-----\nINVALID\n-----END CERTIFICATE-----\n'
        self.assertEqual(_load_pem_blocks_safely(ctx_verified, bad_pem), 0)

        # 证书校验失败错误文案应给出可操作指引
        ssl_err = urllib.error.URLError(ssl.SSLCertVerificationError(1, 'self-signed certificate in certificate chain'))
        msg = _format_network_error('模型网络请求失败', ssl_err)
        self.assertIn('钥匙串', msg)
        self.assertIn('ssl_verify', msg)

        # 环境变量可覆盖 ssl_verify
        old_v = os.environ.get('PYIXIA_SSL_VERIFY')
        try:
            os.environ['PYIXIA_SSL_VERIFY'] = '0'
            cfg = load_config(self.tmp / 'nonexistent-ssl-cfg.json')
            self.assertFalse(cfg.ssl_verify)
        finally:
            if old_v is None:
                os.environ.pop('PYIXIA_SSL_VERIFY', None)
            else:
                os.environ['PYIXIA_SSL_VERIFY'] = old_v

    def test_desktop_bridge_protocol_and_sse_dedupe(self) -> None:
        """验证真实桌面版 P一下.app 控制协议（仅 ui.inspect + engine.execute，无 methods/batch）与 SSE 去重。"""
        import socket
        import threading
        import urllib.request
        from agent.bridge import BridgeClient, handshake_proof
        from agent.daemon import AgentRuntime, build_http_server

        token = secrets.token_hex(32)
        active_doc_path = str((self.tmp / 'live_open.psd').resolve())
        shutil.copy2(PRACTICE / '产品合成.psd', active_doc_path)
        other_doc_path = str((self.tmp / 'other_file.psd').resolve())
        shutil.copy2(PRACTICE / '产品合成.psd', other_doc_path)
        state = {'title': '新品发布', 'executed': []}

        # 启动精确模拟桌面版 apps/photocraft/src/control_server.rs + crates/ui-egui/src/control/dispatch.rs 的 TCP 服务
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv_sock.bind(('127.0.0.1', 0))
        srv_sock.listen(8)
        srv_port = srv_sock.getsockname()[1]
        stop_flag = threading.Event()

        def handle_conn(conn: socket.socket) -> None:
            with conn:
                reader = conn.makefile('rb')
                authed = False
                client_nonce = ''
                server_nonce = ''
                while not stop_flag.is_set():
                    line = reader.readline()
                    if not line:
                        break
                    msg = json.loads(line.decode('utf-8'))
                    req_id = msg.get('id')
                    method = msg.get('method')
                    params = msg.get('params') or {}
                    if not authed:
                        if method == 'auth.challenge':
                            client_nonce = str(params['clientNonce'])
                            server_nonce = secrets.token_hex(32)
                            proof = handshake_proof(token, 'server', client_nonce, server_nonce)
                            reply = {'id': req_id, 'result': {'serverNonce': server_nonce, 'serverProof': proof}}
                        elif method == 'auth':
                            expected = handshake_proof(token, 'client', client_nonce, server_nonce)
                            if params.get('proof') == expected:
                                authed = True
                                reply = {'id': req_id, 'result': {'authenticated': True}}
                            else:
                                reply = {'id': req_id, 'ok': False, 'error': 'bad proof'}
                        else:
                            reply = {'id': req_id, 'ok': False, 'error': 'unauthenticated'}
                    else:
                        if method == 'ui.inspect':
                            reply = {
                                'id': req_id,
                                'ok': True,
                                'result': {
                                    'session': {
                                        'active': 0,
                                        'documents': [{'index': 0, 'name': 'live_open.psd', 'path': active_doc_path, 'width': 960, 'height': 720, 'dirty': False, 'revision': 1}],
                                    },
                                    'document': {
                                        'name': 'live_open.psd',
                                        'path': active_doc_path,
                                        'width': 960,
                                        'height': 720,
                                        'mode': 'Rgb',
                                        'depth': 8,
                                        'selectedLayers': [5],
                                        'hasSelection': False,
                                        'layers': [{
                                            'id': 5, 'name': '海报标题', 'kind': 'type', 'visible': True, 'selected': True,
                                            'bounds': [82, 82, 289, 144],
                                            'text': {'text': state['title'], 'runs': [{'style': {'font_family': 'Noto Sans CJK SC'}}]},
                                        }],
                                    },
                                },
                            }
                        elif method == 'engine.execute':
                            cmd = params.get('command')
                            cparams = params.get('params') or {}
                            state['executed'].append((cmd, cparams))
                            if cmd == 'type.edit':
                                state['title'] = str(cparams.get('text', state['title']))
                                reply = {'id': req_id, 'ok': True, 'result': {'text': state['title']}}
                            elif cmd == 'type.info':
                                reply = {'id': req_id, 'ok': True, 'result': {'text': state['title'], 'bounds': [82, 82, 289, 144], 'warnings': []}}
                            elif cmd == 'history.undo':
                                state['title'] = '新品发布'
                                reply = {'id': req_id, 'ok': True, 'result': {'undone': True}}
                            else:
                                reply = {'id': req_id, 'ok': True, 'result': {}}
                        else:
                            # 桌面版确实没有 methods / doc.inspect / batch
                            reply = {'id': req_id, 'ok': False, 'error': f"unknown method '{method}'"}
                    conn.sendall((json.dumps(reply, ensure_ascii=False) + '\n').encode('utf-8'))

        def accept_loop() -> None:
            srv_sock.settimeout(0.2)
            while not stop_flag.is_set():
                try:
                    c, _ = srv_sock.accept()
                    threading.Thread(target=handle_conn, args=(c,), daemon=True).start()
                except TimeoutError:
                    continue
                except OSError:
                    break

        t = threading.Thread(target=accept_loop, daemon=True)
        t.start()
        try:
            client = BridgeClient('127.0.0.1', srv_port, token)
            self.assertTrue(client.ping())
            self.assertEqual(client.kind, 'desktop')

            backend = EngineBackend(cli_binary=self.cli, bridge=client, bridge_meta={'address': client.address}, snapshot_dir=self.tmp / 'desk-snaps')
            st = backend.status()
            self.assertEqual(st['mode'], 'bridge')
            self.assertEqual(st['bridge']['kind'], 'desktop')

            cfg = AgentConfig(daemon_token='test-tok')
            cfg.vision.api_key = ''  # 未配置 VLM
            rt = AgentRuntime(cfg, backend=backend)

            # 即使模型传入当前已打开文档的完整 document_path，也必须走实时 Bridge 而非 Headless 改磁盘
            edit_res = rt.registry.call('edit_text_layer', {
                'document_path': active_doc_path,
                'layer': '海报标题',
                'text': '呵呵呵',
            })
            self.assertEqual(edit_res['mode'], 'bridge')
            self.assertEqual(state['title'], '呵呵呵')

            # 撤销应通过 Bridge 实时恢复
            undo_res = backend.undo_snapshot(edit_res['snapshot_id'])
            self.assertEqual(undo_res['mode'], 'bridge')
            self.assertEqual(state['title'], '新品发布')

            # 传入未打开的其他文件路径时，仍安全走 Headless
            other_res = rt.registry.call('edit_text_layer', {
                'document_path': other_doc_path,
                'layer': '海报标题',
                'text': '离线副本',
            })
            self.assertEqual(other_res['mode'], 'headless')
            self.assertEqual(state['title'], '新品发布')

            # 启动流式 Mock DeepSeek + 本机 HTTP SSE 服务，验证：(1) 未配 VLM 不下发 canvas_observe；(2) SSE done 不重复输出已流式文本
            seen_tool_names: list[str] = []

            class StreamMockHandler(BaseHTTPRequestHandler):
                def log_message(self, format: str, *args: object) -> None:
                    return

                def do_POST(self) -> None:
                    length = int(self.headers.get('Content-Length') or 0)
                    body = json.loads(self.rfile.read(length).decode('utf-8'))
                    seen_tool_names[:] = [t['function']['name'] for t in (body.get('tools') or [])]
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
                    self.end_headers()
                    chunks = [
                        {'choices': [{'delta': {'content': '已完成'}, 'finish_reason': None}]},
                        {'choices': [{'delta': {'content': '实时修改！'}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 5}},
                    ]
                    for ch in chunks:
                        self.wfile.write(f'data: {json.dumps(ch, ensure_ascii=False)}\n\n'.encode('utf-8'))
                    self.wfile.write(b'data: [DONE]\n\n')
                    self.wfile.flush()

            mock_llm = ThreadingHTTPServer(('127.0.0.1', 0), StreamMockHandler)
            llm_port = mock_llm.server_address[1]
            threading.Thread(target=mock_llm.serve_forever, daemon=True).start()
            cfg.planner.base_url = f'http://127.0.0.1:{llm_port}/v1'
            cfg.planner.api_key = 'sk-test'
            cfg.planner.model = 'deepseek-chat'
            daemon_srv = build_http_server(rt, host='127.0.0.1', port=0)
            daemon_port = daemon_srv.server_address[1]
            threading.Thread(target=daemon_srv.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(
                    f'http://127.0.0.1:{daemon_port}/api/chat',
                    data=json.dumps({'message': '测试流式去重'}).encode('utf-8'),
                    headers={'Content-Type': 'application/json', 'Authorization': 'Bearer test-tok'},
                    method='POST',
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    sse_raw = resp.read().decode('utf-8')
                self.assertNotIn('canvas_observe', seen_tool_names)
                done_payloads = []
                cur_ev = ''
                for line in sse_raw.splitlines():
                    if line.startswith('event:'):
                        cur_ev = line[6:].strip()
                    elif line.startswith('data:') and cur_ev == 'done':
                        done_payloads.append(json.loads(line[5:].strip()))
                self.assertEqual(len(done_payloads), 1)
                self.assertEqual(done_payloads[0]['reply'], '')
            finally:
                daemon_srv.shutdown()
                daemon_srv.server_close()
                mock_llm.shutdown()
                mock_llm.server_close()
            client.close()
        finally:
            stop_flag.set()
            srv_sock.close()

    def test_phase2_selection_clean_preview_atomic_undo_persistence_and_cancel(self) -> None:
        """验证阶段 2 全部优化：画布选区复用、纯净画布预览、原子快照撤销、精简 Schema、旧轮次折叠、会话持久化、取消与诊断日志。"""
        import socket
        import threading
        import urllib.request
        from agent.bridge import BridgeClient, handshake_proof
        from agent.config import apply_planner_mode
        from agent.daemon import AgentRuntime, build_http_server
        from agent.milestone4_ops import build_rect_mask_png
        from agent.context_opt import maybe_compact_epoch

        # 1. 验证精简 Schema 与渐进披露前缀大幅压缩（渐进披露比全量 26 工具减少 >65%）
        full_tools = self.runtime.registry.openai_tools(compact=False)
        compact_tools = self.runtime.registry.openai_tools(compact=True)
        prog_tools = self.runtime.registry.openai_tools_progressive(include_vision=False)
        self.assertEqual(len(full_tools), len(compact_tools))
        self.assertLess(len(json.dumps(compact_tools, ensure_ascii=False)), len(json.dumps(full_tools, ensure_ascii=False)) * 0.82)
        self.assertLess(len(json.dumps(prog_tools, ensure_ascii=False)), len(json.dumps(full_tools, ensure_ascii=False)) * 0.35)

        # 2. 验证严格 Append-Only（低水位绝不原地改写旧消息，保护 KV-Cache）+ 达高水位时做一次纪元压缩
        msgs = [
            {'role': 'system', 'content': 'STATIC'},
            {'role': 'user', 'content': 'u1'},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': '{"layers": "' + ('X' * 900) + '"}'},
            {'role': 'user', 'content': 'u2'},
            {'role': 'tool', 'tool_call_id': 'c2', 'content': '{"layers": "' + ('Y' * 900) + '"}'},
            {'role': 'user', 'content': 'u3'},
            {'role': 'tool', 'tool_call_id': 'c3', 'content': '{"layers": "' + ('Z' * 900) + '"}'},
        ]
        snapshot_before = json.dumps(msgs, ensure_ascii=False)
        self.assertFalse(maybe_compact_epoch(msgs))  # 3 轮低水位，不得改写历史
        self.assertEqual(json.dumps(msgs, ensure_ascii=False), snapshot_before)
        # 触达高水位阈值时触发一次纪元压缩，保留最近 2 轮完整
        self.assertTrue(maybe_compact_epoch(msgs, char_threshold=1000, keep_recent_user_turns=2))
        self.assertIn('[历史纪元摘要', msgs[1]['content'])
        self.assertEqual(msgs[2]['content'], 'u2')

        # 3. 验证极速/深度模式切换
        cfg_mode = AgentConfig()
        apply_planner_mode(cfg_mode, 'deep')
        self.assertEqual(cfg_mode.planner_mode, 'deep')
        self.assertEqual(cfg_mode.planner.model, 'deepseek-reasoner')
        apply_planner_mode(cfg_mode, 'fast')
        self.assertEqual(cfg_mode.planner_mode, 'fast')
        self.assertEqual(cfg_mode.planner.model, 'deepseek-chat')

        # 4. 验证桌面 Bridge：选区复用（不覆盖套索选区）、纯净画布 PNG 预览（无工具栏）、未保存画布自动同步、原子快照撤销
        ws_dir = self.tmp / 'agent-workspace'
        ws_dir.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(32)
        sample_png = build_rect_mask_png(320, 240, (10, 10, 40, 40))
        executed_cmds: list[tuple[str, dict]] = []

        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv_sock.bind(('127.0.0.1', 0))
        srv_sock.listen(8)
        srv_port = srv_sock.getsockname()[1]
        stop_flag = threading.Event()

        def handle_conn(conn: socket.socket) -> None:
            with conn:
                reader = conn.makefile('rb')
                authed = False
                cn = sn = ''
                while not stop_flag.is_set():
                    line = reader.readline()
                    if not line:
                        break
                    msg = json.loads(line.decode('utf-8'))
                    req_id, method, params = msg.get('id'), msg.get('method'), msg.get('params') or {}
                    if not authed:
                        if method == 'auth.challenge':
                            cn = str(params['clientNonce'])
                            sn = secrets.token_hex(32)
                            reply = {'id': req_id, 'result': {'serverNonce': sn, 'serverProof': handshake_proof(token, 'server', cn, sn)}}
                        elif method == 'auth' and params.get('proof') == handshake_proof(token, 'client', cn, sn):
                            authed = True
                            reply = {'id': req_id, 'result': {'authenticated': True}}
                        else:
                            reply = {'id': req_id, 'ok': False, 'error': 'auth failed'}
                    elif method == 'ui.inspect':
                        reply = {
                            'id': req_id, 'ok': True,
                            'result': {
                                'session': {'active': 0, 'documents': [{'index': 0, 'name': '未保存草稿.pcraft', 'path': None, 'width': 320, 'height': 240, 'dirty': True, 'revision': 3}]},
                                'document': {
                                    'name': '未保存草稿.pcraft', 'path': None, 'width': 320, 'height': 240, 'mode': 'Rgb', 'depth': 8,
                                    'selectedLayers': [1], 'hasSelection': True, 'selectionBounds': [30, 40, 80, 60],
                                    'layers': [{'id': 1, 'name': '主图', 'kind': 'pixel', 'visible': True, 'selected': True}],
                                },
                            },
                        }
                    elif method == 'engine.execute':
                        cmd = str(params.get('command'))
                        cp = params.get('params') or {}
                        executed_cmds.append((cmd, cp))
                        if cmd == 'history.newSnapshot':
                            reply = {'id': req_id, 'ok': True, 'result': {'snapshot': 42, 'name': cp.get('name')}}
                        elif cmd == 'history.selectSnapshot':
                            reply = {'id': req_id, 'ok': True, 'result': {'snapshot': cp.get('snapshot'), 'restored': True}}
                        elif cmd == 'file.saveACopy':
                            out_p = Path(str(cp['path']))
                            if out_p.suffix.lower() == '.png':
                                out_p.write_bytes(sample_png)
                            else:
                                shutil.copy2(TEMPLATES / '商品上新模板.pcraft', out_p)
                            reply = {'id': req_id, 'ok': True, 'result': {'path': str(out_p)}}
                        else:
                            reply = {'id': req_id, 'ok': True, 'result': {}}
                    else:
                        reply = {'id': req_id, 'ok': False, 'error': f'unknown method {method}'}
                    conn.sendall((json.dumps(reply, ensure_ascii=False) + '\n').encode('utf-8'))

        def accept_loop() -> None:
            srv_sock.settimeout(0.2)
            while not stop_flag.is_set():
                try:
                    c, _ = srv_sock.accept()
                    threading.Thread(target=handle_conn, args=(c,), daemon=True).start()
                except TimeoutError:
                    continue
                except OSError:
                    break

        threading.Thread(target=accept_loop, daemon=True).start()
        old_sess_env = os.environ.get('PYIXIA_SESSIONS_DIR')
        old_log_env = os.environ.get('PYIXIA_DAEMON_LOG')
        os.environ['PYIXIA_SESSIONS_DIR'] = str(self.tmp / 'sessions')
        os.environ['PYIXIA_DAEMON_LOG'] = str(self.tmp / 'daemon.log')
        try:
            client = BridgeClient('127.0.0.1', srv_port, token)
            self.assertTrue(client.ping())
            backend = EngineBackend(
                cli_binary=self.cli,
                bridge=client,
                bridge_meta={'address': client.address, 'workspace_dir': str(ws_dir)},
                snapshot_dir=self.tmp / 'snaps-p2',
            )
            cfg = AgentConfig(daemon_token='p2-tok')
            rt = AgentRuntime(cfg, backend=backend)

            # A. 纯净画布预览图走 bridge_canvas（不含工具栏）
            preview = backend.render_preview_png(None, max_side=512)
            self.assertEqual(preview['mode'], 'bridge_canvas')
            self.assertFalse(preview['includes_ui_chrome'])
            self.assertEqual((preview['width'], preview['height']), (320, 240))

            # B. retouch_region 省略 rect 直接复用画布当前选区（不应覆盖调用 select.rect）
            executed_cmds.clear()
            retouch = rt.registry.call('retouch_region', {})
            self.assertTrue(retouch['used_canvas_selection'])
            self.assertEqual(retouch['rect'], [30, 40, 80, 60])
            cmd_names = [c for c, _ in executed_cmds]
            self.assertNotIn('select.rect', cmd_names)
            self.assertIn('edit.contentAwareFill', cmd_names)

            # C. 原子快照撤销应直接调用 history.selectSnapshot(42)
            undo_res = backend.undo_snapshot(retouch['snapshot_id'])
            self.assertTrue(undo_res.get('atomic_snapshot'))
            self.assertIn(('history.selectSnapshot', {'snapshot': 42}), executed_cmds)

            # D. 未保存画布也能直接 check_fonts（自动通过 file.saveACopy 同步临时副本）
            font_res = rt.registry.call('check_fonts', {})
            self.assertTrue(font_res['synced_from_live_canvas'])
            self.assertGreaterEqual(font_res['total_text_layers'], 1)

            # E. HTTP 端点：/api/variant、/api/sessions/new、/api/sessions/latest、/api/diagnostics、/api/chat/cancel
            srv = build_http_server(rt, host='127.0.0.1', port=0)
            dport = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                hdrs = {'Content-Type': 'application/json', 'Authorization': 'Bearer p2-tok'}
                def req_json(method: str, path: str, body: dict | None = None) -> dict:
                    data = json.dumps(body).encode('utf-8') if body is not None else None
                    r = urllib.request.Request(f'http://127.0.0.1:{dport}{path}', data=data, headers=hdrs, method=method)
                    with urllib.request.urlopen(r, timeout=10) as resp:
                        return json.loads(resp.read().decode('utf-8'))

                var_res = req_json('POST', '/api/variant', {'variants': ['版本1', '版本2'], 'active': '版本2'})
                self.assertEqual(var_res['active_variant'], '版本2')

                new_sess = req_json('POST', '/api/sessions/new', {})
                self.assertTrue(new_sess['session_id'].startswith('sess-'))
                latest = req_json('GET', '/api/sessions/latest')
                self.assertEqual(latest['session_id'], new_sess['session_id'])

                diag = req_json('GET', '/api/diagnostics')
                self.assertIn('runtime initialized', diag['log_tail'])
                self.assertEqual(diag['status']['mode'], 'bridge')

                cancel_res = req_json('POST', '/api/chat/cancel', {'session_id': new_sess['session_id']})
                self.assertIn('cancelled', cancel_res)
            finally:
                srv.shutdown()
                srv.server_close()
            client.close()
        finally:
            stop_flag.set()
            srv_sock.close()
            if old_sess_env is None:
                os.environ.pop('PYIXIA_SESSIONS_DIR', None)
            else:
                os.environ['PYIXIA_SESSIONS_DIR'] = old_sess_env
            if old_log_env is None:
                os.environ.pop('PYIXIA_DAEMON_LOG', None)
            else:
                os.environ['PYIXIA_DAEMON_LOG'] = old_log_env

    def test_context_engineering_v2_progressive_dsl_offload_and_self_heal(self) -> None:
        """验证 Context Engineering v2：紧凑图层 DSL（省 >60%）、大结果卸载、渐进披露 run_tool 审批门禁、前缀冻结不变性与报错模糊自愈。"""
        from agent.context_opt import (
            build_inline_canvas_outline,
            compact_json,
            enrich_tool_error,
            format_layer_tree_dsl,
            offload_large_tool_result,
        )

        # 1. 复杂多画板模板图层树 DSL 比原始 JSON 减少 >60% 字符数
        tpl_summary = self.backend.inspect(str(TEMPLATES / '商品上新模板.pcraft'))
        raw_json_len = len(json.dumps(tpl_summary['layers'], ensure_ascii=False))
        dsl_text = format_layer_tree_dsl(tpl_summary['layers'])
        self.assertLess(len(dsl_text), raw_json_len * 0.45)
        outline, fp = build_inline_canvas_outline(tpl_summary, revision=7, max_layers=30)
        self.assertIn('rev=7', outline)
        self.assertIn('rev=7', fp)

        # 2. 观察外置卸载：超大 JSON 落盘到 Agent/offload/ 并仅返回精简摘要
        old_offload = os.environ.get('PYIXIA_OFFLOAD_DIR')
        os.environ['PYIXIA_OFFLOAD_DIR'] = str(self.tmp / 'offload')
        try:
            huge = {
                'delivery_dir': '/tmp/out',
                'manifest': {'files': [f'banner_{i}.png' for i in range(120)], 'warnings': []},
                'extra': 'A' * 3000,
            }
            slim = offload_large_tool_result('batch_export', huge, threshold=600)
            self.assertTrue(slim.get('offloaded'))
            self.assertEqual(slim.get('exported_files_count'), 120)
            self.assertTrue(Path(slim['artifact_path']).is_file())
            self.assertLess(len(compact_json(slim)), 900)
        finally:
            if old_offload is None:
                os.environ.pop('PYIXIA_OFFLOAD_DIR', None)
            else:
                os.environ['PYIXIA_OFFLOAD_DIR'] = old_offload

        # 3. 报错自愈提示：图层名拼写偏差时自动附带模糊匹配候选名
        healed = enrich_tool_error(
            'edit_text_layer',
            'layer not found',
            args={'layer': '海报标'},
            layer_names=['海报标题', '商品原图', '主体曲线', '新背景'],
        )
        self.assertIn('海报标题', healed.get('available_layers', []))
        self.assertIn('hint', healed)

        # 4. 渐进披露 describe_tool + run_tool 完整闭环（含对高风险专业工具的审批拦截）
        desc = self.runtime.registry.describe_tools(['check_fonts', 'batch_export', 'nonexistent_tool'])
        self.assertIn('check_fonts', desc['tools'])
        self.assertIn('batch_export', desc['tools'])
        self.assertIn('nonexistent_tool', desc['unknown_tools'])

        # 模拟 LLM 在一轮内先调 describe_tool，再通过 run_tool 调 check_fonts，验证冻结前缀哈希在每步完全一致
        seen_tool_lists: list[list[str]] = []
        step_counter = {'n': 0}
        psd_path = str(PRACTICE / '产品合成.psd')

        class ProgMockHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get('Content-Length') or 0)
                body = json.loads(self.rfile.read(length).decode('utf-8'))
                seen_tool_lists.append([t['function']['name'] for t in (body.get('tools') or [])])
                step_counter['n'] += 1
                if step_counter['n'] == 1:
                    resp_obj = {
                        'model': 'deepseek-chat',
                        'choices': [{
                            'finish_reason': 'tool_calls',
                            'message': {
                                'role': 'assistant',
                                'content': '',
                                'tool_calls': [{
                                    'id': 'tc-1',
                                    'type': 'function',
                                    'function': {'name': 'run_tool', 'arguments': json.dumps({'name': 'check_fonts', 'arguments': {'document_path': psd_path}})},
                                }],
                            },
                        }],
                        'usage': {'prompt_tokens': 1200, 'prompt_cache_hit_tokens': 0, 'completion_tokens': 30},
                    }
                else:
                    resp_obj = {
                        'model': 'deepseek-chat',
                        'choices': [{
                            'finish_reason': 'stop',
                            'message': {'role': 'assistant', 'content': '字体体检完成，无缺失字体。'},
                        }],
                        'usage': {'prompt_tokens': 1350, 'prompt_cache_hit_tokens': 1180, 'completion_tokens': 18},
                    }
                raw = json.dumps(resp_obj, ensure_ascii=False).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        mock_srv = ThreadingHTTPServer(('127.0.0.1', 0), ProgMockHandler)
        mport = mock_srv.server_address[1]
        threading.Thread(target=mock_srv.serve_forever, daemon=True).start()
        try:
            cfg = AgentConfig(daemon_token='ce-v2-tok')
            cfg.planner.base_url = f'http://127.0.0.1:{mport}/v1'
            cfg.planner.api_key = 'sk-test'
            cfg.vision.api_key = ''
            cfg.compact_tool_schemas = True
            rt = AgentRuntime(cfg, backend=self.backend)
            out = rt.orchestrator.run_turn('检查字体', context={'document_path': psd_path})
            self.assertEqual(len(seen_tool_lists), 2)
            # 两步工具列表字节完全一致（KV-Cache 零击穿）且仅为精简常驻工具（含 run_tool / describe_tool）
            self.assertEqual(seen_tool_lists[0], seen_tool_lists[1])
            self.assertLessEqual(len(seen_tool_lists[0]), 12)
            self.assertIn('run_tool', seen_tool_lists[0])
            self.assertIn('describe_tool', seen_tool_lists[0])
            self.assertEqual(out['tool_trace'][0]['tool'], 'check_fonts')
            self.assertTrue(out['tool_trace'][0]['ok'])
            self.assertTrue(out['context_stats']['prefix_hash'])
        finally:
            mock_srv.shutdown()
            mock_srv.server_close()

    def test_generative_fill_guard_generations_fallback_and_desktop_rollback(self) -> None:
        """回归验证：1) 未配生图 Key 拒绝用内容识别画新主体；2) /v1/images/edits 404 自动回退 /v1/images/generations；3) 桌面 Bridge 中途失败自动快照回滚。"""
        import base64 as _b64
        from agent.config import migrate_retired_models, share_same_provider_keys
        from agent.tools_registry import _detect_image_ext, _is_removal_prompt

        # 0. 同供应商自动复用 Key + 下线旧模型自动平滑迁移
        cfg_share = AgentConfig(
            planner=ModelEndpoint(base_url='https://api.deepseek.com/v1', api_key='sk-ds', model='deepseek-chat'),
            vision=ModelEndpoint(base_url='https://api.siliconflow.cn/v1', api_key='', model='Qwen/Qwen2.5-VL-72B-Instruct'),
            image_gen=ModelEndpoint(base_url='https://api.siliconflow.cn/v1', api_key='sk-sf-shared', model='black-forest-labs/FLUX.1-schnell'),
        )
        migrate_retired_models(cfg_share)
        share_same_provider_keys(cfg_share)
        self.assertEqual(cfg_share.vision.api_key, 'sk-sf-shared')
        self.assertEqual(cfg_share.vision.model, 'Qwen/Qwen3-VL-30B-A3B-Instruct')
        self.assertEqual(cfg_share.image_gen.model, 'Kwai-Kolors/Kolors')
        self.assertEqual(_detect_image_ext(b'\xff\xd8\xff\xe0hello'), '.jpg')
        self.assertEqual(_detect_image_ext(b'\x89PNG\r\n\x1a\n'), '.png')

        # 1. 提示词意图识别
        self.assertFalse(_is_removal_prompt('一棵装饰好的圣诞树'))
        self.assertFalse(_is_removal_prompt('将主体换成圣诞树'))
        self.assertFalse(_is_removal_prompt('移除相机并换成圣诞树'))
        self.assertTrue(_is_removal_prompt('移除画面中的杂物'))
        self.assertTrue(_is_removal_prompt('remove watermark'))
        self.assertTrue(_is_removal_prompt(''))

        # 2. 未配 image_gen 时请求生成新物体，必须报错且画布图层数不变（不落空层/不涂抹背景）
        guard_doc = self.tmp / 'guard_xmas.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', guard_doc)
        before_layers = [l['name'] for l in self.backend.inspect(str(guard_doc))['layers']]
        with self.assertRaises(ValueError) as ctx:
            self.runtime.registry.call('generative_fill', {
                'document_path': str(guard_doc),
                'rect': [260, 120, 440, 460],
                'prompt': '一棵装饰好的圣诞树',
                'engine': 'auto',
            })
        self.assertIn('image_gen', str(ctx.exception))
        after_layers = [l['name'] for l in self.backend.inspect(str(guard_doc))['layers']]
        self.assertEqual(after_layers, before_layers)

        # 纯去杂物提示词仍可走内容识别填充
        rem_doc = self.tmp / 'guard_remove.pcraft'
        shutil.copy2(PRACTICE / '内容识别填充练习.pcraft', rem_doc)
        res_rem = self.runtime.registry.call('generative_fill', {
            'document_path': str(rem_doc),
            'rect': [695, 305, 80, 56],
            'prompt': '移除画面中的小杂物',
            'engine': 'auto',
        })
        self.assertEqual(res_rem['engine_used'], 'content_aware')

        # 3. 开源生图供应商（如硅基流动 FLUX.1-schnell）无 /v1/images/edits 时自动回退 /v1/images/generations
        sample_png_b64 = _b64.b64encode((PRACTICE / '精修素材.png').read_bytes()).decode('ascii')
        seen_paths: list[str] = []

        class GenOnlyHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get('Content-Length') or 0)
                _ = self.rfile.read(length)
                seen_paths.append(self.path)
                if self.path.endswith('/images/edits'):
                    body = b'{"error": "endpoint not found"}'
                    self.send_response(HTTPStatus.NOT_FOUND)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                payload = json.dumps({'images': [{'b64_json': sample_png_b64}]}).encode('utf-8')
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        srv = ThreadingHTTPServer(('127.0.0.1', 0), GenOnlyHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            gen_cfg = AgentConfig(
                image_gen=ModelEndpoint(
                    base_url=f'http://127.0.0.1:{srv.server_address[1]}/v1',
                    api_key='sk-siliconflow-test',
                    model='black-forest-labs/FLUX.1-schnell',
                ),
            )
            gen_rt = AgentRuntime(gen_cfg, backend=self.backend)
            gen_doc = self.tmp / 'genfill_fallback_gen.pcraft'
            shutil.copy2(PRACTICE / '内容识别填充练习.pcraft', gen_doc)
            outside_before = self.backend.editor.pixel(gen_doc, 40, 40)
            res_gen = gen_rt.registry.call('generative_fill', {
                'document_path': str(gen_doc),
                'rect': [680, 300, 90, 60],
                'prompt': 'decorated christmas tree with warm lights',
                'engine': 'auto',
            })
            self.assertEqual(res_gen['engine_used'], 'api')
            self.assertEqual(res_gen['api_mode'], 'generations')
            self.assertEqual(seen_paths, ['/v1/images/edits', '/v1/images/generations'])
            self.assertEqual(self.backend.editor.pixel(gen_doc, 40, 40), outside_before)
            by_name = {l['name']: l for l in self.backend.inspect(str(gen_doc))['layers']}
            self.assertIn('生成式填充 · 版本1', by_name)
            self.assertTrue(by_name['生成式填充 · 版本1']['hasMask'])
        finally:
            srv.shutdown()
            srv.server_close()

        # 4. 桌面 Bridge 顺序执行中途失败时自动回滚快照，不残留空图层
        calls: list[tuple[str, dict[str, Any]]] = []

        class FailingDesktopBridge:
            kind = 'desktop'
            workspace_dir = None

            def ping(self) -> bool:
                return True

            def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
                params = params or {}
                if method == 'ui.inspect':
                    return {'document': {'name': '测试稿.psd'}}
                if method == 'engine.execute':
                    cmd = str(params.get('command'))
                    cparams = dict(params.get('params') or {})
                    calls.append((cmd, cparams))
                    if cmd == 'history.newSnapshot':
                        return {'snapshot': 99}
                    if cmd == 'edit.contentAwareFill':
                        raise RuntimeError('nothing to sample from')
                    return {'ok': True}
                return {}

        b = EngineBackend()
        b._bridge = FailingDesktopBridge()  # type: ignore[assignment]
        b._mode = 'bridge'
        with self.assertRaises(RuntimeError):
            b.execute_commands(
                [
                    ('layer.new.layer', {'name': '生成式填充 · 内容识别层'}),
                    ('select.rect', {'x': 0, 'y': 0, 'width': 960, 'height': 720}),
                    ('edit.contentAwareFill', {'output': 'current'}),
                ],
                snapshot_label='测试回滚',
            )
        executed_cmd_names = [c for c, _ in calls]
        self.assertIn('history.newSnapshot', executed_cmd_names)
        self.assertEqual(executed_cmd_names[-1], 'history.selectSnapshot')
        self.assertEqual(calls[-1][1], {'snapshot': 99})
        self.assertEqual(len(b._snapshots), 0)

        # 5. 桌面 Bridge `file.placeEmbedded` 自动转为 capability-scoped `app.open` + 复制粘贴 + 智能对象 + 缩放
        place_ws = self.tmp / 'place-ws'
        place_ws.mkdir(parents=True, exist_ok=True)
        place_asset = place_ws / 'tree.png'
        shutil.copy2(PRACTICE / '精修素材.png', place_asset)
        place_events: list[tuple[str, Any]] = []

        class PlacingDesktopBridge:
            kind = 'desktop'
            workspace_dir = str(place_ws)

            def ping(self) -> bool:
                return True

            def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
                params = params or {}
                if method == 'app.open':
                    self.open_asset = params['path']
                if method == 'engine.execute' and params.get('command') == 'file.close':
                    self.open_asset = None
                if method == 'ui.inspect' and getattr(self, 'open_asset', None):
                    return {'document': {'path': self.open_asset}}
                if method == 'ui.inspect':
                    return {'document': {'name': '测试稿.psd'}}
                if method == 'engine.execute':
                    cmd = str(params.get('command'))
                    place_events.append((cmd, dict(params.get('params') or {})))
                    if cmd == 'file.placeEmbedded':
                        raise AssertionError('桌面 Bridge 不应直接调用被禁用的 engine.execute(file.placeEmbedded)')
                    if cmd == 'select.deselect':
                        raise RuntimeError('command `select.deselect` is not available right now: no selection')
                    if cmd == 'history.newSnapshot':
                        return {'snapshot': 101}
                    return {'ok': True}
                place_events.append((method, dict(params)))
                return {'ok': True}

        b2 = EngineBackend()
        b2._bridge = PlacingDesktopBridge()  # type: ignore[assignment]
        b2._bridge_meta = {'workspace_dir': str(place_ws)}
        b2._mode = 'bridge'
        b2.execute_commands(
            [
                ('file.placeEmbedded', {'path': str(place_asset), 'center': [480.0, 360.0], 'scale': 55.0, 'smartObject': True}),
                ('layer.layerMask.revealSelection', {}),
                ('select.deselect', {}),
                ('layer.setProps', {'name': '生成式填充 · 版本1', 'visible': True}),
            ],
            snapshot_label='置入测试',
        )
        seq = [name for name, _ in place_events]
        self.assertEqual(
            seq,
            [
                'history.newSnapshot',
                'app.open',
                'select.all',
                'edit.copy',
                'file.close',
                'channel.target.composite',
                'edit.paste',
                'layer.smartObjects.convertToSmartObject',
                'edit.transform',
                'layer.layerMask.revealSelection',
                'select.deselect',
                'layer.setProps',
            ],
        )
        paste_ev_params = next(p for name, p in place_events if name == 'edit.paste')
        self.assertEqual(paste_ev_params.get('target'), 'pixels')
        self.assertNotIn('as', paste_ev_params)

        # 6. 单轮防循环熔断：同一轮内若 LLM 在第一次生图成功后再次调用 generative_fill，必须直接拦截不再调 API
        loop_doc = self.tmp / 'loop_guard.pcraft'
        shutil.copy2(PRACTICE / '内容识别填充练习.pcraft', loop_doc)
        loop_step = {'n': 0, 'img_calls': 0}

        class LoopMockHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get('Content-Length') or 0)
                _ = self.rfile.read(length)
                if self.path.endswith('/images/generations') or self.path.endswith('/images/edits'):
                    loop_step['img_calls'] += 1
                    body = json.dumps({'images': [{'b64_json': sample_png_b64}]}).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                loop_step['n'] += 1
                if loop_step['n'] in (1, 2):
                    resp_obj = {
                        'model': 'deepseek-chat',
                        'choices': [{
                            'finish_reason': 'tool_calls',
                            'message': {
                                'role': 'assistant',
                                'content': '',
                                'tool_calls': [{
                                    'id': f'tc-loop-{loop_step["n"]}',
                                    'type': 'function',
                                    'function': {
                                        'name': 'run_tool',
                                        'arguments': json.dumps({
                                            'name': 'generative_fill',
                                            'arguments': {
                                                'document_path': str(loop_doc),
                                                'rect': [680, 300, 90, 60],
                                                'prompt': 'decorated christmas tree',
                                                'engine': 'api',
                                            },
                                        }),
                                    },
                                }],
                            },
                        }],
                        'usage': {'prompt_tokens': 500, 'prompt_cache_hit_tokens': 400, 'completion_tokens': 25},
                    }
                else:
                    resp_obj = {
                        'model': 'deepseek-chat',
                        'choices': [{
                            'finish_reason': 'stop',
                            'message': {'role': 'assistant', 'content': '已完成生成并保留唯一版本图层。'},
                        }],
                        'usage': {'prompt_tokens': 600, 'prompt_cache_hit_tokens': 500, 'completion_tokens': 20},
                    }
                raw = json.dumps(resp_obj, ensure_ascii=False).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        loop_srv = ThreadingHTTPServer(('127.0.0.1', 0), LoopMockHandler)
        threading.Thread(target=loop_srv.serve_forever, daemon=True).start()
        try:
            lport = loop_srv.server_address[1]
            lcfg = AgentConfig(
                planner=ModelEndpoint(base_url=f'http://127.0.0.1:{lport}/v1', api_key='sk-ds', model='deepseek-chat'),
                vision=ModelEndpoint(base_url='', api_key='', model=''),
                image_gen=ModelEndpoint(base_url=f'http://127.0.0.1:{lport}/v1', api_key='sk-img', model='Kwai-Kolors/Kolors'),
            )
            lrt = AgentRuntime(lcfg, backend=self.backend)
            out = lrt.orchestrator.run_turn('将主体换成圣诞树', context={'document_path': str(loop_doc)}, auto_approve=True)
            self.assertEqual(loop_step['img_calls'], 1)
            self.assertEqual(len(out['tool_trace']), 2)
            self.assertTrue(out['tool_trace'][0]['ok'])
            self.assertFalse(out['tool_trace'][1]['ok'])
            self.assertTrue(out['tool_trace'][1].get('blocked'))
        finally:
            loop_srv.shutdown()
            loop_srv.server_close()

        # 7. 中断审批防 400 损坏：悬空 tool_calls 必须自动补齐取消响应，保证下一轮对话不断裂
        from agent.orchestrator import _close_dangling_tool_calls
        dangling_msgs: list[dict[str, Any]] = [
            {'role': 'system', 'content': 'sys'},
            {'role': 'user', 'content': '换圣诞树'},
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': 'call_aborted_1', 'type': 'function', 'function': {'name': 'generative_fill', 'arguments': '{}'}}],
            },
        ]
        self.assertTrue(_close_dangling_tool_calls(dangling_msgs))
        self.assertEqual(dangling_msgs[-1]['role'], 'tool')
        self.assertEqual(dangling_msgs[-1]['tool_call_id'], 'call_aborted_1')
        self.assertFalse(_close_dangling_tool_calls(dangling_msgs))

        # 8. 大主体纯文生图自动抠图（无方框底）+ 同名图层自动递增防冲突
        cut_doc = self.tmp / 'cutout_subject.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', cut_doc)
        srv2 = ThreadingHTTPServer(('127.0.0.1', 0), GenOnlyHandler)
        threading.Thread(target=srv2.serve_forever, daemon=True).start()
        try:
            sf_cfg = AgentConfig(
                image_gen=ModelEndpoint(
                    base_url=f'http://127.0.0.1:{srv2.server_address[1]}/v1',
                    api_key='sk-sf',
                    model='Kwai-Kolors/Kolors',
                ),
            )
            sf_rt = AgentRuntime(sf_cfg, backend=self.backend)
            r1 = sf_rt.registry.call('generative_fill', {
                'document_path': str(cut_doc),
                'rect': [240, 120, 440, 420],
                'prompt': '一棵装饰好的圣诞树',
                'engine': 'api',
            })
            self.assertTrue(r1['auto_cutout'])
            self.assertIn(r1['cutout_mode'], ('corner_flood_alpha', 'soft_vignette_alpha', 'existing_alpha'))
            self.assertEqual(r1['active_variant'], '生成式填充 · 版本1')
            r2 = sf_rt.registry.call('generative_fill', {
                'document_path': str(cut_doc),
                'rect': [240, 120, 440, 420],
                'prompt': '一只可爱的猫咪',
                'engine': 'api',
            })
            self.assertEqual(r2['active_variant'], '生成式填充 · 版本1 (2)')
            by_name = {l['name']: l for l in self.backend.inspect(str(cut_doc))['layers']}
            self.assertIn('生成式填充 · 版本1', by_name)
            self.assertIn('生成式填充 · 版本1 (2)', by_name)
            self.assertFalse(_bounds_collapsed_check := (r1.get('layer_bounds') is not None and r1['layer_bounds'][2] < 32))

            # 9. 一键 place_generated_layer（同时隐藏旧主体 + 避开剪贴蒙版组 + 位于标题下方 + 前置透明 Alpha 抠底）+ 报错自愈精准提示
            from agent.context_opt import enrich_tool_error
            from agent.tools_registry import _bounds_collapsed, _safe_insert_anchor_layer

            self.assertTrue(_bounds_collapsed([509, 509, 6, 6], 440, 420))
            self.assertFalse(_bounds_collapsed([240, 120, 400, 400], 440, 420))
            so_err = enrich_tool_error(
                'semantic_matte',
                'command `layer.removeBackground` is not available right now: the layer is a Smart Object layer, not a pixel layer',
                args={'layer': '圣诞树'},
                layer_names=['海报标题', '主体曲线', '商品原图', '新背景'],
            )
            self.assertNotIn('available_layers', so_err)
            self.assertIn('layer.rasterize.layer', so_err.get('hint', ''))

            one_shot_doc = self.tmp / 'one_shot_tree.psd'
            shutil.copy2(PRACTICE / '产品合成.psd', one_shot_doc)
            pre_layers = self.backend.inspect(str(one_shot_doc))['layers']
            anchor_id = _safe_insert_anchor_layer(pre_layers)
            # 锚点应落在主体曲线（非文字层顶），使新层位于海报标题之下且脱离主体曲线的剪贴蒙版
            anchor_entry = next(l for l in pre_layers if l['id'] == anchor_id)
            self.assertEqual(anchor_entry['name'], '主体曲线')

            r_place = sf_rt.registry.call('place_generated_layer', {
                'document_path': str(one_shot_doc),
                'prompt': '一棵装饰好的圣诞树',
                'layer_name': '圣诞树',
                'hide_layer': '商品原图',
                'remove_background': True,
            })
            self.assertTrue(r_place['auto_cutout'])
            self.assertIn(r_place['cutout_mode'], ('corner_flood_alpha', 'soft_vignette_alpha', 'existing_alpha'))
            self.assertFalse(_bounds_collapsed(r_place['layer_bounds'], 440, 420))
            after_layers = self.backend.inspect(str(one_shot_doc))['layers']
            names_order = [l['name'] for l in after_layers]
            by_name2 = {l['name']: l for l in after_layers}
            self.assertFalse(by_name2['商品原图']['visible'])
            self.assertIn('圣诞树', by_name2)
            self.assertFalse(bool(by_name2['圣诞树'].get('clipped')))
            self.assertLess(names_order.index('海报标题'), names_order.index('圣诞树'))
            self.assertLess(names_order.index('圣诞树'), names_order.index('主体曲线'))
        finally:
            srv2.shutdown()
            srv2.server_close()

    def test_pre_matte_doom_loop_budget_and_intra_turn_compaction(self):
        """回归验证：1) 前置 RGBA 抠底与兜底；2) 桌面端置入零选区零变换；3) 死循环熔断；4) 轮内工作记忆压缩；5) 配置步数自动迁移。"""
        from agent.config import load_config, save_config
        from agent.context_opt import maybe_compact_intra_turn
        from agent.milestone4_ops import _decode_png_to_rgba, _rgba_to_png_bytes, prepare_subject_rgba_png
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator

        # 1. prepare_subject_rgba_png：白底主体抠底 / 全白图柔和兜底 / 原生透明保持
        w, h = 100, 100
        rgba = bytearray([255, 255, 255, 255] * (w * h))
        for y in range(18, 86):
            half = int((y - 18) * 0.42) + 4
            for x in range(max(0, 50 - half), min(w, 50 + half)):
                i = (y * w + x) * 4
                rgba[i:i + 4] = bytes([30, 130, 55, 255])
        tree_png = _rgba_to_png_bytes(w, h, rgba)
        out_png, meta = prepare_subject_rgba_png(tree_png, 160, 160, remove_bg=True)
        ow, oh, orgba = _decode_png_to_rgba(out_png)
        self.assertEqual((ow, oh), (160, 160))
        self.assertEqual(meta['cutout_mode'], 'corner_flood_alpha')
        self.assertEqual(orgba[3], 0)
        self.assertEqual(orgba[(80 * ow + 80) * 4 + 3], 255)

        solid_png = _rgba_to_png_bytes(64, 64, bytearray([250, 250, 250, 255] * (64 * 64)))
        out_solid, meta_solid = prepare_subject_rgba_png(solid_png, 96, 96, remove_bg=True)
        _, _, orgba_s = _decode_png_to_rgba(out_solid)
        self.assertEqual(meta_solid['cutout_mode'], 'soft_vignette_alpha')
        self.assertEqual(orgba_s[3], 0)
        self.assertEqual(orgba_s[(48 * 96 + 48) * 4 + 3], 255)

        out_existing, meta_existing = prepare_subject_rgba_png(out_png, 160, 160, remove_bg=True)
        self.assertEqual(meta_existing['cutout_mode'], 'existing_alpha')
        self.assertTrue(len(out_existing) > 100)

        # 2. 桌面 Bridge 置入零魔棒/零选区/零自由变换命令验证
        ws_dir = self.tmp / 'desktop_ws_zero_sel'
        ws_dir.mkdir(exist_ok=True)
        recorded_cmds: list[str] = []

        class FakeDesktopBridge:
            kind = 'desktop'

            def ping(self) -> bool:
                return True

            def workspace_dir(self):
                return ws_dir

            def call(self, method: str, params: dict[str, Any] | None = None):
                p = params or {}
                if method == 'app.open':
                    self.open_asset = params['path']
                if method == 'engine.execute' and params.get('command') == 'file.close':
                    self.open_asset = None
                if method == 'ui.inspect' and getattr(self, 'open_asset', None):
                    return {'document': {'path': self.open_asset}}
                if method == 'ui.inspect':
                    return {
                        'document': {'name': '产品合成.psd', 'width': 800, 'height': 600, 'path': str(self.tmp_doc)},
                        'layers': [
                            {'id': 1, 'name': '海报标题', 'kind': 'text', 'visible': True},
                            {'id': 2, 'name': '主体曲线', 'kind': 'adjustment', 'visible': True, 'clipped': True},
                            {'id': 3, 'name': '商品原图', 'kind': 'pixel', 'visible': True},
                            {'id': 4, 'name': '新背景', 'kind': 'pixel', 'visible': True},
                        ],
                    }
                if method == 'app.open':
                    recorded_cmds.append('app.open')
                    return {'ok': True}
                if method == 'engine.execute':
                    cmd = str(p.get('command') or '')
                    recorded_cmds.append(cmd)
                    return {'ok': True}
                return {'ok': True}

        bridge = FakeDesktopBridge()
        bridge.tmp_doc = str(PRACTICE / '产品合成.psd')
        desktop_backend = EngineBackend(bridge=bridge, bridge_meta={'workspace_dir': str(ws_dir)})  # type: ignore[arg-type]

        class StubImageClient:
            def generate_image(self, prompt: str, *, size: str = '1024x1024') -> bytes:
                return tree_png

        rt_desk = AgentRuntime(AgentConfig(), backend=desktop_backend)
        rt_desk.model_client = StubImageClient()  # type: ignore[assignment]
        rt_desk.registry.model_client = rt_desk.model_client
        res_desk = rt_desk.registry.call('place_generated_layer', {
            'prompt': '一棵圣诞树',
            'layer_name': '圣诞树',
            'hide_layer': '商品原图',
            'remove_background': True,
        })
        self.assertEqual(res_desk['cutout_mode'], 'corner_flood_alpha')
        for forbidden in ('select.magicWand', 'select.inverse', 'select.modify.feather', 'layer.layerMask.revealSelection', 'edit.transform'):
            self.assertNotIn(forbidden, recorded_cmds)
        self.assertIn('edit.paste', recorded_cmds)

        # 3. 死循环熔断（连续失败 2 次付费生图立即拦截，不弹第 3 次审批；重复同参读工具第 3 次拦截）
        planner_calls = {'n': 0}

        class DoomLoopPlanner:
            def chat(self, messages, tools=None, on_delta=None, cancel_event=None):
                planner_calls['n'] += 1
                n = planner_calls['n']
                if n <= 3:
                    return ChatTurnResult(
                        content='',
                        tool_calls=[{
                            'id': f'call_fail_{n}',
                            'type': 'function',
                            'function': {
                                'name': 'place_generated_layer',
                                'arguments': json.dumps({'prompt': f'tree v{n}', 'layer_name': '圣诞树'}),
                            },
                        }],
                        model='deepseek-chat',
                    )
                if n <= 6:
                    return ChatTurnResult(
                        content='',
                        tool_calls=[{
                            'id': f'call_dup_{n}',
                            'type': 'function',
                            'function': {
                                'name': 'doc_summary',
                                'arguments': json.dumps({'document_path': str(PRACTICE / '产品合成.psd')}),
                            },
                        }],
                        model='deepseek-chat',
                    )
                return ChatTurnResult(content='已停止重试并向用户说明原因。', tool_calls=[], model='deepseek-chat')

        class AlwaysFailImageClient:
            def generate_image(self, prompt: str, *, size: str = '1024x1024') -> bytes:
                raise RuntimeError('HTTP 503 upstream overloaded')

        rt_loop = AgentRuntime(AgentConfig(require_approval_for_destructive=True), backend=self.backend)
        rt_loop.model_client = AlwaysFailImageClient()  # type: ignore[assignment]
        rt_loop.registry.model_client = rt_loop.model_client
        orch = AgentOrchestrator(rt_loop.config, rt_loop.registry, DoomLoopPlanner())  # type: ignore[arg-type]
        approval_prompts = {'count': 0}

        def on_event(ev_type: str, data: dict[str, Any]) -> None:
            if ev_type == 'approval_required':
                approval_prompts['count'] += 1
                orch.resolve_approval(data['approval_id'], True)

        turn = orch.run_turn(
            '换一棵圣诞树',
            session_id='test-doom-loop',
            context={'document_path': str(PRACTICE / '产品合成.psd')},
            emit=on_event,
            auto_approve=False,
        )
        # place_generated_layer 连续失败 2 次后，第 3 次必须直接熔断且不弹第 3 次审批
        self.assertEqual(approval_prompts['count'], 2)
        blocked_events = [t for t in turn['tool_trace'] if t.get('blocked')]
        self.assertEqual(len(blocked_events), 2)  # 1 次连续失败熔断 + 1 次重复同参熔断
        self.assertIn('连续失败', blocked_events[0]['error'])
        self.assertIn('重复调用', blocked_events[1]['error'])

        # 4. 轮内工作记忆压缩：不制造悬空 tool_call_id 且保持角色交替
        long_msgs: list[dict[str, Any]] = [
            {'role': 'system', 'content': 'sys'},
            {'role': 'user', 'content': '完成复杂海报排版'},
        ]
        for idx in range(10):
            long_msgs.append({
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': f'tc_{idx}', 'type': 'function', 'function': {'name': 'edit_text_layer', 'arguments': '{}'}}],
            })
            long_msgs.append({
                'role': 'tool',
                'tool_call_id': f'tc_{idx}',
                'content': json.dumps({'ok': True, 'snapshot_id': f'snap_{idx}', 'pad': 'x' * 4500}),
            })
        compacted = maybe_compact_intra_turn(long_msgs, turn_user_idx=1, char_threshold=10000, keep_recent_messages=6)
        self.assertTrue(compacted)
        # 检查：不存在孤立 tool 消息，且没有连续两个 assistant
        for i, m in enumerate(long_msgs):
            if m['role'] == 'tool':
                self.assertGreater(i, 0)
                self.assertIn(long_msgs[i - 1]['role'], ('assistant', 'tool'))
            if i > 0 and m['role'] == 'assistant':
                self.assertNotEqual(long_msgs[i - 1]['role'], 'assistant')

        # 5. 旧配置 max_steps_per_turn=12 自动迁移升级为 30
        cfg_file = self.tmp / 'legacy_config.json'
        cfg_file.write_text(json.dumps({'max_steps_per_turn': 12}), encoding='utf-8')
        migrated = load_config(cfg_file)
        self.assertEqual(migrated.max_steps_per_turn, 30)
        self.assertAlmostEqual(migrated.max_turn_cost_cny, 0.80, places=2)
        # 若用户显式自定义过非 12 的值（例如 20），则完整保留
        save_config(AgentConfig(max_steps_per_turn=20, max_turn_cost_cny=1.5), cfg_file)
        custom = load_config(cfg_file)
        self.assertEqual(custom.max_steps_per_turn, 20)
        self.assertAlmostEqual(custom.max_turn_cost_cny, 1.5, places=2)

        # 6. 真实 PhotoCraft 引擎复现：当「主体曲线」蒙版通道处于激活状态时，channel.target.composite + edit.paste(target='pixels') 稳定粘贴透明 RGBA
        import base64
        paste_doc = self.tmp / 'mask_paste_real.psd'
        paste_out = self.tmp / 'mask_paste_out.psd'
        orig_hide = self.tmp / 'mask_paste_orig_hide.psd'
        tree_file = self.tmp / 'pre_matted_tree.png'
        tree_file.write_bytes(out_png)
        shutil.copy2(PRACTICE / '产品合成.psd', paste_doc)
        self.backend.editor.edit(paste_doc, [
            ('file.placeEmbedded', {'path': str(tree_file), 'center': [480.0, 360.0], 'scale': 100.0, 'smartObject': False}),
            ('select.all', {}),
            ('edit.copy', {}),
            ('select.deselect', {}),
            ('layer.delete', {}),
            ('layer.setProps', {'layer': 3, 'visible': False}),
            ('layer.select', {'layer': 4}),  # 主体曲线（带蒙版的调整层）
            ('channel.target.layerMask', {}),  # 模拟桌面端选中调整层时焦点落在蒙版通道
            ('channel.target.composite', {}),
            ('edit.paste', {'target': 'pixels', 'center': [480.0, 360.0]}),
            ('layer.setProps', {'name': '圣诞树', 'visible': True}),
        ], paste_out)
        self.backend.editor.edit(paste_doc, [('layer.setProps', {'layer': 3, 'visible': False})], orig_hide)
        pasted_layers = self.backend.inspect(str(paste_out))['layers']
        pasted_names = [l['name'] for l in pasted_layers]
        self.assertEqual(pasted_names[:3], ['海报标题', '圣诞树', '主体曲线'])
        tree_layer = next(l for l in pasted_layers if l['name'] == '圣诞树')
        self.assertFalse(bool(tree_layer.get('clipped')))
        # 逐像素核验：树框四角完全透出原背景色、中心为不透明绿色树体
        orig_w, _, orig_rgba = _decode_png_to_rgba(base64.b64decode(self.backend.render_preview_png(str(orig_hide), max_side=2048)['png_base64']))
        after_w, _, after_rgba = _decode_png_to_rgba(base64.b64decode(self.backend.render_preview_png(str(paste_out), max_side=2048)['png_base64']))
        c_idx = (290 * orig_w + 410) * 4
        m_idx = (360 * after_w + 480) * 4
        self.assertEqual(bytes(orig_rgba[c_idx:c_idx + 4]), bytes(after_rgba[c_idx:c_idx + 4]))
        self.assertGreater(after_rgba[m_idx + 1], after_rgba[m_idx] + 40)

        # 7. 真实 PhotoCraft 引擎复现：set_layer_props 传入倍率 scaleX=1.15/0.85 自动转为百分比(115%/85%)不坍缩 + snapshot_undo 返回回退后真实图层
        tx_doc = self.tmp / 'transform_and_undo.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', tx_doc)
        rt_tx = AgentRuntime(AgentConfig(), backend=EngineBackend(cli_binary=find_photocraft_cli()))
        rt_tx.model_client = StubImageClient()  # type: ignore[assignment]
        rt_tx.registry.model_client = rt_tx.model_client

        p_res = rt_tx.registry.call('place_generated_layer', {
            'document_path': str(tx_doc),
            'prompt': '一棵圣诞树',
            'layer_name': '圣诞树',
            'hide_layer': '商品原图',
            'remove_background': True,
        })
        orig_bw, orig_bh = p_res['layer_bounds'][2], p_res['layer_bounds'][3]
        self.assertGreater(orig_bw, 100)

        # 模拟 LLM 误传倍率 1.15（旧版会按 1.15% 缩成 4x4 消失）
        t_res = rt_tx.registry.call('set_layer_props', {
            'document_path': str(tx_doc),
            'layer': '圣诞树',
            'transform': {'dx': 10, 'dy': 20, 'scaleX': 1.15, 'scaleY': 1.15},
        })
        self.assertEqual(t_res['applied_transform']['scaleX'], 115.0)
        self.assertEqual(t_res['applied_transform']['scaleY'], 115.0)
        self.assertEqual(t_res['applied_transform']['reference'], 'center')
        self.assertGreater(t_res['layer_bounds'][2], orig_bw)
        self.assertGreater(t_res['layer_bounds'][3], orig_bh)

        # 模拟 LLM 传 scale=0.85
        t_res2 = rt_tx.registry.call('set_layer_props', {
            'document_path': str(tx_doc),
            'layer': '圣诞树',
            'transform': {'scale': 0.85},
        })
        self.assertEqual(t_res2['applied_transform']['scaleX'], 85.0)
        self.assertGreater(t_res2['layer_bounds'][2], 100)

        # 省略 snapshot_id 撤销最近一步（只撤 scale=0.85，圣诞树仍在且返回真实 current_layers）
        u1 = rt_tx.registry.call('snapshot_undo', {'action': 'undo'})
        self.assertTrue(u1['restored'])
        self.assertIn('执行「', u1['restored_to'])
        u1_names = [l['name'] for l in u1['current_layers']]
        self.assertIn('圣诞树', u1_names)
        # 撤销到 place_generated_layer 之前：圣诞树消失、商品原图恢复可见
        u2 = rt_tx.registry.call('snapshot_undo', {'action': 'undo', 'snapshot_id': p_res['snapshot_id']})
        u2_by_name = {l['name']: l for l in u2['current_layers']}
        self.assertNotIn('圣诞树', u2_by_name)
        self.assertTrue(u2_by_name['商品原图']['visible'])

    def test_export_after_restart_checks_current_file_and_manual_correction(self):
        from unittest.mock import Mock
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator

        doc = self.tmp / '续改.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', doc)
        folder = self.tmp / '出图'
        registry = self.runtime.registry

        def turn(name, args, context=None):
            planner = Mock()
            planner.chat.side_effect = [
                ChatTurnResult(tool_calls=[{'function': {'name': name, 'arguments': json.dumps(args)}}]),
                ChatTurnResult(content='已经完成'),
            ]
            restarted = AgentOrchestrator(self.cfg, registry, planner, self.tmp / 'sessions')
            return restarted.run_turn('继续', session_id='draft', context=context)

        first = turn('edit_text_layer', {'layer': 5, 'dx': 865}, {'document_path': str(doc)})
        self.assertEqual(first['stop_reason'], 'needs_review')
        changed = doc.read_bytes()
        export = {'output_dir': str(folder)}
        failure = turn('batch_export', export)
        self.assertEqual(failure['stop_reason'], 'needs_review')
        self.assertIn('#5 海报标题', failure['reply'])
        self.assertNotIn('已经完成', failure['reply'])
        self.assertFalse(list(folder.iterdir()))
        self.assertEqual(doc.read_bytes(), changed)
        self.assertEqual(len(self.backend.list_snapshots(str(doc))), 1)

        # 在会话外修正，下一轮重新检查文件，不能被过期告警锁死。
        registry.call('edit_text_layer', {'document_path': str(doc), 'layer': 5, 'align': 'center'})
        fixed = turn('batch_export', export)
        self.assertEqual(fixed['stop_reason'], 'completed')
        self.assertEqual(len(list(folder.iterdir())), 1)
        self.assertEqual(len(fixed['tool_trace'][0]['result']['manifest']['documents'][0]['outputs']), 3)

    def test_resume_after_edit_and_after_export_without_repeating_effects(self):
        from unittest.mock import Mock
        from agent.model_client import ChatTurnResult, ModelAPIError
        from agent.orchestrator import AgentOrchestrator

        doc = self.tmp / '续稿.psd'
        shutil.copyfile(PRACTICE / '产品合成.psd', doc)
        folder = self.tmp / '交付'

        def call(name, **args):
            return {'function': {'name': name, 'arguments': json.dumps(args)}}

        move = call('edit_text_layer', layer=5, dx=20)
        export = call('batch_export', output_dir=str(folder))

        def turn(*calls, first=False, interrupt=True):
            planner = Mock()
            planner.chat.side_effect = [
                ChatTurnResult(tool_calls=list(calls)),
                ModelAPIError('模拟中断') if interrupt else ChatTurnResult(content='已完成并导出三个尺寸'),
            ]
            backend = EngineBackend(cli_binary=self.cli, snapshot_dir=self.tmp / 'snapshots')
            runtime = AgentRuntime(self.cfg, backend=backend)
            orch = AgentOrchestrator(self.cfg, runtime.registry, planner, self.tmp / 'sessions')
            return orch.run_turn('标题右移20像素并导出三个尺寸' if first else '继续',
                                 session_id='draft', context={'document_path': str(doc)} if first else None)

        def title_x():
            return next(l for l in self.backend.inspect(str(doc))['layers'] if l['id'] == 5)['bounds'][0]

        x = title_x()
        first = turn(move, first=True)
        self.assertEqual(first['stop_reason'], 'planner_error')
        self.assertEqual(title_x(), x + 20)
        edited = doc.read_bytes()
        second = turn(move, export)
        self.assertEqual(second['stop_reason'], 'planner_error')
        self.assertEqual(second['task_progress']['verified_files'], 3)
        self.assertTrue(second['tool_trace'][0]['reused'])
        self.assertEqual(second['write_calls_dispatched'], 1)
        folder_before = list(folder.iterdir())
        self.assertEqual(len(folder_before), 1)
        final = turn(call('batch_export'), interrupt=False)
        self.assertEqual(final['stop_reason'], 'completed', final['reply'])
        self.assertEqual(final['task_progress']['task_id'], first['task_progress']['task_id'])
        self.assertEqual(final['task_progress']['verified_files'], 3)
        self.assertEqual(final['tool_calls_dispatched'], 0)
        self.assertEqual(doc.read_bytes(), edited)
        self.assertEqual(list(folder.iterdir()), folder_before)

    def test_auto_layout_verified_before_delivery_and_one_step_undo(self):
        from unittest.mock import Mock
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator

        doc = self.tmp / '标题.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', doc)
        planner = Mock()
        orch = AgentOrchestrator(self.cfg, self.runtime.registry, planner, self.tmp / 'sessions')

        def call(name, **args):
            return {'function': {'name': name, 'arguments': json.dumps(args)}}

        edit = call('edit_text_layer', layer=5, text='夏日新品')
        create = call('create_text_layer', text='限时优惠', size_px=50, x=80, y=77)
        export = call('batch_export', output_dir=str(self.tmp / '交付'))
        planner.chat.side_effect = [
            ChatTurnResult(tool_calls=[create, edit, export]),
            ChatTurnResult(tool_calls=[create, export]),
            ChatTurnResult(content='已完成'),
        ]
        result = orch.run_turn('把#5改成「夏日新品」，新增副标题「限时优惠」，自动排版，导出三个尺寸',
                               context={'document_path': str(doc)})
        self.assertEqual(result['stop_reason'], 'completed', result['reply'])
        self.assertEqual([t.get('deferred', False) for t in result['tool_trace']], [True, False, True, False, False])
        self.assertEqual([g['status'] for g in result['task_progress']['goals']], ['verified'] * 3)
        self.assertEqual(result['task_progress']['verified_files'], 3)
        created = result['tool_trace'][3]['result']
        visual = created['visual_review']
        self.assertTrue(visual['moved'])
        self.assertIn('与已有文字重叠', visual['initial']['problems'])
        self.assertGreater(visual['final']['changed_pixels'], 0)
        self.assertEqual(len(visual['trials']), 2)
        self.assertFalse(visual['final']['problems'])
        layers = {l['id']: l for l in self.backend.inspect(str(doc))['layers']}
        subtitle = layers[created['layer_id']]
        self.assertEqual(subtitle['text']['content'], '限时优惠')
        self.assertEqual(subtitle['bounds'][0], 80)
        self.assertGreater(subtitle['bounds'][1], layers[5]['bounds'][1] + layers[5]['bounds'][3])
        self.assertEqual(len(self.backend.list_snapshots(str(doc))), 2)
        self.backend.undo_snapshot(created['snapshot_id'])
        layers = {l['id']: l for l in self.backend.inspect(str(doc))['layers']}
        self.assertNotIn(created['layer_id'], layers)
        self.assertEqual(layers[5]['text']['content'], '夏日新品')

    def test_render_only_collision_and_failed_recheck_are_atomic(self):
        from unittest.mock import patch
        from agent.engine_backend import write_scope, WriteScope

        doc = self.tmp / '镜头.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', doc)
        original = doc.read_bytes()
        scope = write_scope.set(WriteScope('render', lambda: None, {}, True, True))
        self.addCleanup(write_scope.reset, scope)
        args = {'text': '限时优惠', 'x': 380, 'y': 320, 'size_px': 50, 'document_path': str(doc)}
        result = self.runtime.registry.call('create_text_layer', args)
        visual = result['visual_review']
        self.assertEqual(visual['initial']['problems'], ['背景边缘密集'])
        self.assertTrue(visual['moved'])
        self.assertLess(visual['final']['edge_ratio'], visual['initial']['edge_ratio'])
        self.backend.undo_snapshot(result['snapshot_id'])
        self.assertEqual(doc.read_bytes(), original)
        # 两次都看不见字形时，即使引擎能回读新文字，也不能提交。
        blank = self.backend.render_preview_png(str(doc), max_side=384)
        with patch.object(self.backend, 'render_preview_png', return_value=blank) as render:
            with self.assertRaisesRegex(ValueError, '渲染后文字对比不足'):
                self.runtime.registry.call('create_text_layer', args)
            self.assertEqual(render.call_count, 4)
        self.assertEqual(doc.read_bytes(), original)
        self.assertFalse(self.backend.list_snapshots(str(doc)))

    def test_hidden_and_overlapping_title_can_be_repaired_before_export(self):
        from unittest.mock import Mock
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator

        doc = self.tmp / '标题.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', doc)
        registry = self.runtime.registry
        registry.call('set_layer_props', {'document_path': str(doc), 'layer': 5, 'visible': False})
        planner = Mock()
        orch = AgentOrchestrator(self.cfg, registry, planner, self.tmp / 'sessions')

        def call(name, **args):
            return {'function': {'name': name, 'arguments': json.dumps(args)}}

        export = call('batch_export', output_dir=str(self.tmp / '出图'))
        planner.chat.side_effect = [
            ChatTurnResult(tool_calls=[call('edit_text_layer', layer=5, text='夏日新品'), export]),
            ChatTurnResult(tool_calls=[
                call('set_layer_props', layer=5, visible=True),
                call('edit_text_layer', layer=5, text='夏日新品'),
                call('create_text_layer', text='第二行标题', x=80, y=77, size_px=50), export,
            ]),
            ChatTurnResult(tool_calls=[call('edit_text_layer', layer='第二行标题', y=180), export]),
            ChatTurnResult(content='已导出三个尺寸'),
        ]
        out = orch.run_turn('主标题改夏日新品，增加副标题，不能挡住原标题，导出三个尺寸',
                            context={'document_path': str(doc)})
        trace = out['tool_trace']
        self.assertIn('不可见', str(trace[0]['result']['verification_warnings']))
        self.assertTrue(trace[1]['deferred'])
        self.assertIn('重叠', str(trace[4]['result']['verification_warnings']))
        self.assertTrue(trace[5]['deferred'])
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        self.assertEqual(out['task_progress']['verified_files'], 3)
        self.assertEqual(len(list((self.tmp / '出图').iterdir())), 1)
        layers = {layer['name']: layer for layer in self.backend.inspect(str(doc))['layers']}
        self.assertTrue(layers['海报标题']['visible'])
        self.assertEqual(layers['第二行标题']['bounds'][1], 180)

    def test_cancel_during_real_cli_export_leaves_no_delivery(self):
        from unittest.mock import patch
        from agent.turn_control import TurnControl, WriteScope, write_scope
        from agent.engine_backend import staged_runner

        doc = self.tmp / '取消.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', doc)
        original = doc.read_bytes()
        folder = self.tmp / '取消的导出'
        children = []
        popen = subprocess.Popen

        def launch(cmd, *args, **kwargs):
            child = popen(cmd, *args, **kwargs)
            if cmd[1] == 'convert':
                children.append(child)
                control.request('pause')
            return child

        def emit(_, data):
            if data['state'] == 'paused':
                control.request('cancel')

        control = TurnControl('test', emit)
        token = write_scope.set(WriteScope('test', lambda: None, {}, control=control))
        try:
            with patch('subprocess.Popen', launch):
                with self.assertRaises(InterruptedError):
                    self.runtime.registry.call('batch_export', {'sources': [str(doc)], 'output_dir': str(folder)})
            self.assertEqual(len(children), 1)
            self.assertIsNotNone(children[0].poll())
            self.assertFalse(list(folder.iterdir()))
            self.assertIsNone(staged_runner.get())
            self.assertEqual(doc.read_bytes(), original)
        finally:
            write_scope.reset(token)

    def test_local_recovery_after_failed_contrast_preserves_history_and_delivery(self):
        from unittest.mock import Mock
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator

        doc = self.tmp / '自动补齐.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', doc)
        original = doc.read_bytes()
        output = self.tmp / '指定目录'
        planner = Mock()

        def call(name, **args):
            return {'function': {'name': name, 'arguments': json.dumps(args)}}

        planner.chat.side_effect = [
            ChatTurnResult(tool_calls=[
                call('edit_text_layer', layer=5, text='盛夏上新', color='#A5C8B6', y=25),
                call('batch_export', output_dir=str(output)),
            ]),
            ChatTurnResult(content='处理好了。'),
        ]
        orch = AgentOrchestrator(self.cfg, self.runtime.registry, planner, self.tmp / 'sessions')
        result = orch.run_turn('主标题改为「盛夏上新」，新增副标题「限时优惠」，自动排版，导出三个尺寸',
                               context={'document_path': str(doc)})
        self.assertEqual(result['stop_reason'], 'completed', result['reply'])
        self.assertEqual(planner.chat.call_count, 2)
        trace = result['tool_trace']
        self.assertEqual([d['committed'] for d in result['task_progress']['diagnostics']], [False, True, True])
        self.assertTrue(trace[0]['layout_rejected'])
        self.assertIn('渲染后文字对比不足', trace[0]['visual_review']['final']['problems'])
        self.assertTrue(trace[1]['deferred'])
        self.assertEqual(trace[2]['args']['retry_of'], trace[0]['tool_call_id'])
        self.assertEqual([t['tool'] for t in trace if t.get('executor') == 'harness'],
                         ['edit_text_layer', 'create_text_layer', 'batch_export'])
        for entry in trace[2:4]:
            self.assertTrue(entry['result']['visual_review']['verified'])
        self.assertEqual(result['task_progress']['verified_files'], 3)
        self.assertEqual(len(list(output.iterdir())), 1)
        self.assertEqual(len(self.backend.list_snapshots(str(doc))), 2)
        for entry in reversed(trace[2:4]):
            self.backend.undo_snapshot(entry['result']['snapshot_id'])
        self.assertEqual(doc.read_bytes(), original)

    def test_existing_title_repairs_overflow_in_one_snapshot(self):
        from agent.engine_backend import WriteScope, write_scope

        doc = self.tmp / '自动避让.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', doc)
        original = doc.read_bytes()
        scope = write_scope.set(WriteScope('layout', lambda: None, {}, True, True))
        self.addCleanup(write_scope.reset, scope)
        result = self.runtime.registry.call('edit_text_layer', {
            'document_path': str(doc), 'text': '盛夏上新', 'layer': 5, 'dx': 865,
        })
        report = result['visual_review']
        self.assertGreater(report['initial']['bounds'][2], 960)
        self.assertTrue(report['moved'] and report['verified'])
        self.assertLessEqual(report['final']['bounds'][2], 960)
        self.assertGreater(report['final']['changed_pixels'], 6)
        self.assertEqual(len(self.backend.list_snapshots(str(doc))), 1)
        self.backend.undo_snapshot(result['snapshot_id'])
        self.assertEqual(doc.read_bytes(), original)

    def test_matte_to_text_to_delivery_follows_new_document(self):
        from unittest.mock import Mock
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator
        from agent.milestone4_ops import _rgba_to_png_bytes

        # 单色底上放置高对比主体。实际分割、重新打开分层工作稿、文字避让和三尺寸导出。
        doc = self.tmp / '原稿.png'
        pixels = bytearray([250, 250, 250, 255] * (640*480))
        for y in range(75, 455):
            pixels[(640*y+165)*4:(640*y+475)*4] = bytes([55, 64, 84, 255])*310
        original = _rgba_to_png_bytes(640, 480, pixels)
        doc.write_bytes(original)
        planner = Mock()
        output = self.tmp / '交付原片'
        export = {'function': {'name': 'batch_export', 'arguments': json.dumps({'output_dir': str(output)})}}
        planner.chat.side_effect = [ChatTurnResult(tool_calls=[export]), ChatTurnResult(content='处理好了。')]
        orch = AgentOrchestrator(self.cfg, self.runtime.registry, planner, self.tmp / 'sessions')
        result = orch.run_turn('先仅本地抠图，再新增标题「遇见你」，自动排版，导出三个尺寸',
                               context={'document_path': str(doc)})
        self.assertEqual(result['stop_reason'], 'completed', result)
        self.assertFalse(result['pending_issues'])
        self.assertEqual(planner.chat.call_count, 2)
        self.assertEqual(doc.read_bytes(), original)
        trace = result['tool_trace']
        self.assertEqual([t['tool'] for t in trace if t['ok']],
                         ['semantic_matte', 'create_text_layer', 'batch_export'])
        working = result['active_document']
        self.assertTrue(working.endswith('.pcraft'))
        self.assertEqual(trace[-1]['args']['sources'], [working])
        visual = trace[2]['result']['visual_review']
        self.assertIn('遮挡抠图主体', visual['initial']['problems'])
        self.assertLessEqual(visual['final']['subject_ratio'], 0.02)
        self.assertEqual(result['task_progress']['verified_files'], 3)
        self.assertEqual(len(list(output.iterdir())), 1)
        layers = self.backend.inspect(working)['layers']
        self.assertEqual(len([n for n in layers if n.get('hasMask') and n['visible']]), 1)

    def test_auto_replan_on_real_title_overflow_and_deferred_export(self):
        from unittest.mock import Mock
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator

        doc = self.tmp / '补做.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', doc)
        folder = self.tmp / '出图'
        layer = self.backend.inspect(str(doc))['layers'][0]['id']
        planner = Mock()

        def call(name, **args):
            return {'function': {'name': name, 'arguments': json.dumps(args)}}

        export = call('batch_export', output_dir=str(folder))
        planner.chat.side_effect = [
            ChatTurnResult(tool_calls=[call('edit_text_layer', layer=layer, text='盛夏上新', dx=865), export]),
            ChatTurnResult(content='已完成'),
            ChatTurnResult(tool_calls=[call('edit_text_layer', layer=layer, align='center')]),
            ChatTurnResult(content='已修复'),
            ChatTurnResult(tool_calls=[call('batch_export', output_dir=str(self.tmp/'其他目录'))]),
            ChatTurnResult(content='已完成'),
        ]
        orch = AgentOrchestrator(self.cfg, self.runtime.registry, planner, self.tmp / 'sessions')
        out = orch.run_turn(f'把#{layer}改为「盛夏上新」并导出', context={'document_path': str(doc)})
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        self.assertEqual([p['strategy'] for p in out['task_progress']['replans']], ['repair_text', 'deliver'])
        self.assertEqual(out['task_progress']['verified_files'], 3)
        self.assertTrue(out['tool_trace'][1]['deferred'])
        self.assertFalse((self.tmp/'其他目录').exists())
        self.assertEqual(len(list(folder.iterdir())), 1)
        title = self.backend.inspect(str(doc))['layers'][0]
        self.assertEqual(title['id'], layer)
        self.assertEqual(title['text']['content'], '盛夏上新')
        x, _, w, _ = title['bounds']
        self.assertAlmostEqual(x + w / 2, 480, delta=1)

    def test_recover_clipped_title_before_delivery(self):
        from unittest.mock import Mock
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator

        doc = self.tmp / '交付稿.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', doc)
        folder = self.tmp / '出图'
        planner = Mock()

        def call(name, **args):
            return {'function': {'name': name, 'arguments': json.dumps(args)}}

        export = call('batch_export', output_dir=str(folder))

        def plan(messages, **kwargs):
            results = [json.loads(m['content']) for m in messages if m['role'] == 'tool']
            if not results:
                return ChatTurnResult(tool_calls=[
                    call('edit_text_layer', layer='海报标题', text='盛夏上新', dx=865), export,
                ])
            if len(results) == 2:
                self.assertTrue(results[1]['deferred'])
                self.assertFalse(folder.exists())
                self.assertIn('超出画布', str(results[0]['verification_warnings']))
                return ChatTurnResult(tool_calls=[
                    call('edit_text_layer', layer=results[0]['layer_id'], align='center'), export,
                ])
            return ChatTurnResult(content='已修正并导出。')

        planner.chat.side_effect = plan
        orch = AgentOrchestrator(self.cfg, self.runtime.registry, planner, self.tmp / 'sessions')
        out = orch.run_turn('改标题并导出', context={'document_path': str(doc)})
        self.assertEqual([t['ok'] for t in out['tool_trace']], [True, False, True, True])
        self.assertEqual(out['stop_reason'], 'completed')
        self.assertEqual(out['pending_issues'], [])
        layers = self.backend.inspect(str(doc))['layers']
        self.assertEqual(layers[0]['text']['content'], '盛夏上新')
        x, _, w, _ = layers[0]['bounds']
        self.assertAlmostEqual(x + w / 2, 480, delta=1)
        delivery = out['tool_trace'][-1]['result']
        self.assertEqual(list(folder.iterdir()), [Path(delivery['delivery_dir'])])
        outputs = delivery['manifest']['documents'][0]['outputs']
        self.assertEqual(len(outputs), 3)
        for output in outputs:
            self.assertTrue((Path(delivery['delivery_dir']) / output['file']).is_file())

    def test_new_text_visible_origin_and_multiline_height(self):
        doc = self.tmp / '角标.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', doc)
        original = doc.read_bytes()
        for params in [
            dict(x=80, y=0, size_px=48, text='新品角标'),
            dict(position='bottom', size_px=96, text='盛\n夏\n上\n新\n季\n限\n时\n特\n惠'),
        ]:
            result = self.runtime.registry.call('create_text_layer', dict(params, document_path=str(doc)))
            self.assertEqual(result['verification_warnings'], [])
            layer = self.backend.inspect(str(doc))['layers'][0]
            self.assertEqual(layer['text']['content'], params['text'])
            x, y, w, h = layer['bounds']
            self.assertGreaterEqual(y, 0)
            self.assertEqual(result['bounds'], [x, y, x + w, y + h])
            if 'x' in params:
                self.assertEqual((x, y), (80, 0))
                self.assertFalse(result['auto_fitted'])
            else:
                self.assertEqual(y + h, 720 - 44)
                self.assertTrue(result['auto_fitted'])
            self.runtime.registry.call('snapshot_undo', {'action': 'undo'})
            self.assertEqual(doc.read_bytes(), original)

    def test_artboard_edit_from_planner_visible_index(self):
        import re
        from unittest.mock import Mock
        from agent.layer_context import find_layer
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator

        doc = self.tmp / '商品上新.pcraft'
        shutil.copy2(TEMPLATES / '商品上新模板.pcraft', doc)
        original = doc.read_bytes()
        registry = self.runtime.registry
        for tool, params in [('edit_text_layer', {'text': '春日新品'}), ('set_layer_props', {'visible': False})]:
            with self.assertRaisesRegex(ValueError, '社媒方图.*#37.*竖版海报.*#24.*横版横幅.*#12'):
                registry.call(tool, dict(params, document_path=str(doc), layer='{{title}}'))
        with self.assertRaisesRegex(ValueError, '同名项'):
            registry.call('replace_smart_object', {
                'document_path': str(doc), 'layer': '{{product}}', 'replacement_path': str(doc),
            })
        self.assertEqual(doc.read_bytes(), original)

        def request(name, **args):
            return ChatTurnResult(tool_calls=[{'function': {'name': name, 'arguments': json.dumps(args)}}])

        def chat(messages, **kwargs):
            results = [json.loads(m['content']) for m in messages if m['role'] == 'tool']
            if not results:
                return request('doc_summary')
            if len(results) == 1:
                index = results[0]['layers_dsl']
                self.assertEqual(len(index.splitlines()), 31)
                self.assertEqual(index.count('{{title}}'), 3)
                return request('doc_summary', query='{{title}}')
            if len(results) == 2:
                self.assertEqual(results[-1]['match_count'], 3)
                target = re.search(r'社媒方图 / #(\d+) Type', results[-1]['layers_dsl'])
                self.assertIsNotNone(target)
                return request('edit_text_layer', layer=int(target[1]), text='春日新品', align='center')
            return ChatTurnResult(content='完成')

        planner = Mock()
        planner.chat.side_effect = chat
        orch = AgentOrchestrator(self.cfg, registry, planner, self.tmp / 'sessions')
        out = orch.run_turn('只把方图标题改成春日新品并居中', context={'document_path': str(doc)})
        self.assertEqual(len(out['tool_trace']), 3, out['reply'])
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        for event in out['tool_trace']:
            self.assertTrue(event['ok'], event)
        result = out['tool_trace'][-1]['result']
        self.assertEqual(result['layer_id'], 37)
        self.assertEqual(result['artboard']['name'], '社媒方图')
        self.assertFalse(result['verification_warnings'])
        layers = self.backend.inspect(str(doc))['layers']
        title = find_layer(layers, 37)[0]
        self.assertEqual(title['text']['content'], '春日新品')
        x, _, w, _ = title['bounds']
        self.assertAlmostEqual(x + w / 2, 1840, delta=1)
        for layer in (24, 12):
            self.assertEqual(find_layer(layers, layer)[0]['text']['content'], '把日常拍成故事')
        registry.call('snapshot_undo', {'action': 'undo', 'snapshot_id': result['snapshot_id']})
        self.assertEqual(doc.read_bytes(), original)

    def test_artboard_box_fit_and_opt_out(self):
        doc = self.tmp / '竖版.pcraft'
        shutil.copy2(TEMPLATES / '商品上新模板.pcraft', doc)
        args = dict(document_path=str(doc), layer=24, text='把日常拍成故事，让春日如约而至',
                    align='center', dx=6)
        clipped = self.runtime.registry.call('edit_text_layer', dict(args, auto_fit=False))
        self.assertFalse(clipped['auto_fitted'])
        self.assertIn('部分内容未显示', str(clipped['verification_warnings']))
        before_fit = doc.read_bytes()
        with self.assertRaisesRegex(ValueError, '竖版海报 / #24.*部分内容未显示'):
            self.runtime.registry.call('batch_export', {
                'sources': [str(doc)], 'output_dir': str(self.tmp / '交付'),
            })
        self.assertFalse(list((self.tmp / '交付').iterdir()))
        self.assertEqual(doc.read_bytes(), before_fit)
        fitted = self.runtime.registry.call('edit_text_layer', args)
        self.assertTrue(fitted['auto_fitted'])
        self.assertFalse(fitted['verification_warnings'])
        self.assertEqual(fitted['text'], args['text'])
        left, _, right, _ = fitted['bounds']
        self.assertAlmostEqual((left + right) / 2, 1246, delta=1)
        self.assertLessEqual(right - left, 480 * 0.90)
        self.runtime.registry.call('snapshot_undo', {'action': 'undo'})
        self.assertEqual(doc.read_bytes(), before_fit)
        self.runtime.registry.call('snapshot_undo', {'action': 'undo'})
        self.assertEqual(doc.read_bytes(), (TEMPLATES / '商品上新模板.pcraft').read_bytes())

    def test_save_as_then_edit_and_export_uses_copy(self):
        from unittest.mock import Mock
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator

        source = self.tmp / '原稿.psd'
        copy = self.tmp / '春季副本.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', source)
        before = source.read_bytes()

        def call(name, **args):
            return {'function': {'name': name, 'arguments': json.dumps(args)}}

        planner = Mock()
        planner.chat.side_effect = [
            ChatTurnResult(tool_calls=[
                call('resize_canvas', height=860, output_path=str(copy)),
                call('edit_text_layer', layer='海报标题', text='春日新品'),
                call('batch_export', output_dir=str(self.tmp / '交付')),
            ]),
            ChatTurnResult(content='结束'),
        ]
        orch = AgentOrchestrator(self.cfg, self.runtime.registry, planner, self.tmp / 'sessions')
        out = orch.run_turn('另存、改标题并导出', context={'document_path': str(source)})
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(out['active_document'], str(copy))
        for item in out['tool_trace']:
            self.assertTrue(item['ok'], item)
        info = self.backend.inspect(str(copy))
        self.assertEqual(info['height'], 860)
        self.assertEqual(info['layers'][0]['text']['content'], '春日新品')
        manifest = out['tool_trace'][-1]['result']['manifest']
        self.assertEqual(manifest['documents'][0]['source'], copy.name)
        self.assertEqual(manifest['documents'][0]['source_pixels'], [960, 860])
        outputs = manifest['documents'][0]['outputs']
        self.assertEqual(len(outputs), 3)
        cover = next(o for o in outputs if o.get('variant') == '横版封面')
        x, y, w, h = cover['source_crop']
        left, top, width, height = info['layers'][0]['bounds']
        self.assertTrue(x <= left and left + width <= x + w)
        self.assertTrue(y <= top and top + height <= y + h)
        # 解码交付的 WebP，验证标题区域同时包含深色笔画与浅色背景。
        image = Path(out['tool_trace'][-1]['result']['delivery_dir']) / cover['file']
        samples = self.backend.editor.edit(image, [
            ('document.pixel', {'x': px, 'y': py})
            for px in range(170, 690, 18) for py in range(50, 175, 15)
        ])
        greens = [sample['result'][1] for sample in samples]
        self.assertLess(min(greens), 0.35)
        self.assertGreater(max(greens), 0.65)

    def test_failed_expand_and_invalid_layer_leave_no_snapshot(self):
        from unittest.mock import Mock

        doc = self.tmp / '扩图.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', doc)
        before = doc.read_bytes()
        self.runtime.model_client.edit_image = Mock(side_effect=TimeoutError('模拟扩图超时'))
        with self.assertRaisesRegex(TimeoutError, '模拟扩图超时'):
            self.runtime.registry.call('generative_expand', {
                'document_path': str(doc), 'engine': 'api', 'width': 1050, 'height': 780,
            })
        self.assertEqual(doc.read_bytes(), before)
        self.assertEqual(self.backend.list_snapshots(), [])
        with self.assertRaisesRegex(RuntimeError, 'no layer'):
            self.runtime.registry.call('command_batch', {
                'document_path': str(doc), 'commands': [{'id': 'layer.select', 'params': {'layer': '不存在'}}],
            })
        self.assertEqual(doc.read_bytes(), before)
        self.assertEqual(self.backend.list_snapshots(), [])
        self.assertFalse(list(self.tmp.glob('.pyixia-edit-*')))

    def test_agent_duplicate_text_layer_and_undo(self):
        """同一轮重复的新建请求只落一个文字层，撤销后恢复原稿。"""
        from unittest.mock import Mock
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator

        source = PRACTICE / '产品合成.psd'
        doc = self.tmp / '重复排版.psd'
        shutil.copy2(source, doc)
        before = self.backend.inspect(str(doc))['layers']
        args = {'text': '春日上新', 'position': 'bottom', 'size_px': 26}
        calls = [
            {'id': 'first', 'function': {'name': 'create_text_layer', 'arguments': json.dumps(args)}},
            {'id': 'check', 'function': {'name': 'doc_summary', 'arguments': '{}'}},
            {'id': 'retry', 'function': {'name': 'run_tool', 'arguments': json.dumps({
                'name': 'create_text_layer', 'arguments': args,
            })}},
        ]
        planner = Mock()
        planner.chat.side_effect = [ChatTurnResult(tool_calls=calls), ChatTurnResult(content='结束')]
        orch = AgentOrchestrator(self.cfg, self.runtime.registry, planner, self.tmp / 'sessions')
        out = orch.run_turn('加一句春日上新', context={'document_path': str(doc)})
        first, check, retry = out['tool_trace']
        self.assertTrue(first['ok'], first)
        self.assertTrue(check['ok'])
        self.assertTrue(retry['blocked'])
        after = self.backend.inspect(str(doc))['layers']
        self.assertEqual(len(after), len(before) + 1)
        self.assertEqual(first['result']['text'], args['text'])
        self.assertEqual(len(self.backend.list_snapshots()), 1)
        undo = self.runtime.registry.call('snapshot_undo', {'action': 'undo'})
        self.assertEqual(undo['snapshot_id'], first['result']['snapshot_id'])
        self.assertEqual(doc.read_bytes(), source.read_bytes())

    def test_poster_layout_dpi_text_resize_speckle_and_meta_tool_fixes(self):
        """回归验证：1) resize_canvas 一键加高并延展背景；2) 300DPI edit_text_layer 自动防爆框/加粗/居中；3) create_text_layer DPI 校准与字体继承；4) 抠底去漂浮碎瓣；5) run_tool(describe_tool) 兼容与 command_search 限流。"""
        from agent.milestone4_ops import _decode_png_to_rgba, _rgba_to_png_bytes, prepare_subject_rgba_png
        from agent.model_client import ChatTurnResult
        from agent.orchestrator import AgentOrchestrator

        # 1~3. 真实 PhotoCraft 引擎 3 步完成「画布加高 + 标题改圣诞快乐加粗居中(误传72pt自动防爆框) + 底部祝福语小字」
        poster_doc = self.tmp / 'poster_3step.psd'
        shutil.copy2(PRACTICE / '产品合成.psd', poster_doc)
        rt = AgentRuntime(AgentConfig(), backend=EngineBackend(cli_binary=find_photocraft_cli()))

        r_resize = rt.registry.call('resize_canvas', {
            'document_path': str(poster_doc),
            'height': 860,
            'anchor': 'top',
            'extend_background': True,
        })
        self.assertEqual(r_resize['new_size'], [960, 860])
        self.assertEqual(r_resize['canvas_size'], [960, 860])
        self.assertEqual(r_resize['background_extended'], '新背景')
        after_resize = rt.backend.inspect(str(poster_doc))
        bg_layer = next(l for l in after_resize['layers'] if l['name'] == '新背景')
        self.assertEqual(bg_layer['bounds'], [0, 0, 960, 860])

        # 故意模拟 300DPI 下误传 size=72(pt) + bold=True + align='center'：必须自动 auto_fit 缩到画布内并水平居中
        r_title = rt.registry.call('edit_text_layer', {
            'document_path': str(poster_doc),
            'layer': '海报标题',
            'text': '圣诞快乐！',
            'size': 72,
            'bold': True,
            'align': 'center',
        })
        self.assertEqual(r_title['text'], '圣诞快乐！')
        self.assertTrue(r_title['auto_fitted'])
        tb = r_title['bounds']
        self.assertIsNotNone(tb)
        self.assertGreaterEqual(tb[0], 0)
        self.assertLessEqual(tb[2], 960)
        self.assertLessEqual(abs(((tb[0] + tb[2]) / 2.0) - 480.0), 4.0)

        # 底部新增小字（300DPI 文档按直观 26px 精确换算，不爆框且自动继承中文字体）
        r_sub = rt.registry.call('create_text_layer', {
            'document_path': str(poster_doc),
            'text': '来自zhou第一个智能体的祝福',
            'position': 'bottom',
            'size_px': 26,
            'margin': 44,
        })
        self.assertGreater(r_sub['px_per_pt'], 3.5)
        self.assertEqual(r_sub['font_used'], 'Noto Sans CJK SC')
        sb = r_sub['bounds']
        self.assertIsNotNone(sb)
        sub_h = sb[3] - sb[1]
        self.assertGreaterEqual(sub_h, 16)
        self.assertLessEqual(sub_h, 40)  # 绝不是未校准时的 102px 巨字
        self.assertGreaterEqual(sb[0], 0)
        self.assertLessEqual(sb[2], 960)
        self.assertLessEqual(abs(((sb[0] + sb[2]) / 2.0) - 480.0), 4.0)
        self.assertLessEqual(sb[3], 860)

        # 4. 抠底连通域去孤立漂浮花瓣/彩屑验证
        w, h = 140, 140
        buf = bytearray([255, 255, 255, 255] * (w * h))
        # 中央主体（60×60 橘色方块）
        for y in range(40, 100):
            for x in range(40, 100):
                i = (y * w + x) * 4
                buf[i:i + 4] = bytes([210, 110, 40, 255])
        # 周围 4 个孤立小花瓣（各 6×6）
        for bx, by in [(16, 20), (118, 22), (18, 114), (116, 112)]:
            for y in range(by, by + 6):
                for x in range(bx, bx + 6):
                    i = (y * w + x) * 4
                    buf[i:i + 4] = bytes([240, 140, 90, 255])
        cleaned_png, cmeta = prepare_subject_rgba_png(_rgba_to_png_bytes(w, h, buf), 140, 140, remove_bg=True)
        cw, ch, crgba = _decode_png_to_rgba(cleaned_png)
        self.assertEqual(cmeta['cutout_mode'], 'corner_flood_alpha')
        self.assertEqual(cmeta['removed_islands'], 4)
        # 4 个孤立花瓣位置全部透明，中央主体仍完全不透明
        self.assertEqual(crgba[(23 * cw + 19) * 4 + 3], 0)
        self.assertEqual(crgba[(115 * cw + 119) * 4 + 3], 0)
        self.assertEqual(crgba[(70 * cw + 70) * 4 + 3], 255)

        # 5. run_tool(name='describe_tool') 透明兼容 + command_search 限流（第 4 次拦截）
        calls = {'n': 0}

        class MetaAndSearchPlanner:
            def chat(self, messages, tools=None, on_delta=None, cancel_event=None):
                calls['n'] += 1
                n = calls['n']
                if n == 1:
                    return ChatTurnResult(
                        content='',
                        tool_calls=[{
                            'id': 'c_desc_wrapped',
                            'type': 'function',
                            'function': {
                                'name': 'run_tool',
                                'arguments': json.dumps({
                                    'name': 'describe_tool',
                                    'arguments': {'names': ['place_generated_layer']},
                                }),
                            },
                        }],
                        model='deepseek-chat',
                    )
                if n <= 5:
                    return ChatTurnResult(
                        content='',
                        tool_calls=[{
                            'id': f'c_search_{n}',
                            'type': 'function',
                            'function': {
                                'name': 'run_tool',
                                'arguments': json.dumps({
                                    'name': 'command_search',
                                    'arguments': {'query': f'type_{n}', 'limit': 3},
                                }),
                            },
                        }],
                        model='deepseek-chat',
                    )
                return ChatTurnResult(content='已完成测试。', tool_calls=[], model='deepseek-chat')

        orch = AgentOrchestrator(rt.config, rt.registry, MetaAndSearchPlanner())  # type: ignore[arg-type]
        turn = orch.run_turn('测试元工具与查命令限流', session_id='test-meta-search', auto_approve=True)
        self.assertTrue(turn['tool_trace'][0]['ok'])
        self.assertEqual(turn['tool_trace'][0]['tool'], 'describe_tool')
        self.assertIn('place_generated_layer', turn['tool_trace'][0]['result'].get('tools', {}))
        blocked_searches = [t for t in turn['tool_trace'] if t.get('tool') == 'command_search' and t.get('blocked')]
        self.assertEqual(len(blocked_searches), 1)

    def test_live_sync_alias_full_bleed_poster_fill_layer_and_command_heal(self):
        """回归验证：1) Desktop app.save 改名 live-sync-* 不触发误报画布已切换且干净稿直读磁盘；2) 竖版整幅海报满幅铺满不抠洞且选 720x1280；3) adjust_layer_color 支持 solidColor/gradient 填充层；4) unknown command 自动联想真实命令。"""
        from agent.context_opt import enrich_tool_error
        from agent.engine_backend import canvas_identity
        from agent.milestone4_ops import _rgba_to_png_bytes

        # 1. Desktop app.save 路径改写别名保护 + 干净稿直读磁盘
        ws = self.tmp / 'ws_live_alias'
        ws.mkdir(exist_ok=True)
        cat_png = self.tmp / 'cat.png'
        cat_png.write_bytes(_rgba_to_png_bytes(120, 90, bytearray([180, 140, 100, 255] * (120 * 90))))

        state = {'path': str(cat_png), 'name': 'cat.png', 'dirty': False, 'app_save_calls': 0}

        class MutatingDesktopBridge:
            kind = 'desktop'

            def ping(self) -> bool:
                return True

            def call(self, method: str, params: dict[str, Any] | None = None):
                p = params or {}
                if method == 'ui.inspect':
                    return {
                        'document': {'name': state['name'], 'path': state['path'], 'width': 120, 'height': 90, 'dirty': state['dirty'], 'revision': 1},
                        'session': {'active': 0, 'documents': [{'index': 0, 'name': state['name'], 'path': state['path'], 'dirty': state['dirty']}]},
                        'layers': [{'id': 1, 'name': 'Background', 'kind': 'Pixel', 'visible': True}],
                    }
                if method == 'engine.execute' and p.get('command') == 'file.saveACopy':
                    raise BridgeError('command file.saveACopy disabled by policy')
                if method == 'app.save':
                    state['app_save_calls'] += 1
                    out = Path(p['path'])
                    shutil.copy2(cat_png, out)
                    # 模拟真实 PhotoCraft 桌面版 app.save 把打开标签页路径改写为 live-sync-*
                    state['path'] = str(out)
                    state['name'] = out.name
                    state['dirty'] = False
                    return {'ok': True}
                return {'ok': True}

        be = EngineBackend(cli_binary=find_photocraft_cli(), bridge=MutatingDesktopBridge(), bridge_meta={'workspace_dir': str(ws)})  # type: ignore[arg-type]
        id_before = canvas_identity(be.inspect(None))
        # A) 干净稿 render_preview_png 直接读磁盘，不触发 app.save
        prev_clean = be.render_preview_png(None, max_side=256)
        self.assertEqual(prev_clean['mode'], 'bridge_disk_clean')
        self.assertEqual(state['app_save_calls'], 0)
        # B) 脏稿触发 app.save 改写标签名，但 canvas_identity 必须保持完全一致且不删除已绑定的文件
        state['dirty'] = True
        prev_dirty = be.render_preview_png(None, max_side=256)
        self.assertEqual(prev_dirty['mode'], 'bridge_canvas')
        self.assertEqual(state['app_save_calls'], 1)
        self.assertTrue(Path(state['path']).is_file())
        self.assertEqual(canvas_identity(be.inspect(None)), id_before)

        # 2. 竖版整幅海报生成：自动选 720x1280、关闭抠底(full_bleed_cover)、铺满 450×900 零白边零抠洞
        poster_blank = self.tmp / 'vertical_blank.psd'
        poster_src = self.tmp / 'vertical_blank.png'
        poster_src.write_bytes(_rgba_to_png_bytes(450, 900, bytearray([255, 255, 255, 255] * (450 * 900))))
        self.backend.editor.edit(poster_src, [], poster_blank)

        seen_sizes: list[str] = []
        poster_art = _rgba_to_png_bytes(180, 320, bytearray([180, 35, 35, 255] * (180 * 320)))

        class CapturingGenClient:
            def generate_images(self, prompt: str, *, size: str = '1024x1024', n: int = 1, source_image_png=None):
                seen_sizes.append(size)
                return [poster_art] * n

        sf_cfg = AgentConfig(image_gen=ModelEndpoint(base_url='https://api.siliconflow.cn/v1', api_key='sk-test', model='Kwai-Kolors/Kolors'))
        rt_poster = AgentRuntime(sf_cfg, backend=EngineBackend(cli_binary=find_photocraft_cli()))
        rt_poster.model_client = CapturingGenClient()  # type: ignore[assignment]
        rt_poster.registry.model_client = rt_poster.model_client

        gf = rt_poster.registry.call('generative_fill', {
            'document_path': str(poster_blank),
            'rect': [0, 0, 450, 900],
            'prompt': '温暖精致的圣诞节海报背景，雪花与金色灯串',
            'engine': 'api',
        })
        self.assertFalse(gf['auto_cutout'])
        self.assertEqual(gf['cutout_mode'], 'full_bleed_cover')
        self.assertEqual(seen_sizes, ['720x1280'])
        self.assertEqual(gf['layer_bounds'], [0, 0, 450, 900])

        # 3. adjust_layer_color 一键新建 solidColor 与 gradient 填充层（真实 PhotoCraft 引擎）
        r_solid = rt_poster.registry.call('adjust_layer_color', {
            'document_path': str(poster_blank),
            'create_kind': 'solidColor',
            'params': {'color': '#183024'},
        })
        self.assertGreaterEqual(r_solid['steps_executed'], 1)
        r_grad = rt_poster.registry.call('adjust_layer_color', {
            'document_path': str(poster_blank),
            'create_kind': 'gradient',
            'params': {'from': '#0f2027', 'to': '#2c5364', 'angle': 90},
        })
        self.assertGreaterEqual(r_grad['steps_executed'], 1)

        # 4. unknown command 自愈提示（自动从真实命令目录联想 layer.newFillLayer.solidColor）
        err_payload = enrich_tool_error(
            'command_batch',
            "unknown command `createSolidFillLayer`",
            command_suggester=rt_poster.backend.search_commands,
        )
        sug_ids = [s['id'] for s in err_payload.get('suggested_commands', [])]
        self.assertIn('layer.newFillLayer.solidColor', sug_ids)
        self.assertIn('adjust_layer_color', err_payload.get('hint', ''))


if __name__ == '__main__':
    unittest.main(verbosity=2)
