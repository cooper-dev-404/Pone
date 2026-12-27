"""离线回放规划器输出，验证真实编排、审批、工具路由与会话恢复。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent.config import AgentConfig
from agent.model_client import ChatTurnResult
from agent.orchestrator import AgentOrchestrator
from agent.tools_registry import DesignToolRegistry


def call(name, args='{}', cid=''):
    return {'id': cid, 'type': 'function', 'function': {'name': name, 'arguments': args}}


def batch(*calls, tokens=0):
    return ChatTurnResult(tool_calls=list(calls), usage={'completion_tokens': tokens})


def check_history(test, messages):
    """每个请求有唯一 ID 和一条相邻的响应，下一次规划前没有悬空调用。"""
    pending = []
    for msg in messages:
        if msg['role'] == 'tool':
            test.assertTrue(pending, '孤立的 tool 响应')
            test.assertEqual(msg['tool_call_id'], pending.pop(0))
            json.loads(msg['content'])
        else:
            test.assertFalse(pending)
            for tc in msg.get('tool_calls', []):
                test.assertTrue(tc['id'])
                test.assertNotIn(tc['id'], pending)
                test.assertIsInstance(tc['function']['arguments'], str)
                pending.append(tc['id'])
    test.assertFalse(pending)


class MatteQuality(unittest.TestCase):
    def test_missing_tail_without_holes_needs_review_and_blocks_render(self):
        import base64
        from agent.mask_compare import compare_candidates, compare_alpha
        from agent.matte import verify_render
        from agent.matte_review import Candidate, choose, evaluate, inspect_mask, review_regions
        from agent.milestone4_ops import _rgba_to_png_bytes

        def mask(method, tail):
            rgba = bytearray(128*96*4)
            for y in range(10, 82):
                last = 92 + (tail if 60 <= y < 67 else 0)
                rgba[(y*128+16)*4+3:(y*128+last)*4:4] = bytes([255])*(last-16)
            png = _rgba_to_png_bytes(128, 96, rgba)
            return Candidate(method, Path(method), png, inspect_mask(128, 96, rgba)), rgba[3::4]

        full, a = mask('subject', 22)
        short, b = mask('background', 0)
        fringe, _ = mask('isnet', 21)
        self.assertFalse(short.metrics['issues'] or full.metrics['issues'])
        self.assertGreater(compare_alpha(128, 96, a, b, ('a', 'b'))[0], .97)
        diffs, pair = compare_candidates([full, short], lambda: None)
        self.assertIsNone(pair)
        self.assertEqual(review_regions([full, short], 128, 96, diffs), [('difference', 102, 63)])
        self.assertEqual(compare_candidates([full, fringe], lambda: None), ([], None))
        with self.assertRaisesRegex(ValueError, '尺寸'):
            compare_alpha(128, 96, a, b[:-1], ('a', 'b'))
        client = Mock()
        yes = {'id': 'subject', 'score': 80, 'complete': True, 'clean': True, 'regions': ['intact'], 'reason': '完整'}
        no = {**yes, 'id': 'background', 'score': 99, 'regions': ['damage']}
        client.chat.return_value = ChatTurnResult(content=json.dumps([yes, no]))
        votes = evaluate(client, None, None, full.preview, [full, short])
        self.assertIs(choose([full, short], votes), full)
        self.assertIn('轮廓分歧', client.chat.call_args.kwargs['messages'][0]['content'][0]['text'])
        backend = Mock()
        for expected, actual, reason in [(full, short, '丢失前景'), (short, full, '多出前景')]:
            backend.render_preview_png.return_value = {'png_base64': base64.b64encode(actual.preview)}
            with self.assertRaisesRegex(ValueError, reason):
                verify_render(backend, None, {'layers': []}, {'id': 7}, expected)

    def test_shared_soft_patch_reviewed_without_penalizing_feathering(self):
        from agent.matte_review import Candidate, choose, evaluate, inspect_mask
        from agent.milestone4_ops import _rgba_to_png_bytes

        pixels = bytearray(100*80*4)
        for y in range(10, 70):
            pixels[(100*y+10)*4+3:(100*y+90)*4:4] = bytes([96]+[255]*78+[96])
        self.assertEqual(inspect_mask(100, 80, pixels)['focus'], [])
        for y in range(10, 22):
            pixels[(100*y+52)*4+3:(100*y+64)*4:4] = bytes([98])*12
        metrics = inspect_mask(100, 80, pixels)
        self.assertEqual(metrics['focus'], [('soft', 57, 15)])
        png = _rgba_to_png_bytes(100, 80, pixels)
        candidates = [Candidate(k, Path(k), png, metrics) for k in ('subject', 'isnet')]
        self.assertIs(choose(candidates, None), candidates[1])
        client = Mock()
        rows = [{'id': c.method, 'complete': True, 'clean': True, 'score': 98,
                 'reason': '未核实透明处'} for c in candidates]
        client.chat.return_value = ChatTurnResult(content=json.dumps(rows))
        votes = evaluate(client, None, None, png, candidates)
        self.assertIn('成片半透明', client.chat.call_args.kwargs['messages'][0]['content'][0]['text'])
        with self.assertRaisesRegex(ValueError, '局部检查'):
            choose(candidates, votes)

    def test_color_trial_keeps_the_baseline_and_visual_review_can_veto_it(self):
        import base64
        from agent.matte import check_color_candidate, try_color_candidate
        from agent.matte_review import Candidate, choose, inspect_mask
        from agent.milestone4_ops import _rgba_to_png_bytes

        def trial(value, hole=False):
            pixels = bytearray(100*80*4)
            for y in range(10, 70):
                pixels[(100*y+10)*4+3:(100*y+90)*4:4] = bytes([255])*80
            for y in range(10, 22):
                pixels[(100*y+52)*4+3:(100*y+64)*4:4] = bytes([value])*12
            if hole:
                for y in range(40, 45):
                    pixels[(100*y+40)*4+3:(100*y+45)*4:4] = bytes(5)
            return Candidate('isnet', Path('base.png'), _rgba_to_png_bytes(100, 80, pixels),
                             inspect_mask(100, 80, pixels))

        base, better = trial(99), trial(220)
        for rejected in (base, trial(220, hole=True)):
            self.assertFalse(check_color_candidate(base, rejected.preview)['color_check']['accepted'])
        backend = Mock()
        backend.render_preview_png.return_value = {'png_base64': base64.b64encode(better.preview)}
        candidates, failures = [base], []
        regions = base.metrics['focus'].copy()
        with TemporaryDirectory() as folder, patch('agent.matte.run_worker') as worker:
            root = Path(folder)
            args = (backend, root, root/'source.png', candidates, failures)
            try_color_candidate(*args, regions, {'refine_radius': 0})
            try_color_candidate(*args, [], {})
            worker.assert_not_called()
            worker.side_effect = InterruptedError()
            with self.assertRaises(InterruptedError):
                try_color_candidate(*args, regions, {})
            worker.side_effect = RuntimeError()
            try_color_candidate(*args, regions, {})
            self.assertEqual(failures[0]['method'], 'isnet_color')
            self.assertIs(choose(candidates, None), base)
            worker.side_effect = lambda *cmd: cmd[4].write_bytes(better.preview)
            try_color_candidate(*args, regions, {})
        self.assertEqual(len(candidates), 2)
        self.assertEqual(choose(candidates, None).method, 'isnet_color')
        self.assertEqual(regions, base.metrics['focus'])
        vote = {'complete': True, 'clean': True, 'score': 81, 'regions': ['intact']}
        votes = {'isnet': vote, 'isnet_color': {**vote, 'score': 99, 'regions': ['residue']}}
        self.assertIs(choose(candidates, votes), base)

    def test_combined_trial_cancellation_and_size_limit(self):
        from agent.matte import combined_trials
        from agent.matte_review import Candidate
        from agent.milestone4_ops import _rgba_to_png_bytes

        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'original.png'
            source.write_bytes(_rgba_to_png_bytes(10, 10, bytearray(400)))
            candidates = [Candidate(key, source, b'', {}) for key in ('a', 'b')]
            failures = []
            with patch('agent.matte.checkpoint_write', side_effect=[None, InterruptedError()]):
                with self.assertRaises(InterruptedError):
                    combined_trials(Mock(), root, source, candidates, ('a', 'b'), failures, [])
            self.assertEqual(failures, [])
            source.write_bytes(source.read_bytes()[:16] + (2001).to_bytes(4, 'big') + (1000).to_bytes(4, 'big'))
            combined_trials(Mock(), root, source, candidates, ('a', 'b'), failures, [])
            self.assertIn('上限', failures[0]['error'])
            self.assertEqual(len(candidates), 2)

    def test_paired_holes_and_detached_tail_fail_closed(self):
        from agent.matte_review import Candidate, choose, inspect_mask

        pixels = bytearray(100 * 100 * 4)

        def box(x, y, w, h, a):
            for i in range(y, y+h):
                pixels[4*(100*i+x)+3:4*(100*i+x+w):4] = bytes([a]) * w

        def candidate():
            return Candidate('subject', Path('trial'), b'', inspect_mask(100, 100, pixels))

        box(10, 10, 60, 80, 255)
        box(20, 20, 6, 5, 0)
        box(50, 20, 6, 5, 0)
        broken = candidate()
        self.assertEqual(broken.metrics['holes'], 2)
        with self.assertRaisesRegex(ValueError, '孔洞'):
            choose([broken], None)
        box(10, 10, 60, 80, 220)
        box(20, 20, 6, 5, 80)
        box(50, 20, 6, 5, 80)
        intact = candidate()
        self.assertFalse(intact.metrics['holes'])
        box(80, 55, 10, 30, 255)
        self.assertIs(choose([candidate(), intact], None), intact)
        with self.assertRaisesRegex(ValueError, '分离'):
            choose([candidate()], None)

    def test_local_risk_crops_veto_high_score_and_preserve_real_gaps(self):
        import base64
        from agent.matte_review import Candidate, choose, evaluate, inspect_mask, MatteRejected
        from agent.milestone4_ops import build_rect_mask_png, _decode_png_to_rgba, _rgba_to_png_bytes

        source = build_rect_mask_png(91, 71, (8, 5, 74, 61), invert=True)
        w, h, rgba = _decode_png_to_rgba(source)
        for x in (23, 58):
            for y in range(20, 27):
                a = (y*w+x)*4+3
                rgba[a:a+24:4] = bytes(6)
        broken = Candidate('subject', Path('a'), _rgba_to_png_bytes(w, h, rgba), inspect_mask(w, h, rgba))
        safe = Candidate('isnet', Path('b'), source, inspect_mask(*_decode_png_to_rgba(source)))
        self.assertEqual(len(broken.metrics['focus']), 2)
        client = Mock()
        good = {'id': 'isnet', 'complete': True, 'clean': True, 'score': 81,
                'reason': '保留两眼', 'regions': ['intact', 'intact']}
        bad = {**good, 'id': 'subject', 'score': 99, 'reason': '误判高分'}
        for checks in [None, [], ['gap'], ['intact', 'damage'], ['residue', 'intact'], ['uncertain', 'gap']]:
            client.chat.return_value = ChatTurnResult(content=json.dumps([{**bad, 'regions': checks}, good]))
            votes = evaluate(client, None, None, source, [broken, safe])
            self.assertIs(choose([broken, safe], votes), safe)
            with self.assertRaises(MatteRejected):
                choose([broken], {'subject': votes['subject']})
        parts = client.chat.call_args.kwargs['messages'][0]['content']
        self.assertIn('2 排局部放大', parts[0]['text'])
        image = base64.b64decode(parts[1]['image_url']['url'].split(',')[1])
        width, height, pixels = _decode_png_to_rgba(image)
        self.assertEqual((width, height), (w*3, h+2*(h//2)))
        # 取每行风险点，核对奇数宽度缩放后原片、破损候选、完整候选仍对齐。
        for i, (_, x, y) in enumerate(broken.metrics['focus']):
            left = min(max(0, x-w//4), w//2)
            row = h + i*(h//2) + 2*((h//2)//4)
            a = 4*(width*row + 2*(x-left))
            self.assertEqual(pixels[a:a+4], pixels[a+8*w:a+8*w+4])
            self.assertNotEqual(pixels[a:a+4], pixels[a+4*w:a+4*w+4])
        client.chat.return_value = ChatTurnResult(content=json.dumps([{**bad, 'regions': ['gap', 'gap']}]))
        self.assertIs(choose([broken], evaluate(client, None, None, source, [broken])), broken)

    def test_structural_rejection_trials_unrefined_only_when_radius_unspecified(self):
        import base64
        from agent.matte import candidates_for
        from agent.matte_review import choose
        from agent.milestone4_ops import build_rect_mask_png

        backend = Mock()
        valid = build_rect_mask_png(72, 72, (10, 10, 44, 44), invert=True)
        empty = build_rect_mask_png(72, 72, (0, 0, 72, 72))

        def render(path, **kw):
            png = valid if 'subject_raw' in path else empty
            return {'png_base64': base64.b64encode(png).decode()}

        backend.render_preview_png.side_effect = render
        with TemporaryDirectory() as folder, patch('agent.matte.agent_home', return_value=Path(folder)):
            root = Path(folder)
            candidates, _ = candidates_for(backend, root, root/'original.png', {})
            self.assertEqual(choose(candidates, None).method, 'subject_raw')
            self.assertEqual(len(candidates), 4)
            commands = backend.editor.edit.call_args_list[2].args[1]
            self.assertNotIn('select.refineEdge', [name for name, _ in commands])
            explicit, _ = candidates_for(backend, root, root/'original.png', {'refine_radius': 3})
            self.assertEqual(len(explicit), 2)
            with self.assertRaises(ValueError):
                choose(explicit, None)

    def test_visual_votes_must_correspond_to_real_candidates(self):
        from agent.matte_review import Candidate, choose, evaluate
        from agent.milestone4_ops import build_rect_mask_png
        from agent.model_client import UsageStats

        preview = build_rect_mask_png(64, 64, (12, 12, 30, 30))
        metrics = {'coverage': 0.5, 'holes': 0, 'detached': 0}
        candidates = [Candidate(key, Path(key), preview, metrics) for key in ('isnet', 'subject')]
        client, usage = Mock(), UsageStats()
        bad = {'id': 'isnet', 'complete': False, 'clean': True, 'score': 98, 'reason': '尾部缺失'}
        good = {**bad, 'id': 'subject', 'complete': True, 'score': 85, 'reason': '轮廓完整'}
        for rows in [[bad, good], [good, good], [bad], [bad, {**good, 'score': True}],
                     [bad, {**good, 'id': 'injected'}]]:
            client.chat.return_value = ChatTurnResult(content=json.dumps(rows), model='vision')
            if rows == [bad, good]:
                votes = evaluate(client, None, usage, preview, candidates)
                self.assertEqual(choose(candidates, votes).method, 'subject')
            else:
                with self.assertRaises(ValueError):
                    evaluate(client, None, usage, preview, candidates)
        self.assertEqual(usage.calls, 5)
        with self.assertRaisesRegex(ValueError, '未通过'):
            choose(candidates, {'subject': {**good, 'clean': False}, 'isnet': bad})

    def test_retry_uses_original_below_prior_masks(self):
        from agent.matte import NAME, original_layer
        layer = {'id': 7, 'name': NAME, 'hasMask': True, 'visible': True, 'selected': True}
        source = {'id': 2, 'kind': 'Pixel', 'name': 'Layer 0', 'visible': True, 'hasMask': True}
        original, previous = original_layer([{**layer, 'id': 8, 'visible': False, 'selected': False}, layer, source], None)
        self.assertIs(original, source)
        self.assertEqual(previous, [7])


class RunControl(unittest.TestCase):
    def test_cancel_suppresses_later_image_variants_and_download(self):
        from agent.model_client import OpenAICompatClient
        from agent.turn_control import TurnControl, WriteScope, write_scope

        cfg = AgentConfig()
        cfg.image_gen.api_key = 'mock'
        cfg.image_gen.base_url = 'https://siliconflow.invalid'
        cfg.image_gen.model = 'flux'
        client = OpenAICompatClient(cfg)
        for item in [{'b64_json': 'YWJj'}, {'url': 'https://example.invalid/image'}]:
            control = TurnControl('test', Mock())

            def reply(*args, **kwargs):
                control.request('cancel')
                response = Mock()
                response.read.return_value = json.dumps({'images': [item]}).encode()
                return response

            token = write_scope.set(WriteScope('test', Mock(), {}, control=control))
            try:
                with patch('urllib.request.urlopen', side_effect=reply) as send:
                    with self.assertRaises(InterruptedError):
                        client.generate_images('测试', n=3)
                    send.assert_called_once()
            finally:
                write_scope.reset(token)

    def test_pause_before_commit_rechecks_disk_and_releases_runner(self):
        from agent.engine_backend import EngineBackend, staged_runner
        from agent.turn_control import TurnControl, WriteScope, write_scope

        with TemporaryDirectory() as folder:
            root = Path(folder)
            doc = root / '工作稿.psd'
            doc.write_bytes(b'original')
            backend = EngineBackend(snapshot_dir=root/'snapshots')

            def emit(_, event):
                if event['state'] == 'paused':
                    doc.write_bytes(b'changed while paused')
                    control.request('resume')

            def stage(path):
                self.assertIsNotNone(staged_runner.get())
                path.write_bytes(b'old result')
                control.request('pause')
                return {}

            control = TurnControl('test', emit)
            token = write_scope.set(WriteScope('test', Mock(), {}, control=control))
            try:
                with self.assertRaisesRegex(RuntimeError, '已改变'):
                    backend.edit_disk_file(doc, '修改', stage)
                self.assertIsNone(staged_runner.get())
                self.assertEqual(doc.read_bytes(), b'changed while paused')
                self.assertFalse(backend.list_snapshots())
            finally:
                write_scope.reset(token)

    def test_live_export_rechecks_revision_and_cleans_copy_before_publication(self):
        from agent.engine_backend import CanvasChanged
        with TemporaryDirectory() as folder:
            copy = Path(folder)/'当前稿.psd'
            copy.write_bytes(b'copy')
            backend = Mock()
            info = {'document': '未保存', 'tab_index': 0, 'document_id': 5, 'revision': 6}
            backend.inspect.side_effect = [info, {**info, 'revision': 7}]
            backend.materialize_document_path.return_value = copy, True
            registry = DesignToolRegistry(backend, Mock(), AgentConfig())

            def publish(*args, **kwargs):
                kwargs['before_publish']()
                self.fail('旧版本不应发布')

            with patch('agent.tools_registry.batch_export.deliver', side_effect=publish):
                with self.assertRaises(CanvasChanged):
                    registry.call('batch_export', {'output_dir': folder})
            self.assertFalse(copy.exists())

    def test_cancel_before_model_retry_stops_backoff(self):
        import urllib.error
        from agent.model_client import _http_post_json
        from agent.turn_control import TurnControl

        control = TurnControl('retry', Mock())

        def interrupted(*args, **kwargs):
            control.request('cancel')
            raise urllib.error.URLError('network failed')

        with patch('urllib.request.urlopen', side_effect=interrupted) as send:
            with self.assertRaises(InterruptedError):
                _http_post_json('https://example.invalid', '', {}, 5, cancel_event=control)
        send.assert_called_once()


    def test_pause_inference_then_stop_reaps_the_process(self):
        import subprocess
        import sys
        import threading
        from concurrent.futures import ThreadPoolExecutor
        from agent.turn_control import TurnControl

        if os.name != 'posix':
            self.skipTest('需要 POSIX 信号')
        paused = threading.Event()
        started = threading.Event()
        child = []
        popen = subprocess.Popen

        def launch(*args, **kw):
            child.append(popen(*args, **kw))
            started.set()
            return child[0]

        def emit(event, data):
            if data['state'] == 'paused':
                paused.set()

        control = TurnControl('cat', emit)
        with patch('subprocess.Popen', launch), ThreadPoolExecutor() as pool:
            task = pool.submit(control.infer, [sys.executable, '-c', 'import time; time.sleep(15)'])
            try:
                self.assertTrue(started.wait(3))
                control.request('pause')
                self.assertTrue(paused.wait(3))
                self.assertIsNone(child[0].poll())
            finally:
                control.request('cancel')
            with self.assertRaises(InterruptedError):
                task.result(timeout=3)
        self.assertLess(child[0].returncode, 0)
        self.assertFalse(control.request('resume')['accepted'])

    def test_http_controls_are_bound_to_one_turn(self):
        import threading
        import urllib.request
        import urllib.error
        from agent.daemon import AgentRuntime, build_http_server

        with TemporaryDirectory() as folder:
            cfg = AgentConfig(daemon_token='fixture')
            runtime = AgentRuntime(cfg, backend=SimpleNamespace(is_bridge=False))
            orch = AgentOrchestrator(cfg, runtime.registry, Mock(), Path(folder))
            runtime.orchestrator = orch
            server = build_http_server(runtime, port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
            ready = threading.Event()
            release = threading.Event()

            def chat(**kwargs):
                ready.set()
                release.wait(5)
                return ChatTurnResult(content='正常完成')

            orch.model_client.chat.side_effect = chat
            def post(path, **payload):
                req = urllib.request.Request(f'http://127.0.0.1:{server.server_port}/api/chat' + path,
                    data=json.dumps(payload).encode(), headers={'Authorization': 'Bearer fixture'})
                return urllib.request.urlopen(req, timeout=5)

            def control(action, **kw):
                with post('/' + action, **kw) as response:
                    return json.load(response)

            def read(stream, kind):
                while True:
                    line = stream.readline()
                    self.assertTrue(line, kind)
                    if line.decode().strip() == 'event: ' + kind:
                        return json.loads(stream.readline()[6:])

            with post('', message='第一轮', session_id='isolated') as first:
                ticket = read(first, 'session')
                old = {'session_id': 'isolated', 'turn_id': ticket['turn_id']}
                self.assertTrue(ready.wait(2))
                try:
                    with self.assertRaises(urllib.error.HTTPError) as error:
                        control('cancel')
                    self.assertEqual(error.exception.code, 400)
                    self.assertFalse(control('cancel', session_id='isolated', turn_id='stale')['accepted'])
                    self.assertTrue(control('pause', **old)['accepted'])
                    self.assertEqual(read(first, 'task_state')['state'], 'pausing')
                finally:
                    release.set()
                self.assertEqual(read(first, 'task_state')['state'], 'paused')
                self.assertTrue(control('resume', **old)['accepted'])
                self.assertEqual(read(first, 'done')['stop_reason'], 'completed')
            self.assertEqual(orch.turn_status('isolated')['state'], 'idle')
            release.clear()
            with post('', message='第二轮', session_id='isolated') as second:
                current = read(second, 'session')
                self.assertNotEqual(old['turn_id'], current['turn_id'])
                try:
                    self.assertFalse(control('cancel', **old)['accepted'])
                    self.assertTrue(control('cancel', session_id='isolated', turn_id=current['turn_id'])['accepted'])
                finally:
                    release.set()
                self.assertEqual(read(second, 'done')['stop_reason'], 'cancelled')


class DeliveryRecovery(unittest.TestCase):
    """真实会话文件与受控工具。每次 run_turn 都重建编排器。"""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.doc = self.root / '海报.psd'
        self.doc.write_bytes(b'original')
        self.folder = self.root / '交付'
        self.folder.mkdir()
        self.file = self.folder / 'cover.png'
        self.file.write_bytes(b'cover')
        self.manifest = {'documents': [{'source': self.doc.name, 'outputs': [
            {'file': self.file.name, 'bytes': 5, 'pixels': [800, 600]},
        ]}]}
        self.manifest_file = self.folder / '交付清单.json'
        self.manifest_file.write_text(json.dumps(self.manifest))
        self.result = {'delivery_dir': str(self.folder), 'manifest': self.manifest}
        self.cfg = AgentConfig()
        self.planner = Mock()
        self.registry = DesignToolRegistry(SimpleNamespace(is_bridge=False), self.planner, self.cfg)
        self.registry.call = Mock(return_value={'mode': 'headless', 'output': str(self.doc), 'layer_id': 5})
        self.edit = call('edit_text_layer', {'layer': 5, 'dx': 20})
        self.export = call('batch_export', {'output_dir': str(self.root)})

    def restart(self):
        return AgentOrchestrator(self.cfg, self.registry, self.planner, self.root / 'sessions')

    def turn(self, *steps, text='继续', context=None, sid='draft'):
        self.planner.chat.side_effect = [*steps, ChatTurnResult(content='已完成')]
        orch = self.restart()
        out = orch.run_turn(text, session_id=sid, context=context)
        check_history(self, orch.get_or_create_session(sid).messages)
        return out

    def interrupt(self, *calls, text='改标题并导出一个尺寸'):
        from agent.model_client import ModelAPIError
        return self.turn(batch(*calls), ModelAPIError('模拟规划中断'), text=text,
                         context={'document_path': str(self.doc)})

    def test_cancelled_matte_without_export_resumes_after_restart(self):
        from agent.engine_backend import write_scope

        matte = call('semantic_matte', {'target': 'subject'})
        orch = self.restart()

        def stop(*args, **kwargs):
            orch.cancel_session('draft')
            write_scope.get().check()

        self.registry.call.side_effect = stop
        self.planner.chat.return_value = batch(matte)
        first = orch.run_turn('把猫抠出来', session_id='draft', context={'document_path': str(self.doc)})
        self.assertTrue(first['cancelled'])
        self.assertTrue(first['task_progress']['can_resume'])
        self.assertEqual(first['pending_issues'], [])
        self.assertTrue(first['tool_trace'][0]['cancelled'])
        self.assertFalse(first['task_progress']['export_requested'])
        self.registry.call.side_effect = None
        self.registry.call.return_value = {'layer_id': 8, 'target': 'subject', 'editable_mask_preserved': True,
                                           'matte_review': {'verified': True}}
        pending = self.restart().latest_session()
        self.assertEqual(pending['resume_task_id'], first['task_progress']['task_id'])
        out = self.turn(batch(matte, self.export), text='继续任务', context={'task_id': pending['resume_task_id']})
        self.assertTrue(out['tool_trace'][1]['blocked'])
        self.assertEqual(self.registry.call.call_count, 2)
        self.assertTrue(out['task_progress']['resumed'])
        self.assertFalse(out['task_progress']['export_requested'])
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        self.assertFalse(self.restart().latest_session()['pending_deliveries'])

    def test_cancel_after_matte_commit_does_not_repeat_when_resuming(self):
        orch = self.restart()
        matte = call('semantic_matte', {'target': 'subject'})
        self.planner.chat.return_value = batch(matte)
        self.registry.call.return_value = {'layer_id': 8, 'target': 'subject', 'editable_mask_preserved': True,
                                           'matte_review': {'verified': True}}

        def stop(event, payload):
            if event == 'tool_result':
                orch.cancel_session('draft')

        first = orch.run_turn('抠图', session_id='draft', context={'document_path': str(self.doc)}, emit=stop)
        self.assertTrue(first['cancelled'])
        self.assertEqual(first['task_progress']['goals'][0]['status'], 'verified')
        self.assertEqual(self.turn(context={'task_id': 'stale'})['stop_reason'], 'resume_conflict')
        out = self.turn(batch(matte), text='继续抠图')
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        self.assertEqual(self.registry.call.call_count, 1)

    def test_pause_before_matte_then_manual_edit_blocks_dispatch(self):
        orch = self.restart()
        canvas = {'document': 'cat.jpg', 'width': 750, 'height': 563, 'layers': [],
                  'tab_index': 0, 'document_id': 7, 'revision': 4}
        self.registry.backend = Mock(is_bridge=True)
        self.registry.backend.inspect.side_effect = lambda *_: dict(canvas)
        self.planner.chat.return_value = batch(call('semantic_matte', {'target': 'subject'}))

        def edit(event, data):
            if event == 'tool_call':
                orch.control_session('cat', 'pause')
            if event == 'task_state' and data['state'] == 'paused':
                canvas['revision'] += 1
                orch.control_session('cat', 'resume', data['turn_id'])

        result = orch.run_turn('帮我抠一下这只猫', session_id='cat', emit=edit)
        self.assertEqual(result['stop_reason'], 'resume_conflict')
        self.registry.call.assert_not_called()

    def test_live_matte_resume_requires_unchanged_canvas_and_revision(self):
        for sid, key in [('same', None), ('changed', 'revision'), ('other', 'document_id')]:
            with self.subTest(sid=sid):
                orch = self.restart()
                state = {'document': 'cat.jpg', 'width': 750, 'height': 563, 'layers': [],
                         'tab_index': 0, 'document_id': 62, 'revision': 9}
                self.registry.backend = Mock(is_bridge=True)
                self.registry.backend.inspect.side_effect = lambda *_: dict(state)
                matte = call('semantic_matte', {'target': 'subject'})
                self.registry.call.reset_mock()
                self.registry.call.return_value = {'layer_id': 8, 'target': 'subject',
                    'editable_mask_preserved': True, 'matte_review': {'verified': True}}
                self.planner.chat.side_effect = [batch(matte), batch(matte), ChatTurnResult(content='完成')]

                def cancel(event, data):
                    if event == 'tool_call':
                        orch.cancel_session(sid)

                first = orch.run_turn('按新思路重新扣', session_id=sid, emit=cancel)
                self.assertTrue(first['task_progress']['can_resume'])
                if key:
                    state[key] += 1
                result = orch.run_turn('继续任务', session_id=sid)
                self.assertEqual(result['stop_reason'], 'resume_conflict' if key else 'completed', result)
                self.assertEqual(self.registry.call.call_count, 0 if key else 1)

    def local_scene(self):
        layers = [{'id': 5, 'name': '海报标题', 'kind': 'Type', 'visible': True, 'text': {'content': '原稿'}}]
        self.registry.backend.inspect = Mock(return_value={'layers': layers, 'width': 960, 'height': 720})

        def execute(name, args, **kw):
            if name == 'batch_export':
                return self.result
            if name == 'create_text_layer':
                layers.append({'id': 6, 'name': args['text'], 'kind': 'Type', 'visible': True})
            node = layers[-1] if name == 'create_text_layer' else next(n for n in layers if n['id'] == args['layer'])
            node['text'] = {'content': args['text']}
            return {'mode': 'headless', 'output': str(self.doc), 'layer_id': node['id'], 'layer_name': node['name'],
                    'text': args['text'], 'verification_warnings': [], 'visual_review': {'verified': True}}
        self.registry.call.side_effect = execute
        return layers

    def test_local_recovery_rechecks_layer_and_handles_planner_disconnect_or_stall(self):
        from agent.model_client import ModelAPIError
        for i, (reason, steps) in enumerate([
                ('planner_error', [batch(self.export), ModelAPIError('规划连接断开')]),
                ('stalled', [batch(self.export), batch(self.export)]),
                ('early_finish', [batch(self.export)])]):
            layers = self.local_scene()
            self.planner.chat.reset_mock()
            out = self.turn(*steps, sid=f'local-{i}', context={'document_path': str(self.doc)},
                            text='主标题改成「盛夏上新」，新增副标题「周末限定」，自动排版，导出一个尺寸')
            self.assertEqual(out['stop_reason'], 'completed', out)
            self.assertEqual(self.planner.chat.call_count, 2)
            self.assertEqual(out['task_progress']['verified_files'], 1)
            self.assertEqual(out['task_progress']['replans'][0]['trigger'], reason)
            self.assertEqual([t['tool'] for t in out['tool_trace'] if t.get('executor') == 'harness'],
                             ['edit_text_layer', 'create_text_layer', 'batch_export'])
            self.assertEqual([n['text']['content'] for n in layers], ['盛夏上新', '周末限定'])

    def test_multiple_independent_recoverable_targets_are_rebound_one_at_a_time(self):
        layers = self.local_scene()
        layers.append({'id': 9, 'kind': 'Type', 'name': '副标题', 'text': {'content': '旧款'}, 'visible': True})
        run = self.registry.call.side_effect

        def dispatch(name, args, **kw):
            if isinstance(args.get('layer'), str):
                raise ValueError('找不到图层')
            return run(name, args, **kw)

        self.registry.call.side_effect = dispatch
        out = self.turn(batch(call('edit_text_layer', {'layer': '错A', 'text': '新品'}, 'a'),
                              call('edit_text_layer', {'layer': '错B', 'text': '优惠'}, 'b')),
                        text='主标题改为「新品」，副标题改为「优惠」，自动排版', context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'completed', out)
        plans = out['task_progress']['replans']
        self.assertEqual([step['retry_of'] for step in plans], ['a', 'b'])
        self.assertEqual(plans[1]['verified_ids'], [1])
        self.assertEqual([n['text']['content'] for n in layers], ['新品', '优惠'])

    def test_local_recovery_respects_constraints_and_unknown_failures(self):
        from agent.task_plan import TaskPlan
        for request in ('主标题改为「春天」，指定用红色，自动排版', '主标题改为「春天」，不许移动，自动排版',
                        '主标题改为「春天」，新增副标题，自动排版', '抠图并做视觉验收，自动排版',
                        '新增副标题「春天」，自动排版，另存到「A.psd」'):
            self.assertFalse(TaskPlan.parse(request, '').explicit_plan(request), request)
        query = '主标题改为「春天」，自动排版'
        layers = self.local_scene()
        layers.append({**layers[0], 'id': 9})
        out = self.turn(text=query, sid='ambiguous', context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.registry.call.assert_not_called()
        self.local_scene()
        out = self.turn(ChatTurnResult(content='请确认要用什么字号？'), text=query, sid='question',
                        context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.registry.call.assert_not_called()
        self.registry.call.side_effect = OSError('文件写入状态未知')
        out = self.turn(batch(call('edit_text_layer', {'layer': 5, 'text': '春天'})), text=query,
                        sid='unknown', context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.registry.call.assert_called_once()

    def test_local_recovery_uses_checkpoint_after_cancel_and_never_overwrites_verified_copy(self):
        layers = self.local_scene()
        self.planner.chat.side_effect = [ChatTurnResult(content='完成了')]
        orch = self.restart()

        def cancel(event, data):
            if event == 'replan' and data['verified_ids'] == [1]:
                orch.cancel_session('draft')

        first = orch.run_turn('主标题改为「春天」，新增副标题「晴天」，自动排版', session_id='draft',
                              context={'document_path': str(self.doc)}, emit=cancel)
        self.assertEqual(first['stop_reason'], 'cancelled')
        self.assertTrue(first['task_progress']['can_resume'])
        self.assertEqual(self.registry.call.call_count, 1)
        retry = call('edit_text_layer', {'layer': '海报标题', 'text': '误改', 'dx': 3})
        result = self.turn(batch(retry))
        self.assertTrue(result['task_progress']['resumed'])
        self.assertTrue(result['tool_trace'][0]['blocked'])
        self.assertEqual(result['stop_reason'], 'completed', result)
        self.assertEqual(self.registry.call.call_count, 2)
        self.assertEqual([n['text']['content'] for n in layers], ['春天', '晴天'])

    def test_local_recovery_obeys_version_write_and_approval_guards(self):
        request = '主标题改为「春天」，新增副标题「晴天」，自动排版'
        layers = self.local_scene()
        self.cfg.max_writes_per_turn = 1
        out = self.turn(text=request, sid='limit', context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertEqual(out['write_calls_dispatched'], 1)
        self.assertEqual(len(layers), 1)
        self.cfg.max_writes_per_turn = 10
        with patch.object(self.registry, 'needs_confirmation', return_value=(True, '需确认')):
            out = self.turn(text=request, sid='deny', context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertEqual(out['write_calls_dispatched'], 0)
        self.planner.chat.side_effect = [ChatTurnResult(content='已完成')]
        def change(event, data):
            if event == 'replan':
                self.doc.write_bytes(b'changed')
        out = self.restart().run_turn(request, 'changed', {'document_path': str(self.doc)}, emit=change)
        self.assertEqual(out['stop_reason'], 'resume_conflict')
        self.assertEqual(out['write_calls_dispatched'], 0)

    def test_automatic_text_edit_needs_render_proof(self):
        from agent.task_plan import TaskPlan

        plan = TaskPlan.parse('主标题改为「春天」，自动排版', 'a')
        receipt = {'layer_id': 5, 'layer_name': '海报标题', 'text': '春天', 'verification_warnings': []}
        plan.record('a', 'a', 'edit_text_layer', receipt)
        self.assertFalse(plan.goals[0].verified)
        plan.record('a', 'a', 'edit_text_layer', {**receipt, 'visual_review': {'verified': True}})
        self.assertTrue(plan.goals[0].verified)

    def test_direct_repair_blocks_duplicate_before_planner_finishes(self):
        self.registry.call.side_effect = [
            {'layer_id': 6, 'text': '折扣', 'verification_warnings': ['超出画布']},
            {'layer_id': 6, 'text': '折扣', 'verification_warnings': []},
        ]
        out = self.turn(batch(call('create_text_layer', {'text': '折扣'})),
                        batch(call('create_text_layer', {'text': '折扣', 'y': 10}),
                              call('edit_text_layer', {'layer': 6, 'y': 10})),
                        text='新增文字「折扣」', context={'document_path': str(self.doc)})
        self.assertTrue(out['tool_trace'][1]['blocked'])
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        self.assertEqual(self.registry.call.call_count, 2)

    def test_stop_from_replan_event_preserves_verified_layer_for_resume(self):
        first = call('edit_text_layer', {'layer': 5, 'text': '春季'})
        sub = call('create_text_layer', {'text': '新品'})
        self.registry.call.side_effect = [
            {'layer_id': 5, 'text': '春季', 'verification_warnings': []},
            {'layer_id': 6, 'text': '新品', 'verification_warnings': []}, self.result,
        ]
        self.planner.chat.side_effect = [batch(first), ChatTurnResult(content='已完成')]
        orch = self.restart()

        def stop(event, payload):
            if event == 'replan':
                orch.cancel_session('draft')

        result = orch.run_turn('把#5改为「春季」，新增副标题「新品」，导出一个尺寸', session_id='draft',
                               context={'document_path': str(self.doc)}, emit=stop)
        self.assertEqual(result['stop_reason'], 'cancelled')
        self.assertEqual(self.planner.chat.call_count, 2)
        self.assertTrue(result['task_progress']['can_resume'])
        out = self.turn(batch(first, sub, self.export), text='继续任务')
        self.assertTrue(out['tool_trace'][0]['reused'])
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        self.assertEqual(self.registry.call.call_count, 3)

    def test_replan_restricts_writes_and_recovers_three_distinct_stages(self):
        self.registry.call.side_effect = [
            {'layer_id': 5, 'text': '新款', 'verification_warnings': []},
            {'layer_id': 6, 'text': '折扣', 'verification_warnings': ['超出画布']},
            {'layer_id': 6, 'text': '折扣', 'verification_warnings': []},
            self.result,
        ]
        title = call('edit_text_layer', {'layer': 5, 'text': '新款'})
        sub = call('create_text_layer', {'text': '折扣'})
        done = ChatTurnResult(content='已完成。')
        fix = call('edit_text_layer', {'layer': 6, 'align': 'center'})
        fake = call('edit_text_layer', {'layer': 5, 'text': '误改'})
        elsewhere = call('create_text_layer', {'text': '折扣', 'output_path': str(self.root / '别处.psd')})
        out = self.turn(batch(title, self.export), done, batch(fake, elsewhere, sub), done,
                        batch(sub, fix), done, batch(fake, self.export, self.export),
                        text='把#5改为「新款」，新增副标题「折扣」，导出一个尺寸',
                        context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        self.assertEqual([p['strategy'] for p in out['task_progress']['replans']],
                         ['finish_goals', 'repair_text', 'deliver'])
        self.assertEqual([i for i, t in enumerate(out['tool_trace']) if t['ok']], [0, 4, 6, 8])
        self.assertEqual(out['task_progress']['replans'][1]['remaining'][0]['layer_id'], 6)
        self.assertEqual(self.registry.call.call_count, 4)
        self.assertEqual(out['task_progress']['verified_files'], 1)

    def test_replan_stops_when_warning_changes_but_goal_does_not_progress(self):
        self.registry.call.side_effect = [
            {'layer_id': 6, 'text': '折扣', 'verification_warnings': ['超出画布 30']},
            {'layer_id': 6, 'text': '折扣', 'verification_warnings': ['超出画布 20']},
        ]
        out = self.turn(batch(call('create_text_layer', {'text': '折扣'})), ChatTurnResult(content='文字超出画布'),
                        batch(call('edit_text_layer', {'layer': 6, 'y': 20})),
                        text='新增文字「折扣」', context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertEqual(len(out['task_progress']['replans']), 1)
        self.assertEqual(self.registry.call.call_count, 2)

    def test_replan_resolves_layer_only_when_unique_and_binds_retry(self):
        title = call('edit_text_layer', {'layer': '错误别名', 'text': '新款'}, 'missing')
        self.registry.backend = Mock(is_bridge=False)
        node = {'kind': 'Type', 'name': '海报标题', 'id': 7}
        self.registry.backend.inspect.return_value = {'layers': [node, {**node, 'id': 8}]}
        self.registry.call.side_effect = ValueError('找不到图层')
        request = {'text': '把主标题改为「新款」', 'context': {'document_path': str(self.doc)}}
        out = self.turn(batch(title), **request)
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertFalse(out['task_progress']['replans'])
        self.registry.backend.inspect.return_value = {'layers': [node]}
        self.registry.call.side_effect = [ValueError('找不到图层'), {
            'layer_id': 7, 'layer_name': '海报标题', 'text': '新款', 'verification_warnings': [],
        }]
        retry = {'layer': 7, 'text': '新款', 'retry_of': 'missing'}
        out = self.turn(batch(title), ChatTurnResult(content='找不到图层。'),
                        batch(call('edit_text_layer', {**retry, 'layer': 8}),
                              call('edit_text_layer', {**retry, 'retry_of': 'other'}),
                              call('edit_text_layer', retry)), **request)
        self.assertEqual(out['stop_reason'], 'completed', out)
        self.assertEqual([t['ok'] for t in out['tool_trace']], [False, False, False, True])
        self.assertEqual(self.registry.call.call_count, 3)
        self.assertEqual(out['task_progress']['replans'][0]['strategy'], 'resolve_layer')

    def test_replan_does_not_retry_unknown_export_failure(self):
        self.registry.call.side_effect = [
            {'layer_id': 5, 'text': '新款', 'verification_warnings': []}, OSError('交付目录状态未知')]
        out = self.turn(batch(call('edit_text_layer', {'layer': 5, 'text': '新款'}), self.export),
                        text='把#5改为「新款」并导出一个尺寸', context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertFalse(out['task_progress']['replans'])

    def test_local_only_blocks_independent_observation_when_replanning(self):
        self.registry.call.side_effect = [
            {'layer_id': 5, 'text': '新款', 'verification_warnings': []},
            {'target': 'subject', 'layer_id': 9, 'editable_mask_preserved': True,
             'matte_review': {'verified': True, 'semantic': False}},
        ]
        out = self.turn(batch(call('edit_text_layer', {'layer': 5, 'text': '新款'})), ChatTurnResult(content='已完成'),
                        batch(call('canvas_observe', {'question': '比较猫眼'}),
                              call('semantic_matte', {'target': 'subject', 'visual_review': True})),
                        text='把#5改为「新款」，仅本地抠图，不要上传', context={'document_path': str(self.doc)})
        self.assertTrue(out['tool_trace'][1]['blocked'])
        self.assertEqual(self.registry.call.call_count, 2)
        self.assertFalse(self.registry.call.call_args.args[1]['visual_review'])
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])

    def test_premature_completion_replans_only_remaining_goals_once(self):
        self.registry.call.side_effect = [
            {'layer_id': 5, 'text': '新款', 'verification_warnings': []},
            {'layer_id': 6, 'text': '折扣', 'verification_warnings': []},
            self.result,
        ]
        title = call('edit_text_layer', {'layer': 5, 'text': '新款'})
        sub = call('create_text_layer', {'text': '折扣'})
        out = self.turn(batch(title), ChatTurnResult(content='已完成'), batch(sub, self.export),
                        text='把#5改为「新款」，新增副标题「折扣」，导出一个尺寸',
                        context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        update, = out['task_progress']['replans']
        self.assertEqual([g['id'] for g in update['remaining']], [2])
        self.assertEqual(self.registry.call.call_count, 3)
        self.assertEqual(out['task_progress']['verified_files'], 1)

    def test_partial_plan_does_not_replan_over_a_question(self):
        self.registry.call.return_value = {'layer_id': 5, 'text': '新款', 'verification_warnings': []}
        title = call('edit_text_layer', {'layer': 5, 'text': '新款'})
        out = self.turn(batch(title), ChatTurnResult(content='标题已完成，副标题写什么？'),
                        text='把#5改为「新款」，新增副标题', context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertFalse(out['task_progress']['replans'])

    def test_rejected_matte_cannot_retry_by_switching_modes_or_export(self):
        from agent.matte_review import MatteRejected
        report = {'verified': False, 'regions': [['difference', 81, 62]]}
        self.registry.call.side_effect = MatteRejected('关键部位缺损', report=report)
        self.planner.chat.side_effect = [
            batch(call('semantic_matte', {'target': 'subject', 'visual_review': True})),
            batch(call('semantic_matte', {'target': 'remove_background', 'visual_review': False}), self.export),
            ChatTurnResult(content='已完成'),
        ]
        out = self.restart().run_turn('把猫抠出来并导出一个尺寸', session_id='draft',
                                      context={'document_path': str(self.doc)}, auto_approve=True)
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertTrue(out['tool_trace'][1]['blocked'])
        self.assertTrue(out['tool_trace'][2]['deferred'])
        self.assertEqual(out['tool_trace'][0]['matte_review'], report)
        self.registry.call.assert_called_once()

    def test_matte_requires_verified_result_and_blocks_repeat(self):
        matte = call('semantic_matte', {'target': 'subject'})
        self.registry.call.return_value = {'layer_id': 7, 'target': 'subject', 'editable_mask_preserved': True}
        failed = self.turn(batch(matte, self.export), text='把猫抠出来并导出一个尺寸',
                           context={'document_path': str(self.doc)})
        self.assertEqual(failed['stop_reason'], 'needs_review')
        self.assertTrue(failed['tool_trace'][1]['deferred'])
        self.registry.call.side_effect = [
            {'layer_id': 8, 'target': 'subject', 'editable_mask_preserved': True, 'matte_review': {'verified': True}},
            self.result,
        ]
        ok = self.turn(batch(matte, call('semantic_matte', {'target': 'remove_background'}), self.export),
                       text='重新抠图并导出一个尺寸', context={'document_path': str(self.doc)}, sid='retry')
        self.assertTrue(ok['tool_trace'][1]['blocked'])
        self.assertEqual(ok['stop_reason'], 'completed', ok['reply'])

    def test_local_matte_does_not_send_a_preview_even_if_planner_requests_it(self):
        self.registry.call.return_value = {'target': 'subject', 'layer_id': 9, 'editable_mask_preserved': True,
                                           'matte_review': {'verified': True, 'semantic': False}}
        request = call('semantic_matte', {'target': 'subject', 'visual_review': True})
        out = self.turn(batch(request), text='抠图，不要上传原图，不用视觉验收',
                        context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        self.assertFalse(self.registry.call.call_args.args[1]['visual_review'])

    def test_visual_review_requires_permission_and_proof(self):
        matte = call('semantic_matte', {'target': 'subject'})
        out = self.turn(batch(matte), text='抠图并做视觉验收', context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertTrue(out['tool_trace'][0]['args']['visual_review'])
        self.registry.call.assert_not_called()

    def test_plan_restores_missing_subtitle_without_repeating_title(self):
        self.registry.call.return_value = {
            'layer_id': 5, 'layer_name': '海报标题', 'text': '新款', 'verification_warnings': [], 'visual_review': {'verified': True},
        }
        title = call('edit_text_layer', {'layer': 5, 'text': '新款'})
        sub = call('create_text_layer', {'text': '限时优惠'})
        first = self.turn(batch(title, self.export), ChatTurnResult(content='已完成'),
                          text='把#5改成「新款」，新增副标题「限时优惠」，自动排版，导出一个尺寸',
                          context={'document_path': str(self.doc)})
        self.assertEqual(first['stop_reason'], 'needs_review')
        self.assertEqual(first['task_progress']['goals'][1]['depends_on'], [1])
        self.assertIn('限时优惠', first['reply'])
        self.assertEqual(self.registry.call.call_count, 1)
        self.assertIn('逐项验收', self.restart().get_or_create_session('draft').messages[1]['content'])
        self.registry.call.side_effect = [
            {'layer_id': 6, 'text': '限时优惠', 'verification_warnings': [], 'visual_review': {'verified': True}},
            self.result,
        ]
        out = self.turn(batch(title, sub, self.export))
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        self.assertTrue(out['tool_trace'][0]['reused'])
        self.assertEqual(out['task_progress']['verified_files'], 1)
        self.assertEqual([g['status'] for g in out['task_progress']['goals']], ['verified'] * 3)

    def test_wrong_layer_wrong_value_or_later_overwrite_blocks_completion(self):
        args = {'layer': 5, 'text': '新款'}
        title = call('edit_text_layer', args)
        valid = {'layer_id': 5, 'text': '新款', 'verification_warnings': []}
        for i, receipts in enumerate([
            [{**valid, 'layer_id': 4}], [{**valid, 'text': '旧款'}],
            [valid, {**valid, 'text': '旧款'}], [valid, {'layer_id': 5, 'layer_visible': False}],
        ]):
            self.registry.call.side_effect = receipts
            calls = [title]
            if len(receipts) == 2:
                calls.append(call('set_layer_props', {'layer': 5, 'visible': False}) if i == 3 else
                             call('edit_text_layer', {'layer': 5, 'text': '旧款'}))
            out = self.turn(batch(*calls, self.export), text='请把#5改为「新款」并导出一个尺寸',
                            context={'document_path': str(self.doc)}, sid=f'task{i}')
            self.assertEqual(out['stop_reason'], 'needs_review', out)
            self.assertTrue(out['tool_trace'][-1]['deferred'])
            self.assertEqual([g['status'] for g in out['task_progress']['goals']], ['pending', 'blocked'])

    def test_sequence_and_identical_copy_on_distinct_layers(self):
        a = call('edit_text_layer', {'layer': 5, 'text': '新款'})
        b = call('edit_text_layer', {'layer': 7, 'text': '新款'})
        hide = call('set_layer_props', {'layer': 3, 'visible': False})
        self.registry.call.side_effect = [
            {'layer_id': 5, 'text': '新款', 'verification_warnings': []},
            {'layer_id': 7, 'text': '新款', 'verification_warnings': []},
            {'layer_id': 3, 'layer_visible': False}, self.result,
        ]
        out = self.turn(batch(b, a, self.export), batch(b, hide, self.export),
                        text='先把#5改成「新款」，再把#7改成「新款」，隐藏#3，导出一个尺寸',
                        context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        trace = out['tool_trace']
        self.assertTrue(trace[0]['deferred'])
        self.assertTrue(trace[2]['deferred'])
        goals = out['task_progress']['goals']
        self.assertEqual([g['layer_id'] for g in goals[:-1]], [5, 7, 3])
        self.assertEqual(goals[-1]['depends_on'], [1, 2, 3])

    def test_plan_undo_save_as_and_foreign_document(self):
        from agent.task_plan import TaskPlan
        from agent.turn_harness import TurnReview

        copy = str(self.root / '副本.psd')
        review = TurnReview(plan=TaskPlan.parse('把「海报标题」改为「新款」', str(self.doc)))
        result = {'layer_id': 5, 'text': '新款', 'layer_name': '海报标题', 'verification_warnings': []}
        review.record('edit_text_layer', {'document_path': copy}, result, True)
        self.assertTrue(review.export_blocker({'sources': [str(self.doc)]}))
        review.record('edit_text_layer', {'document_path': str(self.doc)}, {**result, 'output': copy}, True)
        self.assertTrue(review.export_blocker({'sources': [str(self.doc)]}))
        self.assertIsNone(review.export_blocker({'sources': [copy]}))
        review.record('edit_text_layer', {'document_path': copy}, {**result, 'text': '错', 'snapshot_id': 's'}, True)
        self.assertTrue(review.export_blocker({'sources': [copy]}))
        review.record('snapshot_undo', {'document_path': copy}, {'snapshot_id': 's'}, True)
        self.assertIsNone(review.export_blocker({'sources': [copy]}))

    def test_resize_requires_readback_before_text_and_delivery(self):
        size = call('resize_canvas', {'width': 960, 'height': 860})
        title = call('edit_text_layer', {'layer': 5, 'text': '新款'})
        self.registry.call.side_effect = [
            {'new_size': [960, 860], 'canvas_size': [960, 720]},
            {'canvas_size': [960, 860]},
            {'layer_id': 5, 'text': '新款', 'verification_warnings': []},
            self.result,
        ]
        out = self.turn(batch(size, title, self.export), batch(size, title, self.export),
                        text='把画布调整为960×860，#5改成「新款」，导出一个尺寸',
                        context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        self.assertTrue(out['tool_trace'][1]['deferred'])
        self.assertTrue(out['tool_trace'][2]['deferred'])
        self.assertEqual(out['task_progress']['goals'][1]['depends_on'], [1])

    def test_quoted_export_and_hidden_layer_are_copy(self):
        label = '导出三个尺寸，隐藏#5？'
        self.registry.call.return_value = {'layer_id': 9, 'text': label, 'verification_warnings': []}
        out = self.turn(batch(call('create_text_layer', {'text': label})),
                        text=f'新增副标题「{label}」', context={'document_path': str(self.doc)})
        self.assertEqual(out['stop_reason'], 'completed')
        self.assertFalse(out['task_progress']['export_requested'])
        self.assertEqual(len(out['task_progress']['goals']), 1)

    def test_literal_copy_and_fixed_positions_are_not_commands(self):
        from agent.task_plan import TaskPlan

        for request in ('不要自动排版', '固定位置，自动排版', '自动排版，y=90', '怎么自动排版？', '不要隐藏#5'):
            plan = TaskPlan.parse(request, '')
            self.assertFalse(plan.goals)
            self.assertFalse(plan.auto_layout)
        plan = TaskPlan.parse('新增副标题「自动排版，隐藏#5」', '')
        self.assertFalse(plan.auto_layout)
        self.assertEqual([g.expected for g in plan.goals], ['自动排版，隐藏#5'])

    def test_restart_keeps_goal_after_history_truncation_and_reuses_commits(self):
        stopped = self.interrupt(self.edit)
        self.assertEqual(stopped['stop_reason'], 'planner_error')
        orch = self.restart()
        session = orch.get_or_create_session('draft')
        session.messages = session.messages[:1]
        orch._save_session(session)
        self.assertEqual(self.turn()['stop_reason'], 'needs_review')
        self.registry.call.return_value = self.result
        out = self.turn(batch(self.edit, self.export))
        self.assertEqual(stopped['task_progress']['task_id'], out['task_progress']['task_id'])
        self.assertEqual(out['stop_reason'], 'completed')
        self.assertEqual(out['write_calls_dispatched'], 1)
        self.assertEqual(out['task_progress']['reused_calls'], 1)
        self.assertTrue(out['tool_trace'][0]['reused'])
        self.assertEqual(self.registry.call.call_count, 2)
        self.assertEqual(self.restart().latest_session()['pending_deliveries'], [])

    def test_version_or_document_conflict_never_dispatches(self):
        self.interrupt(self.edit)
        other = self.root / 'other.psd'
        other.write_bytes(b'B')
        self.planner.chat.reset_mock()
        for path in (other, self.doc):
            if path == self.doc:
                path.write_bytes(b'manual')
            out = self.turn(batch(self.edit), context={'document_path': str(path)})
            self.assertEqual(out['stop_reason'], 'resume_conflict')
            self.assertEqual(out['tool_trace'], [])
        self.planner.chat.assert_not_called()
        self.registry.call.assert_called_once()
        self.assertEqual(self.doc.read_bytes(), b'manual')

    def test_model_cannot_redirect_resumed_export(self):
        self.interrupt(self.edit)
        out = self.turn(batch(call('batch_export', {'sources': ['另一个.psd']})))
        self.assertEqual(out['stop_reason'], 'resume_conflict')
        self.registry.call.assert_called_once()

    def test_save_as_followed_by_interruption_uses_copy(self):
        copy = self.root / 'copy.psd'
        copy.write_bytes(b'copy')
        self.registry.call.return_value = {'mode': 'headless', 'output': str(copy)}
        self.interrupt(call('resize_canvas', {'height': 800, 'output_path': str(copy)}), text='另存并导出')
        self.manifest['documents'][0]['source'] = copy.name
        self.manifest_file.write_text(json.dumps(self.manifest))
        self.registry.call.return_value = self.result
        out = self.turn(batch(self.export))
        self.assertEqual(out['stop_reason'], 'completed')
        self.assertEqual(out['tool_trace'][0]['args']['sources'], [str(copy)])

    def test_receipt_rechecked_on_resume(self):
        self.registry.call.return_value = self.result
        self.interrupt(self.export, text='导出一个尺寸')
        self.assertEqual(len(self.restart().latest_session()['pending_deliveries']), 1)
        out = self.turn(batch(self.export))
        self.assertEqual(out['stop_reason'], 'completed')
        self.assertEqual(out['task_progress']['verified_files'], 1)
        self.assertEqual(out['tool_calls_dispatched'], 0)
        self.registry.call.assert_called_once()

    def test_mutated_and_deleted_output_require_new_export(self):
        self.registry.call.return_value = self.result
        self.interrupt(self.export, text='导出一个尺寸')
        self.file.write_bytes(b'other')
        self.assertEqual(self.turn()['stop_reason'], 'needs_review')
        self.file.unlink()
        self.assertEqual(self.turn()['stop_reason'], 'needs_review')
        self.registry.call.assert_called_once()

    def test_retry_of_failed_target_survives_restart(self):
        self.registry.call.side_effect = [ValueError('找不到图层 A'), {'layer_id': 5}, self.result]
        self.interrupt(call('edit_text_layer', {'layer': 'A', 'text': '上新'}, 'failed'))
        blocked = self.turn(batch(self.export))
        self.assertTrue(blocked['tool_trace'][0]['deferred'])
        fixed = self.turn(batch(call('edit_text_layer', {'layer': 5, 'text': '上新', 'retry_of': 'failed'}),
                                self.export))
        self.assertEqual(fixed['stop_reason'], 'completed', fixed['reply'])

    def test_crash_after_dispatch_before_receipt_is_not_replayed(self):
        self.registry.call.side_effect = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self.interrupt(self.edit)
        pending = self.restart().latest_session()['pending_deliveries'][0]
        self.assertEqual(pending['in_flight'], 'edit_text_layer')
        out = self.turn(batch(self.edit))
        self.assertEqual(out['stop_reason'], 'resume_conflict')
        self.assertIn('结果未确认', out['reply'])
        self.registry.call.assert_called_once()

    def test_new_instruction_and_other_session_do_not_inherit_checkpoint(self):
        self.interrupt(self.edit)
        for sid in ('other', 'draft'):
            out = self.turn(batch(self.edit), text='再往右移20像素', context={'document_path': str(self.doc)}, sid=sid)
            self.assertFalse(out['task_progress']['resumed'])
            self.assertEqual(out['write_calls_dispatched'], 1)
        self.assertEqual(self.registry.call.call_count, 3)

    def test_resume_recognizes_resolved_layer_id_and_retains_original_destination(self):
        self.registry.call.side_effect = [
            {'mode': 'headless', 'output': str(self.doc), 'layer_id': 5}, OSError('磁盘已满'), self.result,
        ]
        self.interrupt(call('edit_text_layer', {'layer': '标题', 'dx': 20}), self.export)
        out = self.turn(batch(self.edit, call('batch_export')))
        self.assertEqual(out['stop_reason'], 'completed', out['reply'])
        self.assertTrue(out['tool_trace'][0]['reused'])
        self.assertEqual(self.registry.call.call_args.args[1]['output_dir'], str(self.root))
        self.assertIn(str(self.folder), out['reply'])

    def test_resume_keeps_layout_warning_until_original_layer_is_repaired(self):
        self.registry.call.side_effect = [
            {'layer_id': 5, 'verification_warnings': ['标题与副标题重叠']},
            {'layer_id': 5, 'verification_warnings': []}, self.result,
        ]
        self.interrupt(self.edit, self.export)
        blocked = self.turn(batch(self.export))
        self.assertTrue(blocked['tool_trace'][0]['deferred'])
        self.assertIn('重叠', blocked['reply'])
        fixed = self.turn(batch(call('edit_text_layer', {'layer': 5, 'y': 120}), self.export))
        self.assertEqual(fixed['stop_reason'], 'completed', fixed['reply'])

    def test_resume_rechecks_source_and_output_after_planning(self):
        self.registry.call.return_value = self.result
        self.interrupt(self.export, text='导出一个尺寸')

        def replace_output(**kwargs):
            self.file.write_bytes(b'other')
            return ChatTurnResult(content='已导出一个尺寸')

        self.planner.chat.side_effect = replace_output
        out = self.restart().run_turn('继续', session_id='draft')
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertNotIn('已导出一个尺寸', out['reply'])

        def replace_source(**kwargs):
            self.doc.write_bytes(b'new version')
            return batch(self.export)

        self.planner.chat.side_effect = replace_source
        out = self.restart().run_turn('继续', session_id='draft')
        self.assertEqual(out['stop_reason'], 'resume_conflict')
        self.registry.call.assert_called_once()

    def test_failed_save_as_never_falls_back_to_original_even_on_explicit_replay(self):
        copy = str(self.root / '副本.psd')
        self.registry.call.side_effect = OSError('写入失败')
        self.interrupt(call('resize_canvas', {'height': 800, 'output_path': copy}), text='另存并导出')
        out = self.turn(batch(call('edit_text_layer', {'document_path': str(self.doc), 'layer': 5, 'dx': 20})))
        self.assertEqual(out['stop_reason'], 'resume_conflict')
        self.registry.call.assert_called_once()

    def test_refuses_redirect_to_a_new_output_folder(self):
        self.registry.call.return_value = self.result
        self.interrupt(self.export, text='导出一个尺寸')
        out = self.turn(batch(call('batch_export', {'output_dir': str(self.root / 'other')})))
        self.assertEqual(out['stop_reason'], 'resume_conflict')
        self.registry.call.assert_called_once()

    def test_manifest_must_match_source_and_refer_to_distinct_local_files(self):
        for change in ('source', 'file', 'duplicate'):
            with self.subTest(change=change):
                doc = {'source': self.doc.name, 'outputs': [{'file': self.file.name, 'bytes': 5}]}
                if change == 'source':
                    doc['source'] = '另一稿.psd'
                elif change == 'file':
                    (self.root / 'outside').write_bytes(b'cover')
                    doc['outputs'][0]['file'] = '../outside'
                else:
                    doc['outputs'] *= 2
                self.manifest['documents'] = [doc]
                self.manifest_file.write_text(json.dumps(self.manifest))
                self.registry.call.return_value = self.result
                out = self.turn(batch(self.export), text='导出', context={'document_path': str(self.doc)})
                self.assertEqual(out['stop_reason'], 'needs_review')
                self.assertEqual(out['task_progress']['verified_files'], 0)

    def test_failed_checkpoint_prevents_dispatch(self):
        with patch('agent.orchestrator._atomic_write_json', side_effect=OSError('无写入空间')):
            out = self.interrupt(self.edit)
        self.assertEqual(out['stop_reason'], 'resume_conflict')
        self.registry.call.assert_not_called()


class TurnReplay(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        env = patch.dict(os.environ, LAYERLIGHT_HOME=temp.name, PYIXIA_OFFLOAD_DIR=temp.name)
        env.start()
        self.addCleanup(env.stop)
        self.cfg = AgentConfig(max_steps_per_turn=8, max_turn_cost_cny=0.05)
        self.planner = Mock()
        self.registry = DesignToolRegistry(SimpleNamespace(is_bridge=False), self.planner, self.cfg)
        self.registry.call = Mock(return_value={'ok': True})
        self.orch = AgentOrchestrator(self.cfg, self.registry, self.planner, self.root)
        self.events = []

    def replay(self, *script, emit=None):
        responses = iter([*script, ChatTurnResult(content='结束')])

        def chat(messages, **kwargs):
            check_history(self, messages)
            return next(responses)

        self.planner.chat.side_effect = chat

        def record(event, data):
            self.events.append((event, data))
            if emit:
                emit(event, data)
            elif event == 'approval_required':
                self.fail('意外请求审批')

        out = self.orch.run_turn('调整海报', session_id='poster', emit=record,
                                 context={'document_path': '测试稿.psd'})
        check_history(self, self.orch.get_or_create_session('poster').messages)
        self.assertEqual([e for e, _ in self.events].count('done'), 1)
        self.assertEqual(len(out['tool_trace']), sum(e == 'tool_result' for e, _ in self.events))
        return out

    def test_document_index_pages_and_nested_search(self):
        from agent.context_opt import compact_json, layer_page, offload_large_tool_result
        from agent.layer_context import find_layer

        children = [{'id': i, 'name': f'题注 {i}', 'kind': 'Type'} for i in range(1, 106)]
        children[-1]['text'] = {'content': '春日新品'}
        children[0]['name'] = '105'
        doc = {'layers': [{'id': 0, 'name': '商品组', 'kind': 'Group', 'children': children}]}
        self.assertEqual(find_layer(doc['layers'], 105)[0]['id'], 105)
        self.assertEqual(find_layer(doc['layers'], '105')[0]['id'], 1)
        self.assertIsNone(find_layer(doc['layers'], 106)[0])
        page = offload_large_tool_result('doc_summary', doc)
        seen = []
        while True:
            self.assertEqual(page['offset'], len(seen))
            self.assertEqual(page['match_count'], 106)
            self.assertLessEqual(len(compact_json(page)), 1400)
            seen.extend(int(line.split('#')[1].split()[0]) for line in page['layers_dsl'].splitlines())
            if 'next_offset' not in page:
                break
            self.assertGreater(page['next_offset'], page['offset'])
            page = layer_page(doc, offset=page['next_offset'])
        self.assertEqual(seen, list(range(106)))
        self.assertEqual(layer_page(doc, '商品组')['match_count'], 106)
        for query in ['#105', '春日']:
            data = layer_page(doc, query)
            self.assertEqual(data['match_count'], 1)
            self.assertIn('商品组 / #105 Type', data['layers_dsl'])
            self.assertIn('春日新品', data['layers_dsl'])
        with self.assertRaises(ValueError):
            layer_page(doc, offset=-1)

    def test_live_canvas_refresh_after_edits_compaction_and_restart(self):
        from agent.engine_backend import EngineBackend

        bridge = Mock(kind='desktop')
        state = {
            'session': {'active': 0, 'documents': [{'index': i, 'revision': 3} for i in range(2)]},
            'document': {'name': '未命名', 'width': 800, 'height': 600, 'selectedLayers': [1]},
            'layers': [{'id': 1, 'name': '标题', 'kind': 'Type', 'text': {'text': '春日新品'}}],
        }
        bridge.call.return_value = state
        self.registry.backend = EngineBackend(bridge=bridge, snapshot_dir=self.root / 'snapshots')
        self.planner.chat.return_value = ChatTurnResult(content='收到')

        def turn():
            self.orch.run_turn('继续改稿', session_id='live')
            messages = self.orch.get_or_create_session('live').messages
            check_history(self, messages)
            self.assertEqual(messages[-2]['role'], 'user')
            return messages[-2]['content']

        first = turn()
        self.assertIn('rev=3', first)
        self.assertIn('春日新品', first)
        self.assertNotIn('春日新品', turn())
        state['layers'][0]['text']['text'] = '夏日新品'
        self.assertIn('夏日新品', turn())
        state['document']['selectionBounds'] = [20, 10, 80, 40]
        self.assertIn('选区=[20, 10, 80, 40]', turn())
        del state['document']['selectionBounds']
        self.assertIn('无选区', turn())
        state['document']['selectedLayers'] = [2]
        self.assertIn('选中图层=[2]', turn())
        state['session']['active'] = 1
        self.assertIn('夏日新品', turn())
        self.assertNotIn('夏日新品', turn())
        session = self.orch.get_or_create_session('live')
        self.assertEqual(session.epoch_compactions, 0)
        session.messages[2]['content'] = 'A' * 30000
        self.assertIn('夏日新品', turn())
        self.assertEqual(session.epoch_compactions, 1)
        self.assertIn('继续改稿', session.messages[1]['content'])
        self.assertNotIn('春日新品', session.messages[1]['content'])
        self.orch = AgentOrchestrator(self.cfg, self.registry, self.planner, self.root)
        self.assertIn('夏日新品', turn())
        bridge.call.side_effect = RuntimeError('断开')
        self.assertIn('勿沿用旧图层 ID', turn())
        bridge.call.side_effect = None
        self.assertIn('夏日新品', turn())

    def test_switch_during_approval_stops_remaining_writes(self):
        state = {'document': '未命名', 'tab_index': 0, 'layers': [{'name': '标题', 'id': 1}]}
        self.registry.backend = SimpleNamespace(is_bridge=True, inspect=Mock(return_value=state))

        def approve(event, data):
            if event == 'approval_required':
                state['tab_index'] = 1
                self.orch.resolve_approval(data['approval_id'], True)

        out = self.replay(batch(call('place_generated_layer', {'prompt': '树'}),
                                call('edit_text_layer', {'layer': 1, 'text': '新款'})), emit=approve)
        self.registry.call.assert_not_called()
        self.assertEqual(out['stop_reason'], 'canvas_changed')
        self.assertEqual(len(out['tool_trace']), 2)
        self.assertTrue(all(item['blocked'] for item in out['tool_trace']))

    def test_disconnect_during_planning_does_not_fall_back_to_disk(self):
        state = {'document': '测试稿.psd', 'layers': [{'name': '标题', 'id': 1}]}
        self.registry.backend = SimpleNamespace(is_bridge=True, inspect=Mock(return_value=state))

        def disconnect(event, data):
            if event == 'step_start':
                self.registry.backend.is_bridge = False

        out = self.replay(batch(call('edit_text_layer', {'layer': 1, 'text': '新款'})), emit=disconnect)
        self.registry.call.assert_not_called()
        self.assertEqual(out['stop_reason'], 'canvas_changed')

    def test_repair_ids_and_recover_args(self):
        out = self.replay(batch(
            call('doc_summary', 'null'), call('run_tool', '[]', 'same'),
            call('run_tool', {'name': 'resize_canvas', 'arguments': 'bad'}, 'same'),
            call('describe_tool', '{"names":2}'), call('doc_summary', '{'),
            call('command_batch', '{"commands":42}')),
            batch(call('run_tool', {'name': 'doc_summary', 'arguments': {}})))
        self.assertEqual([t['ok'] for t in out['tool_trace']], [False] * 6 + [True])
        self.registry.call.assert_called_once()
        self.assertEqual(self.registry.call.call_args.args, ('doc_summary', {'document_path': '测试稿.psd'}))

    def test_cost_after_planning_blocks_all_before_approval(self):
        out = self.replay(batch(call('place_generated_layer', '{"prompt":"树"}'),
                                call('doc_summary'), tokens=10000))
        self.registry.call.assert_not_called()
        self.assertEqual(out['stop_reason'], 'cost_limit')
        self.assertEqual(len(out['tool_trace']), 2)
        self.assertTrue(all(t['blocked'] for t in out['tool_trace']))
        self.assertNotIn('已完整保留', out['reply'])

    def test_vision_usage_blocks_later_write_in_same_batch(self):
        def observe(name, args, usage_sink):
            usage_sink.add('vision', {'completion_tokens': 10000})
            return {'ok': True}

        self.registry.call.side_effect = observe
        out = self.replay(batch(call('canvas_observe', {'question': '标题是否遮挡？'}), call('resize_canvas', '{"height":900}')))
        self.assertEqual(self.registry.call.call_count, 1)
        self.assertEqual(out['stop_reason'], 'cost_limit')
        self.assertTrue(out['tool_trace'][1]['blocked'])

    def test_repeated_blocked_batches_end_early(self):
        out = self.replay(*(batch(call('describe_tool', '{"names":["resize_canvas"]}')) for _ in range(7)))
        self.assertEqual(out['stop_reason'], 'no_progress')
        self.assertEqual(self.planner.chat.call_count, 4)
        self.assertEqual([t['ok'] for t in out['tool_trace']], [True, True, False, False])

    def test_decline_applies_to_repeated_request(self):
        def decline(event, data):
            if event == 'approval_required':
                self.orch.resolve_approval(data['approval_id'], False)

        args = {'commands': [{'id': ' layer.flattenImage '}]}
        out = self.replay(batch(call('command_batch', args),
                                call('run_tool', {'name': 'command_batch', 'arguments': args})), emit=decline)
        self.registry.call.assert_not_called()
        self.assertEqual(sum(e == 'approval_required' for e, _ in self.events), 1)
        self.assertTrue(out['tool_trace'][0]['cancelled'])
        self.assertTrue(out['tool_trace'][1]['blocked'])

    def test_pause_during_approval_then_cancel_rejects_late_approval(self):
        approvals = []

        def stop(event, data):
            if event == 'approval_required':
                approvals.append(data['approval_id'])
                self.orch.control_session('poster', 'pause')
            if event == 'task_state' and data['state'] == 'paused':
                self.orch.cancel_session('poster', data['turn_id'])

        args = {'commands': [{'id': 'layer.flattenImage'}]}
        result = self.replay(batch(call('command_batch', args)), emit=stop)
        self.assertEqual(result['stop_reason'], 'cancelled')
        self.assertEqual([e['state'] for k, e in self.events if k == 'task_state'],
                         ['pausing', 'paused', 'stopping'])
        self.registry.call.assert_not_called()
        with self.assertRaises(KeyError):
            self.orch.resolve_approval(approvals[0], True)

    def test_cancel_before_dispatch_prevents_current_and_following_edits(self):
        def cancel(event, data):
            if event == 'tool_call':
                self.orch.cancel_session('poster')

        out = self.replay(batch(call('resize_canvas', '{"height":900}'), call('doc_summary')), emit=cancel)
        self.registry.call.assert_not_called()
        self.assertTrue(out['cancelled'])
        self.assertEqual(len(out['tool_trace']), 2)
        self.assertTrue(all(t['cancelled'] for t in out['tool_trace']))

    def test_reentrant_turn_cannot_replace_running_turn(self):
        def reenter(event, data):
            if event == 'session':
                with self.assertRaisesRegex(RuntimeError, '正在执行'):
                    self.orch.run_turn('第二条消息', session_id='poster')
                self.assertTrue(self.orch.cancel_session('poster')['cancelled'])

        self.assertTrue(self.replay(emit=reenter)['cancelled'])
        self.events.clear()
        self.assertEqual(self.replay()['reply'], '结束')

    def test_persisted_tail_does_not_begin_inside_batch(self):
        session = self.orch.get_or_create_session('poster')
        for i in range(28):
            session.messages.extend([
                {'role': 'user', 'content': str(i)},
                {'role': 'assistant', 'content': '', 'tool_calls': [call('doc_summary', cid=str(i))]},
                {'role': 'tool', 'tool_call_id': str(i), 'content': '{}'},
            ])
        session.messages.append({'role': 'assistant', 'content': '结束'})
        self.orch._save_session(session)
        restarted = AgentOrchestrator(self.cfg, self.registry, self.planner, self.root)
        messages = restarted.get_or_create_session('poster').messages
        check_history(self, messages)
        self.assertEqual(messages[1]['role'], 'user')
        self.assertEqual(messages[-1]['content'], '结束')

    def test_external_quota_cannot_be_bypassed_by_engine_hint(self):
        def approve(event, data):
            if event == 'approval_required':
                self.orch.resolve_approval(data['approval_id'], True)

        args = {'prompt': '树', 'engine': 'content_aware'}
        out = self.replay(batch(call('place_generated_layer', args),
                                call('place_generated_layer', {'prompt': '花'}),
                                call('generative_fill', {'engine': 'content_aware'})), emit=approve)
        self.assertEqual([t['ok'] for t in out['tool_trace']], [True, False, True])
        self.assertEqual(sum(e == 'approval_required' for e, _ in self.events), 1)
        self.assertEqual(self.registry.call.call_count, 2)

    def test_incomplete_stream_never_applies_partial_writes(self):
        from agent.model_client import OpenAICompatClient

        client = OpenAICompatClient(self.cfg)
        delta = {'tool_calls': [call('resize_canvas', '{"height":1000}')]}
        frame = ('data: ' + json.dumps({'choices': [{'delta': delta}]})).encode()
        for tail in ([], [b'data: {', b'data: [DONE]']):
            with self.subTest(tail=tail):
                self.events.clear()
                turn = client._parse_stream([frame, *tail], 'mock', lambda *_: None)
                self.assertEqual(self.replay(turn)['stop_reason'], 'incomplete')
                self.registry.call.assert_not_called()

    def test_step_limit_retains_snapshot_and_new_turn_gets_fresh_budget(self):
        self.cfg.max_steps_per_turn = 1
        self.registry.call.return_value = {'snapshot_id': 'snapshot-1'}
        out = self.replay(batch(call('resize_canvas', {'height': 800}), tokens=5000))
        self.assertEqual(out['stop_reason'], 'step_limit')
        self.assertIn('snapshot-1', out['reply'])
        self.events.clear()
        self.cfg.max_steps_per_turn = 3
        out = self.replay(batch(call('doc_summary'), tokens=5000))
        self.assertEqual(out['stop_reason'], 'completed')
        self.assertAlmostEqual(out['turn_cost_cny'], 0.04)
        self.assertAlmostEqual(out['usage']['estimated_cost_cny'], 0.08)

    def test_cancel_pending_approval_and_reject_late_response(self):
        def cancel(event, data):
            if event == 'approval_required':
                self.orch.cancel_session('poster')
                with self.assertRaises(KeyError):
                    self.orch.resolve_approval(data['approval_id'], True)

        out = self.replay(batch(call('place_generated_layer', {'prompt': '树'})), emit=cancel)
        self.assertFalse(self.orch._approvals)
        self.registry.call.assert_not_called()
        self.assertTrue(out['cancelled'])

    def test_sync_approval_defaults_to_no_without_listener(self):
        request = batch(call('place_generated_layer', {'prompt': '树'}))
        self.planner.chat.side_effect = [request, ChatTurnResult(content='结束')] * 2
        with patch.object(self.orch, '_request_approval', side_effect=AssertionError('没有监听者时禁止等待')):
            out = self.orch.run_turn('生图')
            self.assertTrue(out['tool_trace'][0]['cancelled'])
            self.registry.call.assert_not_called()
            confirm = Mock(return_value=True)
            self.orch.run_turn('生图', confirm=confirm)
            confirm.assert_called_once()
            self.registry.call.assert_called_once()

    def test_model_outage_after_writes_retains_receipt_and_only_valid_snapshots(self):
        from agent.model_client import ModelAPIError

        self.registry.call.side_effect = [
            {'snapshot_id': 'keep'}, {'snapshot_id': 'restored'},
            {'snapshot_id': 'restored', 'restored': True}, {'delivery_dir': '/tmp/出图'},
        ]
        self.planner.chat.side_effect = [
            batch(call('resize_canvas', {'height': 900}), call('edit_text_layer', {'layer': 2}),
                  call('snapshot_undo', {'action': 'undo'}), call('batch_export')),
            ModelAPIError('连接中断'),
        ]
        out = self.orch.run_turn('改稿', session_id='outage', context={'document_path': '海报.psd'},
                                 emit=lambda e, d: self.events.append((e, d)))
        self.assertEqual(self.registry.call.call_count, 4)
        self.assertEqual(self.events[-1], ('done', out))
        self.assertEqual(out['stop_reason'], 'planner_error')
        self.assertIn('keep', out['reply'])
        self.assertNotIn('restored', out['reply'])
        self.assertIn('/tmp/出图', out['reply'])
        check_history(self, self.orch.get_or_create_session('outage').messages)

    def test_export_retry_after_save_recovers_intended_path(self):
        dest = str(self.root / '另存.psd')
        save = call('resize_canvas', {'height': 900, 'output_path': dest})
        self.registry.call.side_effect = [
            OSError('磁盘已满'), {'mode': 'headless', 'output': dest}, {'delivery_dir': '成稿'},
        ]
        out = self.replay(batch(save, call('batch_export')), batch(save, call('batch_export')))
        self.assertEqual([item['ok'] for item in out['tool_trace']], [False, False, True, True])
        self.assertEqual(out['pending_issues'], [])
        self.assertEqual(out['stop_reason'], 'completed')

    def test_unresolved_write_cannot_export_or_stream_a_success_claim(self):
        self.registry.call.side_effect = ValueError('找不到图层「产品标题」')
        fake = '已经修改并全部导出。'

        def chat(messages, on_delta, **kwargs):
            if messages[-1]['role'] == 'user':
                return batch(call('edit_text_layer', {'layer': '产品标题', 'text': '新品'}),
                             call('run_tool', {'name': 'batch_export', 'arguments': {}}))
            self.assertTrue(json.loads(messages[-1]['content'])['deferred'])
            on_delta('content', fake)
            return ChatTurnResult(content=fake)

        self.planner.chat.side_effect = chat
        out = self.orch.run_turn('改标题并导出', session_id='poster',
                                 context={'document_path': '测试稿.psd'},
                                 emit=lambda e, d: self.events.append((e, d)))
        self.assertEqual(self.registry.call.call_count, 1)
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertEqual([i['kind'] for i in out['pending_issues']], ['write_failed', 'export_failed'])
        self.assertIn('找不到图层', out['reply'])
        self.assertIn('未导出', out['reply'])
        self.assertNotIn(fake, str(self.events))
        self.assertEqual(self.events[-1], ('done', out))
        restarted = AgentOrchestrator(self.cfg, self.registry, self.planner, self.root)
        session = restarted.get_or_create_session('poster')
        self.assertNotIn(fake, str(session.messages))
        self.assertEqual(session.messages[-1]['content'], out['reply'])
        self.assertEqual(session.ui_items[-1]['text'], out['reply'])
        check_history(self, session.messages)

    def test_export_checks_only_affected_sources_and_rechecks_repaired_layer(self):
        def edit(layer):
            return call('edit_text_layer', {'layer': layer, 'align': 'center'})

        export = call('batch_export', {'sources': ['./测试稿.psd', '其他.psd']})
        self.registry.call.side_effect = [
            {'layer_id': 5, 'verification_warnings': ['截字']},
            {'layers': []},
            {'layer_id': 6, 'verification_warnings': []},
            {'delivery_dir': '其他'},
            {'layer_id': 5, 'verification_warnings': []},
            {'delivery_dir': '全部'},
        ]
        out = self.replay(batch(edit(5), call('doc_summary'), edit(6), export,
                                call('batch_export', {'sources': ['其他.psd']})),
                          batch(edit(5), export))
        trace = out['tool_trace']
        self.assertTrue(trace[3]['deferred'])
        self.assertIn('#5', trace[3]['error'])
        self.assertTrue(trace[4]['ok'] and trace[6]['ok'])
        self.assertEqual(out['pending_issues'], [])
        self.assertEqual(out['stop_reason'], 'completed')

    def test_deferred_export_stays_pending_until_retry(self):
        edit = call('edit_text_layer', {'layer': 5, 'text': '标题'})
        self.registry.call.side_effect = [
            {'layer_id': 5, 'verification_warnings': ['越界']},
            {'layer_id': 5, 'verification_warnings': []},
        ]
        out = self.replay(batch(edit, call('batch_export')), batch(edit))
        self.assertEqual([p['kind'] for p in out['pending_issues']], ['export_failed'])
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertIn('重新导出', out['reply'])

    def test_undo_of_fix_restores_warning_and_save_as_inherits_it(self):
        self.registry.call.side_effect = [
            {'layer_id': 5, 'verification_warnings': ['截字'], 'snapshot_id': 's1'},
            {'layer_id': 5, 'verification_warnings': [], 'snapshot_id': 's2'},
            {'snapshot_id': 's2', 'restored': True},
            {'mode': 'headless', 'output': '副本.psd'},
        ]
        out = self.replay(batch(call('create_text_layer', {'text': '标题'}),
                                call('edit_text_layer', {'layer': 5, 'size_px': 24}),
                                call('snapshot_undo', {'action': 'undo'}),
                                call('resize_canvas', {'height': 860, 'output_path': '副本.psd'}),
                                call('batch_export')))
        self.assertTrue(out['tool_trace'][-1]['deferred'])
        self.assertIn('截字', out['reply'])
        self.assertIn('副本.psd 未导出', out['reply'])

    def test_live_warning_cannot_be_bypassed_by_explicit_sources(self):
        state = {'document': str(self.root / '海报.psd'), 'tab_index': 0, 'layers': []}
        self.registry.backend = SimpleNamespace(is_bridge=True, inspect=Mock(return_value=state))
        self.registry.call.return_value = {'layer_id': 8, 'verification_warnings': ['文字越界']}
        out = self.replay(batch(call('create_text_layer', {'text': '新品'}),
                                call('batch_export', {'sources': [state['document']]})))
        self.assertEqual(self.registry.call.call_count, 1)
        self.assertTrue(out['tool_trace'][-1]['deferred'])

    def test_malformed_edit_does_not_release_unmodified_export(self):
        for malformed in (call('edit_text_layer', '{"layer":'),
                          call('run_tool', {'name': 'edit_text_layer', 'arguments': []})):
            self.events.clear()
            out = self.replay(batch(malformed, call('batch_export')))
            self.registry.call.assert_not_called()
            self.assertTrue(out['tool_trace'][-1]['deferred'])

    def test_truncated_final_reply_is_not_completed(self):
        out = self.replay(ChatTurnResult(content='已经', finish_reason='length'))
        self.assertEqual(out['stop_reason'], 'incomplete')
        self.assertNotIn('已经', out['reply'])

    def test_export_requires_evidence_and_does_not_leak_unverified_text(self):
        for index, message in enumerate(['改标题并导出', '请导出', '改标题']):
            with self.subTest(message=message):
                events = []

                def chat(messages, on_delta, **kwargs):
                    if index == 0 and messages[-1]['role'] == 'user':
                        return batch(call('edit_text_layer', {'layer': 5, 'text': '夏日'}))
                    on_delta('content', '已改好并导出三个尺寸')
                    return ChatTurnResult(content='已改好并导出三个尺寸')

                self.planner.chat.side_effect = chat
                out = self.orch.run_turn(message, emit=lambda e, d: events.append((e, d)))
                self.assertEqual(out['stop_reason'], 'needs_review')
                self.assertIn('未导出', out['reply'])
                self.assertNotIn('已改好并导出', str(events))

    def test_verified_export_and_question(self):
        file = self.root / 'A.png'
        file.write_bytes(b'png')
        self.registry.call.return_value = {
            'delivery_dir': str(self.root),
            'manifest': {'documents': [{'outputs': [{'file': file.name, 'bytes': 3}]}]},
        }
        for expected in ('completed', 'needs_review'):
            self.planner.chat.side_effect = [batch(call('batch_export')), ChatTurnResult(content='已导出')]
            self.assertEqual(self.orch.run_turn('帮我导出')['stop_reason'], expected)
            file.unlink(missing_ok=True)
        for text in ('如何导出？', '先不导出'):
            self.planner.chat.side_effect = [ChatTurnResult(content='收到')]
            self.assertEqual(self.orch.run_turn(text)['stop_reason'], 'completed')

    def test_export_cannot_skip_required_title_change_or_follow_undo(self):
        for calls in ([], [call('edit_text_layer', {'layer': 5, 'text': '上新'}),
                           call('snapshot_undo', {'action': 'undo'})]):
            self.registry.call.reset_mock()
            self.registry.call.side_effect = [{'snapshot_id': 's'}, {'snapshot_id': 's', 'restored': True}]
            self.planner.chat.side_effect = [batch(*calls, call('batch_export')), ChatTurnResult(content='已完成')]
            out = self.orch.run_turn('改标题并导出', context={'document_path': 'A.psd'})
            self.assertEqual(out['stop_reason'], 'needs_review')
            self.assertEqual(self.registry.call.call_count, len(calls))
            self.assertTrue(out['tool_trace'][-1]['deferred'])

    def test_distinct_targets_cannot_clear_failure_using_identical_text(self):
        self.registry.call.side_effect = [ValueError('找不到图层「A」'), {'layer_id': 2}]
        out = self.replay(batch(call('edit_text_layer', {'layer': 'A', 'text': '上新'}),
                                call('edit_text_layer', {'layer': 'B', 'text': '上新'}),
                                call('batch_export')))
        self.assertEqual(self.registry.call.call_count, 2)
        self.assertTrue(out['tool_trace'][-1]['deferred'])
        self.assertIn('找不到图层「A」', out['reply'])

    def test_failed_vision_is_not_a_successful_observation(self):
        self.registry.call.side_effect = ValueError('没有预览')
        out = self.replay(batch(call('canvas_observe', {'question': '有重叠吗'})),
                          ChatTurnResult(content='我看过了，没有重叠'))
        self.assertEqual(out['stop_reason'], 'needs_review')
        self.assertNotIn('我看过了', out['reply'])

    def test_model_can_fix_failed_call_after_feedback(self):
        self.registry.call.side_effect = [ValueError('找不到图层'), {'snapshot_id': 's1'}]
        out = self.replay(batch(call('edit_text_layer', {'layer': '标题', 'text': '新标题'}, 'missing')),
                          batch(call('edit_text_layer', {'layer': '海报标题', 'text': '新标题',
                                                         'retry_of': 'missing'})))
        self.assertEqual([t['ok'] for t in out['tool_trace']], [False, True])
        self.assertEqual(out['tool_trace'][-1]['result']['snapshot_id'], 's1')
        self.assertEqual(out['pending_issues'], [])
        self.assertEqual(out['stop_reason'], 'completed')

    def test_undo_allows_recreating_same_text(self):
        text = call('create_text_layer', {'text': '春日上新'})
        out = self.replay(batch(text, call('snapshot_undo', {'action': 'list'}), text),
                          batch(call('snapshot_undo', {'action': 'undo'}), text))
        self.assertEqual([t['ok'] for t in out['tool_trace']], [True, True, False, True, True])

    def test_invalid_approval_type_and_second_response_cannot_override_denial(self):
        def decline(event, data):
            if event == 'approval_required':
                with self.assertRaises(ValueError):
                    self.orch.resolve_approval(data['approval_id'], 'false')
                self.orch.resolve_approval(data['approval_id'], False)
                with self.assertRaises(KeyError):
                    self.orch.resolve_approval(data['approval_id'], True)

        self.replay(batch(call('place_generated_layer', {'prompt': '树'})), emit=decline)
        self.registry.call.assert_not_called()

    def test_interrupted_approval_cleans_up_and_can_resume(self):
        def disconnect(event, data):
            if event == 'approval_required':
                raise ConnectionError('监听端退出')

        with self.assertRaises(ConnectionError):
            self.replay(batch(call('place_generated_layer', {'prompt': '树'})), emit=disconnect)
        self.registry.call.assert_not_called()
        self.assertFalse(self.orch._approvals)
        self.events.clear()
        self.assertEqual(self.replay()['stop_reason'], 'completed')

    def test_valid_fragmented_stream_and_missing_required_field(self):
        from agent.model_client import OpenAICompatClient

        client = OpenAICompatClient(self.cfg)
        chunks = [call('create_text_layer', '{"text":'), call('', '"标题"}')]
        frames = [('data: ' + json.dumps({'choices': [{'delta': {'tool_calls': [tc]}}]})).encode()
                  for tc in chunks]
        turn = client._parse_stream([*frames, b'data: [DONE]'], 'mock', lambda *_: None)
        out = self.replay(batch(call('create_text_layer')), turn)
        self.assertTrue(out['tool_trace'][0]['invalid_arguments'])
        self.assertTrue(out['tool_trace'][1]['ok'])
        self.registry.call.assert_called_once()
        self.assertEqual(self.registry.call.call_args.args[1]['text'], '标题')

    def test_failed_save_as_does_not_fall_back_to_source(self):
        save = call('resize_canvas', {'height': 860, 'output_path': '新稿.psd'})
        edit = call('edit_text_layer', {'layer': '标题', 'text': '春日新品'})
        self.registry.call.side_effect = [
            OSError('磁盘已满'), {'mode': 'headless', 'output': '/tmp/新稿.psd'}, {'ok': True},
        ]
        out = self.replay(batch(save, edit, call('batch_export')), batch(save, edit))
        trace = out['tool_trace']
        self.assertEqual([t['ok'] for t in trace], [False, False, False, True, True])
        self.assertTrue(trace[1]['blocked'] and trace[2]['blocked'])
        self.assertEqual(trace[-1]['args']['document_path'], '/tmp/新稿.psd')
        self.assertEqual(self.registry.call.call_count, 3)

    def test_copy_persists_but_explicit_inputs_take_precedence(self):
        self.registry.call.return_value = {'mode': 'headless', 'output': '副本.psd'}
        self.replay(batch(call('resize_canvas', {'height': 860, 'output_path': '副本.psd'})))
        new = AgentOrchestrator(self.cfg, self.registry, self.planner, self.root)
        self.planner.chat.side_effect = [
            batch(call('doc_summary'), call('batch_export', {'sources': ['参考.psd']}),
                  call('snapshot_undo', {'action': 'list'})), ChatTurnResult(content='结束'),
        ]
        out = new.run_turn('继续', session_id='poster')
        read, export, undo = out['tool_trace']
        self.assertEqual(read['args']['document_path'], '副本.psd')
        self.assertEqual(export['args']['sources'], ['参考.psd'])
        self.assertEqual(undo['args']['document_path'], '副本.psd')
        self.assertEqual(out['active_document'], '副本.psd')

    def test_disk_undo_rejects_newer_manual_save_even_after_another_agent_edit(self):
        from agent.engine_backend import EngineBackend
        backend = EngineBackend(snapshot_dir=self.root / 'history')
        doc = self.root / 'a.psd'
        doc.write_bytes(b'original')

        def write(tmp):
            tmp.write_bytes(b'agent')
            return {}

        old = backend.edit_disk_file(doc, 'first', write)['snapshot_id']
        doc.write_bytes(b'manual')
        with self.assertRaisesRegex(RuntimeError, '改变'):
            backend.undo_snapshot(old)
        self.assertEqual(doc.read_bytes(), b'manual')
        new = backend.edit_disk_file(doc, 'second', write)['snapshot_id']
        with self.assertRaises(RuntimeError):
            backend.undo_snapshot(old)
        backend.undo_snapshot(new)
        with self.assertRaises(RuntimeError):
            backend.undo_snapshot(old)
        self.assertEqual(doc.read_bytes(), b'manual')
        self.assertEqual(len(backend.list_snapshots()), 1)

    def test_bridge_undo_is_scoped_and_keeps_failed_history(self):
        from agent.engine_backend import EngineBackend, BridgeError
        backend = EngineBackend(snapshot_dir=self.root / 'history')
        doc = self.root / 'a.psd'
        doc.write_bytes(b'original')
        backend.create_snapshot('disk', str(doc))
        doc.write_bytes(b'manual')
        state = {'document': {'name': 'live'}, 'session': {'active': 0}}
        bridge = Mock(kind='desktop')
        commands = []

        def dispatch(method, params):
            if method == 'ui.inspect':
                return state
            commands.append(params['command'])
            if params['command'] == 'history.newSnapshot':
                return {'snapshot': 10}
            raise BridgeError('撤销不可用')

        bridge.call.side_effect = dispatch
        backend._bridge = bridge
        with self.assertRaises(ValueError):
            backend.undo_snapshot()
        self.assertEqual(doc.read_bytes(), b'manual')
        snap = backend.create_snapshot('live')
        state['session']['active'] = 1
        with self.assertRaises(ValueError):
            backend.undo_snapshot(snap.snapshot_id)
        self.assertEqual(commands, ['history.newSnapshot'])
        state['session']['active'] = 0
        with self.assertRaises((RuntimeError, BridgeError)):
            backend.undo_snapshot(snap.snapshot_id)
        self.assertIn(snap.snapshot_id, [s['snapshot_id'] for s in backend.list_snapshots()])

    def test_relative_write_replay_until_undo(self):
        move = call('edit_text_layer', {'layer': 5, 'dx': 20})
        out = self.replay(batch(move), batch(move), batch(call('snapshot_undo', {'action': 'undo'}), move))
        self.assertEqual([t['ok'] for t in out['tool_trace']], [True, False, True, True])

    def test_false_string_is_rejected_before_execution(self):
        out = self.replay(batch(call('set_layer_props', {'layer': 5, 'visible': 'false'})))
        self.registry.call.assert_not_called()
        self.assertTrue(out['tool_trace'][0]['invalid_arguments'])

    def test_waiting_for_image_rechecks_target_and_reuses_generated_asset(self):
        png = (Path(__file__).resolve().parents[1] / 'examples/templates/海蓝款.png').read_bytes()
        for case in ('cancel', 'switch', 'revision', 'retry'):
            with self.subTest(case=case):
                backend = Mock(is_bridge=True, _bridge=None)
                backend.bridge_workspace_dir.return_value = self.root
                state = {'document': 'A', 'tab_index': 0, 'revision': 2, 'width': 900, 'height': 700}
                backend.inspect.side_effect = lambda *_: dict(state)
                backend.execute_commands.side_effect = [RuntimeError('置入失败'), {'mode': 'bridge'}]
                model = Mock()
                reg = DesignToolRegistry(backend, model, self.cfg)
                orch = AgentOrchestrator(self.cfg, reg, model, self.root)

                def provider(*args, **kwargs):
                    if case == 'cancel':
                        orch.cancel_session(case)
                    elif case == 'switch':
                        state['tab_index'] = 1
                    elif case == 'revision':
                        state['revision'] += 1
                    return png

                model.generate_image.side_effect = provider
                step = batch(call('place_generated_layer', {'prompt': '树'}))
                model.chat.side_effect = [step, step, ChatTurnResult(content='结束')]
                with patch('agent.tools_registry.prepare_subject_rgba_png', return_value=(png, {'cutout_mode': 'none', 'fg_ratio': 1.0})):
                    out = orch.run_turn('置入树', session_id=case, auto_approve=True)
                self.assertEqual(model.generate_image.call_count, 1)
                if case == 'retry':
                    self.assertEqual(backend.execute_commands.call_count, 2)
                    self.assertTrue(out['tool_trace'][-1]['ok'])
                else:
                    backend.execute_commands.assert_not_called()
                    self.assertEqual(out['stop_reason'], 'cancelled' if case == 'cancel' else 'canvas_changed')

    def test_repeated_compaction_keeps_bounded_user_constraints(self):
        from agent.context_opt import maybe_compact_epoch
        from agent.orchestrator import _history_tail

        messages = [{'role': 'system', 'content': '固定'}]
        for turn in range(12):
            text = '[画布上下文：当前文档：品牌.psd；参考图：A]\n保留原始商标' if turn == 0 else '继续'
            messages.extend([{'role': 'user', 'content': text}, {'role': 'assistant', 'content': '进度'}])
            maybe_compact_epoch(messages, char_threshold=1)
        tail = _history_tail(messages, limit=4)
        self.assertEqual(str(tail).count('保留原始商标'), 1)
        self.assertIn('品牌.psd', str(tail))
        self.assertNotIn('参考图', str(tail))

    def test_distinct_writes_and_calls_have_separate_limits(self):
        self.cfg.max_writes_per_turn = 2
        out = self.replay(batch(*(call('edit_text_layer', {'layer': i, 'dx': 1}) for i in range(20))))
        self.assertEqual(out['stop_reason'], 'tool_limit')
        self.assertEqual(out['write_calls_dispatched'], 2)
        self.assertEqual(self.registry.call.call_count, 2)
        self.assertEqual(len(out['tool_trace']), 20)
        self.events.clear()
        self.cfg.max_tool_calls_per_turn = 1
        out = self.replay(batch(call('doc_summary'), call('place_generated_layer', {'prompt': '树'})))
        self.assertEqual(out['stop_reason'], 'tool_limit')
        self.assertEqual(out['tool_calls_dispatched'], 1)
        self.assertEqual(out['write_calls_dispatched'], 0)

    def test_unreported_usage_is_counted_and_persisted(self):
        out = self.replay()
        self.assertFalse(out['turn_usage_complete'])
        self.assertEqual(out['usage']['calls'], 1)
        restarted = AgentOrchestrator(self.cfg, self.registry, self.planner, self.root)
        stats = restarted.get_or_create_session('poster').usage
        self.assertEqual(stats.missing_usage_calls, 1)
        self.assertEqual(stats.calls, 1)

    def test_live_calibration_tracks_version_and_rejects_intervening_save(self):
        from agent.engine_backend import EngineBackend, CanvasChanged

        bridge = Mock(kind='desktop')
        state = {'name': 'A', 'revision': 1}

        def dispatch(method, params):
            if method == 'ui.inspect':
                return {'document': dict(state)}
            if params['command'] == 'history.newSnapshot':
                return {'snapshot': 5}
            state['revision'] += 1
            return {'ok': True}

        bridge.call.side_effect = dispatch
        backend = EngineBackend(bridge=bridge, snapshot_dir=self.root / 'history')
        edit = [('type.edit', {'layer': 1, 'text': '上新'})]
        snap = backend.execute_commands(edit, snapshot_label='edit')['snapshot_id']
        backend.execute_commands(edit, continue_snapshot=snap)
        self.assertEqual(state['revision'], 3)
        self.assertEqual(len(backend.list_snapshots()), 1)
        backend.undo_snapshot(snap)
        self.assertEqual(state['revision'], 4)
        snap = backend.execute_commands(edit, snapshot_label='edit')['snapshot_id']
        state['revision'] += 1
        with self.assertRaises(CanvasChanged):
            backend.execute_commands(edit, continue_snapshot=snap)
        with self.assertRaises(RuntimeError):
            backend.undo_snapshot(snap)
        self.assertEqual(state['revision'], 6)

    def test_partial_undo_stops_and_cannot_consume_more_history(self):
        from agent.engine_backend import EngineBackend, BridgeError

        bridge = Mock(kind='desktop')
        replies = iter([{}, {'undone': True}, BridgeError('中断')])

        def dispatch(method, params):
            if method == 'ui.inspect':
                return {'document': {'name': 'A'}}
            result = next(replies)
            if isinstance(result, Exception):
                raise result
            return result

        bridge.call.side_effect = dispatch
        backend = EngineBackend(bridge=bridge, snapshot_dir=self.root / 'history')
        snap = backend.create_snapshot('first')
        snap.history_steps = 2
        with self.assertRaises(BridgeError):
            backend.undo_snapshot()
        with self.assertRaisesRegex(RuntimeError, '未完整执行'):
            backend.undo_snapshot()
        self.assertEqual(len(backend.list_snapshots()), 1)

    def test_explicit_avoidance_respects_hidden_groups(self):
        from agent.engine_backend import WriteScope, write_scope
        from agent.tools_registry import _text_conflicts

        layer = {'kind': 'Type', 'id': 1, 'name': '标题', 'bounds': [20, 10, 60, 30]}
        bounds = [40, 20, 100, 50]
        self.assertEqual(_text_conflicts([layer], 2, bounds), [])
        token = write_scope.set(WriteScope('session', lambda: None, {}, True))
        try:
            self.assertIn('重叠', _text_conflicts([layer], 2, bounds)[0])
            self.assertEqual(_text_conflicts([{'visible': False, 'children': [layer]}], 2, bounds), [])
            self.assertEqual(_text_conflicts([layer], 2, [80, 0, 100, 30]), [])
        finally:
            write_scope.reset(token)

    def test_disk_snapshot_scope_and_concurrent_save(self):
        from agent.engine_backend import EngineBackend

        backend = EngineBackend(snapshot_dir=self.root / 'backups')
        a, b = self.root / 'A.psd', self.root / 'B.psd'
        a.write_bytes(b'A')
        b.write_bytes(b'B')

        def edit(path):
            path.write_bytes(b'new')
            return {}

        first = backend.edit_disk_file(a, 'edit A', edit)
        second = backend.edit_disk_file(b, 'edit B', edit)
        with self.assertRaises(ValueError):
            backend.undo_snapshot(first['snapshot_id'], document_path=str(b))
        backend.undo_snapshot(document_path=str(a))
        self.assertEqual(a.read_bytes(), b'A')
        self.assertEqual(b.read_bytes(), b'new')
        self.assertEqual(backend.list_snapshots()[0]['snapshot_id'], second['snapshot_id'])
        backend.undo_snapshot(document_path=str(b))
        self.assertEqual(b.read_bytes(), b'B')

        def concurrent_edit(path):
            a.write_bytes(b'other edit')
            return edit(path)

        with self.assertRaisesRegex(RuntimeError, '目标文件已改变'):
            backend.edit_disk_file(a, 'stale edit', concurrent_edit)
        self.assertEqual(a.read_bytes(), b'other edit')
        self.assertEqual(backend.list_snapshots(), [])
        self.assertFalse(list(self.root.glob('.pyixia-edit-*')))

    def test_export_preflight_batches_visible_layers_and_checks_results(self):
        from agent.tools_registry import _check_export_text

        def title(i):
            return {'id': i, 'name': '标题', 'kind': 'Type', 'text': {'text': '新品'}}

        info = {'width': 960, 'height': 720, 'layers': [
            {'visible': False, 'children': [title(90)]},
            {'opacity': 0, 'children': [title(91)]},
            {'children': [title(i) for i in range(1, 66)]},
        ]}
        source = self.root / '海报.psd'
        editor = Mock()
        editor.edit.side_effect = lambda path, commands: [
            {'result': {'text': '新品', 'bounds': [80, 50, 180, 100]}} for _ in commands
        ]
        _check_export_text(editor, source, info)
        batches = [item.args[1] for item in editor.edit.call_args_list]
        self.assertEqual([len(commands) for commands in batches], [64, 1])
        self.assertEqual(batches[-1], [('type.info', {'layer': 65})])
        editor.edit.side_effect = lambda *_: []
        with self.assertRaisesRegex(ValueError, '回读不完整'):
            _check_export_text(editor, source, info)

    def test_cover_crop_respects_groups_and_edge_text(self):
        from batch_export import resized, text_safe_crop, visible_text_boxes

        size = (1000, 500)
        crop = resized(*size, 500, 500, 'cover')[0][1]
        left = {'kind': 'Type', 'bounds': [5, 20, 160, 48]}
        right = {'kind': 'Type', 'bounds': [800, 180, 140, 48]}
        layers = [{'children': [left]}, {'visible': False, 'children': [right]}]
        boxes = list(visible_text_boxes(layers, size))
        self.assertEqual(boxes, [(5, 20, 165, 68)])
        self.assertEqual(text_safe_crop(crop, size, boxes)['x'], 0)
        self.assertEqual(crop['x'], 250)
        self.assertEqual(text_safe_crop(crop, size, [(280, 40, 500, 90)]), crop)
        self.assertIsNone(text_safe_crop(crop, size, list(visible_text_boxes([left, right], size))))

    def test_cover_fallback_is_reported_and_can_be_disabled(self):
        from batch_export import run_variants

        variants = [('横版', 200, 100, 'cover', ('png', None))]
        boxes = [(0, 0, 10, 15), (10, 180, 40, 200)]
        with patch('batch_export.render') as render, patch('batch_export.file_entry') as entry:
            run_variants(None, None, (200, 200), variants, self.root, self.root, boxes)
            self.assertEqual(entry.call_args.kwargs['fit'], 'contain')
            self.assertIn('warning', entry.call_args.kwargs)
            self.assertEqual(render.call_args.args[-1][-1][0], 'image.canvasSize')
            run_variants(None, None, (200, 200), variants, self.root, self.root)
            self.assertEqual(entry.call_args.kwargs['fit'], 'cover')
            self.assertEqual(render.call_args.args[-1][-1][1]['y'], 50)
