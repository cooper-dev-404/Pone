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

    def test_model_can_fix_failed_call_after_feedback(self):
        self.registry.call.side_effect = [ValueError('找不到图层'), {'snapshot_id': 's1'}]
        out = self.replay(batch(call('edit_text_layer', {'layer': '标题', 'text': '新标题'})),
                          batch(call('edit_text_layer', {'layer': '海报标题', 'text': '新标题'})))
        self.assertEqual([t['ok'] for t in out['tool_trace']], [False, True])
        self.assertEqual(out['tool_trace'][-1]['result']['snapshot_id'], 's1')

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
