"""根据验收证据缩小补做范围。模型提供参数，执行器仍负责权限、稿件和预算。"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable

from .layer_context import walk_layers
from .turn_harness import TurnReview, _document_key


def recovery_action(review: TurnReview) -> dict[str, Any] | None:
    plan = review.plan
    if not plan.goals or review.observation_error:
        return None
    remaining = plan.next_actions()
    verified = [i for i, g in enumerate(plan.goals, 1) if g.verified]
    action = {'remaining': remaining, 'verified_ids': verified, 'export_afterwards': review.export_requested}
    if review.failures:
        # 仅对已确定找不到图层的失败提供更换引用的机会。未知写入结果不能自动重放。
        if len(review.failures) != 1:
            return None
        for cid, (key, text) in reversed(review.failed_targets.items()):
            if key in review.failures and key[:2] == (plan.document, 'edit_text_layer') and text:
                targets = [r for r in remaining if r['tool'] == 'edit_text_layer'
                           and plan.goals[r['id'] - 1].expected == text]
                if len(targets) == 1:
                    return {**action, 'remaining': targets, 'strategy': 'resolve_layer', 'retry_of': cid,
                            'instruction': '先查图层与画板，核对目标后用数字 ID 和 retry_of 重试。无法唯一定位时询问用户。'}
        return None
    if review.warnings:
        repairs = []
        for item in remaining:
            layer = item['layer_id']
            warning = review.warnings.get((plan.document, layer))
            if warning and item['tool'] in ('create_text_layer', 'edit_text_layer'):
                repairs.append({**item, 'tool': 'edit_text_layer', 'warning': warning[:200]})
        if repairs:
            return {**action, 'remaining': repairs, 'strategy': 'repair_text',
                    'instruction': '在指定 ID 的原文字层修正排版，保留文案。按实际边界调整位置或字号，不得重建图层。'}
        return None
    if not verified:
        return None
    if remaining:
        return {**action, 'strategy': 'finish_goals', 'instruction': '按依赖顺序补齐待验收目标。'}
    if review.export_requested and not review.delivered and review.exports.keys() <= review.deferred_exports:
        return {**action, 'remaining': [review.progress()[-1]], 'strategy': 'deliver',
                'instruction': '所有修改已验收，仅补做原定导出并核对交付清单。'}
    return None


@dataclass
class Replanner:
    history: list[dict[str, Any]] = field(default_factory=list)
    seen: set[tuple] = field(default_factory=set)

    @staticmethod
    def _resolve(review: TurnReview, proposal: dict, inspect: Callable) -> int | None:
        goal = review.plan.goals[proposal['remaining'][0]['id'] - 1]
        try:
            layers = inspect().get('layers', [])
        except (OSError, ValueError, RuntimeError):
            return None
        ids = []
        for node, parents in walk_layers(layers):
            layer = node.get('id')
            if type(layer) is not int or not goal.matches(layer, node.get('name')):
                continue
            if str(node.get('kind')).lower() not in ('type', 'text'):
                continue
            board = next((p for p in reversed(parents) if p.get('artboard')), {})
            if not goal.board or goal.board in (board.get('name') or ''):
                ids.append(layer)
        return ids[0] if len(ids) == 1 else None

    def propose(self, review: TurnReview, reply: str, inspect: Callable) -> dict[str, Any] | None:
        if len(self.history) >= 3 or re.search(r'[?？]|请确认|需要你|无法|是否|请提供|请指定|等待|暂停|停止', reply):
            return None
        proposal = recovery_action(review)
        if not proposal:
            return None
        # 不因模型换一种说法、告警数值变化或生成新调用 ID 而补做相同目标。
        claims_done = re.search(r'已(?:经)?(?:完成|处理|修改|导出|做好|修复)|全部完成|大功告成', reply)
        if not claims_done and proposal['strategy'] not in ('repair_text', 'resolve_layer'):
            return None
        if proposal['strategy'] == 'resolve_layer':
            layer = self._resolve(review, proposal, inspect)
            if layer is None:
                return None
            proposal['remaining'][0]['layer_id'] = layer
        key = (proposal['strategy'], tuple(proposal['verified_ids']),
               tuple((item['id'], item.get('layer_id')) for item in proposal['remaining']))
        if key in self.seen:
            return None
        self.seen.add(key)
        self.history.append(proposal)
        return proposal

    def blocker(self, review: TurnReview, tool: str, args: dict[str, Any]) -> str | None:
        """补做阶段逐次重算许可，防止同一批里覆盖已验收的图层或绕过目标。"""
        if not self.history:
            return None
        plan = review.plan
        if tool == 'batch_export':
            if review._sources(args) != (plan.document,) or not review.export_requested or review.delivered:
                return '补做只允许原定稿件尚未完成的导出。'
            return None  # 仍须通过导出前检查
        if ((review.live_document and args.get('output_path')) or
                review._document(args.get('document_path')) != plan.document or
                (args.get('output_path') and _document_key(args['output_path']) != plan.document)):
            return '补做不能切换工作稿或另存到其他路径。'
        strategy = recovery_action(review)
        if strategy and strategy['strategy'] != 'deliver':
            for item in strategy['remaining']:
                goal = plan.goals[item['id'] - 1]
                layer = args.get('layer')
                if strategy['strategy'] == 'resolve_layer':
                    last = self.history[-1]
                    if (last.get('retry_of') != strategy['retry_of'] or args.get('retry_of') != strategy['retry_of']
                            or layer != last['remaining'][0]['layer_id'] or type(layer) is not int):
                        continue
                if tool == 'edit_text_layer' and any(g.verified and g.layer_id == layer
                                                    and g.tool in ('edit_text_layer', 'create_text_layer')
                                                    for g in plan.goals):
                    continue
                if goal.layer_id is not None and goal.tool in ('edit_text_layer', 'create_text_layer'):
                    if tool == 'edit_text_layer' and type(layer) is int and layer == goal.layer_id and (
                            'text' not in args or args['text'] == goal.expected):
                        return None
                    continue
                if tool != goal.tool:
                    continue
                if tool == 'semantic_matte':
                    if args.get('target') in ('subject', 'remove_background'):
                        return None
                elif tool == 'resize_canvas':
                    if [args.get('width'), args.get('height')] == goal.expected:
                        return None
                else:
                    if goal.target is not None and layer != goal.target and strategy['strategy'] != 'resolve_layer':
                        continue
                    if type(goal.target) is int and (type(layer) is not int or goal.target != layer):
                        continue
                    if tool == 'set_layer_props':
                        if args.get('visible') is goal.expected and not (set(args) - {'document_path', 'layer', 'visible'}):
                            return None
                    elif args.get('text') == goal.expected or (not goal.expected and tool == 'create_text_layer'):
                        return None
        return '补做仅允许当前未通过的目标。已创建的文字请用原图层 ID 修改，勿重复写入。'
