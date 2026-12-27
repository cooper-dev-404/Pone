"""根据验收证据缩小补做范围。模型提供参数，执行器仍负责权限、稿件和预算。"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from pathlib import Path
from typing import Any, Callable

from .delivery_task import DeliveryTask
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
        except (OSError, ValueError, RuntimeError, AttributeError):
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

    def local_action(self, review: TurnReview, task: DeliveryTask | None, reply: str,
                     inspect: Callable) -> tuple[dict, dict] | None:
        """每次只合成一个确定的工具请求。下一次必须基于最新回读重新选择。"""
        plan = review.plan
        if (not task or task.live or task.document != plan.document or (not plan.auto_layout and not self.history)
                or not plan.explicit_plan(task.goal) or review.observation_error
                or review.warnings or review.delivered or review.exports.keys() - review.deferred_exports
                or re.search(r'[?？]|请确认|需要你|请提供|请指定|等待|暂停|停止|取消|拒绝|不允许', reply)):
            return None
        try:
            info = inspect()
        except (OSError, ValueError, RuntimeError, AttributeError):
            return None
        if not isinstance(info, dict) or not info.get('width') or not info.get('height'):
            return None
        layers = info.get('layers') or []
        if any(n.get('artboard') for n in layers):
            return None
        verified = [i for i, g in enumerate(plan.goals, 1) if g.verified]
        rows = list(walk_layers(layers))
        locked = set()
        for i in verified:
            g = plan.goals[i-1]
            matches = [(node, parents) for node, parents in rows if node.get('id') == g.layer_id]
            if len(matches) != 1:
                return None
            node, parents = matches[0]
            if any(not p.get('visible', True) or p.get('opacity') == 0 for p in (*parents, node)):
                return None
            if g.tool == 'semantic_matte':
                if not node.get('hasMask'):
                    return None
            elif (node.get('text') or {}).get('content') != g.expected:
                return None
            locked.add(g.layer_id)

        remaining = plan.next_actions()
        retry = None
        strategy = 'finish_goals'
        if review.failures:
            # 仅重试明确未写入的两类错误。相同文案对应多层时不推断失败目标。
            known = {**review.failed_targets, **review.refused_layout}
            retries = {}
            for key in review.failures:
                found = [(cid, text) for cid, (k, text) in known.items() if k == key]
                if key[0] != plan.document or len(found) != 1:
                    return None
                cid, text = found[0]
                targets = [item for item in remaining if item['tool'] == key[1]
                           and plan.goals[item['id']-1].expected == text]
                if len(targets) != 1 or targets[0]['id'] in retries:
                    return None
                retries[targets[0]['id']] = cid
            remaining = [item for item in remaining if item['id'] in retries]
            retry = retries[remaining[0]['id']]
            strategy = 'retry_layout' if retry in review.refused_layout else 'resolve_layer'

        if remaining:
            item = remaining[0].copy()
            goal = plan.goals[item['id']-1]
            tool = goal.tool
            args = {'text': goal.expected}
            if tool == 'semantic_matte':
                if (len(layers) != 1 or layers[0].get('kind', '').lower() != 'pixel'
                        or not layers[0].get('visible') or layers[0].get('hasMask')
                        or type(layers[0].get('id')) is not int):
                    return None
                args = {'target': 'subject', 'layer': layers[0]['id'], 'visual_review': False}
            elif Path(task.document).suffix.lower() not in ('.pcraft', '.psd'):
                return None
            elif tool == 'edit_text_layer':
                layer = self._resolve(review, {'remaining': [item]}, lambda: info)
                if layer is None or layer in locked:
                    return None
                node, parents = next((n, p) for n, p in rows if n.get('id') == layer)
                if any(not p.get('visible', True) or p.get('opacity') == 0 for p in (*parents, node)):
                    return None
                item['layer_id'] = args['layer'] = layer
                if retry:
                    args['retry_of'] = retry
            elif tool == 'create_text_layer':
                if not plan.auto_layout or goal.layer_id is not None or any(
                        (n.get('text') or {}).get('content') == goal.expected for n, _ in rows):
                    return None
            else:
                return None
        elif (review.export_requested and verified and len(verified) == len(plan.goals)
              and not review.export_blocker({'sources': [task.document]})):
            # 仅补原定默认整稿导出，不能猜测其他倍率、预设、已有交付或写入状态。
            args = dict(task.export_options)
            if (task.delivery_dir or args.get('mode', 'document') != 'document' or args.get('recipe_path')
                    or args.get('protect_text') is False or (not plan.auto_layout and not review.deferred_exports)):
                return None
            strategy, tool = 'deliver', 'batch_export'
            item = review.progress()[-1]
        else:
            return None

        # 参数变化不能让同一目标在同一阶段无限重试。
        key = ('local', item['id'])
        if key in self.seen:
            return None
        self.seen.add(key)
        update = {'strategy': strategy, 'executor': 'harness', 'remaining': [item], 'verified_ids': verified,
                  'export_afterwards': review.export_requested}
        if retry:
            update['retry_of'] = retry
        self.history.append(update)
        return update, {'function': {'name': tool, 'arguments': args}}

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
