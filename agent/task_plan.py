"""从明确的稿件指令生成验收项。工具回读是唯一的完成凭据。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import re
from typing import Any


_QUOTE = re.compile(r'「([^」]+)」|“([^”]+)”|"([^"]+)"|『([^』]+)』')
_REF = r'(?:#\d{1,10}|\x00\d+\x00|海报标题|主标题|副标题|标题|文案)'
_VALUE = r'(?P<text>\x00\d+\x00|[^\x00，,。；;、\n]{1,80}?(?=\s*(?:并|然后|再|[，,。；;、\n]|$)))'
_ACTION = re.compile(
    rf'(?P<edit>{_REF})\s*(?:修改|更换|替换|改|换)(?:为|成)\s*{_VALUE}'
    r'|(?:新增|新建|增加|添加|加上|加一行|加)(?:一行|一个)?(?:主标题|副标题|标题|文案|文字|小字)\s*(?:为|写上|[：:])?\s*(?P<create>\x00\d+\x00|(?=并|再|$))'
    r'|画布(?:尺寸)?\s*(?:调整|改|调|设)(?:为|成|到)\s*(?P<w>\d{2,6})\s*[xX×*]\s*(?P<h>\d{2,6})(?!\d)'
    r'|(?P<matte>重新[抠扣]|[抠扣](?:图|出|一下|掉背景|下来)|去除背景|移除背景|去背景)'
    rf'|(?P<visibility>隐藏|显示)\s*(?:图层)?\s*(?P<layer>{_REF})'
)
_AUTO = re.compile(r'(?:自动|智能)(?:排版|避让|纠错|调整位置|修正布局)')
_NEGATIVE = re.compile(r'不要|不许|不必|不用|不准|不能|无需|禁止|避免|(?<!分)别|勿|取消|暂不|不自动|不改|不隐藏|不显示|不抠|不去背景')


def local_matte_only(text: str) -> bool:
    return bool(re.search(r'仅本地|只在本地|本地离线|离线抠图|(?:不|勿|禁止|无需|别).{0,5}(?:上传|外发|联网|视觉模型|视觉验收)', text))


def instructions(text: str) -> str:
    """去掉文案中的动词和问号，供导出、排版意图识别使用。"""
    return _QUOTE.sub('…', text)


@dataclass
class Goal:
    tool: str
    expected: str | bool | list[int]
    target: str | int | None = None
    layer_id: int | None = None
    verified: bool = False
    depends_on: list[int] = field(default_factory=list)
    board: str = ''
    resolved_name: str = ''

    def label(self) -> str:
        ref = f'#{self.target}' if isinstance(self.target, int) else f'「{self.target}」'
        if self.tool == 'semantic_matte':
            return '独立可编辑主体蒙版通过' + ('视觉验收' if self.expected else '结构检查')
        if self.tool == 'resize_canvas':
            return f'画布 {self.expected[0]}×{self.expected[1]}'
        if self.tool == 'set_layer_props':
            return ('显示' if self.expected else '隐藏') + ref
        if self.tool == 'create_text_layer':
            return f'新增文字「{self.expected}」' if self.expected else '新增可编辑文字层'
        return f'{self.board}{ref} 改为「{self.expected}」'

    def matches(self, layer: int, name: str | None) -> bool:
        if self.layer_id is not None:
            return self.layer_id == layer
        if self.target in ('标题', '主标题'):
            return name in ('标题', '主标题', '海报标题', '{{title}}')
        return self.target == layer or self.target == name


@dataclass
class TaskPlan:
    document: str = ''
    goals: list[Goal] = field(default_factory=list)
    auto_layout: bool = False
    before: dict[str, list[Goal]] = field(default_factory=dict)

    @classmethod
    def parse(cls, text: str, document: str) -> TaskPlan:
        plan = cls(document)
        # 引号内可能含有标点、图层号，甚至完整操作指令。只把它当作数据。
        values = {}

        def token(match: re.Match) -> str:
            key = f'\x00{len(values)}\x00'
            values[key] = next(v for v in match.groups() if v is not None)
            return key

        request = _QUOTE.sub(token, text.replace('\x00', ''))
        if re.search(r'怎么|如何|能否|是否|什么|为什么|教我|告诉我|[?？]', request):
            return plan
        ordered = bool(re.search(r'先.+(?:再|然后)', request, re.S))
        for clause in re.split(r'[，,。；;、\n]', request):
            clause = _NEGATIVE.split(clause, maxsplit=1)[0].strip()
            if _AUTO.search(clause):
                plan.auto_layout = True
            for match in _ACTION.finditer(clause):
                ref = match['edit'] or match['layer']
                if ref and ref.startswith('#'):
                    ref = int(ref[1:])
                else:
                    ref = values.get(ref, ref)
                if match['matte']:
                    if any(g.tool == 'semantic_matte' for g in plan.goals):
                        continue
                    visual = bool(re.search(r'视觉(?:模型)?(?:验收|复查|检查|审核)', request))
                    goal = Goal('semantic_matte', visual and not local_matte_only(request))
                elif match['w']:
                    goal = Goal('resize_canvas', [int(match['w']), int(match['h'])])
                elif match['visibility']:
                    goal = Goal('set_layer_props', match['visibility'] == '显示', ref)
                elif match['create'] is not None:
                    goal = Goal('create_text_layer', values.get(match['create'], ''))
                else:
                    value = match['text'].strip()
                    if value not in values and re.search(r'字体|字号|加粗|居中|颜色|[黑白红蓝绿黄]色|^#|\d+\s*(?:px|pt|号)', value):
                        continue
                    goal = Goal('edit_text_layer', values.get(value, value), ref)
                    board = re.search(r'(方图|竖版|横版)(?:的)?$', clause[:match.start()])
                    if board:
                        goal.board = board[1]
                if ordered and plan.goals:
                    goal.depends_on = [len(plan.goals)]
                plan.goals.append(goal)
        if re.search(r'固定|锁定|位置不变|不要移动|不许移动|坐标|[xyXY]\s*[=:：]?\s*\d', request):
            plan.auto_layout = False
        if not ordered:
            sizes = [i for i, goal in enumerate(plan.goals, 1) if goal.tool == 'resize_canvas']
            edits = [i for i, goal in enumerate(plan.goals, 1) if goal.tool == 'edit_text_layer']
            mattes = [i for i, goal in enumerate(plan.goals, 1) if goal.tool == 'semantic_matte']
            for goal in plan.goals:
                if goal.tool in ('edit_text_layer', 'create_text_layer'):
                    goal.depends_on = sizes.copy()
                if plan.auto_layout and goal.tool == 'create_text_layer':
                    goal.depends_on.extend(mattes + edits)
        return plan

    def explicit_plan(self, text: str) -> bool:
        """只从完整的指令合成写入。未解析的风格、否定和路径约束留给规划器。"""
        if not self.goals or len(text) > 800:
            return False
        placeholder = '\x00' + '0' + '\x00'
        request = _QUOTE.sub(lambda _: placeholder, text.replace('\x00', ''))
        if _NEGATIVE.search(request):
            return False
        matches = list(_ACTION.finditer(request))
        if len(matches) != len(self.goals):
            return False
        for match, goal in zip(matches, self.goals):
            if goal.tool == 'semantic_matte':
                if goal.expected or not local_matte_only(request):
                    return False
            elif (goal.tool not in ('edit_text_layer', 'create_text_layer') or not goal.expected
                  or (match['text'] or match['create'] or '').strip() != placeholder):
                return False
        rest = _AUTO.sub('', _ACTION.sub('', request))
        rest = re.sub(r'导出(?:为)?\s*(?:\d+|[一二两三四五六七八九十])?\s*(?:个|种)?(?:尺寸)?', '', rest)
        return not re.sub(r'仅本地|只在本地|离线|请|帮我|把|将|先|再|然后|并且|并|和|同时|[，,。；;、！!\s]', '', rest)

    def protects_verified(self, tool: str, args: dict[str, Any]) -> bool:
        if tool not in ('edit_text_layer', 'set_layer_props', 'create_text_layer'):
            return False
        for goal in self.goals:
            if not goal.verified or goal.tool not in ('edit_text_layer', 'create_text_layer'):
                continue
            if tool == 'create_text_layer':
                if goal.tool == tool and goal.expected == args.get('text') and not any(
                        g.tool == tool and not g.verified and g.expected == goal.expected for g in self.goals):
                    return True
            elif args.get('layer') in (goal.layer_id, goal.target, goal.resolved_name, f'#{goal.layer_id}'):
                if tool == 'set_layer_props' and any(
                        not g.verified and g.tool == tool and g.target == args.get('layer')
                        and g.expected is args.get('visible') for g in self.goals):
                    continue
                return True
        return False

    def prerequisites(self, goal: Goal) -> list[str]:
        return [self.goals[i-1].label() for i in goal.depends_on if not self.goals[i-1].verified]

    def blocker(self, tool: str, args: dict[str, Any]) -> str | None:
        if tool == 'create_text_layer':
            matching = [g for g in self.goals if g.tool == tool and g.expected and g.expected == args.get('text')]
            if matching and all(g.layer_id is not None for g in matching):
                return '相同文案的目标层已创建，请按原图层 ID 修正，勿重复新建。'
        for goal in self.goals:
            if tool != goal.tool or goal.verified:
                continue
            if tool == 'set_layer_props':
                if args.get('visible') is not goal.expected:
                    continue
            elif tool not in ('resize_canvas', 'semantic_matte') and goal.expected and args.get('text') != goal.expected:
                continue
            if type(goal.target) is int and type(args.get('layer')) is int and goal.target != args['layer']:
                continue
            pending = self.prerequisites(goal)
            if pending:
                return '请先完成并核实：' + '、'.join(pending)
            break
        return None

    def next_actions(self) -> list[dict[str, Any]]:
        """依赖与实测状态变更后重新计算当前可执行项，不重放已通过的写入。"""
        return [{'id': i, 'tool': goal.tool, 'acceptance': goal.label(), 'layer_id': goal.layer_id}
                for i, goal in enumerate(self.goals, 1) if not goal.verified and not self.prerequisites(goal)]

    def progress(self, export: bool, count: int | None, files: int) -> list[dict[str, Any]]:
        if not self.goals:
            return []
        steps = [
            {'id': i, 'tool': goal.tool, 'acceptance': goal.label(), 'layer_id': goal.layer_id,
             'status': 'blocked' if self.prerequisites(goal) else ('verified' if goal.verified else 'pending'),
             'depends_on': goal.depends_on}
            for i, goal in enumerate(self.goals, 1)
        ]
        if export:
            complete = all(g.verified for g in self.goals)
            steps.append({'id': len(steps) + 1, 'tool': 'batch_export',
                          'acceptance': f'核实{count}个尺寸的交付文件' if count else '核实交付文件',
                          'status': ('verified' if files else 'pending') if complete else 'blocked',
                          'depends_on': [step['id'] for step in steps]})
        return steps

    def pending(self, documents: tuple[str, ...]) -> list[str]:
        if self.goals and self.document not in documents:
            return ['当前稿件与任务目标不一致。']
        return [g.label() for g in self.goals if not g.verified]

    def record(self, src: str, doc: str, tool: str, result: dict[str, Any]) -> None:
        if not self.goals:
            return
        if not self.document:
            self.document = src
        if src != self.document:
            if doc == self.document:
                self.invalidate()
            return
        snapshot = result.get('snapshot_id')
        if tool == 'snapshot_undo':
            if snapshot in self.before:
                self.goals = self.before[snapshot]
            else:
                self.invalidate()
            return
        if src != doc:
            self.document = doc
            self.before.clear()
        elif snapshot:
            self.before[snapshot] = deepcopy(self.goals)
        if tool in ('command_batch', 'apply_preset_action'):
            self.invalidate()
            return
        for goal in self.goals:
            if goal.tool == 'resize_canvas' and tool in ('resize_canvas', 'generative_expand', 'upscale_document'):
                goal.verified = result.get('canvas_size') == goal.expected and not self.prerequisites(goal)
        layer = result.get('layer_id')
        if type(layer) is not int:
            return
        name = result.get('layer_name')
        for goal in self.goals:
            if goal.tool == 'resize_canvas':
                continue
            if goal.tool == 'semantic_matte':
                if tool == goal.tool and result.get('target') in ('subject', 'remove_background'):
                    evidence = result.get('matte_review') or {}
                    goal.layer_id = layer
                    goal.verified = (result.get('editable_mask_preserved') is True and evidence.get('verified') is True
                                     and (not goal.expected or evidence.get('semantic') is True)
                                     and not self.prerequisites(goal))
                elif tool == 'set_layer_props' and layer == goal.layer_id and result.get('layer_visible') is False:
                    goal.verified = False
                continue
            if goal.board and goal.layer_id is None and goal.board not in ((result.get('artboard') or {}).get('name') or ''):
                continue
            if goal.tool == 'create_text_layer' and goal.layer_id is None:
                if tool != goal.tool or (goal.expected and result.get('text') != goal.expected):
                    continue
                # 同文案的两个新增要求不能共用一个图层。
                if any(g.layer_id == layer and g.tool == tool for g in self.goals):
                    continue
            elif not goal.matches(layer, name):
                continue
            if goal.tool == 'set_layer_props':
                if tool == goal.tool:
                    goal.layer_id = layer
                    goal.verified = result.get('layer_visible') is goal.expected and not self.prerequisites(goal)
            elif tool == 'set_layer_props' and result.get('layer_visible') is False:
                goal.verified = False
            elif tool == goal.tool or (tool == 'edit_text_layer' and goal.layer_id == layer):
                goal.layer_id = layer
                text = result.get('text')
                goal.resolved_name = name or ''
                visual_ok = not self.auto_layout or (result.get('visual_review') or {}).get('verified') is True
                goal.verified = (visual_ok and isinstance(text, str) and bool(text.strip())
                                 and (not goal.expected or text == goal.expected)
                                 and result.get('verification_warnings') == [] and not self.prerequisites(goal))

    def invalidate(self) -> None:
        for goal in self.goals:
            goal.verified = False
            goal.layer_id = None
