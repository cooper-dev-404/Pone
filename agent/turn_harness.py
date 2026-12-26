"""单轮工具调用协议及执行限制。所有计数仅在本轮有效。"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
import re
import secrets
from typing import Any

from .context_opt import compact_json


def normalize_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把供应商的返回值转换为可回放的 function 消息，先补 ID，再写入历史。"""
    normalized = []
    seen: set[str] = set()
    for raw in calls:
        tc = raw if isinstance(raw, dict) else {}
        cid = tc.get('id')
        if not isinstance(cid, str) or not cid.strip() or cid in seen:
            cid = f'call-{secrets.token_hex(8)}'
        seen.add(cid)
        fn = tc.get('function') if tc.get('type', 'function') == 'function' else None
        fn = fn if isinstance(fn, dict) else {}
        name = fn.get('name')
        if not isinstance(name, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', name):
            name = 'invalid_tool'
        args = fn.get('arguments')
        normalized.append({
            'id': cid,
            'type': 'function',
            'function': {'name': name, 'arguments': args if isinstance(args, str) else compact_json(args)},
        })
    return normalized


def parse_call(fn: dict[str, str]) -> tuple[str, dict[str, Any]]:
    """拒绝不完整参数，避免把解析失败的写操作当作默认参数执行。"""
    name = fn['name']
    try:
        args = json.loads(fn['arguments'])
    except (ValueError, RecursionError) as exc:
        raise ValueError(f'工具参数 JSON 解析失败：{exc}') from exc
    if not isinstance(args, dict):
        raise ValueError('工具参数必须是 JSON 对象。')
    if name == 'run_tool':
        name = args.get('name')
        args = args.get('arguments')
        if not isinstance(name, str) or not name.strip() or not isinstance(args, dict):
            raise ValueError('run_tool 需要非空 name 和对象类型的 arguments。')
        name = name.strip()
    if name == 'describe_tool':
        names = args.get('names')
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ValueError('describe_tool 需要 names 字符串列表。')
        args = {'names': names}
    return name, args


_CALL_LIMITS = {'canvas_observe': 2, 'command_search': 3, 'command_batch': 6}


@dataclass
class TurnGuard:
    attempts: Counter[str] = field(default_factory=Counter)
    failures: Counter[str] = field(default_factory=Counter)
    repeats: Counter[str] = field(default_factory=Counter)
    declined: set[str] = field(default_factory=set)
    generated: bool = False
    last_write: str | None = None

    def check(self, name: str, signature: str, external: bool) -> str | None:
        if signature in self.declined:
            return '本轮此操作已被拒绝，请勿再次申请。'
        if name == 'create_text_layer' and signature == self.last_write:
            return '已创建相同文字层，请用 edit_text_layer 调整现有图层，避免叠字。'
        if external and self.generated:
            return '本轮已成功生图，请基于现有图层精修，避免重复扣费。'
        if self.failures[name] >= (2 if external else 3):
            return f'工具 {name} 已连续失败 {self.failures[name]} 次，请说明错误并停止重试。'
        if self.repeats[signature] >= 2:
            return f'工具 {name} 已使用相同参数重复调用 2 次，请根据已有结果调整策略。'
        if name in _CALL_LIMITS and self.attempts[name] >= _CALL_LIMITS[name]:
            return f'{name} 已达到单轮上限，请利用已有结果或直接调用排版、图层等高阶工具。'
        return None

    def started(self, name: str, signature: str) -> None:
        self.attempts[name] += 1
        self.repeats[signature] += 1

    def succeeded(self, name: str, signature: str, *, write: bool, generated: bool) -> None:
        self.failures[name] = 0
        if write:
            self.last_write = signature
            self.repeats.clear()
        self.generated |= generated
