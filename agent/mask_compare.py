"""同坐标蒙版对比。区分成片的前景差异和边缘细化带来的零散像素。"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable

from .milestone4_ops import _decode_png_to_rgba


@dataclass(frozen=True)
class Difference:
    foreground: str
    background: str
    area: int
    x: int
    y: int


def compare_alpha(width: int, height: int, a: bytes, b: bytes, names: tuple[str, str]):
    """仅把一边近乎实心而另一边近乎透明的连通块列为需核实的差异。"""
    if len(a) != len(b) or len(a) != width * height:
        raise ValueError('蒙版尺寸不一致。')
    union = intersection = 0
    delta = bytearray(len(a))
    for i, (left, right) in enumerate(zip(a, b)):
        union += left >= 128 or right >= 128
        intersection += left >= 128 and right >= 128
        if left >= 192 and right < 32:
            delta[i] = 1
        elif right >= 192 and left < 32:
            delta[i] = 2

    minimum = max(9, union * 0.0006)
    differences = []
    for start, value in enumerate(delta):
        if not value:
            continue
        stack = [start]
        delta[start] = 0
        pixels = []
        sx = sy = 0
        while stack:
            i = stack.pop()
            pixels.append(i)
            y, x = divmod(i, width)
            sx += x
            sy += y
            for j in (i-width, i+width, i-1 if x else -1, i+1 if x < width-1 else -1):
                if 0 <= j < len(delta) and delta[j] == value:
                    delta[j] = 0
                    stack.append(j)
        size = len(pixels)
        if size < minimum:
            continue
        # 不因一像素轮廓线触发。弯曲部位的重心可能在背景中，选离重心最近的内部点。
        members = set(pixels)
        cx, cy = sx / size, sy / size
        inside = (i for i in pixels if 0 < i % width < width-1 and
                  all(j in members for j in (i-1, i+1, i-width, i+width)))
        center = min(inside, default=None, key=lambda i: (i % width-cx)**2 + (i // width-cy)**2)
        if center is not None:
            differences.append(Difference(names[value-1], names[2-value], size, center % width, center // width))
    return intersection / max(1, union), sorted(differences, key=lambda d: -d.area)


def compare_candidates(candidates, checkpoint: Callable[[], None]):
    """选出轮廓主体高度重合、又各自保留不同局部的一对。仅靠面积不能决定哪边正确。"""
    masks = {}
    size = None
    for candidate in candidates:
        checkpoint()
        width, height, rgba = _decode_png_to_rgba(candidate.preview)
        if size and size != (width, height):
            raise ValueError('候选预览尺寸不一致。')
        size = width, height
        if 0.005 <= candidate.metrics['coverage'] <= 0.985:
            masks[candidate.method] = rgba[3::4]
    differences = []
    pair = None
    best = 0
    for left, right in combinations(masks, 2):
        checkpoint()
        overlap, components = compare_alpha(*size, masks[left], masks[right], (left, right))
        differences.extend(components[:4])
        if overlap < 0.80:
            continue
        # 双向差异必须都存在，否则并集或交集近似原候选，无需增加试算。
        strength = min(max((d.area for d in components if d.foreground == name), default=0)
                       for name in (left, right))
        if strength > best:
            pair = left, right
            best = strength
    return sorted(differences, key=lambda d: -d.area), pair
