"""在本地渲染上测量新文字的可见性和背景干扰。只搜索同一列的留白。"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from math import ceil, floor
from typing import Callable

from .engine_backend import EngineBackend, check_write
from .milestone4_ops import _decode_png_to_rgba


@dataclass
class Preview:
    width: int
    height: int
    luminance: bytearray
    canvas: tuple[int, int]

    @classmethod
    def render(cls, backend: EngineBackend, path: str, canvas: tuple[int, int]) -> Preview:
        check_write()
        result = backend.render_preview_png(path, max_side=384)
        w, h, rgba = _decode_png_to_rgba(base64.b64decode(result['png_base64']))
        if list(result['source_size']) != list(canvas):
            raise ValueError('渲染与稿件尺寸不符，无法验收排版。')
        # 透明像素按白底合成，避免透明区的 RGB 噪声干扰比较。
        light = bytearray(w * h)
        for i in range(w * h):
            r, g, b, a = rgba[4*i:4*i+4]
            gray = (54*r + 183*g + 19*b) >> 8
            light[i] = 255 - (255 - gray) * a // 255
        return cls(w, h, light, canvas)

    def region(self, bounds: list) -> tuple[int, int, int, int]:
        sx, sy = self.width / self.canvas[0], self.height / self.canvas[1]
        x, y, right, bottom = bounds
        return (max(0, floor(x*sx)), max(0, floor(y*sy)),
                min(self.width, ceil(right*sx)), min(self.height, ceil(bottom*sy)))

    def measure(self, bounds: list, rendered: Preview | None = None) -> dict:
        """背景相邻像素亮度跳变占比，以及加入字形后显著改变的像素占比。"""
        x, y, right, bottom = self.region(bounds)
        if rendered and (self.width, self.height) != (rendered.width, rendered.height):
            raise ValueError('两次预览尺寸不符，无法确认文字。')
        edges = changed = 0
        pixels = self.luminance
        for row in range(y, bottom):
            for col in range(x, right):
                i = row * self.width + col
                if ((col > x and abs(pixels[i] - pixels[i-1]) >= 25)
                        or (row > y and abs(pixels[i] - pixels[i-self.width]) >= 25)):
                    edges += 1
                if rendered and abs(pixels[i] - rendered.luminance[i]) >= 45:
                    changed += 1
        area = max(1, (right-x) * (bottom-y))
        metrics = {'edge_ratio': round(edges / area, 4)}
        if rendered:
            metrics.update(changed_pixels=changed, visible_ratio=round(changed / area, 4))
        return metrics

    def candidates(self, bounds: list, conflicts: Callable[[list], bool]) -> list[int]:
        x, top, right, bottom = bounds
        width, height = self.canvas
        if x < 0 or right > width or bottom <= top or right <= x:
            return []
        # 限制候选数量。保留横向对齐，距离相近时优先往下排。
        gap = max(4, round((bottom - top) * 0.2))
        stride = max(gap, ceil(height / 64))
        choices = []
        for y in range(gap, floor(height - (bottom-top) - gap) + 1, stride):
            dy = round(y - top)
            box = [x, top+dy, right, bottom+dy]
            if not dy or conflicts([x, top+dy-gap, right, bottom+dy+gap]):
                continue
            edges = self.measure(box)['edge_ratio']
            if edges <= MAX_EDGES:
                choices.append((abs(dy) / height + edges * 4 + (0.04 if dy < 0 else 0), dy))
        return [dy for _, dy in sorted(choices)]


MAX_EDGES = 0.045


def assess(background: Preview, rendered: Preview, bounds: list, overlap: bool) -> dict:
    metrics = background.measure(bounds, rendered)
    problems = []
    if overlap:
        problems.append('与已有文字重叠')
    if metrics['edge_ratio'] > MAX_EDGES:
        problems.append('背景边缘密集')
    if metrics['changed_pixels'] < 6 or metrics['visible_ratio'] < 0.02:
        problems.append('渲染后文字对比不足')
    return {'bounds': bounds, **metrics, 'problems': problems}
