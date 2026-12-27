"""在本地渲染上测量文字的可见性和背景干扰，基于实际渲染结果选择局部修复方案。"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
import tempfile
from typing import Callable

from .engine_backend import EngineBackend, checkpoint_write
from .milestone4_ops import _decode_png_to_rgba


@dataclass
class Preview:
    width: int
    height: int
    luminance: bytearray
    canvas: tuple[int, int]
    subject: bytearray | None = None

    @classmethod
    def render(cls, backend: EngineBackend, path: str, canvas: tuple[int, int], *,
               subjects: list[int] | None = None) -> Preview:
        checkpoint_write()
        result = backend.render_preview_png(path, max_side=384)
        w, h, rgba = _decode_png_to_rgba(base64.b64decode(result['png_base64']))
        subject = None
        if subjects:
            # 只看抠图层的透明度。底色和其余文字不能算成主体。
            layers = backend.inspect(path)['layers']
            visible = {n['id'] for n in layers if n.get('visible')}
            if not set(subjects) <= visible:
                raise ValueError('无法核实主体层，已取消自动移位。')
            mask = rgba
            if visible != set(subjects):
                with tempfile.TemporaryDirectory(prefix='pyixia-subject-') as folder:
                    isolated = Path(folder) / 'subject.png'
                    steps = [('layer.setProps', {'layer': key, 'visible': False})
                             for key in visible.difference(subjects)]
                    backend.editor.edit(Path(path), steps, isolated, options=['--metadata', 'none'])
                    png = backend.render_preview_png(str(isolated), max_side=384)
                    mw, mh, mask = _decode_png_to_rgba(base64.b64decode(png['png_base64']))
                    if (mw, mh) != (w, h):
                        raise ValueError('主体与稿件预览尺寸不一致。')
            subject = bytearray(v >= 128 for v in mask[3::4])
        if list(result['source_size']) != list(canvas):
            raise ValueError('渲染与稿件尺寸不符，无法验收排版。')
        # 透明像素按白底合成，避免透明区的 RGB 噪声干扰比较。
        light = bytearray(w * h)
        for i in range(w * h):
            r, g, b, a = rgba[4*i:4*i+4]
            gray = (54*r + 183*g + 19*b) >> 8
            light[i] = 255 - (255 - gray) * a // 255
        return cls(w, h, light, canvas, subject)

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
        edges = changed = covered = 0
        pixels = self.luminance
        for row in range(y, bottom):
            for col in range(x, right):
                i = row * self.width + col
                if self.subject is not None:
                    covered += self.subject[i]
                if ((col > x and abs(pixels[i] - pixels[i-1]) >= 25)
                        or (row > y and abs(pixels[i] - pixels[i-self.width]) >= 25)):
                    edges += 1
                if rendered and abs(pixels[i] - rendered.luminance[i]) >= 45:
                    changed += 1
        area = max(1, (right-x) * (bottom-y))
        metrics = {'edge_ratio': round(edges / area, 4)}
        if self.subject is not None:
            metrics['subject_ratio'] = round(covered / area, 4)
        if rendered:
            metrics.update(changed_pixels=changed, visible_ratio=round(changed / area, 4))
        return metrics

    def candidates(self, bounds: list, conflicts: Callable[[list], bool], ink: float | None,
                   frame: list) -> list[tuple[int, int]]:
        """只在所属画板内找位置。按移动距离、留白和文字与背景亮度差排序。"""
        x, top, right, bottom = bounds
        x0, y0, width, height = frame
        w, h = right-x, bottom-top
        if not 0 < w <= width or not 0 < h <= height:
            return []
        gap = max(4, round(h * 0.2))
        mx, my = min(gap, (width-w)//2), min(gap, (height-h)//2)
        left, last = x0+mx, x0+width-w-mx
        start, end = y0+my, y0+height-h-my
        nearest_x = min(last, max(left, x))
        nearest_y = min(end, max(start, top))
        xs = {nearest_x, left, last, (left+last)//2}
        ys = {nearest_y, end, *range(ceil(start), floor(end)+1, max(gap, ceil(height/40)))}
        choices = []
        for xx in sorted(xs):
            for yy in sorted(ys):
                dx, dy = round(xx-x), round(yy-top)
                if not (dx or dy) or conflicts([xx, yy-my, xx+w, yy+h+my]):
                    continue
                box = [xx, yy, xx+w, yy+h]
                metrics = self.measure(box)
                edges = metrics['edge_ratio']
                if edges > MAX_EDGES or metrics.get('subject_ratio', 0) > MAX_SUBJECT:
                    continue
                penalty = 0
                if ink is not None:
                    a, b, c, d = self.region(box)
                    sample = [self.luminance[r*self.width+k] for r in range(b, d, 3) for k in range(a, c, 3)]
                    if sample:
                        penalty = sum(abs(v-ink) < 65 for v in sample) / len(sample)
                score = 1.5*abs(dx)/width + abs(dy)/height + 4*edges + penalty + (0.04 if dy < 0 else 0)
                choices.append((score, dx, dy))
        return [(dx, dy) for _, dx, dy in sorted(choices)]


MAX_EDGES = 0.045
MAX_SUBJECT = 0.02


def assess(background: Preview, rendered: Preview, bounds: list, overlap: bool) -> dict:
    metrics = background.measure(bounds, rendered)
    problems = []
    if overlap:
        problems.append('与已有文字重叠')
    if metrics.get('subject_ratio', 0) > MAX_SUBJECT:
        problems.append('遮挡抠图主体')
    if metrics['edge_ratio'] > MAX_EDGES:
        problems.append('背景边缘密集')
    if metrics['changed_pixels'] < 6 or metrics['visible_ratio'] < 0.02:
        problems.append('渲染后文字对比不足')
    return {'bounds': bounds, **metrics, 'problems': problems}


class LayoutRejected(ValueError):
    """只在暂存操作尚未提交时抛出，保留候选测量供编排器诊断。"""

    def __init__(self, report: dict):
        self.report = report
        super().__init__('自动排版未通过，未写入本次文字修改。' + '、'.join(report['final']['problems']))


def verify_layout(background: Preview, render: Callable, details: dict, layer: int, frame: list,
                  conflicts: Callable, move: Callable, warnings: Callable) -> tuple[dict, dict]:
    """从同一临时稿回读每次移动，永远只按目标位置和当前实测位置的差值平移。"""
    bounds = details.get('bounds')
    if details.get('layer') != layer or not isinstance(bounds, list) or len(bounds) != 4:
        raise ValueError('未能定位待验收的文字层，已取消自动排版。')

    def measure(info):
        box = info['bounds']
        result = assess(background, render(), box, conflicts(box))
        result['problems'].extend(warnings(info))
        return result

    def move_to(x, y):
        checkpoint_write()
        left, top = details['bounds'][:2]
        info = move(round(x - left), round(y - top))
        if info.get('layer') != layer or len(info.get('bounds') or []) != 4:
            raise ValueError('移动后无法核实文字层，已取消自动排版。')
        return info

    initial = final = measure(details)
    trials = []
    if initial['problems']:
        style = ((details.get('runs') or [{}])[0].get('style') or {})
        color = style.get('color') or {}
        ink = None
        if isinstance(color, dict) and color.get('mode') == 'Rgb' and len(color.get('c') or []) >= 3:
            ink = sum(c*k for c, k in zip(color['c'], (54, 183, 19)))
        for dx, dy in background.candidates(bounds, conflicts, ink, frame):
            x, y = bounds[0]+dx, bounds[1]+dy
            if trials:
                first = trials[0]['bounds']
                if abs(y-first[1]) < bounds[3]-bounds[1] and abs(x-first[0]) < bounds[2]-bounds[0]:
                    continue
            details = move_to(x, y)
            final = measure(details)
            trials.append(final)
            if len(trials) == 2:
                break

        def score(trial):
            box = trial['bounds']
            dx, dy = box[0]-bounds[0], box[1]-bounds[1]
            penalty = 0.04 if dy < 0 and conflicts(bounds) else 0
            return (min(0.25, trial['visible_ratio']) - trial['edge_ratio'] - penalty
                    - 0.2*abs(dy)/frame[3] - 0.4*abs(dx)/frame[2])

        winner = max((t for t in trials if not t['problems']), key=score, default=None)
        if winner and winner is not final:
            details = move_to(*winner['bounds'][:2])
            final = measure(details)
    report = {'initial': initial, 'trials': trials, 'final': final, 'verified': not final['problems'],
              'moved': initial['bounds'] != final['bounds']}
    if not report['verified']:
        raise LayoutRejected(report)
    return details, report
