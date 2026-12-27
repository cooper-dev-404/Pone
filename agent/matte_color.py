"""在本地抠图虚拟环境中，用同一原片的可靠前景、背景颜色复核大块半透明区域。"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter


def color_probability(image: Image.Image, alpha: np.ndarray) -> np.ndarray | None:
    foreground = alpha >= 224
    background = alpha <= 20
    if min(foreground.sum(), background.sum()) < max(64, alpha.size * 0.01):
        return None

    # 明度分箱略宽于色差，降低阴影影响。留两格边界，平滑时黑白两端不会串色。
    rgb = np.asarray(image.filter(ImageFilter.GaussianBlur(1.5)), dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    shape = (30, 107, 107)
    keys = np.ravel_multi_index(((r+2*g+b)//40+2, (r-g+255)//5+2, (g-b+255)//5+2), shape)

    def density(region):
        hist = np.bincount(keys[region], minlength=np.prod(shape)).reshape(shape).astype(np.float32)
        for axis in range(3):
            for _ in range(2):
                hist = (np.roll(hist, 1, axis) + 2*hist + np.roll(hist, -1, axis)) * 0.25
        return hist / region.sum()

    fg, bg = density(foreground), density(background)
    # 颜色分布高度重合，或颜色在两边都没有样本时，不推断归属。
    if np.minimum(fg, bg).sum() > 0.5:
        return None
    return ((fg + 1e-5) / (fg + bg + 2e-5)).astype(np.float32).ravel()[keys]


def exterior_pixels(passable: np.ndarray) -> np.ndarray:
    """只从图外连通的背景向内延伸。先沿行列扫描，再允许绕过短的弯曲边缘。"""
    reached = np.zeros_like(passable)
    for mask, out in ((passable, reached), (passable.T, reached.T)):
        out |= np.logical_and.accumulate(mask, axis=1)
        out[:, ::-1] |= np.logical_and.accumulate(mask[:, ::-1], axis=1)
    # 只走四邻域，不跨越对角相接的轮廓。无法确定的狭长通道保守地留在原方案。
    for _ in range(32):
        expanded = reached.copy()
        expanded[1:] |= reached[:-1]
        expanded[:-1] |= reached[1:]
        expanded[:, 1:] |= reached[:, :-1]
        expanded[:, :-1] |= reached[:, 1:]
        expanded &= passable
        if np.array_equal(expanded, reached):
            break
        reached = expanded
    return reached


def color_trials(image: Image.Image, mask: Image.Image):
    """先返回保留原透明边界的方案，证据充分时再试算外部背景残留。"""
    alpha = np.asarray(mask)
    probability = color_probability(image, alpha)
    if probability is None:
        return

    def smooth(x, radius=2):
        return np.asarray(Image.fromarray(np.rint(x * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255

    a = alpha.astype(np.float32)
    # 优先保护窄的羽化边、发丝和原始高置信度区域，颜色意见冲突时渐退到原蒙版。
    interior = smooth(((a >= 32) & (a < 224)).astype(np.float32))
    # 纹理丰富的主体内部可能混有样本稀少的颜色。只有邻域前景证据充分、几乎没有
    # 背景证据且局部颜色也偏前景时，才让相邻的可靠像素提供补充支持。
    radius = max(3, min(mask.size) * 0.04)
    fg = smooth((probability > 0.9) & (a >= 64), radius)
    bg = smooth((probability < 0.1) | (a < 32), radius)
    local = smooth(probability)
    support = np.clip((fg - 3*bg - 0.15) * 8, 0, 1) * np.clip((local - 0.5) * 8, 0, 1)
    target = np.maximum(probability, support * 0.95)
    confidence = np.maximum(np.clip((np.abs(local - 0.5) - 0.25) * 5, 0, 1), support)
    weight = 0.8 * confidence * np.clip((interior - 0.45) * 2, 0, 1)
    weight *= np.clip((a - 32) / 48, 0, 1) * np.clip((224 - a) / 48, 0, 1)
    corrected = np.rint(a + weight * (target*255 - a)).astype(np.uint8)
    # 与结构检查共用阈值，禁止校正产生新的透明孔洞或断开细小连接。
    safe = np.maximum(corrected, np.minimum(alpha, 32))
    yield Image.fromarray(safe)
    # 第二方案只处理成片、低置信度且颜色和邻域均支持背景的像素。
    weak = ((alpha < 120) & (local < 0.08) & (probability < 0.12) & (bg > 0.72))
    weak &= interior > 0.4
    clean = exterior_pixels((alpha < 32) | weak) & weak & (alpha >= 32)
    if clean.sum() >= max(16, alpha.size * 0.0005):
        result = safe.copy()
        result[clean] = np.rint(safe[clean] * 0.2).astype(np.uint8)
        yield Image.fromarray(result)


def refine_alpha(image: Image.Image, mask: Image.Image) -> Image.Image | None:
    return next(color_trials(image, mask), None)


def generate(source: Path, candidate: Path, output: Path, exterior: Path | None = None) -> None:
    with Image.open(source) as original, Image.open(candidate) as base:
        if original.size != base.size or original.width * original.height > 2_000_000:
            return
        if original.convert('RGBA').getchannel('A').getextrema() != (255, 255):
            return
        image = original.convert('RGB')
        paths = [output, exterior] if exterior else [output]
        for path, refined in zip(paths, color_trials(image, base.getchannel('A'))):
            image.putalpha(refined)
            image.save(path)


if __name__ == '__main__':
    generate(*(Path(arg) for arg in sys.argv[1:]))
