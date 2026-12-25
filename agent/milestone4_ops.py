"""里程碑 4 辅助引擎：纯标准库 PNG 蒙版编码、扩图锚点几何与非破坏调色配方。"""
from __future__ import annotations

import struct
from typing import Any
import zlib


# 智能光色与风格调色预设（全部使用 PhotoCraft 真实可回改调整层）
GRADING_RECIPES: dict[str, dict[str, Any]] = {
    'ecommerce_bright': {
        'label': '电商通透提亮',
        'description': '轻微提亮中间调、略增通透对比与自然饱和度，适合商品主图与白底精修。',
        'layers': [
            ('layer.newAdjustmentLayer.curves', {
                'name': '智能光色 · 通透曲线',
                'points': [[0, 0], [64, 70], [128, 142], [192, 206], [255, 255]],
            }),
            ('layer.newAdjustmentLayer.hueSaturation', {
                'name': '智能光色 · 清透饱和',
                'saturation': 8,
                'lightness': 3,
            }),
        ],
    },
    'warm_film': {
        'label': '暖调胶片',
        'description': '柔和胶片感 LUT + 轻暖滤镜，暗部微微抬起保留细节。',
        'layers': [
            ('layer.newAdjustmentLayer.colorLookup', {
                'name': '智能光色 · 暖调胶片 LUT',
                'lut': 'fadedFilm',
                'opacity': 0.55,
            }),
            ('layer.newAdjustmentLayer.photoFilter', {
                'name': '智能光色 · 暖色温',
                'filter': 'warming85',
                'density': 18,
                'preserveLuminosity': True,
            }),
        ],
    },
    'cool_studio': {
        'label': '高级冷灰棚拍',
        'description': '偏冷中性灰棚拍质感，压低杂色饱和度突出金属/科技商品质感。',
        'layers': [
            ('layer.newAdjustmentLayer.colorLookup', {
                'name': '智能光色 · 冷调棚拍 LUT',
                'lut': 'cool',
                'opacity': 0.45,
            }),
            ('layer.newAdjustmentLayer.hueSaturation', {
                'name': '智能光色 · 高级降饱和',
                'saturation': -12,
            }),
            ('layer.newAdjustmentLayer.curves', {
                'name': '智能光色 · 棚拍反差',
                'points': [[0, 6], [64, 58], [128, 128], [192, 200], [255, 250]],
            }),
        ],
    },
    'shadow_recovery': {
        'label': '低光暗部提亮保高光',
        'description': '专治逆光/欠曝商品与人像：抬升暗部与阴影，同时锚定高光防过曝。',
        'layers': [
            ('layer.newAdjustmentLayer.exposure', {
                'name': '智能光色 · 柔和补光',
                'exposure': 0.45,
                'gamma': 1.08,
            }),
            ('layer.newAdjustmentLayer.curves', {
                'name': '智能光色 · 提暗保亮曲线',
                'points': [[0, 4], [48, 72], [128, 146], [208, 214], [255, 255]],
            }),
        ],
    },
    'teal_orange': {
        'label': '电影青橙氛围',
        'description': '经典青橙色彩分离，适合活动主视觉与氛围海报。',
        'layers': [
            ('layer.newAdjustmentLayer.colorLookup', {
                'name': '智能光色 · 电影青橙 LUT',
                'lut': 'tealOrange',
                'opacity': 0.6,
            }),
        ],
    },
}


def compute_anchor_origin(src_w: int, src_h: int, dst_w: int, dst_h: int, anchor: str) -> tuple[int, int]:
    """计算 image.canvasSize 扩画布后原图左上角在新画布中的精确像素坐标。"""
    dx = dst_w - src_w
    dy = dst_h - src_h
    a = anchor.strip()
    if a in ('topLeft', 'left', 'bottomLeft'):
        ox = 0
    elif a in ('topRight', 'right', 'bottomRight'):
        ox = dx
    else:
        ox = dx // 2

    if a in ('topLeft', 'top', 'topRight'):
        oy = 0
    elif a in ('bottomLeft', 'bottom', 'bottomRight'):
        oy = dy
    else:
        oy = dy // 2
    return ox, oy


def build_rect_mask_png(
    width: int,
    height: int,
    editable_rect: tuple[int, int, int, int],
    *,
    invert: bool = False,
) -> bytes:
    """用纯标准库生成 RGBA PNG 蒙版（OpenAI /v1/images/edits 规范：alpha=0 为可重绘区域，alpha=255 为保护区域）。

    当 invert=True 时，editable_rect 内部被保护（alpha=255），外部为可重绘区（用于扩图）。
    """
    rx, ry, rw, rh = editable_rect
    x0 = max(0, min(width, rx))
    y0 = max(0, min(height, ry))
    x1 = max(x0, min(width, rx + rw))
    y1 = max(y0, min(height, ry + rh))

    # 保护像素 = 黑色不透明 (0,0,0,255)；可编辑像素 = 全透明 (0,0,0,0)
    protected_px = b'\x00\x00\x00\xff'
    editable_px = b'\x00\x00\x00\x00'

    inside_px = protected_px if invert else editable_px
    outside_px = editable_px if invert else protected_px

    full_outside_row = b'\x00' + outside_px * width
    mid_row = (
        b'\x00'
        + outside_px * x0
        + inside_px * (x1 - x0)
        + outside_px * (width - x1)
    )

    rows = []
    for y in range(height):
        rows.append(mid_row if y0 <= y < y1 else full_outside_row)
    raw = b''.join(rows)
    return _encode_rgba_png(width, height, raw)


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', crc)


def _encode_rgba_png(width: int, height: int, scanlines: bytes) -> bytes:
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(scanlines, level=6)
    return (
        b'\x89PNG\r\n\x1a\n'
        + _png_chunk(b'IHDR', ihdr)
        + _png_chunk(b'IDAT', idat)
        + _png_chunk(b'IEND', b'')
    )
