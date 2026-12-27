"""里程碑 4 辅助引擎：纯标准库 PNG 蒙版编码、扩图锚点几何与非破坏调色配方。"""
from __future__ import annotations

import collections
import io
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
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
    idat = zlib.compress(scanlines, level=4)
    return (
        b'\x89PNG\r\n\x1a\n'
        + _png_chunk(b'IHDR', ihdr)
        + _png_chunk(b'IDAT', idat)
        + _png_chunk(b'IEND', b'')
    )


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _decode_png_to_rgba(png_bytes: bytes) -> tuple[int, int, bytearray]:
    """零依赖解码标准 8-bit RGB/RGBA/Gray/GrayA PNG 为连续 RGBA bytearray。"""
    if len(png_bytes) < 24 or png_bytes[:8] != b'\x89PNG\r\n\x1a\n':
        raise ValueError('非 PNG 数据')
    pos = 8
    w = h = bit_depth = color_type = 0
    idat_parts: list[bytes] = []
    n = len(png_bytes)
    while pos + 8 <= n:
        length, kind = struct.unpack('>I4s', png_bytes[pos:pos + 8])
        pos += 8
        chunk = png_bytes[pos:pos + length]
        pos += length + 4
        if kind == b'IHDR':
            w, h, bit_depth, color_type, _, _, interlace = struct.unpack('>IIBBBBB', chunk)
            if bit_depth != 8 or interlace != 0:
                raise ValueError(f'暂不支持非 8-bit 或交错 PNG (depth={bit_depth}, interlace={interlace})')
        elif kind == b'IDAT':
            idat_parts.append(chunk)
        elif kind == b'IEND':
            break

    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color_type)
    if not channels or w <= 0 or h <= 0:
        raise ValueError(f'暂不支持 PNG 色彩类型 {color_type}')
    raw = zlib.decompress(b''.join(idat_parts))
    stride = w * channels
    bpp = channels
    prev = bytearray(stride)
    out = bytearray(w * h * 4)
    idx = 0
    for y in range(h):
        ftype = raw[idx]
        idx += 1
        row = bytearray(raw[idx:idx + stride])
        idx += stride
        if ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(a, b, c)) & 0xFF
        prev = row
        dst_base = y * w * 4
        if channels == 4:
            out[dst_base:dst_base + w * 4] = row
        elif channels == 3:
            for x in range(w):
                s = x * 3
                d = dst_base + x * 4
                out[d] = row[s]
                out[d + 1] = row[s + 1]
                out[d + 2] = row[s + 2]
                out[d + 3] = 255
        elif channels == 2:
            for x in range(w):
                s = x * 2
                d = dst_base + x * 4
                g = row[s]
                out[d] = g
                out[d + 1] = g
                out[d + 2] = g
                out[d + 3] = row[s + 1]
        else:
            for x in range(w):
                d = dst_base + x * 4
                g = row[x]
                out[d] = g
                out[d + 1] = g
                out[d + 2] = g
                out[d + 3] = 255
    return w, h, out


def _rgba_to_png_bytes(w: int, h: int, rgba: bytearray) -> bytes:
    row_bytes = w * 4
    scanlines = bytearray((row_bytes + 1) * h)
    for y in range(h):
        dst = y * (row_bytes + 1)
        src = y * row_bytes
        scanlines[dst] = 0
        scanlines[dst + 1:dst + 1 + row_bytes] = rgba[src:src + row_bytes]
    return _encode_rgba_png(w, h, bytes(scanlines))


def _decode_and_resize_rgba(
    img_bytes: bytes,
    target_w: int,
    target_h: int,
    *,
    cli_editor: Any = None,
) -> tuple[int, int, bytearray]:
    """将任意 PNG/JPEG/WebP 字节解码并精确缩放到 target_w × target_h 的 RGBA 缓冲。"""
    tw = max(16, int(target_w))
    th = max(16, int(target_h))

    # 1. 最快路径：Pillow（若环境已装）
    try:
        from PIL import Image  # type: ignore[import-not-found]
        im = Image.open(io.BytesIO(img_bytes)).convert('RGBA')
        if im.size != (tw, th):
            resample = getattr(getattr(Image, 'Resampling', Image), 'LANCZOS', 1)
            im = im.resize((tw, th), resample)
        return tw, th, bytearray(im.tobytes())
    except Exception:
        pass

    ext = '.jpg' if img_bytes[:3] == b'\xff\xd8\xff' else ('.webp' if img_bytes[:4] == b'RIFF' else '.png')
    with tempfile.TemporaryDirectory(prefix='pyixia-matte-') as tmp:
        src = Path(tmp) / f'src{ext}'
        out_png = Path(tmp) / 'resized.png'
        src.write_bytes(img_bytes)

        # 2. macOS 内置 sips（零依赖、毫秒级支持 JPEG/PNG/WebP 转 PNG 并精确缩放）
        if sys.platform == 'darwin' and Path('/usr/bin/sips').is_file():
            try:
                proc = subprocess.run(
                    ['/usr/bin/sips', '-s', 'format', 'png', '-z', str(th), str(tw), str(src), '--out', str(out_png)],
                    capture_output=True,
                    timeout=15,
                    check=False,
                )
                if proc.returncode == 0 and out_png.is_file():
                    return _decode_png_to_rgba(out_png.read_bytes())
            except Exception:
                pass

        # 3. 跨平台 PhotoCraft CLI 缩放转 PNG（零外部依赖）
        if cli_editor is not None:
            try:
                cli_editor.edit(
                    src,
                    [('image.imageSize', {'width': tw, 'height': th, 'constrain': False})],
                    out_png,
                    options=['--metadata', 'none'],
                )
                if out_png.is_file():
                    return _decode_png_to_rgba(out_png.read_bytes())
            except Exception:
                pass

    # 4. 纯标准库 PNG 解码 + 最近邻缩放兜底
    sw, sh, srgba = _decode_png_to_rgba(img_bytes)
    if sw == tw and sh == th:
        return sw, sh, srgba
    out = bytearray(tw * th * 4)
    for y in range(th):
        sy = min(sh - 1, int(y * sh / th))
        for x in range(tw):
            sx = min(sw - 1, int(x * sw / tw))
            si = (sy * sw + sx) * 4
            di = (y * tw + x) * 4
            out[di:di + 4] = srgba[si:si + 4]
    return tw, th, out


def _apply_elliptical_vignette(w: int, h: int, rgba: bytearray, feather_frac: float = 0.16) -> None:
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    rx = max(1.0, w / 2.0)
    ry = max(1.0, h / 2.0)
    inner = max(0.5, 1.0 - feather_frac)
    for y in range(h):
        dy = (y - cy) / ry
        dy2 = dy * dy
        row_off = y * w * 4
        for x in range(w):
            dx = (x - cx) / rx
            r = math.sqrt(dx * dx + dy2)
            if r <= inner:
                a = 255
            elif r >= 1.0:
                a = 0
            else:
                t = (1.0 - r) / max(1e-6, 1.0 - inner)
                # smoothstep 柔和过渡
                a = int(round(255.0 * (t * t * (3.0 - 2.0 * t))))
            rgba[row_off + x * 4 + 3] = a


def cover_crop_rgba_png(
    img_bytes: bytes,
    target_w: int,
    target_h: int,
    src_w: int,
    src_h: int,
    *,
    cli_editor: Any = None,
) -> bytes:
    """等比缩放并居中裁剪（CSS object-fit: cover）输出精确 target_w × target_h 的满幅 PNG，不拉伸不变形、不抠白底。"""
    tw = max(16, int(target_w))
    th = max(16, int(target_h))
    sw = max(1, int(src_w))
    sh = max(1, int(src_h))
    scale = max(tw / sw, th / sh)
    cw = max(tw, int(round(sw * scale)))
    ch = max(th, int(round(sh * scale)))
    rw, rh, rgba = _decode_and_resize_rgba(img_bytes, cw, ch, cli_editor=cli_editor)
    if rw == tw and rh == th:
        return _rgba_to_png_bytes(rw, rh, rgba)
    ox = max(0, (rw - tw) // 2)
    oy = max(0, (rh - th) // 2)
    cropped = bytearray(tw * th * 4)
    row_bytes = tw * 4
    for y in range(th):
        src_off = ((oy + y) * rw + ox) * 4
        dst_off = y * row_bytes
        cropped[dst_off:dst_off + row_bytes] = rgba[src_off:src_off + row_bytes]
    return _rgba_to_png_bytes(tw, th, cropped)


def prepare_subject_rgba_png(
    img_bytes: bytes,
    target_w: int,
    target_h: int,
    *,
    remove_bg: bool = True,
    tolerance: int = 34,
    soft_band: int = 24,
    cli_editor: Any = None,
) -> tuple[bytes, dict[str, Any]]:
    """在置入画布前完成精确缩放与确定性四角连通去底，输出带透明 Alpha 的 PNG（彻底避免桌面端魔棒/选区回滚）。"""
    w, h, rgba = _decode_and_resize_rgba(img_bytes, target_w, target_h, cli_editor=cli_editor)
    if not remove_bg:
        return _rgba_to_png_bytes(w, h, rgba), {
            'width': w,
            'height': h,
            'cutout_mode': 'none',
            'fg_ratio': 1.0,
        }

    # 采样四个角落 4×4 均值作为背景色参考
    patch = max(2, min(6, min(w, h) // 20))
    corner_boxes = [
        (0, 0),
        (w - patch, 0),
        (0, h - patch),
        (w - patch, h - patch),
    ]
    refs: list[tuple[int, int, int]] = []
    corner_alpha_sum = 0
    corner_alpha_cnt = 0
    for bx, by in corner_boxes:
        sr = sg = sb = cnt = 0
        for yy in range(by, by + patch):
            base = yy * w * 4
            for xx in range(bx, bx + patch):
                i = base + xx * 4
                sr += rgba[i]
                sg += rgba[i + 1]
                sb += rgba[i + 2]
                corner_alpha_sum += rgba[i + 3]
                corner_alpha_cnt += 1
                cnt += 1
        if cnt:
            refs.append((sr // cnt, sg // cnt, sb // cnt))

    if corner_alpha_cnt and (corner_alpha_sum / corner_alpha_cnt) < 32:
        fg_pixels = sum(1 for idx_a in range(3, len(rgba), 4) if rgba[idx_a] >= 128)
        return _rgba_to_png_bytes(w, h, rgba), {
            'width': w,
            'height': h,
            'cutout_mode': 'existing_alpha',
            'fg_ratio': round(fg_pixels / float(max(1, w * h)), 4),
        }

    def min_ref_dist(r: int, g: int, b: int) -> int:
        best = 999
        for rr, rg, rb in refs:
            d = max(abs(r - rr), abs(g - rg), abs(b - rb))
            if d < best:
                best = d
        return best

    tol_hard = max(12, int(tolerance))
    tol_soft = tol_hard + max(8, int(soft_band))
    total = w * h
    visited = bytearray(total)
    alpha_buf = bytearray([255]) * total
    queue: collections.deque[int] = collections.deque()

    # 从整圈四条边向内泛洪连通背景（不会误伤主体内部高光/白点）
    def try_seed(px: int, py: int) -> None:
        pos = py * w + px
        if visited[pos]:
            return
        i = pos * 4
        d = min_ref_dist(rgba[i], rgba[i + 1], rgba[i + 2])
        if d <= tol_soft:
            visited[pos] = 1
            queue.append(pos)

    for x in range(w):
        try_seed(x, 0)
        try_seed(x, h - 1)
    for y in range(1, h - 1):
        try_seed(0, y)
        try_seed(w - 1, y)

    while queue:
        pos = queue.popleft()
        i = pos * 4
        r, g, b = rgba[i], rgba[i + 1], rgba[i + 2]
        d = min_ref_dist(r, g, b)
        if d <= tol_hard:
            alpha_buf[pos] = 0
            x = pos % w
            y = pos // w
            if x > 0:
                np = pos - 1
                if not visited[np]:
                    ni = np * 4
                    if min_ref_dist(rgba[ni], rgba[ni + 1], rgba[ni + 2]) <= tol_soft:
                        visited[np] = 1
                        queue.append(np)
            if x + 1 < w:
                np = pos + 1
                if not visited[np]:
                    ni = np * 4
                    if min_ref_dist(rgba[ni], rgba[ni + 1], rgba[ni + 2]) <= tol_soft:
                        visited[np] = 1
                        queue.append(np)
            if y > 0:
                np = pos - w
                if not visited[np]:
                    ni = np * 4
                    if min_ref_dist(rgba[ni], rgba[ni + 1], rgba[ni + 2]) <= tol_soft:
                        visited[np] = 1
                        queue.append(np)
            if y + 1 < h:
                np = pos + w
                if not visited[np]:
                    ni = np * 4
                    if min_ref_dist(rgba[ni], rgba[ni + 1], rgba[ni + 2]) <= tol_soft:
                        visited[np] = 1
                        queue.append(np)
        else:
            alpha_buf[pos] = int(round(255.0 * (d - tol_hard) / max(1, tol_soft - tol_hard)))

    fg_pixels = sum(1 for a in alpha_buf if a >= 128)
    fg_ratio = fg_pixels / float(max(1, total))
    removed_islands = 0

    if 0.08 <= fg_ratio <= 0.94:
        # 1. 连通域去孤立漂浮碎片（清除 AI 生图常附带的孤立花瓣/彩屑/飘浮噪点，保留主体及面积>=主体4%的大块）
        comp_seen = bytearray(total)
        components: list[list[int]] = []
        for start in range(total):
            if alpha_buf[start] >= 64 and not comp_seen[start]:
                comp_seen[start] = 1
                stack = [start]
                pixels: list[int] = []
                while stack:
                    cur = stack.pop()
                    pixels.append(cur)
                    cx_p = cur % w
                    cy_p = cur // w
                    if cx_p > 0:
                        nb = cur - 1
                        if not comp_seen[nb] and alpha_buf[nb] >= 64:
                            comp_seen[nb] = 1
                            stack.append(nb)
                    if cx_p + 1 < w:
                        nb = cur + 1
                        if not comp_seen[nb] and alpha_buf[nb] >= 64:
                            comp_seen[nb] = 1
                            stack.append(nb)
                    if cy_p > 0:
                        nb = cur - w
                        if not comp_seen[nb] and alpha_buf[nb] >= 64:
                            comp_seen[nb] = 1
                            stack.append(nb)
                    if cy_p + 1 < h:
                        nb = cur + w
                        if not comp_seen[nb] and alpha_buf[nb] >= 64:
                            comp_seen[nb] = 1
                            stack.append(nb)
                components.append(pixels)

        if len(components) > 1:
            largest_size = max(len(c) for c in components)
            keep_min = max(24, int(largest_size * 0.04))
            for comp in components:
                if len(comp) < keep_min:
                    removed_islands += 1
                    for p in comp:
                        alpha_buf[p] = 0
                        # 连带清除紧贴孤立碎片的 1px 半透明残留
                        cx_p = p % w
                        cy_p = p // w
                        if cx_p > 0 and alpha_buf[p - 1] < 64:
                            alpha_buf[p - 1] = 0
                        if cx_p + 1 < w and alpha_buf[p + 1] < 64:
                            alpha_buf[p + 1] = 0
                        if cy_p > 0 and alpha_buf[p - w] < 64:
                            alpha_buf[p - w] = 0
                        if cy_p + 1 < h and alpha_buf[p + w] < 64:
                            alpha_buf[p + w] = 0

        # 2. 对半透明边缘做抗锯齿平滑 + 去背景溢色净化（消除白底抠图的泛白毛边）
        bg_r = sum(c[0] for c in refs) // max(1, len(refs))
        bg_g = sum(c[1] for c in refs) // max(1, len(refs))
        bg_b = sum(c[2] for c in refs) // max(1, len(refs))

        for y in range(1, h - 1):
            row_p = y * w
            for x in range(1, w - 1):
                p = row_p + x
                a = alpha_buf[p]
                pi = p * 4
                if 0 < a < 255 or (a == 255 and (alpha_buf[p - 1] == 0 or alpha_buf[p + 1] == 0 or alpha_buf[p - w] == 0 or alpha_buf[p + w] == 0)):
                    avg = (
                        a * 4
                        + alpha_buf[p - 1]
                        + alpha_buf[p + 1]
                        + alpha_buf[p - w]
                        + alpha_buf[p + w]
                    ) // 8
                    # 轻微收紧低透明噪点并对边缘反混合去白雾
                    if avg < 24:
                        rgba[pi + 3] = 0
                    else:
                        rgba[pi + 3] = avg
                        if avg < 242:
                            af = avg / 255.0
                            inv = 1.0 - af
                            rgba[pi] = max(0, min(255, int(round((rgba[pi] - inv * bg_r) / af))))
                            rgba[pi + 1] = max(0, min(255, int(round((rgba[pi + 1] - inv * bg_g) / af))))
                            rgba[pi + 2] = max(0, min(255, int(round((rgba[pi + 2] - inv * bg_b) / af))))
                else:
                    rgba[pi + 3] = a
        # 边界行直接写入
        for x in range(w):
            rgba[x * 4 + 3] = alpha_buf[x]
            rgba[((h - 1) * w + x) * 4 + 3] = alpha_buf[(h - 1) * w + x]
        for y in range(h):
            rgba[(y * w) * 4 + 3] = alpha_buf[y * w]
            rgba[(y * w + w - 1) * 4 + 3] = alpha_buf[y * w + w - 1]
        cutout_mode = 'corner_flood_alpha'
    else:
        # 覆盖率异常（背景过于复杂或全图同色）：自动兜底为柔和椭圆羽化透明边缘，绝不清空主体
        _apply_elliptical_vignette(w, h, rgba, feather_frac=0.16)
        cutout_mode = 'soft_vignette_alpha'
        fg_ratio = 0.72

    return _rgba_to_png_bytes(w, h, rgba), {
        'width': w,
        'height': h,
        'cutout_mode': cutout_mode,
        'fg_ratio': round(fg_ratio, 3),
        'removed_islands': removed_islands,
    }
