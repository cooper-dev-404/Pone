"""基于同一原始图层试算蒙版，最后只提交一个可编辑副本。"""
from __future__ import annotations

import base64
from dataclasses import asdict
from pathlib import Path
import secrets
import subprocess
import tempfile

from .config import agent_home, resolve_user_path
from .engine_backend import CanvasChanged, SRGB, canvas_identity, check_write, checkpoint_write, source_revision, staged_cli, write_scope
from .layer_context import find_layer, walk_layers
from .mask_compare import compare_alpha, compare_candidates
from .matte_review import (Candidate, MatteRejected, can_combine, choose, covered, evaluate, inspect_mask,
                           locally_acceptable, review_regions)
from .milestone4_ops import _decode_png_to_rgba, _rgba_to_png_bytes


NAME = '语义主体 · 可编辑蒙版'


def original_layer(layers, ref):
    if ref is None:
        selected = [node for node, _ in walk_layers(layers) if node.get('selected')]
        if len(selected) != 1:
            raise ValueError('请指定要抠图的单个原始图层。')
        ref = selected[0]['id']
    node, parents = find_layer(layers, ref)
    if not node:
        raise ValueError(f'找不到图层「{ref}」。')
    if parents:
        raise ValueError('暂不支持隔离组内图层，请先使用独立原图。')
    # 兼容先前连续“重新抠”留下的多层同名结果。只跟随紧邻的副本链。
    i = layers.index(node)
    while i < len(layers) and layers[i]['name'] == NAME and layers[i].get('hasMask'):
        i += 1
    if i == len(layers) or layers[i].get('kind', '').lower() not in ('pixel', 'smartobject', 'smart object'):
        raise ValueError('找不到对应的原始像素或智能对象，请指定原图。')
    start = i
    while start and layers[start-1]['name'] == NAME and layers[start-1].get('hasMask'):
        start -= 1
    return layers[i], [layer['id'] for layer in layers[start:i] if layer['visible']]


def isolate(backend, source, info, layer, output, *, remove_mask=True):
    steps = [('layer.select', {'layer': layer['id']})]
    for node in info['layers']:
        visible = node['id'] == layer['id']
        if visible != node['visible']:
            steps.append(('layer.setProps', {'layer': node['id'], 'visible': visible}))
    if remove_mask and layer.get('hasMask'):
        steps.append(('layer.layerMask.delete', {'layer': layer['id']}))
    steps.append(SRGB)
    backend.editor.edit(source, steps, output, options=['--metadata', 'none'])


def run_worker(runtime, script, *paths):
    cmd = [str(runtime), '-I', str(Path(__file__).with_name(script)), *map(str, paths)]
    scope = write_scope.get()
    if scope and scope.control:
        scope.control.infer(cmd)
    else:
        subprocess.run(cmd, timeout=90, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def candidates_for(backend, root, original, args):
    candidates = []
    failures = []
    model = agent_home() / 'matte'
    runtime = model / 'venv' / 'bin' / 'python'
    weights = model / 'isnet.onnx'
    methods = ['subject', 'background']
    if weights.is_file() and runtime.is_file():
        methods.insert(0, 'isnet')
    # 默认细化破坏结构时，回到同一原始像素试算未细化的选区。显式指定的半径保持不变。
    def trials():
        yield from methods
        if ('refine_radius' not in args and candidates
                and not any(locally_acceptable(c.metrics) for c in candidates)):
            yield 'subject_raw'
            yield 'background_raw'

    for method in trials():
        checkpoint_write()
        radius = 0 if method.endswith('_raw') else args.get('refine_radius', 4)
        path = root / (method + '.png')
        try:
            if method == 'isnet':
                run_worker(runtime, 'matte_isnet.py', weights, original, path)
            elif method in ('subject', 'subject_raw'):
                steps = [('select.subject', {'mode': 'replace', 'sampleAllLayers': False})]
                if radius:
                    steps.append(('select.refineEdge', {'radius': radius, 'smartRadius': True,
                                                        'output': 'selection', 'sampleAllLayers': False}))
                steps.append(('layer.layerMask.revealSelection', {}))
                backend.editor.edit(original, steps, path)
            else:
                backend.editor.edit(original, [('layer.removeBackground', {'sampleAllLayers': False,
                                    'refine': radius > 0})], path)
            checkpoint_write()
            preview = base64.b64decode(backend.render_preview_png(str(path), max_side=384)['png_base64'])
            metrics = inspect_mask(*_decode_png_to_rgba(preview))
            candidates.append(Candidate(method, path, preview, metrics))
        except (CanvasChanged, InterruptedError):
            raise
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            failures.append({'method': method, 'error': type(exc).__name__})
    if not candidates:
        raise ValueError(f'未生成可检查的蒙版，原稿未改动。{failures}')
    return candidates, failures


def check_color_candidate(base, preview):
    w, h, original = _decode_png_to_rgba(base.preview)
    pw, ph, pixels = _decode_png_to_rgba(preview)
    if (w, h) != (pw, ph):
        raise ValueError('校正候选尺寸不一致。')
    before = base.metrics
    after = inspect_mask(w, h, pixels)
    iou, changes = compare_alpha(w, h, original[3::4], pixels[3::4], ('isnet', 'isnet_color'))
    reduction = 1 - after['soft_fraction'] / max(before['soft_fraction'], 1e-5)
    problems = []
    if iou < 0.95 or changes:
        problems.append('主体轮廓变化过大')
    if reduction < 0.15:
        problems.append('半透明区域改善不足')
    if after['holes'] > before['holes'] or after['hole_fraction'] > before['hole_fraction'] + 0.0005:
        problems.append('透明孔洞增加')
    if after['detached'] > before['detached'] + 0.001:
        problems.append('分离前景增加')
    if not locally_acceptable(after):
        problems.append('蒙版结构检查失败')
    after['color_check'] = {'accepted': not problems, 'problems': problems, 'iou': round(iou, 4),
                            'detached_before': before['detached'], 'detached_after': after['detached'],
                            'soft_reduction': round(reduction, 4)}
    return after


def add_trial(candidate, candidates, failures, regions):
    # 派生候选可能围成新孔洞或断开局部，保留原来的验收位置，放不下新增风险时舍弃方案。
    w, h = int.from_bytes(candidate.preview[16:20], 'big'), int.from_bytes(candidate.preview[20:24], 'big')
    proposed = regions.copy()
    for point in candidate.metrics['focus']:
        if not covered(proposed, w, h, *point[1:]):
            proposed.append(point)
    if len(proposed) > 3:
        failures.append({'method': candidate.method, 'error': '新增风险超过局部复核上限'})
        return
    regions[:] = proposed
    candidates.append(candidate)


def try_color_candidate(backend, root, original, candidates, failures, regions, args):
    """图像特征提供依据时才重算。和原候选共用一次视觉请求，优先保留已有的组合方案。"""
    base = next((c for c in candidates if c.method == 'isnet'), None)
    if (not base or len(candidates) >= 5 or args.get('refine_radius') == 0
            or not locally_acceptable(base.metrics)):
        return
    w, h = int.from_bytes(base.preview[16:20], 'big'), int.from_bytes(base.preview[20:24], 'big')
    points = [(x, y) for kind, x, y in base.metrics['focus'] if kind == 'soft']
    if not points or not all(covered(regions, w, h, x, y) for x, y in points):
        return
    paths = [root / 'isnet_color.png']
    if len(candidates) < 4:
        paths.append(root / 'isnet_exterior.png')
    method = 'isnet_color'
    try:
        checkpoint_write()
        runtime = agent_home() / 'matte' / 'venv' / 'bin' / 'python'
        run_worker(runtime, 'matte_color.py', original, base.path, *paths)
        checkpoint_write()
        if not paths[0].exists():
            failures.append({'method': method, 'error': '原片不适用或颜色区分不足'})
            return
        for path in paths:
            if not path.exists():
                break
            method = path.stem
            checkpoint_write()
            preview = base64.b64decode(backend.render_preview_png(str(path), max_side=384)['png_base64'])
            metrics = check_color_candidate(base, preview)
            if not metrics['color_check']['accepted']:
                failures.append({'method': method, 'error': '、'.join(metrics['color_check']['problems']),
                                 **metrics['color_check']})
                break
            if method == 'isnet_exterior':
                if not candidates or candidates[-1].method != 'isnet_color':
                    break
                # 第二份必须确实减少外围低透明度像素，且没有损失前景核心或新增孔洞。
                previous = candidates[-1]
                _, _, left = _decode_png_to_rgba(previous.preview)
                _, _, right = _decode_png_to_rgba(preview)
                removed = sum(a >= 32 > b for a, b in zip(left[3::4], right[3::4]))
                if (removed < max(4, w*h*0.0003) or metrics['holes'] > previous.metrics['holes']
                        or any(a >= 128 and b < 96 for a, b in zip(left[3::4], right[3::4]))):
                    failures.append({'method': method, 'error': '清理外围残留的证据不足'})
                    break
                metrics['color_check']['exterior_pixels'] = removed
            add_trial(Candidate(method, path, preview, metrics), candidates, failures, regions)
    except (CanvasChanged, InterruptedError):
        raise
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        failures.append({'method': method, 'error': type(exc).__name__})


def combined_trials(backend, root, original, candidates, pair, failures, regions):
    """只生成待评审方案。用原图颜色和两张同尺寸蒙版的透明度，绝不在旧结果上叠加。"""
    by_name = {c.method: c.path for c in candidates}

    def load(path):
        checkpoint_write()
        with path.open('rb') as stream:
            header = stream.read(24)
            if int.from_bytes(header[16:20], 'big') * int.from_bytes(header[20:24], 'big') > 2_000_000:
                raise ValueError('超出全尺寸合并上限')
            return _decode_png_to_rgba(header + stream.read())

    try:
        w, h, source = load(original)
        masks = []
        for name in pair:
            mw, mh, pixels = load(by_name[name])
            if (mw, mh) != (w, h):
                raise ValueError('候选与原稿尺寸不同')
            masks.append(pixels[3::4])
        alpha = source[3::4]
        for method, combine in [('union', max), ('intersection', min)]:
            checkpoint_write()
            source[3::4] = bytearray(map(min, alpha, map(combine, *masks)))
            path = root / (method + '.png')
            path.write_bytes(_rgba_to_png_bytes(w, h, source))
            checkpoint_write()
            preview = base64.b64decode(backend.render_preview_png(str(path), max_side=384)['png_base64'])
            pw, ph, rgba = _decode_png_to_rgba(preview)
            metrics = inspect_mask(pw, ph, rgba)
            add_trial(Candidate(method, path, preview, metrics), candidates, failures, regions)
    except (CanvasChanged, InterruptedError):
        raise
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        failures.append({'method': 'combine', 'error': str(exc) if isinstance(exc, ValueError) else type(exc).__name__})


def apply_steps(layer, previous, mask, args):
    src = layer['id']
    steps = [('select.deselect', {})]
    for old in [src, *previous]:
        steps.append(('layer.setProps', {'layer': old, 'visible': False}))
    steps += [('layer.select', {'layer': src}),
             ('layer.duplicate', {'name': NAME, 'inPlace': True})]
    if layer.get('hasMask'):
        steps.append(('layer.layerMask.delete', {}))
    steps += [('layer.setProps', {'visible': True, 'name': NAME}),
              ('channel.target.composite', {}),
              ('file.placeEmbedded', {'path': str(mask), 'smartObject': False, 'fit': False}),
              ('select.loadSelection', {'channel': 'transparency'}),
              ('layer.delete', {}),  # 仅移除用于加载透明度的临时置入层
              ('layer.layerMask.revealSelection', {}), ('select.deselect', {})]
    if args.get('decontaminate') and layer['kind'].lower() == 'pixel':
        # 只对蒙版副本的复合通道执行，保留源图层、智能对象和可编辑蒙版。
        steps.extend([('channel.target.composite', {}), ('layer.matting.colorDecontaminate', {
            'amount': args.get('decontaminate_amount', 75),
            'radius': max(1, min(100, round(args.get('refine_radius', 4))))})])
    return steps


def read_result(before, after, source_id):
    old = {l['id'] for l in before['layers']}
    layers = {l['id']: l for l in after['layers']}
    new = [l for key, l in layers.items() if key not in old and l['name'] == NAME
           and l.get('hasMask') and l['visible']]
    if (len(new) != 1 or len(layers) != len(old)+1 or not old.issubset(layers)
            or layers[source_id]['visible']):
        raise ValueError('未能核实独立可编辑蒙版和保留的原图层。')
    return new[0]


def verify_render(backend, doc, info, layer, best):
    # 合成图会被不透明底图遮蔽。在临时分层副本上单独渲染新图层，保留蒙版。
    if any(n['visible'] and n['id'] != layer['id'] for n in info['layers']):
        source = Path(doc) if doc else backend.export_live_canvas_copy()
        if not source:
            raise ValueError('未能导出分层副本检查落稿。')
        try:
            with tempfile.TemporaryDirectory(prefix='pyixia-verify-') as folder:
                isolated = Path(folder) / 'masked.png'
                isolate(backend, source, info, layer, isolated, remove_mask=False)
                actual = backend.render_preview_png(str(isolated), max_side=384)
        finally:
            if not doc:
                from .engine_backend import EngineBackend
                if isinstance(backend, EngineBackend):
                    backend.cleanup_live_copy(source)
                else:
                    source.unlink(missing_ok=True)
    else:
        actual = backend.render_preview_png(doc, max_side=384)
    w, h, rendered = _decode_png_to_rgba(base64.b64decode(actual['png_base64']))
    pw, ph, expected = _decode_png_to_rgba(best.preview)
    if (pw, ph) != (w, h):
        raise ValueError('落稿预览与候选尺寸不一致。')
    iou, differences = compare_alpha(w, h, expected[3::4], rendered[3::4], ('candidate', 'render'))
    if iou < 0.96:
        raise ValueError('实际渲染与所选蒙版不一致，可能发生了偏移。')
    if differences:
        spot = differences[0]
        kind = '丢失前景' if spot.foreground == 'candidate' else '多出前景'
        raise ValueError(f'落稿局部与候选不一致，预览坐标 ({spot.x}, {spot.y}) 附近{kind}。')
    return round(iou, 4)


def run(backend, args, client, endpoint, usage):
    from .engine_backend import EngineBackend
    doc, out = args.get('document_path'), args.get('output_path')
    live = backend._should_use_bridge(doc, out)
    before = backend.inspect(doc)
    expected_rev = before.get('revision')
    layer, previous = original_layer(before['layers'], args.get('layer'))
    is_real_backend = isinstance(backend, EngineBackend)
    with tempfile.TemporaryDirectory(prefix='pyixia-matte-') as folder:
        root = Path(folder)
        checkpoint_write()
        temp_live_copy = False
        if live:
            source = None
            if is_real_backend:
                try:
                    source, temp_live_copy = backend.materialize_document_path(doc)
                except Exception:
                    source = None
            if source is None:
                source = backend.export_live_canvas_copy()
                temp_live_copy = source is not None
        else:
            source = resolve_user_path(doc, must_exist=True)
        if not source:
            raise ValueError('当前画布无法导出分层副本，未改动原稿。请先保存为 .pcraft。')
        if live and is_real_backend and getattr(backend, '_last_app_save_revision', None) is not None:
            expected_rev = backend._last_app_save_revision
        try:
            version = source_revision(source)
            original = root / 'original.png'
            with staged_cli():
                isolate(backend, source, before, layer, original)
        finally:
            if live and temp_live_copy:
                if is_real_backend:
                    backend.cleanup_live_copy(source)
                else:
                    source.unlink(missing_ok=True)
        with staged_cli():
            candidates, failures = candidates_for(backend, root, original, args)
        checkpoint_write()
        differences, pair = compare_candidates(candidates, checkpoint_write)
        preview = candidates[0].preview
        w, h = int.from_bytes(preview[16:20], 'big'), int.from_bytes(preview[20:24], 'big')
        regions = review_regions(candidates, w, h, differences)
        combined = None
        if (endpoint is not None and pair and len(candidates) <= 3
                and can_combine(pair, differences, regions, w, h)):
            count = len(candidates)
            with staged_cli():
                combined_trials(backend, root, original, candidates, pair, failures, regions)
            if len(candidates) > count:
                combined = pair
        with staged_cli():
            try_color_candidate(backend, root, original, candidates, failures, regions, args)
        checkpoint_write()
        review = {'verified': False, 'regions': regions, 'combined_from': combined,
                  'differences': [asdict(d) for d in differences[:6]],
                  'retried_unrefined': any(c.method.endswith('_raw') for c in candidates),
                  'candidates': {c.method: c.metrics for c in candidates}, 'votes': None, 'failed': failures}
        votes = None
        if endpoint is not None:
            with staged_cli():
                src = base64.b64decode(backend.render_preview_png(str(original), max_side=384)['png_base64'])
            checkpoint_write()
            scope = write_scope.get()
            try:
                votes = evaluate(client, endpoint, usage, src, candidates, regions=regions,
                                 cancel_event=scope.control if scope else None)
                review['votes'] = votes
            except ValueError as exc:
                raise MatteRejected(f'无法核实视觉评审，未提交蒙版。{exc}', report=review) from exc
            checkpoint_write()
            if scope and scope.cost_limit and scope.cost_limit():
                raise ValueError('视觉评审后已达费用上限，未写入稿件。')
        try:
            best = choose(candidates, votes)
        except MatteRejected as exc:
            hint = '' if any(c.method == 'isnet' for c in candidates) else ' 可运行 app/安装本地抠图.command 启用独立分割模型。'
            raise MatteRejected(f'{exc}{hint}', report=review) from exc
        review.update(selected=best.method, semantic=votes is not None)

        def validate(path, info):
            try:
                new = read_result(before, info, layer['id'])
                return new, verify_render(backend, path, info, new, best)
            except ValueError as exc:
                raise MatteRejected(f'落稿验收未通过。{exc}', report=review) from exc

        steps = apply_steps(layer, previous, best.path, args)
        checkpoint_write()
        if live:
            now = backend.inspect(None)
            if canvas_identity(now) != canvas_identity(before) or now.get('revision') != expected_rev:
                raise CanvasChanged('分析期间画布发生变化，已放弃候选。')
            result = backend.execute_commands(steps, snapshot_label='主体抠图')
            try:
                after = backend.inspect(None)
                new, overlap = validate(None, after)
            except (ValueError, RuntimeError, OSError):
                backend.undo_snapshot(result['snapshot_id'])
                raise
        else:
            dest = resolve_user_path(out, must_exist=False) if out else source
            if dest.suffix.lower() not in ('.psd', '.pcraft'):
                if out:
                    raise ValueError('可编辑蒙版请另存为 .pcraft 或 .psd。')
                dest = source.with_name(f'{source.stem}-抠图-{secrets.token_hex(4)}.pcraft')

            def write(staged):
                check_write()
                if source_revision(source) != version:
                    raise CanvasChanged('分析期间原稿已变更，已放弃候选。')
                backend.editor.edit(source, steps, staged)
                info = backend.inspect(str(staged))
                new, overlap = validate(str(staged), info)
                return {'new': new, 'overlap': overlap}

            result = backend.edit_disk_file(dest, '主体抠图', write)
            new = result['new']
            overlap = result['overlap']
        notes = []
        if votes is None:
            notes.append('仅检查蒙版结构，尚未通过视觉模型核实语义。')
        if not any(c.method == 'isnet' for c in candidates):
            notes.append('本次未使用 IS-Net。可运行 app/安装本地抠图.command 安装或修复。')
        if args.get('decontaminate') and layer['kind'].lower() != 'pixel':
            notes.append('保留智能对象，未修改边缘像素颜色。')
        if votes is None and differences:
            notes.append('候选轮廓存在局部分歧，请对照原图检查主体缺损或背景残留。')
        if votes is None and any(kind == 'soft' for kind, _, _ in best.metrics['focus']):
            notes.append('所选蒙版有成片半透明区域，请检查主体是否变淡或仍有背景。')
        review.update(verified=True, render_iou=overlap)
        return {'mode': result['mode'], 'snapshot_id': result.get('snapshot_id'), 'output': result.get('output'),
                'target': args['target'], 'source_layer_id': layer['id'], 'layer_id': new['id'],
                'layer_name': NAME, 'editable_mask_preserved': True, 'matte_review': review,
                'steps_executed': len(steps), 'auto_rasterized': False,
                'decontaminate_applied': steps[-1][0] == 'layer.matting.colorDecontaminate',
                'notes': notes}
