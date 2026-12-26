"""基于同一原始图层试算蒙版，最后只提交一个可编辑副本。"""
from __future__ import annotations

import base64
from pathlib import Path
import secrets
import subprocess
import tempfile

from .config import agent_home, resolve_user_path
from .engine_backend import CanvasChanged, SRGB, canvas_identity, check_write, checkpoint_write, source_revision, staged_cli, write_scope
from .layer_context import find_layer, walk_layers
from .matte_review import Candidate, MatteRejected, choose, evaluate, inspect_mask, locally_acceptable
from .milestone4_ops import _decode_png_to_rgba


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


def isolate(backend, source, info, layer, output):
    steps = [('layer.select', {'layer': layer['id']})]
    for node in info['layers']:
        visible = node['id'] == layer['id']
        if visible != node['visible']:
            steps.append(('layer.setProps', {'layer': node['id'], 'visible': visible}))
    if layer.get('hasMask'):
        steps.append(('layer.layerMask.delete', {'layer': layer['id']}))
    steps.append(SRGB)
    backend.editor.edit(source, steps, output, options=['--metadata', 'none'])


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
                cmd = [str(runtime), '-I', str(Path(__file__).with_name('matte_isnet.py')),
                       str(weights), str(original), str(path)]
                scope = write_scope.get()
                if scope and scope.control:
                    scope.control.infer(cmd)
                else:
                    subprocess.run(cmd, timeout=90, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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
    # 有其他可见层时合成图的 alpha 不等于该层蒙版，只核实独立层与蒙版。
    if any(n['visible'] and n['id'] != layer['id'] for n in info['layers']):
        return None
    actual = backend.render_preview_png(doc, max_side=384)
    w, h, rendered = _decode_png_to_rgba(base64.b64decode(actual['png_base64']))
    pw, ph, expected = _decode_png_to_rgba(best.preview)
    if (pw, ph) != (w, h):
        raise ValueError('落稿预览与候选尺寸不一致。')
    union = intersection = 0
    for a, b in zip(rendered[3::4], expected[3::4]):
        union += a >= 128 or b >= 128
        intersection += a >= 128 and b >= 128
    iou = intersection / max(1, union)
    if iou < 0.96:
        raise ValueError('实际渲染与所选蒙版不一致，可能发生了偏移。')
    return round(iou, 4)


def run(backend, args, client, endpoint, usage):
    doc, out = args.get('document_path'), args.get('output_path')
    live = backend._should_use_bridge(doc, out)
    before = backend.inspect(doc)
    layer, previous = original_layer(before['layers'], args.get('layer'))
    with tempfile.TemporaryDirectory(prefix='pyixia-matte-') as folder:
        root = Path(folder)
        checkpoint_write()
        source = backend.export_live_canvas_copy() if live else resolve_user_path(doc, must_exist=True)
        if not source:
            raise ValueError('当前画布无法导出分层副本，未改动原稿。请先保存为 .pcraft。')
        try:
            version = source_revision(source)
            original = root / 'original.png'
            with staged_cli():
                isolate(backend, source, before, layer, original)
        finally:
            if live:
                source.unlink(missing_ok=True)
        with staged_cli():
            candidates, failures = candidates_for(backend, root, original, args)
        checkpoint_write()
        votes = None
        if endpoint is not None:
            src = base64.b64decode(backend.render_preview_png(str(original), max_side=384)['png_base64'])
            checkpoint_write()
            scope = write_scope.get()
            try:
                votes = evaluate(client, endpoint, usage, src, candidates,
                                 cancel_event=scope.control if scope else None)
            except ValueError as exc:
                raise MatteRejected(f'无法核实视觉评审，未提交蒙版。{exc}') from exc
            checkpoint_write()
            if scope and scope.cost_limit and scope.cost_limit():
                raise ValueError('视觉评审后已达费用上限，未写入稿件。')
        try:
            best = choose(candidates, votes)
        except MatteRejected as exc:
            if not any(c.method == 'isnet' for c in candidates):
                raise MatteRejected(f'{exc} 可运行 app/安装本地抠图.command 启用独立分割模型。') from exc
            raise
        steps = apply_steps(layer, previous, best.path, args)
        checkpoint_write()
        if live:
            now = backend.inspect(None)
            if canvas_identity(now) != canvas_identity(before) or now.get('revision') != before.get('revision'):
                raise CanvasChanged('分析期间画布发生变化，已放弃候选。')
            result = backend.execute_commands(steps, snapshot_label='主体抠图')
            try:
                after = backend.inspect(None)
                new = read_result(before, after, layer['id'])
                overlap = verify_render(backend, None, after, new, best)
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
                new = read_result(before, info, layer['id'])
                overlap = verify_render(backend, str(staged), info, new, best)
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
        review = {'verified': True, 'render_iou': overlap, 'selected': best.method, 'semantic': votes is not None,
                  'retried_unrefined': any(c.method.endswith('_raw') for c in candidates),
                  'candidates': {c.method: c.metrics for c in candidates}, 'votes': votes, 'failed': failures}
        return {'mode': result['mode'], 'snapshot_id': result.get('snapshot_id'), 'output': result.get('output'),
                'target': args['target'], 'source_layer_id': layer['id'], 'layer_id': new['id'],
                'layer_name': NAME, 'editable_mask_preserved': True, 'matte_review': review,
                'steps_executed': len(steps), 'auto_rasterized': False,
                'decontaminate_applied': steps[-1][0] == 'layer.matting.colorDecontaminate',
                'notes': notes}
