"""在图层树中保留父组与画板信息，供读稿和写操作共同使用。"""
from __future__ import annotations

from typing import Any, Iterator

Layer = dict[str, Any]
Parents = tuple[Layer, ...]


def walk_layers(layers: list[Layer], parents: Parents = ()) -> Iterator[tuple[Layer, Parents]]:
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        yield layer, parents
        children = layer.get('children')
        if children:
            yield from walk_layers(children, parents + (layer,))


def layer_path(parents: Parents) -> str:
    return ' / '.join(str(item.get('name') or f"#{item.get('id')}") for item in parents)


def find_layer(layers: list[Layer], ref: Any) -> tuple[Layer | None, Parents]:
    """整数只按 ID 匹配。遇到同名项，返回可供下一次调用使用的定位信息。"""
    if ref is None:
        return None, ()
    if type(ref) is int:
        return next((row for row in walk_layers(layers) if row[0].get('id') == ref), (None, ()))
    if not isinstance(ref, str) or not ref:
        raise ValueError('图层引用必须是整数 ID 或非空名称。')
    matches = [(node, parents) for node, parents in walk_layers(layers) if node.get('name') == ref]
    if len(matches) > 1:
        candidates = '、'.join(
            f"{layer_path(parents) or '根目录'} → #{node.get('id')}" for node, parents in matches[:8]
        )
        raise ValueError(f'图层「{ref}」有 {len(matches)} 个同名项：{candidates}。请按目标画板选择整数 ID。')
    if not matches and ref.startswith('#') and ref[1:].isdigit():
        return find_layer(layers, int(ref[1:]))
    return matches[0] if matches else (None, ())
