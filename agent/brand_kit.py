"""P一下 品牌视觉规范与设计记忆管理（Agent/brand_kit.json）。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .config import agent_home


def brand_kit_path() -> Path:
    override = os.environ.get('PYIXIA_BRAND_KIT')
    if override:
        return Path(override).expanduser()
    return agent_home() / 'brand_kit.json'


def _default_store() -> dict[str, Any]:
    return {
        'version': 1,
        'active_profile': None,
        'profiles': {},
    }


def load_brand_store(path: Path | None = None) -> dict[str, Any]:
    target = path or brand_kit_path()
    if not target.is_file():
        return _default_store()
    try:
        raw = json.loads(target.read_text(encoding='utf-8'))
        if isinstance(raw, dict) and isinstance(raw.get('profiles'), dict):
            return {
                'version': 1,
                'active_profile': raw.get('active_profile'),
                'profiles': raw['profiles'],
            }
    except Exception:
        pass
    return _default_store()


def save_brand_store(store: dict[str, Any], path: Path | None = None) -> Path:
    target = path or brand_kit_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(store, ensure_ascii=False, indent=2) + '\n'
    temp = target.with_suffix('.tmp')
    temp.write_text(payload, encoding='utf-8')
    temp.replace(target)
    return target


def upsert_profile(
    name: str,
    *,
    primary_font: str | None = None,
    secondary_font: str | None = None,
    colors: list[str] | None = None,
    tone: str | None = None,
    export_sizes: list[str] | None = None,
    rules: list[str] | None = None,
    activate: bool = True,
    path: Path | None = None,
) -> dict[str, Any]:
    clean = name.strip()
    if not clean:
        raise ValueError('品牌规范名称不能为空。')
    store = load_brand_store(path)
    existing = dict(store['profiles'].get(clean) or {})
    if primary_font is not None:
        existing['primary_font'] = primary_font.strip()
    if secondary_font is not None:
        existing['secondary_font'] = secondary_font.strip()
    if colors is not None:
        existing['colors'] = [str(c).strip() for c in colors if str(c).strip()]
    if tone is not None:
        existing['tone'] = tone.strip()
    if export_sizes is not None:
        existing['export_sizes'] = [str(s).strip() for s in export_sizes if str(s).strip()]
    if rules is not None:
        existing['rules'] = [str(r).strip() for r in rules if str(r).strip()]
    store['profiles'][clean] = existing
    if activate or not store.get('active_profile'):
        store['active_profile'] = clean
    save_brand_store(store, path)
    return {'active_profile': store['active_profile'], 'profile': existing}


def set_active_profile(name: str | None, path: Path | None = None) -> dict[str, Any]:
    store = load_brand_store(path)
    if name is None or not name.strip():
        store['active_profile'] = None
    else:
        clean = name.strip()
        if clean not in store['profiles']:
            raise ValueError(f'未找到品牌规范「{clean}」。已有：{list(store["profiles"])}')
        store['active_profile'] = clean
    save_brand_store(store, path)
    return {'active_profile': store['active_profile']}


def delete_profile(name: str, path: Path | None = None) -> dict[str, Any]:
    store = load_brand_store(path)
    clean = name.strip()
    if clean not in store['profiles']:
        raise ValueError(f'未找到品牌规范「{clean}」。')
    del store['profiles'][clean]
    if store.get('active_profile') == clean:
        store['active_profile'] = next(iter(store['profiles']), None)
    save_brand_store(store, path)
    return {'deleted': clean, 'active_profile': store['active_profile']}


def active_brand_summary(path: Path | None = None) -> str:
    store = load_brand_store(path)
    active = store.get('active_profile')
    if not active or active not in store['profiles']:
        return ''
    p = store['profiles'][active]
    parts = [f'品牌={active}']
    if p.get('primary_font'):
        parts.append(f'主字体={p["primary_font"]}')
    if p.get('secondary_font'):
        parts.append(f'辅字体={p["secondary_font"]}')
    if p.get('colors'):
        parts.append(f'色板={",".join(p["colors"])}')
    if p.get('tone'):
        parts.append(f'调性={p["tone"]}')
    if p.get('export_sizes'):
        parts.append(f'交付尺寸={",".join(p["export_sizes"])}')
    if p.get('rules'):
        parts.append(f'规范={"; ".join(p["rules"])}')
    return '；'.join(parts)
