"""配置管理、低价开源模型供应商预设与 Token 成本估算。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import secrets
import sys
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / 'tools'
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from batch_export import state_path  # noqa: E402
from editor import VERSION as ENGINE_VERSION  # noqa: E402


# 每百万 Token 参考单价（人民币元），仅用于面板实时估算提示。
PRICING_CNY_PER_M: dict[str, dict[str, float]] = {
    'deepseek-chat': {'input': 2.0, 'cache_hit': 0.5, 'output': 8.0},
    'deepseek-reasoner': {'input': 4.0, 'cache_hit': 1.0, 'output': 16.0},
    'deepseek-ai/DeepSeek-V3': {'input': 2.0, 'cache_hit': 0.5, 'output': 8.0},
    'deepseek-ai/DeepSeek-R1': {'input': 4.0, 'cache_hit': 1.0, 'output': 16.0},
    'deepseek-v3': {'input': 2.0, 'cache_hit': 0.5, 'output': 8.0},
    'Qwen/Qwen3-VL-30B-A3B-Instruct': {'input': 2.1, 'cache_hit': 2.1, 'output': 7.2},
    'Qwen/Qwen3-VL-32B-Instruct': {'input': 2.5, 'cache_hit': 2.5, 'output': 8.0},
    'Qwen/Qwen2.5-VL-72B-Instruct': {'input': 4.0, 'cache_hit': 4.0, 'output': 4.0},
    'qwen-vl-plus': {'input': 1.5, 'cache_hit': 1.5, 'output': 4.5},
    'qwen2.5-vl-72b-instruct': {'input': 4.0, 'cache_hit': 4.0, 'output': 4.0},
    'glm-4v-flash': {'input': 0.0, 'cache_hit': 0.0, 'output': 0.0},
}


# 硅基流动国内站已下线的旧默认模型自动迁移表（避免老 config.json 触发 Model disabled / 404）
SILICONFLOW_RETIRED_MODEL_MAP: dict[str, str] = {
    'Qwen/Qwen2.5-VL-72B-Instruct': 'Qwen/Qwen3-VL-30B-A3B-Instruct',
    'black-forest-labs/FLUX.1-schnell': 'Kwai-Kolors/Kolors',
}


PROVIDER_PRESETS: dict[str, dict[str, Any]] = {
    'deepseek': {
        'label': 'DeepSeek 官方（主脑极低价 + 硅基流动免费/低价视觉与生图）',
        'planner_base_url': 'https://api.deepseek.com/v1',
        'planner_model': 'deepseek-chat',
        'reasoner_model': 'deepseek-reasoner',
        'vision_base_url': 'https://api.siliconflow.cn/v1',
        'vision_model': 'Qwen/Qwen3-VL-30B-A3B-Instruct',
        'image_base_url': 'https://api.siliconflow.cn/v1',
        'image_model': 'Kwai-Kolors/Kolors',
    },
    'siliconflow': {
        'label': '硅基流动 SiliconFlow（单 Key 同时调用 DeepSeek + Qwen3-VL + Kolors/Qwen-Image）',
        'planner_base_url': 'https://api.siliconflow.cn/v1',
        'planner_model': 'deepseek-ai/DeepSeek-V3',
        'reasoner_model': 'deepseek-ai/DeepSeek-R1',
        'vision_base_url': 'https://api.siliconflow.cn/v1',
        'vision_model': 'Qwen/Qwen3-VL-30B-A3B-Instruct',
        'image_base_url': 'https://api.siliconflow.cn/v1',
        'image_model': 'Kwai-Kolors/Kolors',
    },
    'dashscope': {
        'label': '阿里云百炼 DashScope（DeepSeek-V3 + Qwen-VL-Plus）',
        'planner_base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
        'planner_model': 'deepseek-v3',
        'reasoner_model': 'deepseek-r1',
        'vision_base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
        'vision_model': 'qwen-vl-plus',
        'image_base_url': '',
        'image_model': '',
    },
    'openrouter': {
        'label': 'OpenRouter（全球聚合）',
        'planner_base_url': 'https://openrouter.ai/api/v1',
        'planner_model': 'deepseek/deepseek-chat-v3-0324',
        'reasoner_model': 'deepseek/deepseek-r1',
        'vision_base_url': 'https://openrouter.ai/api/v1',
        'vision_model': 'qwen/qwen3-vl-30b-a3b-instruct',
        'image_base_url': '',
        'image_model': '',
    },
    'ollama': {
        'label': '本机 Ollama（零 API 费用离线运行）',
        'planner_base_url': 'http://127.0.0.1:11434/v1',
        'planner_model': 'qwen2.5:14b',
        'reasoner_model': 'deepseek-r1:14b',
        'vision_base_url': 'http://127.0.0.1:11434/v1',
        'vision_model': 'qwen2.5vl:7b',
        'image_base_url': '',
        'image_model': '',
    },
}


@dataclass
class ModelEndpoint:
    base_url: str = ''
    api_key: str = ''
    model: str = ''
    timeout_sec: int = 90

    def is_configured(self) -> bool:
        if not self.base_url or not self.model:
            return False
        if self.base_url.startswith(('http://127.0.0.1', 'http://localhost')):
            return True
        return bool(self.api_key)

    def public_dict(self) -> dict[str, Any]:
        masked = ''
        if self.api_key:
            masked = self.api_key[:4] + '…' + self.api_key[-4:] if len(self.api_key) > 10 else '****'
        return {
            'base_url': self.base_url,
            'model': self.model,
            'has_api_key': bool(self.api_key),
            'api_key_preview': masked,
            'timeout_sec': self.timeout_sec,
        }


@dataclass
class AgentConfig:
    provider_preset: str = 'deepseek'
    planner_mode: str = 'fast'  # 'fast' (deepseek-chat) or 'deep' (deepseek-reasoner)
    planner: ModelEndpoint = field(default_factory=lambda: ModelEndpoint(
        base_url='https://api.deepseek.com/v1',
        api_key='',
        model='deepseek-chat',
    ))
    vision: ModelEndpoint = field(default_factory=lambda: ModelEndpoint(
        base_url='https://api.siliconflow.cn/v1',
        api_key='',
        model='Qwen/Qwen3-VL-30B-A3B-Instruct',
        timeout_sec=45,
    ))
    image_gen: ModelEndpoint = field(default_factory=lambda: ModelEndpoint(
        base_url='https://api.siliconflow.cn/v1',
        api_key='',
        model='Kwai-Kolors/Kolors',
    ))
    daemon_host: str = '127.0.0.1'
    daemon_port: int = 18421
    daemon_token: str = ''
    max_steps_per_turn: int = 30
    max_tool_calls_per_turn: int = 40
    max_writes_per_turn: int = 12
    max_turn_cost_cny: float = 0.80
    preview_max_side: int = 1024
    require_approval_for_destructive: bool = True
    allow_external_mcp: bool = True
    compact_tool_schemas: bool = True
    ssl_verify: bool = True
    ca_bundle: str = ''
    workspace_roots: list[str] = field(default_factory=list)

    def to_storage_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            'provider_preset': self.provider_preset,
            'planner_mode': self.planner_mode,
            'planner': self.planner.public_dict(),
            'vision': self.vision.public_dict(),
            'image_gen': self.image_gen.public_dict(),
            'daemon_host': self.daemon_host,
            'daemon_port': self.daemon_port,
            'max_steps_per_turn': self.max_steps_per_turn,
            'max_tool_calls_per_turn': self.max_tool_calls_per_turn,
            'max_writes_per_turn': self.max_writes_per_turn,
            'max_turn_cost_cny': self.max_turn_cost_cny,
            'preview_max_side': self.preview_max_side,
            'require_approval_for_destructive': self.require_approval_for_destructive,
            'allow_external_mcp': self.allow_external_mcp,
            'compact_tool_schemas': self.compact_tool_schemas,
            'ssl_verify': self.ssl_verify,
            'ca_bundle': self.ca_bundle,
            'workspace_roots': self.workspace_roots,
            'presets': {k: v['label'] for k, v in PROVIDER_PRESETS.items()},
        }


def real_user_home() -> Path:
    """获取操作系统真实用户主目录（即使在 IDE/代理壳里 $HOME 被重定向到子目录也能找到真实 Desktop 与 Library）。"""
    try:
        import pwd  # POSIX only
        pw_dir = pwd.getpwuid(os.getuid()).pw_dir
        if pw_dir:
            return Path(pw_dir)
    except Exception:
        pass
    return Path.home()


def candidate_state_dirs() -> list[Path]:
    dirs: list[Path] = [state_path()]
    real_home = real_user_home()
    if sys.platform == 'darwin':
        real_state = real_home / 'Library' / 'Application Support' / 'Layerlight Workbench'
    else:
        real_state = real_home / '.local' / 'share' / 'layerlight-workbench'
    if real_state not in dirs:
        dirs.append(real_state)
    return dirs


def resolve_user_path(raw: str | Path, *, must_exist: bool = True) -> Path:
    """智能解析用户输入的路径，兼容被重定向的 $HOME（`~/`）与仓库相对路径。"""
    text = str(raw).strip()
    candidates: list[Path] = []

    if text == '~' or text.startswith('~/'):
        rel = text[2:] if text.startswith('~/') else ''
        # 优先真实系统主目录（如 /Users/<user>/Desktop），再回退当前 $HOME
        real_p = real_user_home() / rel if rel else real_user_home()
        env_p = Path(text).expanduser()
        candidates.append(real_p)
        if env_p != real_p:
            candidates.append(env_p)
    else:
        p = Path(text).expanduser()
        candidates.append(p)
        if not p.is_absolute():
            repo_p = REPO_ROOT / p
            if repo_p != p:
                candidates.append(repo_p)

    for cand in candidates:
        try:
            if cand.exists():
                return cand.resolve(strict=True)
        except OSError:
            continue

    if not must_exist:
        return candidates[0].resolve()

    tried = '、'.join(str(c) for c in candidates)
    raise FileNotFoundError(f'找不到文件：{text}（已检查：{tried}）。请确认文件存在或直接粘贴完整绝对路径，不要反复猜测路径。')


def agent_home() -> Path:
    return state_path() / 'Agent'


def sessions_dir() -> Path:
    override = os.environ.get('PYIXIA_SESSIONS_DIR')
    if override:
        return Path(override).expanduser()
    return agent_home() / 'sessions'


def daemon_log_path() -> Path:
    override = os.environ.get('PYIXIA_DAEMON_LOG')
    if override:
        return Path(override).expanduser()
    return agent_home() / 'daemon.log'


def config_path() -> Path:
    override = os.environ.get('PYIXIA_AGENT_CONFIG')
    if override:
        return Path(override).expanduser()
    return agent_home() / 'config.json'


def control_info_path() -> Path:
    override = os.environ.get('PYIXIA_CONTROL_INFO')
    if override:
        return Path(override).expanduser()
    return state_path() / 'control.json'


def find_photocraft_cli() -> Path | None:
    """按优先级查找固定版本的 photocraft-cli（兼容 macOS、Linux 与 $HOME 被重定向的终端）。"""
    env_cli = os.environ.get('LAYERLIGHT_CLI')
    if env_cli:
        candidate = resolve_user_path(env_cli, must_exist=False)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    candidates: list[Path] = [
        Path('/Applications/P一下.app/Contents/MacOS/photocraft-cli'),
        Path('/Applications/PhotoCraft.app/Contents/MacOS/photocraft-cli'),
    ]
    for st in candidate_state_dirs():
        runtimes = st / 'runtimes' / ENGINE_VERSION
        candidates.extend([
            runtimes / 'PhotoCraft.app' / 'Contents' / 'MacOS' / 'photocraft-cli',
            st / 'Editor Preview' / 'P一下.app' / 'Contents' / 'MacOS' / 'photocraft-cli',
            runtimes / f'photocraft-{ENGINE_VERSION}-linux-x86_64' / 'bin' / 'photocraft-cli',
            runtimes / f'photocraft-{ENGINE_VERSION}-linux-aarch64' / 'bin' / 'photocraft-cli',
            runtimes / 'bin' / 'photocraft-cli',
        ])

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    return None


def estimate_cost_cny(model: str, prompt_tokens: int, cache_hit_tokens: int, completion_tokens: int) -> float:
    rates = PRICING_CNY_PER_M.get(model)
    if not rates:
        rates = {'input': 2.0, 'cache_hit': 0.5, 'output': 8.0}
    uncached = max(0, prompt_tokens - cache_hit_tokens)
    cost = (
        uncached * rates['input']
        + cache_hit_tokens * rates['cache_hit']
        + completion_tokens * rates['output']
    ) / 1_000_000.0
    return round(cost, 6)


def _endpoint_from_dict(raw: dict[str, Any], default: ModelEndpoint) -> ModelEndpoint:
    return ModelEndpoint(
        base_url=str(raw.get('base_url', default.base_url)).strip().rstrip('/'),
        api_key=str(raw.get('api_key', default.api_key)).strip(),
        model=str(raw.get('model', default.model)).strip(),
        timeout_sec=int(raw.get('timeout_sec', default.timeout_sec)),
    )


def apply_preset(cfg: AgentConfig, preset_id: str) -> AgentConfig:
    preset = PROVIDER_PRESETS.get(preset_id)
    if not preset:
        raise ValueError(f'未知的模型供应商预设：{preset_id}')
    cfg.provider_preset = preset_id
    cfg.planner.base_url = preset['planner_base_url']
    cfg.planner.model = preset['reasoner_model'] if cfg.planner_mode == 'deep' else preset['planner_model']
    cfg.vision.base_url = preset['vision_base_url']
    cfg.vision.model = preset['vision_model']
    cfg.image_gen.base_url = preset['image_base_url']
    cfg.image_gen.model = preset['image_model']
    return cfg


def apply_planner_mode(cfg: AgentConfig, mode: str) -> AgentConfig:
    clean = 'deep' if str(mode).strip().lower() in ('deep', 'reasoner', 'think') else 'fast'
    cfg.planner_mode = clean
    preset = PROVIDER_PRESETS.get(cfg.provider_preset)
    if preset:
        target_model = preset['reasoner_model'] if clean == 'deep' else preset['planner_model']
        if target_model:
            cfg.planner.model = target_model
    return cfg


def load_config(path: Path | None = None) -> AgentConfig:
    target = path or config_path()
    cfg = AgentConfig()
    if target.is_file():
        raw = json.loads(target.read_text(encoding='utf-8'))
        if isinstance(raw, dict):
            cfg.provider_preset = str(raw.get('provider_preset', cfg.provider_preset))
            cfg.planner_mode = 'deep' if str(raw.get('planner_mode', cfg.planner_mode)) == 'deep' else 'fast'
            if isinstance(raw.get('planner'), dict):
                cfg.planner = _endpoint_from_dict(raw['planner'], cfg.planner)
            if isinstance(raw.get('vision'), dict):
                cfg.vision = _endpoint_from_dict(raw['vision'], cfg.vision)
            if isinstance(raw.get('image_gen'), dict):
                cfg.image_gen = _endpoint_from_dict(raw['image_gen'], cfg.image_gen)
            cfg.daemon_host = str(raw.get('daemon_host', cfg.daemon_host))
            cfg.daemon_port = int(raw.get('daemon_port', cfg.daemon_port))
            cfg.daemon_token = str(raw.get('daemon_token', cfg.daemon_token))
            raw_steps = int(raw.get('max_steps_per_turn', cfg.max_steps_per_turn))
            if raw_steps == 12:
                raw_steps = 30
            cfg.max_steps_per_turn = max(1, min(60, raw_steps))
            for key in ('max_tool_calls_per_turn', 'max_writes_per_turn'):
                if key in raw:
                    setattr(cfg, key, max(1, min(256, int(raw[key]))))
            if 'max_turn_cost_cny' in raw:
                cfg.max_turn_cost_cny = max(0.05, min(20.0, float(raw.get('max_turn_cost_cny', cfg.max_turn_cost_cny))))
            cfg.preview_max_side = max(256, min(2048, int(raw.get('preview_max_side', cfg.preview_max_side))))
            cfg.require_approval_for_destructive = bool(
                raw.get('require_approval_for_destructive', cfg.require_approval_for_destructive)
            )
            cfg.allow_external_mcp = bool(raw.get('allow_external_mcp', cfg.allow_external_mcp))
            cfg.compact_tool_schemas = bool(raw.get('compact_tool_schemas', cfg.compact_tool_schemas))
            cfg.ssl_verify = bool(raw.get('ssl_verify', cfg.ssl_verify))
            if isinstance(raw.get('ca_bundle'), str):
                cfg.ca_bundle = raw['ca_bundle'].strip()
            roots = raw.get('workspace_roots', [])
            if isinstance(roots, list):
                cfg.workspace_roots = [str(item) for item in roots if isinstance(item, str)]

    # 环境变量覆盖（方便 CI、终端或用户用系统环境变量注入 Key）
    if os.environ.get('PYIXIA_SSL_VERIFY') is not None:
        raw_verify = os.environ['PYIXIA_SSL_VERIFY'].strip().lower()
        if raw_verify in ('0', 'false', 'no', 'off'):
            cfg.ssl_verify = False
        elif raw_verify in ('1', 'true', 'yes', 'on'):
            cfg.ssl_verify = True
    ca_env = (
        os.environ.get('PYIXIA_CA_BUNDLE')
        or os.environ.get('SSL_CERT_FILE')
        or os.environ.get('REQUESTS_CA_BUNDLE')
    )
    if ca_env and not cfg.ca_bundle:
        cfg.ca_bundle = ca_env.strip()
    if os.environ.get('PYIXIA_PLANNER_BASE_URL'):
        cfg.planner.base_url = os.environ['PYIXIA_PLANNER_BASE_URL'].strip().rstrip('/')
    if os.environ.get('PYIXIA_PLANNER_MODEL'):
        cfg.planner.model = os.environ['PYIXIA_PLANNER_MODEL'].strip()
    if os.environ.get('PYIXIA_PLANNER_API_KEY') or os.environ.get('DEEPSEEK_API_KEY'):
        cfg.planner.api_key = (
            os.environ.get('PYIXIA_PLANNER_API_KEY') or os.environ.get('DEEPSEEK_API_KEY') or ''
        ).strip()

    if os.environ.get('PYIXIA_VISION_BASE_URL'):
        cfg.vision.base_url = os.environ['PYIXIA_VISION_BASE_URL'].strip().rstrip('/')
    if os.environ.get('PYIXIA_VISION_MODEL'):
        cfg.vision.model = os.environ['PYIXIA_VISION_MODEL'].strip()
    if os.environ.get('PYIXIA_VISION_API_KEY') or os.environ.get('SILICONFLOW_API_KEY') or os.environ.get('DASHSCOPE_API_KEY'):
        cfg.vision.api_key = (
            os.environ.get('PYIXIA_VISION_API_KEY')
            or os.environ.get('SILICONFLOW_API_KEY')
            or os.environ.get('DASHSCOPE_API_KEY')
            or ''
        ).strip()

    if os.environ.get('PYIXIA_IMAGE_BASE_URL'):
        cfg.image_gen.base_url = os.environ['PYIXIA_IMAGE_BASE_URL'].strip().rstrip('/')
    if os.environ.get('PYIXIA_IMAGE_MODEL'):
        cfg.image_gen.model = os.environ['PYIXIA_IMAGE_MODEL'].strip()
    if os.environ.get('PYIXIA_IMAGE_API_KEY') or os.environ.get('SILICONFLOW_API_KEY'):
        cfg.image_gen.api_key = (
            os.environ.get('PYIXIA_IMAGE_API_KEY') or os.environ.get('SILICONFLOW_API_KEY') or ''
        ).strip()

    migrate_retired_models(cfg)
    share_same_provider_keys(cfg)

    if not cfg.daemon_token:
        cfg.daemon_token = secrets.token_hex(32)
    return cfg


def migrate_retired_models(cfg: AgentConfig) -> None:
    """将硅基流动国内站已下线的旧默认模型自动平滑升级为可用模型。"""
    for ep in (cfg.vision, cfg.image_gen):
        if 'siliconflow' in ep.base_url.lower() and ep.model in SILICONFLOW_RETIRED_MODEL_MAP:
            ep.model = SILICONFLOW_RETIRED_MODEL_MAP[ep.model]


def share_same_provider_keys(cfg: AgentConfig) -> None:
    """任意两个端点指向同一供应商 Base URL 且一方留空 Key 时自动复用。"""
    endpoints = (cfg.planner, cfg.vision, cfg.image_gen)
    by_url: dict[str, str] = {}
    for ep in endpoints:
        url = ep.base_url.strip().rstrip('/').lower()
        if url and ep.api_key.strip() and url not in by_url:
            by_url[url] = ep.api_key.strip()
    for ep in endpoints:
        url = ep.base_url.strip().rstrip('/').lower()
        if url and not ep.api_key.strip() and url in by_url:
            ep.api_key = by_url[url]


def save_config(cfg: AgentConfig, path: Path | None = None) -> Path:
    target = path or config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cfg.daemon_token:
        cfg.daemon_token = secrets.token_hex(32)
    payload = json.dumps(cfg.to_storage_dict(), ensure_ascii=False, indent=2) + '\n'
    temp = target.with_suffix('.tmp')
    fd = os.open(str(temp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, payload.encode('utf-8'))
    finally:
        os.close(fd)
    temp.replace(target)
    return target
