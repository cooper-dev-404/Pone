"""零外部依赖的 OpenAI 兼容多模型客户端（DeepSeek 主脑 + 低价开源 VLM + 可选生图）。"""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import ssl
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from .config import AgentConfig, ModelEndpoint, estimate_cost_cny
from .turn_control import current_control


class ModelAPIError(RuntimeError):
    """上游模型 API 调用异常。"""


_PEM_BLOCK_RE = re.compile(
    r'-----BEGIN CERTIFICATE-----[\s\S]+?-----END CERTIFICATE-----',
    re.ASCII,
)
_SSL_CONTEXT_CACHE: dict[tuple[bool, str], ssl.SSLContext] = {}


def _load_pem_blocks_safely(ctx: ssl.SSLContext, pem_text: str) -> int:
    """将 PEM 证书块载入 SSLContext；若整批载入遇个别异常证书则逐张回退。"""
    blocks = list(dict.fromkeys(_PEM_BLOCK_RE.findall(pem_text)))
    if not blocks:
        return 0
    combined = '\n'.join(blocks) + '\n'
    try:
        ctx.load_verify_locations(cadata=combined)
        return len(blocks)
    except ssl.SSLError:
        loaded = 0
        for block in blocks:
            try:
                ctx.load_verify_locations(cadata=block + '\n')
                loaded += 1
            except ssl.SSLError:
                continue
        return loaded


def _load_macos_keychain_certs(ctx: ssl.SSLContext) -> int:
    """在 macOS 上自动导入系统根证书与用户钥匙串中的受信任证书（兼容代理/VPN/企业根证书）。"""
    if sys.platform != 'darwin':
        return 0
    security_bin = '/usr/bin/security'
    if not Path(security_bin).is_file():
        return 0
    commands = [
        [security_bin, 'find-certificate', '-a', '-p', '/System/Library/Keychains/SystemRootCertificates.keychain'],
        [security_bin, 'find-certificate', '-a', '-p', '/Library/Keychains/System.keychain'],
        [security_bin, 'find-certificate', '-a', '-p'],
    ]
    pem_parts: list[str] = []
    for cmd in commands:
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
            if proc.returncode == 0 and proc.stdout:
                pem_parts.append(proc.stdout)
        except Exception:
            continue
    if not pem_parts:
        return 0
    return _load_pem_blocks_safely(ctx, '\n'.join(pem_parts))


def _build_ssl_context(verify: bool = True, ca_bundle: str = '') -> ssl.SSLContext:
    """构造带缓存的 SSLContext：默认信任系统/certifi/macOS 钥匙串根证书。"""
    key = (bool(verify), str(ca_bundle or '').strip())
    cached = _SSL_CONTEXT_CACHE.get(key)
    if cached is not None:
        return cached

    if not verify:
        ctx = ssl._create_unverified_context()
        _SSL_CONTEXT_CACHE[key] = ctx
        return ctx

    ca_path = str(ca_bundle or '').strip()
    if ca_path and Path(ca_path).expanduser().is_file():
        ctx = ssl.create_default_context(cafile=str(Path(ca_path).expanduser()))
    else:
        ctx = ssl.create_default_context()

    # 若环境装有 certifi（例如 Anaconda / Homebrew Python），补充载入其 CA 集合
    try:
        import certifi  # type: ignore[import-not-found]
        certifi_path = certifi.where()
        if certifi_path and Path(certifi_path).is_file():
            ctx.load_verify_locations(cafile=certifi_path)
    except Exception:
        pass

    # macOS 钥匙串（含代理/VPN/企业自签名根证书）
    _load_macos_keychain_certs(ctx)

    _SSL_CONTEXT_CACHE[key] = ctx
    return ctx


def _is_ssl_cert_error(err: BaseException) -> bool:
    if isinstance(err, ssl.SSLCertVerificationError):
        return True
    reason = getattr(err, 'reason', None)
    return isinstance(reason, ssl.SSLCertVerificationError)


def _format_network_error(prefix: str, err: BaseException) -> str:
    if _is_ssl_cert_error(err):
        return (
            f'{prefix}（HTTPS 证书校验失败，常见于本机代理/VPN 的自签名根证书未被 Python 信任）：{err}。'
            '请将代理根证书在 macOS「钥匙串访问」中设为「始终信任」，'
            '或在 Agent/config.json 中填写 "ca_bundle"（代理根证书 .pem 路径），'
            '或临时设置 "ssl_verify": false 后重启 P一下。'
        )
    return f'{prefix}：{err}'


@dataclass
class UsageStats:
    prompt_tokens: int = 0
    cache_hit_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_cny: float = 0.0
    calls: int = 0
    missing_usage_calls: int = 0

    def add(self, model: str, usage: dict[str, Any] | None) -> None:
        self.calls += 1
        if not usage:
            self.missing_usage_calls += 1
            return
        pt = int(usage.get('prompt_tokens') or 0)
        ct = int(usage.get('completion_tokens') or 0)
        # 兼容 DeepSeek (`prompt_cache_hit_tokens`) 与 OpenAI (`prompt_tokens_details.cached_tokens`)
        cache_hit = int(
            usage.get('prompt_cache_hit_tokens')
            or (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
            or 0
        )
        self.prompt_tokens += pt
        self.cache_hit_tokens += cache_hit
        self.completion_tokens += ct
        self.estimated_cost_cny = round(
            self.estimated_cost_cny + estimate_cost_cny(model, pt, cache_hit, ct), 6
        )

    def to_dict(self) -> dict[str, Any]:
        hit_rate = round(self.cache_hit_tokens / self.prompt_tokens, 3) if self.prompt_tokens else 0.0
        return {
            'prompt_tokens': self.prompt_tokens,
            'cache_hit_tokens': self.cache_hit_tokens,
            'cache_hit_rate': hit_rate,
            'completion_tokens': self.completion_tokens,
            'estimated_cost_cny': self.estimated_cost_cny,
            'calls': self.calls,
            'missing_usage_calls': self.missing_usage_calls,
        }


@dataclass
class ChatTurnResult:
    content: str = ''
    reasoning_content: str = ''
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ''
    usage: dict[str, Any] = field(default_factory=dict)
    model: str = ''


def _cancelled(event: Any | None) -> bool:
    if event is None:
        return False
    checkpoint = getattr(event, 'checkpoint', None)
    return not checkpoint() if checkpoint else event.is_set()


def _http_post_json(
    url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: int,
    stream: bool = False,
    ssl_context: ssl.SSLContext | None = None,
    cancel_event: Any | None = None,
) -> Any:
    headers = {
        'Content-Type': 'application/json',
        'Accept': 'text/event-stream' if stream else 'application/json',
        'User-Agent': 'Pyixia-Agent/0.1',
    }
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers=headers, method='POST')

    last_error: Exception | None = None
    for attempt in range(3):
        if attempt:
            delay = 0.8 * attempt
            if cancel_event is None:
                time.sleep(delay)
            else:
                cancel_event.wait(delay)
        if _cancelled(cancel_event):
            raise InterruptedError('已停止模型请求。')
        try:
            resp = urllib.request.urlopen(req, timeout=timeout, context=ssl_context)
            if stream:
                return resp
            body = resp.read().decode('utf-8')
            resp.close()
            return json.loads(body)
        except urllib.error.HTTPError as err:
            raw = err.read().decode('utf-8', errors='replace')
            model_name = payload.get('model') if isinstance(payload, dict) else ''
            ctx = f' ({url}, model={model_name})' if model_name else f' ({url})'
            last_error = ModelAPIError(f'HTTP {err.code}{ctx}: {raw[:500]}')
            if err.code in (429, 500, 502, 503, 504) and attempt < 2:
                continue
            raise last_error from err
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            last_error = ModelAPIError(_format_network_error('模型网络请求失败', err))
            if _is_ssl_cert_error(err):
                raise last_error from err
            if attempt < 2:
                continue
            raise last_error from err
    raise last_error or ModelAPIError('未知的模型请求失败。')


class OpenAICompatClient:
    """支持 DeepSeek（含 Prefix Cache、Tool Calling、Reasoning）、低价开源 VLM 与生图 API。"""

    def __init__(self, config: AgentConfig):
        self.config = config

    def _ssl_context(self) -> ssl.SSLContext:
        return _build_ssl_context(
            verify=getattr(self.config, 'ssl_verify', True),
            ca_bundle=getattr(self.config, 'ca_bundle', ''),
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        endpoint: ModelEndpoint | None = None,
        temperature: float = 0.2,
        on_delta: Callable[[str, str], None] | None = None,
        cancel_event: Any | None = None,
    ) -> ChatTurnResult:
        ep = endpoint or self.config.planner
        if not ep.is_configured():
            raise ModelAPIError(
                '尚未配置主模型 API Key。请在设置中填写 DeepSeek（或硅基流动/百炼等 OpenAI 兼容）API Key，'
                '或通过环境变量 DEEPSEEK_API_KEY 传入。'
            )

        url = f'{ep.base_url}/chat/completions'
        payload: dict[str, Any] = {
            'model': ep.model,
            'messages': messages,
        }
        # deepseek-reasoner 对 temperature 有约束，仅在普通模型传 temperature
        if 'reasoner' not in ep.model.lower() and 'r1' not in ep.model.lower():
            payload['temperature'] = temperature
        if tools:
            payload['tools'] = tools
            payload['tool_choice'] = 'auto'

        ssl_ctx = self._ssl_context()
        if on_delta is None:
            raw = _http_post_json(url, ep.api_key, payload, ep.timeout_sec, stream=False, ssl_context=ssl_ctx, cancel_event=cancel_event)
            return self._parse_non_stream(raw, ep.model)

        payload['stream'] = True
        payload['stream_options'] = {'include_usage': True}
        resp = _http_post_json(url, ep.api_key, payload, ep.timeout_sec, stream=True, ssl_context=ssl_ctx, cancel_event=cancel_event)
        try:
            return self._parse_stream(resp, ep.model, on_delta, cancel_event=cancel_event)
        finally:
            resp.close()

    def _parse_non_stream(self, raw: dict[str, Any], model: str) -> ChatTurnResult:
        choices = raw.get('choices') or []
        if not choices:
            raise ModelAPIError(f'模型未返回有效选项：{json.dumps(raw, ensure_ascii=False)[:300]}')
        choice = choices[0]
        msg = choice.get('message') or {}
        return ChatTurnResult(
            content=str(msg.get('content') or ''),
            reasoning_content=str(msg.get('reasoning_content') or ''),
            tool_calls=list(msg.get('tool_calls') or []),
            finish_reason=str(choice.get('finish_reason') or ''),
            usage=dict(raw.get('usage') or {}),
            model=str(raw.get('model') or model),
        )

    def _parse_stream(
        self,
        resp: Any,
        model: str,
        on_delta: Callable[[str, str], None],
        cancel_event: Any | None = None,
    ) -> ChatTurnResult:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_acc: dict[int, dict[str, Any]] = {}
        finish_reason = ''
        usage: dict[str, Any] = {}
        resolved_model = model
        saw_done = damaged = False

        for raw_line in resp:
            if _cancelled(cancel_event):
                finish_reason = 'cancelled'
                break
            line = raw_line.decode('utf-8', errors='replace').strip()
            if not line or not line.startswith('data:'):
                continue
            body = line[5:].strip()
            if body == '[DONE]':
                saw_done = True
                break
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                damaged = True
                continue
            if not isinstance(chunk, dict) or chunk.get('error'):
                damaged = True
                continue
            if chunk.get('model'):
                resolved_model = str(chunk['model'])
            if chunk.get('usage'):
                usage = dict(chunk['usage'])
            choices = chunk.get('choices') or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get('finish_reason'):
                finish_reason = str(choice['finish_reason'])
            delta = choice.get('delta') or {}
            if delta.get('reasoning_content'):
                piece = str(delta['reasoning_content'])
                reasoning_parts.append(piece)
                on_delta('reasoning', piece)
            if delta.get('content'):
                piece = str(delta['content'])
                content_parts.append(piece)
                on_delta('content', piece)
            for tc in delta.get('tool_calls') or []:
                if not isinstance(tc, dict) or not isinstance(tc.get('function', {}), dict):
                    damaged = True
                    continue
                try:
                    idx = int(tc.get('index', 0))
                except (TypeError, ValueError):
                    damaged = True
                    continue
                slot = tool_acc.setdefault(idx, {
                    'id': '',
                    'type': 'function',
                    'function': {'name': '', 'arguments': ''},
                })
                if tc.get('id'):
                    slot['id'] = str(tc['id'])
                fn = tc.get('function') or {}
                if fn.get('name'):
                    slot['function']['name'] += str(fn['name'])
                if fn.get('arguments'):
                    slot['function']['arguments'] += str(fn['arguments'])

        # 流中断时部分参数也可能碰巧是合法 JSON，不能据此执行编辑。
        if finish_reason != 'cancelled' and (damaged or not (finish_reason or saw_done)):
            finish_reason = 'incomplete'
        tool_calls = [tool_acc[k] for k in sorted(tool_acc)]
        return ChatTurnResult(
            content=''.join(content_parts),
            reasoning_content=''.join(reasoning_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            model=resolved_model,
        )

    def vision_inspect(
        self,
        png_base64: str,
        question: str,
        width: int | None = None,
        height: int | None = None,
        locate_boxes: bool = False,
        cancel_event: Any | None = None,
    ) -> dict[str, Any]:
        """按需调用低价开源 VLM（如 Qwen-VL / GLM-4V）分析画布或返回像素边界框。"""
        ep = self.config.vision
        if not ep.is_configured():
            raise ModelAPIError(
                '尚未配置视觉模型（VLM）API Key。请在设置中配置低价开源视觉模型（如硅基流动/百炼的 Qwen2.5-VL）。'
            )
        size_hint = f'当前画布预览图尺寸为 {width}×{height} 像素。' if width and height else ''
        prompt = (
            f'你是专业平面设计师的视觉审核助手。{size_hint}\n'
            f'请针对这张设计稿回答：{question}\n'
        )
        if locate_boxes:
            prompt += (
                '请以严格 JSON 输出：{"summary": "一句话结论", "issues": ["问题列表"], '
                '"boxes": [{"label": "目标名称", "box_1000": [x1, y1, x2, y2]}]}，'
                '其中 box_1000 为 0~1000 归一化坐标（左上角到右下角）。'
            )
        else:
            prompt += (
                '请用不超过 120 字的简洁中文直接回答问题，仅陈述客观视觉事实'
                '（主体位置、是否遮挡文字、是否存在未隐藏旧图层露边或明显色差），'
                '不要建议重新生图或推倒重来。'
            )

        messages = [{
            'role': 'user',
            'content': [
                {'type': 'text', 'text': prompt},
                {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{png_base64}'}},
            ],
        }]
        turn = self.chat(messages, tools=None, endpoint=ep, temperature=0.1, cancel_event=cancel_event)
        result: dict[str, Any] = {
            'model': turn.model,
            'analysis': turn.content,
            'usage': turn.usage,
        }
        if locate_boxes:
            parsed = _try_extract_json(turn.content)
            if isinstance(parsed, dict):
                result['structured'] = parsed
                if width and height and isinstance(parsed.get('boxes'), list):
                    pixel_boxes = []
                    for box in parsed['boxes']:
                        coords = box.get('box_1000')
                        if isinstance(coords, list) and len(coords) == 4:
                            x1 = max(0, min(width, round(coords[0] * width / 1000)))
                            y1 = max(0, min(height, round(coords[1] * height / 1000)))
                            x2 = max(0, min(width, round(coords[2] * width / 1000)))
                            y2 = max(0, min(height, round(coords[3] * height / 1000)))
                            pixel_boxes.append({
                                'label': box.get('label', ''),
                                'rect': [x1, y1, max(1, x2 - x1), max(1, y2 - y1)],
                            })
                    result['pixel_boxes'] = pixel_boxes
        return result

    def generate_image(self, prompt: str, size: str = '1024x1024', n: int = 1) -> bytes:
        """调用 OpenAI 兼容开源生图 API（如硅基流动 FLUX / Qwen-Image）返回单张图像字节。"""
        variants = self.generate_images(prompt, size=size, n=max(1, n))
        return variants[0]

    def generate_images(
        self,
        prompt: str,
        size: str = '1024x1024',
        n: int = 1,
        *,
        source_image_png: bytes | None = None,
    ) -> list[bytes]:
        """调用 OpenAI / 硅基流动兼容开源生图与图生图编辑 API 返回多版本候选图字节列表。"""
        ep = self.config.image_gen
        if not ep.is_configured():
            raise ModelAPIError('尚未配置生图模型 API Key（例如硅基流动 Kwai-Kolors/Kolors 或 Qwen/Qwen-Image-Edit-2509）。')
        url = f'{ep.base_url}/images/generations'
        count = max(1, min(4, int(n)))
        ssl_ctx = self._ssl_context()

        def generate(payload):
            raw = _http_post_json(url, ep.api_key, payload, ep.timeout_sec, ssl_context=ssl_ctx,
                                  cancel_event=current_control())
            return _decode_image_items(raw, ep.timeout_sec, ssl_context=ssl_ctx)

        if 'siliconflow' in ep.base_url.lower():
            model_low = ep.model.lower()
            is_edit_model = ('edit' in model_low) and (source_image_png is not None)
            is_single_only = ('flux' in model_low) or ('qwen' in model_low) or ('z-image' in model_low)
            img_data_uri = (
                f'data:image/png;base64,{base64.b64encode(source_image_png).decode("ascii")}'
                if source_image_png is not None
                else None
            )
            if is_edit_model or is_single_only or count == 1:
                out: list[bytes] = []
                for _ in range(count):
                    payload: dict[str, Any] = {
                        'model': ep.model,
                        'prompt': prompt,
                    }
                    if is_edit_model and img_data_uri:
                        payload['image'] = img_data_uri
                    else:
                        payload['image_size'] = size
                        if img_data_uri:
                            payload['image'] = img_data_uri
                    out.extend(generate(payload))
                return out
            payload = {
                'model': ep.model,
                'prompt': prompt,
                'image_size': size,
                'batch_size': count,
            }
            if img_data_uri:
                payload['image'] = img_data_uri
            return generate(payload)

        payload = {
            'model': ep.model,
            'prompt': prompt,
            'size': size,
            'n': count,
            'response_format': 'b64_json',
        }
        return generate(payload)

    def edit_image(
        self,
        image_png: bytes,
        mask_png: bytes,
        prompt: str,
        *,
        size: str = '1024x1024',
        n: int = 1,
        reference_png: bytes | None = None,
    ) -> list[bytes]:
        """调用 OpenAI 兼容局部重绘/扩图接口（/v1/images/edits，multipart/form-data）。"""
        ep = self.config.image_gen
        if not ep.is_configured():
            raise ModelAPIError('尚未配置生成式填充/扩图模型 API Key。')
        url = f'{ep.base_url}/images/edits'
        boundary = f'----PyixiaBoundary{int(time.time() * 1000)}'
        fields: list[tuple[str, str]] = [
            ('model', ep.model),
            ('prompt', prompt),
            ('size', size),
            ('n', str(max(1, min(4, int(n))))),
            ('response_format', 'b64_json'),
        ]
        files: list[tuple[str, str, str, bytes]] = [
            ('image', 'canvas.png', 'image/png', image_png),
            ('mask', 'mask.png', 'image/png', mask_png),
        ]
        if reference_png is not None:
            files.append(('reference_image', 'reference.png', 'image/png', reference_png))
        body = _encode_multipart(boundary, fields, files)
        headers = {
            'Content-Type': f'multipart/form-data; boundary={boundary}',
            'Accept': 'application/json',
            'User-Agent': 'Pyixia-Agent/0.1',
        }
        if ep.api_key:
            headers['Authorization'] = f'Bearer {ep.api_key}'
        req = urllib.request.Request(url, data=body, headers=headers, method='POST')
        ssl_ctx = self._ssl_context()
        if _cancelled(current_control()):
            raise InterruptedError('已停止图像编辑请求。')
        try:
            with urllib.request.urlopen(req, timeout=ep.timeout_sec, context=ssl_ctx) as resp:
                raw = json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as err:
            detail = err.read().decode('utf-8', errors='replace')
            raise ModelAPIError(f'生图编辑接口 HTTP {err.code}: {detail[:400]}') from err
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            raise ModelAPIError(_format_network_error('生图编辑网络失败', err)) from err
        return _decode_image_items(raw, ep.timeout_sec, ssl_context=ssl_ctx)


def _decode_image_items(
    raw: dict[str, Any],
    timeout_sec: int,
    ssl_context: ssl.SSLContext | None = None,
) -> list[bytes]:
    items = raw.get('data') or raw.get('images') or []
    if not items:
        raise ModelAPIError('生图接口未返回图像数据。')
    out: list[bytes] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        b64_val = item.get('b64_json') or item.get('b64')
        if b64_val:
            out.append(base64.b64decode(b64_val))
        elif item.get('url'):
            if _cancelled(current_control()):
                raise InterruptedError('已停止获取生成素材。')
            dl_req = urllib.request.Request(
                str(item['url']),
                headers={'User-Agent': 'Pyixia-Agent/0.1'},
                method='GET',
            )
            with urllib.request.urlopen(dl_req, timeout=timeout_sec, context=ssl_context) as resp:
                out.append(resp.read())
    if not out:
        raise ModelAPIError('生图接口返回格式不支持。')
    return out


def _encode_multipart(
    boundary: str,
    fields: list[tuple[str, str]],
    files: list[tuple[str, str, str, bytes]],
) -> bytes:
    chunks: list[bytes] = []
    b_bytes = boundary.encode('ascii')
    for name, value in fields:
        chunks.append(b'--' + b_bytes + b'\r\n')
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode('utf-8'))
        chunks.append(value.encode('utf-8') + b'\r\n')
    for name, filename, mime, data in files:
        chunks.append(b'--' + b_bytes + b'\r\n')
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
            f'Content-Type: {mime}\r\n\r\n'.encode('utf-8')
        )
        chunks.append(data + b'\r\n')
    chunks.append(b'--' + b_bytes + b'--\r\n')
    return b''.join(chunks)


def _try_extract_json(text: str) -> Any:
    text = text.strip()
    if text.startswith('```'):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = '\n'.join(lines[1:-1]).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return None
    return None
