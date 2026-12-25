"""PhotoCraft 实时控制协议（Control Protocol）客户端。

严格遵循 PhotoCraft v0.23.1 `crates/automation/src/security.rs` 双向挑战握手规范：
1. 仅允许连接本机 loopback（127.0.0.1 / ::1 / localhost）；
2. 客户端发送 `auth.challenge {clientNonce}`；
3. 校验服务端返回的 `serverProof`（HMAC-SHA256，确认对端持有同一 token）；
4. 发送 `auth {proof}`（Token 本身永不通过网络明文传输）。
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import secrets
import socket
import threading
import time
from typing import Any

from .config import candidate_state_dirs, control_info_path


MAX_LINE_BYTES = 1 << 20  # 1 MiB
DEFAULT_TIMEOUT_SEC = 55.0
IDLE_RECONNECT_SEC = 24.0


class BridgeError(RuntimeError):
    """控制通道连接、鉴权或命令执行错误。"""


def is_hex256(value: str) -> bool:
    if len(value) != 64:
        return False
    return all(ch in '0123456789abcdefABCDEF' for ch in value)


def handshake_proof(token: str, role: str, client_nonce: str, server_nonce: str) -> str:
    if role == 'server':
        label = b'photocraft-control-v1 server'
    elif role == 'client':
        label = b'photocraft-control-v1 client'
    else:
        raise ValueError(f'Unknown handshake role: {role}')
    key = token.lower().encode('ascii')
    msg = b'\n'.join((label, client_nonce.lower().encode('ascii'), server_nonce.lower().encode('ascii')))
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def _parse_loopback(host: str, port: int) -> tuple[str, int]:
    if not (1 <= int(port) <= 65535):
        raise BridgeError(f'无效的控制端口：{port}')
    clean = host.strip().strip('[]')
    if clean.lower() == 'localhost':
        return '127.0.0.1', int(port)
    try:
        addr = ipaddress.ip_address(clean)
    except ValueError as err:
        raise BridgeError(f'控制通道仅允许本机回环地址，拒绝：{host}') from err
    if not addr.is_loopback:
        raise BridgeError(f'控制通道仅允许本机回环地址，拒绝：{host}')
    return str(addr), int(port)


class BridgeClient:
    """线程安全的 PhotoCraft Loopback JSON-lines 客户端。"""

    def __init__(self, host: str, port: int, token: str, timeout: float = DEFAULT_TIMEOUT_SEC):
        self.host, self.port = _parse_loopback(host, port)
        if not is_hex256(token):
            raise BridgeError('控制通道 token 必须是 64 位十六进制字符串。')
        self.token = token.lower()
        self.timeout = timeout
        self.kind: str = ''  # 'desktop' (P一下.app) or 'serve' (photocraft-cli serve)
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._reader: Any = None
        self._last_used = 0.0
        self._next_id = 1

    @property
    def address(self) -> str:
        return f'{self.host}:{self.port}'

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._reader is not None:
            try:
                self._reader.close()
            except OSError:
                pass
            self._reader = None
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _send_and_recv_locked(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self._sock is not None and self._reader is not None
        req_id = self._next_id
        self._next_id += 1
        frame = (json.dumps({'id': req_id, 'method': method, 'params': params}, ensure_ascii=False) + '\n').encode('utf-8')
        if len(frame) > MAX_LINE_BYTES:
            raise BridgeError('请求超出 1 MiB 协议帧上限。')
        self._sock.sendall(frame)
        raw = self._reader.readline()
        if not raw:
            raise BridgeError('PhotoCraft 控制通道已断开连接。')
        reply = json.loads(raw.decode('utf-8'))
        if reply.get('id') != req_id:
            raise BridgeError(f'控制通道响应 id 不匹配：期望 {req_id}，实际 {reply.get("id")}')
        if reply.get('ok') is False or ('error' in reply and reply['error'] is not None):
            err = reply.get('error')
            msg = err.get('message') if isinstance(err, dict) else str(err)
            raise BridgeError(msg or str(err) or 'PhotoCraft 控制命令执行失败')
        return reply

    def _connect_locked(self) -> None:
        self._close_locked()
        sock = socket.create_connection((self.host, self.port), timeout=min(self.timeout, 10.0))
        sock.settimeout(self.timeout)
        self._sock = sock
        self._reader = sock.makefile('rb')
        try:
            client_nonce = secrets.token_hex(32)
            challenge = self._send_and_recv_locked('auth.challenge', {'clientNonce': client_nonce})
            result = challenge.get('result') or {}
            server_nonce = str(result.get('serverNonce', ''))
            server_proof = str(result.get('serverProof', ''))
            if not is_hex256(server_nonce) or not is_hex256(server_proof):
                raise BridgeError('服务端握手返回无效的 nonce 或 proof。')
            expected_server = handshake_proof(self.token, 'server', client_nonce, server_nonce)
            if not hmac.compare_digest(expected_server, server_proof.lower()):
                raise BridgeError('服务端控制凭证校验失败，已中止连接。')
            client_proof = handshake_proof(self.token, 'client', client_nonce, server_nonce)
            self._send_and_recv_locked('auth', {'proof': client_proof})
            self._last_used = time.monotonic()
        except Exception:
            self._close_locked()
            raise

    def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        payload = params if params is not None else {}
        with self._lock:
            now = time.monotonic()
            if self._sock is None or (now - self._last_used) >= IDLE_RECONNECT_SEC:
                self._connect_locked()
            try:
                reply = self._send_and_recv_locked(method, payload)
                self._last_used = time.monotonic()
                return reply.get('result')
            except (OSError, BridgeError):
                # 通信异常时清理连接，不盲目重发（避免非幂等命令重复执行）。
                self._close_locked()
                raise

    def ping(self) -> bool:
        # 优先按已识别的类型探测；未知时先试桌面版 ui.inspect，再回退无头服务 methods。
        probes = (
            (('ui.inspect', 'desktop'), ('methods', 'serve'))
            if self.kind != 'serve'
            else (('methods', 'serve'), ('ui.inspect', 'desktop'))
        )
        for method_name, kind in probes:
            try:
                self.call(method_name, {})
                self.kind = kind
                return True
            except Exception:
                continue
        return False


def discover_live_bridge(info_path: Path | None = None) -> tuple[BridgeClient, dict[str, Any]] | None:
    """自动发现正在运行的 P一下.app（或本地 serve 进程）控制通道。"""
    # 1. 优先读取环境变量（调试或外部显式指定）
    env_port = os.environ.get('PHOTOCRAFT_CONTROL_PORT', '').strip()
    env_token = os.environ.get('PHOTOCRAFT_CONTROL_TOKEN', '').strip()
    env_token_file = os.environ.get('PHOTOCRAFT_CONTROL_TOKEN_FILE', '').strip()
    if env_port and (env_token or env_token_file):
        token = env_token
        if not token and env_token_file and Path(env_token_file).is_file():
            token = Path(env_token_file).read_text(encoding='utf-8').strip()
        if token and is_hex256(token):
            try:
                client = BridgeClient('127.0.0.1', int(env_port), token)
                if client.ping():
                    return client, {'source': 'env', 'address': client.address}
            except Exception:
                pass

    # 2. 读取 P一下.app 写入的 control.json（同时兼容 $HOME 与真实系统主目录）
    targets = [info_path] if info_path is not None else [control_info_path(), *(d / 'control.json' for d in candidate_state_dirs())]
    seen: set[Path] = set()
    for target in targets:
        if target in seen or not target.is_file():
            continue
        seen.add(target)
        try:
            meta = json.loads(target.read_text(encoding='utf-8'))
            host = str(meta.get('host', '127.0.0.1'))
            port = int(meta['port'])
            token = str(meta.get('token', '')).strip()
            if not token and meta.get('token_file'):
                token = Path(meta['token_file']).expanduser().read_text(encoding='utf-8').strip()
            client = BridgeClient(host, port, token)
            if client.ping():
                return client, {
                    'source': str(target),
                    'address': client.address,
                    'pid': meta.get('pid'),
                    'workspace_dir': meta.get('workspace_dir'),
                }
        except Exception:
            continue
    return None
