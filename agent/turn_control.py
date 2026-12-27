"""一次运行的控制信号。暂停只在可安全等待的位置确认，不持有引擎提交锁。"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
import os
import secrets
import signal
import subprocess
import tempfile
import threading
import time
from typing import Callable


class TurnControl:
    def __init__(self, session_id: str, emit: Callable):
        self.session_id = session_id
        self.turn_id = secrets.token_hex(12)
        self._emit = emit
        self._condition = threading.Condition()
        self._cancel = threading.Event()
        self.state = 'running'

    def is_set(self) -> bool:
        return self._cancel.is_set()

    def wait(self, timeout: float) -> bool:
        return self._cancel.wait(timeout)

    def status(self) -> dict:
        with self._condition:
            return {'session_id': self.session_id, 'turn_id': self.turn_id, 'state': self.state}

    def _change(self, state: str) -> None:
        self.state = state
        self._condition.notify_all()
        self._emit('task_state', self.status())

    def request(self, action: str) -> dict:
        with self._condition:
            if self.state == 'finished':
                return {**self.status(), 'accepted': False}
            if action == 'cancel':
                if not self.is_set():
                    self._cancel.set()
                    self._change('stopping')
            elif self.is_set():
                return {**self.status(), 'accepted': False}
            elif action == 'pause':
                if self.state == 'running':
                    self._change('pausing')
            elif action == 'resume':
                if self.state in ('pausing', 'paused'):
                    self._change('running')
            else:
                raise ValueError('未知任务控制操作。')
            return {**self.status(), 'accepted': True}

    def finish(self) -> None:
        with self._condition:
            self.state = 'finished'
            self._condition.notify_all()

    def checkpoint(self, child: subprocess.Popen | None = None) -> bool:
        with self._condition:
            while self.state == 'pausing':
                frozen = child is not None and child.poll() is None
                if frozen:
                    if os.name != 'posix':
                        return True  # 不支持挂起的系统等当前推理结束后再确认暂停。
                    child.send_signal(signal.SIGSTOP)
                try:
                    self._change('paused')
                    self._condition.wait_for(lambda: self.state != 'paused')
                finally:
                    if frozen:
                        child.send_signal(signal.SIGCONT)
            return not self.is_set()

    def infer(self, command: list[str], timeout: float = 90) -> None:
        """只管理本次推理的子进程，等待暂停的时间不占用推理超时。"""
        code = self._run(command, timeout, subprocess.DEVNULL, subprocess.DEVNULL)
        if code:
            raise subprocess.CalledProcessError(code, command)

    def run_cli(self, command: list[str]) -> subprocess.CompletedProcess:
        """只接管临时稿和只读渲染。使用临时文件避免等待时填满 stdout/stderr 管道。"""
        with tempfile.TemporaryFile('w+t') as out, tempfile.TemporaryFile('w+t') as err:
            code = self._run(command, float('inf'), out, err)
            out.seek(0)
            err.seek(0)
            return subprocess.CompletedProcess(command, code, out.read(), err.read())

    def _run(self, command: list[str], timeout: float, stdout, stderr) -> int:
        if not self.checkpoint():
            raise InterruptedError('已停止本次计算。')
        child = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        remaining = timeout
        try:
            while child.poll() is None:
                if not self.checkpoint(child):
                    raise InterruptedError('已停止本次计算。')
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                start = time.monotonic()
                try:
                    child.wait(timeout=min(remaining, 0.08))
                except subprocess.TimeoutExpired:
                    remaining -= time.monotonic() - start
            if not self.checkpoint():
                raise InterruptedError('已停止本次计算。')
            return child.returncode
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


@dataclass
class WriteScope:
    session_id: str
    check: Callable[[], None]
    generated_assets: dict[tuple[str, str], bytes]
    protect_text: bool = False
    auto_layout: bool = False
    cost_limit: Callable[[], bool] | None = None
    control: TurnControl | None = None
    requested_count: int | None = None


# 工具可嵌套调用引擎。不同会话的取消信号和画布检查不能共用可变字段。
write_scope: ContextVar[WriteScope | None] = ContextVar('write_scope', default=None)


def current_control() -> TurnControl | None:
    scope = write_scope.get()
    return scope.control if scope else None
