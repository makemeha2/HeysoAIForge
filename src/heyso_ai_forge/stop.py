"""Graceful 중단 시그널.

두 가지 입력으로 graceful 중단을 받는다:
* Ctrl+C (SIGINT) — 첫 번째는 graceful, 두 번째는 즉시 종료
* ``.runtime/STOP`` sentinel 파일 (다른 프로세스에서 생성)

각 노드는 진입 시 ``StopController.is_stopped()`` 를 확인하고 True 면
즉시 빈 업데이트를 반환해야 한다(``nodes._stop_check`` 참조).
"""
from __future__ import annotations

import asyncio
import signal
import sys
import threading
from pathlib import Path


class StopController:
    def __init__(self, sentinel_path: Path | None = None) -> None:
        self._stopped = threading.Event()
        self._sigint_count = 0
        self._sentinel = sentinel_path
        self._watcher_task: asyncio.Task | None = None

    def is_stopped(self) -> bool:
        return self._stopped.is_set()

    def request_stop(self) -> None:
        self._stopped.set()

    # ---- signal handler ----
    def install_signal_handlers(self) -> None:
        def _handler(signum, frame):  # noqa: ANN001
            self._sigint_count += 1
            if self._sigint_count == 1:
                self._stopped.set()
                print(
                    "\n[STOP] 중단 요청 — 현재 노드 마치고 graceful 종료합니다. "
                    "한 번 더 누르면 즉시 종료.",
                    file=sys.stderr,
                )
            else:
                print("\n[STOP] 강제 종료.", file=sys.stderr)
                sys.exit(130)

        try:
            signal.signal(signal.SIGINT, _handler)
        except ValueError:
            # 메인 스레드가 아닐 때
            pass

    # ---- sentinel watcher ----
    def start_sentinel_watcher(self, *, interval_sec: float = 1.0) -> None:
        if self._sentinel is None:
            return

        async def _watch():
            while not self._stopped.is_set():
                if self._sentinel.exists():
                    self._stopped.set()
                    print(
                        f"\n[STOP] sentinel 감지: {self._sentinel} — graceful 종료합니다.",
                        file=sys.stderr,
                    )
                    return
                await asyncio.sleep(interval_sec)

        self._watcher_task = asyncio.create_task(_watch())

    async def shutdown(self) -> None:
        if self._watcher_task and not self._watcher_task.done():
            self._watcher_task.cancel()
            try:
                await self._watcher_task
            except (asyncio.CancelledError, Exception):
                pass

    @staticmethod
    def write_sentinel(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("STOP\n", encoding="utf-8")

    @staticmethod
    def clear_sentinel(path: Path) -> None:
        if path.exists():
            path.unlink()
