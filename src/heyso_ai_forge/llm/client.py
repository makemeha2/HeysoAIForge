"""LLM 호출 추상화.

모델 ID에서 provider를 결정하여 anthropic 또는 openai SDK로 라우팅한다.
모든 호출은 비동기 + 스트리밍 기반이며, 누적 토큰 / 응답 텍스트 / 소요시간을
``LlmResult``로 돌려준다. ``MOCK`` 클라이언트는 dry-run / 테스트용.
"""
from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from typing import Callable, Protocol

from ..config import resolve_provider


@dataclass
class LlmResult:
    text: str
    input_tokens: int
    output_tokens: int
    elapsed_sec: float
    model: str


OnDelta = Callable[[str], None]


class LlmClient(Protocol):
    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        on_delta: OnDelta | None = None,
        max_tokens: int = 8192,
    ) -> LlmResult:
        ...


class MockLlmClient:
    """LLM 호출을 가짜로 처리하는 클라이언트. dry-run / 테스트에서 사용."""

    def __init__(self, response_factory: Callable[[str, str, str], str] | None = None) -> None:
        self._factory = response_factory or _default_mock_factory

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        on_delta: OnDelta | None = None,
        max_tokens: int = 8192,
    ) -> LlmResult:
        start = time.perf_counter()
        text = self._factory(model, system, user)
        # 짧게 청크 단위 emit (스트리밍 시뮬레이션)
        for i in range(0, len(text), 64):
            chunk = text[i : i + 64]
            if on_delta:
                on_delta(chunk)
            await asyncio.sleep(0)
        return LlmResult(
            text=text,
            input_tokens=max(1, len(system) + len(user)) // 4,
            output_tokens=max(1, len(text)) // 4,
            elapsed_sec=time.perf_counter() - start,
            model=model,
        )


def _default_mock_factory(model: str, system: str, user: str) -> str:
    role_hint = ""
    for line in (system or "").splitlines()[:5]:
        if line.strip().startswith("# "):
            role_hint = line.strip("# ").strip()
            break
    return (
        "CONTROL:\n"
        "ROLE: mock\n"
        "BE_REQUIRED: false\n"
        "FE_REQUIRED: false\n"
        "REWORK_REQUIRED: false\n"
        "REWORK_TARGETS: none\n"
        "QA_ALLOWED: true\n"
        "DECISION: COMPLETED\n\n"
        f"# (MOCK 응답 — {model})\n"
        f"역할 힌트: {role_hint or 'unknown'}\n\n"
        "Decision: COMPLETED\n"
        "BE_REQUIRED: false\n"
        "FE_REQUIRED: false\n"
        "REWORK_REQUIRED: false\n"
    )


class AnthropicLlmClient:
    def __init__(self, api_key: str | None = None) -> None:
        from anthropic import AsyncAnthropic

        self._client = AsyncAnthropic(
            api_key=api_key
            or os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("CLAUDE_API_KEY")
        )

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        on_delta: OnDelta | None = None,
        max_tokens: int = 8192,
    ) -> LlmResult:
        start = time.perf_counter()
        text_parts: list[str] = []
        input_tokens = 0
        output_tokens = 0

        async with self._client.messages.stream(
            model=model,
            system=system,
            messages=[{"role": "user", "content": user}],
            max_tokens=max_tokens,
        ) as stream:
            async for delta in stream.text_stream:
                text_parts.append(delta)
                if on_delta:
                    on_delta(delta)
            final_message = await stream.get_final_message()
            input_tokens = final_message.usage.input_tokens
            output_tokens = final_message.usage.output_tokens

        return LlmResult(
            text="".join(text_parts),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            elapsed_sec=time.perf_counter() - start,
            model=model,
        )


class OpenAiLlmClient:
    def __init__(self, api_key: str | None = None) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        on_delta: OnDelta | None = None,
        max_tokens: int = 8192,
    ) -> LlmResult:
        start = time.perf_counter()
        text_parts: list[str] = []
        input_tokens = 0
        output_tokens = 0

        stream = await self._client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_completion_tokens=max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                d = chunk.choices[0].delta.content
                text_parts.append(d)
                if on_delta:
                    on_delta(d)
            if getattr(chunk, "usage", None):
                input_tokens = chunk.usage.prompt_tokens or 0
                output_tokens = chunk.usage.completion_tokens or 0

        return LlmResult(
            text="".join(text_parts),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            elapsed_sec=time.perf_counter() - start,
            model=model,
        )


class RoutingLlmClient:
    """모델 ID로 provider를 골라 적절한 클라이언트로 위임한다."""

    def __init__(self, *, dry_run: bool = False) -> None:
        self._dry_run = dry_run
        self._mock = MockLlmClient()
        self._anthropic: AnthropicLlmClient | None = None
        self._openai: OpenAiLlmClient | None = None

    async def complete(
        self,
        *,
        model: str,
        system: str,
        user: str,
        on_delta: OnDelta | None = None,
        max_tokens: int = 8192,
    ) -> LlmResult:
        if self._dry_run:
            return await self._mock.complete(
                model=model, system=system, user=user, on_delta=on_delta, max_tokens=max_tokens
            )

        provider = resolve_provider(model)
        if provider == "anthropic":
            if self._anthropic is None:
                self._anthropic = AnthropicLlmClient()
            return await self._anthropic.complete(
                model=model, system=system, user=user, on_delta=on_delta, max_tokens=max_tokens
            )
        else:
            if self._openai is None:
                self._openai = OpenAiLlmClient()
            return await self._openai.complete(
                model=model, system=system, user=user, on_delta=on_delta, max_tokens=max_tokens
            )
