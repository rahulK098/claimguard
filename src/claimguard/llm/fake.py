"""Scripted LLM client for tests. No network, no key, no cost.

Script the outcome for each node name: one response (or one exception) that
is returned every time that node calls, or a list of them that is consumed
in order, one per call -- which is how a test makes the Reviewer send a
claim back twice and then approve, or makes a call fail once and then
succeed on its retry. Used throughout the graph test suite to drive every
guard and routing path deterministically.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar, cast

from pydantic import BaseModel

from claimguard.llm.client import LLMResult, ProviderCallError

T = TypeVar("T", bound=BaseModel)

Outcome = BaseModel | Exception
Script = dict[str, Outcome | Sequence[Outcome]]


class FakeClient:
    provider_name = "fake"

    def __init__(self, script: Script, *, cost_usd_per_call: float = 0.0) -> None:
        self._script = script
        self._cost_usd_per_call = cost_usd_per_call
        self._cursor: dict[str, int] = {}
        self.calls: list[str] = []

    def _next_outcome(self, node: str) -> Outcome:
        scripted = self._script[node]
        if isinstance(scripted, BaseModel | Exception):
            return scripted  # one outcome, returned on every call
        if not isinstance(scripted, list | tuple):
            # Mis-scripted (a string, say): hand it back so parse() rejects it.
            return cast(Outcome, scripted)
        sequence: Sequence[Outcome] = scripted
        index = self._cursor.get(node, 0)
        if index >= len(sequence):
            raise ProviderCallError(
                self.provider_name,
                f"script for node {node!r} is exhausted after {len(sequence)} call(s)",
            )
        self._cursor[node] = index + 1
        return sequence[index]

    async def parse(
        self,
        *,
        node: str,
        system: str,
        user: str,
        output_model: type[T],
        effort: str | None = None,
    ) -> LLMResult[T]:
        self.calls.append(node)
        if node not in self._script:
            raise ProviderCallError(self.provider_name, f"no scripted response for node {node!r}")

        outcome = self._next_outcome(node)
        if isinstance(outcome, Exception):
            raise outcome

        if not isinstance(outcome, output_model):
            raise ProviderCallError(
                self.provider_name,
                f"scripted response for node {node!r} is a {type(outcome).__name__}, "
                f"not the requested {output_model.__name__}",
            )

        return LLMResult(
            parsed=outcome,
            provider=self.provider_name,
            model="fake-model",
            input_tokens=10,
            output_tokens=10,
            cost_usd=self._cost_usd_per_call,
            cost_priced=True,
            stop_reason="end_turn",
            latency_ms=0.0,
            raw_text=outcome.model_dump_json(),
        )

    async def aclose(self) -> None:
        return None
