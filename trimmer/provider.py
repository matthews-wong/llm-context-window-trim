"""Provider interface and a deterministic FakeProvider for offline testing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class CompletionRequest:
    system: str
    messages: list[dict[str, str]]
    max_tokens: int = 256


@dataclass(frozen=True)
class CompletionResponse:
    text: str
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    def complete(self, request: CompletionRequest) -> CompletionResponse: ...


@dataclass
class FakeProvider:
    """Returns a canned response for each call; records every request for assertions."""

    response_text: str = "fake response"
    calls: list[CompletionRequest] = field(default_factory=list)

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        self.calls.append(request)
        return CompletionResponse(
            text=self.response_text,
            input_tokens=10,
            output_tokens=5,
        )
