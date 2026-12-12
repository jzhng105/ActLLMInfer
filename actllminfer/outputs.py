"""Result containers returned from chat models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .messages import AIMessage, AIMessageChunk


@dataclass
class ChatGeneration:
    """A single completion produced by a chat model."""

    message: AIMessage
    generation_info: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        c = self.message.content
        if isinstance(c, str):
            return c
        return "".join(part if isinstance(part, str) else part.get("text", "") for part in c)


@dataclass
class ChatGenerationChunk:
    """One stream update. Usage, when supplied, lives in generation_info.

    tool_call_deltas preserves wire fragments for incremental consumers.
    An empty list means completed message.tool_calls were already streamed.
    """
    message: AIMessageChunk
    generation_info: dict[str, Any] = field(default_factory=dict)
    tool_call_deltas: list[dict[str, Any]] | None = None

    @property
    def text(self) -> str:
        c = self.message.content
        if isinstance(c, str):
            return c
        return "".join(part if isinstance(part, str) else part.get("text", "") for part in c)


@dataclass
class ChatResult:
    """Full response from a chat model: one or more generations + provider metadata."""

    generations: list[ChatGeneration]
    llm_output: dict[str, Any] = field(default_factory=dict)

    @property
    def message(self) -> AIMessage:
        if not self.generations:
            raise ValueError("ChatResult contains no generations")
        return self.generations[0].message

    @property
    def text(self) -> str:
        return self.generations[0].text if self.generations else ""


class _StreamAccumulator:
    """Build the callback result without mixing parallel choices or counting usage twice."""

    def __init__(self) -> None:
        self._messages: dict[int, AIMessageChunk] = {}
        self._info: dict[int, dict[str, Any]] = {}
        self._usage: dict[str, Any] = {}

    def add(self, chunk: ChatGenerationChunk) -> None:
        info = chunk.generation_info
        self._usage.update(info.get("usage") or {})
        if info.get("usage_only"):
            return
        index = info.get("index", 0)
        previous = self._messages.get(index)
        self._messages[index] = chunk.message if previous is None else previous + chunk.message
        self._info.setdefault(index, {}).update(
            (k, v) for k, v in info.items() if v is not None and k not in ("usage", "assembly_only")
        )

    def result(self) -> ChatResult:
        generations = []
        for index, msg in sorted(self._messages.items()):
            message = AIMessage(
                content=msg.content, additional_kwargs=msg.additional_kwargs, tool_calls=msg.tool_calls
            )
            generations.append(ChatGeneration(message, self._info[index]))
        return ChatResult(generations, {"usage": self._usage} if self._usage else {})


__all__ = ["ChatGeneration", "ChatGenerationChunk", "ChatResult"]
