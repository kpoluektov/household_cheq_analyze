from typing import Protocol

from check_analyzer.llm.types import LlmResponse, Message, ToolChoice, ToolSchema


class LlmClient(Protocol):
    async def call(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSchema],
        tool_choice: ToolChoice,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        enable_cache: bool = True,
    ) -> LlmResponse: ...
