from anthropic import AsyncAnthropic

from check_analyzer.llm.types import (
    AssistantMessage,
    ImageBlock,
    LlmResponse,
    Message,
    TextBlock,
    ToolChoice,
    ToolResultBlock,
    ToolSchema,
    ToolUseBlock,
    UserMessage,
)


class AnthropicLlmClient:
    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        max_retries: int = 5,
    ) -> None:
        kwargs: dict = {"api_key": api_key, "max_retries": max_retries}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = AsyncAnthropic(**kwargs)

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
    ) -> LlmResponse:
        system_param = (
            [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
            if enable_cache
            else system
        )
        tools_param = [
            _to_tool(t, cache=enable_cache and i == len(tools) - 1)
            for i, t in enumerate(tools)
        ]
        response = await self._client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system_param,
            tools=tools_param,
            tool_choice=_to_tool_choice(tool_choice),
            messages=[_to_message(m) for m in messages],
        )
        content: list = []
        for block in response.content:
            btype = getattr(block, "type", None)
            if btype == "text":
                content.append(TextBlock(text=block.text))
            elif btype == "tool_use":
                content.append(ToolUseBlock(id=block.id, name=block.name, input=block.input))
        usage = response.usage
        return LlmResponse(
            content=content,
            stop_reason=response.stop_reason or "",
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
        )


def _to_tool(t: ToolSchema, *, cache: bool) -> dict:
    d: dict = {"name": t.name, "description": t.description, "input_schema": t.input_schema}
    if cache:
        d["cache_control"] = {"type": "ephemeral"}
    return d


def _to_tool_choice(choice: ToolChoice) -> dict:
    if choice.mode == "auto":
        return {"type": "auto"}
    if choice.mode == "any":
        return {"type": "any"}
    if choice.mode == "tool":
        return {"type": "tool", "name": choice.tool_name}
    raise ValueError(f"unknown tool choice: {choice.mode}")


def _to_message(m: Message) -> dict:
    if isinstance(m, UserMessage):
        return {"role": "user", "content": [_user_block(b) for b in m.content]}
    return {"role": "assistant", "content": [_assistant_block(b) for b in m.content]}


def _user_block(b) -> dict:
    if isinstance(b, TextBlock):
        return {"type": "text", "text": b.text}
    if isinstance(b, ImageBlock):
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": b.media_type,
                "data": b.base64_data,
            },
        }
    if isinstance(b, ToolResultBlock):
        d: dict = {"type": "tool_result", "tool_use_id": b.tool_use_id, "content": b.content}
        if b.is_error:
            d["is_error"] = True
        return d
    raise ValueError(f"unknown user block: {type(b).__name__}")


def _assistant_block(b) -> dict:
    if isinstance(b, TextBlock):
        return {"type": "text", "text": b.text}
    if isinstance(b, ToolUseBlock):
        return {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input}
    raise ValueError(f"unknown assistant block: {type(b).__name__}")
