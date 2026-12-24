import json
import logging

from openai import AsyncOpenAI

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

logger = logging.getLogger(__name__)


class OpenAILlmClient:
    """
    Client for any OpenAI-compatible Chat Completions endpoint.
    Works with OpenAI, OpenRouter, Together, Groq, local Ollama in OpenAI mode, and others.
    Prompt caching on OpenAI is automatic (≥1024 tokens) — `enable_cache` is a no-op here.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        project: str | None = None,
        store: bool = False,
        auth_scheme: str = "Bearer",
        max_retries: int = 5,
    ) -> None:
        kwargs: dict = {"api_key": api_key, "max_retries": max_retries}
        if base_url:
            kwargs["base_url"] = base_url
        if project:
            kwargs["project"] = project
        # SDK sends "Authorization: Bearer <api_key>" by default. If a provider expects a different scheme
        # (e.g. some wants "Api-Key <static_key>"), override the header via default_headers.
        if auth_scheme and auth_scheme.lower() != "bearer":
            kwargs["default_headers"] = {"Authorization": f"{auth_scheme} {api_key}"}
        self._client = AsyncOpenAI(**kwargs)
        self._store = store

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
        oa_messages: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            oa_messages.extend(_to_openai_messages(m))

        oa_tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in tools
        ]

        response = await self._client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=oa_messages,
            tools=oa_tools,
            tool_choice=_to_openai_tool_choice(tool_choice),
            store=self._store,
        )
        choice = response.choices[0]

        content: list = []
        if choice.message.content:
            content.append(TextBlock(text=choice.message.content))
        for tc in choice.message.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                logger.warning("openai tool_call args not JSON, got: %s", tc.function.arguments)
                args = {}
            content.append(ToolUseBlock(id=tc.id, name=tc.function.name, input=args))

        usage = response.usage
        cached = 0
        if usage is not None:
            details = getattr(usage, "prompt_tokens_details", None)
            if details is not None:
                cached = getattr(details, "cached_tokens", 0) or 0

        return LlmResponse(
            content=content,
            stop_reason=_map_finish_reason(choice.finish_reason),
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            cache_read_tokens=cached,
            cache_write_tokens=0,
        )


def _to_openai_messages(m: Message) -> list[dict]:
    if isinstance(m, UserMessage):
        # In OpenAI chat format, tool_results go as separate role='tool' messages; the rest stays in one user message.
        tool_results = [b for b in m.content if isinstance(b, ToolResultBlock)]
        rest = [b for b in m.content if not isinstance(b, ToolResultBlock)]
        out: list[dict] = []
        for tr in tool_results:
            out.append(
                {"role": "tool", "tool_call_id": tr.tool_use_id, "content": tr.content}
            )
        if rest:
            out.append({"role": "user", "content": [_user_block_openai(b) for b in rest]})
        return out

    text_parts = [b.text for b in m.content if isinstance(b, TextBlock)]
    tool_uses = [b for b in m.content if isinstance(b, ToolUseBlock)]
    msg: dict = {"role": "assistant"}
    if text_parts:
        msg["content"] = "\n".join(text_parts)
    else:
        msg["content"] = None
    if tool_uses:
        msg["tool_calls"] = [
            {
                "id": tu.id,
                "type": "function",
                "function": {"name": tu.name, "arguments": json.dumps(tu.input)},
            }
            for tu in tool_uses
        ]
    return [msg]


def _user_block_openai(b) -> dict:
    if isinstance(b, TextBlock):
        return {"type": "text", "text": b.text}
    if isinstance(b, ImageBlock):
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{b.media_type};base64,{b.base64_data}"},
        }
    raise ValueError(f"unknown user block: {type(b).__name__}")


def _to_openai_tool_choice(choice: ToolChoice):
    if choice.mode == "auto":
        return "auto"
    if choice.mode == "any":
        return "required"
    if choice.mode == "tool":
        return {"type": "function", "function": {"name": choice.tool_name}}
    raise ValueError(f"unknown tool choice: {choice.mode}")


def _map_finish_reason(r: str | None) -> str:
    return {
        "stop": "end_turn",
        "tool_calls": "tool_use",
        "length": "max_tokens",
    }.get(r or "", r or "")
