from dataclasses import dataclass, field
from typing import Any


@dataclass
class TextBlock:
    text: str


@dataclass
class ImageBlock:
    media_type: str
    base64_data: str


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]


@dataclass
class ToolResultBlock:
    tool_use_id: str
    content: str
    is_error: bool = False


UserContent = TextBlock | ImageBlock | ToolResultBlock
AssistantContent = TextBlock | ToolUseBlock


@dataclass
class UserMessage:
    content: list[UserContent]


@dataclass
class AssistantMessage:
    content: list[AssistantContent]


Message = UserMessage | AssistantMessage


@dataclass
class ToolSchema:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class ToolChoice:
    """mode: 'auto' (model decides), 'any' (must call some tool), 'tool' (specific one)."""

    mode: str
    tool_name: str | None = None

    @classmethod
    def auto(cls) -> "ToolChoice":
        return cls(mode="auto")

    @classmethod
    def any_tool(cls) -> "ToolChoice":
        return cls(mode="any")

    @classmethod
    def forced(cls, tool_name: str) -> "ToolChoice":
        return cls(mode="tool", tool_name=tool_name)


@dataclass
class LlmResponse:
    content: list[AssistantContent]
    stop_reason: str  # 'end_turn' | 'tool_use' | 'max_tokens' | 'stop_sequence' | ''
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def find_tool_use(self, name: str | None = None) -> ToolUseBlock | None:
        for block in self.content:
            if isinstance(block, ToolUseBlock) and (name is None or block.name == name):
                return block
        return None

    def extract_text(self) -> str:
        return "\n".join(b.text for b in self.content if isinstance(b, TextBlock)).strip()
