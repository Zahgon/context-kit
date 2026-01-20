"""Message module - Message dataclass with format conversion.

Provides the Message dataclass and conversion utilities for different LLM providers.
Each Message can convert itself to/from provider-specific formats.

Supported formats:
- OpenAI: Standard chat completion format
- Anthropic: Claude API format (system separate, tool_use/tool_result blocks)
- Google: Gemini API format (model role, function_call/function_response parts)

Example:
    >>> msg = Message(role="user", content="Hello")
    >>> openai_dict = msg.to_openai_dict()
    >>> msg2 = Message.from_openai_dict(openai_dict)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class Message:
    """A single message in the context.

    Attributes:
        role: Message role (system, user, assistant, tool).
        content: Message content (string or list of content blocks).
        name: Tool name (for tool role).
        tool_call_id: Tool call ID (for tool role).
        tool_calls: List of tool calls (for assistant role).
        metadata: Additional metadata.
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        result: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            result["content"] = self.content
        if self.name is not None:
            result["name"] = self.name
        if self.tool_call_id is not None:
            result["tool_call_id"] = self.tool_call_id
        if self.tool_calls is not None:
            result["tool_calls"] = self.tool_calls
        if self.metadata:
            result["metadata"] = self.metadata
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Message:
        """Create from dictionary."""
        return cls(
            role=data.get("role", "user"),
            content=data.get("content"),
            name=data.get("name"),
            tool_call_id=data.get("tool_call_id"),
            tool_calls=data.get("tool_calls"),
            metadata=data.get("metadata", {}),
        )

    # === OpenAI Format ===

    def to_openai_dict(self) -> dict[str, Any] | None:
        """Convert to OpenAI message format.

        Thinking blocks are converted to reasoning_content field
        (compatible with DeepSeek R1 / OpenAI o1).

        Returns:
            OpenAI-formatted message dict, or None if invalid.
        """
        if not self.role:
            return None

        result: dict[str, Any] = {"role": self.role}

        # Handle content
        if self.content is not None:
            if isinstance(self.content, str):
                result["content"] = self.content
            elif isinstance(self.content, list):
                openai_content = []
                thinking_parts = []

                for block in self.content:
                    if isinstance(block, dict):
                        block_type = block.get("type")
                        if block_type == "text":
                            openai_content.append(
                                {
                                    "type": "text",
                                    "text": block.get("text", ""),
                                }
                            )
                        elif block_type == "image_url":
                            openai_content.append(
                                {
                                    "type": "image_url",
                                    "image_url": block.get("image_url", {}),
                                }
                            )
                        elif block_type == "thinking":
                            # Collect thinking blocks for reasoning_content
                            thinking_text = block.get("thinking", "")
                            if thinking_text:
                                thinking_parts.append(thinking_text)
                        else:
                            openai_content.append(block)

                # Set reasoning_content if we have thinking blocks
                if thinking_parts:
                    result["reasoning_content"] = "\n\n".join(thinking_parts)

                # Set content - simplify if only one text block
                if len(openai_content) == 1 and openai_content[0].get("type") == "text":
                    result["content"] = openai_content[0].get("text", "")
                elif openai_content:
                    result["content"] = openai_content
                else:
                    result["content"] = None

        # Handle tool calls (assistant role)
        if self.tool_calls:
            result["tool_calls"] = self.tool_calls

        # Handle tool results (tool role)
        if self.role == "tool":
            if self.name:
                result["name"] = self.name
            if self.tool_call_id:
                result["tool_call_id"] = self.tool_call_id

        return result

    @classmethod
    def from_openai_dict(cls, data: dict[str, Any]) -> Message | None:
        """Create from OpenAI message format.

        Supports reasoning_content field from DeepSeek R1 and OpenAI o1 models.

        Args:
            data: OpenAI-formatted message dict.

        Returns:
            Message instance, or None if invalid.
        """
        role = data.get("role")
        if not role:
            return None

        content = data.get("content")
        reasoning_content = data.get("reasoning_content")  # DeepSeek R1 / o1
        internal_content: str | list[dict[str, Any]] | None = None
        blocks: list[dict[str, Any]] = []

        # Handle reasoning_content (thinking) from DeepSeek R1 / OpenAI o1
        if reasoning_content:
            blocks.append({
                "type": "thinking",
                "thinking": reasoning_content,
            })

        # Process regular content
        if content is not None:
            if isinstance(content, str):
                if blocks:
                    # Combine reasoning with content
                    blocks.append({"type": "text", "text": content})
                else:
                    internal_content = content
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        block_type = block.get("type")
                        if block_type == "text":
                            blocks.append(
                                {
                                    "type": "text",
                                    "text": block.get("text", ""),
                                }
                            )
                        elif block_type == "image_url":
                            blocks.append(
                                {
                                    "type": "image_url",
                                    "image_url": block.get("image_url", {}),
                                }
                            )
                        elif block_type == "thinking":
                            blocks.append(
                                {
                                    "type": "thinking",
                                    "thinking": block.get("thinking", ""),
                                }
                            )
                        else:
                            blocks.append(block)

        if blocks:
            internal_content = blocks

        return cls(
            role=role,
            content=internal_content,
            name=data.get("name"),
            tool_call_id=data.get("tool_call_id"),
            tool_calls=data.get("tool_calls"),
        )

    # === Anthropic Format ===

    def to_anthropic_block(self) -> dict[str, Any] | None:
        """Convert to Anthropic message format.

        Note: System messages return None (handled separately).
        Tool messages are converted to user messages with tool_result blocks.

        Returns:
            Anthropic-formatted message dict, or None if system message.
        """
        if not self.role or self.role == "system":
            return None

        # Handle tool role - convert to user message with tool_result
        if self.role == "tool":
            content = self.content
            return {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": self.tool_call_id or "",
                        "content": content
                        if isinstance(content, str)
                        else str(content),
                    }
                ],
            }

        result: dict[str, Any] = {"role": self.role}
        anthropic_content: list[dict[str, Any]] = []

        # Process content
        if self.content is not None:
            if isinstance(self.content, str):
                if self.content:
                    anthropic_content.append({"type": "text", "text": self.content})
            elif isinstance(self.content, list):
                for block in self.content:
                    if isinstance(block, dict):
                        block_type = block.get("type")
                        if block_type == "text":
                            text = block.get("text", "")
                            if text:
                                anthropic_content.append({"type": "text", "text": text})
                        elif block_type == "thinking":
                            thinking = block.get("thinking", "")
                            if thinking:
                                anthropic_content.append(
                                    {
                                        "type": "thinking",
                                        "thinking": thinking,
                                    }
                                )
                        elif block_type == "image":
                            anthropic_content.append(
                                {
                                    "type": "image",
                                    "source": block.get("source", {}),
                                }
                            )
                        else:
                            anthropic_content.append(block)

        # Process tool calls (convert to tool_use blocks)
        if self.tool_calls and self.role == "assistant":
            for tc in self.tool_calls:
                tool_use_block: dict[str, Any] = {
                    "type": "tool_use",
                    "id": tc.get("id", ""),
                    "name": tc.get("function", {}).get("name", ""),
                    "input": {},
                }
                args = tc.get("function", {}).get("arguments", "{}")
                if isinstance(args, str):
                    try:
                        tool_use_block["input"] = json.loads(args)
                    except json.JSONDecodeError:
                        tool_use_block["input"] = {"raw": args}
                else:
                    tool_use_block["input"] = args
                anthropic_content.append(tool_use_block)

        result["content"] = anthropic_content if anthropic_content else ""
        return result

    @classmethod
    def from_anthropic_block(cls, data: dict[str, Any]) -> Message | None:
        """Create from Anthropic message format.

        Args:
            data: Anthropic-formatted message dict.

        Returns:
            Message instance, or None if invalid.
        """
        role = data.get("role")
        if not role:
            return None

        content = data.get("content")

        if content is None:
            return cls(role=role)

        if isinstance(content, str):
            return cls(role=role, content=content)

        # Process content blocks
        internal_content: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []

        for block in content:
            if not isinstance(block, dict):
                continue

            block_type = block.get("type")

            if block_type == "text":
                internal_content.append(
                    {
                        "type": "text",
                        "text": block.get("text", ""),
                    }
                )
            elif block_type == "thinking":
                internal_content.append(
                    {
                        "type": "thinking",
                        "thinking": block.get("thinking", ""),
                    }
                )
            elif block_type == "tool_use":
                tool_calls.append(
                    {
                        "id": block.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": block.get("name", ""),
                            "arguments": json.dumps(block.get("input", {})),
                        },
                    }
                )
            elif block_type == "tool_result":
                internal_content.append(
                    {
                        "type": "text",
                        "text": f"[Tool Result: {block.get('content', '')}]",
                    }
                )
            elif block_type == "image":
                internal_content.append(
                    {
                        "type": "image",
                        "source": block.get("source", {}),
                    }
                )
            else:
                internal_content.append(block)

        # Simplify content if just one text block
        final_content: str | list[dict[str, Any]] | None = None
        if len(internal_content) == 1 and internal_content[0].get("type") == "text":
            final_content = internal_content[0].get("text", "")
        elif internal_content:
            final_content = internal_content

        return cls(
            role=role,
            content=final_content,
            tool_calls=tool_calls if tool_calls else None,
        )

    # === Google Format ===

    def to_google_part(self) -> dict[str, Any] | None:
        """Convert to Google/Gemini message format.

        Note: System messages return None (handled separately).
        Uses "model" instead of "assistant".
        Thinking blocks are converted to parts with thought: true flag.

        Returns:
            Google-formatted content dict, or None if system message.
        """
        if not self.role or self.role == "system":
            return None

        # Map roles
        google_role = "model" if self.role == "assistant" else "user"

        # Handle tool results - wrap in function_response
        if self.role == "tool":
            function_response: dict[str, Any] = {
                "name": self.name or "unknown",
                "response": {"result": self.content},
            }
            # Preserve tool_call_id for Google ADK compatibility
            if self.tool_call_id:
                function_response["id"] = self.tool_call_id
            return {
                "role": "user",
                "parts": [{"function_response": function_response}],
            }

        parts: list[dict[str, Any]] = []

        # Process content
        if self.content is not None:
            if isinstance(self.content, str):
                if self.content:
                    parts.append({"text": self.content})
            elif isinstance(self.content, list):
                for block in self.content:
                    if isinstance(block, dict):
                        block_type = block.get("type")
                        if block_type == "text":
                            text = block.get("text", "")
                            if text:
                                parts.append({"text": text})
                        elif block_type == "thinking":
                            thinking = block.get("thinking", "")
                            if thinking:
                                parts.append({"text": thinking, "thought": True})
                        elif block_type == "image":
                            source = block.get("source", {})
                            parts.append(
                                {
                                    "inline_data": {
                                        "mime_type": source.get(
                                            "media_type", "image/png"
                                        ),
                                        "data": source.get("data", ""),
                                    }
                                }
                            )
                        elif block_type == "image_url":
                            url = block.get("image_url", {}).get("url", "")
                            parts.append({"text": f"[Image: {url}]"})
                        else:
                            parts.append({"text": str(block)})

        # Process tool calls
        if self.tool_calls and self.role == "assistant":
            for tc in self.tool_calls:
                function_name = tc.get("function", {}).get("name", "")
                args_str = tc.get("function", {}).get("arguments", "{}")
                try:
                    args = (
                        json.loads(args_str) if isinstance(args_str, str) else args_str
                    )
                except json.JSONDecodeError:
                    args = {"raw": args_str}
                function_call: dict[str, Any] = {
                    "name": function_name,
                    "args": args,
                }
                # Preserve tool_call id for Google ADK compatibility
                if tc.get("id"):
                    function_call["id"] = tc["id"]
                parts.append({"function_call": function_call})

        return {"role": google_role, "parts": parts} if parts else None

    @classmethod
    def from_google_part(cls, data: dict[str, Any]) -> Message | None:
        """Create from Google/Gemini message format.

        Supports thought: true flag from Gemini thinking models.

        Args:
            data: Google-formatted content dict.

        Returns:
            Message instance, or None if invalid.
        """
        role = data.get("role")
        if not role:
            return None

        # Map roles
        internal_role: Literal["system", "user", "assistant", "tool"] = (
            "assistant" if role == "model" else "user"
        )

        parts = data.get("parts", [])
        if not parts:
            return cls(role=internal_role, content="")

        internal_content: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []

        for part in parts:
            if not isinstance(part, dict):
                continue

            if "text" in part:
                # Check for thought: true flag (Gemini thinking models)
                if part.get("thought"):
                    internal_content.append(
                        {
                            "type": "thinking",
                            "thinking": part["text"],
                        }
                    )
                else:
                    internal_content.append(
                        {
                            "type": "text",
                            "text": part["text"],
                        }
                    )
            elif "function_call" in part:
                fc = part["function_call"]
                # Use original id if present, otherwise generate one
                tool_call_id = fc.get("id") or f"call_{fc.get('name', 'unknown')}"
                tool_calls.append(
                    {
                        "id": tool_call_id,
                        "type": "function",
                        "function": {
                            "name": fc.get("name", ""),
                            "arguments": json.dumps(fc.get("args", {})),
                        },
                    }
                )
            elif "function_response" in part:
                fr = part["function_response"]
                response = fr.get("response", {})
                result = response.get("result", str(response))
                internal_content.append(
                    {
                        "type": "text",
                        "text": f"[Function Response: {fr.get('name', 'unknown')}] {result}",
                    }
                )
            elif "inline_data" in part:
                inline = part["inline_data"]
                internal_content.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": inline.get("mime_type", "image/png"),
                            "data": inline.get("data", ""),
                        },
                    }
                )

        # Simplify content if just one text block
        final_content: str | list[dict[str, Any]] | None = None
        if len(internal_content) == 1 and internal_content[0].get("type") == "text":
            final_content = internal_content[0].get("text", "")
        elif internal_content:
            final_content = internal_content

        return cls(
            role=internal_role,
            content=final_content,
            tool_calls=tool_calls if tool_calls else None,
        )


# === Batch Conversion Functions ===


def messages_to_openai(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert messages to OpenAI format.

    Args:
        messages: List of Message objects.

    Returns:
        List of OpenAI-formatted message dicts.
    """
    result = []
    for msg in messages:
        converted = msg.to_openai_dict()
        if converted:
            result.append(converted)
    return result


def messages_from_openai(data: list[dict[str, Any]]) -> list[Message]:
    """Create messages from OpenAI format.

    Args:
        data: List of OpenAI-formatted message dicts.

    Returns:
        List of Message objects.
    """
    result = []
    for item in data:
        msg = Message.from_openai_dict(item)
        if msg:
            result.append(msg)
    return result


def messages_to_anthropic(
    messages: list[Message],
) -> tuple[list[dict[str, Any]], str | None]:
    """Convert messages to Anthropic format.

    Extracts system messages and merges consecutive same-role messages.

    Args:
        messages: List of Message objects.

    Returns:
        Tuple of (messages, system_prompt).
    """
    result = []
    system_parts = []

    for msg in messages:
        if msg.role == "system":
            if isinstance(msg.content, str) and msg.content:
                system_parts.append(msg.content)
            continue

        converted = msg.to_anthropic_block()
        if converted:
            result.append(converted)

    # Merge consecutive messages with same role
    result = _merge_consecutive_roles(result)

    system_prompt = "\n\n".join(system_parts) if system_parts else None
    return result, system_prompt


def messages_from_anthropic(
    data: list[dict[str, Any]],
    system: str | None = None,
) -> list[Message]:
    """Create messages from Anthropic format.

    Args:
        data: List of Anthropic-formatted message dicts.
        system: System prompt (if any).

    Returns:
        List of Message objects.
    """
    result = []

    if system:
        result.append(Message(role="system", content=system))

    for item in data:
        msg = Message.from_anthropic_block(item)
        if msg:
            result.append(msg)

    return result


def messages_to_google(
    messages: list[Message],
) -> tuple[list[dict[str, Any]], str | None]:
    """Convert messages to Google/Gemini format.

    Extracts system messages as system_instruction.

    Args:
        messages: List of Message objects.

    Returns:
        Tuple of (contents, system_instruction).
    """
    result = []
    system_parts = []

    for msg in messages:
        if msg.role == "system":
            if isinstance(msg.content, str) and msg.content:
                system_parts.append(msg.content)
            continue

        converted = msg.to_google_part()
        if converted:
            result.append(converted)

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return result, system_instruction


def messages_from_google(
    data: list[dict[str, Any]],
    system_instruction: str | None = None,
) -> list[Message]:
    """Create messages from Google/Gemini format.

    Args:
        data: List of Google-formatted content dicts.
        system_instruction: System instruction (if any).

    Returns:
        List of Message objects.
    """
    result = []

    if system_instruction:
        result.append(Message(role="system", content=system_instruction))

    for item in data:
        parts = item.get("parts", [])

        # Check if this Content contains function_response parts
        # These need to be converted to separate tool messages
        function_responses = []
        other_parts = []
        for part in parts:
            if isinstance(part, dict) and "function_response" in part:
                function_responses.append(part["function_response"])
            else:
                other_parts.append(part)

        # Process function_responses as tool messages
        for fr in function_responses:
            response = fr.get("response", {})
            # Handle both {"result": ...} and direct content
            if isinstance(response, dict) and "result" in response:
                content = response["result"]
            else:
                content = str(response)
            if isinstance(content, dict):
                content = json.dumps(content)

            result.append(
                Message(
                    role="tool",
                    content=content,
                    name=fr.get("name"),
                    tool_call_id=fr.get("id"),
                )
            )

        # Process remaining parts as regular message
        if other_parts:
            modified_item = {**item, "parts": other_parts}
            msg = Message.from_google_part(modified_item)
            if msg:
                result.append(msg)

    return result


def _merge_consecutive_roles(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive messages with the same role.

    Anthropic requires alternating user/assistant roles.

    Args:
        messages: List of Anthropic-formatted messages.

    Returns:
        Merged messages list.
    """
    if not messages:
        return []

    result = []
    current_msg = None

    for msg in messages:
        if current_msg is None:
            current_msg = msg.copy()
            if isinstance(current_msg.get("content"), str):
                current_msg["content"] = [
                    {"type": "text", "text": current_msg["content"]}
                ]
            elif not isinstance(current_msg.get("content"), list):
                current_msg["content"] = []
            continue

        if msg.get("role") == current_msg.get("role"):
            # Merge content
            current_content = current_msg.get("content", [])
            if not isinstance(current_content, list):
                current_content = [{"type": "text", "text": str(current_content)}]

            msg_content = msg.get("content")
            if isinstance(msg_content, str):
                current_content.append({"type": "text", "text": msg_content})
            elif isinstance(msg_content, list):
                current_content.extend(msg_content)

            current_msg["content"] = current_content
        else:
            # Different role, push current and start new
            result.append(current_msg)
            current_msg = msg.copy()
            if isinstance(current_msg.get("content"), str):
                current_msg["content"] = [
                    {"type": "text", "text": current_msg["content"]}
                ]
            elif not isinstance(current_msg.get("content"), list):
                current_msg["content"] = []

    if current_msg:
        result.append(current_msg)

    return result


# === Legacy dict-based functions (for backward compatibility) ===


def to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert dict messages to OpenAI format (legacy compatibility)."""
    return messages_to_openai([Message.from_dict(m) for m in messages])


def from_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI format to dict messages (legacy compatibility)."""
    return [m.to_dict() for m in messages_from_openai(messages)]


def to_anthropic(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Convert dict messages to Anthropic format (legacy compatibility)."""
    return messages_to_anthropic([Message.from_dict(m) for m in messages])


def from_anthropic(
    messages: list[dict[str, Any]],
    system: str | None = None,
) -> list[dict[str, Any]]:
    """Convert Anthropic format to dict messages (legacy compatibility)."""
    return [m.to_dict() for m in messages_from_anthropic(messages, system)]


def to_google(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str | None]:
    """Convert dict messages to Google format (legacy compatibility)."""
    return messages_to_google([Message.from_dict(m) for m in messages])


def from_google(
    contents: list[dict[str, Any]],
    system_instruction: str | None = None,
) -> list[dict[str, Any]]:
    """Convert Google format to dict messages (legacy compatibility)."""
    return [m.to_dict() for m in messages_from_google(contents, system_instruction)]
