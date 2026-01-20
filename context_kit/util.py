"""Utility functions for context-kit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass
class TokenBreakdown:
    """Token breakdown by content type.

    Attributes:
        text: Tokens from text content (strings and text blocks).
        thinking: Tokens from thinking blocks.
        tool_calls: Tokens from tool call definitions.
        tool_results: Tokens from tool result messages.
        images: Estimated tokens for images.
    """

    text: int = 0
    thinking: int = 0
    tool_calls: int = 0
    tool_results: int = 0
    images: int = 0

    @property
    def total(self) -> int:
        """Total token count across all categories."""
        return (
            self.text
            + self.thinking
            + self.tool_calls
            + self.tool_results
            + self.images
        )

    def as_dict(self) -> dict[str, int]:
        """Return breakdown as dictionary."""
        return {
            "text": self.text,
            "thinking": self.thinking,
            "tool_calls": self.tool_calls,
            "tool_results": self.tool_results,
            "images": self.images,
            "total": self.total,
        }


def _char_based_estimate(text: str) -> int:
    """Estimate tokens using character count (~4 chars/token for English)."""
    return max(1, len(text) // 4)


def _try_tiktoken_estimate(text: str, model: str = "gpt-4") -> int | None:
    """Try to estimate tokens using tiktoken if available."""
    try:
        import tiktoken

        try:
            encoding = tiktoken.encoding_for_model(model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except ImportError:
        return None


def estimate_tokens(
    messages: list[dict[str, Any]] | str,
    method: Literal["auto", "tiktoken", "char"] = "auto",
    model: str = "gpt-4",
) -> int:
    """Estimate token count for messages or text.

    Args:
        messages: List of message dicts or a string.
        method: 'auto' (tiktoken if available), 'tiktoken', or 'char'.
        model: Model name for tiktoken encoding.

    Returns:
        Estimated token count.
    """
    # Convert messages to text
    if isinstance(messages, list):
        text_parts = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                text_parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    text_parts.append(str(tc))
        text = "\n".join(text_parts)
    else:
        text = messages

    if method == "tiktoken":
        result = _try_tiktoken_estimate(text, model)
        if result is None:
            raise ImportError("tiktoken not installed. pip install tiktoken")
        return result
    elif method == "char":
        return _char_based_estimate(text)
    else:  # auto
        result = _try_tiktoken_estimate(text, model)
        return result if result is not None else _char_based_estimate(text)


def _estimate_single(
    text: str,
    method: Literal["auto", "tiktoken", "char"],
    model: str = "gpt-4",
) -> int:
    """Estimate tokens for a single string."""
    if not text:
        return 0
    if method == "char":
        return _char_based_estimate(text)
    elif method == "tiktoken":
        result = _try_tiktoken_estimate(text, model)
        if result is None:
            raise ImportError("tiktoken not installed")
        return result
    else:  # auto
        result = _try_tiktoken_estimate(text, model)
        return result if result is not None else _char_based_estimate(text)


def estimate_tokens_by_type(
    messages: list[dict[str, Any]],
    method: Literal["auto", "tiktoken", "char"] = "auto",
    model: str = "gpt-4",
    image_tokens: int = 1000,
) -> TokenBreakdown:
    """Estimate tokens by content type.

    Categorizes token usage by: text, thinking, tool_calls, tool_results, images.

    Args:
        messages: List of message dicts.
        method: Token estimation method ('auto', 'tiktoken', or 'char').
        model: Model name for tiktoken encoding.
        image_tokens: Fixed token estimate per image (default 1000).

    Returns:
        TokenBreakdown with per-category token counts.

    Example:
        >>> messages = [{"role": "user", "content": "Hello"}]
        >>> breakdown = estimate_tokens_by_type(messages)
        >>> print(breakdown.text, breakdown.total)
    """
    breakdown = TokenBreakdown()

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")

        # Tool results: role == "tool"
        if role == "tool":
            if isinstance(content, str):
                breakdown.tool_results += _estimate_single(content, method, model)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        breakdown.tool_results += _estimate_single(
                            block.get("text", ""), method, model
                        )
            continue

        # Process content
        if isinstance(content, str):
            breakdown.text += _estimate_single(content, method, model)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_type = block.get("type")

                if block_type == "text":
                    breakdown.text += _estimate_single(
                        block.get("text", ""), method, model
                    )
                elif block_type == "thinking":
                    breakdown.thinking += _estimate_single(
                        block.get("thinking", ""), method, model
                    )
                elif block_type in ("image", "image_url"):
                    breakdown.images += image_tokens

        # Tool calls on assistant messages
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                breakdown.tool_calls += _estimate_single(str(tc), method, model)

    return breakdown
