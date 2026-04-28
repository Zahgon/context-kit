"""Context module - Core dataclass for context management.

Provides a unified Context dataclass with compression operations:
- compress_by_rule: Rule-based compression (clear tool results / thinking blocks)
- compress_by_model: Model-based compression (LLM summarization)
- Format conversion (OpenAI, Anthropic, Google)

Aligned with Claude Context Editing API:
- clear_tool_uses_20250919: Clear old tool results
- clear_thinking_20251015: Clear old thinking blocks

Example:
    >>> from context_kit import Context
    >>> ctx = Context.from_openai(messages)
    >>> ctx = ctx.compress_by_rule(keep_tool_uses=3)
    >>> openai_messages = ctx.to_openai()
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from context_kit.message import (
    Message,
    messages_from_anthropic,
    messages_from_google,
    messages_from_openai,
    messages_to_anthropic,
    messages_to_google,
    messages_to_openai,
)
from context_kit.util import TokenBreakdown, estimate_tokens, estimate_tokens_by_type

if TYPE_CHECKING:
    from context_kit.llm import LLMCallable


@dataclass
class Context:
    """Core context dataclass with compression operations.

    Example:
        >>> ctx = Context.from_openai(messages)
        >>> ctx = ctx.compress_by_rule(keep_tool_uses=3)
        >>> messages = ctx.to_openai()
    """

    messages: list[Message] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.messages)

    def __repr__(self) -> str:
        return (
            f"Context(messages={len(self.messages)}, tokens~{self.estimate_tokens()})"
        )

    def estimate_tokens(
        self, method: Literal["auto", "tiktoken", "char"] = "auto"
    ) -> int:
        """Estimate token count."""
        return estimate_tokens(self.to_dict(), method=method)

    # === Compression Operations ===

    def _split_by_user_turns(self) -> tuple[list[Message], list[list[Message]]]:
        """Split messages into system messages and user-delimited turns.

        A turn ends when a user message is encountered.

        Returns:
            Tuple of (system_messages, turns).
        """
        pass

    def compress_by_rule(
        self,
        keep_tool_uses: int = 3,
        exclude_tools: list[str] | None = None,
        clear_thinking: bool = False,
        keep_thinking_turns: int = 1,
        memory_path: str | Path | None = None,
    ) -> Context:
        """Rule-based context compression aligned with Claude Context Editing API.

        Clears old tool results and optionally thinking blocks, replacing them
        with placeholders. Optionally archives cleared content to memory.

        Args:
            keep_tool_uses: Number of recent tool use/result pairs to keep.
            exclude_tools: Tool names to never clear (preserve full content).
            clear_thinking: Whether to clear thinking blocks.
            keep_thinking_turns: Number of recent assistant turns with thinking to keep.
            memory_path: If provided, archive cleared content to memory.
                        Uses same path format as get_memory_tools(memory_path).

        Returns:
            New Context with cleared tool results/thinking blocks.

        Example:
            >>> # Clear old tool results, keep last 3
            >>> ctx = ctx.compress_by_rule(keep_tool_uses=3)
            >>>
            >>> # Exclude specific tools from clearing
            >>> ctx = ctx.compress_by_rule(keep_tool_uses=3, exclude_tools=["read_file"])
            >>>
            >>> # Also clear thinking blocks
            >>> ctx = ctx.compress_by_rule(keep_tool_uses=3, clear_thinking=True)
            >>>
            >>> # Archive to memory (same path as get_memory_tools)
            >>> ctx = ctx.compress_by_rule(keep_tool_uses=3, memory_path="./agent_data")
        """
        pass

    async def compress_by_model(
        self,
        llm: LLMCallable,
        instruction: str | None = None,
        keep_recent: int = 3,
        keep_system: bool = True,
    ) -> Context:
        """Model-based context compression using LLM summarization.

        Uses an LLM to summarize older conversation turns while keeping
        recent turns intact. The summary is inserted as a system message.

        Args:
            llm: LLM callable (see context_kit.llm for adapters).
            instruction: Custom summarization instruction.
            keep_recent: Number of recent turns to keep intact.
            keep_system: Whether to preserve original system messages.

        Returns:
            New Context with summarized history.

        Example:
            >>> from context_kit.llm import from_litellm
            >>> llm = from_litellm(model="gpt-4o-mini")
            >>> ctx = await ctx.compress_by_model(llm, keep_recent=3)
        """
        pass

    # === Format Conversion ===

    def to_openai(self) -> list[dict[str, Any]]:
        """Convert to OpenAI format."""
        return messages_to_openai(self.messages)

    def to_anthropic(self) -> tuple[list[dict[str, Any]], str | None]:
        """Convert to Anthropic format. Returns (messages, system)."""
        return messages_to_anthropic(self.messages)

    def to_google(self) -> tuple[list[dict[str, Any]], str | None]:
        """Convert to Google format. Returns (contents, system_instruction)."""
        return messages_to_google(self.messages)

    def to_dict(self) -> list[dict[str, Any]]:
        """Convert to generic dict format."""
        return [msg.to_dict() for msg in self.messages]

    # === Factory Methods ===

    @classmethod
    def from_openai(cls, messages: list[dict[str, Any]]) -> Context:
        """Create from OpenAI format."""
        return cls(messages=messages_from_openai(messages))

    @classmethod
    def from_anthropic(
        cls, messages: list[dict[str, Any]], system: str | None = None
    ) -> Context:
        """Create from Anthropic format."""
        return cls(messages=messages_from_anthropic(messages, system))

    @classmethod
    def from_google(
        cls, contents: list[dict[str, Any]], system: str | None = None
    ) -> Context:
        """Create from Google format."""
        return cls(messages=messages_from_google(contents, system))

    @classmethod
    def from_dict(cls, messages: list[dict[str, Any]]) -> Context:
        """Create from dict format."""
        return cls(messages=[Message.from_dict(m) for m in messages])

    def add_message(
        self,
        role: Literal["system", "user", "assistant", "tool"],
        content: str | list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> Context:
        """Add a message and return new Context."""
        pass

    # === Display ===

    def get_token_breakdown(
        self,
        method: Literal["auto", "tiktoken", "char"] = "auto",
        image_tokens: int = 1000,
    ) -> TokenBreakdown:
        """Get token breakdown by content type.

        Args:
            method: Token estimation method.
            image_tokens: Fixed token estimate per image.

        Returns:
            TokenBreakdown with per-category token counts.
        """
        pass

    def display(
        self,
        max_tokens: int,
        *,
        console: Any | None = None,
        show_grid: bool = True,
        show_legend: bool = True,
    ) -> None:
        """Display context token usage visualization.

        Renders a visual representation of token usage by content type,
        similar to Claude Code's /context command.

        Args:
            max_tokens: Maximum token limit for percentage calculation.
            console: Rich Console to print to. Uses default if None.
            show_grid: Whether to show the visual grid.
            show_legend: Whether to show the category legend.

        Raises:
            ValueError: If max_tokens <= 0.

        Example:
            >>> ctx = Context.from_openai(messages)
            >>> ctx.display(max_tokens=128000)
        """
        pass

    def _render_token_grid(
        self,
        breakdown: TokenBreakdown,
        max_tokens: int,
        width: int = 50,
        rows: int = 2,
    ) -> Any:
        """Render visual grid of token usage."""
        pass

    def _render_legend(self, breakdown: TokenBreakdown, max_tokens: int) -> Any:
        """Render legend table."""
        pass
