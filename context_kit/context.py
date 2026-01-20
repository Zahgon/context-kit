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
        turns: list[list[Message]] = []
        current_turn: list[Message] = []
        system_messages: list[Message] = []

        for msg in self.messages:
            if msg.role == "system":
                system_messages.append(msg)
                continue
            current_turn.append(msg)
            if msg.role == "user":
                turns.append(current_turn)
                current_turn = []

        if current_turn:
            turns.append(current_turn)

        return system_messages, turns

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
        if not self.messages:
            return Context(messages=[])

        exclude_tools = exclude_tools or []
        result_messages: list[Message] = []
        cleared_count = 0
        archive_items: list[tuple[str, str]] = []  # (key, content)

        # Count tool messages to determine which to keep
        tool_indices: list[int] = []
        for i, msg in enumerate(self.messages):
            if msg.role == "tool":
                tool_indices.append(i)

        # Indices of tool messages to keep (most recent N)
        keep_indices = (
            set(tool_indices[-keep_tool_uses:]) if keep_tool_uses > 0 else set()
        )

        # Count assistant turns with thinking for clearing
        thinking_turn_indices: list[int] = []
        for i, msg in enumerate(self.messages):
            if msg.role == "assistant" and isinstance(msg.content, list):
                has_thinking = any(
                    isinstance(b, dict) and b.get("type") == "thinking"
                    for b in msg.content
                )
                if has_thinking:
                    thinking_turn_indices.append(i)

        # Indices of thinking turns to keep
        keep_thinking_indices = (
            set(thinking_turn_indices[-keep_thinking_turns:])
            if keep_thinking_turns > 0
            else set()
        )

        for i, msg in enumerate(self.messages):
            # Handle tool results
            if msg.role == "tool":
                tool_name = msg.name or "unknown"

                # Check if should be excluded or kept
                if tool_name in exclude_tools or i in keep_indices:
                    result_messages.append(msg)
                    continue

                # Clear this tool result
                cleared_count += 1
                original_content = (
                    msg.content if isinstance(msg.content, str) else str(msg.content)
                )

                if memory_path:
                    # Archive to memory
                    archive_key = f"tool_{cleared_count:03d}_{tool_name}"
                    archive_items.append((archive_key, original_content))
                    placeholder = f"[Tool result cleared. Use memory_read('/memories/{archive_key}.md') to retrieve.]"
                else:
                    placeholder = "[Tool result cleared]"

                cleared_msg = Message(
                    role=msg.role,
                    content=placeholder,
                    name=msg.name,
                    tool_call_id=msg.tool_call_id,
                    metadata={"cleared": True, "original_tool": tool_name},
                )
                result_messages.append(cleared_msg)
                continue

            # Handle thinking blocks
            if (
                clear_thinking
                and msg.role == "assistant"
                and isinstance(msg.content, list)
            ):
                if i not in keep_thinking_indices:
                    # Clear thinking blocks from this message
                    new_content = []
                    for block in msg.content:
                        if isinstance(block, dict) and block.get("type") == "thinking":
                            new_content.append(
                                {"type": "text", "text": "[Thinking cleared]"}
                            )
                        else:
                            new_content.append(block)

                    cleared_msg = Message(
                        role=msg.role,
                        content=new_content,
                        name=msg.name,
                        tool_call_id=msg.tool_call_id,
                        tool_calls=msg.tool_calls,
                        metadata={**msg.metadata, "thinking_cleared": True},
                    )
                    result_messages.append(cleared_msg)
                    continue

            # Keep other messages as-is
            result_messages.append(msg)

        # Archive to memory if path provided
        if memory_path and archive_items:
            from context_kit import memory

            config = memory.init(path=memory_path)
            for key, content in archive_items:
                archive_path = f"/memories/{key}.md"
                memory.create(archive_path, content, config=config)

        return Context(messages=result_messages)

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
        from context_kit.llm import call_llm

        if not self.messages:
            return Context(messages=[])

        system_messages, turns = self._split_by_user_turns()

        # Not enough turns to compress
        if len(turns) <= keep_recent:
            return Context(messages=list(self.messages))

        # Split into old and recent turns
        old_turns = turns[:-keep_recent] if keep_recent > 0 else turns
        recent_turns = turns[-keep_recent:] if keep_recent > 0 else []

        old_messages = [msg for turn in old_turns for msg in turn]
        recent_messages = [msg for turn in recent_turns for msg in turn]

        if not old_messages:
            return Context(messages=list(self.messages))

        # Build text to summarize
        text_parts = []
        for msg in old_messages:
            content = msg.content
            if isinstance(content, str):
                text_parts.append(f"{msg.role}: {content}")
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(f"{msg.role}: {block.get('text', '')}")

        if instruction is None:
            instruction = "Preserve: key decisions, unresolved issues. Discard: exploratory attempts."

        prompt = f"""Summarize concisely.
{instruction}

Conversation:
{chr(10).join(text_parts)}

Summary:"""

        summary = await call_llm(llm, prompt)

        summary_msg = Message(
            role="system",
            content=f"[Previous conversation summary]\n{summary}",
            metadata={"is_summary": True},
        )

        # Build result
        result_messages: list[Message] = []
        if keep_system:
            result_messages.extend(system_messages)
        result_messages.append(summary_msg)
        result_messages.extend(recent_messages)

        return Context(messages=result_messages)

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
        new_msg = Message(role=role, content=content, **kwargs)
        return Context(messages=self.messages + [new_msg])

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
        return estimate_tokens_by_type(
            self.to_dict(), method=method, image_tokens=image_tokens
        )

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
        from rich.console import Console

        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        if console is None:
            console = Console()

        # Handle empty context
        if not self.messages:
            console.print("[dim]Empty context (0 tokens)[/dim]")
            return

        # Get breakdown
        breakdown = self.get_token_breakdown()
        used = breakdown.total
        pct_used = (used / max_tokens) * 100

        def fmt_k(n: int) -> str:
            """Format number as 'X.Xk' (thousands with 1 decimal)."""
            return f"{n / 1000:.1f}k"

        # Header with status color
        if pct_used < 75:
            status_color = "green"
        elif pct_used < 90:
            status_color = "yellow"
        else:
            status_color = "red"

        header = (
            f"[bold]Context Usage[/bold] "
            f"({fmt_k(used)} / {fmt_k(max_tokens)} tokens - "
            f"[{status_color}]{pct_used:.1f}%[/{status_color}])"
        )

        if used > max_tokens:
            overflow = used - max_tokens
            header += f" [red bold]OVERFLOW: +{fmt_k(overflow)}[/red bold]"

        console.print(header)

        # Grid
        if show_grid:
            grid = self._render_token_grid(breakdown, max_tokens)
            console.print(grid)

        # Legend
        if show_legend:
            legend = self._render_legend(breakdown, max_tokens)
            console.print(legend)

    def _render_token_grid(
        self,
        breakdown: TokenBreakdown,
        max_tokens: int,
        width: int = 50,
        rows: int = 2,
    ) -> Any:
        """Render visual grid of token usage."""
        from rich.text import Text

        total_cells = width * rows
        # Use max of total or max_tokens for cell calculation
        divisor = max(breakdown.total, max_tokens)

        categories = [
            (breakdown.text, "cyan"),
            (breakdown.thinking, "magenta"),
            (breakdown.tool_calls, "yellow"),
            (breakdown.tool_results, "green"),
            (breakdown.images, "blue"),
        ]

        # Calculate cells per category
        cells: list[str] = []
        for count, color in categories:
            n_cells = round((count / divisor) * total_cells) if divisor > 0 else 0
            cells.extend([color] * n_cells)

        # Fill remaining with dim (available space)
        available_cells = total_cells - len(cells)
        if available_cells > 0:
            cells.extend(["dim"] * available_cells)
        elif available_cells < 0:
            # Truncate if overflow (shouldn't happen often)
            cells = cells[:total_cells]

        # Build text with newlines
        text = Text()
        for i, color in enumerate(cells):
            char = "\u25a0" if color != "dim" else "\u25a1"  # ■ or □
            text.append(char, style=color)
            if (i + 1) % width == 0 and i < len(cells) - 1:
                text.append("\n")

        return text

    def _render_legend(self, breakdown: TokenBreakdown, max_tokens: int) -> Any:
        """Render legend table."""
        from rich.table import Table

        def fmt_k(n: int) -> str:
            """Format number as 'X.Xk' (thousands with 1 decimal)."""
            return f"{n / 1000:.1f}k"

        table = Table(show_header=False, box=None, padding=(0, 2))
        table.add_column(width=30)
        table.add_column(width=30)

        categories = [
            ("text", breakdown.text, "cyan"),
            ("thinking", breakdown.thinking, "magenta"),
            ("tool_calls", breakdown.tool_calls, "yellow"),
            ("tool_results", breakdown.tool_results, "green"),
            ("images", breakdown.images, "blue"),
        ]

        available = max(0, max_tokens - breakdown.total)

        # Build items list (only categories with tokens > 0)
        items: list[str] = []
        for name, count, color in categories:
            if count > 0:
                pct = (count / max_tokens) * 100 if max_tokens > 0 else 0
                items.append(
                    f"[{color}]\u25a0[/{color}] {name}: {fmt_k(count)} ({pct:.1f}%)"
                )

        # Add available space
        if available > 0:
            pct = (available / max_tokens) * 100
            items.append(
                f"[dim]\u25a1[/dim] available: {fmt_k(available)} ({pct:.1f}%)"
            )

        # Arrange in 2-column layout
        for i in range(0, len(items), 2):
            col1 = items[i] if i < len(items) else ""
            col2 = items[i + 1] if i + 1 < len(items) else ""
            table.add_row(col1, col2)

        return table
