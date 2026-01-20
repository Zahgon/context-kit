"""Tests for context module."""

import tempfile
import unittest
from io import StringIO

from rich.console import Console

from context_kit.context import Context
from context_kit.message import Message
from context_kit.util import TokenBreakdown


class TestMessage(unittest.TestCase):
    """Test Message dataclass."""

    def test_message_creation(self):
        """Test creating a basic message."""
        msg = Message(role="user", content="Hello")
        self.assertEqual(msg.role, "user")
        self.assertEqual(msg.content, "Hello")
        self.assertIsNone(msg.name)
        self.assertIsNone(msg.tool_call_id)
        self.assertIsNone(msg.tool_calls)
        self.assertEqual(msg.metadata, {})

    def test_message_to_dict(self):
        """Test converting message to dictionary."""
        msg = Message(
            role="assistant",
            content="Hi there",
            metadata={"test": True},
        )
        d = msg.to_dict()
        self.assertEqual(d["role"], "assistant")
        self.assertEqual(d["content"], "Hi there")
        self.assertEqual(d["metadata"], {"test": True})
        self.assertNotIn("name", d)  # None values not included
        self.assertNotIn("tool_call_id", d)

    def test_message_from_dict(self):
        """Test creating message from dictionary."""
        d = {
            "role": "tool",
            "content": "result",
            "name": "my_tool",
            "tool_call_id": "call_123",
        }
        msg = Message.from_dict(d)
        self.assertEqual(msg.role, "tool")
        self.assertEqual(msg.content, "result")
        self.assertEqual(msg.name, "my_tool")
        self.assertEqual(msg.tool_call_id, "call_123")

    def test_message_with_tool_calls(self):
        """Test message with tool calls."""
        tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "search", "arguments": "{}"},
            }
        ]
        msg = Message(role="assistant", content=None, tool_calls=tool_calls)
        d = msg.to_dict()
        self.assertEqual(d["tool_calls"], tool_calls)


class TestContext(unittest.TestCase):
    """Test Context dataclass."""

    def setUp(self):
        """Set up test fixtures."""
        self.sample_messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "I'm doing well."},
        ]

    def test_context_from_dict(self):
        """Test creating context from dict."""
        ctx = Context.from_dict(self.sample_messages)
        self.assertEqual(len(ctx), 5)
        self.assertEqual(ctx.messages[0].role, "system")
        self.assertEqual(ctx.messages[1].content, "Hello")

    def test_context_to_dict(self):
        """Test converting context to dict."""
        ctx = Context.from_dict(self.sample_messages)
        d = ctx.to_dict()
        self.assertEqual(len(d), 5)
        self.assertEqual(d[0]["role"], "system")

    def test_context_len(self):
        """Test context length."""
        ctx = Context.from_dict(self.sample_messages)
        self.assertEqual(len(ctx), 5)

    def test_context_estimate_tokens(self):
        """Test token estimation."""
        ctx = Context.from_dict(self.sample_messages)
        tokens = ctx.estimate_tokens()
        self.assertGreater(tokens, 0)

    def test_context_add_message(self):
        """Test adding a message."""
        ctx = Context.from_dict(self.sample_messages)
        new_ctx = ctx.add_message("user", "New message")
        self.assertEqual(len(new_ctx), 6)
        self.assertEqual(new_ctx.messages[-1].content, "New message")
        # Original unchanged
        self.assertEqual(len(ctx), 5)

    def test_context_repr(self):
        """Test context string representation."""
        ctx = Context.from_dict(self.sample_messages)
        r = repr(ctx)
        self.assertIn("Context", r)
        self.assertIn("messages=5", r)
        self.assertIn("tokens", r)


class TestContextFormatConversion(unittest.TestCase):
    """Test format conversion methods."""

    def setUp(self):
        """Set up test fixtures."""
        self.sample_messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ]

    def test_to_openai(self):
        """Test conversion to OpenAI format."""
        ctx = Context.from_dict(self.sample_messages)
        openai_msgs = ctx.to_openai()
        self.assertEqual(len(openai_msgs), 3)
        self.assertEqual(openai_msgs[0]["role"], "system")

    def test_to_anthropic(self):
        """Test conversion to Anthropic format."""
        ctx = Context.from_dict(self.sample_messages)
        msgs, system = ctx.to_anthropic()
        # System message extracted
        self.assertIsNotNone(system)
        self.assertIn("helpful", system)
        # Remaining messages
        self.assertGreater(len(msgs), 0)

    def test_to_google(self):
        """Test conversion to Google format."""
        ctx = Context.from_dict(self.sample_messages)
        contents, system = ctx.to_google()
        # System instruction extracted
        self.assertIsNotNone(system)
        # Contents should have model/user roles
        self.assertGreater(len(contents), 0)

    def test_from_openai(self):
        """Test creating context from OpenAI format."""
        openai_msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ]
        ctx = Context.from_openai(openai_msgs)
        self.assertEqual(len(ctx), 2)


class TestCompressByRuleToolClearing(unittest.TestCase):
    """Test compress_by_rule for tool result clearing."""

    def setUp(self):
        """Set up test fixtures with tool calls."""
        self.messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Read file1"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Content of file1...",
                "name": "read_file",
                "tool_call_id": "call_1",
            },
            {"role": "assistant", "content": "I read file1."},
            {"role": "user", "content": "Read file2"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Content of file2...",
                "name": "read_file",
                "tool_call_id": "call_2",
            },
            {"role": "assistant", "content": "I read file2."},
            {"role": "user", "content": "Search for pattern"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {"name": "grep", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "content": "Search results...",
                "name": "grep",
                "tool_call_id": "call_3",
            },
            {"role": "assistant", "content": "Found matches."},
        ]

    def test_clear_old_tool_results(self):
        """Test clearing old tool results."""
        ctx = Context.from_dict(self.messages)
        compressed = ctx.compress_by_rule(keep_tool_uses=1)

        # Count tool messages with cleared content
        cleared_count = sum(
            1
            for m in compressed.messages
            if m.role == "tool" and m.metadata.get("cleared")
        )
        self.assertEqual(cleared_count, 2)  # First 2 tools cleared

        # Last tool should be intact
        tool_msgs = [m for m in compressed.messages if m.role == "tool"]
        self.assertEqual(tool_msgs[-1].content, "Search results...")

    def test_exclude_tools(self):
        """Test excluding specific tools from clearing."""
        ctx = Context.from_dict(self.messages)
        compressed = ctx.compress_by_rule(keep_tool_uses=1, exclude_tools=["read_file"])

        # read_file tools should not be cleared
        for msg in compressed.messages:
            if msg.role == "tool" and msg.name == "read_file":
                self.assertNotIn("cleared", msg.metadata)

    def test_keep_all_tool_uses(self):
        """Test keeping all tool uses with high keep value."""
        ctx = Context.from_dict(self.messages)
        compressed = ctx.compress_by_rule(keep_tool_uses=10)

        # No tools should be cleared
        cleared_count = sum(
            1
            for m in compressed.messages
            if m.role == "tool" and m.metadata.get("cleared")
        )
        self.assertEqual(cleared_count, 0)

    def test_placeholder_without_memory(self):
        """Test placeholder text when no memory path."""
        ctx = Context.from_dict(self.messages)
        compressed = ctx.compress_by_rule(keep_tool_uses=1)

        cleared_tools = [m for m in compressed.messages if m.metadata.get("cleared")]
        for tool in cleared_tools:
            self.assertEqual(tool.content, "[Tool result cleared]")

    def test_placeholder_with_memory(self):
        """Test placeholder with memory archiving."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ctx = Context.from_dict(self.messages)
            compressed = ctx.compress_by_rule(keep_tool_uses=1, memory_path=tmpdir)

            cleared_tools = [
                m for m in compressed.messages if m.metadata.get("cleared")
            ]
            for tool in cleared_tools:
                self.assertIn("memory_read", tool.content)
                self.assertIn("/memories/", tool.content)


class TestCompressByRuleThinkingClearing(unittest.TestCase):
    """Test compress_by_rule for thinking block clearing."""

    def setUp(self):
        """Set up test fixtures with thinking blocks."""
        self.messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Question 1"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Let me think about Q1..."},
                    {"type": "text", "text": "Answer 1"},
                ],
            },
            {"role": "user", "content": "Question 2"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Let me think about Q2..."},
                    {"type": "text", "text": "Answer 2"},
                ],
            },
            {"role": "user", "content": "Question 3"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Let me think about Q3..."},
                    {"type": "text", "text": "Answer 3"},
                ],
            },
        ]

    def test_clear_thinking_blocks(self):
        """Test clearing thinking blocks."""
        ctx = Context.from_dict(self.messages)
        compressed = ctx.compress_by_rule(
            keep_tool_uses=10,  # Don't clear tools
            clear_thinking=True,
            keep_thinking_turns=1,
        )

        # First 2 assistant messages should have thinking cleared
        assistant_msgs = [m for m in compressed.messages if m.role == "assistant"]

        # First two should be cleared
        for msg in assistant_msgs[:2]:
            has_thinking_cleared = any(
                isinstance(b, dict) and b.get("text") == "[Thinking cleared]"
                for b in msg.content
            )
            self.assertTrue(has_thinking_cleared)

        # Last one should be intact
        last_msg = assistant_msgs[-1]
        has_original_thinking = any(
            isinstance(b, dict) and b.get("type") == "thinking"
            for b in last_msg.content
        )
        self.assertTrue(has_original_thinking)

    def test_no_thinking_clear_by_default(self):
        """Test thinking blocks are not cleared by default."""
        ctx = Context.from_dict(self.messages)
        compressed = ctx.compress_by_rule(keep_tool_uses=10)

        # All thinking should be intact
        for msg in compressed.messages:
            if msg.role == "assistant":
                self.assertNotIn("thinking_cleared", msg.metadata)


class TestContextDisplay(unittest.TestCase):
    """Test Context.display() method."""

    def test_display_basic(self):
        """Test basic display output."""
        ctx = Context.from_dict(
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
            ]
        )
        # Capture output
        output = StringIO()
        console = Console(file=output, force_terminal=True)
        ctx.display(max_tokens=1000, console=console)

        result = output.getvalue()
        self.assertIn("Context Usage", result)
        self.assertIn("tokens", result)

    def test_display_empty_context(self):
        """Test display with empty context."""
        ctx = Context()
        output = StringIO()
        console = Console(file=output, force_terminal=True)
        ctx.display(max_tokens=1000, console=console)

        self.assertIn("Empty context", output.getvalue())

    def test_display_zero_max_tokens_raises(self):
        """Test that zero max_tokens raises ValueError."""
        ctx = Context.from_dict([{"role": "user", "content": "Hi"}])
        with self.assertRaises(ValueError):
            ctx.display(max_tokens=0)

    def test_display_negative_max_tokens_raises(self):
        """Test that negative max_tokens raises ValueError."""
        ctx = Context.from_dict([{"role": "user", "content": "Hi"}])
        with self.assertRaises(ValueError):
            ctx.display(max_tokens=-100)

    def test_display_overflow(self):
        """Test display when tokens exceed max."""
        # Create context with many messages
        messages = [{"role": "user", "content": "x" * 1000}] * 10
        ctx = Context.from_dict(messages)

        output = StringIO()
        console = Console(file=output, force_terminal=True)
        ctx.display(max_tokens=100, console=console)

        self.assertIn("OVERFLOW", output.getvalue())

    def test_display_with_all_categories(self):
        """Test display with all content types."""
        messages = [
            {"role": "system", "content": "System prompt"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Question"},
                    {"type": "image", "source": {}},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Thinking..."},
                    {"type": "text", "text": "Answer"},
                ],
                "tool_calls": [
                    {"id": "1", "function": {"name": "test", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "content": "Result"},
        ]
        ctx = Context.from_dict(messages)

        output = StringIO()
        console = Console(file=output, force_terminal=True)
        ctx.display(max_tokens=10000, console=console)

        result = output.getvalue()
        # Should have legend items for categories with tokens
        self.assertIn("text", result)

    def test_display_without_grid(self):
        """Test display with show_grid=False."""
        ctx = Context.from_dict([{"role": "user", "content": "Hello"}])
        output = StringIO()
        console = Console(file=output, force_terminal=True)
        ctx.display(max_tokens=1000, console=console, show_grid=False)

        result = output.getvalue()
        self.assertIn("Context Usage", result)

    def test_display_without_legend(self):
        """Test display with show_legend=False."""
        ctx = Context.from_dict([{"role": "user", "content": "Hello"}])
        output = StringIO()
        console = Console(file=output, force_terminal=True)
        ctx.display(max_tokens=1000, console=console, show_legend=False)

        result = output.getvalue()
        self.assertIn("Context Usage", result)


class TestContextGetTokenBreakdown(unittest.TestCase):
    """Test Context.get_token_breakdown() method."""

    def test_get_token_breakdown_basic(self):
        """Test basic token breakdown."""
        ctx = Context.from_dict(
            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
            ]
        )
        breakdown = ctx.get_token_breakdown()

        self.assertIsInstance(breakdown, TokenBreakdown)
        self.assertGreater(breakdown.text, 0)
        self.assertEqual(breakdown.total, breakdown.text)

    def test_get_token_breakdown_with_tool_results(self):
        """Test breakdown includes tool results."""
        ctx = Context.from_dict(
            [
                {"role": "tool", "content": "Tool output here..."},
            ]
        )
        breakdown = ctx.get_token_breakdown()

        self.assertGreater(breakdown.tool_results, 0)
        self.assertEqual(breakdown.text, 0)


if __name__ == "__main__":
    unittest.main()
