"""Tests for util module."""

import unittest
from context_kit.util import (
    TokenBreakdown,
    _char_based_estimate,
    _try_tiktoken_estimate,
    estimate_tokens,
    estimate_tokens_by_type,
)


class TestCharBasedEstimate(unittest.TestCase):
    """Test character-based token estimation."""

    def test_empty_string(self):
        """Test empty string returns 1."""
        self.assertEqual(_char_based_estimate(""), 1)

    def test_short_string(self):
        """Test short string estimation."""
        # 3 chars should return 1 (3 // 4 = 0, max(1, 0) = 1)
        self.assertEqual(_char_based_estimate("abc"), 1)

    def test_typical_string(self):
        """Test typical string estimation (~4 chars per token)."""
        # 100 chars should return 25 tokens
        text = "a" * 100
        self.assertEqual(_char_based_estimate(text), 25)

    def test_long_string(self):
        """Test longer string estimation."""
        text = "a" * 400
        self.assertEqual(_char_based_estimate(text), 100)


class TestTryTiktokenEstimate(unittest.TestCase):
    """Test tiktoken-based token estimation."""

    def test_returns_int_or_none(self):
        """Test return type is int or None (depending on tiktoken availability)."""
        result = _try_tiktoken_estimate("Hello world")
        self.assertTrue(result is None or isinstance(result, int))

    def test_with_model_fallback(self):
        """Test with unknown model falls back to cl100k_base."""
        result = _try_tiktoken_estimate("Hello", model="unknown-model-xyz")
        # Should still work (fallback to cl100k_base) or return None if no tiktoken
        self.assertTrue(result is None or isinstance(result, int))


class TestEstimateTokens(unittest.TestCase):
    """Test the main estimate_tokens function."""

    def test_string_input(self):
        """Test with string input."""
        tokens = estimate_tokens("Hello, how are you?")
        self.assertGreater(tokens, 0)

    def test_messages_input(self):
        """Test with message list input."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        tokens = estimate_tokens(messages)
        self.assertGreater(tokens, 0)

    def test_messages_with_content_blocks(self):
        """Test with content blocks (multimodal format)."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                ],
            },
        ]
        tokens = estimate_tokens(messages)
        self.assertGreater(tokens, 0)

    def test_messages_with_tool_calls(self):
        """Test with tool calls."""
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "1", "function": {"name": "search", "arguments": "{}"}}
                ],
            },
        ]
        tokens = estimate_tokens(messages)
        self.assertGreater(tokens, 0)

    def test_method_char(self):
        """Test char method."""
        text = "a" * 100
        tokens = estimate_tokens(text, method="char")
        self.assertEqual(tokens, 25)

    def test_method_auto(self):
        """Test auto method (default)."""
        tokens = estimate_tokens("Hello world", method="auto")
        self.assertGreater(tokens, 0)

    def test_method_tiktoken_without_library(self):
        """Test tiktoken method raises ImportError if not installed."""
        # This test behavior depends on whether tiktoken is installed
        try:
            tokens = estimate_tokens("Hello", method="tiktoken")
            # If we get here, tiktoken is installed
            self.assertGreater(tokens, 0)
        except ImportError as e:
            self.assertIn("tiktoken", str(e))

    def test_empty_messages(self):
        """Test with empty message list."""
        tokens = estimate_tokens([])
        self.assertGreaterEqual(tokens, 0)

    def test_messages_with_none_content(self):
        """Test messages where content is None."""
        messages = [
            {"role": "assistant", "content": None},
        ]
        tokens = estimate_tokens(messages)
        self.assertGreaterEqual(tokens, 0)


class TestTokenBreakdown(unittest.TestCase):
    """Test TokenBreakdown dataclass."""

    def test_default_values(self):
        """Test default values are all zero."""
        breakdown = TokenBreakdown()
        self.assertEqual(breakdown.text, 0)
        self.assertEqual(breakdown.thinking, 0)
        self.assertEqual(breakdown.tool_calls, 0)
        self.assertEqual(breakdown.tool_results, 0)
        self.assertEqual(breakdown.images, 0)

    def test_total_property(self):
        """Test total property sums all categories."""
        breakdown = TokenBreakdown(
            text=100,
            thinking=50,
            tool_calls=25,
            tool_results=15,
            images=10,
        )
        self.assertEqual(breakdown.total, 200)

    def test_as_dict(self):
        """Test as_dict method."""
        breakdown = TokenBreakdown(text=100, thinking=50)
        d = breakdown.as_dict()
        self.assertEqual(d["text"], 100)
        self.assertEqual(d["thinking"], 50)
        self.assertEqual(d["tool_calls"], 0)
        self.assertEqual(d["total"], 150)


class TestEstimateTokensByType(unittest.TestCase):
    """Test estimate_tokens_by_type function."""

    def test_text_only(self):
        """Test messages with only text content."""
        messages = [
            {"role": "user", "content": "Hello world"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        breakdown = estimate_tokens_by_type(messages)
        self.assertGreater(breakdown.text, 0)
        self.assertEqual(breakdown.thinking, 0)
        self.assertEqual(breakdown.tool_calls, 0)
        self.assertEqual(breakdown.tool_results, 0)
        self.assertEqual(breakdown.images, 0)

    def test_with_thinking_blocks(self):
        """Test messages with thinking blocks."""
        messages = [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Let me think about this..."},
                    {"type": "text", "text": "Here is my answer"},
                ],
            },
        ]
        breakdown = estimate_tokens_by_type(messages)
        self.assertGreater(breakdown.thinking, 0)
        self.assertGreater(breakdown.text, 0)

    def test_with_tool_calls(self):
        """Test messages with tool calls."""
        messages = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": '{"query": "test"}',
                        },
                    }
                ],
            },
        ]
        breakdown = estimate_tokens_by_type(messages)
        self.assertGreater(breakdown.tool_calls, 0)
        self.assertEqual(breakdown.text, 0)

    def test_with_tool_results(self):
        """Test tool result messages."""
        messages = [
            {
                "role": "tool",
                "content": "Search results: found 10 items...",
                "name": "search",
                "tool_call_id": "call_1",
            },
        ]
        breakdown = estimate_tokens_by_type(messages)
        self.assertGreater(breakdown.tool_results, 0)
        self.assertEqual(breakdown.text, 0)

    def test_with_images(self):
        """Test messages with images."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"data": "base64..."}},
                    {"type": "text", "text": "What is this?"},
                ],
            },
        ]
        breakdown = estimate_tokens_by_type(messages, image_tokens=500)
        self.assertEqual(breakdown.images, 500)
        self.assertGreater(breakdown.text, 0)

    def test_custom_image_tokens(self):
        """Test custom image token value."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "https://..."}},
                ],
            },
        ]
        breakdown = estimate_tokens_by_type(messages, image_tokens=2000)
        self.assertEqual(breakdown.images, 2000)

    def test_empty_messages(self):
        """Test empty message list."""
        breakdown = estimate_tokens_by_type([])
        self.assertEqual(breakdown.total, 0)

    def test_mixed_content_types(self):
        """Test messages with all content types."""
        messages = [
            {"role": "system", "content": "You are helpful."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at this:"},
                    {"type": "image", "source": {}},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Analyzing..."},
                    {"type": "text", "text": "I see an image."},
                ],
                "tool_calls": [
                    {"id": "1", "function": {"name": "analyze", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "content": "Analysis complete."},
        ]
        breakdown = estimate_tokens_by_type(messages)
        self.assertGreater(breakdown.text, 0)
        self.assertGreater(breakdown.thinking, 0)
        self.assertGreater(breakdown.tool_calls, 0)
        self.assertGreater(breakdown.tool_results, 0)
        self.assertGreater(breakdown.images, 0)
        self.assertGreater(breakdown.total, 0)


if __name__ == "__main__":
    unittest.main()
