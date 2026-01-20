"""Tests for message module."""

import unittest

from context_kit.message import (
    Message,
    _merge_consecutive_roles,
    from_anthropic,
    from_google,
    from_openai,
    messages_from_anthropic,
    messages_from_google,
    messages_from_openai,
    messages_to_anthropic,
    messages_to_google,
    messages_to_openai,
    to_anthropic,
    to_google,
    to_openai,
)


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
        self.assertNotIn("name", d)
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


class TestMessageToOpenAI(unittest.TestCase):
    """Test Message.to_openai_dict() method."""

    def test_basic_message(self):
        """Test basic message conversion."""
        msg = Message(role="user", content="Hello")
        result = msg.to_openai_dict()
        self.assertEqual(result["role"], "user")
        self.assertEqual(result["content"], "Hello")

    def test_with_tool_calls(self):
        """Test message with tool calls."""
        tool_calls = [
            {
                "id": "1",
                "type": "function",
                "function": {"name": "test", "arguments": "{}"},
            }
        ]
        msg = Message(role="assistant", tool_calls=tool_calls)
        result = msg.to_openai_dict()
        self.assertEqual(result["tool_calls"], tool_calls)

    def test_tool_message(self):
        """Test tool message conversion."""
        msg = Message(
            role="tool", content="result", name="my_tool", tool_call_id="call_1"
        )
        result = msg.to_openai_dict()
        self.assertEqual(result["role"], "tool")
        self.assertEqual(result["name"], "my_tool")
        self.assertEqual(result["tool_call_id"], "call_1")

    def test_content_blocks(self):
        """Test message with content blocks."""
        msg = Message(
            role="user",
            content=[
                {"type": "text", "text": "Hello"},
                {
                    "type": "image_url",
                    "image_url": {"url": "http://example.com/img.png"},
                },
            ],
        )
        result = msg.to_openai_dict()
        self.assertEqual(len(result["content"]), 2)
        self.assertEqual(result["content"][0]["type"], "text")

    def test_thinking_block_to_reasoning_content(self):
        """Test thinking block is converted to reasoning_content field."""
        msg = Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "Let me think..."},
                {"type": "text", "text": "Answer"},
            ],
        )
        result = msg.to_openai_dict()
        # Thinking should be in reasoning_content field
        self.assertIn("reasoning_content", result)
        self.assertEqual(result["reasoning_content"], "Let me think...")
        # Content should be simplified to string since only one text block
        self.assertEqual(result["content"], "Answer")


class TestMessageFromOpenAI(unittest.TestCase):
    """Test Message.from_openai_dict() method."""

    def test_basic_message(self):
        """Test basic message creation."""
        data = {"role": "user", "content": "Hello"}
        msg = Message.from_openai_dict(data)
        self.assertEqual(msg.role, "user")
        self.assertEqual(msg.content, "Hello")

    def test_with_tool_calls(self):
        """Test message with tool calls."""
        data = {
            "role": "assistant",
            "tool_calls": [{"id": "1", "function": {"name": "test"}}],
        }
        msg = Message.from_openai_dict(data)
        self.assertEqual(len(msg.tool_calls), 1)

    def test_invalid_message(self):
        """Test invalid message returns None."""
        data = {"content": "no role"}
        msg = Message.from_openai_dict(data)
        self.assertIsNone(msg)


class TestMessageToAnthropic(unittest.TestCase):
    """Test Message.to_anthropic_block() method."""

    def test_system_returns_none(self):
        """Test system message returns None."""
        msg = Message(role="system", content="System prompt")
        result = msg.to_anthropic_block()
        self.assertIsNone(result)

    def test_user_message(self):
        """Test user message conversion."""
        msg = Message(role="user", content="Hello")
        result = msg.to_anthropic_block()
        self.assertEqual(result["role"], "user")
        self.assertEqual(result["content"][0]["text"], "Hello")

    def test_tool_message_to_user(self):
        """Test tool message is converted to user with tool_result."""
        msg = Message(role="tool", content="Result", tool_call_id="call_1")
        result = msg.to_anthropic_block()
        self.assertEqual(result["role"], "user")
        self.assertEqual(result["content"][0]["type"], "tool_result")
        self.assertEqual(result["content"][0]["tool_use_id"], "call_1")

    def test_tool_calls_to_tool_use(self):
        """Test tool calls are converted to tool_use blocks."""
        msg = Message(
            role="assistant",
            content="Let me search",
            tool_calls=[
                {
                    "id": "call_1",
                    "function": {"name": "search", "arguments": '{"q": "test"}'},
                }
            ],
        )
        result = msg.to_anthropic_block()
        tool_use = [b for b in result["content"] if b.get("type") == "tool_use"]
        self.assertEqual(len(tool_use), 1)
        self.assertEqual(tool_use[0]["name"], "search")

    def test_thinking_block_preserved(self):
        """Test thinking blocks are preserved for Anthropic."""
        msg = Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "Let me think..."},
                {"type": "text", "text": "Answer"},
            ],
        )
        result = msg.to_anthropic_block()
        thinking = [b for b in result["content"] if b.get("type") == "thinking"]
        self.assertEqual(len(thinking), 1)


class TestMessageFromAnthropic(unittest.TestCase):
    """Test Message.from_anthropic_block() method."""

    def test_string_content(self):
        """Test message with string content."""
        data = {"role": "user", "content": "Hello"}
        msg = Message.from_anthropic_block(data)
        self.assertEqual(msg.content, "Hello")

    def test_content_blocks(self):
        """Test message with content blocks."""
        data = {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Response"},
                {"type": "thinking", "thinking": "Thought"},
            ],
        }
        msg = Message.from_anthropic_block(data)
        self.assertIsInstance(msg.content, list)

    def test_tool_use_to_tool_calls(self):
        """Test tool_use blocks are converted to tool_calls."""
        data = {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "call_1",
                    "name": "search",
                    "input": {"q": "test"},
                },
            ],
        }
        msg = Message.from_anthropic_block(data)
        self.assertEqual(len(msg.tool_calls), 1)
        self.assertEqual(msg.tool_calls[0]["function"]["name"], "search")


class TestMessageToGoogle(unittest.TestCase):
    """Test Message.to_google_part() method."""

    def test_system_returns_none(self):
        """Test system message returns None."""
        msg = Message(role="system", content="System prompt")
        result = msg.to_google_part()
        self.assertIsNone(result)

    def test_assistant_to_model(self):
        """Test assistant role becomes model."""
        msg = Message(role="assistant", content="Hi!")
        result = msg.to_google_part()
        self.assertEqual(result["role"], "model")

    def test_parts_format(self):
        """Test content is in parts format."""
        msg = Message(role="user", content="Hello")
        result = msg.to_google_part()
        self.assertIn("parts", result)
        self.assertEqual(result["parts"][0]["text"], "Hello")

    def test_tool_message_to_function_response(self):
        """Test tool message becomes function_response."""
        msg = Message(role="tool", content="Result", name="search")
        result = msg.to_google_part()
        self.assertEqual(result["role"], "user")
        self.assertIn("function_response", result["parts"][0])

    def test_tool_calls_to_function_call(self):
        """Test tool calls become function_call parts."""
        msg = Message(
            role="assistant",
            tool_calls=[
                {
                    "id": "1",
                    "function": {"name": "search", "arguments": '{"q": "test"}'},
                }
            ],
        )
        result = msg.to_google_part()
        func_calls = [p for p in result["parts"] if "function_call" in p]
        self.assertEqual(len(func_calls), 1)


class TestMessageFromGoogle(unittest.TestCase):
    """Test Message.from_google_part() method."""

    def test_model_to_assistant(self):
        """Test model role becomes assistant."""
        data = {"role": "model", "parts": [{"text": "Hi!"}]}
        msg = Message.from_google_part(data)
        self.assertEqual(msg.role, "assistant")

    def test_text_parts(self):
        """Test text parts conversion."""
        data = {"role": "user", "parts": [{"text": "Hello"}]}
        msg = Message.from_google_part(data)
        self.assertEqual(msg.content, "Hello")

    def test_function_call_to_tool_calls(self):
        """Test function_call parts become tool_calls."""
        data = {
            "role": "model",
            "parts": [{"function_call": {"name": "search", "args": {"q": "test"}}}],
        }
        msg = Message.from_google_part(data)
        self.assertEqual(len(msg.tool_calls), 1)


class TestBatchConversionOpenAI(unittest.TestCase):
    """Test batch conversion functions for OpenAI."""

    def test_messages_to_openai(self):
        """Test batch conversion to OpenAI."""
        messages = [
            Message(role="system", content="You are helpful."),
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi!"),
        ]
        result = messages_to_openai(messages)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["role"], "system")

    def test_messages_from_openai(self):
        """Test batch conversion from OpenAI."""
        data = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ]
        messages = messages_from_openai(data)
        self.assertEqual(len(messages), 2)
        self.assertIsInstance(messages[0], Message)

    def test_roundtrip(self):
        """Test roundtrip conversion."""
        original = [
            Message(role="user", content="Hello"),
            Message(role="assistant", content="Hi!"),
        ]
        converted = messages_from_openai(messages_to_openai(original))
        self.assertEqual(len(converted), len(original))
        for orig, conv in zip(original, converted):
            self.assertEqual(orig.role, conv.role)
            self.assertEqual(orig.content, conv.content)


class TestBatchConversionAnthropic(unittest.TestCase):
    """Test batch conversion functions for Anthropic."""

    def test_messages_to_anthropic_extracts_system(self):
        """Test system message extraction."""
        messages = [
            Message(role="system", content="You are helpful."),
            Message(role="user", content="Hello"),
        ]
        result, system = messages_to_anthropic(messages)
        self.assertEqual(system, "You are helpful.")
        self.assertEqual(len(result), 1)

    def test_messages_to_anthropic_merges_consecutive(self):
        """Test consecutive same-role messages are merged."""
        messages = [
            Message(role="user", content="Part 1"),
            Message(role="user", content="Part 2"),
            Message(role="assistant", content="Response"),
        ]
        result, _ = messages_to_anthropic(messages)
        self.assertEqual(len(result), 2)

    def test_messages_from_anthropic_with_system(self):
        """Test system message is added."""
        data = [{"role": "user", "content": "Hello"}]
        messages = messages_from_anthropic(data, system="Be helpful.")
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0].role, "system")


class TestBatchConversionGoogle(unittest.TestCase):
    """Test batch conversion functions for Google."""

    def test_messages_to_google_extracts_system(self):
        """Test system message extraction."""
        messages = [
            Message(role="system", content="You are helpful."),
            Message(role="user", content="Hello"),
        ]
        result, system = messages_to_google(messages)
        self.assertEqual(system, "You are helpful.")
        self.assertEqual(len(result), 1)

    def test_messages_from_google_with_system(self):
        """Test system instruction is added."""
        data = [{"role": "user", "parts": [{"text": "Hello"}]}]
        messages = messages_from_google(data, system_instruction="Be helpful.")
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0].role, "system")


class TestLegacyDictFunctions(unittest.TestCase):
    """Test legacy dict-based functions for backward compatibility."""

    def test_to_openai_dict(self):
        """Test to_openai with dict input."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ]
        result = to_openai(messages)
        self.assertEqual(len(result), 2)

    def test_from_openai_dict(self):
        """Test from_openai returns dict."""
        data = [{"role": "user", "content": "Hello"}]
        result = from_openai(data)
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], dict)

    def test_to_anthropic_dict(self):
        """Test to_anthropic with dict input."""
        messages = [
            {"role": "system", "content": "System"},
            {"role": "user", "content": "Hello"},
        ]
        result, system = to_anthropic(messages)
        self.assertEqual(system, "System")

    def test_from_anthropic_dict(self):
        """Test from_anthropic returns dict."""
        data = [{"role": "user", "content": "Hello"}]
        result = from_anthropic(data, system="System")
        self.assertEqual(len(result), 2)
        self.assertIsInstance(result[0], dict)

    def test_to_google_dict(self):
        """Test to_google with dict input."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ]
        result, _ = to_google(messages)
        self.assertEqual(result[1]["role"], "model")

    def test_from_google_dict(self):
        """Test from_google returns dict."""
        data = [{"role": "user", "parts": [{"text": "Hello"}]}]
        result = from_google(data)
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], dict)


class TestMergeConsecutiveRoles(unittest.TestCase):
    """Test _merge_consecutive_roles helper."""

    def test_empty_list(self):
        """Test empty list returns empty."""
        result = _merge_consecutive_roles([])
        self.assertEqual(result, [])

    def test_no_merge_needed(self):
        """Test alternating roles don't merge."""
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "A"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "B"}]},
        ]
        result = _merge_consecutive_roles(messages)
        self.assertEqual(len(result), 2)

    def test_merge_consecutive(self):
        """Test consecutive same roles merge."""
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "A"}]},
            {"role": "user", "content": [{"type": "text", "text": "B"}]},
        ]
        result = _merge_consecutive_roles(messages)
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]["content"]), 2)


class TestMultiModalContent(unittest.TestCase):
    """Test multimodal content handling."""

    def test_image_to_openai(self):
        """Test image content to OpenAI."""
        msg = Message(
            role="user",
            content=[
                {"type": "text", "text": "What's this?"},
                {
                    "type": "image_url",
                    "image_url": {"url": "http://example.com/img.png"},
                },
            ],
        )
        result = msg.to_openai_dict()
        self.assertEqual(len(result["content"]), 2)

    def test_image_to_anthropic(self):
        """Test image content to Anthropic."""
        msg = Message(
            role="user",
            content=[
                {"type": "text", "text": "What's this?"},
                {"type": "image", "source": {"type": "base64", "data": "..."}},
            ],
        )
        result = msg.to_anthropic_block()
        image_blocks = [b for b in result["content"] if b.get("type") == "image"]
        self.assertEqual(len(image_blocks), 1)

    def test_image_to_google(self):
        """Test image content to Google."""
        msg = Message(
            role="user",
            content=[
                {"type": "text", "text": "What's this?"},
                {"type": "image", "source": {"media_type": "image/png", "data": "..."}},
            ],
        )
        result = msg.to_google_part()
        inline_data = [p for p in result["parts"] if "inline_data" in p]
        self.assertEqual(len(inline_data), 1)


class TestThinkingReasoningContent(unittest.TestCase):
    """Test thinking/reasoning content handling across all formats."""

    # === OpenAI reasoning_content (DeepSeek R1 / o1) ===

    def test_from_openai_with_reasoning_content(self):
        """Test parsing OpenAI response with reasoning_content (DeepSeek R1)."""
        data = {
            "role": "assistant",
            "content": "The answer is 1175.",
            "reasoning_content": "Let me calculate 25 * 47 step by step.\n25 * 40 = 1000",
        }
        msg = Message.from_openai_dict(data)
        self.assertIsInstance(msg.content, list)
        self.assertEqual(len(msg.content), 2)
        # First block should be thinking
        self.assertEqual(msg.content[0]["type"], "thinking")
        self.assertIn("25 * 47", msg.content[0]["thinking"])
        # Second block should be text
        self.assertEqual(msg.content[1]["type"], "text")
        self.assertEqual(msg.content[1]["text"], "The answer is 1175.")

    def test_to_openai_with_thinking_produces_reasoning_content(self):
        """Test converting thinking blocks to reasoning_content field."""
        msg = Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "Step 1: analyze\nStep 2: compute"},
                {"type": "text", "text": "Final answer"},
            ],
        )
        result = msg.to_openai_dict()
        self.assertIn("reasoning_content", result)
        self.assertEqual(
            result["reasoning_content"], "Step 1: analyze\nStep 2: compute"
        )
        self.assertEqual(result["content"], "Final answer")

    def test_openai_reasoning_content_roundtrip(self):
        """Test roundtrip: OpenAI with reasoning_content → Message → OpenAI."""
        original = {
            "role": "assistant",
            "content": "The result is 42.",
            "reasoning_content": "Deep thought process here.",
        }
        msg = Message.from_openai_dict(original)
        result = msg.to_openai_dict()
        self.assertEqual(result["reasoning_content"], original["reasoning_content"])
        self.assertEqual(result["content"], original["content"])

    def test_multiple_thinking_blocks_to_openai(self):
        """Test multiple thinking blocks are joined in reasoning_content."""
        msg = Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "First thought"},
                {"type": "thinking", "thinking": "Second thought"},
                {"type": "text", "text": "Answer"},
            ],
        )
        result = msg.to_openai_dict()
        self.assertEqual(result["reasoning_content"], "First thought\n\nSecond thought")

    def test_from_openai_no_reasoning_content(self):
        """Test parsing OpenAI response without reasoning_content."""
        data = {"role": "assistant", "content": "Simple response"}
        msg = Message.from_openai_dict(data)
        self.assertEqual(msg.content, "Simple response")

    def test_from_openai_thinking_block_in_content(self):
        """Test parsing OpenAI response with thinking block in content list."""
        data = {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Internal thought"},
                {"type": "text", "text": "Response"},
            ],
        }
        msg = Message.from_openai_dict(data)
        self.assertIsInstance(msg.content, list)
        thinking_blocks = [b for b in msg.content if b.get("type") == "thinking"]
        self.assertEqual(len(thinking_blocks), 1)

    # === Google thought: true flag ===

    def test_from_google_with_thought_true(self):
        """Test parsing Google response with thought: true flag."""
        data = {
            "role": "model",
            "parts": [
                {"text": "Let me reason through this...", "thought": True},
                {"text": "The answer is 42."},
            ],
        }
        msg = Message.from_google_part(data)
        self.assertEqual(msg.role, "assistant")
        self.assertIsInstance(msg.content, list)
        thinking_blocks = [b for b in msg.content if b.get("type") == "thinking"]
        text_blocks = [b for b in msg.content if b.get("type") == "text"]
        self.assertEqual(len(thinking_blocks), 1)
        self.assertEqual(len(text_blocks), 1)
        self.assertEqual(
            thinking_blocks[0]["thinking"], "Let me reason through this..."
        )

    def test_to_google_with_thinking_produces_thought_true(self):
        """Test converting thinking blocks to thought: true parts."""
        msg = Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "Reasoning process"},
                {"type": "text", "text": "Final answer"},
            ],
        )
        result = msg.to_google_part()
        self.assertEqual(result["role"], "model")
        thought_parts = [p for p in result["parts"] if p.get("thought") is True]
        text_parts = [p for p in result["parts"] if "thought" not in p]
        self.assertEqual(len(thought_parts), 1)
        self.assertEqual(thought_parts[0]["text"], "Reasoning process")
        self.assertEqual(len(text_parts), 1)

    def test_google_thought_roundtrip(self):
        """Test roundtrip: Google with thought → Message → Google."""
        original = {
            "role": "model",
            "parts": [
                {"text": "Internal reasoning", "thought": True},
                {"text": "Output"},
            ],
        }
        msg = Message.from_google_part(original)
        result = msg.to_google_part()
        thought_parts = [p for p in result["parts"] if p.get("thought") is True]
        self.assertEqual(len(thought_parts), 1)
        self.assertEqual(thought_parts[0]["text"], "Internal reasoning")

    def test_from_google_thought_false_is_text(self):
        """Test Google response with thought: false is treated as text."""
        data = {
            "role": "model",
            "parts": [
                {"text": "This is text", "thought": False},
            ],
        }
        msg = Message.from_google_part(data)
        # thought: false should be treated as regular text
        self.assertEqual(msg.content, "This is text")

    # === Anthropic thinking blocks ===

    def test_anthropic_thinking_preserved(self):
        """Test Anthropic thinking blocks are preserved."""
        msg = Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "Claude's internal reasoning"},
                {"type": "text", "text": "Response to user"},
            ],
        )
        result = msg.to_anthropic_block()
        thinking = [b for b in result["content"] if b.get("type") == "thinking"]
        self.assertEqual(len(thinking), 1)
        self.assertEqual(thinking[0]["thinking"], "Claude's internal reasoning")

    def test_from_anthropic_with_thinking(self):
        """Test parsing Anthropic response with thinking blocks."""
        data = {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Internal thought process"},
                {"type": "text", "text": "Final response"},
            ],
        }
        msg = Message.from_anthropic_block(data)
        self.assertIsInstance(msg.content, list)
        thinking_blocks = [b for b in msg.content if b.get("type") == "thinking"]
        self.assertEqual(len(thinking_blocks), 1)

    def test_anthropic_thinking_roundtrip(self):
        """Test roundtrip: Anthropic thinking → Message → Anthropic."""
        original = {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Step by step reasoning"},
                {"type": "text", "text": "Conclusion"},
            ],
        }
        msg = Message.from_anthropic_block(original)
        result = msg.to_anthropic_block()
        thinking = [b for b in result["content"] if b.get("type") == "thinking"]
        self.assertEqual(len(thinking), 1)
        self.assertEqual(thinking[0]["thinking"], "Step by step reasoning")

    # === Cross-format conversion ===

    def test_deepseek_to_anthropic(self):
        """Test DeepSeek reasoning_content converts to Anthropic thinking."""
        deepseek_response = {
            "role": "assistant",
            "content": "Result: 1175",
            "reasoning_content": "Calculate 25 * 47...",
        }
        msg = Message.from_openai_dict(deepseek_response)
        anthropic_result = msg.to_anthropic_block()
        thinking = [
            b for b in anthropic_result["content"] if b.get("type") == "thinking"
        ]
        self.assertEqual(len(thinking), 1)
        self.assertEqual(thinking[0]["thinking"], "Calculate 25 * 47...")

    def test_deepseek_to_google(self):
        """Test DeepSeek reasoning_content converts to Google thought: true."""
        deepseek_response = {
            "role": "assistant",
            "content": "Result: 1175",
            "reasoning_content": "Calculate 25 * 47...",
        }
        msg = Message.from_openai_dict(deepseek_response)
        google_result = msg.to_google_part()
        thought_parts = [p for p in google_result["parts"] if p.get("thought") is True]
        self.assertEqual(len(thought_parts), 1)
        self.assertEqual(thought_parts[0]["text"], "Calculate 25 * 47...")

    def test_anthropic_to_deepseek(self):
        """Test Anthropic thinking converts to DeepSeek reasoning_content."""
        anthropic_response = {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Anthropic thinking process"},
                {"type": "text", "text": "Final answer"},
            ],
        }
        msg = Message.from_anthropic_block(anthropic_response)
        openai_result = msg.to_openai_dict()
        self.assertIn("reasoning_content", openai_result)
        self.assertEqual(
            openai_result["reasoning_content"], "Anthropic thinking process"
        )

    def test_google_to_anthropic(self):
        """Test Google thought: true converts to Anthropic thinking."""
        google_response = {
            "role": "model",
            "parts": [
                {"text": "Gemini reasoning", "thought": True},
                {"text": "Final output"},
            ],
        }
        msg = Message.from_google_part(google_response)
        anthropic_result = msg.to_anthropic_block()
        thinking = [
            b for b in anthropic_result["content"] if b.get("type") == "thinking"
        ]
        self.assertEqual(len(thinking), 1)
        self.assertEqual(thinking[0]["thinking"], "Gemini reasoning")

    def test_google_to_deepseek(self):
        """Test Google thought: true converts to DeepSeek reasoning_content."""
        google_response = {
            "role": "model",
            "parts": [
                {"text": "Gemini reasoning", "thought": True},
                {"text": "Final output"},
            ],
        }
        msg = Message.from_google_part(google_response)
        openai_result = msg.to_openai_dict()
        self.assertIn("reasoning_content", openai_result)
        self.assertEqual(openai_result["reasoning_content"], "Gemini reasoning")

    # === Edge cases ===

    def test_empty_thinking_content(self):
        """Test empty thinking content is ignored."""
        msg = Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": ""},
                {"type": "text", "text": "Answer"},
            ],
        )
        result = msg.to_openai_dict()
        # Empty thinking should not create reasoning_content
        self.assertNotIn("reasoning_content", result)

    def test_only_thinking_no_text(self):
        """Test message with only thinking block."""
        msg = Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "Just thinking..."},
            ],
        )
        result = msg.to_openai_dict()
        self.assertEqual(result["reasoning_content"], "Just thinking...")
        self.assertIsNone(result["content"])

    def test_multiple_text_blocks_with_thinking(self):
        """Test multiple text blocks alongside thinking."""
        msg = Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "Reasoning"},
                {"type": "text", "text": "Part 1"},
                {"type": "text", "text": "Part 2"},
            ],
        )
        result = msg.to_openai_dict()
        self.assertEqual(result["reasoning_content"], "Reasoning")
        # Multiple text blocks should be preserved as list
        self.assertIsInstance(result["content"], list)
        self.assertEqual(len(result["content"]), 2)

    def test_thinking_with_image_blocks(self):
        """Test thinking blocks alongside image content."""
        msg = Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "Analyzing image..."},
                {"type": "text", "text": "This image shows..."},
                {
                    "type": "image_url",
                    "image_url": {"url": "http://example.com/img.png"},
                },
            ],
        )
        result = msg.to_openai_dict()
        self.assertEqual(result["reasoning_content"], "Analyzing image...")
        self.assertIsInstance(result["content"], list)
        image_blocks = [b for b in result["content"] if b.get("type") == "image_url"]
        self.assertEqual(len(image_blocks), 1)


class TestBatchThinkingConversion(unittest.TestCase):
    """Test batch conversion functions with thinking content."""

    def test_messages_to_openai_preserves_reasoning(self):
        """Test batch conversion preserves reasoning_content."""
        messages = [
            Message(role="user", content="Calculate 25 * 47"),
            Message(
                role="assistant",
                content=[
                    {"type": "thinking", "thinking": "Let me compute..."},
                    {"type": "text", "text": "1175"},
                ],
            ),
        ]
        result = messages_to_openai(messages)
        self.assertEqual(len(result), 2)
        self.assertIn("reasoning_content", result[1])

    def test_messages_to_anthropic_preserves_thinking(self):
        """Test batch conversion preserves thinking blocks."""
        messages = [
            Message(role="user", content="Calculate 25 * 47"),
            Message(
                role="assistant",
                content=[
                    {"type": "thinking", "thinking": "Computing..."},
                    {"type": "text", "text": "1175"},
                ],
            ),
        ]
        result, _ = messages_to_anthropic(messages)
        thinking = [b for b in result[1]["content"] if b.get("type") == "thinking"]
        self.assertEqual(len(thinking), 1)

    def test_messages_to_google_preserves_thought(self):
        """Test batch conversion preserves thought: true."""
        messages = [
            Message(role="user", content="Calculate 25 * 47"),
            Message(
                role="assistant",
                content=[
                    {"type": "thinking", "thinking": "Computing..."},
                    {"type": "text", "text": "1175"},
                ],
            ),
        ]
        result, _ = messages_to_google(messages)
        thought_parts = [p for p in result[1]["parts"] if p.get("thought") is True]
        self.assertEqual(len(thought_parts), 1)


if __name__ == "__main__":
    unittest.main()
