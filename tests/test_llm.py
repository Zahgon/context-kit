"""Tests for llm module."""

import asyncio
import unittest
from context_kit.llm import (
    LLMCallable,
    call_llm,
    call_llm_sync,
)


class TestLLMCallable(unittest.TestCase):
    """Test LLMCallable protocol."""

    def test_sync_callable_is_llm_callable(self):
        """Test that sync callable satisfies LLMCallable."""

        def my_llm(prompt: str) -> str:
            return f"Response to: {prompt}"

        # Should satisfy protocol
        self.assertTrue(isinstance(my_llm, LLMCallable))

    def test_lambda_is_llm_callable(self):
        """Test that lambda satisfies LLMCallable."""
        my_llm = lambda prompt: f"Got: {prompt}"
        self.assertTrue(isinstance(my_llm, LLMCallable))


class TestCallLLM(unittest.TestCase):
    """Test call_llm helper function."""

    def test_call_sync_llm(self):
        """Test calling sync LLM."""

        def sync_llm(prompt: str) -> str:
            return f"Sync: {prompt}"

        result = asyncio.run(call_llm(sync_llm, "test"))
        self.assertEqual(result, "Sync: test")

    def test_call_async_llm(self):
        """Test calling async LLM."""

        async def async_llm(prompt: str) -> str:
            return f"Async: {prompt}"

        result = asyncio.run(call_llm(async_llm, "test"))
        self.assertEqual(result, "Async: test")


class TestCallLLMSync(unittest.TestCase):
    """Test call_llm_sync helper function."""

    def test_call_sync_llm(self):
        """Test calling sync LLM synchronously."""

        def sync_llm(prompt: str) -> str:
            return f"Sync: {prompt}"

        result = call_llm_sync(sync_llm, "test")
        self.assertEqual(result, "Sync: test")

    def test_call_async_llm_raises(self):
        """Test that calling async LLM raises TypeError."""

        async def async_llm(prompt: str) -> str:
            return f"Async: {prompt}"

        with self.assertRaises(TypeError):
            call_llm_sync(async_llm, "test")


class TestMockLLM(unittest.TestCase):
    """Test using mock LLMs for various scenarios."""

    def test_mock_summarizer(self):
        """Test mock summarizer LLM."""

        def mock_summarizer(prompt: str) -> str:
            # Simple mock that just returns a fixed summary
            if "Summarize" in prompt or "summarize" in prompt:
                return "This is a summary of the conversation."
            return "Generic response."

        result = asyncio.run(call_llm(mock_summarizer, "Summarize this text"))
        self.assertEqual(result, "This is a summary of the conversation.")

    def test_mock_with_context(self):
        """Test mock LLM that uses context."""
        responses = []

        def contextual_llm(prompt: str) -> str:
            responses.append(prompt)
            return f"Response #{len(responses)}"

        asyncio.run(call_llm(contextual_llm, "First"))
        asyncio.run(call_llm(contextual_llm, "Second"))

        self.assertEqual(len(responses), 2)
        self.assertIn("First", responses[0])
        self.assertIn("Second", responses[1])


class TestAdapterImports(unittest.TestCase):
    """Test that adapter functions can be imported."""

    def test_import_from_openai(self):
        """Test importing from_openai adapter."""
        from context_kit.llm import from_openai

        self.assertTrue(callable(from_openai))

    def test_import_from_anthropic(self):
        """Test importing from_anthropic adapter."""
        from context_kit.llm import from_anthropic

        self.assertTrue(callable(from_anthropic))

    def test_import_from_litellm(self):
        """Test importing from_litellm adapter."""
        from context_kit.llm import from_litellm

        self.assertTrue(callable(from_litellm))

    def test_import_async_variants(self):
        """Test importing async variants."""
        from context_kit.llm import (
            from_openai_async,
            from_anthropic_async,
            from_litellm_async,
        )

        self.assertTrue(callable(from_openai_async))
        self.assertTrue(callable(from_anthropic_async))
        self.assertTrue(callable(from_litellm_async))


if __name__ == "__main__":
    unittest.main()
