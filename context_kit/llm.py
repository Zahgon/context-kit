"""LLM module - Unified callable interface for LLM operations.

Provides a simple Protocol for LLM calls and adapters for common SDKs.
This allows context operations (summarize, fit_budget) to work with any LLM.

Example:
    >>> from context_kit.llm import from_litellm, from_openai, from_anthropic
    >>>
    >>> # Recommended: LiteLLM for maximum flexibility (100+ providers)
    >>> llm = from_litellm(model="gpt-4o-mini")
    >>> llm = from_litellm(model="claude-3-haiku-20240307")
    >>>
    >>> # Or use SDK-specific adapters
    >>> llm = from_openai(client, model="gpt-4o-mini")
    >>> llm = from_anthropic(client, model="claude-3-haiku-20240307")
    >>>
    >>> # Or just pass a lambda
    >>> llm = lambda prompt: my_model.generate(prompt)
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import Any, Callable, Protocol, runtime_checkable


@runtime_checkable
class LLMCallable(Protocol):
    """Protocol for LLM callable interface.

    The simplest possible interface: input prompt, output text.
    Supports both sync and async implementations.

    Example:
        >>> def my_llm(prompt: str) -> str:
        ...     return "response"
        >>>
        >>> async def my_async_llm(prompt: str) -> str:
        ...     return "response"
    """

    def __call__(self, prompt: str) -> str | Awaitable[str]:
        """Call the LLM with a prompt and return the response text."""
        ...


async def call_llm(llm: LLMCallable, prompt: str) -> str:
    """Helper to call an LLM, handling both sync and async callables.

    Args:
        llm: The LLM callable (sync or async).
        prompt: The prompt to send.

    Returns:
        The response text.

    Example:
        >>> response = await call_llm(my_llm, "Hello")
    """
    result = llm(prompt)
    if asyncio.iscoroutine(result):
        return await result
    return result  # type: ignore


def call_llm_sync(llm: LLMCallable, prompt: str) -> str:
    """Helper to call an LLM synchronously.

    Args:
        llm: The LLM callable (must be sync).
        prompt: The prompt to send.

    Returns:
        The response text.

    Raises:
        TypeError: If the LLM is async.
    """
    result = llm(prompt)
    if asyncio.iscoroutine(result):
        raise TypeError(
            "LLM callable returned a coroutine but sync call was requested. "
            "Use call_llm() for async callables."
        )
    return result  # type: ignore


# === Adapters for common SDKs ===


def from_openai(
    client: Any,
    model: str = "gpt-4o-mini",
    system_prompt: str | None = None,
    **kwargs: Any,
) -> Callable[[str], str]:
    """Create an LLMCallable from an OpenAI client.

    Args:
        client: OpenAI client instance.
        model: Model name to use.
        system_prompt: Optional system prompt.
        **kwargs: Additional arguments passed to create().

    Returns:
        A callable that takes a prompt and returns the response.

    Example:
        >>> from openai import OpenAI
        >>> client = OpenAI()
        >>> llm = from_openai(client, model="gpt-4o-mini")
        >>> response = llm("Summarize this text...")
    """

    def _call(prompt: str) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    return _call


def from_openai_async(
    client: Any,
    model: str = "gpt-4o-mini",
    system_prompt: str | None = None,
    **kwargs: Any,
) -> Callable[[str], Awaitable[str]]:
    """Create an async LLMCallable from an async OpenAI client.

    Args:
        client: AsyncOpenAI client instance.
        model: Model name to use.
        system_prompt: Optional system prompt.
        **kwargs: Additional arguments passed to create().

    Returns:
        An async callable that takes a prompt and returns the response.

    Example:
        >>> from openai import AsyncOpenAI
        >>> client = AsyncOpenAI()
        >>> llm = from_openai_async(client, model="gpt-4o-mini")
        >>> response = await llm("Summarize this text...")
    """

    async def _call(prompt: str) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    return _call


def from_anthropic(
    client: Any,
    model: str = "claude-3-haiku-20240307",
    system_prompt: str | None = None,
    max_tokens: int = 4096,
    **kwargs: Any,
) -> Callable[[str], str]:
    """Create an LLMCallable from an Anthropic client.

    Args:
        client: Anthropic client instance.
        model: Model name to use.
        system_prompt: Optional system prompt.
        max_tokens: Maximum tokens in response.
        **kwargs: Additional arguments passed to create().

    Returns:
        A callable that takes a prompt and returns the response.

    Example:
        >>> from anthropic import Anthropic
        >>> client = Anthropic()
        >>> llm = from_anthropic(client, model="claude-3-haiku-20240307")
        >>> response = llm("Summarize this text...")
    """

    def _call(prompt: str) -> str:
        create_kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            **kwargs,
        }
        if system_prompt:
            create_kwargs["system"] = system_prompt

        response = client.messages.create(**create_kwargs)
        # Extract text from content blocks
        text_parts = []
        for block in response.content:
            if hasattr(block, "text"):
                text_parts.append(block.text)
        return "".join(text_parts)

    return _call


def from_anthropic_async(
    client: Any,
    model: str = "claude-3-haiku-20240307",
    system_prompt: str | None = None,
    max_tokens: int = 4096,
    **kwargs: Any,
) -> Callable[[str], Awaitable[str]]:
    """Create an async LLMCallable from an async Anthropic client.

    Args:
        client: AsyncAnthropic client instance.
        model: Model name to use.
        system_prompt: Optional system prompt.
        max_tokens: Maximum tokens in response.
        **kwargs: Additional arguments passed to create().

    Returns:
        An async callable that takes a prompt and returns the response.

    Example:
        >>> from anthropic import AsyncAnthropic
        >>> client = AsyncAnthropic()
        >>> llm = from_anthropic_async(client, model="claude-3-haiku-20240307")
        >>> response = await llm("Summarize this text...")
    """

    async def _call(prompt: str) -> str:
        create_kwargs: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            **kwargs,
        }
        if system_prompt:
            create_kwargs["system"] = system_prompt

        response = await client.messages.create(**create_kwargs)
        text_parts = []
        for block in response.content:
            if hasattr(block, "text"):
                text_parts.append(block.text)
        return "".join(text_parts)

    return _call


def from_litellm(
    model: str = "gpt-4o-mini",
    system_prompt: str | None = None,
    **kwargs: Any,
) -> Callable[[str], str]:
    """Create an LLMCallable using LiteLLM.

    LiteLLM provides a unified interface to 100+ LLM providers.

    Args:
        model: Model name (e.g., "gpt-4o-mini", "claude-3-haiku-20240307").
        system_prompt: Optional system prompt.
        **kwargs: Additional arguments passed to completion().

    Returns:
        A callable that takes a prompt and returns the response.

    Raises:
        ImportError: If litellm is not installed.

    Example:
        >>> llm = from_litellm(model="gpt-4o-mini")
        >>> response = llm("Summarize this text...")
    """

    def _call(prompt: str) -> str:
        try:
            import litellm
        except ImportError as err:
            raise ImportError(
                "litellm is not installed. Install with: pip install litellm"
            ) from err

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = litellm.completion(
            model=model,
            messages=messages,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    return _call


def from_litellm_async(
    model: str = "gpt-4o-mini",
    system_prompt: str | None = None,
    **kwargs: Any,
) -> Callable[[str], Awaitable[str]]:
    """Create an async LLMCallable using LiteLLM.

    Args:
        model: Model name.
        system_prompt: Optional system prompt.
        **kwargs: Additional arguments passed to acompletion().

    Returns:
        An async callable that takes a prompt and returns the response.

    Raises:
        ImportError: If litellm is not installed.

    Example:
        >>> llm = from_litellm_async(model="gpt-4o-mini")
        >>> response = await llm("Summarize this text...")
    """

    async def _call(prompt: str) -> str:
        try:
            import litellm
        except ImportError as err:
            raise ImportError(
                "litellm is not installed. Install with: pip install litellm"
            ) from err

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = await litellm.acompletion(
            model=model,
            messages=messages,
            **kwargs,
        )
        return response.choices[0].message.content or ""

    return _call
