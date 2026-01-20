"""
Google ADK Agent with automatic context compression using before_model_callback.

This example demonstrates:
- Using ADK's native before_model_callback for context management
- Automatic compression with compress_by_model when threshold is exceeded
- Using context_kit's pre-built tools and Google format support

Usage:
    cd context-kit && python examples/integrations/adk/agent.py

Requirements:
    pip install google-adk litellm python-dotenv
"""

import asyncio
import logging
import os
import threading
from pathlib import Path
from typing import Optional

import dotenv
import litellm
from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types
from rich import print

from context_kit import Context
from context_kit.llm import from_litellm
from context_kit.tools import get_select_tools
from examples.util import (
    print_done,
    print_header,
    print_info,
    print_item,
    print_section,
)


# Filter asyncio "Task exception was never retrieved" warnings for litellm
class _LitellmLogFilter(logging.Filter):
    def filter(self, record):
        return "is bound to a different event loop" not in record.getMessage()


logging.getLogger("asyncio").addFilter(_LitellmLogFilter())

os.environ["LITELLM_LOG"] = "ERROR"

dotenv.load_dotenv()

# Disable litellm's async logging to avoid event loop conflicts
litellm.suppress_debug_info = True
litellm.turn_off_message_logging = True
litellm.set_verbose = False


# Suppress litellm's LoggingWorker event loop errors (harmless but noisy)
def _silent_exception_handler(loop, context):
    """Ignore litellm's LoggingWorker event loop binding errors."""
    exception = context.get("exception")
    if exception and "is bound to a different event loop" in str(exception):
        return  # Silently ignore
    # For other exceptions, use default handler
    loop.default_exception_handler(context)


# Also handle thread exceptions
_original_excepthook = threading.excepthook


def _silent_thread_excepthook(args):
    """Ignore litellm's LoggingWorker errors in threads."""
    if args.exc_value and "is bound to a different event loop" in str(args.exc_value):
        return  # Silently ignore
    _original_excepthook(args)


threading.excepthook = _silent_thread_excepthook

# =============================================================================
# Configuration
# =============================================================================
BASE_PATH = Path(__file__).parent.parent.parent.parent.resolve()

# Compression settings (small threshold for demo)
TOKEN_THRESHOLD = 10_000
KEEP_RECENT = 1

# LLM for compression
compression_llm = from_litellm(model="gpt-4o-mini")


# =============================================================================
# Compression Callback
# =============================================================================


async def before_model_compression_callback(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> Optional[LlmResponse]:
    """Compress context before LLM call when threshold exceeded."""

    if not llm_request.contents:
        return None

    # Convert ADK Content (Pydantic) to dicts, then use context_kit's from_google
    content_dicts = [c.model_dump(exclude_none=True) for c in llm_request.contents]

    ctx = Context.from_google(content_dicts)
    token_count = ctx.estimate_tokens()

    if token_count <= TOKEN_THRESHOLD:
        print_info(f"Context: ~{token_count} tokens (threshold: {TOKEN_THRESHOLD})")
        return None

    # Compress using LLM-based summarization
    print_section("Auto-Compression Triggered")
    print_info(f"Tokens: {token_count} > {TOKEN_THRESHOLD}")

    compressed = await ctx.compress_by_model(
        llm=compression_llm, keep_recent=KEEP_RECENT
    )
    tokens_after = compressed.estimate_tokens()

    print_info(f"Before: {len(ctx)} msgs, ~{token_count} tokens")
    print_info(f"After:  {len(compressed)} msgs, ~{tokens_after} tokens")
    print_info(
        f"Saved: {token_count - tokens_after} tokens ({100*(1-tokens_after/token_count):.0f}%)"
    )

    # Convert back: to_google returns dicts, wrap in types.Content
    compressed_dicts, _ = compressed.to_google()
    llm_request.contents = [types.Content(**d) for d in compressed_dicts]

    # Update hash after compression
    _last_content_hash = hash(str(compressed_dicts))

    return None


# =============================================================================
# Agent (using context_kit's pre-built tools)
# =============================================================================
select_tools = get_select_tools(str(BASE_PATH))

root_agent = LlmAgent(
    name="compressing_agent",
    model=LiteLlm(model="openai/gpt-4o-mini"),
    instruction=f"You are a helpful assistant. Workspace: {BASE_PATH}",
    tools=[FunctionTool(t) for t in select_tools],
    before_model_callback=before_model_compression_callback,
)


# =============================================================================
# Main
# =============================================================================
async def main():
    # Set exception handler to silence litellm's LoggingWorker errors
    asyncio.get_event_loop().set_exception_handler(_silent_exception_handler)

    print_header("ADK Agent + Context-Kit Auto-Compression")
    print_info(f"Threshold: {TOKEN_THRESHOLD} tokens | Keep recent: {KEEP_RECENT}")

    print_section("Tools (from context_kit.tools)")
    for t in select_tools:
        print_item(t.__name__)

    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name="demo", user_id="user")
    runner = Runner(agent=root_agent, app_name="demo", session_service=session_service)

    print_section("Interaction")
    queries = [
        "List the project structure",
        "Search for 'compress' in Python files",
        "Read context.py lines 1-50",
        "Search for 'def compress'",
        "Read context.py lines 200-300",
        "Summarize the compression features",
    ]

    for q in queries:
        print(f"\n[green]User:[/green] {q}")
        response = ""
        for event in runner.run(
            user_id="user",
            session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part(text=q)]),
        ):
            if hasattr(event, "content") and event.content:
                for part in event.content.parts:
                    if hasattr(part, "text") and part.text:
                        response += part.text
        print(
            f"[magenta]Agent:[/magenta] {response[:300]}..."
            if len(response) > 300
            else f"[magenta]Agent:[/magenta] {response}"
        )

    print_done()


if __name__ == "__main__":
    asyncio.run(main())
