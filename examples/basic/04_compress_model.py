"""Context compression using LLM (compress_by_model).

Demonstrates model-based context compression:
- Uses LLM to summarize older conversation turns
- Keeps recent turns intact
- Summary inserted as system message

Usage:
    cd context-kit && python examples/basic/04_compress_model.py

Requirements:
    pip install litellm  # or openai/anthropic
    export OPENAI_API_KEY=...  # or other provider key
"""

import asyncio

from context_kit import Context
from context_kit.llm import from_litellm
from examples.util import print_header, print_info, print_section


def create_long_conversation():
    """Create a longer conversation to demonstrate summarization."""
    return [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "I want to build a web scraper in Python."},
        {
            "role": "assistant",
            "content": "Great! I recommend using requests for HTTP and BeautifulSoup for parsing HTML.",
        },
        {"role": "user", "content": "How do I handle rate limiting?"},
        {
            "role": "assistant",
            "content": "Use time.sleep() between requests, typically 1-2 seconds. Consider using a session object for connection pooling.",
        },
        {"role": "user", "content": "What about JavaScript-rendered pages?"},
        {
            "role": "assistant",
            "content": "For JS-heavy sites, use Selenium or Playwright. They run a real browser to execute JavaScript.",
        },
        {"role": "user", "content": "Can you show me a simple example?"},
        {
            "role": "assistant",
            "content": "Here's a basic example:\n```python\nimport requests\nfrom bs4 import BeautifulSoup\n\nresponse = requests.get('https://example.com')\nsoup = BeautifulSoup(response.text, 'html.parser')\nprint(soup.title.text)\n```",
        },
        {"role": "user", "content": "How do I extract all links?"},
        {
            "role": "assistant",
            "content": "Use: links = [a['href'] for a in soup.find_all('a', href=True)]",
        },
        {"role": "user", "content": "Now I want to save the data to a database."},
    ]


async def main():
    print_header("compress_by_model Demo")

    messages = create_long_conversation()
    ctx = Context.from_openai(messages)

    print_section("Original Context")
    print_info(f"Messages: {len(ctx)}, Tokens: ~{ctx.estimate_tokens()}")
    print_info("Turns: 6 (user-assistant pairs)")

    # Create LLM callable
    print_section("Compressing with LLM...")
    print_info("Using gpt-4o-mini to summarize older turns")

    try:
        llm = from_litellm(model="gpt-4o-mini")
        compressed = await ctx.compress_by_model(llm, keep_recent=2)

        print_section("Compressed Context")
        print_info(
            f"Messages: {len(compressed)}, Tokens: ~{compressed.estimate_tokens()}"
        )

        print_section("Result Messages")
        for msg in compressed.messages:
            role = msg.role
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            if len(content) > 100:
                content = content[:100] + "..."
            print_info(f"  [{role}] {content}")

    except Exception as e:
        print_info(f"Error: {e}")
        print_info("Make sure OPENAI_API_KEY is set and litellm is installed")


if __name__ == "__main__":
    asyncio.run(main())
