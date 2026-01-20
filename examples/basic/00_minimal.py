"""Minimal example - Context basics in 20 lines.

This example demonstrates the core Context class:
- Create from dict messages
- Estimate tokens and display usage
- Add messages
- Export to different formats

Usage:
    cd context-kit && python examples/basic/00_minimal.py
"""

from context_kit import Context
from examples.util import print_header, print_info, print_section


def main():
    print_header("Context Basics")

    # Create context from messages
    print_section("1. Create Context")
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is context engineering?"},
        {
            "role": "assistant",
            "content": "Context engineering is the practice of managing LLM context windows.",
        },
    ]
    ctx = Context.from_dict(messages)
    print_info(f"Created: {len(ctx)} messages, ~{ctx.estimate_tokens()} tokens")

    # Visualize token usage
    print_section("2. Display Token Usage")
    ctx.display(max_tokens=4000)

    # Add a message (immutable - returns new Context)
    print_section("3. Add Message")
    ctx = ctx.add_message("user", "Tell me more.")
    print_info(f"After add: {len(ctx)} messages")

    # Export to provider formats
    print_section("4. Export Formats")
    openai_msgs = ctx.to_openai()
    anthropic_msgs, system = ctx.to_anthropic()
    print_info(f"OpenAI: {len(openai_msgs)} messages")
    print_info(f"Anthropic: {len(anthropic_msgs)} messages, system='{system[:30]}...'")


if __name__ == "__main__":
    main()
