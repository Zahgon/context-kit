"""Context compression using rules (compress_by_rule).

Demonstrates rule-based context compression aligned with Claude Context Editing API:
- Clear old tool results (keep recent N)
- Optionally clear thinking blocks
- Visual before/after comparison with Context.display()

Usage:
    cd context-kit && python examples/basic/03_compress_rules.py
"""

from context_kit import Context
from examples.util import print_header, print_info, print_section


def create_conversation_with_tools():
    """Create a sample conversation with tool calls (larger content for demo)."""
    # Simulate realistic file content sizes
    config_content = (
        '{"debug": true, "port": 8080, "host": "localhost", "options": '
        + str({f"key_{i}": f"value_{i}" for i in range(50)})
        + "}"
    )
    grep_content = "\n".join(
        [f"file_{i}.py:{i*10}: try:\n    result = process()" for i in range(20)]
    )
    main_content = "\n".join(
        [f"def function_{i}():\n    # Implementation\n    pass\n" for i in range(30)]
    )

    return [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Read the config file"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "config.json"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": config_content,
            "name": "read_file",
            "tool_call_id": "call_1",
        },
        {
            "role": "assistant",
            "content": "The config has debug=true, port=8080, host=localhost.",
        },
        {"role": "user", "content": "Search for error handling code"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {
                        "name": "grep",
                        "arguments": '{"pattern": "try.*except"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": grep_content,
            "name": "grep",
            "tool_call_id": "call_2",
        },
        {"role": "assistant", "content": "Found error handling in multiple files."},
        {"role": "user", "content": "Now read the main.py file"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "main.py"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": main_content,
            "name": "read_file",
            "tool_call_id": "call_3",
        },
        {
            "role": "assistant",
            "content": "Here's the main.py content with 30 functions.",
        },
    ]


def create_conversation_with_thinking():
    """Create a sample conversation with thinking blocks."""
    long_thinking = "Let me think step by step. " * 20
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 15 * 23?"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": long_thinking + "15 * 23 = 345"},
                {"type": "text", "text": "15 * 23 = 345"},
            ],
        },
        {"role": "user", "content": "What about 87 / 3?"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": long_thinking + "87 / 3 = 29"},
                {"type": "text", "text": "87 / 3 = 29"},
            ],
        },
        {"role": "user", "content": "And sqrt(144)?"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": long_thinking + "sqrt(144) = 12"},
                {"type": "text", "text": "sqrt(144) = 12"},
            ],
        },
    ]


def main():
    print_header("compress_by_rule Demo")

    # Demo 1: Clear old tool results with before/after comparison
    print_section("1. Clear Old Tool Results")
    messages = create_conversation_with_tools()
    ctx = Context.from_dict(messages)

    print_info("Before compression:")
    ctx.display(max_tokens=4000)

    compressed = ctx.compress_by_rule(keep_tool_uses=1)

    print_info("\nAfter keep_tool_uses=1:")
    compressed.display(max_tokens=4000)

    # Show what was cleared
    for msg in compressed.messages:
        if msg.role == "tool":
            status = "[CLEARED]" if msg.metadata.get("cleared") else "[KEPT]"
            print_info(f"  {status} {msg.name}")

    # Demo 2: Clear thinking blocks
    print_section("2. Clear Thinking Blocks")
    thinking_messages = create_conversation_with_thinking()
    ctx = Context.from_dict(thinking_messages)

    print_info("Before compression:")
    ctx.display(max_tokens=4000)

    compressed = ctx.compress_by_rule(
        keep_tool_uses=10,
        clear_thinking=True,
        keep_thinking_turns=1,
    )

    print_info("\nAfter clear_thinking=True, keep_thinking_turns=1:")
    compressed.display(max_tokens=4000)


if __name__ == "__main__":
    main()
