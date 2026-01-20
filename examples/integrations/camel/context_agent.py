"""
CAMEL Agent with context-kit Select, Memory tools, and Context Visualization.

This example demonstrates:
- Registering Select tools (list_dir, grep, read_file) for codebase exploration
- Registering Memory tools (view, create, str_replace) for persistent notes
- Context visualization with token breakdown display

Usage:
    cd context-kit && python examples/integrations/camel/context_agent.py

Requirements:
    pip install camel-ai python-dotenv
"""

import os

import dotenv
from camel.agents import ChatAgent
from camel.toolkits import FunctionTool

from context_kit import Context
from context_kit import tools as context_kit_tools
from examples.util import (
    print_agent,
    print_done,
    print_header,
    print_info,
    print_item,
    print_section,
    print_user,
)

dotenv.load_dotenv()

# Model context window for visualization (default as 32k)
MODEL_MAX_TOKENS = 32_000


def main():
    print_header("CAMEL Agent + Context-Kit Demo")
    print_info("Features: Select Tools + Memory Tools + Context Visualization")

    example_dir = os.path.dirname(os.path.abspath(__file__))

    # Get all context-kit tools (select + memory)
    ctx_tools = [
        FunctionTool(f)
        for f in context_kit_tools.get_all_tools(
            memory_path=example_dir,
            select_path=".",
        )
    ]

    print_section("Registered Tools")
    for tool in ctx_tools:
        print_item(tool.get_function_name())

    # Create CAMEL agent
    chat_agent = ChatAgent(
        system_message="You are a helpful assistant with codebase exploration and persistent memory capabilities.",
        model=("tongyi-qianwen", "qwen-plus"),
        tools=ctx_tools,
    )

    print_section("Agent Interaction")

    # Demo queries showcasing Select and Memory features
    user_queries = [
        # Memory: Create persistent notes
        "Save a note at /memories/project_notes.md with content: '# Project Notes\\n\\n## Key Files\\n- context.py: Core context management\\n- memory.py: Persistent storage'",
        # Select: Explore codebase
        "List the top-level directories in this project",
        # Select: Search for patterns
        "Search for 'class Context' in Python files",
        # Memory: View saved notes
        "View my saved notes",
        # Memory: Update notes
        "Update my notes - replace 'Key Files' with 'Important Files'",
    ]

    for q in user_queries:
        print_user(q)
        response = chat_agent.step(q)
        print_agent(response.msg.content)

    # Context Visualization
    print_section("Context Visualization")
    print_info("Displaying token usage breakdown (like Claude Code's /context)")

    # Get conversation history and visualize
    history, _ = chat_agent.memory.get_context()
    ctx = Context.from_openai(history)

    # Display visual token breakdown
    ctx.display(max_tokens=MODEL_MAX_TOKENS)

    # Show detailed breakdown
    print_section("Token Breakdown Details")
    breakdown = ctx.get_token_breakdown()
    print_info(f"Total tokens: {breakdown.total:,}")
    print_info(f"  - Text: {breakdown.text:,}")
    print_info(f"  - Tool calls: {breakdown.tool_calls:,}")
    print_info(f"  - Tool results: {breakdown.tool_results:,}")
    print_info(f"  - Thinking: {breakdown.thinking:,}")
    print_info(f"  - Images: {breakdown.images:,}")

    # Show context utilization
    utilization = (breakdown.total / MODEL_MAX_TOKENS) * 100
    print_info(
        f"Context utilization: {utilization:.1f}% of {MODEL_MAX_TOKENS:,} tokens"
    )

    print_done()


if __name__ == "__main__":
    main()
