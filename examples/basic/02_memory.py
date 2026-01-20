"""Memory example - Context Persistence (Claude Memory Tool interface).

Demonstrates the memory module for persistent agent memory:
- create, view, str_replace, insert, delete, rename

Usage:
    cd context-kit && python examples/basic/02_memory.py
"""

import tempfile

from context_kit import memory
from examples.util import print_header, print_info, print_section


def main():
    print_header("Context Persistence (Memory Tools)")

    with tempfile.TemporaryDirectory() as tmpdir:
        memory.init(path=tmpdir)

        # 1. create - Create a file
        print_section("1. create - Create analysis file")
        result = memory.create(
            "/memories/analysis.md",
            "# JWT Module Analysis\n\n- Entry point: login()\n- Dependencies: utils.py",
        )
        print_info(result)

        # 2. view - View directory
        print_section("2. view - List directory")
        listing = memory.view("/memories")
        print_info(listing)

        # 3. view - View file contents
        print_section("3. view - Read file")
        content = memory.view("/memories/analysis.md")
        print_info(content)

        # 4. str_replace - Replace text
        print_section("4. str_replace - Update text")
        result = memory.str_replace(
            "/memories/analysis.md",
            "Entry point: login()",
            "Entry point: authenticate()",
        )
        print_info(result)

        # 5. insert - Insert text at line
        print_section("5. insert - Add line")
        result = memory.insert("/memories/analysis.md", 3, "- Security: JWT tokens")
        print_info(result)

        # 6. View updated content
        print_section("6. view - Updated content")
        content = memory.view("/memories/analysis.md")
        print_info(content)

        # 7. rename - Rename file
        print_section("7. rename - Rename file")
        result = memory.rename("/memories/analysis.md", "/memories/jwt_analysis.md")
        print_info(result)

        # 8. Final state
        print_section("8. view - Final state")
        listing = memory.view("/memories")
        print_info(listing)


if __name__ == "__main__":
    main()
