"""Select tools example - JIT Context Retrieval (Progressive Disclosure).

Demonstrates the select module pattern: list_dir -> grep -> read_file
This pattern allows agents to navigate codebases efficiently.

Usage:
    cd context-kit && python examples/basic/01_select_tools.py
"""

from context_kit.select import find, grep, list_dir, read_file
from examples.util import print_header, print_info, print_item, print_section


def main():
    print_header("JIT Context Retrieval (Select Tools)")

    # 1. list_dir - understand structure
    print_section("1. list_dir - Explore directory structure")
    entries = list_dir(".", max_depth=1)
    if isinstance(entries, str):
        print_info(f"Error: {entries}")
        return

    for e in entries[:8]:
        print_item(f"[{e.type}] {e.path}")

    # 2. find - discover files by pattern
    print_section("2. find - Discover Python files")
    files = find(".", name="*.py", type="file", max_depth=2)
    if isinstance(files, str):
        print_info(f"Error: {files}")
        return

    for f in files[:5]:
        print_item(f)
    if len(files) > 5:
        print_info(f"  ... and {len(files) - 5} more")

    # 3. grep - search content
    print_section("3. grep - Search for function definitions")
    matches = grep("def ", ".", file_pattern="*.py", max_results=5)
    if isinstance(matches, str):
        print_info(f"Error: {matches}")
        return

    for m in matches:
        print_item(f"{m.file}:{m.line} {m.content.strip()[:40]}")

    # 4. read_file - load specific content
    if matches:
        print_section(f"4. read_file - Read {matches[0].file}")
        content = read_file(matches[0].file, start_line=1, end_line=10)
        if isinstance(content, str):
            print_info(f"Error: {content}")
            return

        print_info(f"Lines 1-{content.end_line} of {content.total_lines}")
        for line in content.content.split("\n")[:8]:
            print_info(f"  {line}")


if __name__ == "__main__":
    main()
