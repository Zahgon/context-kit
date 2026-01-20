"""Agent-ready tool functions.

Pre-wrapped functions with LLM-friendly signatures and string returns.
Use factory functions to create tools bound to specific configurations.

Example:
    memory_tools = get_memory_tools("/path/to/memory")
    select_tools = get_select_tools("/path/to/workspace")
    all_tools = memory_tools + select_tools
"""

from context_kit import memory, select
from context_kit.memory import MemoryConfig
from context_kit.select import SelectConfig


def get_memory_tools(path: str) -> list:
    """Create memory tools bound to a specific path.

    Args:
        path: Base directory for memory storage.

    Returns:
        List of tool functions [memory_read, memory_write, memory_update, memory_delete].
    """
    config: MemoryConfig = memory.init(path=path)

    def memory_read(path: str) -> str:
        """Read a file or list directory contents from memory.

        Args:
            path: Path to read, e.g. "/memories" for root or "/memories/notes.md" for file.

        Returns:
            File content with line numbers, or directory listing.
        """
        return memory.view(path, config=config)

    def memory_write(path: str, content: str) -> str:
        """Create a new file in memory.

        Args:
            path: File path starting with /memories/, e.g. "/memories/notes.md".
            content: Text content to write.

        Returns:
            Success message or error description.
        """
        try:
            return memory.create(path, content, config=config)
        except Exception as e:
            return f"Error: {e}"

    def memory_update(path: str, old_text: str, new_text: str) -> str:
        """Replace text in a memory file.

        Args:
            path: File path to edit, e.g. "/memories/notes.md".
            old_text: Exact text to find (must be unique in file).
            new_text: Text to replace with.

        Returns:
            Success message showing the edit, or error description.
        """
        try:
            return memory.str_replace(path, old_text, new_text, config=config)
        except Exception as e:
            return f"Error: {e}"

    def memory_delete(path: str) -> str:
        """Delete a file or directory from memory.

        Args:
            path: Path to delete, e.g. "/memories/old_notes.md".

        Returns:
            Success message or error description.
        """
        try:
            return memory.delete(path, config=config)
        except Exception as e:
            return f"Error: {e}"

    return [memory_read, memory_write, memory_update, memory_delete]


def get_select_tools(base_path: str, max_depth: int = 5, max_results: int = 50) -> list:
    """Create select tools bound to a specific base path.

    Args:
        base_path: Root directory for file operations (security boundary).
        max_depth: Maximum directory depth for traversal.
        max_results: Maximum number of search results.

    Returns:
        List of tool functions [file_list, file_search, file_read].
    """
    config: SelectConfig = SelectConfig(
        base_path=base_path,
        max_depth=max_depth,
        max_results=max_results,
    )

    def file_list(path: str = ".", pattern: str = None) -> str:
        """List files and directories.

        Args:
            path: Directory path to list (default: current directory).
            pattern: Optional glob pattern to filter, e.g. "*.py".

        Returns:
            List of files and directories with types.
        """
        entries = select.list_dir(path, pattern=pattern, config=config)
        if isinstance(entries, str):
            return entries
        return "\n".join(
            f"[{'dir' if e.type == 'directory' else 'file'}] {e.path}" for e in entries
        )

    def file_search(pattern: str, path: str = ".", file_pattern: str = None) -> str:
        """Search for text pattern in files.

        Args:
            pattern: Regex pattern to search for.
            path: Directory to search in (default: current directory).
            file_pattern: Optional glob to filter files, e.g. "*.py".

        Returns:
            Matching lines with file paths and line numbers.
        """
        matches = select.grep(pattern, path, file_pattern=file_pattern, config=config)
        if isinstance(matches, str):
            return matches
        if not matches:
            return "No matches found."
        return "\n".join(f"{m.file}:{m.line}: {m.content}" for m in matches)

    def file_read(path: str, start_line: int = None, end_line: int = None) -> str:
        """Read file content.

        Args:
            path: File path to read.
            start_line: Optional starting line number (1-indexed).
            end_line: Optional ending line number (1-indexed).

        Returns:
            File content with line numbers.
        """
        result = select.read_file(
            path, start_line=start_line, end_line=end_line, config=config
        )
        if isinstance(result, str):
            return result
        lines = result.content.split("\n")
        numbered = "\n".join(
            f"{i:4d}: {line}" for i, line in enumerate(lines, result.start_line)
        )
        return f"{result.path} ({result.total_lines} lines)\n{numbered}"

    return [file_list, file_search, file_read]


def get_all_tools(memory_path: str, select_path: str, **kwargs) -> list:
    """Create all tools bound to specific paths.

    Args:
        memory_path: Base directory for memory storage.
        select_path: Root directory for file operations.
        **kwargs: Additional arguments for select tools (max_depth, max_results).

    Returns:
        List of all tool functions.
    """
    return get_memory_tools(memory_path) + get_select_tools(select_path, **kwargs)
