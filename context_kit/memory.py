"""Memory module - Context Persistence following Claude Memory Tool interface.

Provides tools for persisting information outside the context window.
Client-side storage with path traversal protection and security constraints.

Commands follow Claude Memory Tool specification:
- view: View directory contents or file contents
- create: Create a new file (fails if exists)
- str_replace: Replace text in a file
- insert: Insert text at a specific line
- delete: Delete a file or directory
- rename: Rename or move a file/directory
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class MemoryConfig:
    """Configuration for memory operations with security constraints.

    Attributes:
        base_path: Root directory for memory storage.
        max_file_size: Maximum file size in bytes (default 1MB).
        max_line_length: Maximum characters per line for viewing.
    """

    def __init__(
        self,
        base_path: str | Path = "./memory",
        max_file_size: int = 1024 * 1024,
        max_line_length: int = 2000,
    ) -> None:
        self.base_path = Path(base_path).resolve()
        self.memory_root = self.base_path / "memories"
        self.max_file_size = max_file_size
        self.max_line_length = max_line_length

    def validate_path(self, path: str) -> Path:
        """Validate and resolve memory paths with traversal protection.

        Args:
            path: Path starting with /memories.

        Returns:
            Resolved full path.

        Raises:
            ValueError: If path is invalid or escapes /memories.
        """
        if not path.startswith("/memories"):
            raise ValueError(f"Path must start with /memories, got: {path}")

        relative_path = path[len("/memories") :].lstrip("/")
        full_path = (
            self.memory_root / relative_path if relative_path else self.memory_root
        )

        try:
            full_path.resolve().relative_to(self.memory_root.resolve())
        except ValueError as e:
            raise ValueError(f"Path {path} would escape /memories directory") from e

        return full_path


# Global configuration
_memory_config: MemoryConfig | None = None


def init(
    path: str | Path = "./memory",
    max_file_size: int = 1024 * 1024,
    max_line_length: int = 2000,
) -> MemoryConfig:
    """Initialize or configure the memory module.

    Creates the memories directory if it doesn't exist.

    Args:
        path: Root directory for memory storage.
        max_file_size: Maximum file size in bytes.
        max_line_length: Maximum line length for viewing.

    Returns:
        The configuration object.

    Example:
        >>> memory.init(path="./my_memory")
    """
    global _memory_config
    _memory_config = MemoryConfig(
        base_path=path,
        max_file_size=max_file_size,
        max_line_length=max_line_length,
    )
    memory_root = _memory_config.memory_root
    if memory_root.exists():
        logger.info("Using existing memory at: %s", memory_root)
    else:
        memory_root.mkdir(parents=True, exist_ok=True)
        logger.info("Created new memory at: %s", memory_root)
    return _memory_config


def _get_memory_config() -> MemoryConfig:
    """Get current configuration, initializing if needed."""
    global _memory_config
    if _memory_config is None:
        return init()
    return _memory_config


def _get_human_readable_size(size_bytes: int) -> str:
    """Convert bytes to human-readable size string."""
    if size_bytes < 1024:
        return f"{size_bytes}B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f}K"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f}M"
    else:
        return f"{size_bytes / (1024 * 1024 * 1024):.1f}G"


def _get_dir_size(dir_path: Path) -> int:
    """Get total size of a directory."""
    total = 0
    try:
        for entry in dir_path.rglob("*"):
            if entry.is_file():
                total += entry.stat().st_size
    except (OSError, PermissionError):
        pass
    return total


def view(
    path: str = "/memories",
    view_range: Optional[list[int]] = None,  # noqa: UP007
    config: MemoryConfig | None = None,
) -> str:
    """View directory contents or file contents.

    Args:
        path: Path to directory or file (e.g., "/memories" or "/memories/notes.md").
        view_range: Optional [start_line, end_line] for partial view. Use -1 for end.
        config: Optional custom configuration.

    Returns:
        Directory listing with sizes or file contents with line numbers.

    Example:
        >>> print(memory.view("/memories"))
        Here're the files and directories up to 2 levels deep in /memories, ...
        4.0K    /memories
        1.5K    /memories/notes.md

        >>> print(memory.view("/memories/notes.md"))
        Here's the content of /memories/notes.md with line numbers:
             1    # Notes
             2    My notes here
    """
    cfg = config or _get_memory_config()
    full_path = cfg.validate_path(path)

    if not full_path.exists():
        return f"The path {path} does not exist. Please provide a valid path."

    if full_path.is_dir():
        try:
            # Collect all items up to 2 levels deep
            items: list[tuple[str, int]] = []

            # Add the root directory itself
            root_size = _get_dir_size(full_path)
            items.append((path, root_size))

            # Walk up to 2 levels
            for item in sorted(full_path.iterdir()):
                # Skip hidden items and node_modules
                if item.name.startswith(".") or item.name == "node_modules":
                    continue

                item_path = (
                    f"{path}/{item.name}"
                    if path != "/memories"
                    else f"/memories/{item.name}"
                )

                if item.is_file():
                    items.append((item_path, item.stat().st_size))
                elif item.is_dir():
                    dir_size = _get_dir_size(item)
                    items.append((item_path, dir_size))
                    # Second level
                    for subitem in sorted(item.iterdir()):
                        if (
                            subitem.name.startswith(".")
                            or subitem.name == "node_modules"
                        ):
                            continue
                        subitem_path = f"{item_path}/{subitem.name}"
                        if subitem.is_file():
                            items.append((subitem_path, subitem.stat().st_size))
                        elif subitem.is_dir():
                            items.append((subitem_path, _get_dir_size(subitem)))

            result = (
                f"Here're the files and directories up to 2 levels deep in {path}, "
                "excluding hidden items and node_modules:"
            )

            for item_path, size in items:
                size_str = _get_human_readable_size(size)
                result += f"\n{size_str}\t{item_path}"
            return result
        except Exception as e:
            raise RuntimeError(f"Cannot read directory {path}: {e}") from e

    elif full_path.is_file():
        try:
            content = full_path.read_text(encoding="utf-8")
            lines = content.splitlines()

            # Check line limit
            if len(lines) > 999999:
                return f"File {path} exceeds maximum line limit of 999,999 lines."

            if view_range:
                start_line = max(1, view_range[0]) - 1
                end_line = len(lines) if view_range[1] == -1 else view_range[1]
                lines = lines[start_line:end_line]
                start_num = start_line + 1
            else:
                start_num = 1

            result = f"Here's the content of {path} with line numbers:"
            for i, line in enumerate(lines):
                line_num = i + start_num
                result += f"\n{line_num:6d}\t{line}"
            return result
        except Exception as e:
            raise RuntimeError(f"Cannot read file {path}: {e}") from e
    else:
        return f"The path {path} does not exist. Please provide a valid path."


def create(
    path: str,
    file_text: str,
    config: MemoryConfig | None = None,
) -> str:
    """Create a new file.

    Args:
        path: Path for the file (e.g., "/memories/notes.md").
        file_text: Content to write.
        config: Optional custom configuration.

    Returns:
        Success message or error message if file exists.

    Raises:
        ValueError: If path is invalid or content too large.

    Example:
        >>> memory.create("/memories/notes.md", "# My Notes\\n\\nContent here")
        'File created successfully at: /memories/notes.md'
    """
    cfg = config or _get_memory_config()
    full_path = cfg.validate_path(path)

    # Check if file already exists
    if full_path.exists():
        return f"Error: File {path} already exists"

    # Validate content size
    if len(file_text.encode("utf-8")) > cfg.max_file_size:
        raise ValueError(f"Content exceeds maximum size of {cfg.max_file_size} bytes")

    full_path.parent.mkdir(parents=True, exist_ok=True)
    full_path.write_text(file_text, encoding="utf-8")
    return f"File created successfully at: {path}"


def _find_line_numbers(content: str, search_str: str) -> list[int]:
    """Find all line numbers where search_str appears."""
    lines = content.splitlines()
    line_numbers = []
    for i, line in enumerate(lines, 1):
        if search_str in line:
            line_numbers.append(i)
    return line_numbers


def str_replace(
    path: str,
    old_str: str,
    new_str: str,
    config: MemoryConfig | None = None,
) -> str:
    """Replace text in a file.

    The old_str must appear exactly once in the file (uniqueness requirement).

    Args:
        path: Path to the file.
        old_str: Text to find (must be unique).
        new_str: Text to replace with.
        config: Optional custom configuration.

    Returns:
        Success message with snippet of edited file.

    Example:
        >>> memory.str_replace("/memories/config.md", "color: blue", "color: green")
        'The memory file has been edited.'
    """
    cfg = config or _get_memory_config()
    full_path = cfg.validate_path(path)

    if not full_path.exists() or full_path.is_dir():
        return f"Error: The path {path} does not exist. Please provide a valid path."

    content = full_path.read_text(encoding="utf-8")
    count = content.count(old_str)

    if count == 0:
        return f"No replacement was performed, old_str `{old_str}` did not appear verbatim in {path}."
    elif count > 1:
        line_numbers = _find_line_numbers(content, old_str)
        return f"No replacement was performed. Multiple occurrences of old_str `{old_str}` in lines: {line_numbers}. Please ensure it is unique"

    new_content = content.replace(old_str, new_str)
    full_path.write_text(new_content, encoding="utf-8")

    # Return success with a snippet showing the edited area
    new_lines = new_content.splitlines()
    # Find where the replacement happened
    for i, line in enumerate(new_lines):
        if new_str in line:
            # Show context around the edit (3 lines before and after)
            start = max(0, i - 2)
            end = min(len(new_lines), i + 3)
            snippet_lines = []
            for j in range(start, end):
                snippet_lines.append(f"{j + 1:6d}\t{new_lines[j]}")
            snippet = "\n".join(snippet_lines)
            return f"The memory file has been edited.\n{snippet}"

    return "The memory file has been edited."


def insert(
    path: str,
    insert_line: int,
    insert_text: str,
    config: MemoryConfig | None = None,
) -> str:
    """Insert text at a specific line.

    Args:
        path: Path to the file.
        insert_line: Line number where text should be inserted (0-indexed).
        insert_text: Text to insert.
        config: Optional custom configuration.

    Returns:
        Success message or error message.

    Example:
        >>> memory.insert("/memories/todo.md", 2, "- New task")
        'The file /memories/todo.md has been edited.'
    """
    cfg = config or _get_memory_config()
    full_path = cfg.validate_path(path)

    if not full_path.exists() or full_path.is_dir():
        return f"Error: The path {path} does not exist"

    lines = full_path.read_text(encoding="utf-8").splitlines()
    n_lines = len(lines)

    if insert_line < 0 or insert_line > n_lines:
        return (
            f"Error: Invalid `insert_line` parameter: {insert_line}. "
            f"It should be within the range of lines of the file: [0, {n_lines}]"
        )

    lines.insert(insert_line, insert_text.rstrip("\n"))
    full_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"The file {path} has been edited."


def delete(
    path: str,
    config: MemoryConfig | None = None,
) -> str:
    """Delete a file or directory.

    Deletes directories recursively with all contents.

    Args:
        path: Path to delete.
        config: Optional custom configuration.

    Returns:
        Success message or error message.

    Example:
        >>> memory.delete("/memories/old_notes.md")
        'Successfully deleted /memories/old_notes.md'
    """
    cfg = config or _get_memory_config()
    full_path = cfg.validate_path(path)

    if path == "/memories":
        return "Error: Cannot delete the /memories directory itself"

    if not full_path.exists():
        return f"Error: The path {path} does not exist"

    if full_path.is_file():
        full_path.unlink()
        return f"Successfully deleted {path}"
    elif full_path.is_dir():
        shutil.rmtree(full_path)
        return f"Successfully deleted {path}"
    else:
        return f"Error: The path {path} does not exist"


def rename(
    old_path: str,
    new_path: str,
    config: MemoryConfig | None = None,
) -> str:
    """Rename or move a file/directory.

    Args:
        old_path: Source path.
        new_path: Destination path.
        config: Optional custom configuration.

    Returns:
        Success message or error message.

    Example:
        >>> memory.rename("/memories/draft.md", "/memories/final.md")
        'Successfully renamed /memories/draft.md to /memories/final.md'

        >>> memory.rename("/memories/draft.md", "/memories/existing.md")
        'Error: The destination /memories/existing.md already exists'
    """
    cfg = config or _get_memory_config()
    old_full_path = cfg.validate_path(old_path)
    new_full_path = cfg.validate_path(new_path)

    if not old_full_path.exists():
        return f"Error: The path {old_path} does not exist"
    if new_full_path.exists():
        return f"Error: The destination {new_path} already exists"

    new_full_path.parent.mkdir(parents=True, exist_ok=True)
    old_full_path.rename(new_full_path)
    return f"Successfully renamed {old_path} to {new_path}"


def clear_all(config: MemoryConfig | None = None) -> str:
    """Clear all memory data.

    Args:
        config: Optional custom configuration.

    Returns:
        Success message.

    Example:
        >>> memory.clear_all()
        'All memory cleared'
    """
    cfg = config or _get_memory_config()

    if cfg.memory_root.exists():
        shutil.rmtree(cfg.memory_root)
    cfg.memory_root.mkdir(parents=True, exist_ok=True)
    return "All memory cleared"
