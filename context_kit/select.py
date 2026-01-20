"""Select module.

JIT Context Retrieval: Provides tools for Agent to actively explore and retrieve
external information. For now, focus on file system exploration.

Implements the "Progressive Disclosure" pattern:
    list_dir (structure) -> find (discovery) -> grep (content search) -> read_file (load)

Key design principles:
- References as Context: Use lightweight identifiers (paths) as low-cost tokens
- Progressive Disclosure: Gradually reveal information based on need
- Agent-first: Returns error strings instead of raising exceptions
- Security: Path traversal protection and size limits
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

logger = logging.getLogger(__name__)


@dataclass
class FileEntry:
    """Represents a file or directory entry."""

    path: str
    type: Literal["file", "directory"]
    size: int | None = None  # Size in bytes, None for directories


@dataclass
class GrepMatch:
    """Represents a grep search match."""

    file: str
    line: int
    content: str


@dataclass
class FileContent:
    """Represents file content with metadata."""

    path: str
    content: str
    start_line: int
    end_line: int
    total_lines: int


class SelectConfig:
    """Configuration for select operations with security constraints."""

    def __init__(
        self,
        base_path: str | Path | None = None,
        max_depth: int = 10,
        max_results: int = 100,
        max_file_size: int = 10 * 1024 * 1024,  # 10MB
        max_line_length: int = 2000,
        max_read_lines: int = 1000,
    ) -> None:
        self.base_path = Path(base_path).resolve() if base_path else None
        self.max_depth = max_depth
        self.max_results = max_results
        self.max_file_size = max_file_size
        self.max_line_length = max_line_length
        self.max_read_lines = max_read_lines

    def validate_path(self, path: str | Path) -> Path:
        """Validate and resolve a path, ensuring it's within base_path."""
        path_str = str(path)
        if ".." in path_str or path_str.startswith("~"):
            raise ValueError(f"Path traversal not allowed: {path}")

        resolved = Path(path).resolve()

        if self.base_path is not None:
            try:
                resolved.relative_to(self.base_path)
            except ValueError as err:
                raise ValueError(
                    f"Path '{path}' is outside allowed base path '{self.base_path}'"
                ) from err

        return resolved


# Default global configuration
_default_config = SelectConfig()


def configure(
    base_path: str | Path | None = None,
    max_depth: int = 10,
    max_results: int = 100,
    max_file_size: int = 10 * 1024 * 1024,
    max_line_length: int = 2000,
    max_read_lines: int = 1000,
) -> SelectConfig:
    """Configure global defaults for select operations."""
    global _default_config
    _default_config = SelectConfig(
        base_path=base_path,
        max_depth=max_depth,
        max_results=max_results,
        max_file_size=max_file_size,
        max_line_length=max_line_length,
        max_read_lines=max_read_lines,
    )
    if base_path:
        logger.info("Select configured with base_path: %s", _default_config.base_path)
    return _default_config


def list_dir(
    path: str | Path = ".",
    max_depth: int | None = None,
    pattern: str | None = None,
    config: SelectConfig | None = None,
) -> list[FileEntry] | str:
    """List directory contents with optional depth and pattern filtering.

    Args:
        path: Directory path to list.
        max_depth: Maximum depth to recurse (1 = current dir only).
        pattern: Glob pattern to filter entries (e.g., "*.py").
        config: Optional custom configuration.

    Returns:
        List of FileEntry objects, or error string if failed.
    """
    try:
        cfg = config or _default_config
        resolved_path = cfg.validate_path(path)
        effective_max_depth = max_depth if max_depth is not None else cfg.max_depth

        if not resolved_path.exists():
            return f"Error: Path does not exist: {path}"
        if not resolved_path.is_dir():
            return f"Error: Path is not a directory: {path}"

        entries: list[FileEntry] = []

        def _walk(current_path: Path, current_depth: int) -> None:
            if current_depth > effective_max_depth:
                return

            try:
                items = sorted(current_path.iterdir(), key=lambda p: p.name.lower())
            except PermissionError:
                return

            for item in items:
                if item.name.startswith("."):
                    continue

                if pattern and not fnmatch.fnmatch(item.name, pattern):
                    if not item.is_dir():
                        continue

                try:
                    rel_path = str(item.relative_to(resolved_path))
                except ValueError:
                    rel_path = str(item)

                if item.is_dir():
                    entries.append(FileEntry(path=rel_path, type="directory"))
                    _walk(item, current_depth + 1)
                else:
                    try:
                        size = item.stat().st_size
                    except OSError:
                        size = None
                    entries.append(FileEntry(path=rel_path, type="file", size=size))

        _walk(resolved_path, 1)
        return entries

    except Exception as e:
        return f"Error: {e}"


def find(
    path: str | Path = ".",
    name: str | None = None,
    type: Literal["file", "dir"] | None = None,
    max_depth: int | None = None,
    config: SelectConfig | None = None,
) -> list[str] | str:
    """Find files or directories by name pattern and type.

    Args:
        path: Directory path to search in.
        name: Glob pattern to match names (e.g., "*.py", "test_*").
        type: Filter by type - "file" or "dir".
        max_depth: Maximum depth to recurse.
        config: Optional custom configuration.

    Returns:
        List of matching paths, or error string if failed.
    """
    try:
        cfg = config or _default_config
        resolved_path = cfg.validate_path(path)
        effective_max_depth = max_depth if max_depth is not None else cfg.max_depth

        if not resolved_path.exists():
            return f"Error: Path does not exist: {path}"
        if not resolved_path.is_dir():
            return f"Error: Path is not a directory: {path}"

        results: list[str] = []

        def _walk(current_path: Path, current_depth: int) -> None:
            if current_depth > effective_max_depth:
                return

            try:
                items = sorted(current_path.iterdir(), key=lambda p: p.name.lower())
            except PermissionError:
                return

            for item in items:
                if item.name.startswith("."):
                    continue

                is_dir = item.is_dir()

                if type == "file" and is_dir:
                    _walk(item, current_depth + 1)
                    continue
                if type == "dir" and not is_dir:
                    continue

                if name and not fnmatch.fnmatch(item.name, name):
                    if is_dir:
                        _walk(item, current_depth + 1)
                    continue

                try:
                    rel_path = str(item.relative_to(resolved_path))
                except ValueError:
                    rel_path = str(item)

                results.append(rel_path)

                if is_dir:
                    _walk(item, current_depth + 1)

        _walk(resolved_path, 1)
        return results

    except Exception as e:
        return f"Error: {e}"


def grep(
    pattern: str,
    path: str | Path = ".",
    file_pattern: str | None = None,
    ignore_case: bool = False,
    max_results: int | None = None,
    config: SelectConfig | None = None,
) -> list[GrepMatch] | str:
    """Search for a pattern in files using regex.

    Args:
        pattern: Regular expression pattern to search for.
        path: File or directory path to search in.
        file_pattern: Glob pattern to filter files (e.g., "*.py").
        ignore_case: Whether to ignore case in matching.
        max_results: Maximum number of matches to return.
        config: Optional custom configuration.

    Returns:
        List of GrepMatch objects, or error string if failed.
    """
    try:
        cfg = config or _default_config
        resolved_path = cfg.validate_path(path)
        effective_max_results = (
            max_results if max_results is not None else cfg.max_results
        )

        flags = re.IGNORECASE if ignore_case else 0
        try:
            regex = re.compile(pattern, flags)
        except re.error as e:
            return f"Error: Invalid regex pattern: {e}"

        matches: list[GrepMatch] = []

        def _search_file(file_path: Path) -> None:
            nonlocal matches
            if len(matches) >= effective_max_results:
                return

            try:
                file_size = file_path.stat().st_size
                if file_size > cfg.max_file_size:
                    return
            except OSError:
                return

            try:
                with open(file_path, encoding="utf-8", errors="ignore") as f:
                    for line_num, line in enumerate(f, start=1):
                        if len(matches) >= effective_max_results:
                            break
                        if regex.search(line):
                            content = line.rstrip()
                            if len(content) > cfg.max_line_length:
                                content = content[: cfg.max_line_length] + "..."

                            try:
                                rel_path = str(file_path.relative_to(resolved_path))
                            except ValueError:
                                rel_path = str(file_path)

                            matches.append(
                                GrepMatch(file=rel_path, line=line_num, content=content)
                            )
            except (OSError, UnicodeDecodeError):
                pass

        if resolved_path.is_file():
            _search_file(resolved_path)
        else:
            for root, dirs, files in os.walk(resolved_path):
                dirs[:] = [d for d in dirs if not d.startswith(".")]

                for filename in files:
                    if len(matches) >= effective_max_results:
                        break

                    if filename.startswith("."):
                        continue

                    if file_pattern and not fnmatch.fnmatch(filename, file_pattern):
                        continue

                    file_path = Path(root) / filename
                    _search_file(file_path)

        return matches

    except Exception as e:
        return f"Error: {e}"


def read_file(
    path: str | Path,
    start_line: int | None = None,
    end_line: int | None = None,
    config: SelectConfig | None = None,
) -> FileContent | str:
    """Read file content with optional line range.

    Args:
        path: File path to read.
        start_line: Starting line number (1-indexed, inclusive).
        end_line: Ending line number (1-indexed, inclusive).
        config: Optional custom configuration.

    Returns:
        FileContent object, or error string if failed.
    """
    try:
        cfg = config or _default_config
        resolved_path = cfg.validate_path(path)

        if not resolved_path.exists():
            return f"Error: File not found: {path}"
        if resolved_path.is_dir():
            return f"Error: Path is a directory, not a file: {path}"

        file_size = resolved_path.stat().st_size
        if file_size > cfg.max_file_size:
            return f"Error: File too large ({file_size} bytes). Maximum: {cfg.max_file_size} bytes"

        with open(resolved_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()

        total_lines = len(lines)
        start = max(1, start_line or 1)
        end = min(total_lines, end_line or total_lines)

        if end - start + 1 > cfg.max_read_lines:
            end = start + cfg.max_read_lines - 1

        selected_lines = lines[start - 1 : end]

        processed_lines = []
        for line in selected_lines:
            line = line.rstrip("\n\r")
            if len(line) > cfg.max_line_length:
                line = line[: cfg.max_line_length] + "..."
            processed_lines.append(line)

        return FileContent(
            path=str(path),
            content="\n".join(processed_lines),
            start_line=start,
            end_line=min(end, start + len(processed_lines) - 1),
            total_lines=total_lines,
        )

    except Exception as e:
        return f"Error: {e}"


def explore(
    path: str | Path = ".",
    query: str | None = None,
    file_pattern: str | None = None,
    max_depth: int = 2,
    config: SelectConfig | None = None,
) -> dict | str:
    """Convenience function for common JIT Context exploration pattern.

    Args:
        path: Starting path for exploration.
        query: Optional search query (if provided, runs grep).
        file_pattern: Glob pattern to filter files.
        max_depth: Maximum directory depth.
        config: Optional custom configuration.

    Returns:
        Dictionary with 'entries' and optionally 'matches', or error string.
    """
    try:
        entries = list_dir(
            path, max_depth=max_depth, pattern=file_pattern, config=config
        )
        if isinstance(entries, str):
            return entries

        result: dict = {"entries": entries}

        if query:
            matches = grep(
                pattern=query, path=path, file_pattern=file_pattern, config=config
            )
            if isinstance(matches, str):
                return matches
            result["matches"] = matches

        return result

    except Exception as e:
        return f"Error: {e}"
