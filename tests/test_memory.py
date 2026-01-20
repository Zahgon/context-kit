"""Tests for the memory module."""

import tempfile
import unittest
from pathlib import Path

from context_kit import memory
from context_kit.memory import MemoryConfig


class TestView(unittest.TestCase):
    """Tests for view function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name
        self.config = memory.init(path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_view_empty_directory(self):
        result = memory.view("/memories", config=self.config)
        self.assertIn("Here're the files and directories", result)
        self.assertIn("/memories", result)

    def test_view_directory_with_files(self):
        memory.create("/memories/notes.md", "Content", config=self.config)
        memory.create("/memories/todo.md", "Tasks", config=self.config)

        result = memory.view("/memories", config=self.config)
        self.assertIn("/memories/notes.md", result)
        self.assertIn("/memories/todo.md", result)

    def test_view_file(self):
        memory.create("/memories/test.md", "Line 1\nLine 2\nLine 3", config=self.config)

        result = memory.view("/memories/test.md", config=self.config)
        self.assertIn(
            "Here's the content of /memories/test.md with line numbers:", result
        )
        self.assertIn("Line 1", result)
        self.assertIn("Line 2", result)

    def test_view_file_line_number_format(self):
        """Test that line numbers are formatted as 6-char width with tab separator."""
        memory.create("/memories/test.md", "Line 1\nLine 2", config=self.config)

        result = memory.view("/memories/test.md", config=self.config)
        # Check 6-char width format with tab
        self.assertIn("     1\t", result)
        self.assertIn("     2\t", result)

    def test_view_file_with_range(self):
        memory.create(
            "/memories/long.md",
            "Line 1\nLine 2\nLine 3\nLine 4\nLine 5",
            config=self.config,
        )

        result = memory.view("/memories/long.md", view_range=[2, 4], config=self.config)
        self.assertIn("Line 2", result)
        self.assertIn("Line 3", result)
        self.assertIn("Line 4", result)
        self.assertNotIn("Line 1", result)
        self.assertNotIn("Line 5", result)

    def test_view_nonexistent_path(self):
        result = memory.view("/memories/nonexistent.md", config=self.config)
        self.assertIn("does not exist", result)

    def test_view_invalid_path(self):
        with self.assertRaises(ValueError):
            memory.view("/invalid/path", config=self.config)

    def test_view_directory_sizes(self):
        """Test that directory listing includes file sizes."""
        memory.create("/memories/notes.md", "Some content here", config=self.config)

        result = memory.view("/memories", config=self.config)
        # Should show human-readable sizes
        self.assertIn("\t", result)  # Tab separator between size and path

    def test_view_excludes_hidden_files(self):
        """Test that hidden files are excluded from directory listing."""
        memory.create("/memories/visible.md", "Content", config=self.config)
        # Create a hidden file directly
        hidden_path = self.config.memory_root / ".hidden"
        hidden_path.write_text("Hidden content")

        result = memory.view("/memories", config=self.config)
        self.assertIn("visible.md", result)
        self.assertNotIn(".hidden", result)


class TestCreate(unittest.TestCase):
    """Tests for create function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name
        self.config = memory.init(path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_create_basic(self):
        result = memory.create("/memories/new.md", "New content", config=self.config)
        self.assertIn("File created successfully at:", result)

        # Verify file exists
        content = memory.view("/memories/new.md", config=self.config)
        self.assertIn("New content", content)

    def test_create_file_exists_error(self):
        """Test that create returns error if file already exists."""
        memory.create("/memories/file.md", "Original", config=self.config)
        result = memory.create("/memories/file.md", "Updated", config=self.config)

        self.assertIn("Error: File /memories/file.md already exists", result)

        # Original content should be preserved
        content = memory.view("/memories/file.md", config=self.config)
        self.assertIn("Original", content)

    def test_create_nested_directory(self):
        result = memory.create(
            "/memories/subdir/nested.md", "Nested content", config=self.config
        )
        self.assertIn("created successfully", result)

    def test_create_size_limit(self):
        # Create content larger than default limit
        large_content = "x" * (self.config.max_file_size + 1)
        with self.assertRaises(ValueError):
            memory.create("/memories/large.md", large_content, config=self.config)

    def test_create_path_traversal_protection(self):
        with self.assertRaises(ValueError):
            memory.create("/memories/../escape.md", "Bad", config=self.config)


class TestStrReplace(unittest.TestCase):
    """Tests for str_replace function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name
        self.config = memory.init(path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_str_replace_basic(self):
        memory.create("/memories/config.md", "color: blue", config=self.config)

        result = memory.str_replace(
            "/memories/config.md", "blue", "green", config=self.config
        )
        self.assertIn("The memory file has been edited", result)

        content = memory.view("/memories/config.md", config=self.config)
        self.assertIn("green", content)
        self.assertNotIn("blue", content)

    def test_str_replace_not_found(self):
        memory.create("/memories/file.md", "Some content", config=self.config)

        result = memory.str_replace(
            "/memories/file.md", "nonexistent", "new", config=self.config
        )
        self.assertIn("No replacement was performed", result)
        self.assertIn("did not appear verbatim", result)

    def test_str_replace_multiple_occurrences(self):
        memory.create("/memories/file.md", "foo bar foo", config=self.config)

        result = memory.str_replace(
            "/memories/file.md", "foo", "baz", config=self.config
        )
        self.assertIn("No replacement was performed", result)
        self.assertIn("Multiple occurrences", result)

    def test_str_replace_file_not_found(self):
        result = memory.str_replace(
            "/memories/nonexistent.md", "old", "new", config=self.config
        )
        self.assertIn("Error:", result)
        self.assertIn("does not exist", result)

    def test_str_replace_returns_snippet(self):
        """Test that str_replace returns a snippet with line numbers."""
        memory.create(
            "/memories/file.md", "line1\ncolor: blue\nline3", config=self.config
        )

        result = memory.str_replace(
            "/memories/file.md", "blue", "green", config=self.config
        )
        self.assertIn("The memory file has been edited", result)
        # Should include line numbers in snippet
        self.assertIn("\t", result)


class TestInsert(unittest.TestCase):
    """Tests for insert function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name
        self.config = memory.init(path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_insert_basic(self):
        memory.create("/memories/list.md", "Line 1\nLine 2", config=self.config)

        result = memory.insert("/memories/list.md", 1, "Inserted", config=self.config)
        self.assertIn("has been edited", result)

        content = memory.view("/memories/list.md", config=self.config)
        self.assertIn("Inserted", content)

    def test_insert_at_beginning(self):
        memory.create("/memories/file.md", "Line 1\nLine 2", config=self.config)

        memory.insert("/memories/file.md", 0, "First", config=self.config)

        content = memory.view("/memories/file.md", config=self.config)
        # Line 1 should now be "First"
        self.assertIn("First", content)

    def test_insert_at_end(self):
        memory.create("/memories/file.md", "Line 1\nLine 2", config=self.config)

        memory.insert("/memories/file.md", 2, "Last", config=self.config)

        content = memory.view("/memories/file.md", config=self.config)
        self.assertIn("Last", content)

    def test_insert_invalid_line(self):
        memory.create("/memories/file.md", "Line 1", config=self.config)

        result = memory.insert("/memories/file.md", 10, "Invalid", config=self.config)
        self.assertIn("Error:", result)
        self.assertIn("Invalid `insert_line` parameter", result)

    def test_insert_file_not_found(self):
        result = memory.insert(
            "/memories/nonexistent.md", 0, "Text", config=self.config
        )
        self.assertIn("Error:", result)
        self.assertIn("does not exist", result)


class TestDelete(unittest.TestCase):
    """Tests for delete function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name
        self.config = memory.init(path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_delete_file(self):
        memory.create("/memories/delete_me.md", "Content", config=self.config)

        result = memory.delete("/memories/delete_me.md", config=self.config)
        self.assertIn("Successfully deleted", result)

        view_result = memory.view("/memories/delete_me.md", config=self.config)
        self.assertIn("does not exist", view_result)

    def test_delete_directory(self):
        memory.create("/memories/subdir/file.md", "Content", config=self.config)

        result = memory.delete("/memories/subdir", config=self.config)
        self.assertIn("Successfully deleted", result)

    def test_delete_root_forbidden(self):
        result = memory.delete("/memories", config=self.config)
        self.assertIn("Error:", result)
        self.assertIn("Cannot delete", result)

    def test_delete_nonexistent(self):
        result = memory.delete("/memories/nonexistent.md", config=self.config)
        self.assertIn("Error:", result)
        self.assertIn("does not exist", result)


class TestRename(unittest.TestCase):
    """Tests for rename function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name
        self.config = memory.init(path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_rename_file(self):
        memory.create("/memories/old.md", "Content", config=self.config)

        result = memory.rename(
            "/memories/old.md", "/memories/new.md", config=self.config
        )
        self.assertIn("Successfully renamed", result)

        # Old path should not exist
        old_view = memory.view("/memories/old.md", config=self.config)
        self.assertIn("does not exist", old_view)

        # New path should exist
        content = memory.view("/memories/new.md", config=self.config)
        self.assertIn("Content", content)

    def test_rename_to_subdirectory(self):
        memory.create("/memories/file.md", "Content", config=self.config)

        result = memory.rename(
            "/memories/file.md", "/memories/archive/file.md", config=self.config
        )
        self.assertIn("Successfully renamed", result)

    def test_rename_source_not_found(self):
        result = memory.rename(
            "/memories/nonexistent.md", "/memories/new.md", config=self.config
        )
        self.assertIn("Error:", result)
        self.assertIn("does not exist", result)

    def test_rename_destination_exists(self):
        memory.create("/memories/source.md", "Source", config=self.config)
        memory.create("/memories/dest.md", "Dest", config=self.config)

        result = memory.rename(
            "/memories/source.md", "/memories/dest.md", config=self.config
        )
        self.assertIn("Error:", result)
        self.assertIn("already exists", result)


class TestClearAll(unittest.TestCase):
    """Tests for clear_all function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name
        self.config = memory.init(path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_clear_all(self):
        memory.create("/memories/file1.md", "Content 1", config=self.config)
        memory.create("/memories/file2.md", "Content 2", config=self.config)

        result = memory.clear_all(config=self.config)
        self.assertIn("cleared", result)

        # Directory should be empty
        listing = memory.view("/memories", config=self.config)
        self.assertNotIn("file1.md", listing)
        self.assertNotIn("file2.md", listing)


class TestMemoryConfig(unittest.TestCase):
    """Tests for MemoryConfig."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_path_validation_valid(self):
        config = MemoryConfig(base_path=self.tmpdir)
        config.memory_root.mkdir(parents=True, exist_ok=True)

        # Valid paths
        path = config.validate_path("/memories")
        self.assertTrue(path.exists() or True)  # Just check it doesn't raise

        path = config.validate_path("/memories/file.md")
        self.assertIsInstance(path, Path)

    def test_path_validation_invalid_prefix(self):
        config = MemoryConfig(base_path=self.tmpdir)

        with self.assertRaises(ValueError):
            config.validate_path("/invalid/path")

        with self.assertRaises(ValueError):
            config.validate_path("memories/file.md")

    def test_path_traversal_protection(self):
        config = MemoryConfig(base_path=self.tmpdir)
        config.memory_root.mkdir(parents=True, exist_ok=True)

        with self.assertRaises(ValueError):
            config.validate_path("/memories/../escape")

        with self.assertRaises(ValueError):
            config.validate_path("/memories/foo/../../escape")


if __name__ == "__main__":
    unittest.main()
