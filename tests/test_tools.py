"""Tests for the tools module."""

import tempfile
import unittest
from pathlib import Path

from context_kit import tools


class TestMemoryTools(unittest.TestCase):
    """Tests for memory tool functions."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.memory_tools = tools.get_memory_tools(self.temp_dir.name)
        self.memory_read = self.memory_tools[0]
        self.memory_write = self.memory_tools[1]
        self.memory_update = self.memory_tools[2]
        self.memory_delete = self.memory_tools[3]

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_memory_write_and_read(self):
        result = self.memory_write("/memories/test.md", "Hello World")
        self.assertIn("success", result.lower())

        result = self.memory_read("/memories/test.md")
        self.assertIn("Hello World", result)

    def test_memory_read_directory(self):
        self.memory_write("/memories/note1.md", "Note 1")
        self.memory_write("/memories/note2.md", "Note 2")

        result = self.memory_read("/memories")
        self.assertIn("note1.md", result)
        self.assertIn("note2.md", result)

    def test_memory_update(self):
        self.memory_write("/memories/test.md", "old text here")
        result = self.memory_update("/memories/test.md", "old text", "new text")
        self.assertNotIn("Error", result)

        result = self.memory_read("/memories/test.md")
        self.assertIn("new text", result)

    def test_memory_delete(self):
        self.memory_write("/memories/to_delete.md", "temp")
        result = self.memory_delete("/memories/to_delete.md")
        self.assertNotIn("Error", result)

        result = self.memory_read("/memories/to_delete.md")
        self.assertIn("does not exist", result)

    def test_memory_write_error(self):
        self.memory_write("/memories/exists.md", "content")
        result = self.memory_write("/memories/exists.md", "duplicate")
        self.assertIn("Error", result)

    def test_tools_are_isolated(self):
        """Test that tools from different paths are isolated."""
        other_dir = tempfile.TemporaryDirectory()
        other_tools = tools.get_memory_tools(other_dir.name)
        other_write = other_tools[1]
        other_read = other_tools[0]

        self.memory_write("/memories/test.md", "original")
        other_write("/memories/test.md", "other")

        result1 = self.memory_read("/memories/test.md")
        result2 = other_read("/memories/test.md")

        self.assertIn("original", result1)
        self.assertIn("other", result2)

        other_dir.cleanup()


class TestSelectTools(unittest.TestCase):
    """Tests for select tool functions."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name

        src_dir = Path(self.tmpdir) / "src"
        src_dir.mkdir()
        (src_dir / "main.py").write_text("def main():\n    print('hello')\n")
        (src_dir / "utils.py").write_text("def helper():\n    return 42\n")

        self.select_tools = tools.get_select_tools(self.tmpdir)
        self.file_list = self.select_tools[0]
        self.file_search = self.select_tools[1]
        self.file_read = self.select_tools[2]

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_file_list(self):
        result = self.file_list(self.tmpdir)
        self.assertIn("[dir] src", result)

    def test_file_list_with_pattern(self):
        src_path = str(Path(self.tmpdir) / "src")
        result = self.file_list(src_path, pattern="*.py")
        self.assertIn("main.py", result)
        self.assertIn("[file]", result)

    def test_file_search(self):
        result = self.file_search("def main", self.tmpdir)
        self.assertIn("main.py", result)
        self.assertIn("def main", result)

    def test_file_search_no_matches(self):
        result = self.file_search("nonexistent_pattern_xyz", self.tmpdir)
        self.assertIn("No matches", result)

    def test_file_search_with_file_pattern(self):
        result = self.file_search("def", self.tmpdir, file_pattern="*main*")
        self.assertIn("main.py", result)
        self.assertNotIn("utils.py", result)

    def test_file_read(self):
        file_path = str(Path(self.tmpdir) / "src" / "main.py")
        result = self.file_read(file_path)
        self.assertIn("def main", result)
        self.assertIn("2 lines", result)

    def test_file_read_with_range(self):
        file_path = str(Path(self.tmpdir) / "src" / "main.py")
        result = self.file_read(file_path, start_line=1, end_line=1)
        self.assertIn("def main", result)

    def test_file_read_not_found(self):
        result = self.file_read(f"{self.tmpdir}/nonexistent.py")
        self.assertIn("Error", result)

    def test_select_tools_path_restriction(self):
        """Test that select tools cannot access outside base_path."""
        result = self.file_list("/etc")
        self.assertIn("Error", result)


class TestGetAllTools(unittest.TestCase):
    """Tests for get_all_tools function."""

    def setUp(self):
        self.memory_dir = tempfile.TemporaryDirectory()
        self.select_dir = tempfile.TemporaryDirectory()

        src_dir = Path(self.select_dir.name) / "src"
        src_dir.mkdir()
        (src_dir / "test.py").write_text("def test(): pass\n")

    def tearDown(self):
        self.memory_dir.cleanup()
        self.select_dir.cleanup()

    def test_get_all_tools_returns_seven_functions(self):
        all_tools = tools.get_all_tools(self.memory_dir.name, self.select_dir.name)
        self.assertEqual(len(all_tools), 7)

    def test_get_all_tools_work_together(self):
        all_tools = tools.get_all_tools(self.memory_dir.name, self.select_dir.name)
        memory_write = all_tools[1]
        memory_read = all_tools[0]
        file_search = all_tools[5]

        memory_write("/memories/note.md", "test content")
        result = memory_read("/memories/note.md")
        self.assertIn("test content", result)

        result = file_search("def test", self.select_dir.name)
        self.assertIn("test.py", result)


if __name__ == "__main__":
    unittest.main()
