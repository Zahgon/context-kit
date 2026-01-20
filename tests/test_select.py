"""Tests for the select module."""

import tempfile
import unittest
from pathlib import Path

from context_kit import select
from context_kit.select import SelectConfig


class TestListDir(unittest.TestCase):
    """Tests for list_dir function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name

        src_dir = Path(self.tmpdir) / "src"
        src_dir.mkdir()
        tests_dir = Path(self.tmpdir) / "tests"
        tests_dir.mkdir()

        (src_dir / "main.py").write_text(
            "def main():\n    print('Hello')\n    login()\n\ndef login():\n    pass\n"
        )
        (src_dir / "utils.py").write_text(
            "def helper():\n    return 42\n\ndef format_data(data):\n    return str(data)\n"
        )
        (tests_dir / "test_main.py").write_text(
            "def test_main():\n    assert True\n\ndef test_login():\n    pass\n"
        )

        self.config = SelectConfig(base_path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_list_dir_basic(self):
        entries = select.list_dir(self.tmpdir, config=self.config)

        self.assertIsInstance(entries, list)
        paths = [e.path for e in entries]
        self.assertIn("src", paths)
        self.assertIn("tests", paths)

    def test_list_dir_with_depth(self):
        entries = select.list_dir(self.tmpdir, max_depth=1, config=self.config)

        self.assertIsInstance(entries, list)
        paths = [e.path for e in entries]
        self.assertIn("src", paths)
        self.assertIn("tests", paths)

    def test_list_dir_with_pattern(self):
        src_path = Path(self.tmpdir) / "src"
        entries = select.list_dir(str(src_path), pattern="*.py", config=self.config)

        self.assertIsInstance(entries, list)
        paths = [e.path for e in entries]
        self.assertIn("main.py", paths)
        self.assertIn("utils.py", paths)

    def test_list_dir_invalid_path(self):
        result = select.list_dir(f"{self.tmpdir}/nonexistent", config=self.config)

        self.assertIsInstance(result, str)
        self.assertIn("Error", result)

    def test_list_dir_file_not_directory(self):
        file_path = Path(self.tmpdir) / "src" / "main.py"
        result = select.list_dir(str(file_path), config=self.config)

        self.assertIsInstance(result, str)
        self.assertIn("Error", result)


class TestFind(unittest.TestCase):
    """Tests for find function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name

        src_dir = Path(self.tmpdir) / "src"
        src_dir.mkdir()
        tests_dir = Path(self.tmpdir) / "tests"
        tests_dir.mkdir()

        (src_dir / "main.py").write_text("def main(): pass\n")
        (src_dir / "utils.py").write_text("def helper(): pass\n")
        (tests_dir / "test_main.py").write_text("def test_main(): pass\n")

        self.config = SelectConfig(base_path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_find_all(self):
        results = select.find(self.tmpdir, config=self.config)

        self.assertIsInstance(results, list)
        self.assertIn("src", results)
        self.assertIn("tests", results)

    def test_find_by_name(self):
        results = select.find(self.tmpdir, name="*.py", config=self.config)

        self.assertIsInstance(results, list)
        self.assertTrue(all(r.endswith(".py") for r in results))
        self.assertGreaterEqual(len(results), 3)

    def test_find_files_only(self):
        results = select.find(self.tmpdir, type="file", config=self.config)

        self.assertIsInstance(results, list)
        self.assertNotIn("src", results)
        self.assertNotIn("tests", results)
        file_names = [Path(r).name for r in results]
        self.assertIn("main.py", file_names)

    def test_find_dirs_only(self):
        results = select.find(self.tmpdir, type="dir", config=self.config)

        self.assertIsInstance(results, list)
        self.assertIn("src", results)
        self.assertIn("tests", results)
        self.assertFalse(any(r.endswith(".py") for r in results))

    def test_find_combined(self):
        results = select.find(
            self.tmpdir, name="test_*", type="file", config=self.config
        )

        self.assertIsInstance(results, list)
        self.assertGreaterEqual(len(results), 1)
        self.assertTrue(all("test_" in r for r in results))

    def test_find_invalid_path(self):
        result = select.find(f"{self.tmpdir}/nonexistent", config=self.config)

        self.assertIsInstance(result, str)
        self.assertIn("Error", result)


class TestGrep(unittest.TestCase):
    """Tests for grep function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name

        src_dir = Path(self.tmpdir) / "src"
        src_dir.mkdir()
        tests_dir = Path(self.tmpdir) / "tests"
        tests_dir.mkdir()

        (src_dir / "main.py").write_text(
            "def main():\n    print('Hello')\n    login()\n\ndef login():\n    pass\n"
        )
        (src_dir / "utils.py").write_text("def helper():\n    return 42\n")
        (tests_dir / "test_main.py").write_text("def test_main():\n    assert True\n")

        self.config = SelectConfig(base_path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_grep_basic(self):
        matches = select.grep("def login", self.tmpdir, config=self.config)

        self.assertIsInstance(matches, list)
        self.assertGreaterEqual(len(matches), 1)
        self.assertTrue(any("login" in m.content for m in matches))

    def test_grep_with_file_pattern(self):
        matches = select.grep(
            "def", self.tmpdir, file_pattern="*main*.py", config=self.config
        )

        self.assertIsInstance(matches, list)
        files = {m.file for m in matches}
        self.assertTrue(all("main" in f for f in files))

    def test_grep_case_insensitive(self):
        matches = select.grep(
            "DEF LOGIN", self.tmpdir, ignore_case=True, config=self.config
        )

        self.assertIsInstance(matches, list)
        self.assertGreaterEqual(len(matches), 1)

    def test_grep_max_results(self):
        matches = select.grep("def", self.tmpdir, max_results=2, config=self.config)

        self.assertIsInstance(matches, list)
        self.assertLessEqual(len(matches), 2)

    def test_grep_invalid_regex(self):
        result = select.grep("[invalid", self.tmpdir, config=self.config)

        self.assertIsInstance(result, str)
        self.assertIn("Error", result)
        self.assertIn("regex", result.lower())


class TestReadFile(unittest.TestCase):
    """Tests for read_file function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name

        src_dir = Path(self.tmpdir) / "src"
        src_dir.mkdir()

        (src_dir / "main.py").write_text(
            "def main():\n    print('Hello')\n    login()\n\ndef login():\n    pass\n"
        )

        self.config = SelectConfig(base_path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_read_file_basic(self):
        file_path = Path(self.tmpdir) / "src" / "main.py"
        result = select.read_file(str(file_path), config=self.config)

        self.assertNotIsInstance(result, str)
        self.assertIn("def main", result.content)
        self.assertGreater(result.total_lines, 0)

    def test_read_file_with_line_range(self):
        file_path = Path(self.tmpdir) / "src" / "main.py"
        result = select.read_file(
            str(file_path), start_line=1, end_line=3, config=self.config
        )

        self.assertNotIsInstance(result, str)
        self.assertEqual(result.start_line, 1)
        self.assertLessEqual(result.end_line, 3)
        lines = result.content.split("\n")
        self.assertLessEqual(len(lines), 3)

    def test_read_file_not_found(self):
        result = select.read_file(f"{self.tmpdir}/nonexistent.py", config=self.config)

        self.assertIsInstance(result, str)
        self.assertIn("Error", result)

    def test_read_file_is_directory(self):
        result = select.read_file(f"{self.tmpdir}/src", config=self.config)

        self.assertIsInstance(result, str)
        self.assertIn("Error", result)


class TestSelectConfig(unittest.TestCase):
    """Tests for SelectConfig."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name

        src_dir = Path(self.tmpdir) / "src"
        src_dir.mkdir()

        self.config = SelectConfig(base_path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_path_traversal_protection(self):
        result = select.list_dir("../etc/passwd", config=self.config)
        self.assertIsInstance(result, str)
        self.assertIn("Error", result)

        result = select.list_dir("foo/../../../etc/passwd", config=self.config)
        self.assertIsInstance(result, str)
        self.assertIn("Error", result)

    def test_base_path_restriction(self):
        # This should work
        result = select.list_dir(f"{self.tmpdir}/src", config=self.config)
        self.assertIsInstance(result, list)

        # This should fail (outside base_path)
        result = select.list_dir("/etc", config=self.config)
        self.assertIsInstance(result, str)
        self.assertIn("Error", result)


class TestExplore(unittest.TestCase):
    """Tests for explore convenience function."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name

        src_dir = Path(self.tmpdir) / "src"
        src_dir.mkdir()

        (src_dir / "main.py").write_text("def login():\n    pass\n")

        self.config = SelectConfig(base_path=self.tmpdir)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_explore_basic(self):
        result = select.explore(self.tmpdir, config=self.config)

        self.assertIsInstance(result, dict)
        self.assertIn("entries", result)
        self.assertGreater(len(result["entries"]), 0)

    def test_explore_with_query(self):
        result = select.explore(self.tmpdir, query="def login", config=self.config)

        self.assertIsInstance(result, dict)
        self.assertIn("entries", result)
        self.assertIn("matches", result)
        self.assertGreaterEqual(len(result["matches"]), 1)

    def test_explore_invalid_path(self):
        result = select.explore(f"{self.tmpdir}/nonexistent", config=self.config)

        self.assertIsInstance(result, str)
        self.assertIn("Error", result)


if __name__ == "__main__":
    unittest.main()
