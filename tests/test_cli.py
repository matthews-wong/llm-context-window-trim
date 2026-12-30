import io
import json
import unittest
from unittest.mock import patch

from trimmer.cli import main


VALID_INPUT = {
    "system": "You are a helpful assistant.",
    "query": "What is BM25?",
    "chunks": [
        {"id": "c1", "text": "BM25 is a bag-of-words retrieval ranking function."},
        {"id": "c2", "text": "The weather today is sunny and warm."},
    ],
    "budget_tokens": 200,
}


def _run(argv=None, stdin_data=None):
    """Run main() capturing stdout; returns (exit_code, parsed_output)."""
    buf = io.StringIO()
    with patch("sys.stdout", buf):
        if stdin_data is not None:
            with patch("sys.stdin", io.TextIOWrapper(io.BytesIO(stdin_data))):
                code = main(argv or [])
        else:
            code = main(argv or [])
    return code, buf.getvalue()


class TestCLI(unittest.TestCase):
    def _run_with_input(self, data=None):
        payload = json.dumps(data or VALID_INPUT).encode()
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with patch(
                "sys.stdin",
                io.TextIOWrapper(io.BytesIO(payload)),
            ):
                code = main([])
        return code, buf.getvalue()

    def test_valid_input_exits_zero(self):
        code, out = self._run_with_input()
        self.assertEqual(code, 0)

    def test_output_is_valid_json(self):
        _, out = self._run_with_input()
        parsed = json.loads(out)
        self.assertIn("admitted_chunks", parsed)
        self.assertIn("dropped_chunks", parsed)

    def test_relevant_chunk_admitted(self):
        _, out = self._run_with_input()
        parsed = json.loads(out)
        admitted_ids = [c["id"] for c in parsed["admitted_chunks"]]
        self.assertIn("c1", admitted_ids)

    def test_total_tokens_within_budget(self):
        _, out = self._run_with_input()
        parsed = json.loads(out)
        self.assertLessEqual(parsed["total_tokens"], parsed["budget_tokens"])

    def test_missing_field_exits_nonzero(self):
        bad = {k: v for k, v in VALID_INPUT.items() if k != "query"}
        payload = json.dumps(bad).encode()
        buf = io.StringIO()
        err = io.StringIO()
        with patch("sys.stdout", buf), patch("sys.stderr", err):
            with patch("sys.stdin", io.TextIOWrapper(io.BytesIO(payload))):
                code = main([])
        self.assertNotEqual(code, 0)

    def test_invalid_json_exits_nonzero(self):
        payload = b"not json {"
        buf = io.StringIO()
        err = io.StringIO()
        with patch("sys.stdout", buf), patch("sys.stderr", err):
            with patch("sys.stdin", io.TextIOWrapper(io.BytesIO(payload))):
                code = main([])
        self.assertNotEqual(code, 0)

    def test_chunk_missing_text_exits_nonzero(self):
        bad = dict(VALID_INPUT)
        bad["chunks"] = [{"id": "x"}]  # missing 'text'
        payload = json.dumps(bad).encode()
        buf = io.StringIO()
        err = io.StringIO()
        with patch("sys.stdout", buf), patch("sys.stderr", err):
            with patch("sys.stdin", io.TextIOWrapper(io.BytesIO(payload))):
                code = main([])
        self.assertNotEqual(code, 0)

    def test_file_io(self):
        import tempfile, os
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(VALID_INPUT, f)
            in_path = f.name
        out_path = in_path + ".out.json"
        try:
            code = main(["--input", in_path, "--output", out_path])
            self.assertEqual(code, 0)
            with open(out_path) as f:
                result = json.load(f)
            self.assertIn("admitted_chunks", result)
        finally:
            os.unlink(in_path)
            if os.path.exists(out_path):
                os.unlink(out_path)


if __name__ == "__main__":
    unittest.main()
