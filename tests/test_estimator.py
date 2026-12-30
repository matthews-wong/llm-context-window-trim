import unittest
from trimmer.estimator import estimate


class TestEstimate(unittest.TestCase):
    def test_empty_string_is_zero(self):
        self.assertEqual(estimate(""), 0)

    def test_four_chars_is_one_token(self):
        self.assertEqual(estimate("abcd"), 1)

    def test_minimum_one_for_short_text(self):
        self.assertEqual(estimate("hi"), 1)

    def test_longer_text(self):
        # 40 chars → 10 tokens
        text = "a" * 40
        self.assertEqual(estimate(text), 10)

    def test_unicode_characters(self):
        # len() counts code points, not bytes; heuristic still applies
        result = estimate("αβγδ" * 10)  # 40 code points
        self.assertEqual(result, 10)


if __name__ == "__main__":
    unittest.main()
