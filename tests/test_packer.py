import unittest
from trimmer.packer import Chunk, pack


def _chunk(cid: str, text: str, score: float = 0.0) -> Chunk:
    return Chunk(id=cid, text=text, score=score)


class TestPack(unittest.TestCase):
    def test_all_admitted_when_budget_large(self):
        chunks = [
            _chunk("a", "hello", score=1.0),
            _chunk("b", "world", score=0.5),
        ]
        result = pack(chunks, remaining_budget=1000)
        self.assertEqual(len(result.admitted), 2)
        self.assertEqual(result.dropped_ids, [])

    def test_highest_score_admitted_first(self):
        chunks = [
            _chunk("low", "low score doc", score=0.1),
            _chunk("high", "high score doc", score=5.0),
        ]
        result = pack(chunks, remaining_budget=1000)
        self.assertEqual(result.admitted[0].id, "high")

    def test_chunk_dropped_when_budget_too_small(self):
        # Each chunk is 5 tokens (20 chars // 4)
        chunks = [
            _chunk("a", "a" * 20, score=2.0),
            _chunk("b", "b" * 20, score=1.0),
        ]
        result = pack(chunks, remaining_budget=6)  # fits only one (5 tokens)
        self.assertEqual(len(result.admitted), 1)
        self.assertEqual(result.admitted[0].id, "a")
        self.assertIn("b", result.dropped_ids)

    def test_total_tokens_matches_admitted(self):
        chunks = [_chunk("x", "x" * 8, score=1.0)]  # 2 tokens
        result = pack(chunks, remaining_budget=10)
        self.assertEqual(result.total_tokens, 2)

    def test_empty_corpus(self):
        result = pack([], remaining_budget=100)
        self.assertEqual(result.admitted, [])
        self.assertEqual(result.dropped_ids, [])
        self.assertEqual(result.total_tokens, 0)

    def test_zero_budget_drops_all(self):
        chunks = [_chunk("a", "text", score=1.0)]
        result = pack(chunks, remaining_budget=0)
        self.assertEqual(result.admitted, [])
        self.assertIn("a", result.dropped_ids)


if __name__ == "__main__":
    unittest.main()
