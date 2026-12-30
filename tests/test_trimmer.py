import unittest
from trimmer import RawChunk, TrimRequest, Trimmer


def _request(chunks, budget=200, system="You are helpful.", query="What is BM25?"):
    return TrimRequest(
        system=system,
        query=query,
        chunks=[RawChunk(id=c[0], text=c[1]) for c in chunks],
        budget_tokens=budget,
    )


class TestTrimmer(unittest.TestCase):
    def setUp(self):
        self.trimmer = Trimmer()

    def test_relevant_chunk_admitted_over_irrelevant(self):
        req = _request(
            chunks=[
                ("rel", "BM25 is a bag-of-words retrieval ranking function"),
                ("irr", "The forecast calls for rain today in London"),
            ],
            budget=200,
        )
        result = self.trimmer.trim(req)
        admitted_ids = [c.id for c in result.admitted_chunks]
        self.assertIn("rel", admitted_ids)

    def test_total_tokens_does_not_exceed_budget(self):
        req = _request(
            chunks=[("c" + str(i), "x" * 40) for i in range(10)],
            budget=50,
        )
        result = self.trimmer.trim(req)
        self.assertLessEqual(result.total_tokens, req.budget_tokens)

    def test_overhead_is_system_plus_query(self):
        from trimmer.estimator import estimate

        req = _request(chunks=[], budget=200)
        result = self.trimmer.trim(req)
        expected_overhead = estimate(req.system) + estimate(req.query)
        self.assertEqual(result.overhead_tokens, expected_overhead)

    def test_budget_too_small_raises(self):
        req = TrimRequest(
            system="x" * 1000,
            query="y" * 1000,
            chunks=[],
            budget_tokens=10,
        )
        with self.assertRaises(ValueError):
            self.trimmer.trim(req)

    def test_empty_chunks_no_error(self):
        req = _request(chunks=[], budget=200)
        result = self.trimmer.trim(req)
        self.assertEqual(result.admitted_chunks, [])
        self.assertEqual(result.dropped_chunks, [])

    def test_result_preserves_system_and_query(self):
        req = _request(chunks=[], budget=200)
        result = self.trimmer.trim(req)
        self.assertEqual(result.system, req.system)
        self.assertEqual(result.query, req.query)

    def test_budget_tokens_echoed_in_result(self):
        req = _request(chunks=[], budget=500)
        result = self.trimmer.trim(req)
        self.assertEqual(result.budget_tokens, 500)

    def test_dropped_chunks_listed(self):
        # With a budget of 20 tokens and large chunks, some must be dropped
        req = TrimRequest(
            system="s",
            query="q",
            chunks=[RawChunk(id=str(i), text="x" * 80) for i in range(5)],
            budget_tokens=20,
        )
        result = self.trimmer.trim(req)
        total_chunks = len(result.admitted_chunks) + len(result.dropped_chunks)
        self.assertEqual(total_chunks, 5)


if __name__ == "__main__":
    unittest.main()
