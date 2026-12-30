import unittest
from trimmer.bm25 import score_chunks


class TestScoreChunks(unittest.TestCase):
    def test_empty_corpus_returns_empty(self):
        self.assertEqual(score_chunks("query", []), [])

    def test_single_matching_doc(self):
        scores = score_chunks("bm25 retrieval", ["bm25 is a retrieval function"])
        self.assertEqual(len(scores), 1)
        self.assertGreater(scores[0], 0)

    def test_relevant_doc_scores_higher_than_irrelevant(self):
        query = "BM25 ranking"
        relevant = "BM25 is a bag-of-words ranking function used in search engines"
        irrelevant = "The weather forecast calls for rain this afternoon"
        scores = score_chunks(query, [relevant, irrelevant])
        self.assertGreater(scores[0], scores[1])

    def test_no_overlap_gives_zero(self):
        scores = score_chunks("xyz123", ["apple orange banana"])
        self.assertEqual(scores[0], 0.0)

    def test_exact_match_beats_partial(self):
        query = "token budget trim"
        exact = "token budget trim"
        partial = "trim"
        scores = score_chunks(query, [exact, partial])
        self.assertGreater(scores[0], scores[1])

    def test_scores_length_matches_corpus(self):
        corpus = ["doc one", "doc two", "doc three"]
        scores = score_chunks("one", corpus)
        self.assertEqual(len(scores), 3)

    def test_query_case_insensitive(self):
        scores_lower = score_chunks("bm25", ["BM25 search"])
        scores_upper = score_chunks("BM25", ["bm25 search"])
        self.assertAlmostEqual(scores_lower[0], scores_upper[0], places=4)


if __name__ == "__main__":
    unittest.main()
