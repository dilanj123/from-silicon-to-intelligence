"""Phase 3 tests: citations are exact, retrieval ranks, refusals work."""

import json
import unittest
from pathlib import Path

from src.evaluate_phase3 import evaluate
from src.retrieval import Index, answer, load_passages, words


class TestRetrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.passages = load_passages()
        cls.index = Index(cls.passages)

    def test_corpus_has_twelve_passages(self):
        self.assertEqual(len(self.passages), 12)
        headings = [passage["heading"] for passage in self.passages]
        self.assertIn("FIFO overflow risk", headings)
        self.assertIn("Cited retrieval", headings)

    def test_citation_lines_contain_the_quoted_text(self):
        # Every quote must appear, word for word, inside the lines
        # its citation points at. This is the anti-hallucination test.
        lines = Path("docs/knowledge/fault-guide.md").read_text(
            encoding="utf-8").splitlines()
        result = answer("why is the FIFO nearly full?", index=self.index)
        self.assertFalse(result["refused"])
        for passage in result["passages"]:
            line_range = passage["citation"].rsplit(":", 1)[1]
            start = int(line_range.split("-")[0])
            end = int(line_range.split("-")[1])
            cited = " ".join(
                line.strip() for line in lines[start - 1:end]
                if line.strip() and not line.startswith("## "))
            self.assertIn(passage["quote"], cited)

    def test_relevant_passage_ranks_first(self):
        results = self.index.search(
            "cache lines bouncing between cores, misses rising")
        self.assertEqual(results[0]["heading"], "Coherence thrash")
        self.assertGreater(results[0]["score"], results[1]["score"])

    def test_out_of_scope_question_is_refused(self):
        for question in ("What is the capital of France?",
                         "Who won the football match last night?",
                         "How do I bake sourdough bread?"):
            result = answer(question, index=self.index)
            self.assertTrue(result["refused"], question)
            self.assertEqual(result["passages"], [])

    def test_single_overlapping_keyword_is_refused(self):
        # One shared word ("temperature") is not evidence.
        for question in ("What temperature should I bake bread at?",
                         "What is the weather forecast for "
                         "temperature tomorrow?"):
            result = answer(question, index=self.index)
            self.assertTrue(result["refused"], question)

    def test_empty_question_is_refused(self):
        self.assertTrue(answer("", index=self.index)["refused"])
        self.assertTrue(answer("the and of", index=self.index)["refused"])

    def test_search_is_deterministic(self):
        first = self.index.search("sensor drift reference value")
        second = self.index.search("sensor drift reference value")
        self.assertEqual(first, second)

    def test_stemming_matches_plurals(self):
        self.assertEqual(words("stages"), words("stage"))
        self.assertEqual(words("stalls"), words("stall"))

    def test_labelled_questions_score_well(self):
        metrics = evaluate()
        self.assertEqual(metrics["answerable_questions"], 31)
        self.assertGreaterEqual(metrics["top1_accuracy"], 0.9)
        self.assertEqual(metrics["recall_at_3"], 1.0)
        self.assertEqual(metrics["refusal_accuracy"], 1.0)

    def test_recorded_metrics_match_a_fresh_run(self):
        recorded = json.loads(
            Path("data/metrics_phase3.json").read_text(encoding="utf-8"))
        fresh = evaluate()
        for key in ("corpus_passages", "top1_accuracy", "recall_at_3",
                    "mean_reciprocal_rank", "refusal_accuracy"):
            self.assertEqual(recorded[key], fresh[key], key)


if __name__ == "__main__":
    unittest.main()
