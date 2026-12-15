import unittest

from fishqa.assistant import answer
from fishqa.corpus import DATA, load_pages, read_jsonl
from fishqa.evaluate import DATASETS, evaluate, numeric_match, retrieval_scores
from fishqa.retrieval import METHODS, SearchIndex
from fishqa.tables import calculate


class ProjectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = SearchIndex(load_pages())

    def test_all_benchmark_cases_resolve_sources(self):
        ids = set()
        for dataset in DATASETS:
            for item in read_jsonl(DATA / "benchmark" / f"{dataset}.jsonl"):
                self.assertNotIn(item["id"], ids)
                ids.add(item["id"])
                self.assertTrue(set(item["gold_pages"]) <= self.index.page_by_id.keys())
                self.assertTrue(item["points"])
        self.assertEqual(len(ids), 20)

    def test_table_answers_follow_marked_rows(self):
        for item in read_jsonl(DATA / "benchmark" / "tables.jsonl"):
            result = answer(self.index, item["question"], "table")
            self.assertIsNotNone(result.calculation)
            self.assertTrue(numeric_match(result.text, item["numeric_answer"]))
            self.assertEqual(result.cited_ids, ("saifullin:p13",))
        self.assertIsNone(calculate("Сколько экземпляров леща было в 2024 году в таблице 3?"))
        self.assertIsNone(calculate("Сколько экземпляров леща и форели вместе в таблице 3?"))

    def test_only_existing_sources_are_cited(self):
        def stub(instructions: str, question: str) -> str:
            self.assertIn("Материалы:", question)
            return "Признак вида [1]. Случайный номер [100]."

        result = answer(self.index, "Чем отличаются берш и судак?", "hybrid", stub)
        self.assertEqual(result.cited_ids, (result.hits[0].page.id,))
        self.assertNotIn("[100]", result.text)

    def test_retrieval_metrics_distinguish_rank_and_coverage(self):
        result = retrieval_scores(["wrong", "alternate"], ["gold", "also-gold"], {"gold": ["alternate"]})
        self.assertEqual(result, {"recall": 0.5, "rr": 0.5})

    def test_missing_answer_does_not_get_a_generation_score(self):
        item = {"id": "smoke", "dataset": "facts", "split": "dev", "question": "Какие у берша клыки?",
                "gold_pages": ["berg3:lucio-key"]}
        results = evaluate(self.index, [item], list(METHODS))
        self.assertEqual(len(results), 5)
        for result in results:
            self.assertNotIn("fact_score", result)
            self.assertIsNone(result["answer"])


if __name__ == "__main__":
    unittest.main()
