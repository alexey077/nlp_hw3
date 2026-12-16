import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fishqa.assistant import answer
from fishqa.corpus import DATA, load_pages, read_jsonl
from fishqa.evaluate import DATASETS, evaluate, load_baseline_answers, numeric_match, retrieval_scores
from fishqa.models import OpenAIModel
from fishqa.retrieval import METHODS, SearchIndex, passages
from fishqa.tables import calculate
from fishqa.web import Question, ask


class ProjectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = SearchIndex(load_pages())

    def test_benchmark_splits_do_not_share_opposing_evidence(self):
        ids = set()
        groups = {"dev": set(), "test": set()}
        pages = {"dev": set(), "test": set()}
        for dataset in DATASETS:
            records = read_jsonl(DATA / "benchmark" / f"{dataset}.jsonl")
            self.assertEqual({item["split"] for item in records}, {"dev", "test"})
            for item in records:
                self.assertNotIn(item["id"], ids)
                ids.add(item["id"])
                if not item.get("full_only"):
                    for page in item["gold_pages"]:
                        aliases = item.get("accepted_aliases", {}).get(page, ())
                        self.assertTrue({page, *aliases} & self.index.page_by_id.keys())
                self.assertTrue(item["points"])
                groups[item["split"]].add(item["group"])
                pages[item["split"]].update(item["gold_pages"])
                pages[item["split"]].update(page for aliases in item.get("accepted_aliases", {}).values() for page in aliases)
        self.assertEqual(len(ids), 74)
        self.assertFalse(groups["dev"] & groups["test"])
        self.assertFalse(pages["dev"] & pages["test"])

    def test_broad_rod_question_gets_options_with_relevant_sources(self):
        question = "Я хочу поехать на Амур, какую удочку мне с собой брать?"
        model = Mock(side_effect=AssertionError("Общий подбор работает по справочникам"))
        result = answer(self.index, question, "table", model)
        self.assertTrue(result.recommendation)
        self.assertIn("Кого планируете ловить", result.text)
        self.assertEqual(result.cited_ids, ("daiwa:spinning", "anglingtrust:float", "fisheriesireland:feeder"))
        self.assertEqual([number for number, _ in result.sources()], [1, 2, 3])

    def test_targeted_rod_question_uses_practical_context_and_model(self):
        question = "Рыбачу с маленькой лодки, места для замаха мало. Какую длину удилища предпочесть?"
        model = Mock(return_value="Подойдёт короткое удилище [1].")
        result = answer(self.index, question, "table", model)
        self.assertTrue(result.generated)
        self.assertEqual(result.cited_ids, ("daiwa:length",))
        instructions, context = model.call_args.args
        self.assertIn("явные выводы", instructions)
        self.assertIn("В маленькой лодке", context)

    def test_web_reports_recommendation_mode_and_cited_sources(self):
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(index=self.index)))
        result = ask(Question(question="Какую удочку взять на Амур?", model="search", method="table"), request)
        self.assertEqual(result["mode"], "recommendation")
        self.assertEqual(len(result["sources"]), 3)
        self.assertTrue(all(source["cited"] for source in result["sources"]))

    def test_table_answers_follow_marked_rows(self):
        for item in read_jsonl(DATA / "benchmark" / "tables.jsonl"):
            result = calculate(item["question"])
            self.assertIsNotNone(result, item['id'])
            self.assertTrue(numeric_match(result.text, item["numeric_answer"]), item['id'])
            self.assertEqual(result.page_id, item["gold_pages"][0])
        self.assertIsNone(calculate("Сколько экземпляров леща было в 2024 году в таблице 3?"))
        self.assertIsNone(calculate("Сколько экземпляров леща и форели вместе в таблице 3?"))
        self.assertIsNone(calculate("Сколько всего экземпляров в таблице 3 у Кунилова?"))
        self.assertIsNone(calculate("Сколько экземпляров сазана в выборке 2001 года по таблице 2?"))

    def test_numeric_match_scores_the_stated_result_not_intermediate_quantities(self):
        for text, expected, match in (
            ("39 экземпляров густеры и 22 ельца — всего **61 экземпляр**.", 61, True),
            ("4 экземпляра леща и 1 сазан — вместе 5 экземпляров.", 5, True),
            ("39 экземпляров густеры, а ельца — 22, то есть на 17 экземпляров больше.", 17, True),
            ("Вместе это около 7 экземпляров из 479 экземпляров молоди.", 7, False),
            ("39 экземпляров густеры и 22 экземпляра ельца — всего 60 экземпляров.", 39, False),
            ("39 экземпляров густеры и 22 экземпляра ельца.", 39, False),
            ("**61**", 61, True),
        ):
            with self.subTest(text=text):
                self.assertEqual(numeric_match(text, expected), match)

    def test_only_existing_sources_are_cited(self):
        def stub(instructions: str, question: str) -> str:
            self.assertIn("Материалы:", question)
            return "Признак вида [1, 2, 100]. Случайный номер [983]."

        result = answer(self.index, "Чем отличаются берш и судак?", "hybrid", stub)
        self.assertEqual(result.cited_ids, tuple(hit.page.id for hit in result.hits[:2]))
        self.assertIn("[1] [2]", result.text)
        self.assertNotIn("[100]", result.text)

    def test_citation_ranges_expand_to_valid_source_numbers(self):
        result = answer(self.index, "Чем отличаются берш и судак?", "hybrid",
                        lambda *_: "Источники [1–2]. Ошибочный диапазон [3-99].")
        self.assertEqual(result.cited_ids, tuple(hit.page.id for hit in result.hits[:2]))
        self.assertIn("[1] [2]", result.text)
        self.assertNotIn("[3-99]", result.text)

    def test_retrieval_metrics_distinguish_rank_and_coverage(self):
        result = retrieval_scores(["wrong", "alternate"], ["gold", "also-gold"], {"gold": ["alternate"]})
        self.assertEqual(result, {"recall": 0.5, "rr": 0.5})

    def test_named_source_limits_candidates(self):
        for method in METHODS:
            results = self.index.search("Как Берг сравнивает окуня и судака?", method)
            self.assertTrue(results)
            self.assertTrue(all(hit.page.source == "berg3" for hit in results))

    def test_passages_cover_long_text(self):
        chunks = passages("начало " + "слово " * 300 + "конец")
        self.assertTrue(chunks[0].startswith("начало"))
        self.assertTrue(chunks[-1].endswith("конец"))
        self.assertTrue(all(len(chunk) <= 430 for chunk in chunks))

    def test_closed_book_answer_can_be_reused_for_judging(self):
        item = {"id": "t01", "dataset": "tables", "split": "test", "question": "Сколько всего рыб?",
                "gold_pages": ["saifullin:p13"], "points": ["61 экземпляр."], "numeric_answer": 61}
        saved = {"generate": True, "benchmark_sha256": "snapshot", "baselines": {"qwen": "qwen3:4b-instruct"}}
        row = {"system": "qwen", "id": "t01", "question": item["question"], "answer": "61 экземпляр.", "seconds": 2.5}
        with TemporaryDirectory() as directory:
            base = Path(directory)
            (base / "run.json").write_text(json.dumps(saved))
            (base / "answers.jsonl").write_text(json.dumps(row) + "\n")
            reusable = load_baseline_answers(base, [item], saved)
            with self.assertRaisesRegex(ValueError, "другом наборе"):
                load_baseline_answers(base, [item], dict(saved, benchmark_sha256="other"))
        def judge(instructions, prompt, *, json_mode=False):
            self.assertTrue(json_mode)
            self.assertIn("JSON", prompt)
            self.assertIn('61 экземпляр.', prompt)
            return '{"points":[true],"unsupported":false,"refusal":false}'
        with patch("fishqa.evaluate.OllamaModel.__call__", side_effect=AssertionError("Должен использоваться сохранённый ответ")):
            results = evaluate(self.index, [item], ["qwen"], judge=judge, baseline_answers=reusable)
        self.assertEqual(results[0]["numeric_exact"], 1)
        self.assertEqual(results[0]["fact_score"], 1)
        self.assertEqual(results[0]["seconds"], 2.5)
        self.assertTrue(results[0]["reused_baseline_answer"])

    def test_missing_answer_does_not_get_a_generation_score(self):
        item = {"id": "smoke", "dataset": "facts", "split": "dev", "question": "Какие у берша клыки?",
                "gold_pages": ["berg3:lucio-key"]}
        results = evaluate(self.index, [item], list(METHODS))
        self.assertEqual(len(results), 5)
        for result in results:
            self.assertNotIn("fact_score", result)
            self.assertIsNone(result["answer"])
        checkpoints = evaluate(self.index, [item], list(METHODS), previous=results)
        self.assertEqual(results, checkpoints)

    def test_openai_retries_only_when_output_token_limit_is_reached(self):
        model = OpenAIModel.__new__(OpenAIModel)
        model.model = "test"
        incomplete = SimpleNamespace(status="incomplete", incomplete_details=SimpleNamespace(reason="max_output_tokens"))
        completed = SimpleNamespace(status="completed", output_text=' {"points":[]} ')
        create = Mock(side_effect=[incomplete, incomplete, completed])
        model.client = SimpleNamespace(responses=SimpleNamespace(create=create))

        self.assertEqual(model("Instructions", "Input as JSON", json_mode=True), '{"points":[]}')
        self.assertEqual([call.kwargs["max_output_tokens"] for call in create.call_args_list], [1000, 2200, 4000])
        self.assertEqual(create.call_args.kwargs["text"], {"format": {"type": "json_object"}})

        create.reset_mock(side_effect=True)
        create.return_value = SimpleNamespace(status="incomplete", incomplete_details=SimpleNamespace(reason="content_filter"))
        with self.assertRaises(RuntimeError):
            model("Instructions", "Input")
        self.assertEqual(create.call_count, 1)


if __name__ == "__main__":
    unittest.main()
