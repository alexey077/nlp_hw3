"""Recalculate the archived benchmark from stored answers and documented reviews."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .assistant import REFERENCE, reference_numbers
from .corpus import DATA, ROOT, read_jsonl
from .evaluate import DATASETS, numeric_match, retrieval_scores, summarize

ARCHIVE = ROOT / "docs" / "experiments" / "qa-test"
HEADLINE = {
    "facts_fact_score": ("facts", "fact_score"),
    "search_fact_score": ("search", "fact_score"),
    "hallucinations_unsupported_rate": ("hallucinations", "unsupported_rate"),
    "tables_numeric_exact": ("tables", "numeric_exact"),
    "synthesis_fact_score": ("synthesis", "fact_score"),
}


def reviewed_rows(directory: Path = ARCHIVE) -> tuple[list[dict], list[str]]:
    metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    systems = metadata["systems"]
    examples = {item["id"]: item for name in DATASETS for item in read_jsonl(DATA / "benchmark" / f"{name}.jsonl")}
    reviews = {(row["system"], row["id"]): row for row in read_jsonl(directory / "review.jsonl")}
    rows = []
    for system in systems:
        for record in read_jsonl(directory / f"{system}.jsonl"):
            row = record.copy()
            item = examples[row["id"]]
            review = reviews.pop((system, row["id"]), {})
            points = review.get("points", row["judge"]["points"])
            if item["question"] != row["question"] or len(points) != len(item["points"]):
                raise ValueError(f"Вопрос или число эталонных пунктов отличаются: {row['id']}")
            row["fact_score"] = mean(points)
            row["unsupported"] = review.get("unsupported", row["unsupported"])
            if "numeric_answer" in item:
                row["numeric_exact"] = int(numeric_match(row["answer"], item["numeric_answer"]))
            if system not in metadata["baselines"] and item["gold_pages"]:
                hits = row["hits"]
                targets, aliases = item["gold_pages"], item.get("accepted_aliases")
                row.update(retrieval_scores(hits, targets, aliases))
                cited_pages = dict.fromkeys(
                    hits[number - 1] for ref in REFERENCE.finditer(row["answer"])
                    for number in reference_numbers(ref[1], len(hits))
                )
                row["citation_recall"] = retrieval_scores(list(cited_pages), targets, aliases)["recall"]
            rows.append(row)
    if reviews:
        raise ValueError(f"Нет сохранённых ответов для разметки: {sorted(reviews)}")
    expected = {(system, case) for system in systems for case in metadata["cases"]}
    if {(row["system"], row["id"]) for row in rows} != expected or len(rows) != len(expected):
        raise ValueError("Архив ответов не покрывает все системы и вопросы.")
    return rows, systems


def write_summary(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, systems = reviewed_rows()
    summary = summarize(rows, systems)
    by_case = {(row["system"], row["dataset"]): row for row in summary}
    headline = [
        {"system": system, **{key: by_case[system, dataset][metric] for key, (dataset, metric) in HEADLINE.items()}}
        for system in systems
    ]
    write_summary(args.out / "summary.csv", summary)
    write_summary(args.out / "by-dataset.csv", headline)
    print(f"Пересчитаны {len(summary)} строк по {len(rows)} сохранённым ответам.")


if __name__ == "__main__":
    main()
