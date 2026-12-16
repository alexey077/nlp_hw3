import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


@dataclass(frozen=True)
class Page:
    id: str
    source: str
    locator: str
    text: str
    title: str
    url: str
    topics: tuple[str, ...] = ()

    def excerpt(self, limit: int = 1800) -> str:
        if len(self.text) <= limit:
            return self.text
        return self.text[:limit].rsplit(" ", 1)[0] + "…"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_pages(index_path: Path | None = None, *, practical: bool = True) -> list[Page]:
    sources = read_json(DATA / "sources.json")
    records = read_json(DATA / "seed_pages.json")
    if index_path is not None:
        indexed = read_jsonl(index_path)
        indexed_ids = {record["id"] for record in indexed}
        records = indexed + [record for record in records if record["id"] not in indexed_ids]
    if practical:
        records += read_json(DATA / "practical_pages.json")
    pages = []
    for record in records:
        source = sources[record["source"]]
        if not practical and source.get("practical"):
            continue
        pdf_page = record.get("pdf_page")
        url = source["url"]
        if source.get("pdf_url") and pdf_page:
            url = f'{source["pdf_url"]}#page={pdf_page}'
        pages.append(Page(record["id"], record["source"], record["locator"], record["text"], source["title"], url,
                          tuple(record.get("topics", ()))))
    return pages
