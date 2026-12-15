import re
from dataclasses import dataclass

from .corpus import DATA, read_json
from .retrieval import lexical_terms


@dataclass(frozen=True)
class Calculation:
    page_id: str
    text: str


TABLE_ID = re.compile(r"\bтаблиц\w*\s*(\d+)", re.I)
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")


def calculate(question: str, tables: list[dict] | None = None) -> Calculation | None:
    query = question.lower().replace("ё", "е")
    if not re.search(r"таблиц|экземпляр|сколько|численност|сумм|число", query):
        return None
    table_number = TABLE_ID.search(query)
    years = set(YEAR.findall(query))
    for table in tables if tables is not None else read_json(DATA / "tables.json"):
        if years and years != {str(table["year"])}:
            continue
        if table_number and table_number.group(1) != str(table["number"]):
            continue
        if not table_number and (not years or "молод" not in query):
            continue
        if not table_number and not any(place in query for place in table["location_hints"]):
            continue
        if re.search(r"доля|процент|%|разност|на сколько|во сколько|раз больше|меньше", query):
            continue
        terms = set(lexical_terms(query))
        matches = [row for row in table["rows"] if any(
            set(lexical_terms(name)) <= terms for name in [row["species"], *row.get("aliases", [])]
        )]
        matched = [(row["species"], row["count"]) for row in matches]
        sum_requested = bool(re.search(r"вместе|сумм", query)) or (len(matched) > 1 and "всего" in query)
        if len(matched) > 1 and sum_requested:
            detail = " + ".join(f"{name.lower()} ({count})" for name, count in matched)
            answer = f"{sum(count for _, count in matched)} экз. Расчёт: {detail}."
        elif len(matched) == 1 and not sum_requested:
            species, count = matched[0]
            answer = f"{count} экз. Вид: {species.lower()}."
        elif not matched and re.search(r"всего|общ|итог", query):
            answer = f'{table["total"]} экз. По строке «Итого».'
        else:
            continue
        return Calculation(table["page_id"], f'{answer} {table["caption"]}.')
    return None
