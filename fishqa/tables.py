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
SUM = re.compile(r"вместе|сумм|\bобщ\w*|\bвсего\b")
DIFFERENCE = re.compile(r"на сколько|разниц")
AGES = {"двух": 2, "трех": 3, "четырех": 4, "пяти": 5, "шести": 6, "семи": 7, "восьми": 8, "девяти": 9, "десяти": 10}


def summarize_rows(matched: list[tuple[str, int]], query: str, total: int | None = None) -> str | None:
    if DIFFERENCE.search(query) and len(matched) == 2:
        (first, a), (second, b) = matched
        return f"{abs(a - b)} экз. Разница между значениями {first} ({a}) и {second} ({b})."
    if SUM.search(query) and len(matched) > 1:
        detail = " + ".join(f"{name} ({count})" for name, count in matched)
        return f"{sum(count for _, count in matched)} экз. Расчёт: {detail}."
    if len(matched) == 1 and not re.search(r"вместе|сумм|на сколько|разниц", query):
        label, count = matched[0]
        return f"{count} экз. Позиция в таблице — {label}."
    if not matched and total is not None and SUM.search(query):
        return f"{total} экз. По строке «Итого»."
    return None


def calculate(question: str, tables: list[dict] | None = None) -> Calculation | None:
    query = question.lower().replace("ё", "е")
    if not re.search(r"экземпляр|сколько|численност|сумм|число|разниц", query):
        return None
    if re.search(r"доля|процент|%|во сколько|раз больше|раз меньше|кунилов|берг", query):
        return None
    table_number = TABLE_ID.search(query)
    years = set(YEAR.findall(query))
    for table in tables if tables is not None else read_json(DATA / "tables.json"):
        if table_number and table_number.group(1) != str(table["number"]):
            continue
        if "age_counts" in table:
            if not table_number or len(years) != 1 or "лещ" not in query:
                continue
            age_counts = table["age_counts"].get(next(iter(years)))
            if age_counts is None:
                continue
            names = re.findall(r"\b(двух|трех|четырех|пяти|шести|семи|восьми|девяти|десяти)лет\w*", query)
            ages = {str(AGES[name]) for name in names} | set(re.findall(r"\b(\d{1,2})\s*(?:-лет\w*|лет\b|годовал\w*)", query))
            if ages and not ages <= age_counts.keys():
                continue
            rows = [(f"возраст {age} г.", age_counts[age]) for age in sorted(ages, key=int)]
            result = summarize_rows(rows, query, sum(age_counts.values()))
        elif "year_counts" in table:
            counts = table["year_counts"]
            if not table_number or not years or not years <= counts.keys():
                continue
            if not re.search(r"выборк|улов|материал", query):
                continue
            if not re.search(r"экземпляр\w*\s+(?:в|было|различ\w*|разнятся|между|по|у)\b|объем\w*\s+выбор", query):
                continue
            rows = [(year, counts[year]) for year in sorted(years)]
            result = summarize_rows(rows, query)
        else:
            if years and years != {str(table["year"])}:
                continue
            if not table_number and (not years or "молод" not in query):
                continue
            if not table_number and not any(place in query for place in table["location_hints"]):
                continue
            terms = set(lexical_terms(query))
            rows = [(row["species"], row["count"]) for row in table["rows"] if any(
                set(lexical_terms(name)) <= terms for name in [row["species"], *row.get("aliases", [])]
            )]
            total = table["total"] if re.search(r"итог|всего\s+экземпляр\w*\s+молод", query) else None
            result = summarize_rows(rows, query, total)
        if result is not None:
            return Calculation(table["page_id"], f'{result} {table["caption"]}.')
    return None
