import re
from dataclasses import dataclass

from .retrieval import Hit, SearchIndex, named_sources

GEAR = re.compile(r"удоч|удилищ|спиннинг|снаст|катушк|поплав|донн|фидер|бланк|стро[йяе]|тест")
CHOOSE = re.compile(r"како[йея]|какую|какие|брать|взять|выбр|выбир|подобр|посовет|подойд|что лучше|чем лов")
WEIGHT = re.compile(r"тест|мас[сc]а|\bвес|\b\d+\s*(?:г|грамм)\b|перегруз|тяжел.*(?:оснаст|приман)")
LENGTH = re.compile(r"длин|корот|ветк|навес|зарос|дальн.*заброс|лодк|каяк|открыт.*берег")
SPINNING = re.compile(r"спиннинг|щук|судак|берш|хищник|блесн|воблер|джиг|искусственн.*приман")
FLOAT = re.compile(r"поплав|махов|насадк.*у берег|черв.*у берег")
BOTTOM = re.compile(r"фидер|донн|кормушк|держат.*дн|удерж.*дн")
RIVER = re.compile(r"рек[аеуи]|речн|амур|волг|течен|стру[яию]")
PLACE = re.compile(r"где.*(?:лов|иск|рыб|нач|провер)|куда.*(?:заброс|кин)|какой.*участ|как.*(?:участ|место)|выбра.*точк|координат.*(?:щук|рыб|клев)")
AMUR = re.compile(r"\bамур(?:а|е|ом|у)?\b")


@dataclass(frozen=True)
class PracticalRequest:
    topics: tuple[str, ...]
    broad_choice: bool = False
    amur: bool = False


def practical_request(question: str) -> PracticalRequest | None:
    query = question.lower().replace("ё", "е")
    if named_sources(query):
        return None
    amur = bool(AMUR.search(query) and not re.search(r"(?:бел|черн)\w+\s+амур", query))
    if not GEAR.search(query):
        if RIVER.search(query) and PLACE.search(query):
            if amur and re.search(r"невод|съемк|выборк", query):
                return PracticalRequest(("amur",))
            return PracticalRequest(("river",), amur=amur)
        return None
    topics = []
    for pattern, topic in ((WEIGHT, "weight"), (LENGTH, "length"), (FLOAT, "float"),
                           (BOTTOM, "bottom"), (SPINNING, "spinning")):
        if pattern.search(query):
            topics.append(topic)
    if "weight" in topics and "length" in topics and not re.search(r"длин|корот", query):
        topics.remove("length")
    if re.search(r"катуш|кольц|шпул", query):
        topics.insert(0, "reels")
    if re.search(r"строй|мощност|быстрый|^тест удилища", query):
        topics.insert(0, "action")
    broad_choice = not topics and bool(CHOOSE.search(query))
    if broad_choice:
        topics.extend(("spinning", "float", "bottom"))
    return PracticalRequest(tuple(topics), broad_choice, amur) if topics else None


def practical_hits(index: SearchIndex, request: PracticalRequest, ranked: list[Hit], limit: int) -> list[Hit]:
    evidence: dict[str, Hit] = {}
    # The regional study establishes the scope of the survey. The guides address the method.
    topics = (*request.topics, "amur") if request.amur and not request.broad_choice else request.topics
    for topic in topics:
        if page := index.topic_pages.get(topic):
            evidence[page.id] = Hit(page, 1.0)
    for hit in ranked:
        if set(hit.page.topics).intersection(topics):
            evidence.setdefault(hit.page.id, hit)
    return list(evidence.values())[:limit] or ranked


def starting_options(hits: list[Hit]) -> tuple[str, tuple[str, ...]] | None:
    choices = {topic: (number, hit.page) for number, hit in enumerate(hits, 1) for topic in hit.page.topics}
    needed = ("spinning", "float", "bottom")
    if not all(topic in choices for topic in needed):
        return None
    selected = [choices[topic] for topic in needed]
    lines = []
    for number, page in selected:
        recommendation = page.text.partition("\n\n")[0]
        lines.append(f"{recommendation} [{number}]")
    return "\n\n".join([*lines, "Кого планируете ловить и откуда — с берега или с лодки?"]), tuple(
        page.id for _, page in selected
    )
