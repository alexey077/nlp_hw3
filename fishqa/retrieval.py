import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .corpus import Page

TOKEN = re.compile(r"[a-zа-яё]+|\d+(?:[.,]\d+)?", flags=re.IGNORECASE)
STOPWORDS = set("и в во на по при за о об а к с со из от для где что как какие это чем том ли был была было были или из-за the".split())
SPLIT = re.compile(r"[;?]|,?\s+(?:а\s+(?:как|чем|где|какие)|и\s+(?:как|чем|где|какие|сколько))\s+", re.I)
METHODS = {
    "bm25": "BM25",
    "dense": "Векторный поиск",
    "hybrid": "Гибридный поиск",
    "multi": "Поиск по частям вопроса",
    "table": "Поиск по тексту и таблицам",
}


def tokens(text: str) -> list[str]:
    return [part for part in TOKEN.findall(text.lower().replace("ё", "е")) if part not in STOPWORDS]


def lexical_terms(text: str) -> list[str]:
    return [term[:5] if len(term) > 5 and term.isalpha() else term for term in tokens(text)]


@dataclass(frozen=True)
class Hit:
    page: Page
    score: float


class SearchIndex:
    def __init__(self, pages: list[Page]):
        if not pages:
            raise ValueError("Корпус пуст")
        self.pages = pages
        self.page_by_id = {page.id: page for page in pages}
        documents = [f"{page.locator} {page.text}" for page in pages]
        self.counts = [Counter(lexical_terms(document)) for document in documents]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.avg_len = max(sum(self.lengths) / len(pages), 1)
        frequencies = Counter(term for count in self.counts for term in count)
        self.idf = {term: math.log1p((len(pages) - count + 0.5) / (count + 0.5)) for term, count in frequencies.items()}
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=24000, sublinear_tf=True)
        matrix = self.vectorizer.fit_transform(documents)
        dimensions = min(96, len(pages) - 1, matrix.shape[1] - 1)
        self.projection = TruncatedSVD(n_components=dimensions, n_iter=6, random_state=42) if dimensions >= 2 else None
        self.vectors = normalize(self.projection.fit_transform(matrix)) if self.projection is not None else matrix

    def bm25(self, question: str, limit: int) -> list[Hit]:
        terms = set(lexical_terms(question))
        results = []
        for page, counts, length in zip(self.pages, self.counts, self.lengths):
            normalization = 1.5 * (0.25 + 0.75 * length / self.avg_len)
            score = sum(self.idf[term] * frequency * 2.5 / (frequency + normalization)
                        for term in terms if (frequency := counts[term]))
            if score > 0:
                results.append(Hit(page, score))
        return sorted(results, key=lambda hit: -hit.score)[:limit]

    def dense(self, question: str, limit: int) -> list[Hit]:
        query = self.vectorizer.transform([question])
        if not query.nnz:
            return []
        if self.projection is not None:
            vector = normalize(self.projection.transform(query))[0]
            scores = self.vectors @ vector
        else:
            scores = (self.vectors @ query.T).toarray().ravel()
        order = np.argsort(-scores, kind="stable")[:limit]
        return [Hit(self.pages[index], float(scores[index])) for index in order if scores[index] > 0.001]

    def hybrid(self, question: str, limit: int) -> list[Hit]:
        candidates: dict[str, float] = {}
        terms = set(lexical_terms(question))
        for ranking in (self.bm25(question, max(limit * 3, 10)), self.dense(question, max(limit * 3, 10))):
            for rank, hit in enumerate(ranking, 1):
                candidates[hit.page.id] = candidates.get(hit.page.id, 0) + 1 / (30 + rank)
        results = []
        for page_id, score in candidates.items():
            page = self.page_by_id[page_id]
            overlap = len(terms.intersection(lexical_terms(page.text))) / max(len(terms), 1)
            results.append(Hit(page, score + 0.02 * overlap))
        return sorted(results, key=lambda hit: -hit.score)[:limit]

    def multi(self, question: str, limit: int) -> list[Hit]:
        parts = [part.strip() for part in SPLIT.split(question) if len(tokens(part)) >= 2]
        if len(parts) < 2:
            return self.hybrid(question, limit)
        rankings = [self.hybrid(part, limit) for part in parts[:3]]
        rankings.append(self.hybrid(question, limit))
        results: dict[str, Hit] = {}
        for rank in range(limit):
            for ranking in rankings:
                if rank < len(ranking):
                    hit = ranking[rank]
                    results.setdefault(hit.page.id, hit)
        return list(results.values())[:limit]

    def search(self, question: str, method: str, limit: int = 5) -> list[Hit]:
        if method == "table":
            method = "hybrid"
        return {"bm25": self.bm25, "dense": self.dense, "hybrid": self.hybrid, "multi": self.multi}[method](question, limit)
