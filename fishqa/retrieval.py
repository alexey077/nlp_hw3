import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .corpus import DATA, Page

TOKEN = re.compile(r"[a-zа-яё]+|\d+(?:[.,]\d+)?", flags=re.IGNORECASE)
STOPWORDS = set("и в во на по при за о об а к с со из от для где что как какие это чем том ли был была было были или из-за the".split())
SPLIT = re.compile(r"[;?]|,?\s+(?:а|и)\s+(?=(?:как|чем|где|какие|какой|сколько|почему|в каких)\b)", re.I)
SEMANTIC_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SOURCES = {"берг": "berg3", "кунил": "kunilov", "сайфул": "saifullin"}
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


def named_sources(question: str) -> set[str]:
    words = tokens(question)
    return {source for stem, source in SOURCES.items() if any(word.startswith(stem) for word in words)}


def passages(text: str, limit: int = 430, overlap: int = 70) -> list[str]:
    text = " ".join(text.split())
    result = []
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + limit // 2, end)
            if boundary > start:
                end = boundary
        result.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return result


class SemanticVectors:
    def __init__(self, pages: list[Page], cache: Path):
        from fastembed import TextEmbedding

        digest = hashlib.sha256(SEMANTIC_MODEL.encode())
        for page in pages:
            digest.update(page.id.encode() + b"\0" + page.text.encode() + b"\0")
        path = cache / f"minilm-v1-{digest.hexdigest()[:24]}.npz"
        self.engine = TextEmbedding(model_name=SEMANTIC_MODEL, threads=4)
        self.n_pages = len(pages)
        if path.is_file():
            with np.load(path) as stored:
                self.vectors = stored["vectors"]
                self.owners = stored["owners"]
            return
        chunks = [(index, chunk) for index, page in enumerate(pages) for chunk in passages(page.text)]
        self.owners = np.array([item[0] for item in chunks])
        self.vectors = normalize(np.asarray(list(self.engine.embed((item[1] for item in chunks), batch_size=32))))
        cache.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                np.savez_compressed(handle, vectors=self.vectors, owners=self.owners)
                handle.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @lru_cache(maxsize=256)
    def query(self, question: str) -> np.ndarray:
        return normalize(np.asarray(list(self.engine.query_embed(question))))[0]

    def scores(self, question: str) -> np.ndarray:
        scores = np.full(self.n_pages, -1.0)
        np.maximum.at(scores, self.owners, self.vectors @ self.query(question))
        return scores


@dataclass(frozen=True)
class Hit:
    page: Page
    score: float


class SearchIndex:
    def __init__(self, pages: list[Page], backend: str = "lsa", lexical_weight: float = 1.0, source_filter: bool = True):
        if not pages:
            raise ValueError("Корпус пуст")
        self.pages = pages
        self.backend = backend
        self.lexical_weight = lexical_weight
        self.source_filter = source_filter
        self.semantic = SemanticVectors(pages, DATA / ".embeddings") if backend == "minilm" else None
        self.page_by_id = {page.id: page for page in pages}
        self.topic_pages = {topic: page for page in pages for topic in page.topics}
        documents = [f"{page.locator} {page.text}" for page in pages]
        self.counts = [Counter(lexical_terms(document)) for document in documents]
        self.lengths = [sum(count.values()) for count in self.counts]
        self.avg_len = max(sum(self.lengths) / len(pages), 1)
        frequencies = Counter(term for count in self.counts for term in count)
        self.idf = {term: math.log1p((len(pages) - count + 0.5) / (count + 0.5)) for term, count in frequencies.items()}
        if self.semantic is not None:
            return
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=24000, sublinear_tf=True)
        matrix = self.vectorizer.fit_transform(documents)
        dimensions = min(96, len(pages) - 1, matrix.shape[1] - 1)
        self.projection = TruncatedSVD(n_components=dimensions, n_iter=6, random_state=42) if dimensions >= 2 else None
        self.vectors = normalize(self.projection.fit_transform(matrix)) if self.projection is not None else matrix

    def bm25(self, question: str, limit: int) -> list[Hit]:
        sources = named_sources(question) if self.source_filter else set()
        terms = set(lexical_terms(question))
        results = []
        for page, counts, length in zip(self.pages, self.counts, self.lengths):
            if sources and page.source not in sources:
                continue
            normalization = 1.5 * (0.25 + 0.75 * length / self.avg_len)
            score = sum(self.idf[term] * frequency * 2.5 / (frequency + normalization)
                        for term in terms if (frequency := counts[term]))
            if score > 0:
                results.append(Hit(page, score))
        return sorted(results, key=lambda hit: -hit.score)[:limit]

    def dense(self, question: str, limit: int) -> list[Hit]:
        if self.semantic is not None:
            scores = self.semantic.scores(question)
        else:
            query = self.vectorizer.transform([question])
            if not query.nnz:
                return []
            if self.projection is not None:
                vector = normalize(self.projection.transform(query))[0]
                scores = self.vectors @ vector
            else:
                scores = (self.vectors @ query.T).toarray().ravel()
        sources = named_sources(question) if self.source_filter else set()
        order = np.argsort(-scores, kind="stable")
        return [Hit(self.pages[index], float(scores[index])) for index in order if scores[index] > 0.001
                and (not sources or self.pages[index].source in sources)][:limit]

    def hybrid(self, question: str, limit: int) -> list[Hit]:
        candidates: dict[str, float] = {}
        terms = set(lexical_terms(question))
        pool_size = max(limit * 3, 10)
        rankings = ((self.lexical_weight, self.bm25(question, pool_size)), (1.0, self.dense(question, pool_size)))
        for weight, ranking in rankings:
            for rank, hit in enumerate(ranking, 1):
                candidates[hit.page.id] = candidates.get(hit.page.id, 0) + weight / (30 + rank)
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
