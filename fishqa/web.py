import json
import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from urllib.request import urlopen

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StringConstraints

from .assistant import answer, excerpt
from .corpus import DATA, ROOT, load_pages
from .models import BASELINES, GPT_MODEL, OllamaModel, OpenAIModel
from .retrieval import METHODS, SearchIndex

WEB = ROOT / "web"
MODEL_LABELS = {"qwen": "Qwen3 4B Instruct", "gemma": "Gemma 3 4B"}


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    model: Literal["openai", "qwen", "gemma", "search"]
    method: Literal["bm25", "dense", "hybrid", "multi", "table"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(ROOT / ".env", override=False)
    index_path = DATA / "index.jsonl"
    app.state.demo_corpus = not index_path.is_file()
    app.state.index = SearchIndex(
        load_pages(None if app.state.demo_corpus else index_path),
        backend=os.environ.get("FISHQA_EMBEDDINGS", "lsa"),
        lexical_weight=float(os.environ.get("FISHQA_LEXICAL_WEIGHT", "2")),
    )
    yield


app = FastAPI(title="Где рыба?", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB / "index.html")


def openai_name() -> str:
    return os.environ.get("FISHQA_OPENAI_MODEL") or GPT_MODEL


def ollama_models() -> set[str]:
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    try:
        with urlopen(f"{host}/api/tags", timeout=0.8) as response:
            return {model["name"] for model in json.load(response)["models"]}
    except (OSError, ValueError, KeyError, TypeError):
        return set()


@app.get("/api/config")
def configuration(request: Request):
    local = ollama_models()
    gpt_name = openai_name()
    models = [
        {"id": "openai", "label": "GPT‑6 Luna" if gpt_name == GPT_MODEL else gpt_name,
         "available": bool(os.environ.get("OPENAI_API_KEY"))},
        *({"id": name, "label": label, "available": BASELINES[name] in local} for name, label in MODEL_LABELS.items()),
        {"id": "search", "label": "Только поиск", "available": True},
    ]
    pages = request.app.state.index.pages
    return {
        "models": models,
        "methods": [{"id": name, "label": label} for name, label in METHODS.items()],
        "corpus": {"sources": len({page.source for page in pages}),
                   "pages": sum(page.id.rsplit(":p", 1)[-1].isdigit() for page in pages),
                   "demo": request.app.state.demo_corpus},
    }


def generate(model: str, instructions: str, prompt: str) -> str:
    if model == "openai" and not os.environ.get("OPENAI_API_KEY"):
        raise HTTPException(503, "Подключите GPT на сервере или выберите другую модель.")
    try:
        provider = OpenAIModel(openai_name()) if model == "openai" else OllamaModel(BASELINES[model])
        text = provider(instructions, prompt).strip()
        if text:
            return text
    except Exception as error:
        raise HTTPException(502, "Модель временно недоступна. Попробуйте ещё раз или выберите другой режим.") from error
    raise HTTPException(502, "Модель вернула пустой ответ. Попробуйте ещё раз.")


@app.post("/api/answer")
def ask(question: Question, request: Request):
    def selected_model(instructions: str, prompt: str) -> str:
        return generate(question.model, instructions, prompt)

    result = answer(request.app.state.index, question.question, question.method,
                    selected_model if question.model != "search" else None)
    return {
        "answer": result.text,
        "mode": "calculation" if result.calculation else "generated" if result.generated else "search",
        "sources": [
            {"number": number, "title": hit.page.title, "locator": hit.page.locator,
             "url": hit.page.url, "excerpt": excerpt(hit.page, question.question, limit=950),
             "cited": hit.page.id in result.cited_ids}
            for number, hit in enumerate(result.hits, 1)
        ],
    }
