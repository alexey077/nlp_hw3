import csv
import json
import logging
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
LOGGER = logging.getLogger("uvicorn.error")
EXPERIMENTS = ROOT / "docs" / "experiments"
QUALITY_TABLES = {
    "historical": EXPERIMENTS / "qa-test" / "by-dataset.csv",
    "retrieval": EXPERIMENTS / "practical-v2" / "retrieval-comparison.csv",
    "models": EXPERIMENTS / "practical-v2" / "answer-comparison.csv",
}

OPENAI_STATUS_HINTS = {
    400: "API отклонил запрос. Проверьте, что FISHQA_OPENAI_MODEL указывает на модель с поддержкой Responses API.",
    401: "Не удалось пройти проверку ключа. Проверьте OPENAI_API_KEY в .env и перезапустите сервер.",
    403: "API отказал в доступе. Проверьте права ключа и доступ проекта к выбранной модели.",
    404: "Выбранная модель недоступна по этому ID. Проверьте FISHQA_OPENAI_MODEL и список моделей API-проекта.",
    429: "Достигнут лимит запросов. Попробуйте снова через минуту.",
}
OPENAI_CODE_HINTS = {
    "credit_balance_exhausted": "Закончились кредиты API. Проверьте баланс проекта OpenAI.",
    "insufficient_quota": "Недостаточно квоты API. Проверьте баланс и лимиты проекта OpenAI.",
    "project_spend_limit_exceeded": "Достигнут лимит расходов API-проекта OpenAI.",
    "organization_spend_limit_exceeded": "Достигнут лимит расходов организации OpenAI.",
    "api_key_spend_limit_exceeded": "Достигнут лимит расходов для ключа OpenAI.",
    "organization_usage_limit_exceeded": "Достигнут лимит использования API для организации OpenAI.",
    "unsupported_country_region_territory": "API OpenAI недоступен из региона, с которого отправлен запрос.",
}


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


@app.get("/quality", include_in_schema=False)
def quality_page():
    return FileResponse(WEB / "quality.html")


@app.get("/api/quality")
def quality_results():
    tables = {}
    for name, path in QUALITY_TABLES.items():
        with path.open(encoding="utf-8", newline="") as handle:
            tables[name] = list(csv.DictReader(handle))
    return tables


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


def generate_openai(instructions: str, prompt: str) -> str:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise HTTPException(503, "Укажите OPENAI_API_KEY в .env и перезапустите сервер.")
    if any(not "!" <= character <= "~" for character in api_key):
        raise HTTPException(503, "Проверьте ключ OpenAI в .env. Вставьте его целиком, без переносов и пробелов.")

    try:
        from openai import APIConnectionError, APIStatusError, APITimeoutError
    except ImportError as error:
        raise HTTPException(503, "Установите зависимости командой python -m pip install -r requirements.txt.") from error

    try:
        return OpenAIModel(openai_name())(instructions, prompt)
    except APIStatusError as error:
        status = error.status_code
        hint = OPENAI_CODE_HINTS.get(error.code) or OPENAI_STATUS_HINTS.get(status, "Попробуйте повторить запрос позже.")
        LOGGER.warning("OpenAI отклонил запрос (HTTP %s)", status)
        raise HTTPException(502, f"OpenAI (HTTP {status}). {hint}") from error
    except APITimeoutError as error:
        raise HTTPException(504, "OpenAI не успел ответить. Попробуйте отправить вопрос ещё раз.") from error
    except APIConnectionError as error:
        raise HTTPException(502, "Сервер не смог подключиться к API OpenAI. Проверьте подключение к сети.") from error
    except RuntimeError as error:
        raise HTTPException(502, "OpenAI не вернул полный ответ. Попробуйте переформулировать вопрос или выбрать другую модель.") from error


def generate(model: str, instructions: str, prompt: str) -> str:
    try:
        if model == "openai":
            result = generate_openai(instructions, prompt).strip()
        else:
            result = OllamaModel(BASELINES[model])(instructions, prompt).strip()
    except HTTPException:
        raise
    except RuntimeError as error:
        raise HTTPException(502, f"Ollama не отвечает. Проверьте, что она запущена и модель {BASELINES[model]} загружена.") from error
    except Exception as error:
        LOGGER.warning("Ошибка при обращении к модели (%s)", type(error).__name__)
        raise HTTPException(502, "Не удалось получить ответ модели. Проверьте настройки и повторите запрос.") from error
    if not result:
        raise HTTPException(502, "Модель вернула пустой ответ. Попробуйте ещё раз.")
    return result


@app.post("/api/answer")
def ask(question: Question, request: Request):
    def selected_model(instructions: str, prompt: str) -> str:
        return generate(question.model, instructions, prompt)

    result = answer(request.app.state.index, question.question, question.method,
                    selected_model if question.model != "search" else None)
    mode = "search"
    if result.calculation:
        mode = "calculation"
    elif result.recommendation:
        mode = "recommendation"
    elif result.generated:
        mode = "generated"
    return {
        "answer": result.text,
        "mode": mode,
        "sources": [
            {"number": number, "title": hit.page.title, "locator": hit.page.locator,
             "url": hit.page.url, "excerpt": excerpt(hit.page, question.question, limit=950),
             "cited": hit.page.id in result.cited_ids}
            for number, hit in result.sources()
        ],
    }
