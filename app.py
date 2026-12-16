import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from fishqa.assistant import answer, excerpt
from fishqa.corpus import DATA, ROOT, load_pages
from fishqa.models import BASELINES, GPT_MODEL, OllamaModel, OpenAIModel
from fishqa.retrieval import METHODS, SearchIndex

st.set_page_config(page_title="Где рыба?", page_icon="🎣", layout="centered")
load_dotenv(ROOT / ".env", override=False)
st.markdown(
    """<style>
    .block-container { padding-top: 3rem; max-width: 880px; }
    h1 { letter-spacing: -0.055em; font-size: clamp(2.5rem, 8vw, 4.8rem); line-height: 0.98; }
    [data-testid="stSidebar"] h2 { font-size: 1.2rem; }
    [data-testid="stChatMessage"] { border-radius: 12px; }
    </style>""", unsafe_allow_html=True,
)

EXAMPLES = [
    "Я хочу поехать на Амур, какую удочку мне с собой брать?",
    "Как различить взрослого берша и судака?",
    "Сколько всего экземпляров густеры и ельца в таблице 3 у Сайфуллина?",
    "Встречались ли берш и судак в нижней части Волжского плёса и как их различить?",
]


@st.cache_resource
def search_index(path: str | None, mtime: int, backend: str, lexical_weight: float) -> SearchIndex:
    return SearchIndex(load_pages(Path(path) if path else None), backend, lexical_weight)


def render_result(result, question: str) -> None:
    if result.recommendation:
        st.caption("Подбор снасти по справочникам")
    st.markdown(result.text)
    if result.generated and not result.cited_ids:
        st.caption("В ответе нет ссылок на найденные страницы.")
    for number, hit in result.sources():
        page = hit.page
        with st.expander(f"[{number}] {page.locator} · {page.title}"):
            st.text(excerpt(page, question, limit=1100))
            st.link_button("Открыть источник", page.url)


index_file = DATA / "index.jsonl"
backend = os.environ.get("FISHQA_EMBEDDINGS", "lsa")
lexical_weight = float(os.environ.get("FISHQA_LEXICAL_WEIGHT", "2"))
index = search_index(str(index_file) if index_file.exists() else None,
                     index_file.stat().st_mtime_ns if index_file.exists() else 0, backend, lexical_weight)
provider = os.environ.get("FISHQA_PROVIDER", "openai")
configured = provider == "ollama" or bool(os.environ.get("OPENAI_API_KEY"))
model_name = (os.environ.get("FISHQA_OLLAMA_MODEL", BASELINES["gemma"])
              if provider == "ollama" else os.environ.get("FISHQA_OPENAI_MODEL", GPT_MODEL))

with st.sidebar:
    st.header("Настройки поиска")
    method = st.selectbox("Версия ассистента", options=METHODS, index=4, format_func=METHODS.__getitem__)
    st.caption(f"В индексе {len(index.pages)} страниц и карточек источников.")
    st.caption("Векторизация · " + ("MiniLM" if backend == "minilm" else "LSA"))
    if configured:
        st.caption(f"Генерация · {model_name}")
    else:
        st.info("Режим поиска по материалам. Для ответов GPT задайте OPENAI_API_KEY на сервере.")
    if st.button("Очистить переписку"):
        st.session_state.messages = []
        st.rerun()

st.title("Где рыба?")
st.markdown("Задайте вопрос о рыбе, снастях или наблюдениях на водоёме.")
with st.expander("Результаты тестов"):
    st.caption("Практическая проверка локальных моделей на восьми отложенных вопросах")
    metrics = pd.read_csv(ROOT / "docs" / "experiments" / "practical-v2" / "answer-comparison.csv")
    st.dataframe(metrics, hide_index=True, column_config={
        "system": "Система",
        "n": "Вопросов",
        "criteria_score": st.column_config.NumberColumn("Пункты эталона", format="percent"),
        "full_count": "Полные ответы",
        "unsupported_rate": st.column_config.NumberColumn("Существенные ошибки", format="percent"),
        "citation_recall": st.column_config.NumberColumn("Покрытие ссылок", format="percent"),
    })
st.session_state.setdefault("messages", [])
selected = None
if not st.session_state.messages:
    with st.expander("Примеры вопросов", expanded=True):
        for example in EXAMPLES:
            if st.button(example, key=example):
                selected = example

for question, label, result in st.session_state.messages:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        st.caption(label)
        render_result(result, question)

typed_question = st.chat_input("Что заметили на водоёме?")
question = selected or typed_question
if question and (question := question.strip()):
    generation_error = None
    with st.spinner("Ищу по источникам…"):
        try:
            factory = OllamaModel if provider == "ollama" else OpenAIModel
            generate = factory(model_name) if configured else None
            result = answer(index, question, method, generate)
        except Exception as error:
            generation_error = f"Не удалось получить ответ модели ({type(error).__name__}). Показан результат поиска."
            result = answer(index, question, method)
    st.session_state.messages.append((question, METHODS[method], result))
    if generation_error:
        st.error(generation_error)
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            render_result(result, question)
    else:
        st.rerun()
