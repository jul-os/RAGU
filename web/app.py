"""Streamlit MVP interface for the optimization textbook assistant."""

from __future__ import annotations

import os
import uuid
from datetime import datetime
from typing import Any

import requests
import streamlit as st


st.set_page_config(
    page_title="Оптимум — помощник по методам оптимизации",
    page_icon="∑",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("RAGU_API_URL", "").strip().rstrip("/")
DEMO_MODE = os.getenv("DEMO_MODE", "true").strip().lower() in {"1", "true", "yes"}
MAX_QUERY_CHARACTERS = 1000
QUERY_TIMEOUT_SECONDS = 180

BOOKS = [
    {"title": "Методы оптимизации", "subtitle": "Глава 2", "pages": 361},
    {"title": "Мицел · методы оптимизации", "subtitle": "Глава 1", "pages": 350},
]

SUGGESTED_QUESTIONS = [
    "Объясни метод штрафных функций",
    "Сформулируй условия Куна—Таккера",
    "Чем отличаются внутренние и внешние штрафы?",
]

CUSTOM_CSS = """
<style>
    :root {
        --ink: #1d2926;
        --muted: #75817b;
        --green: #356b59;
        --green-dark: #244b3e;
        --green-soft: #e8f0eb;
        --paper: #f7f8f5;
        --line: #e7ebe6;
        --gold: #bd9250;
    }
    html, body, [class*="css"] { font-family: Inter, "Aptos", "Segoe UI", sans-serif; }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"] { right: 1rem; }
    section[data-testid="stSidebar"] {
        background: #f0f3ef;
        border-right: 1px solid #e3e9e3;
    }
    section[data-testid="stSidebar"] > div { padding-top: 1.15rem; }
    .block-container { max-width: 1120px; padding: 2rem 2.4rem 2.5rem; }
    .brand { display:flex; align-items:center; gap:11px; margin: 0 0 1.6rem 0.15rem; }
    .brand-mark {
        display:flex; align-items:center; justify-content:center;
        width:38px; height:38px; border-radius:13px;
        color:#fff; background:var(--green-dark); font-size:21px; font-weight:600;
        box-shadow:0 5px 14px #244b3e24;
    }
    .brand-name { color:var(--ink); font-size:16px; font-weight:750; letter-spacing:.02em; }
    .brand-sub { color:var(--muted); font-size:10px; letter-spacing:.13em; text-transform:uppercase; margin-top:2px; }
    .side-label { color:#8a958f; font-size:10px; font-weight:750; letter-spacing:.14em; text-transform:uppercase; margin:1.35rem 0 .55rem .2rem; }
    .side-note { color:#738078; font-size:12px; line-height:1.55; padding:0 .2rem; }
    .book-card {
        border:1px solid #e0e7e1; background:#f8faf7; border-radius:12px;
        padding:11px 12px; margin:8px 0; box-shadow:0 2px 5px #233b2a05;
    }
    .book-title { color:#27352f; font-size:12px; font-weight:680; line-height:1.4; }
    .book-meta { color:#89938d; font-size:10px; margin-top:4px; }
    .side-foot { color:#939d96; font-size:10px; line-height:1.45; margin:1.3rem .2rem 0; }
    .topline { display:flex; align-items:center; justify-content:space-between; margin-bottom:2.25rem; }
    .eyebrow { color:#829087; font-size:10px; font-weight:750; letter-spacing:.16em; text-transform:uppercase; }
    .status-pill {
        display:inline-flex; align-items:center; gap:7px; border:1px solid #eadfc8;
        background:#fbf6ec; border-radius:999px; padding:6px 11px;
        color:#8c6d37; font-size:11px; font-weight:650;
    }
    .status-dot { width:7px; height:7px; border-radius:50%; background:#c69a50; }
    .hero { max-width:760px; margin:2.8rem auto 1.6rem; text-align:center; }
    .hero-mark {
        display:inline-flex; align-items:center; justify-content:center;
        width:48px; height:48px; border:1px solid #dce7de; border-radius:17px;
        background:linear-gradient(145deg,#f7fbf7,#e7f0e9); color:var(--green-dark);
        font-family:Georgia,serif; font-size:25px; margin-bottom:18px;
    }
    .hero h1 { color:#1d2c26; font-family:Georgia,"Times New Roman",serif; font-size:clamp(32px,4vw,48px); font-weight:500; letter-spacing:-.035em; line-height:1.08; margin:0; }
    .hero p { color:#75817b; font-size:15px; line-height:1.65; margin:15px auto 0; max-width:560px; }
    .demo-banner {
        max-width:740px; margin:0 auto 1.2rem; padding:10px 14px;
        border:1px solid #eee4d2; border-radius:12px; background:#fcf8f0;
        color:#826b43; font-size:12px; line-height:1.5;
    }
    .section-caption { color:#89938d; font-size:10px; font-weight:750; letter-spacing:.14em; text-transform:uppercase; margin:1.55rem 0 .6rem; }
    .stButton > button {
        border:1px solid #e3e9e3; border-radius:12px; background:#fff;
        color:#33423a; font-size:12px; font-weight:560; min-height:43px;
        transition:all .16s ease; box-shadow:0 2px 6px #17251d06;
    }
    .stButton > button:hover { border-color:#a9c0b0; color:var(--green-dark); background:#f7faf7; }
    section[data-testid="stSidebar"] .stButton > button { background:transparent; border-color:transparent; box-shadow:none; text-align:left; justify-content:flex-start; }
    section[data-testid="stSidebar"] .stButton > button:hover { background:#e7ede8; border-color:#e7ede8; }
    .stChatMessage { border:1px solid #e9ede8; border-radius:16px; background:#fff; padding:1rem 1.1rem; }
    [data-testid="stChatInput"] { border-color:#dfe7df; border-radius:16px; box-shadow:0 8px 30px #2133280b; }
    [data-testid="stChatInput"] textarea { font-size:14px; }
    .chat-hint { color:#8a958f; font-size:10px; text-align:center; margin-top:7px; }
    .source-title { color:#54635a; font-size:11px; font-weight:700; }
    .source-snippet { color:#68756d; font-size:12px; line-height:1.55; }
    .answer-label { color:#86928a; font-size:10px; letter-spacing:.13em; text-transform:uppercase; font-weight:700; margin-bottom:5px; }
    div[data-testid="stExpander"] { border:1px solid #e6ebe5; border-radius:11px; background:#fbfcfa; }
    @media (max-width: 760px) {
        .block-container { padding:1.2rem 1rem 2rem; }
        .hero { margin-top:1.4rem; }
        .topline { margin-bottom:1.4rem; }
    }
</style>
"""


def _new_session() -> str:
    session_id = str(uuid.uuid4())
    st.session_state.sessions[session_id] = {
        "title": "Новый диалог",
        "created_at": datetime.now().strftime("%d.%m %H:%M"),
        "messages": [],
    }
    st.session_state.active_session_id = session_id
    return session_id


def _init_state() -> None:
    if "sessions" not in st.session_state:
        st.session_state.sessions = {}
    if "active_session_id" not in st.session_state:
        _new_session()
    if st.session_state.active_session_id not in st.session_state.sessions:
        _new_session()


def _demo_answer() -> dict[str, Any]:
    return {
        "answer": (
            "Это демонстрационный режим интерфейса. После подключения RAGU здесь "
            "появится ответ, сформированный по тексту учебников, с цитатами и "
            "фрагментами источников."
        ),
        "sources": [
            {
                "book": "Пример учебника",
                "page": 42,
                "snippet": "Здесь будет фрагмент найденного текста из подготовленной базы.",
            }
        ],
    }


def _ask_ragu(query: str, session_id: str) -> dict[str, Any]:
    if DEMO_MODE or not API_URL:
        return _demo_answer()

    response = requests.post(
        f"{API_URL}/api/v1/ask",
        json={"session_id": session_id, "query": query},
        timeout=QUERY_TIMEOUT_SECONDS,
    )
    if response.status_code == 429:
        raise RuntimeError("Слишком много запросов подряд. Попробуйте немного позже.")
    if response.status_code == 504:
        raise RuntimeError("Превышено время ожидания. Попробуйте переформулировать вопрос.")
    response.raise_for_status()
    payload = response.json()
    answer = payload.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Сервис вернул пустой ответ. Попробуйте ещё раз.")
    sources = payload.get("sources", [])
    return {"answer": answer, "sources": sources if isinstance(sources, list) else []}


def _render_sources(sources: list[Any]) -> None:
    if not sources:
        return
    st.markdown('<div class="answer-label">Источники</div>', unsafe_allow_html=True)
    for index, source in enumerate(sources, start=1):
        if not isinstance(source, dict):
            continue
        book = str(source.get("book", "Учебник"))
        page = source.get("page", "—")
        snippet = str(source.get("snippet", "Фрагмент источника не передан."))
        with st.expander(f"{index:02d}  {book}  ·  PDF стр. {page}"):
            st.markdown(snippet)


def _render_message(message: dict[str, Any]) -> None:
    role = message.get("role", "assistant")
    with st.chat_message(role, avatar="🟢" if role == "assistant" else "👤"):
        st.markdown(message.get("content", ""))
        if role == "assistant":
            _render_sources(message.get("sources", []))


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="brand-mark">∑</div>'
            '<div><div class="brand-name">ОПТИМУМ</div>'
            '<div class="brand-sub">учебный помощник</div></div></div>',
            unsafe_allow_html=True,
        )
        if st.button("＋  Новый диалог", use_container_width=True, key="new_chat"):
            _new_session()
            st.rerun()

        st.markdown('<div class="side-label">Недавние диалоги</div>', unsafe_allow_html=True)
        sessions = list(st.session_state.sessions.items())
        for session_id, session in reversed(sessions[-6:]):
            title = session["title"]
            if st.button(
                f"◷  {title[:34]}",
                key=f"session_{session_id}",
                use_container_width=True,
                help=session.get("created_at", ""),
            ):
                st.session_state.active_session_id = session_id
                st.rerun()

        st.markdown('<div class="side-label">Библиотека MVP</div>', unsafe_allow_html=True)
        for book in BOOKS:
            st.markdown(
                '<div class="book-card">'
                f'<div class="book-title">{book["title"]}</div>'
                f'<div class="book-meta">{book["subtitle"]} · {book["pages"]} PDF-страниц</div>'
                '</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="side-foot">Ответы строятся по учебным материалам. '
            'Проверяйте формулы и условия по указанному фрагменту источника.</div>',
            unsafe_allow_html=True,
        )


def _render_welcome() -> None:
    st.markdown(
        '<div class="hero"><div class="hero-mark">∑</div>'
        '<h1>Разберёмся в оптимизации</h1>'
        '<p>Задайте вопрос по учебникам — помощник найдёт объяснение, '
        'сохранит формулы и укажет страницу источника.</p></div>',
        unsafe_allow_html=True,
    )
    if DEMO_MODE or not API_URL:
        st.markdown(
            '<div class="demo-banner"><b>Демонстрационный режим.</b> '
            'Сейчас показывается макет интерфейса; подключение RAGU API ещё не настроено.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-caption">Попробуйте спросить</div>', unsafe_allow_html=True)
    columns = st.columns(3)
    for index, (column, question) in enumerate(zip(columns, SUGGESTED_QUESTIONS)):
        with column:
            if st.button(question, key=f"suggestion_{index}", use_container_width=True):
                st.session_state.queued_question = question
                st.rerun()


def _process_query(query: str, session_id: str, session: dict[str, Any]) -> None:
    query = query.strip()
    if not query:
        return
    if len(query) > MAX_QUERY_CHARACTERS:
        st.error(f"Вопрос должен быть не длиннее {MAX_QUERY_CHARACTERS} символов.")
        return

    session["messages"].append({"role": "user", "content": query})
    if session["title"] == "Новый диалог":
        session["title"] = query[:36] + ("…" if len(query) > 36 else "")

    with st.chat_message("user", avatar="👤"):
        st.markdown(query)
    with st.chat_message("assistant", avatar="🟢"):
        with st.spinner("Ищу в библиотеке и формулирую ответ…"):
            try:
                result = _ask_ragu(query, session_id)
                answer = result["answer"]
                sources = result.get("sources", [])
            except requests.HTTPError as error:
                # API вернул не-2xx (например, 500) — пытаемся дочитать detail из тела
                try:
                    detail = error.response.json().get("detail", "")
                    if detail:
                        answer = f"Ошибка сервиса: {detail}"
                    else:
                        answer = f"Ошибка сервиса (HTTP {error.response.status_code}). Попробуйте позже."
                except Exception:
                    answer = f"Ошибка сервиса (HTTP {error.response.status_code}). Попробуйте позже."
                sources = []
            except requests.Timeout:
                answer = "Превышено время ожидания. Попробуйте переформулировать вопрос."
                sources = []
            except requests.RequestException:
                answer = "Не удалось связаться с сервисом. Попробуйте позже."
                sources = []
            except RuntimeError as error:
                answer = str(error)
                sources = []
        st.markdown(answer)
        _render_sources(sources)
    session["messages"].append(
        {"role": "assistant", "content": answer, "sources": sources}
    )


def main() -> None:
    _init_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _render_sidebar()

    st.markdown(
        '<div class="topline"><div class="eyebrow">МЕТОДЫ ОПТИМИЗАЦИИ · AI-ПОМОЩНИК</div>'
        f'<div class="status-pill"><span class="status-dot"></span>{"ДЕМО" if DEMO_MODE or not API_URL else "API НАСТРОЕН"}</div></div>',
        unsafe_allow_html=True,
    )

    session_id = st.session_state.active_session_id
    session = st.session_state.sessions[session_id]
    if not session["messages"]:
        _render_welcome()
    else:
        for message in session["messages"]:
            _render_message(message)

    queued_question = st.session_state.pop("queued_question", None)
    prompt = st.chat_input(
        "Спросите о методе, теореме или формуле…",
        max_chars=MAX_QUERY_CHARACTERS,
    )
    st.markdown(
        f'<div class="chat-hint">Ответы — по тексту учебников · до {MAX_QUERY_CHARACTERS} символов</div>',
        unsafe_allow_html=True,
    )
    if queued_question:
        _process_query(queued_question, session_id, session)
        st.rerun()
    elif prompt:
        _process_query(prompt, session_id, session)
        st.rerun()


if __name__ == "__main__":
    main()
