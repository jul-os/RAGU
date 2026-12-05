"""FastAPI backend for RAGU optimization textbooks on Render.

Loads the pre-built graph from index_data/ (committed to git) and connects
to Qdrant Cloud for vectors. Serves POST /api/v1/ask.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from ragu.common.logger import logger

from ragu import (
    BuilderArguments,
    KnowledgeGraph,
    Settings,
    StorageArguments,
)
from ragu.common.prompts.messages import ChatMessages, SystemMessage, UserMessage
from ragu.common.prompts.prompt_storage import RAGUInstruction
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI
from ragu.models.sparse_embedder import BM25
from ragu.search_engine.local_search import LocalSearchEngine, LocalParams
from ragu.search_engine.mix_search import MixSearchEngine, MixQueryParams
from ragu.search_engine.naive_search import NaiveSearchEngine, NaiveSearchParams
from ragu.storage.vdb_storage_adapters.qdrant_vdb import QdrantVectorDBStorage


app = FastAPI(title="RAGU Optimization Textbooks API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    query: str


class AskResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]] = []


_graph: KnowledgeGraph | None = None
_engine: MixSearchEngine | None = None


def _load_dotenv_if_available() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)


def _copy_index_to_temp() -> Path:
    """Copy index_data/ files to a temp writable directory for RAGU storages."""
    index_data = Path(__file__).resolve().parent.parent / "index_data"
    if not index_data.is_dir():
        raise FileNotFoundError(
            f"Не найдена папка {index_data}. Проверьте, что файлы индекса скопированы в репозиторий."
        )
    tmp = Path(tempfile.mkdtemp(prefix="ragu-index-"))
    for item in index_data.iterdir():
        if item.is_file():
            shutil.copy2(item, tmp / item.name)
        elif item.is_dir():
            shutil.copytree(item, tmp / item.name)
    return tmp


async def _init_graph() -> None:
    global _graph, _engine

    # Load .env from project root
    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None  # type: ignore[assignment]
    if load_dotenv:
        load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)

    # Copy index files to temp writable dir (Render FS is ephemeral)
    storage_dir = _copy_index_to_temp()

    # RAGU settings
    Settings.language = os.getenv("RAGU_LANGUAGE", "russian")
    Settings.storage_folder = str(storage_dir)
    Settings.cache_path = str(storage_dir / "cache")
    Settings.llm_context_token_limit = int(os.getenv("RAGU_LLM_CTX_LIMIT", "8000"))
    Settings.embedder_token_limit = int(os.getenv("RAGU_EMBED_LIMIT", "8192"))
    Settings.tokenizer_llm_backend = "tiktoken"
    Settings.tokenizer_llm_name = os.getenv("TOKENIZER_LLM_NAME", "gpt-4o")
    Settings.tokenizer_embedder_backend = "tiktoken"
    Settings.tokenizer_embedder_name = os.getenv("TOKENIZER_EMBEDDER_NAME", "gpt-4o")

    # Validate required env vars
    llm_base_url = os.getenv("LLM_BASE_URL")
    llm_api_key = os.getenv("LLM_API_KEY")
    llm_model = os.getenv("LLM_MODEL_NAME")
    embedder_base_url = os.getenv("EMBEDDER_BASE_URL")
    embedder_api_key = os.getenv("EMBEDDER_API_KEY")
    embedder_model = os.getenv("EMBEDDER_MODEL_NAME")
    embedder_dim = int(os.getenv("EMBEDDER_DIM", "768"))
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")

    missing = []
    if not llm_base_url:
        missing.append("LLM_BASE_URL")
    if not llm_api_key:
        missing.append("LLM_API_KEY")
    if not llm_model:
        missing.append("LLM_MODEL_NAME")
    if not embedder_base_url:
        missing.append("EMBEDDER_BASE_URL")
    if not embedder_api_key:
        missing.append("EMBEDDER_API_KEY")
    if not embedder_model:
        missing.append("EMBEDDER_MODEL_NAME")
    if not qdrant_url:
        missing.append("QDRANT_URL")
    if not qdrant_api_key:
        missing.append("QDRANT_API_KEY")
    if missing:
        raise RuntimeError(f"Не заданы переменные окружения: {', '.join(missing)}")

    # LLM client (remote API — not Ollama, Render Free has no GPU)
    llm_client = CachedAsyncOpenAI(
        base_url=llm_base_url,
        api_key=llm_api_key,
        rate_max_simultaneous=2,
        rate_max_per_minute=int(os.getenv("LLM_MAX_RPM", "10")),
    )
    llm = LLMOpenAI(client=llm_client, model_name=llm_model)

    # Embedder client (remote API)
    embedder_client = CachedAsyncOpenAI(
        base_url=embedder_base_url,
        api_key=embedder_api_key,
        rate_max_simultaneous=4,
    )
    embedder = EmbedderOpenAI(
        client=embedder_client,
        model_name=embedder_model,
        dim=embedder_dim,
    )
    await embedder.initialize()

    # Sparse embedder BM25 (local, no network needed)
    sparse_embedder = BM25(model_name="Qdrant/bm25", language="russian")

    # KnowledgeGraph with Qdrant Cloud
    graph = KnowledgeGraph(
        llm=llm,
        embedder=embedder,
        sparse_embedder=sparse_embedder,
        chunker=None,
        builder_settings=BuilderArguments(
            use_llm_summarization=False,
            make_community_summary=False,
        ),
        storage_settings=StorageArguments(
            vdb_storage_type=QdrantVectorDBStorage,
            vdb_storage_kwargs={
                "url": qdrant_url,
                "api_key": qdrant_api_key,
                "sparse_type": "bm25",
                "timeout": 120,
                # Fixed storage folder so Qdrant collection names stay stable
                # across restarts (temp dir changes every cold start).
                "storage_folder": "/opt/render/project/src/index_data",
            },
        ),
        language=Settings.language,
    )

    # Search engines (hybrid: graph + chunks)
    local = LocalSearchEngine(
        llm=llm,
        knowledge_graph=graph,
        embedder=embedder,
        sparse_embedder=sparse_embedder,
        max_context_length=Settings.llm_context_token_limit,
        tokenizer_backend="tiktoken",
        tokenizer_model="gpt-4o",
    )
    naive = NaiveSearchEngine(
        llm=llm,
        knowledge_graph=graph,
        embedder=embedder,
        sparse_embedder=sparse_embedder,
        max_context_length=Settings.llm_context_token_limit,
        tokenizer_backend="tiktoken",
        tokenizer_model="gpt-4o",
    )
    engine = MixSearchEngine(
        llm=llm,
        engines=[local, naive],
        engine_params=[
            LocalParams(top_k=3, use_summary=False, use_chunks=True),
            NaiveSearchParams(top_k=2),
        ],
        allow_partial_failures=True,
        max_context_length=Settings.llm_context_token_limit,
        tokenizer_backend="tiktoken",
        tokenizer_model="gpt-4o",
    )

    # Custom answer prompt with citations
    refusal_text = "В загруженных учебниках нет точной формулировки по этому вопросу."
    answer_instruction = RAGUInstruction(
        messages=ChatMessages.from_messages(
            [
                SystemMessage(
                    content=(
                        "Ты — строгий академический ассистент по методам оптимизации. "
                        "Отвечай только на основе предоставленного контекста из учебников. "
                        f"Если в контексте нет точного подтверждения ответа, напиши дословно: «{refusal_text}» "
                        "и не додумывай факты или условия теорем. Сохраняй математические формулы "
                        "в LaTeX. Отвечай по-русски. Каждое фактическое утверждение сопровождай "
                        "ссылкой вида [Название учебника, PDF стр. N], используя название и номер "
                        "страницы из метки источника в контексте. Не выдумывай печатные номера страниц."
                    )
                ),
                UserMessage(
                    content=(
                        "Вопрос: {{ query }}\n\n"
                        "Контекст из учебников:\n{{ context }}\n\n"
                        "Язык ответа: {{ language }}"
                    ),
                ),
            ]
        ),
        pydantic_model=str,
        description="Grounded Russian textbook answer with explicit PDF-page citations.",
    )
    engine.update_prompt("mix_search", answer_instruction)

    _graph = graph
    _engine = engine


@app.on_event("startup")
async def startup():
    await _init_graph()


@app.get("/health")
async def health():
    return {"status": "ok", "engine_ready": _engine is not None}


@app.post("/api/v1/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Empty query")
    if len(query) > 1000:
        raise HTTPException(status_code=400, detail="Query too long")

    try:
        response = await asyncio.wait_for(
            _engine.query(
                query,
                params=MixQueryParams(ensemble_responses=False),
            ),
            timeout=120,
        )
        return AskResponse(answer=response.response, sources=[])
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Превышено время ожидания. Попробуйте переформулировать вопрос.")
    except Exception as exc:
        import traceback
        traceback.print_exc()
        logger.exception("Ошибка при обработке запроса /api/v1/ask: {}", exc)
        raise HTTPException(status_code=500, detail=str(exc))