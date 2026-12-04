"""Build and query RAGU for the two prepared optimization textbooks.

Examples::

    # Local build (requires PDF manifests and Ollama):
    uv run --env-file .env python build_math_optimization.py --build

    # Query using a pre-built index from index_data/ + Qdrant Cloud:
    uv run --env-file .env python build_math_optimization.py --load-index --query "Объясни метод штрафных функций"

    # Just check that index_data/ is present:
    uv run --env-file .env python build_math_optimization.py --check-index

The script does not parse PDFs on import. Indexing runs only with --build.
Querying with --load-index reads the pre-built graph from index_data/ and
connects to Qdrant Cloud for vectors.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import tempfile
from pathlib import Path
from typing import Any

from ragu import (
    ArtifactsExtractorLLM,
    BuilderArguments,
    KnowledgeGraph,
    LocalSearchEngine,
    MixSearchEngine,
    NaiveSearchEngine,
    QueryPlanEngine,
    Settings,
    StorageArguments,
)
from ragu.common.prompts import ICLConfig
from ragu.common.prompts.messages import ChatMessages, SystemMessage, UserMessage
from ragu.common.prompts.prompt_storage import RAGUInstruction
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.llm import LLMOpenAI
from ragu.models.openai import CachedAsyncOpenAI
from ragu.models.sparse_embedder import BM25
from ragu.search_engine.local_search import LocalParams
from ragu.search_engine.mix_search import MixQueryParams
from ragu.search_engine.naive_search import NaiveSearchParams
from ragu.storage.vdb_storage_adapters.qdrant_vdb import QdrantVectorDBStorage


PROJECT_ROOT = Path(__file__).resolve().parent
INDEX_DATA_PATH = PROJECT_ROOT / "index_data"

# Working storage for Render (ephemeral FS): index files are copied here at startup.
WORK_STORAGE_FOLDER = Path(
    os.getenv("RAGU_STORAGE_FOLDER", str(Path("ragu_working_dir") / "math_optimization_mvp"))
).expanduser()
CACHE_FOLDER = WORK_STORAGE_FOLDER / "llm_cache"

BUILD_CHECKPOINT_PATH = WORK_STORAGE_FOLDER / "build_checkpoint.json"

LANGUAGE = "russian"
MAX_QUERY_CHARACTERS = 1000
LLM_CONTEXT_TOKEN_LIMIT = 8000
QUERY_TIMEOUT_SECONDS = 15

# ASSUMPTION: these character limits approximate the requested 800-token chunks
# and 100-token overlap. RAGU's SimpleChunker is character-based; these page-aware
# chunks are supplied directly to KnowledgeGraph so every chunk retains its source.
CHUNK_TARGET_CHARACTERS = 2400
CHUNK_OVERLAP_CHARACTERS = 300
BUILD_BATCH_PAGE_COUNT = 10

OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434/v1"
OLLAMA_DEFAULT_API_KEY = "ollama"
DEFAULT_EMBEDDER_MODEL = "nomic-embed-text"
DEFAULT_LLM_MODEL = "qwen3:4b"
_PAUSE_REQUESTED = False

BOOKS = (
    {
        "prepared_directory": PROJECT_ROOT / "prepared_ch2",
        "pdf_filename": "metody_optimizatsii_2_ch_pdf.pdf",
        "title": "Методы оптимизации, глава 2",
        "chapter": "2",
    },
    {
        "prepared_directory": PROJECT_ROOT / "prepared_ch1",
        "pdf_filename": "mitselmetodyoptimizatsii_ch_1_pdf.pdf",
        "title": "Методы оптимизации (Мицел), глава 1",
        "chapter": "1",
    },
)

REFUSAL_TEXT = "В загруженных учебниках нет точной формулировки по этому вопросу."
ANSWER_INSTRUCTION = RAGUInstruction(
    messages=ChatMessages.from_messages(
        [
            SystemMessage(
                content=(
                    "Ты — строгий академический ассистент по методам оптимизации. "
                    "Отвечай только на основе предоставленного контекста из учебников. "
                    f"Если в контексте нет точного подтверждения ответа, напиши дословно: «{REFUSAL_TEXT}» "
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
                )
            ),
        ]
    ),
    pydantic_model=str,
    description="Grounded Russian textbook answer with explicit PDF-page citations.",
)


def _request_build_pause(_signal_number: int, _frame: Any) -> None:
    """Request a graceful pause after the currently running document batch."""
    global _PAUSE_REQUESTED
    _PAUSE_REQUESTED = True


def _load_dotenv_if_available() -> None:
    """Load the project .env without requiring python-dotenv at runtime."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(PROJECT_ROOT / ".env", override=False)


def _manifest_pages(book: dict[str, str | Path]) -> list[tuple[int, Path, str, int]]:
    prepared_directory = Path(book["prepared_directory"])
    manifest_path = prepared_directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Нет {manifest_path}. Дождитесь завершения подготовки PDF."
        )

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("complete") is not True:
        raise RuntimeError(
            f"{manifest_path} помечен complete=false; частичный корпус индексировать нельзя."
        )

    page_range = manifest.get("page_range")
    if not isinstance(page_range, list) or len(page_range) != 2:
        raise ValueError(f"Некорректный page_range в {manifest_path}.")
    first_page, last_page = int(page_range[0]), int(page_range[1])
    expected_pages = set(range(first_page, last_page + 1))
    processed_pages = {int(page) for page in manifest.get("processed_pages", [])}
    missing_processed = sorted(expected_pages - processed_pages)
    if missing_processed:
        raise RuntimeError(
            f"{manifest_path}: не обработаны страницы {missing_processed[:20]}"
        )

    page_records = {
        int(item["page"]): item
        for item in manifest.get("pages", [])
        if isinstance(item, dict) and "page" in item
    }
    missing_records = sorted(expected_pages - page_records.keys())
    if missing_records:
        raise RuntimeError(
            f"{manifest_path}: нет записей для страниц {missing_records[:20]}"
        )

    failed_pages = sorted(
        page
        for page in expected_pages
        if page_records[page].get("source") == "failed"
    )
    if failed_pages:
        raise RuntimeError(
            f"{manifest_path}: есть страницы с ошибкой распознавания "
            f"{failed_pages[:20]}; сначала проверьте/исправьте их."
        )

    results: list[tuple[int, Path, str, int]] = []
    for page_number in sorted(expected_pages):
        record = page_records[page_number]
        relative_path = Path(record.get("text_path", ""))
        text_path = (
            relative_path
            if relative_path.is_absolute()
            else prepared_directory / relative_path
        )
        if not text_path.is_file():
            raise FileNotFoundError(f"Нет Markdown для страницы: {text_path}")
        text = text_path.read_text(encoding="utf-8").strip()
        if not text:
            raise RuntimeError(f"Пустой текст страницы: {text_path}")
        results.append(
            (page_number, text_path, text, int(bool(record.get("needs_review"))))
        )

    return results


def check_inputs() -> list[tuple[dict[str, str | Path], list[tuple[int, Path, str, int]]]]:
    """Validate both completed conversion manifests and report review warnings."""
    loaded = [(book, _manifest_pages(book)) for book in BOOKS]
    for book, pages in loaded:
        review_count = sum(page[3] for page in pages)
        print(
            f"{book['pdf_filename']}: {len(pages)} страниц готовы; "
            f"страниц с needs_review={review_count}."
        )
    return loaded


def check_index_data() -> None:
    """Verify that index_data/ contains the required pre-built graph files."""
    required = ["knowledge_graph.gml", "kv_chunks.json", "build_checkpoint.json"]
    missing = [name for name in required if not (INDEX_DATA_PATH / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"В index_data/ отсутствуют файлы: {', '.join(missing)}. "
            f"Скопируйте их из ~/ragu_data/math_optimization_mvp/ или соберите индекс локально."
        )
    state = json.loads(
        (INDEX_DATA_PATH / "build_checkpoint.json").read_text(encoding="utf-8")
    )
    if state.get("status") != "complete":
        raise RuntimeError(
            "Индекс в index_data/ собран не完全; повторите локальную сборку."
        )
    print(
        f"index_data/ готов: {state.get('completed_batches', [])} / {state.get('total_batches')} пакетов."
    )


def _page_chunks(text: str, prefix: str) -> list[str]:
    """Split one page near paragraph boundaries and repeat source metadata per chunk."""
    max_body = max(1, CHUNK_TARGET_CHARACTERS - len(prefix) - 1)
    content = re.sub(r"\r\n?", "\n", text).strip()
    if not content:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(content):
        end = min(start + max_body, len(content))
        if end < len(content):
            lower_bound = start + max_body // 2
            paragraph_break = content.rfind("\n\n", lower_bound, end)
            line_break = content.rfind("\n", lower_bound, end)
            boundary = max(paragraph_break, line_break)
            if boundary > start:
                end = boundary

        body = content[start:end].strip()
        if body:
            chunks.append(f"{prefix}\n{body}")
        if end >= len(content):
            break

        next_start = max(start + 1, end - CHUNK_OVERLAP_CHARACTERS)
        next_paragraph = content.find("\n\n", next_start, end)
        if next_paragraph != -1:
            next_start = next_paragraph + 2
        start = next_start

    return chunks


def load_source_page_chunks(
    loaded_books: list[
        tuple[dict[str, str | Path], list[tuple[int, Path, str, int]]]
    ],
) -> list[list[str]]:
    """Read page Markdown and retain page boundaries for checkpointed batches."""
    page_chunks: list[list[str]] = []
    for book, pages in loaded_books:
        for page_number, _path, text, _needs_review in pages:
            prefix = (
                f"Источник: {book['title']}; глава {book['chapter']}; "
                f"PDF-страница {page_number}; файл {book['pdf_filename']}."
            )
            chunks = _page_chunks(text, prefix)
            if chunks:
                page_chunks.append(chunks)
    return page_chunks


def _write_build_checkpoint(state: dict[str, Any], storage_folder: Path) -> None:
    """Atomically persist completed document batches for safe resumption."""
    storage_folder.mkdir(parents=True, exist_ok=True)
    temporary_path = storage_folder / "build_checkpoint.json.tmp"
    temporary_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(storage_folder / "build_checkpoint.json")


def _prepare_build_checkpoint(
    page_chunks: list[list[str]], storage_folder: Path
) -> tuple[list[list[str]], dict[str, Any]]:
    """Create or validate a checkpoint; refuse to mix a different corpus into an index."""
    checkpoint_path = storage_folder / "build_checkpoint.json"
    fingerprint = hashlib.sha256()
    for page_index, chunks in enumerate(page_chunks):
        fingerprint.update(f"page:{page_index}\0".encode("utf-8"))
        for chunk in chunks:
            fingerprint.update(chunk.encode("utf-8"))
            fingerprint.update(b"\0")

    batches = [
        [chunk for page in page_chunks[start : start + BUILD_BATCH_PAGE_COUNT] for chunk in page]
        for start in range(0, len(page_chunks), BUILD_BATCH_PAGE_COUNT)
    ]
    expected = {
        "corpus_fingerprint": fingerprint.hexdigest(),
        "batch_page_count": BUILD_BATCH_PAGE_COUNT,
        "total_batches": len(batches),
        "completed_batches": [],
        "status": "in_progress",
    }

    if checkpoint_path.is_file():
        state: dict[str, Any] = json.loads(
            checkpoint_path.read_text(encoding="utf-8")
        )
        for key in ("corpus_fingerprint", "batch_page_count", "total_batches"):
            if state.get(key) != expected[key]:
                raise RuntimeError(
                    "Сохранённая сборка относится к другому составу корпуса или размеру пакета. "
                    f"Не меняйте данные в {storage_folder}; выберите отдельную папку сборки."
                )
        completed = state.get("completed_batches", [])
        if not isinstance(completed, list) or any(
            not isinstance(item, int) or item < 0 or item >= len(batches)
            for item in completed
        ):
            raise ValueError(f"Некорректный список completed_batches в {checkpoint_path}.")
        state["completed_batches"] = sorted(set(completed))
    else:
        if storage_folder.exists() and any(storage_folder.iterdir()):
            raise RuntimeError(
                f"В {storage_folder} уже есть данные, но нет build_checkpoint.json. "
                "Чтобы не смешать индексы, выберите отдельную папку сборки."
            )
        state = expected
        _write_build_checkpoint(state, storage_folder)

    return batches, state


def _copy_index_data_to_temp() -> Path:
    """Copy index_data/ files to a temp writable directory for RAGU storages."""
    if not INDEX_DATA_PATH.is_dir():
        raise FileNotFoundError(f"Не найдена папка {INDEX_DATA_PATH}. Проверьте, что файлы индекса скопированы в репозиторий.")
    tmp = Path(tempfile.mkdtemp(prefix="ragu-index-"))
    for item in INDEX_DATA_PATH.iterdir():
        if item.is_file():
            shutil.copy2(item, tmp / item.name)
        elif item.is_dir():
            shutil.copytree(item, tmp / item.name)
    return tmp


async def _make_ragu_components(
    storage_folder: Path,
) -> tuple[KnowledgeGraph, MixSearchEngine, EmbedderOpenAI]:
    """Build KnowledgeGraph + MixSearchEngine + Embedder.

    Uses remote LLM/embedder APIs (env vars) and Qdrant Cloud for vectors.
    Graph/KV files are read from storage_folder (copied from index_data/).
    """
    llm_base_url = os.getenv("LLM_BASE_URL")
    llm_api_key = os.getenv("LLM_API_KEY")
    llm_model = os.getenv("LLM_MODEL_NAME", DEFAULT_LLM_MODEL)
    llm_rpm = int(os.getenv("LLM_MAX_RPM", "10") if os.getenv("LLM_MAX_RPM", "10").isdecimal() else "10")

    embedder_base_url = os.getenv("EMBEDDER_BASE_URL")
    embedder_api_key = os.getenv("EMBEDDER_API_KEY")
    embedder_model = os.getenv("EMBEDDER_MODEL_NAME", DEFAULT_EMBEDDER_MODEL)
    _embedder_dim_raw = os.getenv("EMBEDDER_DIM", "768")
    try:
        embedder_dim = int(_embedder_dim_raw)
    except (TypeError, ValueError):
        embedder_dim = 768

    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")

    if not llm_base_url or not llm_api_key:
        raise ValueError("Задайте LLM_BASE_URL и LLM_API_KEY в .env (удалённый LLM API).")
    if not embedder_base_url or not embedder_api_key:
        raise ValueError("Задайте EMBEDDER_BASE_URL и EMBEDDER_API_KEY в .env (удалённый API эмбеддингов).")
    if not qdrant_url or not qdrant_api_key:
        raise ValueError("Задайте QDRANT_URL и QDRANT_API_KEY в .env (Qdrant Cloud).")

    Settings.language = LANGUAGE
    Settings.storage_folder = str(storage_folder)
    Settings.cache_path = str(storage_folder / "cache")
    Settings.llm_context_token_limit = LLM_CONTEXT_TOKEN_LIMIT
    Settings.embedder_token_limit = 8192
    Settings.tokenizer_llm_backend = "tiktoken"
    Settings.tokenizer_llm_name = "gpt-4o"
    Settings.tokenizer_embedder_backend = "tiktoken"
    Settings.tokenizer_embedder_name = "gpt-4o"

    llm_client = CachedAsyncOpenAI(
        base_url=llm_base_url,
        api_key=llm_api_key,
        rate_max_simultaneous=2,
        rate_max_per_minute=llm_rpm,
        cache=str(CACHE_FOLDER),
    )
    embedder_client = CachedAsyncOpenAI(
        base_url=embedder_base_url,
        api_key=embedder_api_key,
        rate_max_simultaneous=4,
        cache=str(CACHE_FOLDER / "embeddings"),
    )
    llm = LLMOpenAI(client=llm_client, model_name=llm_model)
    embedder = EmbedderOpenAI(client=embedder_client, model_name=embedder_model, dim=embedder_dim)
    await embedder.initialize()
    sparse_embedder = BM25(model_name="Qdrant/bm25", language=LANGUAGE)

    graph = KnowledgeGraph(
        llm=llm,
        embedder=embedder,
        sparse_embedder=sparse_embedder,
        chunker=None,
        artifact_extractor=ArtifactsExtractorLLM(
            llm=llm,
            embedder=embedder,
            icl_config=ICLConfig(enabled=False),
            do_validation=False,
            language=LANGUAGE,
            ontology=None,
        ),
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
            },
        ),
        language=LANGUAGE,
    )

    local = LocalSearchEngine(
        llm=llm,
        knowledge_graph=graph,
        embedder=embedder,
        sparse_embedder=sparse_embedder,
        max_context_length=LLM_CONTEXT_TOKEN_LIMIT,
        tokenizer_backend="tiktoken",
        tokenizer_model="gpt-4o",
    )
    naive = NaiveSearchEngine(
        llm=llm,
        knowledge_graph=graph,
        embedder=embedder,
        sparse_embedder=sparse_embedder,
        max_context_length=LLM_CONTEXT_TOKEN_LIMIT,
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
        allow_partial_failures=False,
        max_context_length=LLM_CONTEXT_TOKEN_LIMIT,
        tokenizer_backend="tiktoken",
        tokenizer_model="gpt-4o",
    )
    engine.update_prompt("mix_search", ANSWER_INSTRUCTION)
    return graph, engine, embedder


async def main(
    do_build: bool = False,
    load_index: bool = False,
    query: str | None = None,
    use_query_plan: bool = False,
    check_only: bool = False,
    check_index: bool = False,
) -> None:
    """Build, load, or query the RAGU graph for the optimization textbooks."""
    _load_dotenv_if_available()

    if check_only:
        check_inputs()
        return

    if check_index:
        check_index_data()
        return

    storage_folder: Path | None = None
    batches: list[list[str]] = []
    build_state: dict[str, Any] | None = None

    if do_build:
        loaded_books = check_inputs()
        page_chunks = load_source_page_chunks(loaded_books)
        if not page_chunks:
            raise ValueError("Не найдено ни одного непустого Markdown-фрагмента.")
        batches, build_state = _prepare_build_checkpoint(page_chunks, WORK_STORAGE_FOLDER)
        print(
            f"Подготовлено {sum(map(len, page_chunks))} source-aware фрагментов "
            f"в {len(batches)} пакетах по {BUILD_BATCH_PAGE_COUNT} страниц. "
            f"Сборка сохраняется между пакетами в {WORK_STORAGE_FOLDER}."
        )
    elif load_index:
        check_index_data()
        storage_folder = _copy_index_data_to_temp()
        print(f"Индекс загружен из index_data/ во временное хранилище {storage_folder}.")
    elif query is not None:
        # Auto-load from index_data/ if no explicit build/load flag
        check_index_data()
        storage_folder = _copy_index_data_to_temp()
        print(f"Индекс загружен из index_data/ во временное хранилище {storage_folder}.")
    else:
        # No action: just construct components with empty storage (for validation)
        storage_folder = WORK_STORAGE_FOLDER

    graph, engine, embedder = await _make_ragu_components(
        storage_folder if storage_folder else WORK_STORAGE_FOLDER
    )
    global _PAUSE_REQUESTED
    _PAUSE_REQUESTED = False
    previous_handlers: dict[int, Any] = {}
    if do_build:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _request_build_pause)
    try:
        if do_build:
            assert build_state is not None
            completed = set(build_state["completed_batches"])
            for batch_index, documents in enumerate(batches):
                if batch_index in completed:
                    continue
                if _PAUSE_REQUESTED:
                    print("Сборка поставлена на паузу до следующего пакета.")
                    break
                print(
                    f"Пакет {batch_index + 1}/{len(batches)}: "
                    f"индексирую {len(documents)} фрагментов."
                )
                await graph.build_from_docs(documents)
                completed.add(batch_index)
                build_state["completed_batches"] = sorted(completed)
                build_state["status"] = (
                    "complete" if len(completed) == len(batches) else "in_progress"
                )
                _write_build_checkpoint(build_state, WORK_STORAGE_FOLDER)
                print(
                    f"Пакет сохранён ({len(completed)}/{len(batches)}). "
                    "Для паузы нажмите Ctrl+C; текущий пакет завершится и сохранится."
                )
                if _PAUSE_REQUESTED:
                    print("Сборка поставлена на паузу; повторный --build продолжит её.")
                    break
            else:
                print("Индексация завершена.")

        if query is not None:
            if not query.strip():
                raise ValueError("Вопрос не должен быть пустым.")
            if len(query) > MAX_QUERY_CHARACTERS:
                raise ValueError(
                    f"Вопрос длиннее {MAX_QUERY_CHARACTERS} символов."
                )
            selected_engine = QueryPlanEngine(engine=engine) if use_query_plan else engine
            if use_query_plan:
                response_call = selected_engine.query(query)
            else:
                response_call = selected_engine.query(
                    query,
                    params=MixQueryParams(ensemble_responses=False),
                )
            try:
                response = await asyncio.wait_for(
                    response_call,
                    timeout=QUERY_TIMEOUT_SECONDS,
                )
            except TimeoutError as exc:
                raise RuntimeError(
                    "Превышено время ожидания. Попробуйте переформулировать вопрос."
                ) from exc
            print(response.response)
    finally:
        await graph.index.close()
        for sig, previous_handler in previous_handlers.items():
            signal.signal(sig, previous_handler)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build/update the RAGU graph from PDF manifests; requires local Ollama and complete page manifests.",
    )
    parser.add_argument(
        "--load-index",
        action="store_true",
        help="Load pre-built graph from index_data/ and connect to Qdrant Cloud (no building).",
    )
    parser.add_argument(
        "--check-index",
        action="store_true",
        help="Check that index_data/ contains a complete pre-built index.",
    )
    parser.add_argument("--query", help="Ask one question (maximum 1000 characters).")
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Decompose a multi-hop question; slower than the default retrieval path.",
    )
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Check both conversion manifests and page files without building.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.query is not None and len(args.query) > MAX_QUERY_CHARACTERS:
        raise SystemExit(f"Вопрос длиннее {MAX_QUERY_CHARACTERS} символов.")
    if not (
        args.build
        or args.load_index
        or args.query is not None
        or args.check_inputs
        or args.check_index
    ):
        raise SystemExit("Укажите --check-index, --check-inputs, --build, --load-index или --query.")
    try:
        asyncio.run(
            main(
                do_build=args.build,
                load_index=args.load_index,
                query=args.query,
                use_query_plan=args.plan,
                check_only=args.check_inputs,
                check_index=args.check_index,
            )
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc