"""One-time script: upload pre-built index from index_data/ to Qdrant Cloud.

Reads entities/relations from knowledge_graph.gml and chunks from kv_chunks.json,
computes embeddings via the remote embedder API, and upserts everything to
Qdrant Cloud collections used by the API.

Also probes the embedder to report the real vector dimension, so you can verify
that EMBEDDER_DIM in Render Dashboard matches the model.

Usage:
    uv run --env-file .env python scripts/load_index_to_qdrant.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env from project root
load_dotenv(PROJECT_ROOT / ".env", override=False)

COHERE_MAX_TEXT_CHARS = 2048


def _truncate_for_cohere(texts: list[str]) -> list[str]:
    return [t[:COHERE_MAX_TEXT_CHARS] for t in texts]

import numpy as np
from ragu.storage.types import Point

from ragu import (
    BuilderArguments,
    KnowledgeGraph,
    Settings,
    StorageArguments,
)
from ragu.models.embedder import EmbedderOpenAI
from ragu.models.openai import CachedAsyncOpenAI
from ragu.models.sparse_embedder import BM25
from ragu.storage.vdb_storage_adapters.qdrant_vdb import QdrantVectorDBStorage


async def main() -> None:
    # --- env vars ---
    qdrant_url = os.getenv("QDRANT_URL")
    qdrant_api_key = os.getenv("QDRANT_API_KEY")
    embedder_base_url = os.getenv("EMBEDDER_BASE_URL")
    embedder_api_key = os.getenv("EMBEDDER_API_KEY")
    embedder_model = os.getenv("EMBEDDER_MODEL_NAME")
    embedder_dim = int(os.getenv("EMBEDDER_DIM", "768"))

    missing = []
    for name, val in (
        ("QDRANT_URL", qdrant_url),
        ("QDRANT_API_KEY", qdrant_api_key),
        ("EMBEDDER_BASE_URL", embedder_base_url),
        ("EMBEDDER_API_KEY", embedder_api_key),
        ("EMBEDDER_MODEL_NAME", embedder_model),
    ):
        if not val:
            missing.append(name)
    if missing:
        print(f"Ошибка: не заданы переменные окружения: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)

    # --- settings ---
    Settings.language = os.getenv("RAGU_LANGUAGE", "russian")
    Settings.storage_folder = str(PROJECT_ROOT / "index_data")
    cache_dir = PROJECT_ROOT / "index_data" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    Settings.cache_path = str(cache_dir)
    Settings.embedder_token_limit = int(os.getenv("RAGU_EMBED_LIMIT", "8192"))
    Settings.tokenizer_embedder_backend = "tiktoken"
    Settings.tokenizer_embedder_name = os.getenv("TOKENIZER_EMBEDDER_NAME", "gpt-4o")

    # --- embedder client ---
    embedder_client = CachedAsyncOpenAI(
        base_url=embedder_base_url,
        api_key=embedder_api_key,
        rate_max_simultaneous=4,
    )
    embedder = EmbedderOpenAI(
        client=embedder_client,
        model_name=embedder_model,
        # dim=None lets initialize() auto-detect the real dimension from the API
        dim=None,
        batch_size=96,  # Cohere API limit: max 96 inputs per request
    )
    await embedder.initialize()

    # --- check real dimension ---
    real_dim = embedder.dim
    print(f"Настроенный EMBEDDER_DIM={embedder_dim}")
    print(f"Реальная размерность эмбеддинга от модели '{embedder_model}': {real_dim}")
    if real_dim != embedder_dim:
        print(
            f"ВНИМАНИЕ: несовпадение размерности! "
            f"EMBEDDER_DIM={embedder_dim}, но модель возвращает {real_dim}. "
            f"Задайте EMBEDDER_DIM={real_dim} в Render Dashboard.",
            file=sys.stderr,
        )
    else:
        print("Размерность совпадает.")

    # --- sparse embedder ---
    sparse_embedder = BM25(model_name="Qdrant/bm25", language="russian")

    # --- Delete existing Qdrant collections (wrong dimension) ---
    from qdrant_client import AsyncQdrantClient
    qdrant_client = AsyncQdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    collections = await qdrant_client.get_collections()
    for coll in collections.collections:
        await qdrant_client.delete_collection(coll.name)
        print(f"Удалена старая kolekция: {coll.name}")
    await qdrant_client.close()

    # --- KnowledgeGraph (loads GML + KV from index_data/) ---
    graph = KnowledgeGraph(
        llm=None,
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
                "storage_folder": str(PROJECT_ROOT / "index_data"),
            },
        ),
        language=Settings.language,
    )

    total_upserted = 0

    # --- 1. Upload nodes (entities) ---
    print("\n=== Загрузка узлов (entities) ===")
    all_nodes = await graph.index.graph_backend.get_all_nodes()
    print(f"Найдено узлов: {len(all_nodes)}")
    if all_nodes:
        node_texts = _truncate_for_cohere([n.to_text() for n in all_nodes])
        node_embeddings = await embedder.batch_embed_text(
            node_texts, desc="Node embeddings"
        )
        sparse_node_embeddings = sparse_embedder.embed_document(node_texts)

        vdb_data = [
            Point(
                id=n.id,
                dense_embedding=np.array(dense),
                sparse_embedding=sparse,
                metadata=n.to_dict(),
            )
            for n, dense, sparse in zip(all_nodes, node_embeddings, sparse_node_embeddings)
        ]
        await graph.index.nodes_vector_db.upsert(vdb_data)
        await graph.index.nodes_vector_db.index_done_callback()
        total_upserted += len(vdb_data)
        print(f"Загружено узлов в Qdrant: {len(vdb_data)}")

    # --- 2. Upload edges (relations) ---
    print("\n=== Загрузка рёбер (relations) ===")
    all_edges = await graph.index.graph_backend.get_all_edges()
    print(f"Найдено рёбер: {len(all_edges)}")
    if all_edges:
        edge_texts = _truncate_for_cohere([e.to_text() for e in all_edges])
        edge_embeddings = await embedder.batch_embed_text(
            edge_texts, desc="Edge embeddings"
        )
        sparse_edge_embeddings = sparse_embedder.embed_document(edge_texts)

        vdb_data = [
            Point(
                id=e.id,
                dense_embedding=np.array(dense),
                sparse_embedding=sparse,
                metadata=e.to_dict(),
            )
            for e, dense, sparse in zip(all_edges, edge_embeddings, sparse_edge_embeddings)
        ]
        await graph.index.edges_vector_db.upsert(vdb_data)
        await graph.index.edges_vector_db.index_done_callback()
        total_upserted += len(vdb_data)
        print(f"Загружено рёбер в Qdrant: {len(vdb_data)}")

    # --- 3. Upload chunks ---
    print("\n=== Загрузка чанков (chunks) ===")
    all_chunk_ids = await graph.index.chunks_kv_storage.all_keys()
    print(f"Найдено чанков: {len(all_chunk_ids)}")
    if all_chunk_ids:
        chunks = await graph.index.get_chunks(all_chunk_ids)
        chunks = [c for c in chunks if c is not None]
        print(f"Прочитано чанков из KV: {len(chunks)}")

        chunk_texts = _truncate_for_cohere([c.content for c in chunks])
        chunk_embeddings = await embedder.batch_embed_text(
            chunk_texts, desc="Chunk embeddings"
        )
        sparse_chunk_embeddings = sparse_embedder.embed_document(chunk_texts)

        vdb_data = [
            Point(
                id=c.id,
                dense_embedding=np.array(dense),
                sparse_embedding=sparse,
                metadata={"content": c.content, "doc_id": c.doc_id},
            )
            for c, dense, sparse in zip(chunks, chunk_embeddings, sparse_chunk_embeddings)
        ]
        await graph.index.chunks_vector_db.upsert(vdb_data)
        await graph.index.chunks_vector_db.index_done_callback()
        total_upserted += len(vdb_data)
        print(f"Загружено чанков в Qdrant: {len(vdb_data)}")

    await graph.index.close()
    print(f"\nГотово. Всего загружено в Qdrant Cloud: {total_upserted} векторов.")


if __name__ == "__main__":
    asyncio.run(main())
