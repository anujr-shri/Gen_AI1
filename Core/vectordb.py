"""Vector store + retrieval (with optional cross-encoder reranking).

Backend selection:
  * If PGVECTOR_CONNECTION_STRING is set -> PGVector (Postgres, see pg_vec_vol.yaml)
  * Otherwise                           -> local persistent ChromaDB (./chroma_db)

Embeddings are produced locally by Ollama (see Core/llm.py).
"""

import hashlib
import os

from dotenv import load_dotenv
from langsmith import traceable

from Core.llm import get_embedding_model
from utils.logger import get_logger

load_dotenv()

logger_instance = get_logger(__name__)

# ---- Model And Vector DB Configuration ----
collection_name = "pdf-qa-project"
reranker_model_name = "cross-encoder/ms-marco-MiniLM-L-12-v2"
VDB_URL = os.getenv("PGVECTOR_CONNECTION_STRING")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.getenv("CHROMA_DIR", os.path.join(BASE_DIR, "..", "chroma_db"))

_reranker_tokenizer = None
_reranker_model = None


def _get_reranker():
    """Lazily load and cache the cross-encoder reranker (runs locally on CPU/GPU)."""
    global _reranker_tokenizer, _reranker_model
    if _reranker_tokenizer is None or _reranker_model is None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        logger_instance.info(f"Loading reranker model: {reranker_model_name}")
        _reranker_tokenizer = AutoTokenizer.from_pretrained(reranker_model_name)
        _reranker_model = AutoModelForSequenceClassification.from_pretrained(reranker_model_name)
        _reranker_model.eval()
    return _reranker_tokenizer, _reranker_model


# ---- Vector store factory ----
def create_vector_store(name: str = collection_name, use_embed_prompts: bool = True, persist_dir: str = CHROMA_DIR):
    """Create (or open) a vector store collection."""
    embeddings = get_embedding_model(use_prompts=use_embed_prompts)
    if VDB_URL:
        from langchain_postgres import PGVector

        logger_instance.info(f"Using PGVector collection '{name}'")
        return PGVector(embeddings=embeddings, collection_name=name, connection=VDB_URL, use_jsonb=True)

    from langchain_chroma import Chroma

    logger_instance.info(f"Using ChromaDB collection '{name}' at {persist_dir}")
    return Chroma(
        collection_name=name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )


_default_store = None


def get_vector_store():
    """Return the (lazily created) default application vector store."""
    global _default_store
    if _default_store is None:
        _default_store = create_vector_store()
    return _default_store


def _doc_id(doc, idx: int) -> str:
    raw = f"{doc.metadata.get('source', '')}|{doc.metadata.get('page', '')}|{idx}|{doc.page_content[:64]}"
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


# --- Add Chunks to Vector DB ---
def add_documents_vdb(docs, store=None, batch_size: int = 64):
    """Add a list of LangChain Document objects to the vector store (idempotent upsert)."""
    if not docs:
        logger_instance.warning("add_documents_vdb called with an empty docs list - nothing to add")
        return
    store = store or get_vector_store()
    ids = [_doc_id(d, i) for i, d in enumerate(docs)]
    for start in range(0, len(docs), batch_size):
        store.add_documents(docs[start:start + batch_size], ids=ids[start:start + batch_size])
    logger_instance.info(f"Added {len(docs)} document(s) to vector store")


# --- Context Reranking ---
def reranking_wrt_query(retrieved_context, query):
    """Re-rank retrieved documents against the query using a cross-encoder.

    Returns a list of (Document, score) tuples sorted by descending relevance.
    """
    if not retrieved_context:
        logger_instance.warning("reranking_wrt_query called with no candidate documents")
        return []

    import torch

    tokenizer, classifier = _get_reranker()
    query_context_pair = [(query, doc.page_content) for doc in retrieved_context]
    features = tokenizer(query_context_pair, padding=True, truncation=True, max_length=512, return_tensors="pt")

    with torch.no_grad():
        scores = classifier(**features).logits.squeeze(-1).cpu().numpy()
    if scores.ndim == 0:
        scores = scores.reshape(1)

    ranked_context = sorted(zip(retrieved_context, scores.tolist()), key=lambda x: x[1], reverse=True)
    logger_instance.info(f"Reranked {len(ranked_context)} candidate document(s) for query")
    return ranked_context


# --- Semantic Searching ---
@traceable(name="context_retrieving", run_type="retriever")
def context_searching(
    query: str,
    top_k: int = 3,
    search_type: str = "mmr",
    fetch_k: int | None = None,
    rerank: bool = True,
    store=None,
):
    """Retrieve the top_k most relevant chunks for a query.

    Over-fetches `fetch_k` candidates (default top_k + 7) via `search_type`
    ("mmr" or "similarity"), optionally reranks them with a cross-encoder and
    trims down to top_k.  Returns a list of (Document, score) tuples.
    """
    store = store or get_vector_store()
    k = fetch_k or (top_k + 7)
    candidates_k = k if rerank else top_k
    logger_instance.info(f"Searching vector store ({search_type}) for query='{query}' (k={candidates_k})")

    if search_type == "mmr":
        retrieved = store.max_marginal_relevance_search(query, k=candidates_k, fetch_k=max(20, candidates_k * 2))
    else:
        retrieved = store.similarity_search(query, k=candidates_k)

    if rerank:
        results = reranking_wrt_query(retrieved, query)
    else:
        results = [(doc, None) for doc in retrieved]

    top_results = results[:top_k]
    logger_instance.info(f"Returning top {len(top_results)} result(s)")
    return top_results
