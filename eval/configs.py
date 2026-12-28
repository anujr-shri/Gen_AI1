"""Experiment configurations for the RAG evaluation suite.

Each config is one variant of the pipeline. They are ordered as an
"ablation ladder": every step adds one improvement on top of the previous one,
so the final table reads like  baseline -> +A -> +B -> ... -> final.
"""

CONFIGS1 = {
    # Plain vanilla RAG: fixed-size chunks, raw embeddings, top-3 cosine similarity.
    "v0_naive": dict(
        description="Naive RAG: 1000/200 chunks, similarity top-3",
        chunk_size=1000, chunk_overlap=200, embed_prompts=False,
        search_type="similarity", rerank=False, top_k=3,
    ),
    # Original project design: MMR over-fetch (k=10) + cross-encoder reranking.
    "v1_mmr_rerank": dict(
        description="+ MMR over-fetch(10) + cross-encoder rerank",
        chunk_size=1000, chunk_overlap=200, embed_prompts=False,
        search_type="mmr", rerank=True, fetch_k=10, top_k=3,
    ),
    # Similarity over-fetch + rerank (MMR's diversity can push out relevant slides).
    "v2_sim_rerank": dict(
        description="+ similarity over-fetch(20) + cross-encoder rerank",
        chunk_size=1000, chunk_overlap=200, embed_prompts=False,
        search_type="similarity", rerank=True, fetch_k=20, top_k=3,
    ),
    # EmbeddingGemma task prompts ("task: search result | query: ...").
    "v3_embed_prompts": dict(
        description="+ EmbeddingGemma task-specific prompts",
        chunk_size=1000, chunk_overlap=200, embed_prompts=True,
        search_type="similarity", rerank=True, fetch_k=20, top_k=3,
    ),
    # Smaller chunks + one more retrieved chunk.
    "v4_small_chunks": dict(
        description="+ 600/120 chunks, top-4 context",
        chunk_size=600, chunk_overlap=120, embed_prompts=True,
        search_type="similarity", rerank=True, fetch_k=20, top_k=4,
    ),
}

CONFIGS = {
    "v1_mmr_rerank": dict(
            description="+ MMR over-fetch(10) + cross-encoder rerank",
            chunk_size=1000, chunk_overlap=200, embed_prompts=False,
            search_type="mmr", rerank=True, fetch_k=10, top_k=3,
    ),
    "v2_sim_rerank": dict(
        description="+ similarity over-fetch(20) + cross-encoder rerank",
        chunk_size=1000, chunk_overlap=200, embed_prompts=False,
        search_type="similarity", rerank=True, fetch_k=20, top_k=3,
    )
}

# Which configs get the (slow) LLM-judged DeepEval metrics by default.
DEFAULT_LLM_EVAL = ["v1_mmr_rerank", "v2_sim_rerank"]
