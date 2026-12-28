"""Local model factory (Ollama).

All LLM and embedding calls in the project go through this module so that the
whole pipeline runs 100% locally via Ollama - no HuggingFace / Groq / OpenAI
API keys required.

Override defaults with environment variables:
    OLLAMA_BASE_URL       (default: http://localhost:11434)
    OLLAMA_LLM_MODEL      (default: qwen2.5:3b)          - answer generation
    OLLAMA_REWRITER_MODEL (default: same as OLLAMA_LLM_MODEL) - query rewriting
    OLLAMA_EMBED_MODEL    (default: embeddinggemma-2:440m)
"""

import os
from typing import List

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langsmith import traceable

from utils.logger import get_logger

load_dotenv()
logger_inst = get_logger(__name__)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_LLM_BASE_URL = os.getenv("OLLAMA_LLM_BASE_URL", "https://meal-mouse-investor-wanted.trycloudflare.com")
LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b")
REWRITER_MODEL = os.getenv("OLLAMA_REWRITER_MODEL", LLM_MODEL)
EMBEDDING_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "embeddinggemma-2:440m")

# EmbeddingGemma is trained with task-specific prompts. Using them for
# retrieval noticeably improves query <-> passage matching.
QUERY_PROMPT = "task: search result | query: "
DOCUMENT_PROMPT = "title: none | text: "


def get_chat_model(model: str = LLM_MODEL, temperature: float = 0.1, max_tokens: int = 1024) -> ChatOllama:
    """Return a local chat model served by Ollama."""
    return ChatOllama(
        model=model,
        base_url=OLLAMA_LLM_BASE_URL,
        temperature=temperature,
        num_predict=max_tokens,
        num_ctx=8192,
    )


class PromptedOllamaEmbeddings(Embeddings):
    """OllamaEmbeddings wrapper that prepends task prompts to queries / documents."""

    def __init__(self, model: str = EMBEDDING_MODEL, use_prompts: bool = True):
        self._inner = OllamaEmbeddings(model=model, base_url=OLLAMA_BASE_URL)
        self.use_prompts = use_prompts

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if self.use_prompts:
            texts = [DOCUMENT_PROMPT + t for t in texts]
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        if self.use_prompts:
            text = QUERY_PROMPT + text
        return self._inner.embed_query(text)


def get_embedding_model(model: str = EMBEDDING_MODEL, use_prompts: bool = True) -> Embeddings:
    """Return a local embedding model served by Ollama."""
    logger_inst.info(f"Initializing Ollama embedding model: {model} (task prompts={use_prompts})")
    return PromptedOllamaEmbeddings(model=model, use_prompts=use_prompts)


@traceable(name="get_query_embedding", run_type="embedding")
def get_query_embedding(query: str):
    """Generate a single vector embedding for the incoming user search query."""
    query_embedding = get_embedding_model().embed_query(query)
    logger_inst.info("Successfully embedded the query")
    return query_embedding
