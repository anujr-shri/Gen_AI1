"""RAG pipeline module: rewrites queries, retrieves context, and generates answers.

All generation runs locally through Ollama (see Core/llm.py).
"""

import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langsmith import traceable

from Core.llm import LLM_MODEL, REWRITER_MODEL, get_chat_model
from Core.vectordb import context_searching
from utils.logger import get_logger

load_dotenv()
logger = get_logger(__name__)

# In-memory conversation history (list of HumanMessage / AIMessage)
history = []

# --- Load prompt templates from disk ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "../prompt_query.txt"), "r", encoding="utf-8") as file:
    query_prompt = file.read()

with open(os.path.join(BASE_DIR, "../prompt_text.txt"), "r", encoding="utf-8") as file:
    prompt = file.read()

# Main generation prompt: system instruction + human prompt (with PDF context)
template = ChatPromptTemplate(
    [
        ("system", "You are a helpful AI bot."),
        ("human", prompt),
    ]
)

# Query-rewriting prompt: prior conversation history + the rewrite instruction
query_template = ChatPromptTemplate(
    [
        MessagesPlaceholder(variable_name="history"),
        ("human", query_prompt),
    ]
)


def create_model(max_token: int = 1024, temperature: float = 0.1):
    """Primary local model used for answer generation."""
    return get_chat_model(LLM_MODEL, temperature=temperature, max_tokens=max_token)


def create_rewriter_model(max_token: int = 256, temperature: float = 0.0):
    """Local model used for query rewriting."""
    return get_chat_model(REWRITER_MODEL, temperature=temperature, max_tokens=max_token)


# Instantiate models once at import time (cheap: Ollama loads weights lazily)
model = create_model()
query_rewriter = create_rewriter_model()


@traceable(name="query_rewrtting", run_type="llm")
def rewrite_query(query: str, history, query_resolver):
    """Rewrite/contextualize the user's query using conversation history."""
    if not history:
        # Nothing to resolve against - avoid an extra LLM call and query drift.
        return query
    prompt_value = query_template.invoke({"history": history, "question": query})
    result = query_resolver.invoke(prompt_value)
    return result.content


def generate_answer(question: str, contexts: list[str], llm=None) -> str:
    """Generate an answer grounded in the given context chunks."""
    llm_input = template.invoke({"pdf_knowledge": "\n\n".join(contexts), "user_input": question})
    return (llm or model).invoke(llm_input).content


@traceable(name="rag_answer", run_type="chain")
def rag_answer(query: str, top_k: int = 3, chat_history=None, store=None, **retrieval_kwargs) -> dict:
    """Full RAG call returning the answer *and* the retrieved chunks (used by eval)."""
    chat_history = chat_history if chat_history is not None else []

    context_query = rewrite_query(query, chat_history, query_rewriter)
    if not context_query or context_query.strip() == "":
        context_query = query
    logger.info(f"Debug: user query rewritten to: {context_query}")

    # Retrieve with the *rewritten* (standalone) query
    results = context_searching(context_query, top_k, store=store, **retrieval_kwargs)
    docs = [doc for doc, _ in results]
    contexts = [doc.page_content for doc in docs]

    answer = generate_answer(context_query, contexts)
    return {"answer": answer, "contexts": contexts, "docs": docs, "rewritten_query": context_query}


@traceable(name="llm_inference", run_type="llm")
def inference_llm(query: str, top_k: int = 3):
    """
    Run the full RAG pipeline:
      1. Rewrite the query using conversation history.
      2. Retrieve (MMR) + rerank (cross-encoder) relevant chunks from the vector DB.
      3. Generate an answer grounded in the retrieved context.
      4. Update conversation history with the new turn.
    """
    out = rag_answer(query, top_k=top_k, chat_history=history)
    history.append(HumanMessage(content=query))
    history.append(AIMessage(content=out["answer"]))
    logger.info(f"Model response: {out['answer']}")
    return out["answer"]
