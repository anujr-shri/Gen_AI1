"""End-to-end evaluation suite for the PDF RAG chatbot (100% local, Ollama + DeepEval).

Stages
------
1. Ingest test/testing.pdf into one Chroma collection per (chunking, embedding) setting.
2. Retrieval eval (deterministic, no LLM judge): Hit@k, MRR, Precision@k, Recall@k of the
   retrieved chunks against the golden source pages, for every config in eval/configs.py.
3. Generation eval (DeepEval, LLM-as-judge with a local Ollama model):
   Answer Correctness (G-Eval), Answer Relevancy, Faithfulness,
   Contextual Precision, Contextual Recall - for the baseline and the best config.
4. Print a before -> after summary table in the terminal and save JSON to eval/results/.

Usage (from the repo root):
    .ven\\Scripts\\python.exe -m eval.run_eval                     # full run
    .ven\\Scripts\\python.exe -m eval.run_eval --limit 10          # quick smoke run
    .ven\\Scripts\\python.exe -m eval.run_eval --retrieval-only    # skip LLM-judge stage
    .ven\\Scripts\\python.exe -m eval.run_eval --llm-configs v0_naive v1_mmr_rerank final
"""

import argparse
import json
import os
import sys
import time
from statistics import mean

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # chroma
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import logging  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

from Core.llm import LLM_MODEL, EMBEDDING_MODEL, OLLAMA_BASE_URL, OLLAMA_LLM_BASE_URL  # noqa: E402
from Core.pdf_processing import split_document  # noqa: E402
from Core.vectordb import add_documents_vdb, context_searching, create_vector_store  # noqa: E402
from eval.configs import CONFIGS, DEFAULT_LLM_EVAL  # noqa: E402

# Keep the terminal readable: project loggers still write everything to app.log.
for _name in list(logging.root.manager.loggerDict):
    if _name.startswith(("Core", "utils", "httpx", "chromadb")):
        for _h in logging.getLogger(_name).handlers:
            if isinstance(_h, logging.StreamHandler) and not isinstance(_h, logging.FileHandler):
                _h.setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

PDF_PATH = os.path.join(ROOT, "test", "testing.pdf")
DATASET_PATH = os.path.join(ROOT, "eval", "golden_dataset.json")
RESULTS_DIR = os.path.join(ROOT, "eval", "results")
EVAL_CHROMA_DIR = os.path.join(ROOT, "eval", ".chroma_eval")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "600")
# qwen2.5:3b is the generator; a *different*, stronger model judges it (avoids self-grading bias).
# eval/judge_sanity.py showed qwen2.5:3b is not a reliable judge (scored a correct answer 0.1).
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemma3:12b")
JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL", OLLAMA_LLM_BASE_URL)


def hr(title=""):
    print("\n" + "=" * 90)
    if title:
        print(f"  {title}")
        print("=" * 90)


# --------------------------------------------------------------------------- #
# 1. Ingestion
# --------------------------------------------------------------------------- #
_stores = {}


def get_store(cfg):
    key = (cfg["chunk_size"], cfg["chunk_overlap"], cfg["embed_prompts"])
    if key in _stores:
        return _stores[key]
    name = f"eval_c{cfg['chunk_size']}_o{cfg['chunk_overlap']}_p{int(cfg['embed_prompts'])}"
    store = create_vector_store(name=name, use_embed_prompts=cfg["embed_prompts"], persist_dir=EVAL_CHROMA_DIR)
    chunks = split_document([PDF_PATH], chunk_size=cfg["chunk_size"], chunk_overlap=cfg["chunk_overlap"])
    existing = store._collection.count()
    if existing != len(chunks):
        if existing:
            store.reset_collection()
        t = time.time()
        add_documents_vdb(chunks, store=store)
        print(f"  [ingest] {name}: {len(chunks)} chunks embedded in {time.time() - t:.1f}s")
    else:
        print(f"  [ingest] {name}: {existing} chunks (cached)")
    _stores[key] = store
    return store


def retrieval_kwargs(cfg):
    kw = dict(search_type=cfg["search_type"], rerank=cfg["rerank"])
    if cfg.get("fetch_k"):
        kw["fetch_k"] = cfg["fetch_k"]
    return kw


# --------------------------------------------------------------------------- #
# 2. Retrieval evaluation (deterministic)
# --------------------------------------------------------------------------- #
def eval_retrieval(name, cfg, dataset):
    store = get_store(cfg)
    hits, rr, prec, rec = [], [], [], []
    t = time.time()
    for ex in dataset:
        gold = set(ex["source_pages"])
        results = context_searching(ex["question"], cfg["top_k"], store=store, **retrieval_kwargs(cfg))
        pages = [doc.metadata.get("page") for doc, _ in results]
        rel = [p in gold for p in pages]
        hits.append(1.0 if any(rel) else 0.0)
        rr.append(next((1.0 / (i + 1) for i, r in enumerate(rel) if r), 0.0))
        prec.append(sum(rel) / max(len(rel), 1))
        rec.append(len(gold & set(pages)) / len(gold))
    out = {
        "hit_rate": mean(hits), "mrr": mean(rr), "precision": mean(prec), "recall": mean(rec),
        "latency_s": (time.time() - t) / len(dataset),
    }
    print(f"  {name:<18} Hit@{cfg['top_k']}={out['hit_rate']:.3f}  MRR={out['mrr']:.3f}  "
          f"P@k={out['precision']:.3f}  R@k={out['recall']:.3f}  ({out['latency_s']:.2f}s/q)")
    return out


# --------------------------------------------------------------------------- #
# 3. Generation evaluation (DeepEval + local Ollama judge)
# --------------------------------------------------------------------------- #
def generate_answers(name, cfg, dataset, use_cache=True):
    """Run the real RAG pipeline (Core.inference.rag_answer) for every question."""
    from Core.inference import rag_answer

    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache_path = os.path.join(RESULTS_DIR, f"answers_{name}.json")
    cache = {}
    if use_cache and os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            cache = {r["id"]: r for r in json.load(f)}

    store = get_store(cfg)
    rows, t = [], time.time()
    for i, ex in enumerate(dataset, 1):
        if ex["id"] in cache and cache[ex["id"]].get("config") == cfg:
            rows.append(cache[ex["id"]])
            continue
        out = rag_answer(ex["question"], top_k=cfg["top_k"], store=store, **retrieval_kwargs(cfg))
        rows.append({"id": ex["id"], "question": ex["question"], "expected_output": ex["expected_output"],
                     "actual_output": out["answer"], "retrieval_context": out["contexts"], "config": cfg})
        print(f"\r  [generate] {name}: {i}/{len(dataset)}", end="", flush=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"\r  [generate] {name}: {len(dataset)}/{len(dataset)} answers ({time.time() - t:.0f}s)")
    return rows


def build_metrics(judge):
    from deepeval.metrics import (AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric,
                                  FaithfulnessMetric, GEval)
    from deepeval.test_case import SingleTurnParams as LLMTestCaseParams

    correctness = GEval(
        name="Correctness",
        evaluation_steps=[
            "Compare the facts in 'actual output' with the facts in 'expected output'.",
            "Heavily penalize any fact in 'actual output' that contradicts 'expected output'.",
            "Penalize missing key facts from 'expected output'; extra correct detail is acceptable.",
            "Saying the document does not contain the answer counts as incorrect.",
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT,
                           LLMTestCaseParams.EXPECTED_OUTPUT],
        model=judge, threshold=0.5,
    )
    kw = dict(model=judge, threshold=0.5, include_reason=False)
    return [
        correctness,
        AnswerRelevancyMetric(**kw),
        FaithfulnessMetric(**kw),
        ContextualPrecisionMetric(**kw),
        ContextualRecallMetric(**kw),
    ]


def eval_generation(name, rows, judge):
    from deepeval import evaluate
    from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig, ErrorConfig
    from deepeval.test_case import LLMTestCase

    test_cases = [LLMTestCase(input=r["question"], actual_output=r["actual_output"],
                              expected_output=r["expected_output"], retrieval_context=r["retrieval_context"],
                              name=f"{name}-q{r['id']}")
                  for r in rows]
    t = time.time()
    result = evaluate(
        test_cases=test_cases,
        metrics=build_metrics(judge),
        async_config=AsyncConfig(run_async=True, max_concurrent=2, throttle_value=0),
        display_config=DisplayConfig(print_results=False, show_indicator=True, verbose_mode=False,
                                     inspect_after_run=False),
        error_config=ErrorConfig(ignore_errors=True, skip_on_missing_params=True),
        cache_config=CacheConfig(write_cache=False, use_cache=False),
    )
    scores, per_case = {}, []
    for tr in result.test_results:
        case = {"name": tr.name, "input": tr.input, "scores": {}}
        for md in tr.metrics_data or []:
            key = md.name.replace(" [GEval]", "")
            scores.setdefault(key, {"scores": [], "passed": 0, "errors": 0})
            if md.error or md.score is None:
                scores[key]["errors"] += 1
                continue
            scores[key]["scores"].append(md.score)
            scores[key]["passed"] += int(bool(md.success))
            case["scores"][key] = md.score
        per_case.append(case)

    summary = {}
    for key, s in scores.items():
        n = len(s["scores"])
        summary[key] = {"mean": mean(s["scores"]) if n else float("nan"),
                        "pass_rate": s["passed"] / n if n else float("nan"),
                        "n": n, "errors": s["errors"]}
    print(f"  [judge] {name}: done in {time.time() - t:.0f}s")
    return summary, per_case


# --------------------------------------------------------------------------- #
# 4. Reporting
# --------------------------------------------------------------------------- #
def pct(x):
    return f"{x * 100:5.1f}%" if x == x else "  n/a"


def delta(a, b):
    if a != a or b != b:
        return ""
    d = (b - a) * 100
    rel = f" ({(b - a) / a * 100:+.0f}% rel)" if a > 0 else ""
    return f"{d:+.1f} pts{rel}"


def main():
    ap = argparse.ArgumentParser(description="Evaluate the PDF RAG pipeline locally with DeepEval + Ollama")
    ap.add_argument("--limit", type=int, default=None, help="evaluate only the first N golden questions")
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS), help="configs for retrieval eval")
    ap.add_argument("--llm-configs", nargs="*", default=DEFAULT_LLM_EVAL,
                    help="configs for DeepEval LLM-judge eval ('final' = best retrieval config)")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--judge", default=JUDGE_MODEL, help="Ollama model used as the DeepEval judge")
    ap.add_argument("--no-cache", action="store_true", help="regenerate answers even if cached")
    args = ap.parse_args()

    with open(DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)[: args.limit]

    hr("PDF RAG EVALUATION SUITE  (DeepEval + Ollama, fully local)")
    print(f"  PDF          : {os.path.relpath(PDF_PATH)}")
    print(f"  Golden set   : {len(dataset)} hand-labelled Q/A pairs with source pages")
    print(f"  Judge        : {args.judge} @ {JUDGE_BASE_URL}")
    print(f"  Generator URL: {OLLAMA_LLM_BASE_URL}    Embeddings URL: {OLLAMA_BASE_URL}")

    # ---- Retrieval ----
    hr("STAGE 1/2  Retrieval quality (deterministic, vs. golden source pages)")
    retrieval = {name: eval_retrieval(name, CONFIGS[name], dataset) for name in args.configs}

    best = max(retrieval, key=lambda n: (retrieval[n]["mrr"] + retrieval[n]["hit_rate"], retrieval[n]["precision"]))
    print(f"\n  -> best retrieval config: {best}  ({CONFIGS[best]['description']})")

    # ---- Generation ----
    generation = {}
    if not args.retrieval_only:
        from deepeval.models import OllamaModel

        judge = OllamaModel(model=args.judge, base_url=JUDGE_BASE_URL, temperature=0)
        hr("STAGE 2/2  Answer quality (DeepEval LLM-as-judge)")
        llm_cfgs = []
        for n in args.llm_configs:
            llm_cfgs.append(n)
        for name in llm_cfgs:
            rows = generate_answers(name, CONFIGS[name], dataset, use_cache=not args.no_cache)
            summary, per_case = eval_generation(name, rows, judge)
            generation[name] = {"summary": summary, "per_case": per_case}

    # ---- Save ----
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    report = {"timestamp": stamp, "n_questions": len(dataset), "generator": LLM_MODEL, "embedder": EMBEDDING_MODEL,
              "judge": args.judge, "configs": {n: CONFIGS[n] for n in args.configs}, "best_config": best,
              "retrieval": retrieval, "generation": generation}
    out_path = os.path.join(RESULTS_DIR, f"report_{stamp}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    # ---- Terminal summary ----
    hr("RESULTS SUMMARY")
    print(f"\n  Retrieval (n={len(dataset)})")
    print(f"  {'config':<18}{'Hit@k':>8}{'MRR':>8}{'P@k':>8}{'R@k':>8}   description")
    for n, r in retrieval.items():
        print(f"  {n:<18}{pct(r['hit_rate']):>8}{pct(r['mrr']):>8}{pct(r['precision']):>8}{pct(r['recall']):>8}"
              f"   {CONFIGS[n]['description']}")

    if generation:
        metric_names = list(next(iter(generation.values()))["summary"])
        print(f"\n  Generation - DeepEval mean score (pass rate @0.5), judge={args.judge}")
        print(f"  {'config':<18}" + "".join(f"{m[:20]:>22}" for m in metric_names))
        for n, g in generation.items():
            cells = []
            for m in metric_names:
                s = g["summary"].get(m, {"mean": float('nan'), "pass_rate": float('nan')})
                cells.append(f"{s['mean']:.3f} ({pct(s['pass_rate']).strip()})")
            print(f"  {n:<18}" + "".join(f"{c:>22}" for c in cells))

    base = args.configs[0]
    hr(f"HEADLINE NUMBERS  ({base}  ->  {best})")
    rb, rf = retrieval[base], retrieval[best]
    print(f"  Retrieval Hit@k        : {pct(rb['hit_rate'])} -> {pct(rf['hit_rate'])}   {delta(rb['hit_rate'], rf['hit_rate'])}")
    print(f"  Retrieval MRR          : {pct(rb['mrr'])} -> {pct(rf['mrr'])}   {delta(rb['mrr'], rf['mrr'])}")
    print(f"  Retrieval Precision@k  : {pct(rb['precision'])} -> {pct(rf['precision'])}   {delta(rb['precision'], rf['precision'])}")
    if base in generation and best in generation:
        gb, gf = generation[base]["summary"], generation[best]["summary"]
        for m in gb:
            a, b = gb[m]["mean"], gf.get(m, {}).get("mean", float("nan"))
            print(f"  {m:<23}: {pct(a)} -> {pct(b)}   {delta(a, b)}")
    print(f"\n  Full report saved to: {os.path.relpath(out_path)}")
    print("=" * 90)


if __name__ == "__main__":
    main()
