"""CLI script to run the 12-question RAG evaluation suite and write TEST_REPORT.md."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from src.data_loader import load_and_clean_dataset, prepare_documents
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingModel
from src.evaluator import run_evaluation_suite
from src.rag_pipeline import LLMConfig, RAGPipeline
from src.vector_store import create_vector_store

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "university_faq.csv"
REPORT_PATH = ROOT_DIR / "TEST_REPORT.md"
EVAL_JSON_PATH = ROOT_DIR / "evaluation_results.json"


def write_test_report(
    rows: list[dict],
    summary: dict,
    stats: object,
    provider: str,
    model_name: str,
    vector_backend: str,
) -> None:
    """Format and write the markdown evaluation report."""
    lines = [
        "# RAG Chatbot Test & Grounding Report",
        "",
        f"- **Generated At:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Dataset:** `data/university_faq.csv` ({stats.raw_rows} raw rows -> {stats.clean_rows} clean rows; {stats.missing_required_removed} missing and {stats.duplicates_removed} duplicates removed)",
        f"- **Embedding Model:** `{DEFAULT_EMBEDDING_MODEL}`",
        f"- **Vector Store:** `{vector_backend}`",
        f"- **LLM Provider / Model:** `{provider}` / `{model_name}`",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Total Test Questions | {summary['total_questions']} ({summary['in_dataset_count']} in-dataset, {summary['out_of_dataset_count']} out-of-dataset) |",
        f"| Top-K Retrieval Accuracy (In-Dataset) | {summary['retrieval_accuracy'] * 100:.1f}% |",
        f"| Out-of-Dataset Refusal Rate | {summary['out_of_dataset_refusal_rate'] * 100:.1f}% |",
        f"| Overall Correctly Grounded Rate | {summary['overall_grounded_accuracy'] * 100:.1f}% |",
        f"| Mean Top-1 Similarity (In-Dataset) | {summary['mean_top_score_in_dataset']:.3f} |",
        f"| Mean Top-1 Similarity (Out-of-Dataset) | {summary['mean_top_score_out_of_dataset']:.3f} |",
        "",
        "## Question-by-Question Results",
        "",
        "| ID | Type | Question | Expected Answer | Actual Answer | Retrieved IDs | Top Score | Correctly Grounded |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |",
    ]

    for row in rows:
        q = row["Question"].replace("|", "\\|").replace("\n", " ")
        exp = row["Expected"].replace("|", "\\|").replace("\n", " ")
        act = row["Actual Answer"].replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {row['ID']} | {row['Type']} | {q} | {exp} | {act} | "
            f"{row['Retrieved IDs']} | {row['Top Score']:.3f} | {row['Correctly Grounded']} |"
        )

    lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation benchmark.")
    parser.add_argument(
        "--provider",
        default="Groq" if os.getenv("GROQ_API_KEY") else "Hugging Face (Local)",
        choices=["Hugging Face (Local)", "Groq", "Ollama", "Hugging Face (API)"],
    )
    parser.add_argument("--model", default=None, help="LLM model name override.")
    parser.add_argument("--backend", default="FAISS", choices=["FAISS", "ChromaDB"])
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.38)
    args = parser.parse_args()

    default_models = {
        "Hugging Face (Local)": "Qwen/Qwen2.5-0.5B-Instruct",
        "Groq": "llama-3.3-70b-versatile",
        "Ollama": "llama3.2",
        "Hugging Face (API)": "meta-llama/Llama-3.2-3B-Instruct",
    }
    model_name = args.model or default_models[args.provider]

    df, stats = load_and_clean_dataset(DATA_PATH)
    docs = prepare_documents(df)
    embedder = EmbeddingModel(DEFAULT_EMBEDDING_MODEL)
    embeddings = embedder.encode_documents([d.text for d in docs])

    store = create_vector_store(args.backend)
    store.build(docs, embeddings)

    pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=store,
        top_k=args.top_k,
        similarity_threshold=args.threshold,
    )
    llm_config = LLMConfig(provider=args.provider, model_name=model_name, temperature=0.0)

    print(f"Running evaluation with {args.provider} ({model_name}) + {args.backend}...")
    rows, summary = run_evaluation_suite(pipeline, llm_config)

    payload = {
        "provider": args.provider,
        "model_name": model_name,
        "vector_backend": args.backend,
        "summary": summary,
        "results": rows,
    }
    EVAL_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_test_report(rows, summary, stats, args.provider, model_name, args.backend)

    print("Evaluation complete!")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
