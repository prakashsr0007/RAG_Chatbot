"""Automated unit and integration tests for dataset cleaning, embeddings, vector stores, and grounding."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.chat_history import ChatHistoryStore
from src.data_loader import load_and_clean_dataset, prepare_documents
from src.embeddings import EmbeddingModel
from src.rag_pipeline import (
    LLMConfig,
    RAGPipeline,
    RAGResponse,
    REFUSAL_MESSAGE,
    SYSTEM_PROMPT,
)
from src.vector_store import RetrievedChunk, create_vector_store

ROOT_DIR = Path(__file__).resolve().parent.parent
FAQ_CSV = ROOT_DIR / "data" / "university_faq.csv"
COURSES_JSON = ROOT_DIR / "data" / "sample_courses.json"


def test_load_and_clean_csv_removes_missing_and_duplicates() -> None:
    df, stats = load_and_clean_dataset(FAQ_CSV)
    assert stats.raw_rows == 536
    assert stats.empty_rows_removed == 0
    assert stats.missing_required_removed == 3
    assert stats.duplicates_removed == 3
    assert stats.clean_rows == 530
    assert len(df) == 530
    assert df["question"].str.len().min() > 0
    assert df["answer"].str.len().min() > 0


def test_load_and_clean_json_dataset() -> None:
    df, stats = load_and_clean_dataset(COURSES_JSON)
    assert stats.clean_rows == 15
    docs = prepare_documents(df)
    assert len(docs) == 15
    assert any("AI-420" in doc.text for doc in docs)


def test_prepare_documents_preserves_metadata() -> None:
    df, _ = load_and_clean_dataset(FAQ_CSV)
    docs = prepare_documents(df)
    assert len(docs) == 530
    assert docs[0].doc_id == "FAQ-001"
    assert "Question:" in docs[0].text
    assert "Answer:" in docs[0].text
    assert docs[0].metadata["category"] == "Admissions"


@pytest.mark.parametrize("backend", ["FAISS", "ChromaDB"])
def test_vector_store_retrieval_accuracy(backend: str) -> None:
    df, _ = load_and_clean_dataset(FAQ_CSV)
    docs = prepare_documents(df)
    embedder = EmbeddingModel()
    vectors = embedder.encode_documents([d.text for d in docs])

    store = create_vector_store(backend)
    store.build(docs, vectors)

    q_vec = embedder.encode_query("What is the priority FAFSA deadline?")
    results = store.search(q_vec, top_k=3)
    assert len(results) == 3
    assert results[0].doc_id == "FAQ-009"
    assert results[0].score > 0.50

    out_vec = embedder.encode_query("Who won the 2022 FIFA World Cup?")
    out_results = store.search(out_vec, top_k=3)
    assert out_results[0].score < 0.25

    for domain_q, expected_cat in [
        ("How do I prevent SQL Injection attacks?", "Cybersecurity Education"),
        ("How do I build a capsule wardrobe?", "Fashion & Style"),
        ("How does the Pomodoro Technique improve focus?", "Personal Development"),
        ("What is your name?", "Personal & Conversational"),
    ]:
        res = store.search(embedder.encode_query(domain_q), top_k=1)
        assert res[0].metadata["category"] == expected_cat
        assert res[0].score > 0.45


def test_rag_pipeline_refuses_low_similarity_without_llm_call() -> None:
    df, _ = load_and_clean_dataset(FAQ_CSV)
    docs = prepare_documents(df)
    embedder = EmbeddingModel()
    vectors = embedder.encode_documents([d.text for d in docs])
    store = create_vector_store("FAISS")
    store.build(docs, vectors)

    pipeline = RAGPipeline(embedder=embedder, vector_store=store, top_k=4, similarity_threshold=0.28)
    resp = pipeline.query(
        "Who won the 2022 FIFA World Cup?",
        llm_config=LLMConfig(provider="Groq", model_name="llama-3.3-70b-versatile", api_key=""),
    )
    assert resp.refused is True
    assert resp.answer == REFUSAL_MESSAGE

    named_resp = pipeline.query(
        "Who won the 2022 FIFA World Cup?",
        llm_config=LLMConfig(provider="Groq", model_name="llama-3.3-70b-versatile", api_key=""),
        user_name="Alex",
    )
    assert named_resp.refused is True
    assert named_resp.answer == f"Alex, {REFUSAL_MESSAGE}"


def test_system_prompt_contains_required_grounding_rule() -> None:
    assert "Answer using only the retrieved context." in SYSTEM_PROMPT
    assert REFUSAL_MESSAGE in SYSTEM_PROMPT
    assert "Do not invent facts." in SYSTEM_PROMPT


def test_chat_history_store_save_load_list_delete(tmp_path: Path) -> None:
    store = ChatHistoryStore(history_dir=tmp_path)
    sid = store.new_session_id()

    chunk = RetrievedChunk(
        rank=1,
        doc_id="FAQ-008",
        text="Tuition is $18,400 per semester.",
        score=0.812,
        metadata={"category": "Tuition & Financial Aid"},
    )
    resp = RAGResponse(
        question="What is the tuition rate?",
        answer="Tuition is $18,400 per semester [Source 1].",
        retrieved_chunks=[chunk],
        top_score=0.812,
        refused=False,
        provider="Hugging Face (Local)",
        model_name="Qwen/Qwen2.5-0.5B-Instruct",
        latency_ms=1200.0,
    )
    messages = [
        {"role": "user", "content": "What is the tuition rate?"},
        {"role": "assistant", "content": resp.answer, "response": resp},
    ]

    store.save_conversation(sid, messages, dataset_label="Northbridge University FAQ")
    listed = store.list_conversations()
    assert len(listed) == 1
    assert listed[0]["session_id"] == sid
    assert listed[0]["message_count"] == 2

    loaded = store.load_conversation(sid)
    assert loaded is not None
    assert len(loaded["messages"]) == 2
    restored_resp = loaded["messages"][1]["response"]
    assert isinstance(restored_resp, RAGResponse)
    assert restored_resp.retrieved_chunks[0].doc_id == "FAQ-008"
    assert restored_resp.top_score == pytest.approx(0.812)

    assert store.delete_conversation(sid) is True
    assert store.list_conversations() == []
