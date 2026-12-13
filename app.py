"""Streamlit UI for the Grounded RAG Dataset Chatbot."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.chat_history import ChatHistoryStore
from src.data_loader import DatasetStats, DocumentRecord, load_and_clean_dataset, prepare_documents
from src.embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingModel
from src.evaluator import UNIVERSITY_FAQ_TEST_CASES, run_evaluation_suite
from src.rag_pipeline import (
    PROVIDER_MODELS,
    LLMConfig,
    RAGPipeline,
    RAGResponse,
    REFUSAL_MESSAGE,
)
from src.vector_store import create_vector_store

load_dotenv()

APP_DIR = Path(__file__).resolve().parent
DEFAULT_FAQ_PATH = APP_DIR / "data" / "university_faq.csv"
SAMPLE_JSON_PATH = APP_DIR / "data" / "sample_courses.json"
EVAL_JSON_PATH = APP_DIR / "evaluation_results.json"

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading Sentence Transformer embedding model...")
def get_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> EmbeddingModel:
    """Cache the embedding model across Streamlit reruns."""
    return EmbeddingModel(model_name=model_name)


@st.cache_data(show_spinner=False)
def load_builtin_dataset(path_str: str) -> tuple[pd.DataFrame, DatasetStats]:
    """Load and clean a built-in dataset from disk."""
    return load_and_clean_dataset(Path(path_str))


def build_rag_index(
    df: pd.DataFrame,
    backend: str,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> tuple[list[DocumentRecord], Any]:
    """Prepare document chunks, encode embeddings, and populate the chosen vector store."""
    embedder = get_embedding_model(embedding_model_name)
    documents = prepare_documents(df)
    embeddings = embedder.encode_documents([doc.text for doc in documents])
    store = create_vector_store(backend)
    store.build(documents, embeddings)
    return documents, store


def _get_dataset_signature(source_mode: str, uploaded_file: Any) -> str:
    if source_mode == "Built-in University FAQ (CSV)":
        return f"builtin_faq::{DEFAULT_FAQ_PATH}"
    if source_mode == "Built-in Sample Courses (JSON)":
        return f"builtin_json::{SAMPLE_JSON_PATH}"
    if uploaded_file is not None:
        return f"upload::{uploaded_file.name}::{uploaded_file.size}"
    return "none"


def _render_retrieved_chunks(response: RAGResponse) -> None:
    """Render retrieved source rows, cosine similarity scores, and prompt details."""
    if not response.retrieved_chunks:
        st.caption("No chunks retrieved.")
        return

    with st.expander(
        f"Retrieved Sources ({len(response.retrieved_chunks)}) — Top Similarity: {response.top_score:.3f}",
        expanded=False,
    ):
        for chunk in response.retrieved_chunks:
            st.markdown(
                f"**[Source {chunk.rank}] `{chunk.doc_id}`** · Cosine Similarity: `{chunk.score:.4f}`"
            )
            st.progress(min(max(float(chunk.score), 0.0), 1.0))
            display_meta = {
                k: v for k, v in chunk.metadata.items() if not str(k).startswith("_")
            }
            if display_meta:
                st.caption(
                    " | ".join(f"**{k}**: {v}" for k, v in display_meta.items() if str(v).strip())
                )
            st.code(chunk.text, language="text")

    if response.prompt_sent:
        with st.expander("Inspect Grounded Prompt Sent to LLM", expanded=False):
            st.code(response.prompt_sent, language="text")


def _extract_user_name(text: str) -> str | None:
    """Detect a user's name if they introduce themselves (e.g. 'My name is Alex')."""
    match = re.search(
        r"\b(?:my name is|i am|i'm|call me)\s+([A-Z][a-zA-Z'-]{1,24})\b",
        text.strip(),
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    candidate = match.group(1).strip()
    if candidate.lower() in {"studying", "asking", "looking", "trying", "here", "good", "fine", "great"}:
        return None
    return candidate.capitalize()


def _process_question(
    question: str,
    pipeline: RAGPipeline,
    llm_config: LLMConfig,
    history_store: ChatHistoryStore,
    dataset_label: str,
) -> None:
    """Append user question, run RAG pipeline, and persist the conversation."""
    detected_name = _extract_user_name(question)
    effective_name = detected_name or st.session_state.get("user_name", "")
    if detected_name:
        st.session_state.pending_user_name = detected_name

    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner(f"Retrieving context & generating answer via {llm_config.provider}..."):
        try:
            response = pipeline.query(
                question,
                llm_config=llm_config,
                user_name=effective_name,
            )
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response.answer,
                    "response": response,
                }
            )
        except Exception as exc:
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": f"Error generating answer: {exc}",
                    "error": True,
                }
            )
    history_store.save_conversation(
        st.session_state.current_session_id,
        st.session_state.messages,
        dataset_label=dataset_label,
    )


def main() -> None:
    history_store = ChatHistoryStore()

    if "current_session_id" not in st.session_state:
        st.session_state.current_session_id = history_store.new_session_id()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "user_name" not in st.session_state:
        st.session_state.user_name = ""
    if "pending_user_name" in st.session_state:
        st.session_state.user_name = st.session_state.pop("pending_user_name")

    with st.sidebar:
        st.header("RAG Configuration")
        st.text_input(
            "Your Name (optional)",
            key="user_name",
            placeholder="e.g. Alex",
            help="When provided, the chatbot addresses you by name at the start of every answer.",
        )

        # 1. Dataset Selection
        st.subheader("1. Dataset Source")
        source_mode = st.radio(
            "Select dataset",
            options=[
                "Built-in University FAQ (CSV)",
                "Built-in Sample Courses (JSON)",
                "Upload Custom CSV / JSON",
            ],
            index=0,
        )
        uploaded_file = None
        if source_mode == "Upload Custom CSV / JSON":
            uploaded_file = st.file_uploader(
                "Upload a .csv or .json dataset",
                type=["csv", "json"],
            )

        # 2. Retrieval & Vector Store
        st.subheader("2. Retrieval & Vector DB")
        vector_backend = st.selectbox(
            "Vector Store Backend",
            options=["FAISS", "ChromaDB"],
            index=0,
        )
        top_k = st.slider("Top-K Retrieved Records", min_value=1, max_value=8, value=3)
        similarity_threshold = st.slider(
            "Minimum Similarity Threshold",
            min_value=0.0,
            max_value=0.70,
            value=0.38,
            step=0.02,
            help="Queries below this cosine similarity score are refused immediately without calling the LLM.",
        )
        st.caption(f"Embedding Model: `{DEFAULT_EMBEDDING_MODEL}`")

        # 3. LLM Selection
        st.subheader("3. LLM Provider")
        default_provider_idx = 1 if os.getenv("GROQ_API_KEY") else 0
        provider = st.selectbox(
            "Provider",
            options=["Hugging Face (Local)", "Groq", "Ollama", "Hugging Face (API)"],
            index=default_provider_idx,
        )
        model_choices = PROVIDER_MODELS[provider]
        selected_model = st.selectbox("Model", options=model_choices + ["Custom..."], index=0)
        if selected_model == "Custom...":
            model_name = st.text_input("Custom Model Name", value=model_choices[0])
        else:
            model_name = selected_model

        api_key = ""
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        if provider == "Groq":
            has_env = bool(os.getenv("GROQ_API_KEY"))
            api_key = st.text_input(
                "Groq API Key" + (" (loaded from .env)" if has_env else ""),
                type="password",
                placeholder="gsk_...",
            )
        elif provider == "Hugging Face (API)":
            has_env = bool(os.getenv("HF_TOKEN"))
            api_key = st.text_input(
                "Hugging Face Token" + (" (loaded from .env)" if has_env else ""),
                type="password",
                placeholder="hf_...",
            )
        elif provider == "Ollama":
            ollama_host = st.text_input("Ollama Host URL", value=ollama_host)
        else:
            st.caption("Runs an open-weight Hugging Face model locally via `transformers`.")

        temperature = st.slider("Temperature", min_value=0.0, max_value=0.5, value=0.0, step=0.05)

        # 4. Saved Chat History
        st.subheader("4. Chat History")
        if st.button("New Chat", width="stretch", type="primary"):
            st.session_state.current_session_id = history_store.new_session_id()
            st.session_state.messages = []
            st.rerun()

        saved_sessions = history_store.list_conversations()
        if saved_sessions:
            session_options = ["(Current New Chat)"] + [s["session_id"] for s in saved_sessions]
            session_labels = {"(Current New Chat)": "Current active chat"}
            for s in saved_sessions:
                stamp = s["updated_at"][5:16].replace("T", " ") if s["updated_at"] else ""
                session_labels[s["session_id"]] = (
                    f"{s['title']} ({s['message_count']} msgs · {stamp})"
                )

            current_idx = (
                session_options.index(st.session_state.current_session_id)
                if st.session_state.current_session_id in session_options
                else 0
            )
            chosen_id = st.selectbox(
                "Past Conversations",
                options=session_options,
                index=current_idx,
                format_func=lambda sid: session_labels.get(sid, sid),
            )
            if chosen_id != "(Current New Chat)" and chosen_id != st.session_state.current_session_id:
                loaded = history_store.load_conversation(chosen_id)
                if loaded is not None:
                    st.session_state.current_session_id = chosen_id
                    st.session_state.messages = loaded["messages"]
                    st.rerun()

            if st.session_state.current_session_id in session_options:
                if st.button("Delete Selected Chat", width="stretch"):
                    history_store.delete_conversation(st.session_state.current_session_id)
                    st.session_state.current_session_id = history_store.new_session_id()
                    st.session_state.messages = []
                    st.rerun()
        else:
            st.caption("No saved conversations yet. Ask a question to save automatically.")

    # Load Dataset
    dataset_sig = _get_dataset_signature(source_mode, uploaded_file)
    if dataset_sig == "none":
        st.info("Please upload a CSV or JSON file from the sidebar to initialize the RAG index.")
        return

    try:
        if source_mode == "Built-in University FAQ (CSV)":
            df_clean, stats = load_builtin_dataset(str(DEFAULT_FAQ_PATH))
            dataset_label = "Northbridge University FAQ (university_faq.csv)"
        elif source_mode == "Built-in Sample Courses (JSON)":
            df_clean, stats = load_builtin_dataset(str(SAMPLE_JSON_PATH))
            dataset_label = "Sample University Courses (sample_courses.json)"
        else:
            df_clean, stats = load_and_clean_dataset(uploaded_file, filename=uploaded_file.name)
            dataset_label = f"Uploaded: {uploaded_file.name}"
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        return

    # Page Header (render immediately before building/loading embeddings)
    st.title("🎓 RAG Chatbot")
    st.caption(
        f"Active dataset: **{dataset_label}** ({stats.clean_rows} clean records · Vector DB: **{vector_backend}**) · "
        "Answers strictly from the retrieved dataset and refuses unsupported questions."
    )

    # Rebuild Vector Index when dataset or backend changes
    index_key = f"{dataset_sig}::{vector_backend}::{DEFAULT_EMBEDDING_MODEL}"
    if st.session_state.get("index_key") != index_key:
        with st.spinner(f"Embedding {stats.clean_rows} records and building {vector_backend} index..."):
            documents, vector_store = build_rag_index(df_clean, vector_backend)
            st.session_state.index_key = index_key
            st.session_state.documents = documents
            st.session_state.vector_store = vector_store
    else:
        documents = st.session_state.documents
        vector_store = st.session_state.vector_store

    embedder = get_embedding_model(DEFAULT_EMBEDDING_MODEL)
    pipeline = RAGPipeline(
        embedder=embedder,
        vector_store=vector_store,
        top_k=top_k,
        similarity_threshold=similarity_threshold,
    )
    llm_config = LLMConfig(
        provider=provider,
        model_name=model_name,
        api_key=api_key,
        ollama_host=ollama_host,
        temperature=temperature,
    )

    tab_chat, tab_data, tab_eval = st.tabs(
        ["💬 Chat Assistant", "📊 Dataset Explorer", "🧪 Evaluation & Grounding"]
    )

    with tab_chat:
        if source_mode == "Built-in University FAQ (CSV)":
            st.markdown("**Try sample questions:**")
            faq_samples_row1 = [
                ("University: Tuition", "What is the standard undergraduate tuition rate?"),
                ("Personal Dev: Pomodoro", "What is the Pomodoro Technique and how does it improve focus?"),
                ("Fashion: Capsule", "What is a capsule wardrobe and how many pieces does it usually include?"),
                ("Cybersecurity: CIA Triad", "What is the CIA Triad in cybersecurity?"),
            ]
            faq_samples_row2 = [
                ("Cybersecurity: SQLi", "What is SQL Injection (SQLi) and how is it prevented?"),
                ("Fashion: Blazer Fit", "How should a well-fitted tailored blazer fit at the shoulders?"),
                ("Personal Dev: SMART Goals", "How do I set effective SMART goals for personal growth?"),
                ("Out-of-Dataset", "Who won the 2022 FIFA World Cup?"),
            ]
            for row_samples in (faq_samples_row1, faq_samples_row2):
                cols = st.columns(4)
                for col, (label, q_text) in zip(cols, row_samples):
                    if col.button(label, width="stretch"):
                        st.session_state.pending_question = q_text
        elif source_mode == "Built-in Sample Courses (JSON)":
            st.markdown("**Try sample course questions:**")
            course_samples = [
                ("AI-420 Instructor", "Who teaches AI-420 and what are its prerequisites?"),
                ("CS-310 Topics", "What topics are covered in Database Management Systems?"),
                ("BIO-112 Credits", "How many credits is Cell Biology and Genetics and when is the lab?"),
                ("Out-of-Dataset", "What textbook is required for Physics 501?"),
            ]
            cols = st.columns(4)
            for col, (label, q_text) in zip(cols, course_samples):
                if col.button(label, width="stretch"):
                    st.session_state.pending_question = q_text

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                resp: RAGResponse | None = msg.get("response")
                if resp is not None:
                    badge = (
                        "🛑 **Refused (Not in Dataset)**"
                        if resp.refused
                        else "✅ **Grounded Answer**"
                    )
                    st.caption(
                        f"{badge} · Top Score: `{resp.top_score:.3f}` · "
                        f"Model: `{resp.provider} / {resp.model_name}` · "
                        f"Latency: `{resp.latency_ms:.0f} ms`"
                    )
                    if resp.refusal_reason:
                        st.caption(f"Refusal trigger: {resp.refusal_reason}")
                    _render_retrieved_chunks(resp)

        user_input = st.chat_input("Ask a question strictly based on the dataset...")
        active_question = st.session_state.pending_question or user_input
        if active_question:
            st.session_state.pending_question = None
            _process_question(active_question, pipeline, llm_config, history_store, dataset_label)
            st.rerun()

    with tab_data:
        st.subheader("Dataset Cleaning & Chunking Summary")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Raw Rows", stats.raw_rows)
        c2.metric("Empty Rows Dropped", stats.empty_rows_removed)
        c3.metric("Missing Fields Dropped", stats.missing_required_removed)
        c4.metric("Duplicates Dropped", stats.duplicates_removed)
        c5.metric("Clean Indexed Chunks", len(documents))

        if "category" in df_clean.columns:
            st.subheader("Records by Category")
            cat_counts = df_clean["category"].value_counts()
            st.bar_chart(cat_counts, alt="Number of cleaned FAQ records per university category")

        search_filter = st.text_input("Filter records", placeholder="Type a keyword to filter rows...")
        if search_filter.strip():
            mask = df_clean.apply(
                lambda row: row.astype(str).str.contains(search_filter, case=False, na=False).any(),
                axis=1,
            )
            st.dataframe(
                df_clean[mask],
                width="stretch",
                hide_index=True,
                alt="Filtered dataset records matching the search query",
            )
        else:
            st.dataframe(
                df_clean,
                width="stretch",
                hide_index=True,
                alt="Cleaned dataset records indexed for semantic retrieval",
            )

    with tab_eval:
        st.subheader("Retrieval & Grounding Evaluation Suite")
        st.markdown(
            f"Evaluates **{len(UNIVERSITY_FAQ_TEST_CASES)} benchmark questions** "
            "(Factual, Paraphrased, and Out-of-Dataset) against the active vector store and LLM."
        )

        run_disabled = source_mode != "Built-in University FAQ (CSV)"
        if run_disabled:
            st.info(
                "Switch Dataset Source to 'Built-in University FAQ (CSV)' to run the University FAQ benchmark."
            )

        if st.button("Run Live Evaluation Suite", disabled=run_disabled, type="primary"):
            with st.spinner(f"Running {len(UNIVERSITY_FAQ_TEST_CASES)}-question evaluation suite..."):
                rows, summary = run_evaluation_suite(pipeline, llm_config)
                st.session_state.eval_rows = rows
                st.session_state.eval_summary = summary

        eval_rows = st.session_state.get("eval_rows")
        eval_summary = st.session_state.get("eval_summary")

        if eval_rows is None and EVAL_JSON_PATH.exists():
            saved = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8"))
            eval_rows = saved.get("results")
            eval_summary = saved.get("summary")
            st.caption(
                f"Showing saved benchmark results from `{EVAL_JSON_PATH.name}` "
                f"(Provider: `{saved.get('provider', 'N/A')}`, Model: `{saved.get('model_name', 'N/A')}`, "
                f"Vector DB: `{saved.get('vector_backend', 'N/A')}`)."
            )

        if eval_rows and eval_summary:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Retrieval Accuracy", f"{eval_summary['retrieval_accuracy'] * 100:.1f}%")
            m2.metric("Out-of-Dataset Refusal", f"{eval_summary['out_of_dataset_refusal_rate'] * 100:.1f}%")
            m3.metric("Overall Groundedness", f"{eval_summary['overall_grounded_accuracy'] * 100:.1f}%")
            m4.metric(
                "Mean Score (In vs Out)",
                f"{eval_summary['mean_top_score_in_dataset']:.2f} vs {eval_summary['mean_top_score_out_of_dataset']:.2f}",
            )
            st.dataframe(
                pd.DataFrame(eval_rows),
                width="stretch",
                hide_index=True,
                alt="Question-by-question RAG retrieval and grounding evaluation results",
            )
        else:
            st.caption(
                f"Refusal standard phrase enforced: `{REFUSAL_MESSAGE}`"
            )


if __name__ == "__main__":
    main()
