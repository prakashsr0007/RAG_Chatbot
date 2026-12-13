"""Grounded RAG pipeline supporting Groq, Ollama, and Hugging Face LLMs."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from src.vector_store import BaseVectorStore, RetrievedChunk
from src.embeddings import EmbeddingModel

REFUSAL_MESSAGE = "I could not find this information in the provided dataset."

SYSTEM_PROMPT = (
    "You are a strict dataset question-answering assistant.\n"
    "Answer using only the retrieved context. If the context does not contain the answer, say: "
    '"I could not find this information in the provided dataset." Do not invent facts.\n\n'
    "Grounding rules:\n"
    "- Rely solely on the [Source N] passages below and cite supporting sources inline like [Source 1].\n"
    "- Do not invent or guess any person's name, office, number, or policy not explicitly written in the passages.\n"
    f"- If the retrieved context does not answer the user's question, reply with ONLY:\n{REFUSAL_MESSAGE}"
)

PROVIDER_MODELS: dict[str, list[str]] = {
    "Groq": [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
    ],
    "Ollama": [
        "llama3.2",
        "llama3.1",
        "qwen2.5:7b",
        "mistral",
    ],
    "Hugging Face (API)": [
        "meta-llama/Llama-3.2-3B-Instruct",
        "Qwen/Qwen2.5-7B-Instruct",
        "mistralai/Mistral-7B-Instruct-v0.3",
    ],
    "Hugging Face (Local)": [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "HuggingFaceTB/SmolLM2-360M-Instruct",
    ],
}

_LOCAL_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for the selected LLM provider and model."""

    provider: str = "Hugging Face (Local)"
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    api_key: str = ""
    ollama_host: str = "http://localhost:11434"
    temperature: float = 0.0
    max_tokens: int = 350


@dataclass(frozen=True)
class RAGResponse:
    """Complete output of a single RAG query, including grounding metadata."""

    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    top_score: float = 0.0
    refused: bool = False
    refusal_reason: str = ""
    prompt_sent: str = ""
    provider: str = ""
    model_name: str = ""
    latency_ms: float = 0.0


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source tags for citation."""
    blocks = []
    for chunk in chunks:
        blocks.append(
            f"[Source {chunk.rank} | ID: {chunk.doc_id} | Similarity: {chunk.score:.3f}]\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, context: str) -> str:
    """Construct the user prompt containing strictly retrieved context and the question."""
    return (
        f"Retrieved Context:\n{context}\n\n"
        f"User Question: {question}\n\n"
        "Answer (strictly from the retrieved context above, citing [Source N]):"
    )


def _call_groq(system_prompt: str, user_prompt: str, config: LLMConfig) -> str:
    from groq import Groq

    api_key = config.api_key.strip() or os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "Groq API key is missing. Enter it in the sidebar or set GROQ_API_KEY in .env."
        )
    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=config.model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
    content = completion.choices[0].message.content
    return (content or "").strip()


def _call_ollama(system_prompt: str, user_prompt: str, config: LLMConfig) -> str:
    import ollama

    host = config.ollama_host.strip() or os.getenv("OLLAMA_HOST", "http://localhost:11434")
    client = ollama.Client(host=host)
    response = client.chat(
        model=config.model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": config.temperature, "num_predict": config.max_tokens},
    )
    return str(response["message"]["content"]).strip()


def _call_hf_api(system_prompt: str, user_prompt: str, config: LLMConfig) -> str:
    from huggingface_hub import InferenceClient

    token = config.api_key.strip() or os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise ValueError(
            "Hugging Face token is missing. Enter it in the sidebar or set HF_TOKEN in .env."
        )
    client = InferenceClient(model=config.model_name, token=token)
    response = client.chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=max(config.temperature, 0.01) if config.temperature == 0 else config.temperature,
        max_tokens=config.max_tokens,
    )
    return str(response.choices[0].message.content).strip()


def _get_local_hf_model(model_name: str) -> tuple[Any, Any]:
    """Load and cache a local Hugging Face causal LM and tokenizer."""
    if model_name in _LOCAL_MODEL_CACHE:
        return _LOCAL_MODEL_CACHE[model_name]

    # Disable hf-xet transfer backend to prevent stalled 0-byte downloads on some Windows networks.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            local_files_only=True,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
    model.eval()
    _LOCAL_MODEL_CACHE[model_name] = (tokenizer, model)
    return tokenizer, model


def _call_hf_local(system_prompt: str, user_prompt: str, config: LLMConfig) -> str:
    import torch

    tokenizer, model = _get_local_hf_model(config.model_name)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        prompt_text = f"{system_prompt}\n\n{user_prompt}\n"

    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": config.max_tokens,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if config.temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = config.temperature
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)

    generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def generate_answer(system_prompt: str, user_prompt: str, config: LLMConfig) -> str:
    """Dispatch generation to the configured open/open-weight LLM provider."""
    provider = config.provider.strip()
    if provider == "Groq":
        return _call_groq(system_prompt, user_prompt, config)
    if provider == "Ollama":
        return _call_ollama(system_prompt, user_prompt, config)
    if provider == "Hugging Face (API)":
        return _call_hf_api(system_prompt, user_prompt, config)
    if provider == "Hugging Face (Local)":
        return _call_hf_local(system_prompt, user_prompt, config)
    raise ValueError(f"Unsupported LLM provider: {provider}")


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline with strict grounding."""

    def __init__(
        self,
        embedder: EmbeddingModel,
        vector_store: BaseVectorStore,
        top_k: int = 3,
        similarity_threshold: float = 0.38,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def query(
        self,
        question: str,
        llm_config: LLMConfig,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        user_name: str = "",
    ) -> RAGResponse:
        """Retrieve relevant records and generate a strictly grounded answer."""
        cleaned_q = question.strip()
        clean_name = " ".join(user_name.strip().split())
        if not cleaned_q:
            return RAGResponse(
                question=question,
                answer="Please enter a question.",
                refused=True,
                refusal_reason="Empty question",
                provider=llm_config.provider,
                model_name=llm_config.model_name,
            )

        def _with_user_name(text: str) -> str:
            if not clean_name:
                return text
            if text.lower().startswith(f"{clean_name.lower()},"):
                return text
            return f"{clean_name}, {text}"

        start_time = time.perf_counter()
        k = top_k if top_k is not None else self.top_k
        threshold = (
            similarity_threshold if similarity_threshold is not None else self.similarity_threshold
        )

        q_vec = self.embedder.encode_query(cleaned_q)
        chunks = self.vector_store.search(q_vec, top_k=k)
        top_score = chunks[0].score if chunks else 0.0

        context_str = format_context(chunks) if chunks else ""
        user_prompt = build_user_prompt(cleaned_q, context_str)

        # Guardrail 1: If no chunk clears the minimum semantic similarity threshold, refuse directly.
        if not chunks or top_score < threshold:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return RAGResponse(
                question=cleaned_q,
                answer=_with_user_name(REFUSAL_MESSAGE),
                retrieved_chunks=chunks,
                top_score=top_score,
                refused=True,
                refusal_reason=(
                    f"Top similarity score ({top_score:.3f}) is below threshold ({threshold:.2f})."
                ),
                prompt_sent=user_prompt,
                provider=llm_config.provider,
                model_name=llm_config.model_name,
                latency_ms=elapsed_ms,
            )

        # Guardrail 2: Send ONLY retrieved context + question to the LLM with strict refusal prompt.
        raw_answer = generate_answer(SYSTEM_PROMPT, user_prompt, llm_config)
        if not raw_answer:
            raw_answer = REFUSAL_MESSAGE

        is_refusal = (
            "could not find this information in the provided dataset" in raw_answer.lower()
            or "not available in the provided dataset" in raw_answer.lower()
        )
        final_answer = REFUSAL_MESSAGE if is_refusal else raw_answer
        final_answer = _with_user_name(final_answer)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return RAGResponse(
            question=cleaned_q,
            answer=final_answer,
            retrieved_chunks=chunks,
            top_score=top_score,
            refused=is_refusal,
            refusal_reason="LLM determined context does not contain the answer." if is_refusal else "",
            prompt_sent=user_prompt,
            provider=llm_config.provider,
            model_name=llm_config.model_name,
            latency_ms=elapsed_ms,
        )
