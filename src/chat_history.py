"""Persistent storage for past RAG chatbot conversations."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from src.rag_pipeline import RAGResponse
from src.vector_store import RetrievedChunk

DEFAULT_HISTORY_DIR = Path(__file__).resolve().parent.parent / "chat_history"


def _serialize_response(resp: RAGResponse | None) -> dict[str, Any] | None:
    """Convert a RAGResponse (including RetrievedChunks) into JSON-serializable dict."""
    if resp is None:
        return None
    data = asdict(resp)
    return data


def _deserialize_response(data: dict[str, Any] | None) -> RAGResponse | None:
    """Reconstruct a RAGResponse from stored JSON metadata."""
    if not data:
        return None
    chunks = [
        RetrievedChunk(
            rank=int(c["rank"]),
            doc_id=str(c["doc_id"]),
            text=str(c["text"]),
            score=float(c["score"]),
            metadata=dict(c.get("metadata") or {}),
        )
        for c in data.get("retrieved_chunks", [])
    ]
    return RAGResponse(
        question=str(data.get("question", "")),
        answer=str(data.get("answer", "")),
        retrieved_chunks=chunks,
        top_score=float(data.get("top_score", 0.0)),
        refused=bool(data.get("refused", False)),
        refusal_reason=str(data.get("refusal_reason", "")),
        prompt_sent=str(data.get("prompt_sent", "")),
        provider=str(data.get("provider", "")),
        model_name=str(data.get("model_name", "")),
        latency_ms=float(data.get("latency_ms", 0.0)),
    )


def _derive_title(messages: list[dict[str, Any]]) -> str:
    """Generate a concise conversation title from the first user message."""
    for msg in messages:
        if msg.get("role") == "user" and str(msg.get("content", "")).strip():
            text = " ".join(str(msg["content"]).split())
            return text if len(text) <= 45 else f"{text[:42]}..."
    return "New Conversation"


class ChatHistoryStore:
    """Manages saving, listing, loading, and deleting chat conversations as JSON files."""

    def __init__(self, history_dir: Path | str = DEFAULT_HISTORY_DIR) -> None:
        self.history_dir = Path(history_dir)
        self.history_dir.mkdir(parents=True, exist_ok=True)

    def _session_path(self, session_id: str) -> Path:
        safe_id = "".join(ch for ch in session_id if ch.isalnum() or ch in {"-", "_"})
        if not safe_id:
            raise ValueError("Invalid session_id.")
        return self.history_dir / f"{safe_id}.json"

    def new_session_id(self) -> str:
        """Create a unique sortable session identifier."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"chat_{stamp}_{uuid.uuid4().hex[:6]}"

    def save_conversation(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        dataset_label: str = "",
    ) -> Path:
        """Persist a conversation session to disk."""
        path = self._session_path(session_id)
        now_iso = datetime.now().isoformat(timespec="seconds")

        created_at = now_iso
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                created_at = existing.get("created_at", now_iso)
            except Exception:
                pass

        serialized_msgs: list[dict[str, Any]] = []
        for msg in messages:
            serialized_msgs.append(
                {
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", ""),
                    "error": bool(msg.get("error", False)),
                    "response": _serialize_response(msg.get("response")),
                }
            )

        payload = {
            "session_id": session_id,
            "title": _derive_title(messages),
            "created_at": created_at,
            "updated_at": now_iso,
            "dataset_label": dataset_label,
            "message_count": len(serialized_msgs),
            "messages": serialized_msgs,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def load_conversation(self, session_id: str) -> dict[str, Any] | None:
        """Load a saved conversation session and deserialize its RAG responses."""
        path = self._session_path(session_id)
        if not path.exists():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        messages: list[dict[str, Any]] = []
        for msg in raw.get("messages", []):
            item: dict[str, Any] = {
                "role": msg.get("role", "user"),
                "content": msg.get("content", ""),
            }
            if msg.get("error"):
                item["error"] = True
            resp = _deserialize_response(msg.get("response"))
            if resp is not None:
                item["response"] = resp
            messages.append(item)
        raw["messages"] = messages
        return raw

    def list_conversations(self) -> list[dict[str, Any]]:
        """List saved conversations sorted newest-first by updated_at."""
        sessions: list[dict[str, Any]] = []
        for file_path in self.history_dir.glob("*.json"):
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                sessions.append(
                    {
                        "session_id": data["session_id"],
                        "title": data.get("title", "Untitled"),
                        "created_at": data.get("created_at", ""),
                        "updated_at": data.get("updated_at", ""),
                        "dataset_label": data.get("dataset_label", ""),
                        "message_count": int(data.get("message_count", len(data.get("messages", [])))),
                    }
                )
            except Exception:
                continue
        sessions.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
        return sessions

    def delete_conversation(self, session_id: str) -> bool:
        """Delete a stored conversation file if it exists."""
        path = self._session_path(session_id)
        if path.exists():
            path.unlink()
            return True
        return False
