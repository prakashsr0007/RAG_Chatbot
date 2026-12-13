"""Dataset loading, cleaning, and document chunk preparation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import pandas as pd

_MISSING_MARKERS = {"", "nan", "none", "null", "n/a", "na"}


@dataclass(frozen=True)
class DatasetStats:
    """Summary of raw and cleaned dataset rows."""

    raw_rows: int
    empty_rows_removed: int
    missing_required_removed: int
    duplicates_removed: int
    clean_rows: int
    columns: list[str]


@dataclass(frozen=True)
class DocumentRecord:
    """Single searchable text chunk paired with source row metadata."""

    doc_id: str
    text: str
    metadata: dict[str, Any]


def _normalize_cell(value: Any) -> Any:
    """Convert blank or sentinel strings to pd.NA while trimming whitespace."""
    if pd.isna(value):
        return pd.NA
    if isinstance(value, str):
        stripped = re.sub(r"\s+", " ", value).strip()
        if stripped.lower() in _MISSING_MARKERS:
            return pd.NA
        return stripped
    return value


def _read_json_to_dataframe(source: str | Path | IO[bytes] | IO[str]) -> pd.DataFrame:
    """Load JSON (array of objects, wrapped list, or JSONL) into a DataFrame."""
    if isinstance(source, (str, Path)):
        raw_text = Path(source).read_text(encoding="utf-8")
    else:
        raw_bytes = source.read()
        raw_text = raw_bytes.decode("utf-8") if isinstance(raw_bytes, bytes) else raw_bytes
        if hasattr(source, "seek"):
            source.seek(0)

    parsed = json.loads(raw_text)
    if isinstance(parsed, list):
        return pd.DataFrame(parsed)
    if isinstance(parsed, dict):
        for key in ("records", "data", "items", "faqs", "rows"):
            if isinstance(parsed.get(key), list):
                return pd.DataFrame(parsed[key])
        # Single-level dict of lists or single record
        if all(isinstance(v, list) for v in parsed.values()):
            return pd.DataFrame(parsed)
        return pd.DataFrame([parsed])
    raise ValueError("JSON dataset must contain a list of records or a dictionary.")


def load_and_clean_dataset(
    source: str | Path | IO[bytes] | IO[str],
    filename: str | None = None,
) -> tuple[pd.DataFrame, DatasetStats]:
    """Read a CSV or JSON dataset and remove missing and duplicate records.

    Args:
        source: File path or uploaded file-like stream.
        filename: Optional original filename when ``source`` is a stream.

    Returns:
        Tuple of (cleaned DataFrame, DatasetStats).
    """
    resolved_name = filename or (str(source) if isinstance(source, (str, Path)) else "")
    suffix = Path(resolved_name).suffix.lower()

    if suffix == ".json":
        df = _read_json_to_dataframe(source)
    elif suffix == ".csv" or not suffix:
        df = pd.read_csv(source)
    else:
        raise ValueError(f"Unsupported file format '{suffix}'. Please provide a .csv or .json file.")

    raw_rows = len(df)
    if raw_rows == 0:
        raise ValueError("The provided dataset is empty.")

    # Normalize column names and cell values
    df.columns = [str(col).strip() for col in df.columns]
    for col in df.columns:
        df[col] = df[col].map(_normalize_cell)

    # 1. Drop completely blank rows
    df_non_empty = df.dropna(how="all").copy()
    empty_rows_removed = raw_rows - len(df_non_empty)

    # 2. Drop rows missing essential textual fields
    lower_cols = {c.lower(): c for c in df_non_empty.columns}
    if "question" in lower_cols and "answer" in lower_cols:
        q_col, a_col = lower_cols["question"], lower_cols["answer"]
        valid_mask = df_non_empty[q_col].notna() & df_non_empty[a_col].notna()
    else:
        min_non_null = min(2, len(df_non_empty.columns))
        valid_mask = df_non_empty.notna().sum(axis=1) >= min_non_null

    df_valid = df_non_empty[valid_mask].copy()
    missing_required_removed = len(df_non_empty) - len(df_valid)

    # 3. Drop duplicate records (case-insensitive on Q&A when present, else full row)
    before_dedup = len(df_valid)
    if "question" in lower_cols and "answer" in lower_cols:
        q_col, a_col = lower_cols["question"], lower_cols["answer"]
        dedup_keys = pd.DataFrame(
            {
                "_q": df_valid[q_col].astype(str).str.lower().str.strip(),
                "_a": df_valid[a_col].astype(str).str.lower().str.strip(),
            },
            index=df_valid.index,
        )
        df_clean = df_valid.loc[~dedup_keys.duplicated(keep="first")].copy()
    else:
        df_clean = df_valid.drop_duplicates(keep="first").copy()

    duplicates_removed = before_dedup - len(df_clean)
    df_clean = df_clean.fillna("").reset_index(drop=True)

    if df_clean.empty:
        raise ValueError("No valid records remained after cleaning missing and duplicate rows.")

    stats = DatasetStats(
        raw_rows=raw_rows,
        empty_rows_removed=empty_rows_removed,
        missing_required_removed=missing_required_removed,
        duplicates_removed=duplicates_removed,
        clean_rows=len(df_clean),
        columns=list(df_clean.columns),
    )
    return df_clean, stats


def _split_long_text(text: str, max_chars: int = 1200, overlap: int = 150) -> list[str]:
    """Split unusually long records into overlapping character chunks at word boundaries."""
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            split_at = text.rfind(" ", start + max_chars // 2, end)
            if split_at != -1:
                end = split_at
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def prepare_documents(df: pd.DataFrame, max_chars: int = 1200) -> list[DocumentRecord]:
    """Convert each cleaned DataFrame row into one or more searchable DocumentRecords."""
    documents: list[DocumentRecord] = []
    lower_cols = {c.lower(): c for c in df.columns}
    has_qa = "question" in lower_cols and "answer" in lower_cols

    for idx, row in df.iterrows():
        row_dict = {col: str(row[col]).strip() for col in df.columns if str(row[col]).strip()}
        base_id = (
            row_dict.get(lower_cols.get("id", ""), "")
            or row_dict.get(lower_cols.get("course_code", ""), "")
            or f"ROW-{idx + 1:03d}"
        )

        if has_qa:
            q_val = row_dict.get(lower_cols["question"], "")
            a_val = row_dict.get(lower_cols["answer"], "")
            meta_parts = [
                f"{col}: {val}"
                for col, val in row_dict.items()
                if col not in {lower_cols["question"], lower_cols["answer"]}
            ]
            header = f"[{' | '.join(meta_parts)}]\n" if meta_parts else ""
            full_text = f"{header}Question: {q_val}\nAnswer: {a_val}".strip()
        else:
            full_text = "\n".join(f"{col}: {val}" for col, val in row_dict.items())

        chunks = _split_long_text(full_text, max_chars=max_chars)
        for part_idx, chunk_text in enumerate(chunks, start=1):
            doc_id = base_id if len(chunks) == 1 else f"{base_id}#part-{part_idx}"
            metadata = dict(row_dict)
            metadata["_row_index"] = int(idx)
            metadata["_doc_id"] = doc_id
            documents.append(DocumentRecord(doc_id=doc_id, text=chunk_text, metadata=metadata))

    return documents
