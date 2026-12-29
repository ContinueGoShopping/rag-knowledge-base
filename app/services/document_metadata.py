"""Local upload names and the subset of vector metadata safe to expose in citations."""
import json
from pathlib import Path

_LOCATION_FIELDS = (
    "document_id", "version_id",
    "original_filename", "saved_filename", "start_char", "end_char", "offset_reference",
    "start_page", "end_page", "chunk_strategy", "chunk_size", "overlap",
)


def source_metadata(record: dict) -> dict:
    """Keep legacy source and index. Missing optional keys must not become Chroma nulls."""
    return {
        "source": record["source"], "chunk_index": record["chunk_index"],
        **{key: record[key] for key in _LOCATION_FIELDS if record.get(key) is not None},
    }


def ranked(chunk, rank, score, retriever):
    """Shared raw candidate. Legacy records may lack document/version/page metadata."""
    return dict(chunk, chunk_id=chunk["id"], rank=rank, raw_score=score, retriever=retriever,
                document_id=chunk.get("document_id"), version_id=chunk.get("version_id"),
                start_page=chunk.get("start_page"), end_page=chunk.get("end_page"))


def original_name(path: Path) -> str | None:
    """Read-only fallback for pre-catalog uploads."""
    sidecar = path.with_name(path.name + ".meta.json")
    if sidecar.is_symlink():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("saved_filename") != path.name:
        return None
    name = data.get("original_filename")
    return name if isinstance(name, str) and name else None
