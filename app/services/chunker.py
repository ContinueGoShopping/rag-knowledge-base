"""Character windows over the parser's original string, with half-open offsets."""
import re
from typing import Literal

Strategy = Literal["fixed", "recursive"]
DEFAULT_SIZE = 500
DEFAULT_OVERLAP = 100
MAX_CHUNKS = 4096
MAX_CHUNK_SIZE = 4096


class ChunkLimitError(ValueError):
    """The request would create too many windows or oversized model inputs."""

# Never count the two characters of CRLF as separate line breaks.
_BREAK = r"(?:\r\n|(?<!\r)\n|\r(?!\n)|[\v\f\x85\u2028\u2029])"
_BOUNDARIES = (
    re.compile(rf"{_BREAK}[ \t]*{_BREAK}|\u2029"),
    re.compile(_BREAK),
    re.compile(r"""(?:[。！？!?]+|(?<!\.)\.+(?=[\s"'”’）】)\u3400-\u9fff]|$))["'”’）】)]*"""),
)


def validate_options(strategy: Strategy, chunk_size: int, overlap: int) -> None:
    if strategy not in ("fixed", "recursive"):
        raise ValueError("strategy 必须为 fixed 或 recursive")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size 必须是正整数")
    if type(overlap) is not int or not 0 <= overlap < chunk_size:
        raise ValueError("overlap 必须是非负整数且小于 chunk_size")
    if chunk_size > MAX_CHUNK_SIZE:
        raise ChunkLimitError("分块长度超过限制")


def _recursive_end(text: str, previous_end: int, limit: int, level: int = 0) -> int:
    """Try progressively finer separators. Recursion depth depends only on the rules."""
    if level == len(_BOUNDARIES):
        # Prefer to keep CRLF together whenever the window has room to advance.
        if limit > previous_end + 1 and text[limit-1:limit+1] == "\r\n":
            return limit - 1
        return limit
    best = None
    # One extra character of lookahead distinguishes a period at the limit from e.g. 3.14.
    for boundary in _BOUNDARIES[level].finditer(text, previous_end, limit + 1):
        if boundary.end() <= limit:
            best = boundary.end()
    if best is not None:
        return best
    return _recursive_end(text, previous_end, limit, level + 1)


def chunk_text(text: str, chunk_size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP,
               strategy: Strategy = "fixed") -> list[dict]:
    """Exclude only outer whitespace. Every slice addresses the unstripped input."""
    validate_options(strategy, chunk_size, overlap)
    stop = len(text.rstrip())
    if not stop:
        return []
    start = len(text) - len(text.lstrip())
    chunks = []
    while start < stop:
        if len(chunks) >= MAX_CHUNKS:
            raise ChunkLimitError("分块数量超过限制")
        end = min(start + chunk_size, stop)
        if strategy == "recursive" and end < stop:
            # A break inside the overlap (e.g. a short heading) cannot advance the window.
            end = _recursive_end(text, start + overlap, end)
        chunks.append({
            "chunk_index": len(chunks), "start_char": start, "end_char": end,
            "text": text[start:end],
        })
        if end == stop:
            break
        start = end - overlap
    return chunks


def indexable_chunks(text: str, chunk_size: int = DEFAULT_SIZE, overlap: int = DEFAULT_OVERLAP,
                     strategy: Strategy = "fixed") -> list[dict]:
    """Do not submit all-whitespace windows to the embedding model."""
    result = []
    for chunk in chunk_text(text, chunk_size, overlap, strategy):
        if chunk["text"].strip():
            chunk.update(chunk_index=len(result), chunk_strategy=strategy,
                         chunk_size=chunk_size, overlap=overlap)
            result.append(chunk)
    return result
