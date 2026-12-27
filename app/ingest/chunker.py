"""Recursive character splitter that records each chunk's character offsets in the source text.

Offsets matter for evaluation: a question is answered by a known character position in the
document, so we can tell exactly which chunk(s) a retriever had to find."""
from __future__ import annotations

from dataclasses import dataclass, field

SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass
class Chunk:
    doc_id: str
    index: int
    text: str
    start: int
    end: int
    meta: dict = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#{self.index}"


def _split_points(text: str, size: int) -> list[int]:
    """End positions of pieces no longer than `size`, cut at the coarsest separator available."""
    points, pos, n = [], 0, len(text)
    while pos < n:
        if n - pos <= size:
            points.append(n)
            break
        window = text[pos:pos + size]
        cut = -1
        for sep in SEPARATORS:
            i = window.rfind(sep)
            if i > size // 4:  # avoid tiny pieces
                cut = i + len(sep)
                break
        cut = cut if cut > 0 else size
        points.append(pos + cut)
        pos += cut
    return points


def chunk_text(doc_id: str, text: str, size: int = 800, overlap: int = 100, meta: dict | None = None) -> list[Chunk]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    chunks, start, idx = [], 0, 0
    ends = _split_points(text, size - overlap) if overlap else _split_points(text, size)
    prev_end = 0
    for end in ends:
        s = max(0, prev_end - overlap) if idx else 0
        piece = text[s:end]
        if piece.strip():
            lead = len(piece) - len(piece.lstrip())
            chunks.append(Chunk(doc_id, idx, piece.strip(), s + lead, s + lead + len(piece.strip()), dict(meta or {})))
            idx += 1
        prev_end = end
    return chunks
