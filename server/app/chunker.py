from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: int  # counts from 1
    text: str
    start: int  # offsets index the text passed to chunk_text
    end: int


def chunk_text(text: str, size: int = 300, overlap: int = 50) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")
    # Skip outer whitespace but keep offsets relative to the original text.
    start = len(text) - len(text.lstrip())
    n = len(text.rstrip())
    chunks: list[Chunk] = []
    while start < n:
        # A window never starts on whitespace, else two windows give the same chunk start.
        while text[start].isspace():  # safe: text[n - 1] is not whitespace
            start += 1
        # Window is at most `size` long and never runs past the real text.
        cut = min(start + size, n)
        if cut < n:  # the text continues, so look for a nicer place to cut
            window = text[start:cut]
            # Last sentence end or newline in the window (-1 when none).
            # Only a cut past half counts, else an early sentence end leaves a tiny chunk.
            best = max(window.rfind(sep) for sep in (". ", "\n", "? ", "! "))
            if best > size // 2:
                cut = start + best + 1  # +1 keeps the "." / "?" / "!"; for "\n" it takes the newline, strip() drops it
            else:
                sp = window.rfind(" ")
                if sp > size // 2:
                    cut = start + sp  # cut before the space so the word stays whole
                # else: no usable separator, hard cut at the window end
        piece = text[start:cut]
        stripped = piece.strip()  # never empty: the window starts on a non-space
        chunks.append(Chunk(len(chunks) + 1, stripped, start, start + len(stripped)))
        if cut >= n:  # window reached the end; stepping back would emit the tail again
            break
        # Step back by `overlap`, but always advance at least one character.
        start = max(cut - overlap, start + 1)
        # Do not start inside a word; stop at `cut` so unbroken text loses nothing.
        while start < cut and not text[start - 1].isspace() and not text[start].isspace():
            start += 1
    return chunks
