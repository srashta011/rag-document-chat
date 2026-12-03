from __future__ import annotations

import re
from pypdf import PdfReader


def extract_pages(file_path: str) -> list[tuple[int, str]]:
    """Extract non-empty (page_number, cleaned_text) pairs from a PDF or text file."""
    if file_path.lower().endswith(".pdf"):
        reader = PdfReader(file_path)
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            cleaned = re.sub(r"\s+", " ", (page.extract_text() or "")).strip()
            if cleaned:
                pages.append((idx, cleaned))
        return pages

    with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
        cleaned = re.sub(r"\s+", " ", file.read()).strip()
    return [(1, cleaned)] if cleaned else []


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int = 450,
    overlap: int = 75,
) -> list[dict]:
    """Split page text into overlapping chunks while preferring sentence breaks."""
    chunks: list[dict] = []
    step = max(1, chunk_size - overlap)

    for page_num, text in pages:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        words: list[str] = []
        for sentence in sentences:
            s_words = sentence.strip().split()
            if not s_words:
                continue
            words.extend(s_words)

        for start in range(0, len(words), step):
            end = min(len(words), start + chunk_size)
            # Nudge end back to a sentence-ending word if reasonably close
            if end < len(words) and (end - start) > 120:
                for probe in range(end - 1, max(start + 80, end - 45), -1):
                    if words[probe].endswith((".", "!", "?")):
                        end = probe + 1
                        break
            piece = " ".join(words[start:end]).strip()
            if piece:
                chunks.append({"text": piece, "page": page_num})
    return chunks
