from __future__ import annotations


def normalize_text(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").splitlines()).strip()


def chunk_text(text: str, *, chunk_size: int, overlap: int) -> list[str]:
    clean = normalize_text(text)
    if not clean:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(clean)
    while start < text_length:
        end = min(text_length, start + chunk_size)
        window = clean[start:end]
        if end < text_length:
            split = max(window.rfind("\n\n"), window.rfind(". "), window.rfind(" "))
            if split > int(chunk_size * 0.55):
                end = start + split + 1
                window = clean[start:end]
        piece = window.strip()
        if piece:
            chunks.append(piece)
        if end >= text_length:
            break
        start = max(0, end - overlap)
    return chunks
