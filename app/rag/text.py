"""One tokenizer for documents and queries, including exact SKU identifiers."""
import re

TOKEN_PATTERN = re.compile(r'[a-zA-Z0-9]+(?:[-_][a-zA-Z0-9]+)*|[\u3400-\u9fff]+')


def tokenize(text: str) -> list[str]:
    import jieba

    tokens = []
    for match in TOKEN_PATTERN.finditer(text.lower()):
        token = match.group()
        if '\u3400' <= token[0] <= '\u9fff':
            tokens.extend(jieba.cut_for_search(token))
        else:
            tokens.append(token)
            if '-' in token or '_' in token:
                tokens.extend(re.split('[-_]', token))
    return tokens


def chunk_text(text: str, max_chars: int = 350, overlap_chars: int = 0) -> list[str]:
    """Keep sentence boundaries in Chinese/English; split oversized sentences with optional overlap."""
    chunks, buffer = [], ''
    for sentence in re.split(r'(?<=[.!?。！？；;])\s*|\n+', text.strip()):
        for start in range(0, len(sentence), max_chars):
            part = sentence[start:start + max_chars]
            if buffer and len(buffer) + len(part) + 1 > max_chars:
                chunks.append(buffer)
                if overlap_chars > 0:
                    tail = buffer[-overlap_chars:]
                    buffer = tail if len(tail) + len(part) + 1 <= max_chars else ''
                else:
                    buffer = ''
            buffer = f'{buffer} {part}'.strip()
    if buffer:
        chunks.append(buffer)
    return chunks
