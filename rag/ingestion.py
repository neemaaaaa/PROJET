"""Extraction et découpage issus de S2. Exécution indépendante du serveur web."""
import argparse
import json
import time
from config import Settings, E5_MODEL
from rag.store import connect

def split_tokens(text, tokenizer, size=260, overlap=40):
    if not 0 <= overlap < size <= 500:
        raise ValueError("0 <= overlap < size <= 500")
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)["offset_mapping"]
    pieces = []
    for start in range(0, len(offsets), size - overlap):
        end = min(start + size, len(offsets))
        pieces.append(text[offsets[start][0]:offsets[end - 1][1]])
        if end == len(offsets):
            break
    return pieces

import re

def split_sections(text):
    parts = re.split(r"(?m)^(?=#{1,6}\s+)", text)
    return [part.strip() for part in parts if part.strip()]


from datetime import datetime

# Formats usuels : 2024-01-02 12:34:56,123 ou 12:34:56.123
stamp_pattern = re.compile(r"^\s*\[?(?:(\d{4}-\d{2}-\d{2})[ T])?(\d{2}:\d{2}:\d{2})")

def time_bucket(line, minutes=1):
    match = stamp_pattern.match(line)
    if match is None:
        return None
    date, clock = match.groups()
    stamp = datetime.fromisoformat((date or "1900-01-01") + "T" + clock)
    bucket = stamp.replace(minute=(stamp.minute // minutes) * minutes, second=0)
    return bucket.strftime("%Y-%m-%d %H:%M") if date else bucket.strftime("%H:%M")

def split_log(text, minutes=1):
    blocks = []
    current_key, start, lines = "sans horodatage", 1, []
    for number, line in enumerate(text.splitlines(), 1):
        key = time_bucket(line, minutes)
        if key is not None and key != current_key:
            if lines:
                blocks.append((f"{current_key} | L{start}-L{number-1}", "\n".join(lines)))
            current_key, start, lines = key, number, []
        lines.append(line)
    if lines:
        blocks.append((f"{current_key} | L{start}-L{start+len(lines)-1}", "\n".join(lines)))
    return blocks


def extract_document(doc, corpus):
    import pymupdf
    path = corpus / doc["path"]
    if doc["kind"] == "pdf":
        with pymupdf.open(path) as pdf:
            return [(f"p.{i}", page.get_text(sort=True)) for i, page in enumerate(pdf, 1)]

    text = path.read_text(encoding="utf-8")
    if doc["kind"] == "log":
        return split_log(text, minutes=1)
    return [(f"sec.{i}: {part.splitlines()[0].lstrip('# ')[:70]}", part)
            for i, part in enumerate(split_sections(text), 1)]

def build_chunks(units, tokenizer, size=260, overlap=40):
    chunks = []
    for unit in units:
        pieces = split_tokens(unit["text"], tokenizer, size, overlap)
        for i, piece in enumerate(pieces, 1):
            chunks.append({**unit, "chunk_id": len(chunks),
                           "location": f"{unit['location']} | partie {i}/{len(pieces)}",
                           "text": piece})
    return chunks


def load_units(corpus):
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    units = []
    for doc in manifest:
        for location, text in extract_document(doc, corpus):
            if text.strip():
                units.append({"doc_id": doc["id"], "title": doc["title"],
                    "kind": doc["kind"], "authority": doc["authority"],
                    "source_path": doc["path"], "source_url": doc.get("url", ""),
                    "version": doc.get("version", ""), "location": location,
                    "text": text.strip()})
    return units

def main():
    parser = argparse.ArgumentParser(description="Indexer le corpus Prusa dans la collection configurée")
    parser.add_argument("--size", type=int, default=260)
    parser.add_argument("--overlap", type=int, default=40)
    parser.add_argument("--replace", action="store_true", help="Autoriser la suppression des anciens points excédentaires")
    args = parser.parse_args()
    settings = Settings.load()
    store = connect(settings)
    if settings.mode == "local":
        tokenizer = store.encoder.tokenizer
    else:
        # Même tokenizer XLM-R pour E5-small (local) et E5-large (Pinecone).
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(E5_MODEL)
    units = load_units(settings.corpus)
    chunks = build_chunks(units, tokenizer, args.size, args.overlap)
    assert chunks, "Corpus vide"
    assert max(len(tokenizer.encode("passage: " + c["text"])) for c in chunks) <= 512
    print(f"{len(units)} unités, {len(chunks)} passages")
    try:
        store.create()
        count = store.count()
        if count and not args.replace:
            raise SystemExit("Index non vide. --replace pour un réindexage complet (V1, non atomique).")
        for start in range(0, len(chunks), 32):
            store.add(chunks[start:start+32])
            print(f"{min(start+32,len(chunks))}/{len(chunks)}")
        if count > len(chunks):
            # V1 : les IDs sont contigus, un réindexage complet écrase les anciens points.
            store.delete_ids(range(len(chunks), count))
        # Pinecone compte avec quelques secondes de retard (cohérence à terme) : on attend un peu.
        for _ in range(30):
            if store.count() == len(chunks):
                break
            time.sleep(2)
        print("Points indexés :", store.count())
    finally:
        store.close()

if __name__ == "__main__":
    main()
