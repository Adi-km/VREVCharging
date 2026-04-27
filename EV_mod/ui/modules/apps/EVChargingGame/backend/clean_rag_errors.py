"""
clean_rag_errors.py - Remove Gemini/render error entries from persisted RAG files.

Usage:
  python backend/clean_rag_errors.py
  python backend/clean_rag_errors.py --rag-index-dir rag_index
  python backend/clean_rag_errors.py --dry-run
"""

import argparse
import json
import os

try:
    import numpy as np
    import faiss
except ImportError as e:
    raise SystemExit(
        "Missing dependency for cleanup script. Install faiss-cpu and numpy."
    ) from e

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_APP_ROOT = os.path.dirname(_THIS_DIR)

INVALID_SNIPPETS = (
    'vision analysis error',
    'resource exhausted',
    'rate limit',
    'quota',
    'ui rendering failed',
    'screenshot capture failed',
    'gemini analysis unavailable',
    'gemini vision client not available',
    'pillow (pil) not installed',
)


def resolve_index_dir(index_dir: str) -> str:
    if os.path.isabs(index_dir):
        return index_dir
    return os.path.join(_APP_ROOT, index_dir)


def is_corrupted_entry(text: str) -> bool:
    low = (text or '').lower()
    return any(snippet in low for snippet in INVALID_SNIPPETS)


def load_json(path: str, default):
    if not os.path.isfile(path):
        return default
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description='Clean persisted RAG error entries')
    parser.add_argument('--rag-index-dir', default='rag_index',
                        help='RAG index directory (default: rag_index under app root)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be removed without writing files')
    args = parser.parse_args()

    index_dir = resolve_index_dir(args.rag_index_dir)
    meta_path = os.path.join(index_dir, 'charging_meta.json')
    emb_path = os.path.join(index_dir, 'charging_embeddings.json')
    faiss_path = os.path.join(index_dir, 'charging_faiss.index')

    meta_payload = load_json(meta_path, {})
    emb_payload = load_json(emb_path, {})

    metadatas = list(meta_payload.get('metadatas', []))
    embeddings = list(emb_payload.get('embeddings', []))

    if not metadatas:
        print('No persisted RAG metadata found; nothing to clean.')
        return

    kept_meta = []
    kept_emb = []
    removed = 0

    for idx, meta in enumerate(metadatas):
        text = str(meta.get('text', ''))
        bad = is_corrupted_entry(text)
        if bad:
            removed += 1
            continue
        kept_meta.append(meta)
        if idx < len(embeddings):
            kept_emb.append(embeddings[idx])

    # If embeddings are shorter than metadata, truncate metadata to aligned count.
    if len(kept_emb) < len(kept_meta):
        kept_meta = kept_meta[:len(kept_emb)]

    print(f'RAG entries total: {len(metadatas)}')
    print(f'RAG entries removed: {removed}')
    print(f'RAG entries kept: {len(kept_meta)}')

    if args.dry_run:
        print('Dry-run mode: no files were modified.')
        return

    os.makedirs(index_dir, exist_ok=True)

    meta_payload['metadatas'] = kept_meta
    meta_payload['count'] = len(kept_meta)
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta_payload, f)

    emb_payload['embeddings'] = kept_emb
    emb_payload['count'] = len(kept_emb)
    with open(emb_path, 'w', encoding='utf-8') as f:
        json.dump(emb_payload, f)

    # Rebuild FAISS index from kept embeddings.
    if kept_emb:
        xb = np.asarray(kept_emb, dtype='float32')
        if xb.ndim != 2:
            raise RuntimeError('Persisted embeddings have unexpected shape; expected 2D matrix.')
        faiss.normalize_L2(xb)
        dim = xb.shape[1]
    else:
        # Determine dimension from existing index if available, otherwise fallback.
        dim = 384
        if os.path.isfile(faiss_path):
            try:
                existing = faiss.read_index(faiss_path)
                dim = int(existing.d)
            except Exception:
                pass
        xb = np.zeros((0, dim), dtype='float32')

    index = faiss.IndexFlatIP(int(dim))
    if xb.shape[0] > 0:
        index.add(xb)
    faiss.write_index(index, faiss_path)

    print(f'Cleaned RAG files written to: {index_dir}')


if __name__ == '__main__':
    main()
