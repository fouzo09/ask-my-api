"""Store operations in the vector database, keep them in sync with the spec, search them."""

import hashlib
import re


def collection_name(title):
    """One collection per API, named after the spec title (Chroma allows [a-z0-9._-])."""
    name = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return name[:63] if len(name) >= 3 else "api"


def open_collection(client, name, embedding_model):
    """Open the API's collection; rebuild it if it was made with another embedding model.

    embedding_function=None: we always pass our own vectors, so Chroma must never
    compute some with its default model.
    """
    existing = {c.name for c in client.list_collections()}
    if name in existing:
        collection = client.get_collection(name, embedding_function=None)
        if (collection.metadata or {}).get("embedding_model") == embedding_model:
            return collection
        client.delete_collection(name)
    return client.create_collection(
        name, metadata={"embedding_model": embedding_model}, embedding_function=None
    )


def _fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sync(model, collection, operations):
    """Make the collection match the operations, embedding only what changed.

    Returns the number of operations added, re-embedded, updated (text only),
    removed and unchanged.
    """
    wanted = {}
    for op in operations:
        search_text, full_text = op.search_text(), op.full_text()
        wanted[op.id] = {
            "search_text": search_text,
            "text": full_text,
            "metadata": {
                "method": op.method,
                "path": op.path,
                "search_hash": _fingerprint(search_text),
                "text_hash": _fingerprint(full_text),
            },
        }

    stored = collection.get(include=["metadatas"])
    stored_meta = dict(zip(stored["ids"], stored["metadatas"]))

    removed = [op_id for op_id in stored_meta if op_id not in wanted]
    added, reembedded, text_only, unchanged = [], [], [], []
    for op_id, chunk in wanted.items():
        old = stored_meta.get(op_id)
        if old is None:
            added.append(op_id)
        elif old.get("search_hash") != chunk["metadata"]["search_hash"]:
            reembedded.append(op_id)
        elif old.get("text_hash") != chunk["metadata"]["text_hash"]:
            text_only.append(op_id)
        else:
            unchanged.append(op_id)

    if removed:
        collection.delete(ids=removed)

    to_embed = added + reembedded
    if to_embed:
        texts = ["passage: " + wanted[op_id]["search_text"] for op_id in to_embed]
        vectors = model.encode(texts, normalize_embeddings=True)
        collection.upsert(
            ids=to_embed,
            embeddings=vectors.tolist(),
            documents=[wanted[op_id]["text"] for op_id in to_embed],
            metadatas=[wanted[op_id]["metadata"] for op_id in to_embed],
        )

    if text_only:
        # same search text, so the stored vector is still right: keep it
        kept = collection.get(ids=text_only, include=["embeddings"])
        vectors = dict(zip(kept["ids"], kept["embeddings"]))
        collection.upsert(
            ids=text_only,
            embeddings=[list(vectors[op_id]) for op_id in text_only],
            documents=[wanted[op_id]["text"] for op_id in text_only],
            metadatas=[wanted[op_id]["metadata"] for op_id in text_only],
        )

    return {
        "added": len(added),
        "re-embedded": len(reembedded),
        "updated": len(text_only),
        "removed": len(removed),
        "unchanged": len(unchanged),
    }


def search(model, collection, question, top_k=3):
    """Return the top_k closest chunks: (score, id, full text)."""
    question_vector = model.encode("query: " + question, normalize_embeddings=True)
    results = collection.query(query_embeddings=[question_vector.tolist()], n_results=top_k)

    found = []
    for chunk_id, distance, text in zip(
        results["ids"][0], results["distances"][0], results["documents"][0]
    ):
        score = 1 - distance / 2      # convert Chroma's distance back to a similarity
        found.append((round(score, 2), chunk_id, text))
    return found
