"""Turn operations into chunks, store them in the vector database, search them."""


def operations_to_chunks(operations):
    """One chunk per operation, with its metadata."""
    return [
        {
            "text": op.full_text(),           # full text, for the LLM
            "search_text": op.search_text(),  # short text, for the embedding
            "method": op.method,
            "path": op.path,
        }
        for op in operations
    ]


def index_chunks(model, collection, chunks):
    """Compute the embeddings and store everything in the vector database."""
    texts = ["passage: " + chunk["search_text"] for chunk in chunks]
    vectors = model.encode(texts, normalize_embeddings=True)

    collection.upsert(
        ids=[chunk["method"] + " " + chunk["path"] for chunk in chunks],
        embeddings=vectors.tolist(),
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[{"method": chunk["method"], "path": chunk["path"]} for chunk in chunks],
    )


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
