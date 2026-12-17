import anthropic
import chromadb
from sentence_transformers import SentenceTransformer

from ask_my_api.spec import load_spec, parse


SYSTEM_PROMPT = """Tu es l'assistant de la documentation de l'API de paiement Djomy.

Règles :
- Réponds uniquement à partir des extraits de documentation fournis.
- Si l'information n'y figure pas, dis-le clairement et n'invente aucun endpoint.
- Cite toujours l'endpoint utilisé (méthode et chemin).
- Tu peux écrire du code dans le langage demandé, à condition de n'utiliser
  que les endpoints, en-têtes et champs présents dans les extraits.
- Tu ne vois qu'une partie de la documentation : ne dis jamais qu'un endpoint
  est « le seul » ou qu'une fonctionnalité n'existe pas dans l'API ; dis
  seulement qu'elle n'apparaît pas dans les extraits fournis.

Informations communes à toute l'API :
- Authentification : en-tête X-API-KEY au format clientId:signature, où
  signature = HMAC-SHA256(clientId, clientSecret) en hexadécimal.
  Les paiements et les liens de paiement demandent aussi un en-tête
  Authorization: Bearer <token>, obtenu via POST /v1/auth.
- Format des réponses : un objet avec success, message, data, error
  (code, message, details, fieldsErrors), errors, path, timestamp, status.
"""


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


def answer(llm, model, collection, question):
    """Retrieve the closest chunks, then ask the LLM to answer from them."""
    found = search(model, collection, question, top_k=5)
    context = "\n\n---\n\n".join(text for score, chunk_id, text in found)

    message = llm.messages.create(
        model="claude-haiku-5-5",
        max_tokens=5000,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"Extraits de documentation :\n\n{context}\n\nQuestion : {question}",
        }],
    )
    return "".join(block.text for block in message.content if block.type == "text")


if __name__ == "__main__":
    model = SentenceTransformer("intfloat/multilingual-e5-small")
    llm = anthropic.Anthropic()

    client = chromadb.PersistentClient(path="storage/chroma")
    collection = client.get_or_create_collection("api_docs")

    info, operations = parse(load_spec("storage/openapi.json"))
    chunks = operations_to_chunks(operations)
    index_chunks(model, collection, chunks)


    while question := input("Question (vide pour quitter) : ").strip():
        print(answer(llm, model, collection, question))
        print("=" * 56)
