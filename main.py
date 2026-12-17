import anthropic
import chromadb
from sentence_transformers import SentenceTransformer

SECTION_TITLES = ("Paramètres :", "Corps de la requête :", "Réponses :")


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
Est
Informations communes à toute l'API :
- Authentification : en-tête X-API-KEY au format clientId:signature, où
  signature = HMAC-SHA256(clientId, clientSecret) en hexadécimal.
  Les paiements et les liens de paiement demandent aussi un en-tête
  Authorization: Bearer <token>, obtenu via POST /v1/auth.
- Format des réponses : un objet avec success, message, data, error
  (code, message, details, fieldsErrors), errors, path, timestamp, status.
"""


def split_text_file_chunks(file_path):
    """Split the file into chunks, one per operation, with its metadata."""
    file_content = open(file_path, encoding="utf-8").read()
    separator = "\n" + "=" * 80 + "\n"
    blocks = file_content.split(separator)

    chunks = []
    for block in blocks[1:]:          # [1:] skips the API header
        lines = block.split("\n")
        method, path = lines[0].split(" ")

        # header = everything before the first section (parameters, body, responses)
        header = []
        for line in lines:
            if line in SECTION_TITLES:
                break
            header.append(line)

        chunks.append({
            "text": block,                      # full text, for the LLM
            "search_text": "\n".join(header),   # short text, for the embedding
            "method": method,
            "path": path,
        })
    return chunks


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
    print("stop_reason:", message.stop_reason)
    print("blocks:", [block.type for block in message.content])
    return "".join(block.text for block in message.content if block.type == "text")


if __name__ == "__main__":
    model = SentenceTransformer("intfloat/multilingual-e5-small")
    llm = anthropic.Anthropic()

    client = chromadb.PersistentClient(path="storage/chroma")
    collection = client.get_or_create_collection("api_docs")

    chunks = split_text_file_chunks("storage/openapi.txt")
    index_chunks(model, collection, chunks)


    while question := input("Question (vide pour quitter) : ").strip():
        print(answer(llm, model, collection, question))
        print("=" * 56)
