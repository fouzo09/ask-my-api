import anthropic
import chromadb
from sentence_transformers import SentenceTransformer

from ask_my_api.index import index_chunks, operations_to_chunks, search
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
