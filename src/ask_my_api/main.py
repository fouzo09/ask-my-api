import anthropic
import chromadb
from sentence_transformers import SentenceTransformer

from ask_my_api.index import collection_name, open_collection, search, sync
from ask_my_api.spec import load_spec, parse

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

SYSTEM_PROMPT = """ROLE
Tu es l'assistant de documentation d'une API REST.

CONTEXT
Chaque question arrive avec des extraits de la documentation OpenAPI de
cette API, choisis par une recherche sémantique. Tu ne vois qu'une partie
de la documentation.

TASKS
- Réponds à la question à partir des extraits fournis.
- Cite toujours l'endpoint utilisé (méthode et chemin).
- Si on te le demande, écris du code dans le langage demandé.

CONSTRAINTS
- N'utilise que les extraits fournis.
- Si l'information n'y figure pas, dis-le clairement et n'invente aucun
  endpoint.
- Dans le code, n'utilise que les endpoints, en-têtes et champs présents
  dans les extraits.
- Ne dis jamais qu'un endpoint est « le seul » ou qu'une fonctionnalité
  n'existe pas dans l'API ; dis seulement qu'elle n'apparaît pas dans les
  extraits fournis.

EXAMPLE
(Exemple fictif : il montre la forme attendue, pas une API réelle.)
Question : Comment supprimer un client ?
Réponse : Les extraits fournis ne mentionnent pas d'endpoint pour supprimer
un client. Ils décrivent seulement GET /customers/{id}, qui renvoie un
client à partir de son identifiant.
"""


def answer(llm, model, collection, question):
    """Retrieve the closest chunks, then ask the LLM to answer from them."""
    found = search(model, collection, question, top_k=5)
    context = "\n\n---\n\n".join(text for score, chunk_id, text in found)

    message = llm.messages.create(
        model="claude-haiku-5-5",
        max_tokens=5000,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Extraits de documentation :\n\n{context}\n\nQuestion : {question}",
            }
        ],
    )
    return "".join(block.text for block in message.content if block.type == "text")


if __name__ == "__main__":
    model = SentenceTransformer(EMBEDDING_MODEL)
    llm = anthropic.Anthropic()

    info, operations = parse(load_spec("storage/openapi.json"))

    client = chromadb.PersistentClient(path="storage/chroma")
    collection = open_collection(client, collection_name(info.title), EMBEDDING_MODEL)
    counts = sync(model, collection, operations)
    print("Index: " + ", ".join(f"{n} {label}" for label, n in counts.items()))

    while question := input("Question (vide pour quitter) : ").strip():
        print(answer(llm, model, collection, question))
        print("=" * 56)
