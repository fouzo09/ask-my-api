# ask-my-api

Command-line assistant that answers questions about **any REST API**, from its OpenAPI spec.
Give it your API's `openapi.json`, run it on your own machine, and ask questions such as "How do I create a payment link?" or "Write the Python code to refund an order".

It uses semantic search (RAG): the operations of the OpenAPI spec are indexed in a local vector database, then the most relevant passages are sent to Claude to write the answer.

The project ships configured for the Djomy payment API as an example; see [Use it with your own API](#use-it-with-your-own-api) to point it at yours.

## How it works

<p align="center">
  <img src="assets/how-it-works.svg" alt="OpenAPI spec → text conversion (Python) → embeddings (Hugging Face) → ChromaDB → Claude">
</p>

Your question is embedded with the same model, ChromaDB returns the 5 closest operations, and Claude answers from them.

- **`src/ask_my_api/spec.py`** loads the OpenAPI 3.x spec (JSON or YAML) and turns each operation into text: its header (method, path, summary, description), authentication, parameters, request body and success responses. `$ref`s are resolved.
- **`src/ask_my_api/main.py`** computes embeddings on each operation's header, stores them in ChromaDB, then starts a question-and-answer loop.

Claude is instructed to answer only from the retrieved passages, to cite the endpoint it used and never to invent an endpoint.

## Requirements

- Python 3.9 or later
- An Anthropic API key

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install anthropic chromadb sentence-transformers pyyaml
```

On first run, the embedding model `intfloat/multilingual-e5-small` is downloaded from Hugging Face.

Set the API key:

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Usage

Run every command from the project root: the paths to `storage/` are relative to it.

1. Put your OpenAPI spec in `storage/openapi.json`. It must be OpenAPI 3.0 or 3.1, written in JSON or YAML; Swagger 2.0 is not supported.
   The `storage/` folder is not versioned: it holds the spec and the vector database.

2. Start the assistant:

   ```bash
   PYTHONPATH=src python -m ask_my_api.main
   ```

   The index is updated on every start. Type your question and press Enter. Leave the line empty to quit.

   ```
   Question (vide pour quitter) : Comment créer un lien de paiement ?
   ```

   The prompts are in French by default; see below to change them.

## Use it with your own API

Everything about the API comes from the spec, except the system prompt. Open `src/ask_my_api/main.py` and edit `SYSTEM_PROMPT`:

1. **API name**: replace "l'API de paiement Djomy" with the name of your API.
2. **Common information**: replace the "Informations communes à toute l'API" section with what applies to all your endpoints and is not obvious from the spec, such as how authentication works or the shape of error responses. You can delete it if your spec already covers this.
3. **Language** (optional): the prompt, the rules and the question prompt are in French. Translate them if you want the assistant to work in another language.

Then follow the [Usage](#usage) steps with your spec. The index is updated from the spec on every start.

> If you switch to a different API, delete `storage/chroma/` first so that operations from the previous spec are not mixed into the search results.

## Tests

```bash
pip install pytest
PYTHONPATH=src python -m pytest tests
```

## Project structure

```
ask-my-api/
├── src/ask_my_api/
│   ├── main.py          # indexing + search + question loop
│   └── spec.py          # OpenAPI spec loading and parsing
├── tests/               # tests for spec.py, with sample specs in fixtures/
├── assets/              # images used in this README
└── storage/             # not versioned
    ├── openapi.json     # source spec
    └── chroma/          # ChromaDB vector database
```
