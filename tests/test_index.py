import hashlib
import uuid

import chromadb
import numpy as np
import pytest

from ask_my_api.index import collection_name, open_collection, sync
from ask_my_api.spec import Operation


class FakeModel:
    """Deterministic vectors from the text; remembers what it embedded."""

    def __init__(self):
        self.embedded = []

    def encode(self, texts, normalize_embeddings=True):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        self.embedded += texts
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()[:8]
            v = np.frombuffer(digest, dtype=np.uint8).astype(float) + 1
            vectors.append(v / np.linalg.norm(v))
        vectors = np.array(vectors)
        return vectors[0] if single else vectors


@pytest.fixture
def client():
    return chromadb.EphemeralClient()


@pytest.fixture
def collection(client):
    return open_collection(client, f"test-{uuid.uuid4().hex[:8]}", "fake-model")


def ops(**overrides):
    base = {
        "GET /a": Operation("GET", "/a", summary="Get A", responses=["- 200: ok"]),
        "POST /b": Operation("POST", "/b", summary="Create B"),
    }
    base.update(overrides)
    return [op for op in base.values() if op is not None]


def test_first_sync_adds_everything(collection):
    model = FakeModel()
    counts = sync(model, collection, ops())
    assert counts["added"] == 2
    assert len(model.embedded) == 2
    assert collection.count() == 2


def test_second_sync_without_change_embeds_nothing(collection):
    sync(FakeModel(), collection, ops())
    model = FakeModel()
    counts = sync(model, collection, ops())
    assert counts["unchanged"] == 2
    assert model.embedded == []


def test_changed_summary_reembeds_only_that_operation(collection):
    sync(FakeModel(), collection, ops())
    model = FakeModel()
    counts = sync(model, collection, ops(**{"GET /a": Operation("GET", "/a", summary="Read A")}))
    assert counts["re-embedded"] == 1
    assert counts["unchanged"] == 1
    assert len(model.embedded) == 1 and "Read A" in model.embedded[0]


def test_changed_response_updates_text_without_embedding(collection):
    sync(FakeModel(), collection, ops())
    before = collection.get(ids=["GET /a"], include=["embeddings"])
    model = FakeModel()
    changed = Operation("GET", "/a", summary="Get A", responses=["- 200: the A object"])
    counts = sync(model, collection, ops(**{"GET /a": changed}))
    assert counts["updated"] == 1
    assert model.embedded == []
    after = collection.get(ids=["GET /a"], include=["documents", "embeddings"])
    assert "the A object" in after["documents"][0]
    assert list(after["embeddings"][0]) == pytest.approx(list(before["embeddings"][0]))


def test_removed_operation_is_deleted(collection):
    sync(FakeModel(), collection, ops())
    counts = sync(FakeModel(), collection, ops(**{"POST /b": None}))
    assert counts["removed"] == 1
    assert collection.get()["ids"] == ["GET /a"]


def test_other_embedding_model_rebuilds_the_collection(client):
    name = f"test-{uuid.uuid4().hex[:8]}"
    sync(FakeModel(), open_collection(client, name, "model-1"), ops())

    collection = open_collection(client, name, "model-2")
    assert collection.count() == 0
    model = FakeModel()
    counts = sync(model, collection, ops())
    assert counts["added"] == 2 and len(model.embedded) == 2


def test_same_embedding_model_keeps_the_collection(client):
    name = f"test-{uuid.uuid4().hex[:8]}"
    sync(FakeModel(), open_collection(client, name, "model-1"), ops())
    assert open_collection(client, name, "model-1").count() == 2


def test_collection_name_from_title():
    assert collection_name("Djomy payment platform API") == "djomy-payment-platform-api"
    assert collection_name("Shop API (v2)") == "shop-api-v2"
    assert collection_name("!") == "api"
