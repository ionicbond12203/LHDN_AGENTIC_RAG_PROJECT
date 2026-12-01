import json
from types import SimpleNamespace

import httpx
import pytest

from src import embeddings
from src.config import ServiceError, Settings


def make_client(monkeypatch, reply):
    transport = httpx.MockTransport(reply)
    monkeypatch.setattr(
        embeddings, "httpx",
        SimpleNamespace(Client=lambda **kwargs: httpx.Client(transport=transport, **kwargs)),
    )
    return embeddings.QwenEmbeddings(Settings(embedding_model="local-embedding-fixture"))


def test_raw_documents_order_and_query_instruction(monkeypatch):
    requests = []

    def reply(request):
        assert str(request.url) == "http://127.0.0.1:1234/v1/embeddings"
        inputs = json.loads(request.content)["input"]
        requests.append(inputs)
        return httpx.Response(200, json={
            "data": [
                {"index": index, "embedding": [float(index + 1), 0.5]}
                for index, _ in enumerate(inputs)
            ],
        })

    client = make_client(monkeypatch, reply)
    assert client.embed_documents(["first", "second"]) == [[1.0, 0.5], [2.0, 0.5]]
    assert client.embed_query("a query") == [1.0, 0.5]
    assert requests == [["first", "second"], [f"Instruct: {embeddings.QUERY_INSTRUCTION}\nQuery:a query"]]


def test_embedding_errors_are_safe(monkeypatch):
    client = make_client(monkeypatch, lambda request: httpx.Response(503, json={"detail": "private"}))
    with pytest.raises(ServiceError, match="HTTP 503") as error:
        client.embed_query("query")
    assert "private" not in str(error.value)


def test_wrong_vector_dimension(monkeypatch):
    client = make_client(monkeypatch, lambda request: httpx.Response(200, json={
        "data": [{"index": 0, "embedding": [1.0, 0.0]}],
    }))
    client.dimension = 3
    with pytest.raises(ServiceError, match="dimension"):
        client.embed_query("query")


@pytest.mark.parametrize("url", [
    "https://api.openai.com/v1", "http://192.168.1.1:1234/v1",
    "http://127.0.0.1:1234/v1?other=true", "http://other@127.0.0.1:1234/v1",
])
def test_loopback_settings(url):
    with pytest.raises(ServiceError, match="loopback"):
        Settings(lm_studio_base_url=url)
