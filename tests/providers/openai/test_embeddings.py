import pytest

from modmex_ai.embeddings import EmbeddingProvider
from modmex_ai.errors import ProviderError
from modmex_ai.http import HttpResponse
from modmex_ai.providers.openai import OpenAIEmbeddingProvider
from modmex_ai.providers.openai import embeddings as module


class FakeHttpClient:
    def __init__(self, answer=None):
        self.calls = []
        self.answer = answer

    def post_json(self, url, *, headers, data):
        self.calls.append((url, headers, data))
        if self.answer is not None:
            return HttpResponse(status_code=200, headers={}, body=self.answer)
        # Out of order on purpose: the provider puts each vector back with its text.
        rows = [{"index": i, "embedding": [float(i), float(len(text))]} for i, text in enumerate(data["input"])]
        return HttpResponse(status_code=200, headers={}, body={"data": list(reversed(rows))})


def test_each_text_gets_its_vector_in_order():
    http = FakeHttpClient()
    provider = OpenAIEmbeddingProvider(api_key="key", dimensions=256, max_characters=5, http_client=http)
    assert isinstance(provider, EmbeddingProvider) and provider.dimensions == 256
    assert provider.embed(["hola", "", "a much longer text"]) == [[0.0, 4.0], [1.0, 1.0], [2.0, 5.0]]
    [(url, headers, data)] = http.calls
    assert url == "https://api.openai.com/v1/embeddings"
    assert headers == {"authorization": "Bearer key"}
    assert data == {"model": "text-embedding-3-small", "input": ["hola", " ", "a muc"], "dimensions": 256}


def test_no_texts_make_no_request():
    http = FakeHttpClient()
    assert OpenAIEmbeddingProvider(api_key="key", http_client=http).embed([]) == []
    assert http.calls == []


def test_many_texts_go_in_batches(monkeypatch):
    monkeypatch.setattr(module, "BATCH", 2)
    http = FakeHttpClient()
    vectors = OpenAIEmbeddingProvider(api_key="key", http_client=http).embed(["a", "b", "c"])
    assert [len(data["input"]) for _, _, data in http.calls] == [2, 1]
    assert len(vectors) == 3


def test_the_key_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert OpenAIEmbeddingProvider(http_client=FakeHttpClient())._headers() == {"authorization": "Bearer from-env"}


def test_an_answer_without_one_vector_per_text_is_an_error():
    provider = OpenAIEmbeddingProvider(api_key="key", http_client=FakeHttpClient(answer={"data": []}))
    with pytest.raises(ProviderError):
        provider.embed(["hola"])
