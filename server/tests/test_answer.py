import pytest

from app.answerer_anthropic import AnthropicAnswerer
from app.fakes import FakeAnswerer, FakeEmbedder, MemoryStore
from app.service import RagService, ServiceError

TEXT = " ".join([
    "Retrieval augmented generation looks up passages. It then answers.",
    "Chunks overlap so a sentence on a border still appears whole. Overlap costs storage.",
    "Embeddings turn text into numbers. They capture meaning.",
    "Postgres with pgvector stores vectors. It finds the nearest ones.",
])


class Scripted:
    model = "scripted"

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def answer(self, query, chunks):
        self.calls += 1
        return self.reply


def make(answerer=None, max_calls=20):
    svc = RagService(FakeEmbedder(), MemoryStore(), answerer=answerer, max_calls=max_calls)
    svc.process(TEXT, 70, 10)
    return svc


def err(fn, *a):
    with pytest.raises(ServiceError) as e:
        fn(*a)
    return (e.value.status, e.value.message)


def test_29_no_answerer_is_404():
    assert err(make().answer, "q", [1]) == (404, "Answer generation is off. Set ANTHROPIC_API_KEY in .env and restart.")
    assert make().health()["answer"] == {"enabled": False, "model": None}


def test_30_cited_in_order_of_first_appearance_only_sent_ids():
    svc = make(Scripted("See [3] and [9]. Also [1], again [3] and [2]."))
    r = svc.answer("q", [1, 2, 3])
    assert r == {"answer": "See [3] and [9]. Also [1], again [3] and [2].", "cited": [3, 1, 2]}
    assert svc.answer("q", [1])["cited"] == [1]


def test_30_fake_answerer_quotes_first_sentence_with_marker():
    fake = FakeAnswerer()
    svc = make(fake)
    r = svc.answer("What is RAG?", [2, 1])
    chunks = {c["chunk_id"]: c["text"] for c in svc.document()["chunks"]}
    first = lambda t: t.split(". ")[0].rstrip(".") + "."
    assert r["answer"] == f"{first(chunks[2])} [2] {first(chunks[1])} [1]"
    assert r["cited"] == [2, 1] and "[2]" in r["answer"] and "[1]" in r["answer"]
    assert svc.health()["answer"] == {"enabled": True, "model": "fake"}


def test_31_max_calls_gives_429_and_stops_calling():
    a = Scripted("ok [1]")
    svc = make(a, max_calls=2)
    svc.answer("q", [1]), svc.answer("q", [1])
    assert err(svc.answer, "q", [1]) == (
        429, "Answer limit reached for this run (MAX_CALLS=2). Restart the app to reset it.")
    assert a.calls == 2


def test_32_validation():
    a = Scripted("x")
    svc = make(a)
    assert err(svc.answer, "  ", [1]) == (400, "Question is empty. Type a question first.")
    assert err(svc.answer, "q", []) == (400, "Pick at least one chunk to answer from.")
    assert err(svc.answer, "q", list(range(1, 12))) == (400, "Pick at most 10 chunks to answer from.")
    assert err(svc.answer, "q", [1, 99]) == (400, "Chunk 99 is not in the stored document.")
    assert a.calls == 0  # bad requests never reach the model or the counter


def test_32_invalid_requests_do_not_use_up_the_call_budget():
    svc = make(Scripted("a [1]"), max_calls=1)
    err(svc.answer, "q", [99])
    assert svc.answer("q", [1])["cited"] == [1]


class Stub:
    """Stands in for anthropic.Anthropic: records messages.create kwargs."""

    def __init__(self, exc=None, content=None, stop_reason="end_turn"):
        self.kwargs, self.exc, self.stop_reason = None, exc, stop_reason
        self.content = content if content is not None else [
            Block("thinking", ""), Block("text", "RAG looks up passages [2].")]  # the thinking block must be skipped
        self.messages = self
        self.calls = 0

    def create(self, **kw):
        self.kwargs, self.calls = kw, self.calls + 1
        if self.exc:
            raise self.exc
        return type("R", (), {"content": self.content, "stop_reason": self.stop_reason})()


class Block:
    def __init__(self, type, text):
        self.type, self.text = type, text


def test_33_anthropic_answerer_request_shape():
    stub = Stub()
    ans = AnthropicAnswerer(stub, "claude-haiku-5-5")
    assert ans.model == "claude-haiku-5-5"
    out = ans.answer("What is RAG?", [(2, "Chunk two text."), (5, "Chunk five text.")])
    assert out == "RAG looks up passages [2]."
    k = stub.kwargs
    assert k["model"] == "claude-haiku-5-5" and 0 < k["max_tokens"] <= 1000
    assert "[n]" in k["system"] and "two sentences" in k["system"]
    prompt = k["messages"][0]["content"]
    assert "[2] Chunk two text." in prompt and "[5] Chunk five text." in prompt and "What is RAG?" in prompt
    assert "temperature" not in k  # Haiku 5.5 rejects sampling parameters
    assert k["thinking"] == {"type": "disabled"}


def test_33_client_exception_becomes_502():
    svc = make(AnthropicAnswerer(Stub(RuntimeError("boom")), "claude-haiku-5-5"))
    assert err(svc.answer, "q", [1]) == (502, "The answer model did not respond. Try again.")


@pytest.mark.parametrize("stub", [
    Stub(content=[], stop_reason="refusal"),
    Stub(content=[Block("thinking", "hmm")]),  # thinking only, no text
    Stub(content=[Block("text", "  ")]),
])
def test_33_refusal_or_empty_reply_becomes_502(stub):
    svc = make(AnthropicAnswerer(stub, "claude-haiku-5-5"))
    assert err(svc.answer, "q", [1]) == (502, "The answer model did not respond. Try again.")


def test_failed_call_still_counts_toward_limit():
    stub = Stub(RuntimeError("boom"))
    svc = make(AnthropicAnswerer(stub, "m"), max_calls=1)
    assert err(svc.answer, "q", [1])[0] == 502
    assert err(svc.answer, "q", [1])[0] == 429 and stub.calls == 1


def test_duplicate_ids_are_sent_once_and_do_not_count_toward_the_cap_of_ten():
    seen = []

    class Spy(Scripted):
        def answer(self, query, chunks):
            seen.append(chunks)
            return "ok"

    svc = make(Spy("ok"))
    svc.answer("q", [1, 1])
    svc.answer("q", [1] * 11)
    assert [len(c) for c in seen] == [1, 1]


def test_answer_query_is_capped_like_search():
    svc = make(Scripted("x"))
    assert err(svc.answer, "q" * 1001, [1]) == (400, "Question is too long: 1,001 characters. The limit is 1,000.")


# Startup: a set key must be checked, because anthropic.Anthropic() never validates it.
@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value")
    monkeypatch.delenv("ANSWER_MODEL", raising=False)


def fake_client(monkeypatch, retrieve):
    import anthropic

    class C:
        models = type("M", (), {"retrieve": staticmethod(retrieve)})()

    monkeypatch.setattr(anthropic, "Anthropic", lambda: C())


def test_startup_checks_key_and_model_with_models_retrieve(key, monkeypatch):
    from app.__main__ import build_answerer

    asked = []
    fake_client(monkeypatch, lambda m: asked.append(m))
    a = build_answerer()
    assert a.model == "claude-haiku-5-5" and asked == ["claude-haiku-5-5"]


def test_startup_exits_clearly_on_bad_key_model_or_network(key, monkeypatch):
    import types

    import anthropic

    from app.__main__ import build_answerer

    resp = types.SimpleNamespace(status_code=401, headers={}, request=None)
    for exc in (anthropic.AuthenticationError("bad key sk-secret-value", response=resp, body=None),
                anthropic.NotFoundError("no such model", response=types.SimpleNamespace(status_code=404, headers={}, request=None), body=None),
                anthropic.APIConnectionError(request=None)):
        def boom(m, exc=exc):
            raise exc

        fake_client(monkeypatch, boom)
        with pytest.raises(SystemExit) as e:
            build_answerer()
        msg = str(e.value)
        assert "Anthropic" in msg and "sk-secret-value" not in msg
