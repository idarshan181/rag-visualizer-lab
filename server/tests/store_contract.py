# Shared Store contract: subclass, define make(), and the tests run on that adapter.
from app.ports import NewChunk, NewDocument


def doc(h="h1", text="alpha beta"):
    return NewDocument(h, text, 300, 50)


def pad(v):
    return list(v) + [0.0] * (384 - len(v))  # PgStore's column is vector(384)


def chunks(*vectors):
    return [NewChunk(i + 1, f"chunk {i + 1}", 0, 5, pad(v)) for i, v in enumerate(vectors)]


class StoreContract:
    def make(self):
        raise NotImplementedError

    def test_empty_store(self):
        s = self.make()
        assert s.ping() is True
        assert s.current_document() is None and s.find_document("h1") is None
        assert s.count_chunks() == 0 and s.search(pad([1.0, 0.0]), 3) == []

    def test_replace_returns_stored_document_with_chunks(self):
        s = self.make()
        stored, replaced = s.replace_document(doc(), chunks([1, 0], [0, 1]))
        assert replaced == 0 and stored.hash == "h1" and stored.text == "alpha beta"
        assert [c.chunk_id for c in stored.chunks] == [1, 2]
        assert s.find_document("h1").id == stored.id == s.current_document().id
        assert s.find_document("other") is None and s.count_chunks() == 2

    def test_replace_keeps_only_the_new_document(self):
        s = self.make()
        first, _ = s.replace_document(doc("h1"), chunks([1, 0], [0, 1], [1, 1]))
        second, replaced = s.replace_document(doc("h2"), chunks([1, 0]))
        assert replaced == 3 and second.id != first.id
        assert s.count_chunks() == 1 and s.find_document("h1") is None

    def test_search_best_first_limited_to_top_k(self):
        s = self.make()
        s.replace_document(doc(), chunks([1, 0], [0.6, 0.8], [0, 1]))
        hits = s.search(pad([1.0, 0.0]), 2)
        assert [h.chunk_id for h in hits] == [1, 2]
        assert hits[0].similarity == 1.0 or abs(hits[0].similarity - 1.0) < 1e-6
        assert abs(hits[1].similarity - 0.6) < 1e-6 and hits[0].content == "chunk 1"

    def test_stats_counts_chunks(self):
        s = self.make()
        s.replace_document(doc(), chunks([1, 0], [0, 1]))
        st = s.stats()
        assert st.connected is True and st.total_chunks == 2

    def test_reset_returns_deleted_rows_and_empties(self):
        s = self.make()
        s.replace_document(doc(), chunks([1, 0], [0, 1]))
        assert s.reset() == 2
        assert s.current_document() is None and s.count_chunks() == 0 and s.reset() == 0
