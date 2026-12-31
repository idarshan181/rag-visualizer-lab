import pytest

from app.chunker import chunk_text

PROSE = " ".join(
    f"Sentence number {i} talks about retrieval, chunks and vectors in some detail."
    for i in range(1, 40)
)
MESSY = "\n\n  " + "\n\n".join([PROSE[:500], PROSE[500:1100], PROSE[1100:]]) + "   \n\n"
MSG = "Chunk overlap must be smaller than chunk size."


@pytest.mark.parametrize("size,overlap", [(50, 50), (300, 300), (100, 400)])
def test_01_overlap_not_smaller_than_size(size, overlap):
    with pytest.raises(ValueError, match=MSG):
        chunk_text("hello", size, overlap)


def test_01_message_is_exact():
    with pytest.raises(ValueError) as e:
        chunk_text("x", 50, 50)
    assert str(e.value) == MSG


def test_02_short_text_one_chunk():
    text = "A short text."
    [c] = chunk_text(text)
    assert (c.chunk_id, c.text, c.start, c.end) == (1, text, 0, len(text))


@pytest.mark.parametrize("stop", [". ", "? ", "! ", ".\n"])
def test_03_sentence_cut(stop):
    # spaces inside both sentences, so the space rule alone would cut elsewhere
    first = "alpha " * 11 + "end" + stop[0]  # 70 chars
    second = "bravo " * 12 + "the end."  # 80 chars
    chunks = chunk_text(first + stop[1] + second, 100, 0)
    assert chunks[0].text == first
    assert chunks[0].end == 70


def test_03_newline_cut():
    chunks = chunk_text("a" * 69 + "\n" + "b " * 40, 100, 0)
    assert chunks[0].text == "a" * 69
    assert chunks[0].end == 69


def test_03_last_separator_wins():
    for text in ("a" * 54 + ". " + "b" * 19 + "? " + "c" * 80, "a" * 54 + ". " + "b" * 19 + ". " + "c" * 80):
        assert chunk_text(text, 100, 0)[0].end == 76


def test_04_space_cut_past_half():
    # only separator is a space at index 60; nothing to cut on before half
    text = "x" * 60 + " " + "y" * 80
    chunks = chunk_text(text, 100, 0)
    assert chunks[0].text == "x" * 60
    assert chunks[0].end == 60


def test_04_separator_before_half_is_ignored():
    # a space at 20 is before half the window: cut falls at the window end
    text = "x" * 20 + " " + "y" * 200
    chunks = chunk_text(text, 100, 0)
    assert chunks[0].end == 100


def test_04_sentence_before_half_space_after():
    text = "x" * 29 + ". " + "y" * 39 + " " + "z" * 80
    chunks = chunk_text(text, 100, 0)
    assert chunks[0].end == 70
    assert chunks[0].text == text[:70]


@pytest.mark.parametrize("sep", [" ", "\n"])
def test_04_half_boundary_is_exclusive(sep):
    assert chunk_text("x" * 50 + sep + "y" * 100, 100, 0)[0].end == 100
    assert chunk_text("x" * 51 + sep + "y" * 100, 100, 0)[0].end == 51


def test_04_last_space_wins():
    assert chunk_text("x" * 55 + " " + "y" * 20 + " " + "z" * 100, 100, 0)[0].end == 76


def test_05_one_long_token():
    chunks = chunk_text("a" * 400, 100, 0)
    assert [len(c.text) for c in chunks] == [100, 100, 100, 100]


@pytest.mark.parametrize("text", [PROSE, MESSY, "  \n lead and trail   \n\n"])
def test_06_offsets_index_input(text):
    chunks = chunk_text(text, 100, 20)
    assert chunks
    for c in chunks:
        assert text[c.start : c.end] == c.text


def test_07_no_mid_word_start():
    chunks = chunk_text(PROSE, 100, 20)
    assert chunks
    for c in chunks:
        assert c.start == 0 or PROSE[c.start - 1].isspace()


def test_08_overlap_window():
    ch = chunk_text(PROSE, 100, 50)
    assert len(ch) > 3
    for a, b in zip(ch, ch[1:]):
        assert b.start < a.end
        assert a.end - b.start <= 50


def test_08_zero_overlap_no_repeat():
    ch = chunk_text(PROSE, 100, 0)
    assert len(ch) > 3
    for a, b in zip(ch, ch[1:]):
        assert b.start >= a.end


@pytest.mark.parametrize("text,size,overlap", [(PROSE, 100, 20), (MESSY, 100, 20), ("a" * 1000, 300, 50)])
def test_09_coverage(text, size, overlap):
    covered = set()
    chunks = chunk_text(text, size, overlap)
    assert chunks
    for c in chunks:
        covered.update(range(c.start, c.end))
    assert {i for i, ch in enumerate(text) if not ch.isspace()} <= covered


@pytest.mark.parametrize("text,size,overlap", [(PROSE, 100, 60), (PROSE, 100, 90), (MESSY, 100, 99), (PROSE, 50, 49), ("aa bb cc dd", 6, 5), ("aaaaaa bbbbbb cccccc", 10, 9)])
def test_10_starts_strictly_increase(text, size, overlap):
    ch = chunk_text(text, size, overlap)
    assert len(ch) > 1
    assert all(a.start < b.start for a, b in zip(ch, ch[1:]))


def test_10_high_overlap_exact_spans():
    ch = chunk_text("aaaaaa bbbbbb cccccc", 10, 9)
    assert [(c.start, c.end) for c in ch] == [(0, 6), (7, 13), (14, 20)]


def test_08_start_on_word_boundary_stays():
    assert chunk_text("aaaa bbbb cccc dddd eeee ffff gggg", 12, 4)[1].start == 5


def test_10_ids_starts_sizes_defaults():
    ch = chunk_text(PROSE, 100, 20)
    assert ch
    assert chunk_text.__defaults__ == (300, 50)
    assert [c.chunk_id for c in ch] == list(range(1, len(ch) + 1))
    assert all(a.start < b.start for a, b in zip(ch, ch[1:]))
    assert all(len(c.text) <= 100 for c in ch)
    assert chunk_text(PROSE) == chunk_text(PROSE, 300, 50)
    assert all(len(c.text) <= 300 for c in chunk_text(PROSE))


@pytest.mark.parametrize("text", ["", "   ", "\n\t \n"])
def test_11_whitespace_only(text):
    assert chunk_text(text) == []


def test_11_empty_pieces_and_trailing_whitespace():
    assert [(c.chunk_id, c.text) for c in chunk_text("alpha." + " " * 250 + "omega.", 100, 0)] == [(1, "alpha."), (2, "omega.")]
    assert len(chunk_text("x" * 59 + ". " + "y" * 30 + " " * 40, 100, 0)) == 1
