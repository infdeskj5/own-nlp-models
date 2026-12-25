import numpy as np

from onlp.common import (MAX_CHARS, bio, bmes, cut_points, split_row, spans_from_bio, targets, words_from_bmes)
from onlp.evaluate import cws_scores, ner_scores
from onlp.infer import viterbi


def test_bmes_round_trip():
    words = ["我们", "在", "北京大学", "学习"]
    tags = bmes(words)
    assert tags == ["B", "E", "S", "B", "M", "M", "E", "B", "E"]
    assert words_from_bmes("".join(words), tags) == words


def test_bio_round_trip():
    ents = [(0, 3, "PER"), (4, 6, "LOC")]
    assert spans_from_bio(bio(8, ents)) == ents
    assert spans_from_bio(["I-LOC", "I-LOC", "O"]) == [(0, 2, "LOC")]


def test_cut_points():
    text = "一二三四五，" * 40
    cuts = cut_points(text)
    assert cuts[0] == 0 and cuts[-1] == len(text)
    assert all(0 < b - a <= MAX_CHARS for a, b in zip(cuts, cuts[1:]))
    assert all(text[c - 1] == "，" for c in cuts[1:-1])


def test_split_row_keeps_words_and_entities():
    words = ["中华人民共和国", "，"] * 30
    row = {"src": "ud", "text": "".join(words), "words": words, "upos": ["PROPN", "PUNCT"] * 30,
           "xpos": ["NNP", ","] * 30}
    parts = split_row(row)
    assert len(parts) > 1 and "".join(p["text"] for p in parts) == row["text"]
    for p in parts:
        assert "".join(p["words"]) == p["text"] and len(p["upos"]) == len(p["words"])
        targets(p)
    text = "北京" + "很好" * 100
    parts = split_row({"src": "msra", "text": text, "ents": [[0, 2, "LOC"], [124, 128, "ORG"]]})
    assert "".join(p["text"] for p in parts) == text
    assert parts[0]["ents"][0] == [0, 2, "LOC"]
    assert sum(len(p["ents"]) for p in parts) == 2


def test_viterbi_obeys_the_scheme():
    labels = ["B", "M", "E", "S"]
    scores = np.array([[0, 0, 5, 0], [0, 0, 5, 0], [5, 0, 0, 0]], dtype=np.float32)  # E E B: invalid
    path = viterbi(scores, labels)
    assert path[0] in "BS" and path[-1] in "ES"
    for p, c in zip(path, path[1:]):
        assert (c in "ME") if p in "BM" else (c in "BS")
    ner = ["O", "B-PER", "I-PER"]
    path = viterbi(np.array([[0, 0, 5], [0, 0, 5]], dtype=np.float32), ner)
    assert path[0] != "I-PER"


def test_scores():
    s = cws_scores([["我们", "去"]], [["我", "们", "去"]], known={"去"})
    assert round(s["R"], 2) == 50.0 and round(s["P"], 2) == 33.33 and s["OOV recall"] == 0
    n = ner_scores([[[0, 2, "LOC"]]], [[[0, 2, "LOC"], [3, 4, "PER"]]])
    assert n["R"] == 100 and n["P"] == 50
