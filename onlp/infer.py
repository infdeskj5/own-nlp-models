"""
Reference runtime (numpy + onnxruntime), the steps the app repeats in Kotlin:

  1. split the text into pieces of at most 126 characters (after punctuation when possible);
  2. ids = [CLS], the vocab.txt line of each lower-cased character ([UNK] if absent), [SEP];
  3. one model call gives every head's scores; row k+1 belongs to character k;
  4. words: Viterbi over the BMES scores of the chosen standard (B/M must be followed by M/E, E/S by B/S);
  5. part of speech of a word: the tag with the highest mean score over the word's characters
     (works for words of a user dictionary too);
  6. entities: Viterbi over BIO (I-X only after B-X or I-X);
  7. readings (joint model only, output "reading"): a character with one reading in readings.json takes it;
     with 2+, the highest score among the columns of its readings (as own-g2p).
"""

import json
from pathlib import Path

import numpy as np

from .common import Vocab, cut_points, offsets, spans_from_bio, words_from_bmes


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def allowed_transitions(labels):
    """(start [k], transition [k, k], end [k]) of booleans for a BMES or BIO label list."""
    k = len(labels)
    start, trans, end = np.ones(k, bool), np.ones((k, k), bool), np.ones(k, bool)
    if set(labels) == {"B", "M", "E", "S"}:
        for i, p in enumerate(labels):
            for j, c in enumerate(labels):
                trans[i, j] = (c in "ME") if p in "BM" else (c in "BS")
            start[i] = p in "BS"
            end[i] = p in "ES"
    else:
        for j, c in enumerate(labels):
            if c.startswith("I-"):
                start[j] = False
                for i, p in enumerate(labels):
                    trans[i, j] = p in ("B-" + c[2:], "I-" + c[2:])
    return start, trans, end


def viterbi(scores, labels):
    """Best label sequence under the scheme's constraints (scores: [n, k] logits)."""
    n = len(scores)
    if n == 0:
        return []
    start, trans, end = allowed_transitions(labels)
    lp = log_softmax(scores.astype(np.float64))
    neg = -1e9
    t = np.where(trans, 0.0, neg)
    best = lp[0] + np.where(start, 0.0, neg)
    back = np.zeros((n, len(labels)), dtype=np.int64)
    for i in range(1, n):
        cand = best[:, None] + t
        back[i] = cand.argmax(0)
        best = cand.max(0) + lp[i]
    best = best + np.where(end, 0.0, neg)
    path = [int(best.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    return [labels[k] for k in reversed(path)]


class Analyzer:
    def __init__(self, pack, model="model.int8.onnx", threads=2):
        import onnxruntime as ort
        pack = Path(pack)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(pack / model), opts, providers=["CPUExecutionProvider"])
        outputs = [o.name for o in self.session.get_outputs()]
        self.tasks = [t for t in outputs if t != "reading"]  # tag heads; "reading" is read by readings_of
        self.vocab = Vocab.load(pack / "vocab.txt")
        self.labels = json.loads((pack / "labels.json").read_text(encoding="utf-8"))
        self.readings = None
        if "reading" in outputs:
            self.readings = json.loads((pack / "readings.json").read_text(encoding="utf-8"))
            col = {p: k for k, p in enumerate(self.labels["reading"])}
            self.columns = {c: np.array([col[p] for p in r]) for c, r in self.readings.items() if len(r) > 1}

    def scores_of(self, texts, batch=32):
        """For each text, {task: [len(text), labels]} scores."""
        pieces = []
        for k, t in enumerate(texts):
            cuts = cut_points(t)
            pieces += [(k, a, t[a:b]) for a, b in zip(cuts, cuts[1:]) if b > a]
        out = [{task: np.zeros((len(t), len(self.labels[task])), np.float32) for task in self.tasks} for t in texts]
        pieces.sort(key=lambda p: len(p[2]))
        for i in range(0, len(pieces), batch):
            part = pieces[i:i + batch]
            n = max(len(p[2]) for p in part) + 2
            ids = np.zeros((len(part), n), np.int64)
            att = np.zeros_like(ids)
            for b, (_, _, s) in enumerate(part):
                e = self.vocab.encode(s)
                ids[b, :len(e)] = e
                att[b, :len(e)] = 1
            res = self.session.run(self.tasks, {"input_ids": ids, "attention_mask": att})
            for task, r in zip(self.tasks, res):
                for b, (k, a, s) in enumerate(part):
                    out[k][task][a:a + len(s)] = r[b, 1:1 + len(s)]
        return out

    def readings_of(self, texts, batch=32, probs=False):
        """For each text, one reading per character (None where readings.json has none). probs: also, for each text,
        {position: {reading: probability}} (softmax over the character's readings) of the characters the model decides."""
        out, pieces, P = [], [], [{} for _ in texts]
        for k, t in enumerate(texts):
            one = [self.readings.get(c) for c in t]
            out.append([r[0] if r and len(r) == 1 else None for r in one])
            cuts = cut_points(t)
            pieces += [(k, a, t[a:b]) for a, b in zip(cuts, cuts[1:]) if b > a and any(c in self.columns for c in t[a:b])]
        pieces.sort(key=lambda p: len(p[2]))
        for i in range(0, len(pieces), batch):
            part = pieces[i:i + batch]
            n = max(len(p[2]) for p in part) + 2
            ids = np.zeros((len(part), n), np.int64)
            att = np.zeros_like(ids)
            for b, (_, _, s) in enumerate(part):
                e = self.vocab.encode(s)
                ids[b, :len(e)] = e
                att[b, :len(e)] = 1
            r = self.session.run(["reading"], {"input_ids": ids, "attention_mask": att})[0]
            for b, (k, a, s) in enumerate(part):
                for j, c in enumerate(s):
                    cols = self.columns.get(c)
                    if cols is not None:
                        z = r[b, j + 1, cols]
                        out[k][a + j] = self.labels["reading"][cols[int(z.argmax())]]
                        if probs:
                            e = np.exp(z - z.max())
                            P[k][a + j] = {p: round(float(x), 5) for p, x in zip(self.readings[c], e / e.sum())}
        return (out, P) if probs else out

    def words(self, text, scores, std="pku"):
        task = f"cws_{std}"
        return words_from_bmes(text, viterbi(scores[task], self.labels[task]))

    def pos(self, words, scores, tagset="upos_ud"):
        labels, s = self.labels[tagset], scores[tagset]
        return [labels[int(s[a:b].mean(0).argmax())] for a, b in offsets(words)]

    def entities(self, text, scores, task="ner_msra"):
        return [(a, b, t) for a, b, t in spans_from_bio(viterbi(scores[task], self.labels[task]))]

    def analyze(self, text, std="pku"):
        s = self.scores_of([text])[0]
        words = self.words(text, s, std)
        return {"words": words, "upos": self.pos(words, s, "upos_ud"), "xpos": self.pos(words, s, "xpos_ud"),
                "entities": [(text[a:b], t, a, b) for a, b, t in self.entities(text, s)]}
