#!/usr/bin/env python3
"""
Scores on the test sets of build/data:

  pku, msr, ud   word splitting: precision, recall, F1 of words, recall of words unseen in training (OOV)
  ud             part of speech: accuracy on the gold words (UPOS, XPOS); F1 of (word, UPOS) with our own words
  msra           entities: precision, recall, F1 (exact span and type), F1 by type

The scoring functions take plain lists, so baseline.py scores other systems (LTP) the same way.
"""

from collections import Counter
from pathlib import Path

from .common import offsets, read_jsonl


def prf(gold, pred):
    """gold, pred: lists (one per sentence) of sets of hashable items."""
    g = sum(len(x) for x in gold)
    p = sum(len(x) for x in pred)
    ok = sum(len(a & b) for a, b in zip(gold, pred))
    P, R = ok / max(1, p), ok / max(1, g)
    return {"P": 100 * P, "R": 100 * R, "F1": 100 * (2 * P * R / max(1e-9, P + R))}


def cws_scores(gold_words, pred_words, known=None):
    gold = [set(offsets(w)) for w in gold_words]
    pred = [set(offsets(w)) for w in pred_words]
    out = prf(gold, pred)
    if known is not None:
        oov = [{sp for sp, w in zip(offsets(ws), ws) if w not in known} for ws in gold_words]
        n = sum(len(x) for x in oov)
        out["OOV recall"] = 100 * sum(len(a & b) for a, b in zip(oov, pred)) / max(1, n)
        out["OOV rate"] = 100 * n / max(1, sum(len(x) for x in gold))
    return out


def ner_scores(gold_ents, pred_ents):
    gold = [{tuple(e) for e in x} for x in gold_ents]
    pred = [{tuple(e) for e in x} for x in pred_ents]
    out = prf(gold, pred)
    for t in sorted({e[2] for x in gold for e in x}):
        out[f"F1 {t}"] = prf([{e for e in x if e[2] == t} for x in gold], [{e for e in x if e[2] == t} for x in pred])["F1"]
    return out


def known_words(data, src):
    return {w for r in read_jsonl(Path(data) / "train.jsonl") + read_jsonl(Path(data) / "dev.jsonl")
            if r["src"] == src for w in r.get("words", [])}


def right(p, gold, lenient):
    """own-g2p's check: gold may be "a|b"; lenient ignores a neutral tone on either side."""
    golds = gold.split("|")
    return p in golds or (lenient and p is not None and any(p[:-1] == g[:-1] and "5" in (p[-1], g[-1]) for g in golds))


def reading_scores(readings_of, data, limit=0):
    """own-g2p's tests (test_g2p_everyday, test_g2p_cpp): % right, exact and neutral tone ignored, for all
    polyphones and for CPP's 623 and the others. readings_of: texts -> readings per character."""
    data = Path(data)
    cpp = set((data / "cpp_polyphones.txt").read_text(encoding="utf-8").strip())
    out = {}
    for name, label in (("test_g2p_everyday", "everyday readings"), ("test_g2p_cpp", "CPP test readings")):
        path = data / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = read_jsonl(path, limit)
        preds = readings_of([r["text"] for r in rows])
        items = [(r["text"][i], gold, p[i]) for r, p in zip(rows, preds) for i, gold in r["reading"]]
        res = {}
        for g, xs in (("all", items), ("CPP", [x for x in items if x[0] in cpp]), ("other", [x for x in items if x[0] not in cpp])):
            if xs:
                res[f"{g} exact"] = 100 * sum(right(x[2], x[1], False) for x in xs) / len(xs)
                res[f"{g} lenient"] = 100 * sum(right(x[2], x[1], True) for x in xs) / len(xs)
                res[f"{g} n"] = len(xs)
        out[label] = res
    return out


def score(analyzer, data, limit=0, batch=32):
    """{test: {metric: value}} for an onlp Analyzer."""
    data = Path(data)
    out = {}
    for src in ("pku", "msr", "ud", "msra"):
        path = data / f"test_{src}.jsonl"
        if not path.exists():
            continue
        rows = read_jsonl(path, limit)
        texts = [r["text"] for r in rows]
        scores = analyzer.scores_of(texts, batch)
        if src in ("pku", "msr", "ud"):
            pred = [analyzer.words(t, s, src) for t, s in zip(texts, scores)]
            out[f"{src} words"] = cws_scores([r["words"] for r in rows], pred, known_words(data, src))
        if src == "ud":
            res = {}
            for tagset, field in (("upos_ud", "upos"), ("xpos_ud", "xpos")):
                tags = [analyzer.pos(r["words"], s, tagset) for r, s in zip(rows, scores)]
                c = Counter(a == b for r, t in zip(rows, tags) for a, b in zip(r[field], t))
                res[f"{field.upper()} acc (gold words)"] = 100 * c[True] / max(1, sum(c.values()))
            words = [analyzer.words(t, s, "ud") for t, s in zip(texts, scores)]
            tags = [analyzer.pos(w, s, "upos_ud") for w, s in zip(words, scores)]
            gold = [set(zip(offsets(r["words"]), r["upos"])) for r in rows]
            pred = [set(zip(offsets(w), t)) for w, t in zip(words, tags)]
            res["word+UPOS F1"] = prf(gold, pred)["F1"]
            out["ud part of speech"] = res
        if src == "msra":
            pred = [[list(e) for e in analyzer.entities(t, s)] for t, s in zip(texts, scores)]
            out["msra entities"] = ner_scores([r["ents"] for r in rows], pred)
    if getattr(analyzer, "readings", None):
        out.update(reading_scores(analyzer.readings_of, data, limit))
    return out


def markdown(results):
    """results: {system: {test: {metric: value}}} -> one table per test."""
    tests = []
    for r in results.values():
        tests += [t for t in r if t not in tests]
    md = []
    for t in tests:
        metrics = []
        for r in results.values():
            metrics += [m for m in r.get(t, {}) if m not in metrics]
        md += [f"### {t}", "", "| system | " + " | ".join(metrics) + " |", "|---" * (len(metrics) + 1) + "|"]
        for name, r in results.items():
            if t in r:
                md.append(f"| {name} | " + " | ".join(f"{r[t][m]:.2f}" if m in r[t] else "" for m in metrics) + " |")
        md.append("")
    return "\n".join(md)
