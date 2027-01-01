"""
Learned arbiter between a dictionary word and the polyphone model (score --dict-policy arbiter).

In the app a word that CC-CEDICT knows with one reading gives that reading to its characters. When the model
reads one of its polyphonic characters differently (with a reading the character has in CC-CEDICT), the arbiter
decides which of the two readings wins. It replaces the fixed list of data/model_words.tsv, which hands some
whole words to the model.

Features of a decision (fixed before anything was measured on a test):
  margin   log p(model's reading) - log p(dictionary's reading), the model's own probabilities (floor 1e-4)
  wrong    log-odds that the dictionary reads the word wrong in own-g2p-fine's training sentences:
           log((wrong + 0.5) / (right + 0.5)), counted as onlp/mine_words.py counts (data/arbiter_words.tsv)
  seen     log(1 + occurrences of the word in those sentences)
A logistic regression (L2 = 1 on the weights) fitted on own-g2p-fine's dev set only: CPP dev and the surname
dev sentences, which no model was trained on. The model's reading wins when the probability is above 0.5.
The word counts come from the training set, never from the dev set the regression is fitted on.

  python -m onlp.arbiter stats --data <own-g2p-fine>/build/data/train.jsonl        -> data/arbiter_words.tsv
  python -m onlp.arbiter fit --dev data/arbiter_dev.json.gz --words build/arb/words_jieba.json \\
      --g2p "build/arb/g2p_own-g2p-fine-v3b int8.json"                              -> data/arbiter.json
"""

import argparse
import gzip
import json
import math
import sys
from pathlib import Path

from .common import ROOT

STATS = ROOT / "data" / "arbiter_words.tsv"
CONFIG = ROOT / "data" / "arbiter.json"
FEATURES = ["margin", "wrong", "seen"]
FLOOR = 1e-4


def load_stats(path=STATS):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#") and not line.startswith("word\t"):
            w, occ, wrong = line.split("\t")[:3]
            out[w] = (int(occ), int(wrong))
    return out


def features(word, d, m, pr, stats):
    pm, pd = max(pr.get(m, 0.0), FLOOR), max(pr.get(d, 0.0), FLOOR)
    occ, wrong = stats.get(word, (0, 0))
    return [math.log(pm) - math.log(pd), math.log((wrong + 0.5) / (occ - wrong + 0.5)), math.log1p(occ)]


class Arbiter:
    def __init__(self, path=CONFIG):
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        self.bias, self.weights, self.threshold = cfg["bias"], cfg["weights"], cfg["threshold"]
        stats = Path(cfg["stats"])
        self.stats = load_stats(stats if stats.is_absolute() else ROOT / stats)

    def prob(self, word, d, m, pr):
        z = self.bias + sum(w * x for w, x in zip(self.weights, features(word, d, m, pr, self.stats)))
        return 1 / (1 + math.exp(-z))

    def model_wins(self, word, d, m, pr):
        return self.prob(word, d, m, pr) > self.threshold


def fit_logistic(X, y, l2=1.0, iters=50):
    """Newton's method; the bias is not penalised. Returns (bias, weights)."""
    import numpy as np
    X = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    y = np.asarray(y, float)
    w = np.zeros(X.shape[1])
    reg = np.eye(X.shape[1]) * l2
    reg[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + reg @ w
        H = X.T @ (X * (p * (1 - p))[:, None]) + reg
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return float(w[0]), [float(x) for x in w[1:]]


def events(dev, words, g2p, ced, stats):
    """Decisions on the dev set: a labelled polyphonic character inside a one-reading dictionary word that the
    model reads differently. y = 1 when the model's reading is right, 0 when the dictionary's is."""
    from .pipeline import ok
    with gzip.open(dev, "rt", encoding="utf-8") as f:
        d = json.load(f)
    texts = d["texts"]
    out = []
    for k, i, gold, _ in d["items"]:
        t = texts[k]
        if t not in words or t not in g2p:
            continue
        at = 0
        for w in words[t][0]:
            if at <= i < at + len(w):
                break
            at += len(w)
        R = ced.get(w)
        if len(w) < 2 or not R or len(R) != 1:
            continue
        c, dr = t[i], R[0][i - at]
        v = g2p[t]
        m, pr = v["r"][i], v["p"].get(str(i)) or v["p"].get(i) or {}
        if not m or m == dr or m not in [x[0] for x in ced.get(c, [])]:
            continue
        mr, drr = ok(m, gold), ok(dr, gold)
        if mr == drr:
            continue
        out.append({"text": t, "index": i, "word": w, "dict": dr, "model": m, "gold": gold, "y": int(mr),
                    "x": features(w, dr, m, pr, stats), "listed": False})
    return out


def part_stats(a):
    from .mine_words import count, read_rows, single_reading_words
    from .pipeline import load_cedict
    ced, ced_hash = load_cedict()
    words = single_reading_words(ced)
    rows = read_rows(a.data)
    occ, wrong, _, _ = count(rows, words)
    L = [f"# Occurrences of the one-reading CC-CEDICT words (2-4 characters, CC BY-SA 4.0, sha256 {ced_hash[:16]}) "
         f"with a labelled character inside, in {len(rows)} training sentences of own-g2p-fine, and those the "
         "dictionary reads wrong. Built by python -m onlp.arbiter stats.", "word\toccurrences\twrong"]
    L += [f"{w}\t{occ[w]}\t{wrong[w]}" for w in sorted(occ)]
    Path(a.out or STATS).write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(occ)} words, {sum(1 for w in occ if wrong[w])} with errors -> {a.out or STATS}")


def part_fit(a):
    import numpy as np
    from .pipeline import load_cedict
    ced, ced_hash = load_cedict()
    stats = load_stats(a.stats)
    words = json.loads(Path(a.words).read_text(encoding="utf-8"))
    g2p = json.loads(Path(a.g2p).read_text(encoding="utf-8"))
    listed = set()
    if a.model_words:
        listed = {x.split("\t")[0] for x in Path(a.model_words).read_text(encoding="utf-8").splitlines()[1:] if x.strip()}
    ev = events(a.dev, words, g2p, ced, stats)
    for e in ev:
        e["listed"] = e["word"] in listed
    X, y = [e["x"] for e in ev], [e["y"] for e in ev]
    if not ev or len(set(y)) < 2:
        sys.exit(f"{len(ev)} decisions on the dev set: too few to fit")
    bias, weights = fit_logistic(X, y, a.l2)

    # Out-of-fold estimate on the dev set (5 folds by sentence), against the fixed list and the other policies
    rng = np.random.default_rng(13)
    sents = sorted({e["text"] for e in ev})
    fold = {t: int(f) for t, f in zip(sents, rng.integers(0, 5, len(sents)))}
    oof = [0] * len(ev)
    for f in range(5):
        tr = [e for e in ev if fold[e["text"]] != f]
        if len({e["y"] for e in tr}) < 2:
            continue
        b, w = fit_logistic([e["x"] for e in tr], [e["y"] for e in tr], a.l2)
        for j, e in enumerate(ev):
            if fold[e["text"]] == f:
                oof[j] = int(b + sum(wi * xi for wi, xi in zip(w, e["x"])) > 0)

    def gain(choose):  # characters the policy fixes minus those it breaks, against the dictionary's reading
        return sum((1 if e["y"] else -1) for e, c in zip(ev, choose) if c)
    rows = {"dictionary always (app)": gain([0] * len(ev)),
            "fixed list (words)": gain([int(e["listed"]) for e in ev]),
            "model always (model)": gain([1] * len(ev)),
            "arbiter, out of fold": gain(oof)}
    cfg = {"features": FEATURES, "bias": bias, "weights": weights, "threshold": 0.5, "l2": a.l2,
           "stats": str(Path(a.stats).resolve().relative_to(ROOT)).replace("\\", "/") if Path(a.stats).resolve().is_relative_to(ROOT) else a.stats,
           "fitted_on": {"dev": Path(a.dev).name, "words": Path(a.words).name, "model": Path(a.g2p).stem[len("g2p_"):],
                         "decisions": len(ev), "model_right": int(sum(y)), "cedict_sha256": ced_hash[:16]},
           "dev_gain": rows}
    Path(a.out).write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(ev)} decisions on the dev set, the model right in {sum(y)}; bias {bias:.3f}, weights "
          + ", ".join(f"{n} {w:.3f}" for n, w in zip(FEATURES, weights)) + f" -> {a.out}")
    for k, v in rows.items():
        print(f"  {k}: {v:+d} characters against the dictionary")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["stats", "fit"])
    ap.add_argument("--data", nargs="+", help="stats: own-g2p-fine training jsonl files")
    ap.add_argument("--dev", default=str(ROOT / "data" / "arbiter_dev.json.gz"))
    ap.add_argument("--words", help="fit: words_*.json of the dev sentences (onlp.pipeline words --tests <dev>)")
    ap.add_argument("--g2p", help="fit: g2p_*.json of the dev sentences (onlp.pipeline g2p --tests <dev>)")
    ap.add_argument("--stats", default=str(STATS))
    ap.add_argument("--model-words", default=str(ROOT / "data" / "model_words.tsv"), help="fit: the fixed list, for the comparison")
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--out", help="stats: default data/arbiter_words.tsv; fit: default data/arbiter.json")
    a = ap.parse_args()
    if a.part == "fit":
        a.out = a.out or str(CONFIG)
    {"stats": part_stats, "fit": part_fit}[a.part](a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
