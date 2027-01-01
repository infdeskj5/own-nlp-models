"""
Dictionary words whose reading is often wrong in context, mined from training data (never from the test).

A word of CC-CEDICT with one reading gives that reading to all its characters when a segmenter returns it
(the app's dictionary step). This script looks for every such word, of 2+ characters, as a substring of the
training sentences of own-g2p-fine (CPP train + AISHELL-3 train, and their dev), and counts the occurrences
whose labelled characters the dictionary reads wrong. A word is listed when

  wrong >= --min-wrong  and  wrong / occurrences >= --min-rate

(defaults 3 and 0.10, chosen before looking at any test result). For the listed words the pipeline lets the
polyphone model read each character (--dict-policy words).

  python -m onlp.mine_words --data ../own-g2p-fine/build/data/train.jsonl ../own-g2p-fine/build/data/dev.jsonl
      -> data/model_words.tsv (word, occurrences, wrong, rate, dictionary reading, most common gold, example)
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .common import ROOT
from .pipeline import canon, load_cedict, ok

OUT = ROOT / "data" / "model_words.tsv"


def single_reading_words(ced, max_len=4):
    """CC-CEDICT words of 2..max_len characters with one reading: {word: [reading per character]}."""
    return {w: R[0] for w, R in ced.items() if 2 <= len(w) <= max_len and len(R) == 1}


def read_rows(paths):
    """(text, {index: reading}) of own-g2p-fine jsonl files, test rows left out."""
    rows = []
    for path in paths:
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r["id"].split("/")[1] in ("test",):
                continue
            rows.append((r["text"], {i: canon(p) for i, p in r["labels"]}))
    return rows


def count(rows, words, max_len=4):
    """Every occurrence of a word (as a substring) with a labelled character inside, and those whose labelled
    characters the dictionary reads wrong: (occurrences, wrong, gold readings of the wrong ones, an example)."""
    occ, wrong = Counter(), Counter()
    golds, example = defaultdict(Counter), {}
    for t, lab in rows:
        if not lab:
            continue
        for n in range(2, max_len + 1):
            for s in range(len(t) - n + 1):
                w = t[s:s + n]
                r = words.get(w)
                if r is None:
                    continue
                inside = [(i - s, p) for i, p in lab.items() if s <= i < s + n]
                if not inside:
                    continue
                occ[w] += 1
                bad = [(k, p) for k, p in inside if not ok(r[k], [p])]
                if bad:
                    wrong[w] += 1
                    k, p = bad[0]
                    golds[w][f"{w[k]} {p}"] += 1
                    example.setdefault(w, t)
    return occ, wrong, golds, example


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="own-g2p-fine build/data/*.jsonl (train, dev)")
    ap.add_argument("--min-wrong", type=int, default=3)
    ap.add_argument("--min-rate", type=float, default=0.10)
    ap.add_argument("--max-len", type=int, default=4)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    ced, ced_hash = load_cedict()
    words = single_reading_words(ced, a.max_len)
    rows = read_rows(a.data)
    occ, wrong, golds, example = count(rows, words, a.max_len)

    keep = [w for w in wrong if wrong[w] >= a.min_wrong and wrong[w] / occ[w] >= a.min_rate]
    keep.sort(key=lambda w: (-wrong[w], w))
    L = ["word\toccurrences\twrong\trate\tdictionary\tgold (most common)\texample"]
    for w in keep:
        L.append(f"{w}\t{occ[w]}\t{wrong[w]}\t{wrong[w] / occ[w]:.2f}\t{' '.join(words[w])}\t"
                 f"{golds[w].most_common(1)[0][0]}\t{example[w]}")
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{len(rows)} sentences, CC-CEDICT {ced_hash[:16]}; {len(keep)} words "
          f"(wrong >= {a.min_wrong}, rate >= {a.min_rate}) -> {a.out}")
    for line in L[1:41]:
        print(line[:160])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
