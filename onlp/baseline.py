#!/usr/bin/env python3
"""
Scores LTP (HIT-SCIR, pip package `ltp`) on the same test sets and with the same scoring as our model:
word splitting on PKU, MSR and UD, entities on MSRA (LTP's Nh/Ns/Ni = PER/LOC/ORG). LTP's part-of-speech
tags (863 tagset) are not UD's, so they are not scored.

LTP splits words by its own standard, so its word scores on PKU/MSR/UD show how far that standard is from
each test set's, not only its accuracy. The text goes in the same pieces of at most 126 characters.

  build/baseline/report.md, build/baseline/scores.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

from .common import cut_points, log, read_jsonl
from .evaluate import cws_scores, known_words, markdown, ner_scores

TYPES = {"Nh": "PER", "Ns": "LOC", "Ni": "ORG"}


def field(o, name):
    return getattr(o, name) if hasattr(o, name) else o[name]


def char_span(words, ent, cursor=0):
    """
    LTP entity -> (start, end) in characters. Neural models give (tag, text, start word, end word); the legacy
    model gives (tag, text) only, which is then looked up in the sentence from `cursor` on (entities come in
    order).
    """
    text = ent[1]
    joined = "".join(words)
    if len(ent) >= 4:
        s, e = int(ent[2]), int(ent[3])
        offs, at = [], 0
        for w in words:
            offs.append(at)
            at += len(w)
        for a, b in ((s, e + 1), (s, e)):  # end inclusive, then exclusive
            if 0 <= a < b <= len(words) and "".join(words[a:b]) == text:
                return offs[a], offs[a] + len(text)
    k = joined.find(text, cursor)
    return (k, k + len(text)) if k >= 0 and text else None


def run(ltp, texts, want_ner, batch=32):
    """For each text: (words, [(start, end, type)])."""
    pieces = []
    for k, t in enumerate(texts):
        cuts = cut_points(t)
        pieces += [(k, a, t[a:b]) for a, b in zip(cuts, cuts[1:]) if b > a]
    words = [[] for _ in texts]
    ents = [[] for _ in texts]
    tasks = ["cws", "pos", "ner"] if want_ner else ["cws"]
    for i in range(0, len(pieces), batch):
        part = pieces[i:i + batch]
        o = ltp.pipeline([p[2] for p in part], tasks=tasks)
        cws = field(o, "cws")
        ner = field(o, "ner") if want_ner else [[] for _ in part]
        for (k, a, _), ws, es in zip(part, cws, ner):
            words[k] += list(ws)
            cursor = 0
            for e in es:
                t = TYPES.get(e[0])
                sp = char_span(list(ws), e, cursor)
                if t and sp:
                    ents[k].append([a + sp[0], a + sp[1], t])
                    cursor = sp[1]
    return words, ents


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--out", default="build/baseline")
    ap.add_argument("--models", default="LTP/small,LTP/legacy")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from importlib.metadata import version
    from ltp import LTP
    versions = {p: version(p) for p in ("ltp", "ltp-core", "ltp-extension", "torch", "transformers")
                if _installed(p)}
    log("versions:", versions)
    tests = {s: read_jsonl(data / f"test_{s}.jsonl", a.limit) for s in ("pku", "msr", "ud", "msra")
             if (data / f"test_{s}.jsonl").exists()}
    results, errors = {}, {}
    for name in a.models.split(","):
        try:
            t0 = time.time()
            ltp = LTP(name)
            res = {}
            for src, rows in tests.items():
                words, ents = run(ltp, [r["text"] for r in rows], want_ner=src == "msra")
                if src == "msra":
                    res["msra entities"] = ner_scores([r["ents"] for r in rows], ents)
                else:
                    res[f"{src} words"] = cws_scores([r["words"] for r in rows], words, known_words(data, src))
                log(name, src, json.dumps(res, ensure_ascii=False))
            res["_seconds"] = time.time() - t0
            results[name] = res
        except Exception as e:  # one model failing must not hide the other's scores
            import traceback
            traceback.print_exc()
            errors[name] = repr(e)
    secs = {n: r.pop("_seconds") for n, r in results.items()}
    md = ["# LTP on the own-nlp test sets", "", f"Versions: {versions}", "",
          "Time for all test sets on this runner: " + ", ".join(f"{n} {s / 60:.1f} min" for n, s in secs.items()), ""]
    if errors:
        md += ["Errors: " + "; ".join(f"{n}: {e}" for n, e in errors.items()), ""]
    md.append(markdown(results))
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    (out / "scores.json").write_text(json.dumps({"versions": versions, "results": results, "errors": errors},
                                                indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md))
    if not results:
        sys.exit("no model could be scored")


def _installed(p):
    from importlib.metadata import PackageNotFoundError, version
    try:
        version(p)
        return True
    except PackageNotFoundError:
        return False


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
