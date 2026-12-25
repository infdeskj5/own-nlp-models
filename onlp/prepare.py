#!/usr/bin/env python3
"""
Downloads the pinned sources and writes build/data:

  train.jsonl, dev.jsonl         {"src", "text", "words"?, "upos"?, "xpos"?, "ents"?}, cut to <= 126 characters
  test_<src>.jsonl               whole sentences, same fields
  labels.json                    {task: [tag, ...]} (order = the head's output columns)
  stats.md                       counts

Sources (see common.py): SIGHAN 2005 PKU and MSR (word splitting; research use), UD Chinese GSDSimp (words,
UPOS, XPOS; CC BY-SA 4.0), MSRA NER (SIGHAN 2006; persons, places, organisations; licence unknown).
PKU, MSR and MSRA have no dev split: 2% of their training sentences, chosen by hash, are held out.
"""

import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

from .common import (BMES, MSRA_TAGS, MSRA_URL, SIGHAN_URL, SOURCE_TASKS, UD_URL, fetch, log, spans_from_bio, split_row,
                     targets, write_jsonl)


def held_out(text, percent=2):
    return int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 100 < percent


def sighan_rows(zip_path, name, member):
    with zipfile.ZipFile(zip_path) as z:
        raw = z.read(f"icwb2-data/{member}").decode("utf-8-sig")
    rows = []
    for line in raw.splitlines():
        words = line.split()
        if words:
            rows.append({"src": name, "text": "".join(words), "words": words})
    return rows


def ud_rows(path):
    rows, words, upos, xpos = [], [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines() + [""]:
        if not line.strip():
            if words:
                rows.append({"src": "ud", "text": "".join(words), "words": words, "upos": upos, "xpos": xpos})
            words, upos, xpos = [], [], []
            continue
        if line.startswith("#"):
            continue
        cols = line.split("\t")
        if not cols[0].isdigit():  # multiword ranges (1-2) and empty nodes (1.1)
            continue
        form = "".join(cols[1].split())
        if form:
            words.append(form)
            upos.append(cols[3])
            xpos.append(cols[4])
    return rows


def msra_rows(path):
    import pyarrow.parquet as pq
    rows = []
    for r in pq.read_table(path).to_pylist():
        chars, tags = r["tokens"], [MSRA_TAGS[t] for t in r["ner_tags"]]
        keep = [k for k, c in enumerate(chars) if len(c) == 1 and not c.isspace()]
        chars, tags = [chars[k] for k in keep], [tags[k] for k in keep]
        if not chars:
            continue
        rows.append({"src": "msra", "text": "".join(chars), "ents": [list(s) for s in spans_from_bio(tags)]})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default="build/sources")
    ap.add_argument("--out", default="build/data")
    ap.add_argument("--use", default="pku,msr,ud,msra", help="sources to include")
    a = ap.parse_args()
    src, out = Path(a.sources), Path(a.out)
    use = set(a.use.split(","))
    train, dev, tests = [], [], {}

    if use & {"pku", "msr"}:
        z = fetch(SIGHAN_URL, src / "icwb2-data.zip")
        for name in sorted(use & {"pku", "msr"}):
            rows = sighan_rows(z, name, f"training/{name}_training.utf8")
            train += [r for r in rows if not held_out(r["text"])]
            dev += [r for r in rows if held_out(r["text"])]
            tests[name] = sighan_rows(z, name, f"gold/{name}_test_gold.utf8")
    if "ud" in use:
        parts = {s: ud_rows(fetch(UD_URL.format(split=s), src / f"zh_gsdsimp-ud-{s}.conllu")) for s in ("train", "dev", "test")}
        train += parts["train"]
        dev += parts["dev"]
        tests["ud"] = parts["test"]
    if "msra" in use:
        rows = msra_rows(fetch(MSRA_URL.format(split="train"), src / "msra_train.parquet"))
        train += [r for r in rows if not held_out(r["text"])]
        dev += [r for r in rows if held_out(r["text"])]
        tests["msra"] = msra_rows(fetch(MSRA_URL.format(split="test"), src / "msra_test.parquet"))

    labels = {}
    for name in sorted(use):
        for task, field in SOURCE_TASKS[name].items():
            if field == "words":
                labels[task] = BMES
            elif field == "ents":
                labels[task] = MSRA_TAGS
            else:
                labels[task] = sorted({t for r in train + dev + tests[name] if r["src"] == name for t in r[field]})

    pieces = {"train": [p for r in train for p in split_row(r)], "dev": [p for r in dev for p in split_row(r)]}
    for split, rows in pieces.items():
        for r in rows:
            targets(r)  # checks lengths
        write_jsonl(out / f"{split}.jsonl", rows)
    for name, rows in tests.items():
        write_jsonl(out / f"test_{name}.jsonl", rows)
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")

    md = ["# Data", "", "| source | train pieces | train chars | dev pieces | test sentences | test chars |", "|---|---|---|---|---|---|"]
    for name in sorted(use):
        tr = [r for r in pieces["train"] if r["src"] == name]
        dv = [r for r in pieces["dev"] if r["src"] == name]
        te = tests[name]
        md.append(f"| {name} | {len(tr)} | {sum(len(r['text']) for r in tr)} | {len(dv)} | {len(te)} | {sum(len(r['text']) for r in te)} |")
    md += ["", "| task | labels |", "|---|---|"] + [f"| {t} | {len(v)}: {' '.join(v)} |" for t, v in labels.items()]
    ents = Counter(e[2] for r in pieces["train"] if r["src"] == "msra" for e in r["ents"])
    if ents:
        md += ["", "MSRA training entities: " + ", ".join(f"{t} {n}" for t, n in ents.most_common())]
    (out / "stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("\n".join(md))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
