#!/usr/bin/env python3
"""
The joint experiment: own-g2p-model's reading head on the own-nlp encoder, one model for word splitting,
part of speech, entities and polyphone readings.

  prepare <own-g2p build/data>   own-g2p's data (python -m g2p.prepare of infdeskj5/own-g2p-model) as own-nlp rows:
                                 build/data/g2p_train.jsonl, g2p_dev.jsonl, test_g2p_everyday.jsonl, test_g2p_cpp.jsonl,
                                 readings.json, cpp_polyphones.txt, and the "reading" head in labels.json
  init <checkpoint folder>...    the starting weights: the average of the given own-g2p checkpoints (best.pt and the
                                 model of state.pt of each; own-g2p v5 is the average of these four for runs
                                 51037537644 and 51279653877) -> build/g2p_init/{weights.pt, config.json, vocab.txt}
  reference <own-g2p infer.py> <pack>:<model>...
                                 scores released own-g2p packs on the same reading tests and appends them, next to
                                 the joint model's scores (build/release/pack/manifest.json), to build/release/report.md

Rows: {"src": "g2p", "text", "reading": [[index, reading]]}. Training and dev sentences longer than 126
characters are cut into windows as own-g2p does (each label goes to the window where it sits most centrally);
test rows keep the whole sentence and gold readings "a|b" when both are right.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from .common import MAX_CHARS, ROOT, log, read_jsonl, write_jsonl

DATA = ROOT / "build" / "data"
INIT = ROOT / "build" / "g2p_init"


def windows(text, labels):
    """own-g2p's g2p.common.windows."""
    if len(text) <= MAX_CHARS:
        return [(0, text, labels)]
    stride = MAX_CHARS * 3 // 4
    starts = list(range(0, len(text) - MAX_CHARS, stride)) + [len(text) - MAX_CHARS]
    pieces = {s: [] for s in starts}
    for i, p in labels:
        best = max(starts, key=lambda s: min(i - s, s + MAX_CHARS - 1 - i) if s <= i < s + MAX_CHARS else -1)
        pieces[best].append([i - best, p])
    return [(s, text[s:s + MAX_CHARS], pieces[s]) for s in starts if pieces[s]]


def part_prepare(a):
    src, out = Path(a.src), Path(a.data)
    labels = (src / "labels.txt").read_text(encoding="utf-8").split()
    for name, dest, cut in (("train", "g2p_train", True), ("dev", "g2p_dev", True),
                            ("test_everyday", "test_g2p_everyday", False), ("test_cpp", "test_g2p_cpp", False)):
        rows = []
        for r in read_jsonl(src / f"{name}.jsonl"):
            if cut:
                rows += [{"src": "g2p", "text": t, "reading": ls} for _, t, ls in windows(r["text"], r["labels"])]
            else:
                rows.append({"src": "g2p", "text": r["text"], "reading": r["labels"]})
        write_jsonl(out / f"{dest}.jsonl", rows)
        log(f"{dest}: {len(rows)} rows, {sum(len(r['reading']) for r in rows)} labels")
    shutil.copy(src / "readings.json", out / "readings.json")
    shutil.copy(src / "cpp_polyphones.txt", out / "cpp_polyphones.txt")
    lj = json.loads((out / "labels.json").read_text(encoding="utf-8"))
    lj["reading"] = labels
    (out / "labels.json").write_text(json.dumps(lj, ensure_ascii=False, indent=1), encoding="utf-8")


def part_init(a):
    import torch
    states, first = [], None
    for folder in map(Path, a.checkpoints):
        first = first or folder
        for f in ("best.pt", "state.pt"):
            s = torch.load(folder / f, map_location="cpu", weights_only=True)
            states.append(s["model"] if "optimizer" in s else s)
            log(f"weights: {folder / f}")
    avg = {k: sum(s[k].float() for s in states) / len(states) if states[0][k].is_floating_point() else states[0][k]
           for k in states[0]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(avg, out / "weights.pt")
    for f in ("config.json", "vocab.txt", "labels.txt", "readings.json"):
        shutil.copy(first / f, out / f)
    data_labels = json.loads((Path(a.data) / "labels.json").read_text(encoding="utf-8")).get("reading")
    if data_labels is not None:
        assert data_labels == (out / "labels.txt").read_text(encoding="utf-8").split(), \
            "the checkpoints' reading list differs from the data's"
    log(f"average of {len(states)} weights -> {out / 'weights.pt'}")


def part_reference(a):
    import importlib.util
    from .evaluate import markdown, reading_scores
    spec = importlib.util.spec_from_file_location("own_g2p_infer", a.infer)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    manifest = json.loads((Path(a.release) / "pack" / "manifest.json").read_text(encoding="utf-8"))
    results = {k: {t: v for t, v in r.items() if "readings" in t} for k, r in manifest["scores"].items()}
    for spec_ in a.packs:
        folder, model = spec_.split(":")
        g = mod.G2P(folder, model)
        results[f"own-g2p {Path(folder).name} {model}"] = reading_scores(g.readings_of, a.data, a.limit)
    md = ["", "## Polyphone readings: joint model against own-g2p (same tests, same gold)", "",
          "own-g2p-model's tests and gold. exact / lenient (neutral tone ignored), all polyphones, CPP's 623, the others.", "",
          markdown(results)]
    with open(Path(a.release) / "report.md", "a", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="part", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("src")
    p.add_argument("--data", default=str(DATA))
    i = sub.add_parser("init")
    i.add_argument("checkpoints", nargs="+")
    i.add_argument("--out", default=str(INIT))
    i.add_argument("--data", default=str(DATA))
    r = sub.add_parser("reference")
    r.add_argument("infer", help="g2p/infer.py of own-g2p-model")
    r.add_argument("packs", nargs="+", help="folder:model file, e.g. build/own-g2p-v5:model.int8.onnx")
    r.add_argument("--data", default=str(DATA))
    r.add_argument("--release", default=str(ROOT / "build" / "release"))
    r.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"prepare": part_prepare, "init": part_init, "reference": part_reference}[a.part](a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
