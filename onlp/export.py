#!/usr/bin/env python3
"""
best.pt -> ONNX fp32, fp16 and int8, checks them against PyTorch and against fp32, scores fp32 and int8
on the test sets (fp16 gives fp32's answers) and writes the release pack.

  build/release/pack/        model.onnx, model.fp16.onnx, model.int8.onnx, vocab.txt, labels.json, manifest.json, README.md
  build/release/own-nlp-int8.zip, own-nlp-fp16.zip, own-nlp-fp32.zip
  build/release/report.md    scores
"""

import argparse
import json
import os
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .common import Vocab, log, read_jsonl, sha256
from .evaluate import markdown, score
from .infer import Analyzer
from .model import from_config

PACK_README = """# own-nlp: word splitting, part of speech, entities

Input: `input_ids`, `attention_mask`, int64 [batch, length]. `input_ids` = [CLS]=2, the id of every
character (its line in vocab.txt, lower-cased; unknown -> [UNK]=1), [SEP]=3. At most 126 characters per
call: split longer text, after punctuation when possible. Same input as own-g2p.

Outputs, float32 [batch, length, tags], one per head (tags in labels.json); row k+1 is character k:

- `cws_pku`, `cws_msr`, `cws_ud`: word splitting, BMES, by the PKU, MSR or UD (CTB-like) standard.
  Decode with Viterbi (B/M are followed by M/E; E/S by B/S; start B/S; end E/S).
- `upos_ud` (17 universal tags), `xpos_ud` (CTB-like tags): part of speech. Tag of a word = highest mean
  score over its characters.
- `ner_msra`: BIO persons (PER), places (LOC), organisations (ORG). Viterbi: I-X only after B-X or I-X.

A joint model (onlp/g2pjoint.py) has one more output, `reading` [batch, length, readings of labels.json]:
a character with one reading in readings.json takes it; with 2+, the highest score among its readings' columns.

`onlp/infer.py` is the reference implementation.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="build/train")
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--out", default="build/release")
    ap.add_argument("--limit", type=int, default=0, help="test sentences per set (smoke test)")
    ap.add_argument("--int8-keep-layers", default="0", help="encoder layers left fp32 in the int8 model, e.g. 0 or 0,1")
    a = ap.parse_args()
    work, out = Path(a.work), Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    pack = out / "pack"
    pack.mkdir(parents=True)

    config = json.loads((work / "config.json").read_text(encoding="utf-8"))
    tasks = [t for t, _ in config["tasks"]]
    model = from_config(config, attn_implementation="eager")
    model.load_state_dict(torch.load(work / "best.pt", map_location="cpu", weights_only=True))
    model.eval()
    history, finished = [], (work / "done").exists()
    if (work / "state.pt").exists():
        history = torch.load(work / "state.pt", map_location="cpu", weights_only=True)["history"]
    if not finished:
        log("WARNING: training did not reach its last step")

    for f in ("vocab.txt", "labels.json", "readings.json"):
        if (work / f).exists():
            shutil.copy(work / f, pack / f)
    vocab = Vocab.load(pack / "vocab.txt")
    example = torch.tensor([vocab.encode("我们还得再等一会儿")])
    onnx_path = pack / "model.onnx"
    axes = {"input_ids": {0: "batch", 1: "length"}, "attention_mask": {0: "batch", 1: "length"}}
    axes.update({t: {0: "batch", 1: "length"} for t in tasks})
    torch.onnx.export(model, (example, torch.ones_like(example)), str(onnx_path), opset_version=17,
                      input_names=["input_ids", "attention_mask"], output_names=tasks, dynamic_axes=axes,
                      do_constant_folding=True, dynamo=False)

    # int8: per-channel weights with a 7-bit range (reduce_range, as in own-g2p v5), heads and the encoder
    # layers of --int8-keep-layers kept fp32 (onlp/quant.py: layer 0 is the most sensitive to int8).
    # fp16: weights stored as float16, computed in float32 (same answers as fp32, half the size).
    from .quant import compare, cpu_info, int8_exclusions, quantize, to_fp16
    keep = [int(x) for x in a.int8_keep_layers.split(",") if x.strip()]
    exclude = int8_exclusions(onnx_path, tasks, keep)
    quantize(onnx_path, pack / "model.int8.onnx", per_channel=True, reduce_range=True, const_b_only=False, exclude=exclude)
    log(f"int8: kept fp32: {exclude}")
    to_fp16(onnx_path, pack / "model.fp16.onnx")
    log("CPU:", cpu_info())

    import onnxruntime as ort
    texts = ["他还在银行工作。", "习近平在北京会见了联合国秘书长古特雷斯", "这个问题我们得好好想一想，不能着急。" * 3]
    for name in ("model.onnx", "model.fp16.onnx", "model.int8.onnx"):
        s = ort.InferenceSession(str(pack / name), providers=["CPUExecutionProvider"])
        for t in texts:
            ids = torch.tensor([vocab.encode(t)])
            with torch.inference_mode():
                ref = [x.numpy() for x in model(ids, torch.ones_like(ids))]
            got = s.run(tasks, {"input_ids": ids.numpy(), "attention_mask": np.ones_like(ids.numpy())})
            diff = max(float(np.abs(r - g).max()) for r, g in zip(ref, got))
            log(f"{name} vs PyTorch, {len(t)} chars: max |diff| {diff:.4f}")
            if name == "model.onnx":
                assert diff < 1e-2, "fp32 ONNX differs from PyTorch"

    # fp16 must give fp32's tags (>= 99.9% of characters of every head); int8 must where fp32 is confident
    # (top probability >= 0.9: >= 99.5%). int8 differs more on characters fp32 is unsure about, which is the
    # normal cost of int8, not a broken kernel. Reported, not fatal: a long training still publishes fp32.
    dev_texts = [r["text"] for r in read_jsonl(Path(a.data) / "dev.jsonl", 0 if not a.limit else 300)][:3000]
    threads = os.cpu_count() or 2
    f32, f16, i8 = (Analyzer(pack, m, threads) for m in ("model.onnx", "model.fp16.onnx", "model.int8.onnx"))
    ref = f32.scores_of(dev_texts)
    vs = {"fp16": compare(ref, f16.scores_of(dev_texts), f32, dev_texts),
          "int8": compare(ref, i8.scores_of(dev_texts), f32, dev_texts)}
    tag_tasks = f32.tasks
    if f32.readings:  # polyphone readings: same answer as fp32, % of the dev's characters with 2+ readings
        rf = f32.readings_of(dev_texts)
        for name, an in (("fp16", f16), ("int8", i8)):
            got = an.readings_of(dev_texts)
            pairs = [(x, y) for t, a_, b_ in zip(dev_texts, rf, got) for c, x, y in zip(t, a_, b_) if c in f32.columns]
            vs[name + " reading"] = 100 * sum(x == y for x, y in pairs) / max(1, len(pairs))
    fp16_ok = min(v["same tag %"] for k, v in vs["fp16"].items()) >= 99.9 and vs.get("fp16 reading", 100) >= 99.9
    int8_ok = min(v["same tag, confident %"] for v in vs["int8"].values()) >= 99.5
    log("vs fp32:", json.dumps(vs))
    if not fp16_ok:
        log("WARNING: fp16 differs from fp32; own-nlp-fp16.zip is left out")
    if not int8_ok:
        log("WARNING: int8 differs from fp32 on confident characters")

    results = {}
    for name, an in (("own-nlp fp32", f32), ("own-nlp int8", i8)):
        results[name] = score(an, a.data, a.limit)
        log(name, json.dumps(results[name], ensure_ascii=False))

    manifest = {
        "model": "own-nlp: word splitting (PKU, MSR, UD standards), part of speech (UD), entities (MSRA)",
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": os.environ.get("GITHUB_SHA"), "encoder": f"{config['encoder']}@{config['revision']}",
        "tasks": config["tasks"], "vocabulary": config["vocab_size"], "finished_training": finished,
        "int8_keep_layers": keep, "vs_fp32": vs, "fp16_ok": fp16_ok, "int8_ok": int8_ok, "dev_history": history,
        "scores": results,
    }
    (pack / "README.md").write_text(PACK_README, encoding="utf-8")
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    files = sorted(pack.iterdir())
    sums = {p.name: sha256(p) for p in files}
    (pack / "sha256.txt").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()), encoding="utf-8")
    common = [p for p in sorted(pack.iterdir()) if not p.name.endswith(".onnx")]
    zips = [("own-nlp-int8.zip", "model.int8.onnx"), ("own-nlp-fp32.zip", "model.onnx")]
    if fp16_ok:
        zips.insert(1, ("own-nlp-fp16.zip", "model.fp16.onnx"))
    for zip_name, model_file in zips:
        with zipfile.ZipFile(out / zip_name, "w", zipfile.ZIP_DEFLATED) as z:
            for p in common + [pack / model_file]:
                z.write(p, p.name)

    size = lambda p: f"{p.stat().st_size / 1e6:.1f} MB"
    last = history[-1] if history else None
    md = [f"# own-nlp: {config['encoder']}, heads {', '.join(tasks)}", "",
          f"- `own-nlp-int8.zip`: {size(out / 'own-nlp-int8.zip')} (model {size(pack / 'model.int8.onnx')})",
          (f"- `own-nlp-fp16.zip`: {size(out / 'own-nlp-fp16.zip')} (model {size(pack / 'model.fp16.onnx')}), "
           "same answers as fp32" if fp16_ok else "- fp16 left out: it differs from fp32"),
          f"- `own-nlp-fp32.zip`: {size(out / 'own-nlp-fp32.zip')} (model {size(pack / 'model.onnx')})",
          f"- int8 encoder layers kept fp32: {keep or 'none'}",
          f"- training finished: {finished}; last dev evaluation: {last}", "",
          "## Same tag as fp32 on the dev, % of characters", "",
          "| model | " + " | ".join(tag_tasks) + " |", "|---" * (len(tag_tasks) + 1) + "|",
          "| fp16 | " + " | ".join(f"{vs['fp16'][t]['same tag %']:.2f}" for t in tag_tasks) + " |",
          "| int8, all characters | " + " | ".join(f"{vs['int8'][t]['same tag %']:.2f}" for t in tag_tasks) + " |",
          "| int8, characters fp32 is confident about | " + " | ".join(f"{vs['int8'][t]['same tag, confident %']:.2f}" for t in tag_tasks) + " |",
          (f"\nPolyphone readings, same as fp32 on the dev: fp16 {vs['fp16 reading']:.2f}%, int8 {vs['int8 reading']:.2f}%"
           if "int8 reading" in vs else ""),
          "" if int8_ok else "\n**int8 differs from fp32 on confident characters: prefer fp16.**", "",
          "## Test results", "", markdown(results)]
    report = "\n".join(md)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
