#!/usr/bin/env python3
"""
best.pt -> ONNX fp32 and ONNX int8, checks them against PyTorch and against each other, scores both on
the test sets and writes the release pack.

  build/release/pack/        model.onnx, model.int8.onnx, vocab.txt, labels.json, manifest.json, README.md
  build/release/own-nlp-int8.zip, own-nlp-fp32.zip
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

`onlp/infer.py` is the reference implementation.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="build/train")
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--out", default="build/release")
    ap.add_argument("--limit", type=int, default=0, help="test sentences per set (smoke test)")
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

    for f in ("vocab.txt", "labels.json"):
        shutil.copy(work / f, pack / f)
    vocab = Vocab.load(pack / "vocab.txt")
    example = torch.tensor([vocab.encode("我们还得再等一会儿")])
    onnx_path = pack / "model.onnx"
    axes = {"input_ids": {0: "batch", 1: "length"}, "attention_mask": {0: "batch", 1: "length"}}
    axes.update({t: {0: "batch", 1: "length"} for t in tasks})
    torch.onnx.export(model, (example, torch.ones_like(example)), str(onnx_path), opset_version=17,
                      input_names=["input_ids", "attention_mask"], output_names=tasks, dynamic_axes=axes,
                      do_constant_folding=True, dynamo=False)

    # int8 as in own-g2p v5: per-channel weights with a 7-bit range (reduce_range; without it x86 CPUs without
    # VNNI can saturate and give wrong answers), the heads' MatMuls kept fp32 (they are small).
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    matmuls = [n.name for n in onnx.load(str(onnx_path)).graph.node if n.op_type in ("MatMul", "Gemm")]
    heads = [m for m in matmuls if "heads" in m] or matmuls[-len(tasks):]
    quantize_dynamic(str(onnx_path), str(pack / "model.int8.onnx"), weight_type=QuantType.QInt8, per_channel=True,
                     reduce_range=True, nodes_to_exclude=heads)
    log(f"int8: {len(matmuls) - len(heads)} of {len(matmuls)} MatMul/Gemm quantized, kept fp32: {heads}")
    cpu = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    log("CPU:", next((l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.startswith("model name")), "?"),
        "| VNNI:", "yes" if ("avx512_vnni" in cpu or "avx_vnni" in cpu) else "no")

    import onnxruntime as ort
    texts = ["他还在银行工作。", "习近平在北京会见了联合国秘书长古特雷斯", "这个问题我们得好好想一想，不能着急。" * 3]
    for name in ("model.onnx", "model.int8.onnx"):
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

    # int8 and fp32 must choose the same tag almost everywhere (catches a broken quantization on this CPU).
    dev_texts = [r["text"] for r in read_jsonl(Path(a.data) / "dev.jsonl", 0 if not a.limit else 300)][:3000]
    threads = os.cpu_count() or 2
    f32, i8 = Analyzer(pack, "model.onnx", threads), Analyzer(pack, "model.int8.onnx", threads)
    agreement = {}
    ref_scores, int8_scores = f32.scores_of(dev_texts), i8.scores_of(dev_texts)
    for t in tasks:
        same = n = 0
        for x, y in zip(ref_scores, int8_scores):
            same += int((x[t].argmax(-1) == y[t].argmax(-1)).sum())
            n += len(x[t])
        agreement[t] = same / max(1, n)
    log("int8 vs fp32, same tag:", {t: f"{v:.4%}" for t, v in agreement.items()})
    int8_ok = min(agreement.values()) > 0.995
    if not int8_ok:  # reported, not fatal: a long training must still publish its fp32 model
        log("WARNING: int8 disagrees with fp32 on more than 0.5% of the tags of some head")

    results = {}
    for name, an in (("own-nlp fp32", f32), ("own-nlp int8", i8)):
        results[name] = score(an, a.data, a.limit)
        log(name, json.dumps(results[name], ensure_ascii=False))

    manifest = {
        "model": "own-nlp: word splitting (PKU, MSR, UD standards), part of speech (UD), entities (MSRA)",
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": os.environ.get("GITHUB_SHA"), "encoder": f"{config['encoder']}@{config['revision']}",
        "tasks": config["tasks"], "vocabulary": config["vocab_size"], "finished_training": finished,
        "int8_agreement": agreement, "int8_ok": int8_ok, "dev_history": history, "scores": results,
    }
    (pack / "README.md").write_text(PACK_README, encoding="utf-8")
    (pack / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    files = sorted(pack.iterdir())
    sums = {p.name: sha256(p) for p in files}
    (pack / "sha256.txt").write_text("".join(f"{v}  {k}\n" for k, v in sums.items()), encoding="utf-8")
    common = [p for p in sorted(pack.iterdir()) if not p.name.endswith(".onnx")]
    for zip_name, model_file in (("own-nlp-int8.zip", "model.int8.onnx"), ("own-nlp-fp32.zip", "model.onnx")):
        with zipfile.ZipFile(out / zip_name, "w", zipfile.ZIP_DEFLATED) as z:
            for p in common + [pack / model_file]:
                z.write(p, p.name)

    size = lambda p: f"{p.stat().st_size / 1e6:.1f} MB"
    last = history[-1] if history else None
    md = [f"# own-nlp: {config['encoder']}, heads {', '.join(tasks)}", "",
          f"- `own-nlp-int8.zip`: {size(out / 'own-nlp-int8.zip')} (model {size(pack / 'model.int8.onnx')})",
          f"- `own-nlp-fp32.zip`: {size(out / 'own-nlp-fp32.zip')} (model {size(pack / 'model.onnx')})",
          f"- training finished: {finished}; last dev evaluation: {last}",
          "- int8 vs fp32, same tag: " + ", ".join(f"{t} {100 * v:.2f}%" for t, v in agreement.items())
          + ("" if int8_ok else " (**below 99.5% for some head: prefer fp32**)"), "",
          "## Test results", "", markdown(results)]
    report = "\n".join(md)
    (out / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
