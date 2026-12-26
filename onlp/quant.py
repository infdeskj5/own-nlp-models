#!/usr/bin/env python3
"""
fp16 and int8 variants of a pack's model.onnx, each compared with fp32 head by head.

  model.fp16.onnx   float32 weights of 1,024 values or more stored as float16, turned back into float32 by
                    Cast nodes that ONNX Runtime folds at load time: half the size, float32 arithmetic.
  int8 variants     onnxruntime dynamic quantization with different settings (VARIANTS), heads kept fp32.
  layer sensitivity one encoder layer quantized at a time (setting of --layer-variant), the rest fp32.

For every model and head: share of characters with the same top tag as fp32, split by fp32's confidence
(top probability >= 0.9 or below); after decoding, F1 of its words / entities against fp32's and agreement
of the word tags. Main variants are also scored on the test sets.

  python -m onlp.quant build/pack [--data build/data] [--out build/quant]
  -> build/quant/report.md, results.json, own-nlp-fp16.zip
"""

import argparse
import json
import os
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .common import log, read_jsonl
from .evaluate import cws_scores, markdown, ner_scores, score
from .infer import Analyzer, log_softmax

PACK_FILES = ("vocab.txt", "labels.json", "manifest.json", "README.md")

# name -> quantize_dynamic settings (heads are always excluded)
VARIANTS = {
    "int8 v1 (release)": dict(per_channel=True, reduce_range=True, const_b_only=False),
    "int8 const-B only": dict(per_channel=True, reduce_range=True, const_b_only=True),
    "int8 const-B, 8-bit": dict(per_channel=True, reduce_range=False, const_b_only=True),
    "int8 const-B, per tensor": dict(per_channel=False, reduce_range=True, const_b_only=True),
    "int8 const-B, MatMul only": dict(per_channel=True, reduce_range=True, const_b_only=True, op_types=["MatMul"]),
    "int8 layer 0 fp32": dict(per_channel=True, reduce_range=True, const_b_only=False, keep_layers=[0]),
    "int8 layers 0-1 fp32": dict(per_channel=True, reduce_range=True, const_b_only=False, keep_layers=[0, 1]),
    "int8 layers 0-2 fp32": dict(per_channel=True, reduce_range=True, const_b_only=False, keep_layers=[0, 1, 2]),
}


def to_fp16(src, dst, min_size=1024):
    m = onnx.load(str(src))
    g = m.graph
    casts, kept = [], []
    for init in g.initializer:
        arr = numpy_helper.to_array(init)
        if init.data_type != TensorProto.FLOAT or arr.size < min_size:
            kept.append(init)
            continue
        if np.abs(arr).max() > 65000:
            sys.exit(f"{init.name}: values beyond float16's range")
        half = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
        kept.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=TensorProto.FLOAT, name=init.name + "__cast"))
    del g.initializer[:]
    g.initializer.extend(kept)
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))


def matmuls(path):
    return [n.name for n in onnx.load(str(path)).graph.node if n.op_type in ("MatMul", "Gemm")]


def head_nodes(names, tasks):
    return [n for n in names if any(n.startswith(f"/{t}/") or f"/heads/{t}/" in n for t in tasks)]


def layer_of(name):
    """'layer.3' for a node of encoder layer 3, else 'other'."""
    return next((p for p in name.split("/") if p.startswith("layer.")), "other")


def int8_exclusions(path, tasks, keep_layers=()):
    """MatMul/Gemm nodes to leave in fp32: the heads and every node of the encoder layers in keep_layers."""
    names = matmuls(path)
    heads = head_nodes(names, tasks) or names[-len(tasks):]
    keep = {f"layer.{k}" for k in keep_layers}
    return heads + [n for n in names if n not in heads and layer_of(n) in keep]


def quantize(src, dst, per_channel, reduce_range, const_b_only, exclude, only=None, op_types=None, keep_layers=()):
    """Dynamic int8; op_types None = onnxruntime's default list (MatMul, Gather, Attention, ...)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, per_channel=per_channel,
                     reduce_range=reduce_range, nodes_to_exclude=exclude, nodes_to_quantize=only,
                     op_types_to_quantize=op_types, extra_options={"MatMulConstBOnly": const_b_only})
    q = onnx.load(str(dst)).graph.node
    ops = {}
    for n in q:
        if n.op_type in ("MatMulInteger", "DynamicQuantizeLinear", "DequantizeLinear", "QuantizeLinear", "GatherElements", "MatMul"):
            ops[n.op_type] = ops.get(n.op_type, 0) + 1
    log(f"{Path(dst).name}: {ops}")


def compare(ref, got, an, texts):
    """Per head: agreement with fp32 (all, confident, unsure) and after decoding."""
    out = {}
    for task in an.tasks:
        same = n = same_c = n_c = 0
        for r, g in zip(ref, got):
            lp = log_softmax(r[task])
            conf = np.exp(lp.max(-1)) >= 0.9
            eq = r[task].argmax(-1) == g[task].argmax(-1)
            same += int(eq.sum())
            n += len(eq)
            same_c += int(eq[conf].sum())
            n_c += int(conf.sum())
        res = {"same tag %": 100 * same / max(1, n), "confident chars %": 100 * n_c / max(1, n),
               "same tag, confident %": 100 * same_c / max(1, n_c),
               "same tag, unsure %": 100 * (same - same_c) / max(1, n - n_c)}
        if task.startswith("cws_"):
            std = task[4:]
            a = [an.words(t, s, std) for t, s in zip(texts, ref)]
            b = [an.words(t, s, std) for t, s in zip(texts, got)]
            res["words F1 vs fp32"] = cws_scores(a, b)["F1"]
        elif task.startswith("ner_"):
            a = [[list(e) for e in an.entities(t, s, task)] for t, s in zip(texts, ref)]
            b = [[list(e) for e in an.entities(t, s, task)] for t, s in zip(texts, got)]
            res["entities F1 vs fp32"] = ner_scores(a, b)["F1"]
        else:
            words = [an.words(t, s, "ud") for t, s in zip(texts, ref)]
            pa = [an.pos(w, s, task) for w, s in zip(words, ref)]
            pb = [an.pos(w, s, task) for w, s in zip(words, got)]
            res["word tags same %"] = 100 * sum(x == y for p, q in zip(pa, pb) for x, y in zip(p, q)) / max(1, sum(len(p) for p in pa))
        out[task] = res
    return out


def cpu_info():
    cpu = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    name = next((l.split(":", 1)[1].strip() for l in cpu.splitlines() if l.lower().startswith(("model name", "cpu part"))), "?")
    flags = "VNNI" if ("avx512_vnni" in cpu or "avx_vnni" in cpu) else "dotprod (asimddp)" if "asimddp" in cpu else "no VNNI/dotprod"
    return f"{platform.machine()}, {name}, {flags}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack", help="folder with model.onnx and the pack files")
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--out", default="build/quant")
    ap.add_argument("--dev", type=int, default=0, help="dev pieces to compare on (0 = all)")
    ap.add_argument("--test-limit", type=int, default=0, help="test sentences per set (0 = all)")
    ap.add_argument("--layer-variant", default="int8 const-B only")
    ap.add_argument("--no-layers", action="store_true")
    ap.add_argument("--variants", default="", help="names of VARIANTS to build, separated by ; (empty = all)")
    a = ap.parse_args()
    pack, out = Path(a.pack), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    threads = os.cpu_count() or 2
    cpu = cpu_info()
    log("CPU:", cpu)

    src = pack / "model.onnx"
    tasks = [o.name for o in onnx.load(str(src)).graph.output]
    names = matmuls(src)
    heads = head_nodes(names, tasks) or names[-len(tasks):]
    log(f"{len(names)} MatMul/Gemm, heads kept fp32: {heads}")

    chosen = [v.strip() for v in a.variants.split(";") if v.strip()] or list(VARIANTS)
    variants = {k: VARIANTS[k] for k in chosen}
    models = {"fp16": "model.fp16.onnx"}
    to_fp16(src, pack / models["fp16"])
    for k, (name, cfg) in enumerate(variants.items()):
        models[name] = f"model.int8.v{k}.onnx"
        quantize(src, pack / models[name], exclude=int8_exclusions(src, tasks, cfg.get("keep_layers", ())), **cfg)
    layers = {}
    if not a.no_layers:
        cfg = VARIANTS[a.layer_variant]
        for n in names:
            if n in heads:
                continue
            layers.setdefault(layer_of(n), []).append(n)
        for layer, nodes in sorted(layers.items()):
            models[f"only {layer}"] = f"model.int8.{layer}.onnx"
            quantize(src, pack / models[f"only {layer}"], exclude=heads, only=nodes, **cfg)

    texts = [r["text"] for r in read_jsonl(Path(a.data) / "dev.jsonl", a.dev)]
    fp32 = Analyzer(pack, "model.onnx", threads)
    t0 = time.time()
    ref = fp32.scores_of(texts)
    times = {"fp32": time.time() - t0}
    results = {"cpu": cpu, "dev pieces": len(texts), "sizes MB": {"fp32": src.stat().st_size / 1e6}, "vs fp32": {}, "tests": {}}
    for name, f in models.items():
        an = Analyzer(pack, f, threads)
        t0 = time.time()
        got = an.scores_of(texts)
        times[name] = time.time() - t0
        results["sizes MB"][name] = (pack / f).stat().st_size / 1e6
        results["vs fp32"][name] = compare(ref, got, fp32, texts)
        log(name, f"{times[name]:.0f}s", json.dumps({t: round(v["same tag %"], 2) for t, v in results["vs fp32"][name].items()}))
    results["dev seconds"] = times

    for name in ["fp32", "fp16"] + list(variants):
        f = "model.onnx" if name == "fp32" else models[name]
        results["tests"][name] = score(Analyzer(pack, f, threads), a.data, a.test_limit)
        log("tests", name, "done")

    # report
    md = ["# fp16 and int8 against fp32", "", f"CPU: {cpu}. Dev pieces compared: {len(texts)}.", "",
          "## Same top tag as fp32, % of characters (after decoding in brackets: words/entities F1 or word tags)", "",
          "| model | MB | dev time s | " + " | ".join(tasks) + " |", "|---" * (len(tasks) + 3) + "|"]
    for name in models:
        r = results["vs fp32"][name]
        cells = []
        for t in tasks:
            dec = next((v for k, v in r[t].items() if "vs fp32" in k or "word tags" in k), None)
            cells.append(f"{r[t]['same tag %']:.2f} ({dec:.2f})")
        size = f"{results['sizes MB'][name]:.1f}"
        md.append(f"| {name} | {size} | {times[name]:.0f} | " + " | ".join(cells) + " |")
    md += ["", f"fp32: {results['sizes MB']['fp32']:.1f} MB, dev time {times['fp32']:.0f} s.", "",
           "## Where int8 differs: confident (fp32 top probability >= 0.9) vs unsure characters", "",
           "| model | head | confident chars % | same tag, confident % | same tag, unsure % |", "|---|---|---|---|---|"]
    for name in variants:
        for t in tasks:
            r = results["vs fp32"][name][t]
            md.append(f"| {name} | {t} | {r['confident chars %']:.1f} | {r['same tag, confident %']:.2f} | {r['same tag, unsure %']:.2f} |")
    md += ["", "## Test sets", "", markdown(results["tests"])]
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(md))

    fp16_ok = min(v["same tag %"] for v in results["vs fp32"]["fp16"].values()) >= 99.9
    log("fp16 agreement >= 99.9% on every head:", fp16_ok)
    with zipfile.ZipFile(out / "own-nlp-fp16.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(pack / "model.fp16.onnx", "model.fp16.onnx")
        for f in PACK_FILES:
            if (pack / f).exists():
                z.write(pack / f, f)
    if not fp16_ok:
        sys.exit("fp16 model disagrees with fp32")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
