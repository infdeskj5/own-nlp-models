#!/usr/bin/env python3
"""
Trains all heads together on build/data. Batches mix the sources; each head learns only from the rows that
carry its labels. Runs until --epochs or --minutes, whichever comes first, and saves its state, so a later
run (a later GitHub job) continues where it stopped.

  build/train/config.json   encoder, revision, tasks, vocabulary size
  build/train/vocab.txt     single-character vocabulary (input of the model)
  build/train/labels.json   tags of every head
  build/train/state.pt      everything needed to resume
  build/train/best.pt       weights with the best dev score so far (mean of the heads' tag accuracies)
  build/train/done          written when the last step is reached

The joint experiment (onlp/g2pjoint.py): --g2p adds own-g2p-model's polyphone readings as the head
"reading" (build/data/g2p_train.jsonl; its loss and accuracy only over the readings each character can have,
as in own-g2p). --g2p-per-epoch draws that many of its pieces anew each epoch, next to all own-nlp pieces.
--init-g2p starts the encoder and the reading head from own-g2p's weights (build/g2p_init); those then
learn at --lr and the new heads at --head-lr.

Works on CPU (GitHub runners) and on a CUDA GPU without changes.
"""

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .common import Vocab, log, read_jsonl
from .model import IGNORE, build, build_from_g2p, collate, encode_rows, from_config

ENCODER = "hfl/rbt6"  # the encoder of own-g2p v5
REVISION = "460e5cea82f393f75495db07da8055a957b53a2c"


def epoch_items(n_main, n_extra, per_epoch_extra, seed):
    """Indices of one epoch: every main sample and per_epoch_extra of the extra ones (drawn anew each epoch)."""
    items = list(range(n_main))
    if n_extra:
        rng = random.Random(seed * 7 + 1)
        items += [n_main + k for k in rng.sample(range(n_extra), min(n_extra, per_epoch_extra))]
    return items


def batches(samples, size, seed, items=None):
    """Shuffled batches of similar length; the same list for the same seed, so a resumed run continues it."""
    rng = random.Random(seed)
    order = list(range(len(samples))) if items is None else list(items)
    rng.shuffle(order)
    out = []
    for i in range(0, len(order), size * 50):
        part = sorted(order[i:i + size * 50], key=lambda k: len(samples[k][0]))
        out += [part[j:j + size] for j in range(0, len(part), size)]
    rng.shuffle(out)
    return out


def reading_logits(logits, y, ids, masks):
    """Scores and gold of the labelled characters, readings a character cannot have masked out."""
    sel = y != IGNORE
    return logits[sel].float() + masks[ids[sel]], y[sel]


def loss_of(outputs, ys, tasks, ids=None, masks=None):
    total, parts = 0.0, {}
    for t, logits in zip(tasks, outputs):
        y = ys.get(t)
        if y is None:
            continue
        y = y.to(logits.device)
        if not bool((y != IGNORE).any()):
            continue
        if t == "reading":
            lg, yy = reading_logits(logits, y, ids.to(logits.device), masks)
            l = torch.nn.functional.cross_entropy(lg, yy)
        else:
            l = torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=IGNORE)
        parts[t] = l.item()
        total = total + l
    return total, parts


def dev_scores(model, samples, tasks, device, size=64, masks=None):
    """{task: tag accuracy} on the dev samples (reading: among the character's readings)."""
    model.eval()
    right, total = Counter(), Counter()
    ordered = sorted(samples, key=lambda s: len(s[0]))
    with torch.inference_mode():
        for i in range(0, len(ordered), size):
            ids, att, ys = collate(ordered[i:i + size], tasks)
            outputs = model(ids.to(device), att.to(device))
            for t, logits in zip(tasks, outputs):
                if t == "reading" and t in ys:
                    lg, yy = reading_logits(logits.cpu(), ys[t], ids, masks.cpu())
                    right[t] += int((lg.argmax(-1) == yy).sum())
                    total[t] += len(yy)
                elif t in ys:
                    y = ys[t]
                    ok = y != IGNORE
                    right[t] += int(((logits.argmax(-1).cpu() == y) & ok).sum())
                    total[t] += int(ok.sum())
    model.train()
    return {t: right[t] / total[t] for t in tasks if total[t]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="build/data")
    ap.add_argument("--work", default="build/train")
    ap.add_argument("--encoder", default=ENCODER)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--repeat", default="ud=3", help="sources seen several times per epoch, e.g. ud=3,msra=1")
    ap.add_argument("--minutes", type=float, default=320)
    ap.add_argument("--eval-every", type=int, default=3000, help="steps between dev evaluations")
    ap.add_argument("--dev-limit", type=int, default=0, help="dev pieces used to pick the checkpoint (0 = all)")
    ap.add_argument("--limit", type=int, default=0, help="N training pieces per source only (smoke test)")
    ap.add_argument("--g2p", action="store_true", help="also train the reading head on build/data/g2p_*.jsonl")
    ap.add_argument("--g2p-per-epoch", type=int, default=0, help="g2p pieces per epoch (0 = all)")
    ap.add_argument("--init-g2p", default="", help="start from own-g2p's weights (folder of onlp.g2pjoint init)")
    a = ap.parse_args()
    started = time.time()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1313)
    if device == "cpu":
        torch.set_num_threads(os.cpu_count() or 2)

    labels = json.loads((Path(a.data) / "labels.json").read_text(encoding="utf-8"))
    rows = read_jsonl(Path(a.data) / "train.jsonl")
    dev_rows = read_jsonl(Path(a.data) / "dev.jsonl")
    g2p_rows, g2p_dev = [], []
    if a.g2p:
        g2p_rows = read_jsonl(Path(a.data) / "g2p_train.jsonl", a.limit)
        g2p_dev = read_jsonl(Path(a.data) / "g2p_dev.jsonl")
        random.Random(3).shuffle(g2p_dev)
        g2p_dev = g2p_dev[:max(200, a.limit // 5)] if a.limit else g2p_dev[:a.dev_limit or len(g2p_dev)]
    else:
        labels.pop("reading", None)
    if a.limit:
        per = defaultdict(list)
        for r in rows:
            if len(per[r["src"]]) < a.limit:
                per[r["src"]].append(r)
        rows = [r for v in per.values() for r in v]
        random.Random(3).shuffle(dev_rows)
        dev_rows = dev_rows[:max(200, a.limit // 5)]
    elif a.dev_limit:
        random.Random(3).shuffle(dev_rows)
        dev_rows = dev_rows[:a.dev_limit]
    repeat = {k: int(v) for k, v in (p.split("=") for p in a.repeat.split(",") if p)}
    rows = [r for r in rows for _ in range(repeat.get(r["src"], 1))]

    state_path, best_path, cfg_path = work / "state.pt", work / "best.pt", work / "config.json"
    if state_path.exists():
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
        vocab = Vocab.load(work / "vocab.txt")
        model = from_config(config)
    else:
        seen = Counter(c for r in rows + g2p_rows for c in r["text"])
        chars = {c for c, n in seen.items() if n >= 3}
        tasks = [[t, len(v)] for t, v in labels.items()]
        if a.init_g2p:
            model, vocab, added, g = build_from_g2p(a.init_g2p, tasks, chars)
            a.encoder, a.revision = g["encoder"], g["revision"]
        else:
            model, vocab, added = build(a.encoder, a.revision, tasks, chars)
        config = {"encoder": a.encoder, "revision": a.revision, "tasks": tasks, "vocab_size": len(vocab.tokens),
                  "added_chars": added, "epochs": a.epochs, "batch": a.batch, "lr": a.lr, "head_lr": a.head_lr,
                  "repeat": a.repeat, "limit": a.limit, "g2p": a.g2p, "g2p_per_epoch": a.g2p_per_epoch,
                  "init_g2p": bool(a.init_g2p)}
        cfg_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        vocab.save(work / "vocab.txt")
        (work / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
        if a.g2p:
            shutil.copy(Path(a.data) / "readings.json", work / "readings.json")
    tasks = [t for t, _ in config["tasks"]]
    model.to(device)

    labels = json.loads((work / "labels.json").read_text(encoding="utf-8"))
    masks = None
    if "reading" in tasks:
        readings = json.loads((work / "readings.json").read_text(encoding="utf-8"))
        col = {p: k for k, p in enumerate(labels["reading"])}
        masks = torch.full((len(vocab.tokens), len(col)), -1e4)
        for k, tok in enumerate(vocab.tokens):
            for p in readings.get(tok, []):
                if p in col:
                    masks[k, col[p]] = 0.0
        masks = masks.to(device)
    samples = encode_rows(rows, vocab, labels)
    n_main = len(samples)
    samples += encode_rows(g2p_rows, vocab, labels)
    n_extra = len(samples) - n_main
    per_extra = min(n_extra, config.get("g2p_per_epoch") or n_extra)
    dev = encode_rows(dev_rows + g2p_dev, vocab, labels)
    unk = sum(t == 1 for s in samples[:20000] for t in s[0]) / max(1, sum(len(s[0]) for s in samples[:20000]))
    per_task = Counter(t for s in samples for t in s[1])
    if n_extra:
        log(f"g2p: {n_extra} pieces, {per_extra} drawn per epoch")
    log(f"{len(samples)} training pieces ({dict(per_task)}), {len(dev)} dev pieces, vocabulary {len(vocab.tokens)} "
        f"({config['added_chars']} added), [UNK] {unk:.3%} of tokens, device {device}, {torch.get_num_threads()} threads")

    groups = defaultdict(list)
    for name, p in model.named_parameters():
        enc = name.startswith("encoder.") or (config.get("init_g2p") and name.startswith("heads.reading."))
        decay = p.ndim > 1 and "LayerNorm" not in name
        groups[enc, decay].append(p)
    opt = torch.optim.AdamW([{"params": ps, "lr": a.lr if enc else a.head_lr, "weight_decay": 0.01 if dec else 0.0}
                             for (enc, dec), ps in groups.items()])
    per_epoch = math.ceil((n_main + per_extra) / a.batch)
    total = max(1, int(per_epoch * config["epochs"]))
    warmup = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))

    step, best, history = 0, 0.0, []
    if state_path.exists():
        s = torch.load(state_path, map_location="cpu", weights_only=True)
        assert s["total"] == total, f"the saved state belongs to other settings ({s['total']} steps, now {total})"
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["optimizer"])
        sched.load_state_dict(s["schedule"])
        step, best, history = s["step"], s["best"], s["history"]
        log(f"resuming at step {step}/{total}, best dev {best:.4%}")

    def save():
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "schedule": sched.state_dict(),
                    "step": step, "total": total, "best": best, "history": history}, state_path)

    def evaluate():
        nonlocal best
        scores = dev_scores(model, dev, tasks, device, masks=masks)
        mean = sum(scores.values()) / max(1, len(scores))
        history.append([step, round(mean, 6), {t: round(v, 5) for t, v in scores.items()}])
        if mean > best:
            best = mean
            torch.save(model.state_dict(), best_path)
        log(f"== step {step}/{total}: dev mean {mean:.4%} (" + ", ".join(f"{t} {v:.2%}" for t, v in scores.items())
            + f"), best {best:.4%}")

    if config.get("init_g2p") and step == 0 and not history:
        evaluate()  # the starting point: own-g2p's reading accuracy, untrained new heads
    model.train()
    run_loss, seen_n, t0 = 0.0, 0, time.time()
    while step < total:
        ep = step // per_epoch
        epoch_batches = batches(samples, a.batch, 1313 + ep, epoch_items(n_main, n_extra, per_extra, ep))
        for batch in epoch_batches[step % per_epoch:]:
            ids, att, ys = collate([samples[k] for k in batch], tasks)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                outputs = model(ids.to(device), att.to(device))
            loss, _ = loss_of(outputs, ys, tasks, ids, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            run_loss += float(loss)
            seen_n += len(batch)
            if step % 100 == 0:
                rate = seen_n / (time.time() - t0)
                log(f"step {step}/{total} loss {run_loss / 100:.4f}, {rate:.1f} pieces/s, "
                    f"about {(total - step) * a.batch / rate / 60:.0f} min left")
                run_loss, seen_n, t0 = 0.0, 0, time.time()
            if step % a.eval_every == 0 or step == total:
                evaluate()
                t0, seen_n, run_loss = time.time(), 0, 0.0
            if step >= total:
                break
            if time.time() - started > a.minutes * 60:
                evaluate()
                save()
                log(f"time is up at step {step}/{total}; run again to continue")
                return
    if not best_path.exists():
        evaluate()
    save()
    (work / "done").write_text(f"{step}\n", encoding="utf-8")
    log(f"done: best dev {best:.4%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
