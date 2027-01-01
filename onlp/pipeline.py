"""
Pinyin through the app's pipeline, with LTP Small or own-nlp splitting the words.

Replays Popup OCR's PinyinConverter the way the 2026-12-17 pinyin study did (its simulate_app.py):

  words      the segmenter's words and their part of speech (LTP Small, own-nlp / own-ws, jieba, Baidu LAC, Stanza)
  dictionary CC-CEDICT stands in for the app's dictionaries: a word with one reading takes it
  particles  了 着 过 得 tagged as a particle are read le5 zhe5 guo5 de5
             (tag "u" of LTP, LAC (own-ws pos_lac) and jieba; own-nlp's UD XPOS AS, DEC, DEV or UH)
  model      for one-character words with 2+ readings, and for characters of words the dictionary lacks:
             none, g2pW v3 (its answers from the study, only CPP's 623 characters) or own-g2p
  library    pinyin-pro + "modern" dictionary, if its reading is one of the dictionary's
  fallback   the dictionary's first reading
  rules      the context rules (pinyin_rules.py, as PinyinRules.kt)

Tests (--tests; words, g2p and library cover all of them, score reads one: --everyday):
  data/everyday.json.gz  every character with 2+ readings in the AISHELL-3 test transcripts, with the study's
                         hand-corrected readings
  data/cpp_test.json.gz  CPP's test set (g2pM, Apache-2.0) with own-g2p-fine's corrections, one character a sentence
  data/names_test.json.gz own-g2p-fine's surname test (g2p/names.py test templates)
  data/places_test.json.gz own-g2p-fine's place-name test (g2p/places.py test templates)
The last three come from own-g2p-fine's build/data: python -m onlp.pipeline tests --g2p-data <own-g2p-fine>/build/data
Scores are split into CPP's 623 polyphones and the other characters.

  python -m onlp.pipeline words --ltp --own build/packs/own-nlp   -> build/pipeline/words_*.json
  python -m onlp.pipeline g2p --g2p build/packs/own-g2p            -> build/pipeline/g2p_*.json
  python -m onlp.pipeline library --node build/node                -> build/pipeline/pp_modern.jsonl
  python -m onlp.pipeline score [--everyday F] [--le-guard] [--name N] -> build/pipeline/report{N}.md, errors{N}.tsv

g2p_*.json: {sentence: {"r": [reading per character], "p": {position: {reading: probability}}}} (older files: the
list of readings only). score --baseline "words|model" tests every other segmenter (same model) and every other
model (same words) against that pair: McNemar (exact, on the characters only one of the two gets right) and a
paired bootstrap over sentences (95% interval of the difference in errors).

--dict-policy (a test, not in the app): how a word the dictionary knows meets the polyphone model.
  app    the dictionary's reading wins (the app today)
  words  as app, but the words of --model-words are read character by character (the model decides)
  model  in every word, the model's reading of a character wins when it is one of that character's readings
  arbiter  in a one-reading word, a learned arbiter (onlp/arbiter.py, data/arbiter.json) decides between the
         dictionary's reading and the model's, from the model's probabilities and the word's record in training data
--compare-policy P adds a row "<baseline words> (P)": the baseline pair read with policy P, so the significance
table compares the two policies directly (e.g. the arbiter against the fixed list).
The report always has a "no words" row: every character is its own word, without part of speech, so the
model decides every character it knows (pinyin-pro the others).

--le-guard (a test, not in the app): 了 right after 不 or 得 (V不了, V得了: liǎo) is not forced to le5 by its
particle tag; the model, else pinyin-pro, decides.
"""

import argparse
import gzip
import importlib.util
import json
import os
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from .common import ROOT, fetch, log, sha256
from .pinyin_rules import rule

OUT = ROOT / "build" / "pipeline"
SRC = ROOT / "build" / "sources"
EVERYDAY = ROOT / "data" / "everyday.json.gz"
CPP_TEST = ROOT / "data" / "cpp_test.json.gz"
NAMES_TEST = ROOT / "data" / "names_test.json.gz"
PLACES_TEST = ROOT / "data" / "places_test.json.gz"
ARBITER_DEV = ROOT / "data" / "arbiter_dev.json.gz"
TESTS = "data/everyday.json.gz,data/cpp_test.json.gz,data/names_test.json.gz,data/places_test.json.gz"
CEDICT_URL = "https://www.mdbg.net/chinese/export/cedict/cedict_1_0_ts_utf-8_mdbg.zip"  # not versioned: its hash is logged
CPP_URL = "https://raw.githubusercontent.com/GitYCC/g2pW/b9328ce8129c4717a70f16a2688542a0197541dd/cpp_dataset/POLYPHONIC_CHARS.txt"
LTP_REPO, LTP_REVISION = "LTP/small", "dea87bf0da3c5d054bbd426a78d7fa9efd347799"  # the revision the app exported
OWN_G2P_COMMIT = "1271838c255c47c5e7e8406ce537f00d75d845a1"
OWN_G2P_INFER = f"https://raw.githubusercontent.com/infdeskj5/own-g2p-model/{OWN_G2P_COMMIT}/g2p/infer.py"
PUNCT = "，。？！、；：,.?!;:…—“”\"'（）()"
PARTICLE = {"u", "AS", "DEC", "DEV", "UH"}
POS_RULES = {"得": "de5", "了": "le5", "着": "zhe5", "过": "guo5"}


def canon(p):
    p = p.lower().replace("u:", "v").replace("ü", "v")
    return "er5" if p == "r5" else p


def load_everyday(limit=0, path=None):
    with gzip.open(path or EVERYDAY, "rt", encoding="utf-8") as f:
        d = json.load(f)
    texts, items = d["texts"], d["items"]
    if limit:
        keep = set(range(0, len(texts), max(1, len(texts) // limit)))
        items = [r for r in items if r[0] in keep]
    return texts, items


def test_title(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f).get("title", "Everyday test (AISHELL-3 test transcripts, hand-corrected readings)")


def test_files(a):
    files = [Path(x) if Path(x).is_absolute() else ROOT / x for x in (a.tests or TESTS).split(",") if x]
    return [f for f in files if f.exists()]


def used_texts(limit, files=None):
    """The sentences of every test file, once each."""
    seen, out = set(), []
    for f in files or [EVERYDAY]:
        texts, items = load_everyday(limit, f)
        for k in sorted({r[0] for r in items}):
            if texts[k] not in seen:
                seen.add(texts[k])
                out.append(texts[k])
    return out


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def record_time(name, seconds, n):
    path = OUT / "times.json"
    t = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    t[name] = {"seconds": round(seconds, 1), "texts": n, "cpus": os.cpu_count()}
    save("times.json", t)


# ─── words ───────────────────────────────────────────────────────────────────

def run_ltp(texts, batch=32):
    import torch
    from huggingface_hub import snapshot_download
    from ltp import LTP
    torch.set_num_threads(os.cpu_count() or 2)
    model = LTP(snapshot_download(LTP_REPO, revision=LTP_REVISION))
    out = {}
    order = sorted(texts, key=len)
    t0 = time.time()
    for b in range(0, len(order), batch):
        part = order[b:b + batch]
        r = model.pipeline(part, tasks=["cws", "pos"])
        for t, w, p in zip(part, r.cws, r.pos):
            if "".join(w) != t:
                w, p = list(t), ["x"] * len(t)
            out[t] = [list(w), list(p)]
    return out, time.time() - t0


def run_own(pack, model, texts, threads):
    """Every word-splitting head of an own-nlp or own-ws pack, with the part of speech the particle rule reads:
    LAC's tags (u = particle) for the LAC head, UD XPOS for the others."""
    from .infer import Analyzer
    an = Analyzer(pack, model, threads)
    t0 = time.time()
    scores = an.scores_of(texts)
    spent = time.time() - t0
    stds = [t[4:] for t in an.tasks if t.startswith("cws_")]
    out = {std: {} for std in stds}
    for t, s in zip(texts, scores):
        for std in stds:
            w = an.words(t, s, std)
            tagset = "pos_lac" if std == "lac" and "pos_lac" in an.tasks else "xpos_ud"
            out[std][t] = [w, an.pos(w, s, tagset)]
    return out, spent


def run_jieba(texts):
    """jieba 0.42.1 with part of speech (posseg); its particle tags (ul 了, uz 着, ug 过, ud 得, uj 的, uv 地) -> u."""
    import jieba.posseg as pseg
    t0 = time.time()
    out = {}
    for t in texts:
        pairs = pseg.lcut(t)
        w = [x.word for x in pairs]
        if "".join(w) != t:
            w, p = list(t), ["x"] * len(t)
        else:
            p = ["u" if x.flag.startswith("u") else x.flag for x in pairs]
        out[t] = [w, p]
    return out, time.time() - t0


def run_lac(texts, batch=256):
    """Baidu LAC 2.1.2 (Apache-2.0, code and model), mode lac: words with LAC's tags (u = particle).
    Needs Python 3.10, paddlepaddle 2.6.2 and numpy 1.26 (pipeline.yml installs them in their own venv)."""
    from . import lac_compat  # noqa: F401  (LAC on PaddlePaddle 2.6)
    from LAC import LAC
    lac = LAC(mode="lac")
    t0 = time.time()
    out = {}
    for b in range(0, len(texts), batch):
        part = texts[b:b + batch]
        for t, (w, p) in zip(part, lac.run(part)):
            if "".join(w) != t:
                w, p = list(t), ["x"] * len(t)
            out[t] = [list(w), list(p)]
    return out, time.time() - t0


def run_stanza(texts, model_dir, batch=500):
    """Stanza (Apache-2.0) zh-hans, its default UD GSDSimp models: words and UD XPOS (AS, DEC, DEV = particles)."""
    import stanza
    import torch
    torch.set_num_threads(os.cpu_count() or 2)
    stanza.download("zh-hans", model_dir=model_dir, processors="tokenize,pos", verbose=False)
    nlp = stanza.Pipeline("zh-hans", dir=model_dir, processors="tokenize,pos", tokenize_no_ssplit=True,
                          use_gpu=False, download_method=None, verbose=False)
    t0 = time.time()
    out = {}
    for b in range(0, len(texts), batch):
        part = texts[b:b + batch]
        doc = nlp("\n\n".join(part))
        sents = doc.sentences
        if len(sents) != len(part):  # fall back to one sentence at a time
            sents = [nlp(t).sentences for t in part]
            sents = [[w for s in ss for w in s.words] for ss in sents]
        else:
            sents = [s.words for s in sents]
        for t, ws in zip(part, sents):
            w, p = [x.text for x in ws], [x.xpos for x in ws]
            if "".join(w) != t:
                w, p = list(t), ["x"] * len(t)
            out[t] = [w, p]
    return out, time.time() - t0


def part_words(a):
    texts = used_texts(a.limit, test_files(a))
    log(f"{len(texts)} sentences")
    if a.ltp:
        res, spent = run_ltp(texts)
        save("words_LTP Small.json", res)
        record_time("LTP Small", spent, len(texts))
        log(f"LTP Small: {spent:.0f} s")
    if a.lac:
        res, spent = run_lac(texts)
        save("words_Baidu LAC.json", res)
        record_time("Baidu LAC", spent, len(texts))
        log(f"Baidu LAC: {spent:.0f} s")
    if a.stanza:
        res, spent = run_stanza(texts, a.stanza)
        save("words_Stanza.json", res)
        record_time("Stanza", spent, len(texts))
        log(f"Stanza: {spent:.0f} s")
    if a.jieba:
        res, spent = run_jieba(texts)
        save("words_jieba.json", res)
        record_time("jieba", spent, len(texts))
        log(f"jieba: {spent:.0f} s")
    for model in a.own_models.split(","):
        if not a.own:
            break
        tag = "int8" if "int8" in model else "fp16" if "fp16" in model else "fp32"
        res, spent = run_own(a.own, model, texts, a.threads)
        for std, words in res.items():
            save(f"words_{a.own_name} {std} {tag}.json", words)
        record_time(f"{a.own_name} {tag}", spent, len(texts))
        log(f"{a.own_name} {tag}: {spent:.0f} s")


# ─── own-g2p ─────────────────────────────────────────────────────────────────

def part_g2p(a):
    texts = used_texts(a.limit, test_files(a))
    if a.joint:  # the reading head of a joint own-nlp pack (onlp/g2pjoint.py)
        from .infer import Analyzer
        an = Analyzer(a.joint, a.g2p_model, a.threads)
        t0 = time.time()
        readings, probs = an.readings_of(texts, probs=True)
        spent = time.time() - t0
        save(f"g2p_{a.g2p_name}.json", {t: {"r": r, "p": p} for t, r, p in zip(texts, readings, probs)})
        record_time(a.g2p_name, spent, len(texts))
        log(f"{a.g2p_name}: {spent:.0f} s")
        return
    path = fetch(OWN_G2P_INFER, SRC / f"own_g2p_infer_{OWN_G2P_COMMIT[:7]}.py")
    spec = importlib.util.spec_from_file_location("own_g2p_infer", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    g = mod.G2P(a.g2p, a.g2p_model, a.threads)
    np = mod.np

    def pick(c, cols, z):  # the reading (argmax, as readings_of) and the softmax over the character's readings
        e = np.exp(z[cols] - z[cols].max())
        e = e / e.sum()
        return g.labels[cols[int(np.argmax(z[cols]))]], {p: round(float(x), 5) for p, x in zip(g.readings[c], e)}

    t0 = time.time()
    rows = g._run(texts, pick)
    spent = time.time() - t0
    out = {}
    for t, row in zip(texts, rows):
        out[t] = {"r": [x[0] if isinstance(x, tuple) else x for x in row],
                  "p": {i: x[1] for i, x in enumerate(row) if isinstance(x, tuple)}}
    save(f"g2p_{a.g2p_name}.json", out)
    record_time(a.g2p_name, spent, len(texts))
    log(f"{a.g2p_name}: {spent:.0f} s")


# ─── pinyin-pro ──────────────────────────────────────────────────────────────

def part_library(a):
    texts = used_texts(a.limit, test_files(a))
    r = subprocess.run(["node", str(ROOT / "scripts" / "node" / "pinyin_pro_batch.js"), a.node, "modern"],
                       input="\n".join(texts) + "\n", capture_output=True, text=True, encoding="utf-8", check=True)
    rows = [json.loads(x) for x in r.stdout.splitlines()]
    assert len(rows) == len(texts), (len(rows), len(texts))
    bad = 0
    for k, (t, row) in enumerate(zip(texts, rows)):
        if len(row["v"]) != len(t):  # JavaScript counts a character outside the BMP twice: no pinyin-pro there
            rows[k] = {"v": [None] * len(t), "w": [1] * len(t)}
            bad += 1
    save("pp_modern.json", dict(zip(texts, rows)))
    log(f"pinyin-pro: {len(texts)} sentences ({bad} without pinyin-pro: characters outside the BMP)")


# ─── test files from own-g2p-fine ────────────────────────────────────────────

def write_test(path, title, source, texts, items):
    raw = json.dumps({"title": title, "source": source, "texts": texts, "items": items}, ensure_ascii=False)
    with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as z:
        z.write(raw.encode("utf-8"))


def part_tests(a):
    src = Path(a.g2p_data)
    for name, out, title in [
            ("test_cpp", CPP_TEST, "CPP test (g2pM's CPP test set, Apache-2.0, with own-g2p-fine's corrections; one labelled character a sentence)"),
            ("test_names", NAMES_TEST, "Surname test (own-g2p-fine g2p/names.py test templates; only the surname is labelled)"),
            ("test_places", PLACES_TEST, "Place-name test (own-g2p-fine g2p/places.py test templates; only the place's rare readings are labelled)"),
            ("dev", ARBITER_DEV, "own-g2p-fine dev set (CPP dev and, with --names, g2p/names.py dev sentences): fits the arbiter, never a test")]:
        texts, items, index = [], [], {}
        for line in (src / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            k = index.setdefault(r["text"], len(texts))
            if k == len(texts):
                texts.append(r["text"])
            for i, gold in r["labels"]:
                items.append([k, i, [canon(x) for x in gold.split("|")], None])
        write_test(out, title, a.source or str(src), texts, items)
        log(f"{out.name}: {len(texts)} sentences, {len(items)} labels")


# ─── score ───────────────────────────────────────────────────────────────────

def load_cedict():
    z = fetch(CEDICT_URL, SRC / "cedict.zip")
    ced = defaultdict(list)
    with zipfile.ZipFile(z) as f:
        name = next(n for n in f.namelist() if n.endswith(".u8") or n.endswith(".txt"))
        lines = f.read(name).decode("utf-8").splitlines()
    for line in lines:
        if line.startswith("#") or "[" not in line:
            continue
        head, rest = line.split(" ", 2)[1], line.split("[", 1)[1].split("]", 1)[0]
        syl = [canon(x) for x in rest.split()]
        if len(syl) == len(head) and syl not in ced[head]:
            ced[head].append(syl)
    return ced, sha256(z)


def with_rules(t, i, p):
    c = t[i]
    if c == "着" and i >= 2 and t[i - 1] == "穿" and t[i - 2] == "的":
        return p
    if c == "着" and (i + 1 >= len(t) or t[i + 1] in PUNCT):
        return p
    return rule(t, i, p) or p


def ok(p, gold):
    return p in gold or (bool(p) and any(p[:-1] == x[:-1] and "5" in (p[-1], x[-1]) for x in gold))


class Pipeline:
    def __init__(self, ced, lib, le_guard=False, policy="app", model_words=(), arbiter=None):
        self.ced, self.lib, self.le_guard = ced, lib, le_guard
        self.policy, self.model_words, self.arbiter = policy, set(model_words), arbiter

    def particle(self, t, i, pos):
        if pos not in PARTICLE:
            return False
        return not (self.le_guard and t[i] == "了" and i and t[i - 1] in "不得")

    def resolve(self, t, words, poss, model, probs=None):
        """The app's reading of every character of t. probs: {(t, i): {reading: probability}} of the model."""
        out, lib, at = [None] * len(t), self.lib[t]["v"], 0

        def single(i, c, pos):
            R = [x[0] for x in self.ced.get(c, [])]
            if len(R) == 1:
                return R[0]
            if R:
                if c in POS_RULES and self.particle(t, i, pos) and POS_RULES[c] in R:
                    return POS_RULES[c]
                m = model.get((t, i))
                if m and m in R:
                    return m
                if lib[i] in R:
                    return lib[i]
                return R[0]
            return model.get((t, i)) or lib[i]

        for w, pos in zip(words, poss):
            R = None if self.policy == "words" and w in self.model_words else self.ced.get(w)
            if len(w) == 1:
                out[at] = single(at, w, pos)
            elif R:
                if len(R) == 1:
                    r = R[0]
                else:
                    span = lib[at:at + len(w)]
                    r = span if span in R else R[0]
                out[at:at + len(w)] = r
                if self.policy == "model":
                    for k, c in enumerate(w):
                        m = model.get((t, at + k))
                        if m and m != r[k] and m in [x[0] for x in self.ced.get(c, [])]:
                            out[at + k] = m
                elif self.policy == "arbiter" and len(R) == 1 and probs:
                    for k, c in enumerate(w):
                        m, pr = model.get((t, at + k)), probs.get((t, at + k))
                        if m and pr and m != r[k] and m in [x[0] for x in self.ced.get(c, [])] \
                                and self.arbiter.model_wins(w, r[k], m, pr):
                            out[at + k] = m
            else:
                for k, c in enumerate(w):
                    out[at + k] = single(at + k, c, pos)
            at += len(w)
        return out


def pct(a, n):
    return f"{100 * a / max(1, n):.2f}%"


def part_score(a):
    everyday = Path(a.everyday).resolve() if a.everyday else EVERYDAY
    texts, items = load_everyday(a.limit, everyday)
    title = test_title(everyday)
    ced, ced_hash = load_cedict()
    cpp = defaultdict(set)
    for line in fetch(CPP_URL, SRC / "cpp_polyphonic_chars.txt").read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            c, p = line.split("\t")
            cpp[c].add(canon(p))
    lib = json.loads((OUT / "pp_modern.json").read_text(encoding="utf-8"))
    times = json.loads((OUT / "times.json").read_text(encoding="utf-8")) if (OUT / "times.json").exists() else {}

    segs = {}
    words_pp = {}
    for t, o in lib.items():
        ws, at = [], 0
        while at < len(t):
            n = o["w"][at] or 1
            ws.append(t[at:at + n])
            at += n
        words_pp[t] = [ws, [None] * len(ws)]
    for path in sorted(OUT.glob("words_*.json")):
        segs[path.stem[len("words_"):]] = json.loads(path.read_text(encoding="utf-8"))
    segs["pinyin-pro words"] = words_pp
    segs["no words (characters)"] = {t: [list(t), [None] * len(t)] for t in lib}

    models = {"no model": {}}
    if any(r[3] for r in items):  # g2pW v3's answers exist for the everyday test only
        models["g2pW v3"] = {}
        for k, i, gold, g2pw in items:
            t, c = texts[k], texts[k][i]
            if len(cpp.get(c, ())) > 1:
                models["g2pW v3"][(t, i)] = g2pw
            elif c in cpp:
                models["g2pW v3"][(t, i)] = next(iter(cpp[c]))
    probs = {}
    for path in sorted(OUT.glob("g2p_*.json")):
        g = json.loads(path.read_text(encoding="utf-8"))
        name = path.stem[len("g2p_"):]
        models[name], probs[name] = {}, {}
        for t, v in g.items():
            rs = v["r"] if isinstance(v, dict) else v
            models[name].update({(t, i): r for i, r in enumerate(rs) if r})
            if isinstance(v, dict):
                probs[name].update({(t, int(i)): d for i, d in v["p"].items()})
        if not probs[name]:
            del probs[name]

    mw = a.model_words or ""
    if mw.endswith(".tsv"):  # onlp/mine_words.py output: first column, after the header
        lines = (ROOT / mw if not Path(mw).is_absolute() else Path(mw)).read_text(encoding="utf-8").splitlines()
        model_words = [x.split("\t")[0] for x in lines[1:] if x.strip()]
    else:
        model_words = [w for w in mw.split(",") if w]
    arbiter = None
    if "arbiter" in (a.dict_policy, a.compare_policy):
        from .arbiter import Arbiter
        arbiter = Arbiter(a.arbiter)

    def run(pipe, seg, model, pr):
        cache, sc, got = {}, {"cpp": [0, 0], "other": [0, 0]}, []
        for k, i, gold, _ in items:
            t = texts[k]
            if t not in seg or t not in lib:
                got.append(None)
                continue
            if t not in cache:
                cache[t] = pipe.resolve(t, *seg[t], model, pr)
            p = with_rules(t, i, cache[t][i])
            got.append(p)
            g = "cpp" if len(cpp.get(t[i], ())) > 1 else "other"
            sc[g][0] += ok(p, gold)
            sc[g][1] += 1
        return sc, got

    pipe = Pipeline(ced, lib, a.le_guard, a.dict_policy, model_words, arbiter)
    preds, results = {}, {}
    for sname, seg in segs.items():
        for mname, model in models.items():
            results[sname, mname], preds[sname, mname] = run(pipe, seg, model, probs.get(mname))
    seg_names = list(segs)
    if a.compare_policy and a.baseline:  # the baseline's words read with another policy: a row of its own
        s0 = a.baseline.partition("|")[0].strip()
        if s0 in segs:
            other = Pipeline(ced, lib, a.le_guard, a.compare_policy, model_words, arbiter)
            row = f"{s0} ({ {'words': 'list', 'app': 'dictionary', 'model': 'model wins', 'arbiter': 'arbiter'}[a.compare_policy] })"
            for mname, model in models.items():
                results[row, mname], preds[row, mname] = run(other, segs[s0], model, probs.get(mname))
            seg_names.append(row)
            segs[row] = segs[s0]
    L = ["# Pinyin through the app's pipeline: LTP Small or own-nlp words", "",
         f"Test `{everyday.name}`" + (", 了 after 不/得 not forced to le5 (--le-guard)" if a.le_guard else ", the app's rules")
         + {"app": "", "words": f"; the model reads {len(model_words)} words character by character ({mw}): "
                              f"{' '.join(model_words[:40])}{' ...' if len(model_words) > 40 else ''}",
            "model": "; the model's reading wins inside dictionary words too",
            "arbiter": f"; a learned arbiter ({a.arbiter}) decides between dictionary and model in one-reading words"}[a.dict_policy]
         + (f"; row \"({a.compare_policy})\": the baseline's words with --dict-policy {a.compare_policy}" if a.compare_policy else "")
         + ".", "",
         f"{title}: {len({r[0] for r in items})} sentences, "
         f"{len(items)} labelled characters. CC-CEDICT sha256 {ced_hash[:16]}.", "",
         "Accuracy of the final reading. \"623\" = CPP's polyphones (the characters g2pW knows); \"other\" = the "
         "other characters with 2+ readings in CC-CEDICT.", ""]
    L += ["| words | " + " | ".join(f"{m}: 623 | {m}: other" for m in models) + " |",
          "|---|" + "---|---|" * len(models)]
    for s in seg_names:
        cells = []
        for m in models:
            sc = results[s, m]
            for g in ("cpp", "other"):
                a_, n = sc[g]
                cells.append(f"{pct(a_, n)} ({n - a_})")
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L += ["", "In brackets: errors. The 2026-12-17 study had LTP words + g2pW v3 at 99.44% (168 errors) and "
          "LTP words without a model at 97.15% (849) on the 623 characters of the everyday test; a different CC-CEDICT "
          "release moves these a little.", ""]
    summary = list(L)
    sig = {}
    if a.baseline:
        sig_lines, sig = significance(a.baseline, items, texts, cpp, preds, results, seg_names, list(models))
        L += sig_lines
        summary += sig_lines
    L += confidence(items, texts, probs)

    if times:
        L += ["## Time on the runner (same sentences)", "", "| system | seconds | sentences | CPUs |", "|---|---|---|---|"]
        L += [f"| {k} | {v['seconds']} | {v['texts']} | {v['cpus']} |" for k, v in times.items()]
        L.append("")

    # Same words as LTP
    if "LTP Small" in segs:
        L += ["## Word splitting compared with LTP Small", "", "| words | sentences split exactly like LTP |", "|---|---|"]
        ltp = segs["LTP Small"]
        for s in seg_names:
            if s == "LTP Small":
                continue
            seg = segs[s]
            same = sum(t in seg and seg[t][0] == ltp[t][0] for t in ltp)
            L.append(f"| {s} | {pct(same, len(ltp))} |")
        L.append("")

    # What changes against LTP, model by model
    errors = ["words\tmodel\tsentence\tindex\tchar\tgold\tLTP reading\treading\tLTP words\twords"]
    if "LTP Small" in segs:
        L += ["## Where the reading changes against LTP words", ""]
        for m in models:
            base = preds["LTP Small", m]
            L += [f"### model: {m}", "", "| words | fixed | broken | net | characters most fixed | characters most broken |",
                  "|---|---|---|---|---|---|"]
            for s in seg_names:
                if s in ("LTP Small", "pinyin-pro words", "no words (characters)"):
                    continue
                fixed, broken = Counter(), Counter()
                for (k, i, gold, _), b, p in zip(items, base, preds[s, m]):
                    if b is None or p is None:
                        continue
                    t = texts[k]
                    if ok(b, gold) != ok(p, gold):
                        (fixed if ok(p, gold) else broken)[t[i]] += 1
                        errors.append("\t".join([s, m, t, str(i), t[i], "/".join(gold), b, p,
                                                 " ".join(segs["LTP Small"][t][0]), " ".join(segs[s][t][0])]))
                top = lambda c: " ".join(f"{ch} {n}" for ch, n in c.most_common(8))
                nf, nb = sum(fixed.values()), sum(broken.values())
                L.append(f"| {s} | {nf} | {nb} | {nf - nb:+d} | {top(fixed)} | {top(broken)} |")
            L.append("")
    (OUT / f"errors{a.name}.tsv").write_text("\n".join(errors) + "\n", encoding="utf-8")

    # Examples for the first own-nlp int8 standard with own-g2p, else g2pW v3
    pick_m = next((m for m in models if m not in ("no model", "g2pW v3")), "g2pW v3")
    for s in seg_names:
        if not s.startswith("own-nlp") or "int8" not in s or "LTP Small" not in segs:
            continue
        rows = [e.split("\t") for e in errors[1:]]
        rows = [r for r in rows if r[0] == s and r[1] == pick_m]
        if not rows:
            continue
        L += [f"## Examples: {s}, model {pick_m} (first 25 changes against LTP words)", "",
              "| sentence | char | gold | LTP | own-nlp | LTP words | own-nlp words |", "|---|---|---|---|---|---|---|"]
        for r in rows[:25]:
            L.append(f"| {r[2]} | {r[4]} ({r[3]}) | {r[5]} | {r[6]} | {r[7]} | {r[8]} | {r[9]} |")
        L.append("")
    report = "\n".join(L) + "\n"
    (OUT / f"report{a.name}.md").write_text(report, encoding="utf-8")
    save(f"results{a.name}.json", {f"{s} | {m}": v for (s, m), v in results.items()})
    save(f"significance{a.name}.json", sig)
    (OUT / f"summary{a.name}.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(report)


def mcnemar(b, c):
    """Exact two-sided McNemar p-value: b and c are the characters only one of the two systems gets right."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def significance(baseline, items, texts, cpp, preds, results, seg_names, models, resamples=2000):
    """Every other segmenter with the baseline's model and every other model with the baseline's words,
    against the baseline pair; on CPP's 623 characters and on all the labelled characters."""
    import numpy as np
    s0, _, m0 = baseline.partition("|")
    s0, m0 = s0.strip(), m0.strip()
    if (s0, m0) not in preds:
        return [f"## Significance: baseline {s0} + {m0} not in this run", ""], {}
    group = np.array([len(cpp.get(texts[k][i], ())) > 1 for k, i, _, _ in items])
    sent = np.array([k for k, _, _, _ in items])

    def right(key):
        return np.array([-1 if p is None else int(ok(p, gold)) for p, (_, _, gold, _) in zip(preds[key], items)])

    base = right((s0, m0))
    cells = [(s, m0) for s in seg_names if s != s0] + [(s0, m) for m in models if m != m0]
    rng = np.random.default_rng(13)
    out, L = {}, [f"## Significance against {s0} words + {m0}", "",
                  "Δ: errors of the row minus the baseline's (negative = fewer errors). b / c: characters only the "
                  "baseline / only the row gets right. p: exact McNemar test. 95%: paired bootstrap over sentences "
                  f"({resamples} resamples), interval of Δ. Baseline errors: "
                  + ", ".join(f"{'623' if g == 'cpp' else g} {n - k}" for g, (k, n) in results[s0, m0].items()) + ".", "",
                  "| words | model | 623: Δ | b / c | p | 95% | all: Δ | b / c | p | 95% |", "|---|---|---|---|---|---|---|---|---|---|"]
    for key in cells:
        other = right(key)
        cells_md, rec = [], {}
        for gname, gmask in (("623", group), ("all", np.ones_like(group))):
            mask = gmask & (base >= 0) & (other >= 0)
            b = int(((base == 1) & (other == 0) & mask).sum())
            c = int(((base == 0) & (other == 1) & mask).sum())
            d = np.zeros(len(texts))
            np.add.at(d, sent[mask], (base[mask] - other[mask]).astype(float))  # +1 where the row is wrong and the baseline right
            nz = np.unique(sent[mask])
            dv = d[nz]
            sums = []
            for _ in range(resamples // 100):
                idx = rng.integers(0, len(dv), (100, len(dv)))
                sums.append(dv[idx].sum(1))
            sums = np.concatenate(sums) if len(dv) else np.zeros(1)
            lo, hi = np.percentile(sums, [2.5, 97.5])
            p = mcnemar(b, c)
            rec[gname] = {"delta": b - c, "b": b, "c": c, "p": p, "ci": [float(lo), float(hi)]}
            cells_md += [f"{b - c:+d}", f"{b} / {c}", f"{p:.3f}" if p >= 0.001 else "<0.001", f"{lo:+.0f} … {hi:+.0f}"]
        out[f"{key[0]} | {key[1]}"] = rec
        L.append(f"| {key[0]} | {key[1]} | " + " | ".join(cells_md) + " |")
    L.append("")
    return L, out


def confidence(items, texts, probs):
    """How often the model is right by the probability of its own reading (the model alone, not the pipeline)."""
    if not probs:
        return []
    edges = [0.5, 0.8, 0.95, 0.99]
    names = ["< 0.5", "0.5-0.8", "0.8-0.95", "0.95-0.99", ">= 0.99"]
    L = ["## The model's confidence", "",
         "The model's own reading of the labelled characters it decides (2+ readings in its table), by the probability "
         "it gives that reading: characters / right.", "",
         "| model | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for m, pr in probs.items():
        n, r = Counter(), Counter()
        for k, i, gold, _ in items:
            d = pr.get((texts[k], i))
            if not d:
                continue
            best, p = max(d.items(), key=lambda x: x[1])
            b = sum(p >= e for e in edges)
            n[b] += 1
            r[b] += ok(best, gold)
        L.append(f"| {m} | " + " | ".join(f"{n[b]} / {pct(r[b], n[b])}" if n[b] else "-" for b in range(len(names))) + " |")
    L.append("")
    return L


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["words", "g2p", "library", "score", "tests"])
    ap.add_argument("--limit", type=int, default=0, help="about this many sentences (quick run)")
    ap.add_argument("--ltp", action="store_true", help="also split with LTP Small")
    ap.add_argument("--own", help="own-nlp or own-ws pack folder")
    ap.add_argument("--own-name", default="own-nlp", help="name of --own in the report (own-nlp, own-ws, ...)")
    ap.add_argument("--jieba", action="store_true", help="also split with jieba")
    ap.add_argument("--lac", action="store_true", help="also split with Baidu LAC (its own venv, see run_lac)")
    ap.add_argument("--stanza", help="also split with Stanza zh-hans; its model folder")
    ap.add_argument("--own-models", default="model.int8.onnx,model.onnx")
    ap.add_argument("--g2p", help="own-g2p pack folder")
    ap.add_argument("--joint", help="g2p: read with the reading head of this joint own-nlp pack instead")
    ap.add_argument("--g2p-model", default="model.int8.onnx")
    ap.add_argument("--g2p-name", default="own-g2p int8")
    ap.add_argument("--node", default="build/node", help="folder with pinyin-pro and @pinyin-pro/data installed")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", help="output folder (default build/pipeline)")
    ap.add_argument("--everyday", help="score: test file (default data/everyday.json.gz)")
    ap.add_argument("--le-guard", action="store_true", help="score: 了 after 不/得 is not forced to le5")
    ap.add_argument("--dict-policy", choices=["app", "words", "model", "arbiter"], default="app",
                    help="score: dictionary words against the model (see above)")
    ap.add_argument("--compare-policy", choices=["app", "words", "model", "arbiter"],
                    help="score: also read the baseline's words with this policy, as a row of its own")
    ap.add_argument("--arbiter", default=str(ROOT / "data" / "arbiter.json"), help="score: the arbiter's data/arbiter.json")
    ap.add_argument("--model-words", help="score, --dict-policy words: comma-separated words, or a .tsv of onlp/mine_words.py")
    ap.add_argument("--name", default="", help="score: suffix of the report, errors and results files")
    ap.add_argument("--tests", default=TESTS, help="words, g2p, library: the test files whose sentences to cover")
    ap.add_argument("--baseline", default="", help='score: "words|model" to test the others against, e.g. "jieba|own-g2p-fine-v1 int8"')
    ap.add_argument("--g2p-data", help="tests: own-g2p-fine's build/data (test_cpp.jsonl, test_names.jsonl)")
    ap.add_argument("--source", default="", help="tests: where the files come from (written into them)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out).resolve()
    {"words": part_words, "g2p": part_g2p, "library": part_library, "score": part_score, "tests": part_tests}[a.part](a)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
