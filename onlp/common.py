"""Shared helpers: pinned sources, downloads, the JSONL format, tag schemes, splitting long text."""

import hashlib
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_CHARS = 126  # characters per model call: + [CLS] and [SEP] = 128 tokens

# Pinned sources (downloaded by prepare.py, never committed).
SIGHAN_URL = "http://sighan.cs.uchicago.edu/bakeoff2005/data/icwb2-data.zip"  # PKU and MSR word splitting
UD_COMMIT = "b79a1c2f7ba7f9b264808d91c6886a67b7f847a3"  # UD_Chinese-GSDSimp: words, UPOS, XPOS (CC BY-SA 4.0)
UD_URL = f"https://raw.githubusercontent.com/UniversalDependencies/UD_Chinese-GSDSimp/{UD_COMMIT}/zh_gsdsimp-ud-{{split}}.conllu"
MSRA_REVISION = "d638146691543bb15c5794716fdeb7c4ed98e854"  # levow/msra_ner, refs/convert/parquet
MSRA_URL = f"https://huggingface.co/datasets/levow/msra_ner/resolve/{MSRA_REVISION}/msra_ner/{{split}}/0000.parquet"
SHA256 = {
    "icwb2-data.zip": "296c54adf4abc3702eca0cbce70b55fe22a344ea02d33175a4d1183e074072b4",
    "zh_gsdsimp-ud-train.conllu": "afa9d230acde5173c779d9a1b270a1da0c2174df47fbc74151c4c9958d113d02",
    "zh_gsdsimp-ud-dev.conllu": "bd494a95dc3ba35005141daf44f35f51b5bc3497c6921fc2af419313e01857b1",
    "zh_gsdsimp-ud-test.conllu": "5af5c5b74afb334f2d4f6e95e32764a22569c809726edaa2be59761616452f0b",
    "msra_train.parquet": "b0f3692ba10ebcb97c7bd1d8b4a408aca6da4a3058d1e9f81845fa50c1a73b01",
    "msra_test.parquet": "6e11e8dd4211c656435a3716e83a25fdee4bf7266327de37616be3c8e24b596e",
}

BMES = ["B", "M", "E", "S"]
MSRA_TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]  # order of the parquet's ner_tags
PUNCT = set("。！？；，、：…!?;,.")

# Which heads a row of each source trains: source -> {task: field}.
SOURCE_TASKS = {
    "pku": {"cws_pku": "words"},
    "msr": {"cws_msr": "words"},
    "ud": {"cws_ud": "words", "upos_ud": "upos", "xpos_ud": "xpos"},
    "msra": {"ner_msra": "ents"},
    "g2p": {"reading": "reading"},  # own-g2p-model's polyphone readings (onlp/g2pjoint.py)
}


def log(*a):
    print(*a, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest):
    """Download once (later calls reuse the file) and check the pinned hash when there is one."""
    dest = Path(dest)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "own-nlp-models"})
        token = os.environ.get("HF_TOKEN")
        if token and "huggingface.co" in url:
            req.add_header("Authorization", f"Bearer {token}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    want = SHA256.get(dest.name)
    if want and sha256(dest) != want:
        dest.unlink()
        raise RuntimeError(f"{dest.name}: hash differs from the pinned one")
    return dest


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path, limit=0):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
            if limit and len(out) >= limit:
                break
    return out


SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
PAD, UNK, CLS, SEP = 0, 1, 2, 3


class Vocab:
    def __init__(self, tokens):
        self.tokens = list(tokens)
        self.index = {t: k for k, t in enumerate(self.tokens)}

    @classmethod
    def load(cls, path):
        return cls(Path(path).read_text(encoding="utf-8").rstrip("\n").split("\n"))

    def save(self, path):
        Path(path).write_text("\n".join(self.tokens) + "\n", encoding="utf-8", newline="\n")

    def encode(self, text):
        return [CLS] + [self.index.get(c.lower(), UNK) for c in text] + [SEP]


# ---- tag schemes -------------------------------------------------------------------------------------

def bmes(words):
    tags = []
    for w in words:
        tags += ["S"] if len(w) == 1 else ["B"] + ["M"] * (len(w) - 2) + ["E"]
    return tags


def words_from_bmes(text, tags):
    """Words of text from a BMES sequence (a word ends at E or S; anything else is tolerated)."""
    words, start = [], 0
    for i, t in enumerate(tags):
        if i > start and t in ("B", "S"):
            words.append(text[start:i])
            start = i
        if t in ("E", "S"):
            words.append(text[start:i + 1])
            start = i + 1
    if start < len(text):
        words.append(text[start:])
    return words


def per_char(words, tags):
    """A word-level tag copied to each character of the word."""
    return [t for w, t in zip(words, tags) for _ in w]


def bio(n, ents):
    tags = ["O"] * n
    for s, e, t in ents:
        tags[s] = "B-" + t
        for i in range(s + 1, e):
            tags[i] = "I-" + t
    return tags


def spans_from_bio(tags):
    """[(start, end, type)], end exclusive. A stray I-X starts an entity."""
    out, cur = [], None
    for i, t in enumerate(tags + ["O"]):
        if t.startswith("I-") and cur and cur[2] == t[2:]:
            continue
        if cur:
            out.append((cur[0], i, cur[2]))
            cur = None
        if t != "O":
            cur = (i, None, t[2:])
    return out


def offsets(words):
    out, at = [], 0
    for w in words:
        out.append((at, at + len(w)))
        at += len(w)
    return out


# ---- long text -----------------------------------------------------------------------------------------

def cut_points(text, allowed=None, max_chars=MAX_CHARS):
    """
    Piece boundaries [0, ..., len(text)] with pieces of at most max_chars. Cuts are made at positions in
    `allowed` (all positions if None), preferably right after punctuation, as late as possible.
    """
    n = len(text)
    cuts, s = [0], 0
    while n - s > max_chars:
        window = range(s + max_chars, s, -1)
        ok = [c for c in window if allowed is None or c in allowed]
        punct = [c for c in ok if text[c - 1] in PUNCT and c - s >= max_chars // 3]
        c = punct[0] if punct else ok[0] if ok else s + max_chars
        cuts.append(c)
        s = c
    cuts.append(n)
    return cuts


def split_row(row, max_chars=MAX_CHARS):
    """A training row cut into rows of at most max_chars, never inside a word or an entity."""
    text = row["text"]
    if len(text) <= max_chars:
        return [row]
    if "words" in row:
        allowed = {e for _, e in offsets(row["words"])}
    else:
        inside = {i for s, e, _ in row.get("ents", []) for i in range(s + 1, e)}
        allowed = set(range(1, len(text))) - inside
    cuts = cut_points(text, allowed, max_chars)
    out = []
    for a, b in zip(cuts, cuts[1:]):
        r = {"src": row["src"], "text": text[a:b]}
        if "words" in row:
            keep = [k for k, (s, e) in enumerate(offsets(row["words"])) if a <= s and e <= b]
            if not keep or offsets(row["words"])[keep[0]][0] != a or offsets(row["words"])[keep[-1]][1] != b:
                continue  # a hard cut inside a word: drop the piece
            r["words"] = [row["words"][k] for k in keep]
            for f in ("upos", "xpos"):
                if f in row:
                    r[f] = [row[f][k] for k in keep]
        if "ents" in row:
            r["ents"] = [[s - a, e - a, t] for s, e, t in row["ents"] if a <= s and e <= b]
        out.append(r)
    return out


def targets(row):
    """{task: one tag per character} for the heads this row trains."""
    n = len(row["text"])
    out = {}
    for task, field in SOURCE_TASKS[row["src"]].items():
        if field == "words":
            out[task] = bmes(row["words"])
        elif field == "ents":
            out[task] = bio(n, row["ents"])
        elif field == "reading":
            out[task] = [None] * n
            for i, p in row["reading"]:
                out[task][i] = p
        else:
            out[task] = per_char(row["words"], row[field])
        assert len(out[task]) == n, (task, row["text"])
    return out
