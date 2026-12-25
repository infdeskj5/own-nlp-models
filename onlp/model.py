"""
The model: a small Chinese BERT encoder (the same as own-g2p: hfl/rbt6, vocabulary cut to single characters)
and one linear head per task, all reading the same pass over the sentence:

  cws_pku, cws_msr, cws_ud   word splitting, BMES per character, one head per splitting standard
  upos_ud, xpos_ud           part of speech, the word's tag on each of its characters
  ner_msra                   persons, places, organisations, BIO per character

Input and positions are those of own-g2p (character k of the text is token k+1, after [CLS]), so a reading
head can later be trained on the same encoder.
"""

import numpy as np
import torch

from .common import PAD, SPECIAL, Vocab, targets  # noqa: F401
IGNORE = -100


def encode_rows(rows, vocab, labels):
    """[(token ids, {task: tag ids})]"""
    index = {t: {x: k for k, x in enumerate(v)} for t, v in labels.items()}
    out = []
    for r in rows:
        ys = {t: np.array([index[t].get(x, IGNORE) for x in tags], dtype=np.int16)
              for t, tags in targets(r).items() if t in index}
        if ys:
            out.append((np.array(vocab.encode(r["text"]), dtype=np.int32), ys))
    return out


def collate(samples, tasks):
    """ids, attention mask, {task: labels [batch, length]} (IGNORE where a sample has no label for the task)."""
    n = max(len(s[0]) for s in samples)
    ids = np.zeros((len(samples), n), dtype=np.int64)
    att = np.zeros_like(ids)
    ys = {}
    for b, (tok, lab) in enumerate(samples):
        ids[b, :len(tok)] = tok
        att[b, :len(tok)] = 1
        for t, y in lab.items():
            if t not in ys:
                ys[t] = np.full((len(samples), n), IGNORE, dtype=np.int64)
            ys[t][b, 1:1 + len(y)] = y
    return torch.from_numpy(ids), torch.from_numpy(att), {t: torch.from_numpy(y) for t, y in ys.items() if t in tasks}


class MultiTagger(torch.nn.Module):
    def __init__(self, encoder, tasks, dropout=0.1):
        """tasks: [(name, number of labels)], in output order."""
        super().__init__()
        self.encoder = encoder
        self.tasks = [t for t, _ in tasks]
        self.dropout = torch.nn.Dropout(dropout)
        self.heads = torch.nn.ModuleDict({t: torch.nn.Linear(encoder.config.hidden_size, n) for t, n in tasks})

    def forward(self, input_ids, attention_mask):
        h = self.dropout(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        return tuple(self.heads[t](h) for t in self.tasks)


def build(encoder_name, revision, tasks, chars):
    """
    The pretrained encoder with its vocabulary cut to single characters, plus any character of `chars` it
    lacks (embedding = mean of the others). Same procedure as own-g2p.
    """
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(encoder_name, revision=revision)
    enc = AutoModel.from_pretrained(encoder_name, revision=revision, add_pooling_layer=False)
    old = tok.get_vocab()
    keep = [t for t in SPECIAL if t in old]
    assert keep == SPECIAL, "the encoder's vocabulary lacks a special token"
    keep += sorted((t for t in old if len(t) == 1 and t not in SPECIAL), key=old.get)
    have = set(keep)
    extra = sorted(c for c in chars if c not in have and c.lower() == c)
    emb = enc.get_input_embeddings().weight.data
    new = torch.cat([emb[[old[t] for t in keep]], emb.mean(0, keepdim=True).repeat(len(extra), 1)])
    layer = torch.nn.Embedding(new.shape[0], new.shape[1], padding_idx=PAD)
    layer.weight.data.copy_(new)
    enc.set_input_embeddings(layer)
    enc.config.vocab_size = new.shape[0]
    return MultiTagger(enc, tasks), Vocab(keep + extra), len(extra)


def from_config(config, **kw):
    """An untrained model with the shapes in config (for loading a checkpoint)."""
    from transformers import AutoConfig, AutoModel
    c = AutoConfig.from_pretrained(config["encoder"], revision=config["revision"])
    c.vocab_size = config["vocab_size"]
    enc = AutoModel.from_config(c, add_pooling_layer=False, **kw)
    return MultiTagger(enc, [tuple(t) for t in config["tasks"]])
