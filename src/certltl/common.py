"""Shared pieces for the verification experiments: codecs, the formula trie, constrained decoding.

A codec turns a sentence into encoder ids split as (task prefix | command tokens | EOS) and a
formula into target ids ending in EOS. The command tokens are the ones the input region perturbs,
matching attack_mask in adversarial.py.
"""

import json
from pathlib import Path

import torch

from certltl.minit5 import MiniT5

PREFIX = "translate English to LTL: "
PAD, EOS, UNK = 0, 1, 2  # T5's pad/eos ids; the tiny model's compact vocabulary keeps them


class T5Codec:
    """Pretrained T5: its own sentencepiece ids, with the task prefix."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.prefix = tokenizer(PREFIX, add_special_tokens=False).input_ids

    def src(self, sentence):
        cmd = self.tok(sentence, add_special_tokens=False).input_ids
        return self.prefix, cmd, [EOS]

    def tgt(self, formula):
        return self.tok(formula).input_ids  # ends in EOS


class CompactCodec:
    """Tiny model: T5's sentencepiece tokens remapped to a compact vocabulary, no task prefix.

    Tokens never seen in training map to UNK. The T5 tokenizer is only used for segmentation.
    """

    def __init__(self, tokenizer, vocab):
        self.tok = tokenizer
        self.vocab = vocab  # T5 id -> compact id
        self.prefix = []

    @classmethod
    def build(cls, tokenizer, sentences, formulas):
        vocab = {PAD: PAD, EOS: EOS}
        nxt = 3
        for text in list(sentences) + list(formulas):
            for t in tokenizer(text, add_special_tokens=False).input_ids:
                if t not in vocab:
                    vocab[t] = nxt
                    nxt += 1
        return cls(tokenizer, vocab)

    @property
    def size(self):
        return max(self.vocab.values()) + 1

    def _map(self, ids):
        return [self.vocab.get(t, UNK) for t in ids]

    def src(self, sentence):
        return [], self._map(self.tok(sentence, add_special_tokens=False).input_ids), [EOS]

    def tgt(self, formula):
        return self._map(self.tok(formula, add_special_tokens=False).input_ids) + [EOS]


def build_trie(codec, formulas):
    """Map each target-id prefix (tuple) to the sorted ids that can follow it."""
    children = {}
    for f in formulas:
        ids = codec.tgt(f)
        for i in range(len(ids)):
            children.setdefault(tuple(ids[:i]), set()).add(ids[i])
    return {k: sorted(v) for k, v in children.items()}


@torch.no_grad()
def constrained_greedy(model, codec, trie, sentences, device, batch_size=128, max_steps=64):
    """Greedy decoding restricted to the trie: every output is one of the canonical formulas."""
    return constrained_greedy_ids(model, trie, [sum(codec.src(s), []) for s in sentences], device,
                                  batch_size, max_steps)


@torch.no_grad()
def constrained_greedy_ids(model, trie, encoder_ids, device, batch_size=128, max_steps=64):
    """constrained_greedy on already-encoded inputs (lists of encoder token ids)."""
    model.eval()
    outs = []
    for i in range(0, len(encoder_ids), batch_size):
        enc = encoder_ids[i : i + batch_size]
        chunk = enc
        L = max(map(len, enc))
        ids = torch.tensor([e + [PAD] * (L - len(e)) for e in enc], device=device)
        pad_mask = torch.tensor([[1] * len(e) + [0] * (L - len(e)) for e in enc], device=device).bool()
        prefixes = [[] for _ in chunk]
        done = [False] * len(chunk)
        for _ in range(max_steps):
            dec = torch.tensor([[PAD] + p for p in prefixes], device=device)  # equal lengths
            logits = model(ids, dec, pad_mask)[:, -1, :]
            for j, p in enumerate(prefixes):
                if done[j]:
                    p.append(PAD)
                    continue
                allowed = trie.get(tuple(p))
                if not allowed:
                    done[j] = True
                    p.append(PAD)
                    continue
                row = logits[j, allowed]
                tok = allowed[int(row.argmax())]
                p.append(tok)
                if tok == EOS:
                    done[j] = True
            if all(done):
                break
        for p in prefixes:
            out = []
            for t in p:
                out.append(t)
                if t == EOS:
                    break
            outs.append(out)
    return outs


def load_model(kind, path, device):
    """kind 't5': a Hugging Face checkpoint dir; 'mini': a MiniT5 .pt saved by train_tiny.py."""
    if kind == "t5":
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path)
        hf = AutoModelForSeq2SeqLM.from_pretrained(path)
        return MiniT5.from_hf(hf).to(device).eval(), T5Codec(tok)
    from transformers import AutoTokenizer
    model, blob = MiniT5.load(path)
    tok = AutoTokenizer.from_pretrained(blob["tokenizer"])
    return model.to(device).eval(), CompactCodec(tok, blob["vocab"])


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
