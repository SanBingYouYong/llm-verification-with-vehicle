"""A minimal, pure-PyTorch T5 (v1.0: ReLU feed-forward, RMS layer norm, relative position bias).

Written for bound propagation (auto_LiRPA): no Hugging Face code, no caches, no dynamic shapes,
and position biases/masks precomputed as constants. It loads a Hugging Face T5 state dict
(`from_hf`) or can be trained from scratch with a small config (train_tiny.py).

This module must not import transformers: the verification script runs it in α,β-CROWN's
environment, which does not have it.
"""

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class MiniT5Config:
    vocab_size: int
    d_model: int = 512
    d_kv: int = 64
    d_ff: int = 2048
    num_heads: int = 8
    num_layers: int = 6
    num_decoder_layers: int = 6
    num_buckets: int = 32
    max_distance: int = 128
    eps: float = 1e-6
    tie_embeddings: bool = True      # T5 v1.0: lm_head = shared embedding, outputs scaled by d_model^-0.5
    target_vocab_size: int | None = None  # untied models may use a separate (smaller) output vocabulary
    norm: str = "rms"  # "rms" (T5) or "novar": (x - mean) * w + b, linear, as in Shi et al. 2020

    def to_dict(self):
        return asdict(self)


def relative_position_bucket(relative_position, bidirectional, num_buckets, max_distance):
    """Same bucketing as Hugging Face's T5Attention._relative_position_bucket."""
    buckets = torch.zeros_like(relative_position)
    if bidirectional:
        num_buckets //= 2
        buckets += (relative_position > 0).long() * num_buckets
        relative_position = relative_position.abs()
    else:
        relative_position = -torch.min(relative_position, torch.zeros_like(relative_position))
    max_exact = num_buckets // 2
    is_small = relative_position < max_exact
    large = max_exact + (
        torch.log(relative_position.float().clamp_min(1) / max_exact)
        / math.log(max_distance / max_exact) * (num_buckets - max_exact)
    ).long()
    large = torch.min(large, torch.full_like(large, num_buckets - 1))
    return buckets + torch.where(is_small, relative_position, large)


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)  # pow, not x*x: auto_LiRPA then knows it is >= 0
        return x * torch.reciprocal(torch.sqrt(var + self.eps)) * self.weight


class NoVarNorm(nn.Module):
    """Layer norm without the variance division (Shi et al. 2020): a linear map, easy to bound."""

    def __init__(self, d, eps=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))

    def forward(self, x):
        return (x - x.mean(-1, keepdim=True)) * self.weight + self.bias


def make_norm(cfg):
    return NoVarNorm(cfg.d_model) if cfg.norm == "novar" else RMSNorm(cfg.d_model, cfg.eps)


class Attention(nn.Module):
    """Multi-head attention without score scaling (T5). Shapes: x [B, Lq, D], kv [B, Lk, D]."""

    def __init__(self, cfg):
        super().__init__()
        inner = cfg.num_heads * cfg.d_kv
        self.h, self.dk = cfg.num_heads, cfg.d_kv
        self.q = nn.Linear(cfg.d_model, inner, bias=False)
        self.k = nn.Linear(cfg.d_model, inner, bias=False)
        self.v = nn.Linear(cfg.d_model, inner, bias=False)
        self.o = nn.Linear(inner, cfg.d_model, bias=False)

    def forward(self, x, kv, bias):
        B, Lq, _ = x.shape
        Lk = kv.shape[1]
        q = self.q(x).reshape(B, Lq, self.h, self.dk).transpose(1, 2)
        k = self.k(kv).reshape(B, Lk, self.h, self.dk).transpose(1, 2)
        v = self.v(kv).reshape(B, Lk, self.h, self.dk).transpose(1, 2)
        # (k q^T)^T rather than q k^T: identical maths, but in the decoder's first cross-attention q is a
        # constant (fixed decoder prefix), and auto_LiRPA (June 2026) bounds a constant-first matmul wrongly
        # when its bounds are requested directly (softmax="lse" asks for them): unsound CROWN bounds.
        scores = torch.matmul(k, q.transpose(2, 3)).transpose(2, 3)
        if bias is not None:
            scores = scores + bias
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, Lq, self.h * self.dk)
        return self.o(out)


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.wi = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.wo = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.wo(torch.relu(self.wi(x)))


class EncoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1, self.attn = make_norm(cfg), Attention(cfg)
        self.ln2, self.ff = make_norm(cfg), FeedForward(cfg)

    def forward(self, x, bias):
        h = self.ln1(x)
        x = x + self.attn(h, h, bias)
        return x + self.ff(self.ln2(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1, self.self_attn = make_norm(cfg), Attention(cfg)
        self.ln2, self.cross_attn = make_norm(cfg), Attention(cfg)
        self.ln3, self.ff = make_norm(cfg), FeedForward(cfg)

    def forward(self, y, enc, self_bias):
        h = self.ln1(y)
        y = y + self.self_attn(h, h, self_bias)
        y = y + self.cross_attn(self.ln2(y), enc, None)
        return y + self.ff(self.ln3(y))


class MiniT5(nn.Module):
    def __init__(self, cfg: MiniT5Config):
        super().__init__()
        self.cfg = cfg
        self.shared = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.enc_rel = nn.Embedding(cfg.num_buckets, cfg.num_heads)
        self.dec_rel = nn.Embedding(cfg.num_buckets, cfg.num_heads)
        self.encoder = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.num_layers))
        self.decoder = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_decoder_layers))
        self.enc_ln = make_norm(cfg)
        self.dec_ln = make_norm(cfg)
        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.dec_embed = nn.Embedding(cfg.target_vocab_size, cfg.d_model)
            self.lm_head = nn.Linear(cfg.d_model, cfg.target_vocab_size, bias=False)

    # ---- constants -------------------------------------------------------------------------
    def encoder_bias(self, L, device=None):
        pos = torch.arange(L, device=device)
        b = relative_position_bucket(pos[None, :] - pos[:, None], True, self.cfg.num_buckets,
                                     self.cfg.max_distance)
        return self.enc_rel(b).permute(2, 0, 1).unsqueeze(0).contiguous()  # [1, H, L, L]

    def decoder_bias(self, L, device=None, mask_value=-1e4):
        pos = torch.arange(L, device=device)
        b = relative_position_bucket(pos[None, :] - pos[:, None], False, self.cfg.num_buckets,
                                     self.cfg.max_distance)
        bias = self.dec_rel(b).permute(2, 0, 1).unsqueeze(0)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), diagonal=1)
        return (bias + causal * mask_value).contiguous()  # [1, H, L, L]

    def target_embedding(self):
        return self.shared if self.cfg.tie_embeddings else self.dec_embed

    # ---- forward pieces ---------------------------------------------------------------------
    def encode(self, embeds, bias):
        x = embeds
        for layer in self.encoder:
            x = layer(x, bias)
        return self.enc_ln(x)

    def decode(self, dec_embeds, enc, bias):
        y = dec_embeds
        for layer in self.decoder:
            y = layer(y, enc, bias)
        y = self.dec_ln(y)
        if self.cfg.tie_embeddings:
            return torch.matmul(y * (self.cfg.d_model ** -0.5), self.shared.weight.t())
        return self.lm_head(y)

    def forward(self, input_ids, decoder_input_ids, enc_pad_mask=None):
        """Training/eval forward with padding. enc_pad_mask: [B, L] True at real tokens."""
        Le, Ld = input_ids.shape[1], decoder_input_ids.shape[1]
        enc_bias = self.encoder_bias(Le, input_ids.device)
        if enc_pad_mask is not None:
            enc_bias = enc_bias + (~enc_pad_mask)[:, None, None, :] * -1e9
        enc = self.encode(self.shared(input_ids), enc_bias)
        dec_bias = self.decoder_bias(Ld, input_ids.device, mask_value=-1e9)
        y = self.target_embedding()(decoder_input_ids)
        for layer in self.decoder:
            h = layer.ln1(y)
            y = y + layer.self_attn(h, h, dec_bias)
            cross_bias = None if enc_pad_mask is None else (~enc_pad_mask)[:, None, None, :] * -1e9
            y = y + layer.cross_attn(layer.ln2(y), enc, cross_bias)
            y = y + layer.ff(layer.ln3(y))
        y = self.dec_ln(y)
        if self.cfg.tie_embeddings:
            return torch.matmul(y * (self.cfg.d_model ** -0.5), self.shared.weight.t())
        return self.lm_head(y)

    # ---- I/O -------------------------------------------------------------------------------
    @classmethod
    def from_hf(cls, hf_model):
        """Copy weights from a Hugging Face T5ForConditionalGeneration (v1.0, ReLU, tied)."""
        c = hf_model.config
        assert c.feed_forward_proj == "relu" and c.tie_word_embeddings
        cfg = MiniT5Config(vocab_size=c.vocab_size, d_model=c.d_model, d_kv=c.d_kv, d_ff=c.d_ff,
                           num_heads=c.num_heads, num_layers=c.num_layers,
                           num_decoder_layers=c.num_decoder_layers,
                           num_buckets=c.relative_attention_num_buckets,
                           max_distance=c.relative_attention_max_distance, eps=c.layer_norm_epsilon)
        m = cls(cfg)
        sd = hf_model.state_dict()
        new = {"shared.weight": sd["shared.weight"],
               "enc_rel.weight": sd["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"],
               "dec_rel.weight": sd["decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"],
               "enc_ln.weight": sd["encoder.final_layer_norm.weight"],
               "dec_ln.weight": sd["decoder.final_layer_norm.weight"]}
        for i in range(cfg.num_layers):
            p = f"encoder.block.{i}.layer."
            for w in "qkvo":
                new[f"encoder.{i}.attn.{w}.weight"] = sd[p + f"0.SelfAttention.{w}.weight"]
            new[f"encoder.{i}.ln1.weight"] = sd[p + "0.layer_norm.weight"]
            new[f"encoder.{i}.ln2.weight"] = sd[p + "1.layer_norm.weight"]
            new[f"encoder.{i}.ff.wi.weight"] = sd[p + "1.DenseReluDense.wi.weight"]
            new[f"encoder.{i}.ff.wo.weight"] = sd[p + "1.DenseReluDense.wo.weight"]
        for i in range(cfg.num_decoder_layers):
            p = f"decoder.block.{i}.layer."
            for w in "qkvo":
                new[f"decoder.{i}.self_attn.{w}.weight"] = sd[p + f"0.SelfAttention.{w}.weight"]
                new[f"decoder.{i}.cross_attn.{w}.weight"] = sd[p + f"1.EncDecAttention.{w}.weight"]
            new[f"decoder.{i}.ln1.weight"] = sd[p + "0.layer_norm.weight"]
            new[f"decoder.{i}.ln2.weight"] = sd[p + "1.layer_norm.weight"]
            new[f"decoder.{i}.ln3.weight"] = sd[p + "2.layer_norm.weight"]
            new[f"decoder.{i}.ff.wi.weight"] = sd[p + "2.DenseReluDense.wi.weight"]
            new[f"decoder.{i}.ff.wo.weight"] = sd[p + "2.DenseReluDense.wo.weight"]
        m.load_state_dict(new)
        return m

    def save(self, path, extra=None):
        torch.save({"config": self.cfg.to_dict(), "state_dict": self.state_dict(), **(extra or {})}, path)

    @classmethod
    def load(cls, path, map_location="cpu"):
        blob = torch.load(path, map_location=map_location, weights_only=False)
        m = cls(MiniT5Config(**blob["config"]))
        m.load_state_dict(blob["state_dict"])
        return m, blob


class StepMargins(nn.Module):
    """The function verified at one decoding step: encoder input embeddings -> logit margins.

    Input x: [1, n_enc, D], the whole encoder input (task prefix, command tokens, EOS). The input
    region gives the prefix and EOS positions zero width, so only the command tokens move. Taking the
    whole sequence as input keeps placement ops out of the bounded graph: auto_LiRPA rejects
    tensor-valued boxes through concatenation, mis-indexes a constant-first matmul in batched CROWN,
    and cannot trace pad. Fixed: the decoder prefix (a branch of the output tree).
    Output: [1, K] with logit[target] - logit[c] for each competitor c. All margins > 0 over the
    region means `target` is the argmax at this step for every input in it.
    """

    def __init__(self, model, n_enc, dec_prefix_ids, target, competitors):
        super().__init__()
        self.m = model
        dev = model.shared.weight.device
        self.register_buffer("enc_bias", model.encoder_bias(n_enc, dev).detach().clone())
        demb = model.target_embedding().weight
        self.register_buffer("dec", demb[dec_prefix_ids].unsqueeze(0).detach().clone())
        self.register_buffer("dec_bias", model.decoder_bias(len(dec_prefix_ids), dev).detach().clone())
        self.target, self.competitors = int(target), [int(c) for c in competitors]
        # Output layer folded into margin rows: (W[target] - W[c]) . h
        W = model.shared.weight if model.cfg.tie_embeddings else model.lm_head.weight
        scale = model.cfg.d_model ** -0.5 if model.cfg.tie_embeddings else 1.0
        self.register_buffer("C", ((W[self.target][None, :] - W[self.competitors]) * scale).detach().clone())

    def forward(self, x):
        enc = self.m.encode(x, self.enc_bias)
        y = self.dec
        for layer in self.m.decoder:
            y = layer(y, enc, self.dec_bias)
        y = self.m.dec_ln(y)
        h = y[:, -1, :]  # last decoder position predicts the next token
        return torch.matmul(h, self.C.t())
