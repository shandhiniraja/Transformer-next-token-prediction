"""A mini GPT-style Transformer language model, written from scratch in PyTorch.

Only basic tensor operations and nn.Linear / nn.Embedding / nn.LayerNorm are used.
NO pretrained models and NO nn.MultiheadAttention / nn.Transformer layers.

Data flow for a batch of token IDs  (B = batch, T = sequence length, C = d_model):

    ids (B,T)
      -> token embedding (B,T,C)  + positional encoding (T,C)
      -> N x TransformerBlock:
             x = x + SelfAttention(LayerNorm(x))     # residual connection #1
             x = x + FeedForward(LayerNorm(x))       # residual connection #2
      -> final LayerNorm
      -> Linear to vocabulary size  -> logits (B,T,V)
      -> softmax (done in loss / generation) -> next-token probabilities
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 5000
    block_size: int = 64      # maximum context length (tokens)
    d_model: int = 128        # embedding size
    n_heads: int = 4          # attention heads (d_model must be divisible by n_heads)
    n_layers: int = 3         # number of Transformer blocks
    d_ff: int = 512           # hidden size of the feed-forward network
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Vaswani et al., 2017).

        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Self-attention has no sense of word order by itself, so we add these
    position-dependent vectors to the token embeddings.
    """

    def __init__(self, d_model: int, max_len: int, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)           # (max_len, 1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe, persistent=False)                             # not a trainable parameter

    def forward(self, x: torch.Tensor) -> torch.Tensor:                              # x: (B, T, C)
        return self.dropout(x + self.pe[: x.size(1)])


class CausalSelfAttention(nn.Module):
    """Multi-head scaled dot-product self-attention with a causal mask.

        Q = X W_q,  K = X W_k,  V = X W_v
        Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) + mask ) V

    The causal mask sets scores for *future* positions to -inf so that token t
    can only look at tokens 0..t. This is what makes next-token prediction valid.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads

        # Learnable projections for Query, Key and Value
        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model)       # output projection (mixes the heads)

        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # Lower-triangular matrix of ones: position i may attend to j <= i
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size)).view(1, 1, cfg.block_size, cfg.block_size)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        B, T, C = x.shape

        # 1) Project to queries, keys, values and split into heads -> (B, heads, T, head_dim)
        q = self.w_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # 2) Scaled dot-product scores: (B, heads, T, T)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 3) Causal masking: block attention to future tokens
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        # 4) Softmax -> attention weights (each row sums to 1)
        weights = F.softmax(scores, dim=-1)

        # 5) Weighted sum of the value vectors, then merge heads back to (B, T, C)
        out = (self.attn_dropout(weights) @ v).transpose(1, 2).contiguous().view(B, T, C)
        out = self.resid_dropout(self.w_o(out))

        return (out, weights) if return_attention else (out, None)


class FeedForward(nn.Module):
    """Position-wise feed-forward network:  Linear -> GELU -> Linear."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff),
            nn.GELU(),
            nn.Linear(cfg.d_ff, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """One decoder block (pre-LayerNorm variant, as used by GPT-2)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        attn_out, weights = self.attn(self.ln1(x), return_attention)
        x = x + attn_out                    # residual connection around attention
        x = x + self.ffn(self.ln2(x))       # residual connection around feed-forward
        return x, weights


class MiniGPT(nn.Module):
    """Decoder-only Transformer language model."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_enc = PositionalEncoding(cfg.d_model, cfg.block_size, cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying: the output layer re-uses the embedding matrix (fewer parameters)
        self.lm_head.weight = self.token_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, ids: torch.Tensor, targets: torch.Tensor | None = None, return_attention: bool = False):
        """
        ids:     (B, T) token IDs
        targets: (B, T) the next-token IDs (optional, used for the loss)
        Returns: logits (B, T, V), loss (or None), list of attention maps (or None)
        """
        B, T = ids.shape
        if T > self.cfg.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.cfg.block_size}")

        x = self.token_emb(ids) * math.sqrt(self.cfg.d_model)   # scale embeddings (as in the original paper)
        x = self.pos_enc(x)

        attn_maps = [] if return_attention else None
        for block in self.blocks:
            x, weights = block(x, return_attention)
            if return_attention:
                attn_maps.append(weights)

        x = self.ln_f(x)
        logits = self.lm_head(x)                                 # (B, T, V)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, attn_maps

    @torch.no_grad()
    def next_token_probs(self, ids: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
        """Softmax probability distribution over the next token, shape (V,)."""
        ids = ids[:, -self.cfg.block_size :]                     # crop to the context window
        logits, _, _ = self(ids)
        logits = logits[:, -1, :] / max(temperature, 1e-5)       # only the last position matters
        return F.softmax(logits, dim=-1).squeeze(0)


if __name__ == "__main__":
    cfg = ModelConfig(vocab_size=100, block_size=16, d_model=32, n_heads=2, n_layers=2, d_ff=64)
    model = MiniGPT(cfg)
    x = torch.randint(0, 100, (2, 16))
    logits, loss, attn = model(x, x, return_attention=True)
    print("logits:", tuple(logits.shape), "| loss:", round(loss.item(), 3), "| expected ~", round(math.log(100), 3))
    # Causality check: changing a FUTURE token must not change earlier outputs
    x2 = x.clone(); x2[:, -1] = (x2[:, -1] + 1) % 100
    model.eval()
    a, _, _ = model(x); b, _, _ = model(x2)
    print("causal OK:", torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6))
    print("attention rows sum to 1:", torch.allclose(attn[0].sum(-1), torch.ones(2, 2, 16)))
