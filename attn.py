import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ─────────────────────────────────────────
# 1. CONFIG
# ─────────────────────────────────────────

class GPTConfig:
    # multiple of 128 instead of 50257
    # ref https://recsysml.substack.com/i/182108517/vocabulary-padding
    vocab_size = 50304
    block_size = 1024
    n_layer    = 12
    n_head     = 12
    n_embd     = 768
    dropout    = 0.1

# ─────────────────────────────────────────
# 2. CAUSAL SELF_ATTENTION
# ─────────────────────────────────────────
class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        self.proj = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.output_proj = nn.Linear(config.n_embd, config.n_embd)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = dd.Dropout(config.dropout)

        # Causal mask: upper triangle = -inf so future tokens are invisible
        # the 1, 1, is added to broadcast to B, n_head
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size)
        )


    def forward(self, x):
        B, T, D = x.shape  # batch, seq_len, n_embd
        qkv = self.proj(x)  # [B, T, 3D]
        q, k, v = qkv.split(self.n_embd, dim=2)

        # ── Reshape into heads ──
        # (B, T, D) → (B, n_head, T, head_dim)
        def reshape(y):
            return y.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        q, k, v = reshape(q), reshape(k), reshape(v)
        attn = q @ k.transpose(-2, -1) * self.scale  # (B, n_head, T, T)
        attn = attn.masked_fill(self.mask[:, :, :T, :T]== 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)  # after this dim=-1 is a probability
        attn = self.attn_dropout(attn)

        # -- weighted sum of attn * v --
        out = attn @ v  # [B, n_head, T, D']

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.resid_dropout(self.output_proj(out))



# ─────────────────────────────────────────
# 3. FEED-FORWARD NETWORK
# ─────────────────────────────────────────
class FFN(nn.Module):
    """2 layer FFN with GELU"""
    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            n.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )
    
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return self.net(x)

# ─────────────────────────────────────────
# 4. TRANSFORMER BLOCK
# ─────────────────────────────────────────
class Block(nn.Module):
    """Pre-norm transformer block: LN, SA, LN, FFN"""
    def __init__(self, config):
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.self_attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.ffn = FFN(config)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x

# ─────────────────────────────────────────
# 5. FULL GPT MODEL
# ─────────────────────────────────────────
class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            # embedding for each token in vocab
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            # embedding for every valid position (learned)
            wpe = nn.Embedding(config.block_size, config.n_embd)
            # dropout
            drop = nn.Dropout(config.droput),
            # transformer blocks
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            # norm
            ln_f = nn.LayerNorm(config.n_embd)
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # tie the weights to wte to be a regularizer and to save model size
        self.lm_head.weight = self.transformer.wte.weight


    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.config.block_size

        # -- Embeddings --
        pos = torch.arange(T, device = idx.device)
        pos_emb = self.transformer.wpe(pos)

        # compute logits
        loss = None
        # if targets then compute loss
        return logits, loss