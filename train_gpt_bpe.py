import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import tiktoken


# 1. Config
class Config:
    vocab_size = 50304
    block_size = 64  # 1024
    n_embd = 768
    n_layer = 12
    n_head = 12
    dropout = 0.1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ─────────────────────────────────────────
# 2. CAUSAL SELF_ATTENTION
# ─────────────────────────────────────────
class CausalSelfAttention(nn.Module):
    """
    Note: positional embeddings are already added to x. In future we
    should add rotary embeddings here.
    project x to qkv jointly
    split/chunk to get q, k, v
    reshape to get [B, T, NH, DH] --> [B, NH, T, DH]
    compute attn scores [B, NH, T, T]
    """

    def __init__(self, config):
        super().__init__()
        self.head_dim = config.n_embd // config.n_head
        self.n_head = config.n_head
        self.up_proj = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.prob_drop = nn.Dropout(config.dropout)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.resid_drop = nn.Dropout(config.dropout)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
        )

    def forward(self, x):
        B, T, D = x.shape  # batch, seq_len, n_embd

        qkv = self.up_proj(x)  # [B, T, 3D]
        q, k, v = qkv.chunk(3, dim=2)  # each [B, T, D]
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # B NH T HD @ B NH HD T / sqrt(HD)
        attn = q @ k.transpose(-1, -2) * self.scale  # [B, NH, T, T]
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        probs = F.softmax(attn, dim=-1)  # [B, NH, T, T]
        probs = self.prob_drop(probs)  # [B, NH, T, T]

        # B NH T T @ B NH T HD -> B NH T HD
        x = probs @ v  # [B, NH, T, HD]
        x = x.transpose(1, 2).contiguous()  # [B, T, NH, HD]
        x = x.view(B, T, -1)  # [B, T, D]

        # Final output projection
        x = self.resid_drop(self.c_proj(x))
        return x


# ─────────────────────────────────────────
# 3. FEED-FORWARD NETWORK
# ─────────────────────────────────────────
class FFN(nn.Module):
    """SwiGLU FFN"""

    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.up_proj = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.down_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = F.silu(self.gate_proj(x))  # [B, 4D]
        l1 = self.up_proj(x)  # [B, 4D]
        g = g * l1
        return self.down_proj(g)


# ─────────────────────────────────────────
# 4. TRANSFORMER BLOCK
# ─────────────────────────────────────────
class Block(nn.Module):
    """Pre-norm transformer block: LN, SA, LN, FFN"""

    def __init__(self, config):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.cse = CausalSelfAttention(config)
        self.ffn = FFN(config)

    def forward(self, x):
        x = x + self.cse(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


# ─────────────────────────────────────────
# 5. FULL GPT MODEL
# ─────────────────────────────────────────
class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.transformer = nn.ModuleDict(
            dict(
                # embedding for each token
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                # embedding for each position same for all heads for now
                wpe=nn.Embedding(config.block_size, config.n_embd),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
                input_drop=nn.Dropout(config.dropout),
            )
        )
        self.block_size = config.block_size
        self.device = config.device
        # final projection since we need to go from n_embd to prob for each
        # valid token in vocab.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # tie the weights of the final projection from d_model to vocab
        # to the inital mapping. This is similar to original word vector idea
        # that the initial projection is same as final projection.
        # self.lm_head.weight = self.transformer.wte.weight

    def forward(self, idx, targets=None):
        """
        Inputs:
        idx: $[B, T]$ (batch size, sequence length)
        targets: $[B, T]$ (assume we have already target to next, no lookahead)

        Returns:
        logits:  [B, T, V]
        loss:  [B*T]
        """
        B, T = idx.shape
        assert T <= self.block_size

        x = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(torch.arange(T, device=self.device))
        x = x + pos_emb  # [B, T, D]
        x = self.transformer.input_drop(x)

        for block in self.transformer.h:
            x = block(x)

        x = self.transformer.ln_f(x)
        logits = self.lm_head(x)  # [B, T, V]

        loss = None
        if targets is not None:
            flat_logits = logits.view(-1, logits.size(-1))  # 2D [B*T, V]
            targets = targets.view(-1)  # 1D [B*T]
            loss = F.cross_entropy(flat_logits, targets)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = (
                idx
                if idx.size(-1) <= self.block_size
                else idx[:, -self.block_size :]
            )
            logits, _ = self(idx_cond)  # [B, T, V]
            logits = logits[:, -1, :] / temperature  # [B, V]

            if top_k is not None:
                # v shape [B, K]
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # [B, 1]
            idx = torch.cat([idx, idx_next], dim=-1)
        return idx


data_path = "input.txt"
if not os.path.exists(data_path):
    print(f"missing {data_path}")

with open(data_path, "r", encoding="utf-8") as f:
    text = f.read()

enc = tiktoken.get_encoding("gpt2")
vocab_size = enc.n_vocab
encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
decode = lambda l: enc.decode(l)

data = torch.tensor(encode(text), dtype=torch.long)
batch_size = 32


def get_batch(data, config):
    ix = torch.randint(len(data) - config.block_size - 1, (batch_size,))
    idx = torch.stack([data[i : i + config.block_size] for i in ix])
    targets = torch.stack([data[i + 1 : i + 1 + config.block_size] for i in ix])
    return idx.to(config.device), targets.to(config.device)


config = Config()
config.vocab_size = vocab_size
model = GPT(config).to(config.device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

model.train()
steps = 1000
pow2 = int((math.log(steps) / math.log(2))) + 1
check_steps = [0] + [math.pow(2, i) for i in range(pow2)] + [steps - 1]
for step in range(steps):
    idx, targets = get_batch(data, config)
    logits, loss = model(idx, targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    # if step % 100 == 0:
    if step in check_steps:
        print(f"Step {step} loss = {loss.item():.4f}")

model.eval()
start_context = torch.zeros((1, 1), dtype=torch.long, device=config.device)
generated_idx = model.generate(start_context, max_new_tokens=100)
generated_str = decode(generated_idx[0].tolist()[1:])
print(generated_str)
