import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    vocab_size = 65  # 50304
    n_embd = 768
    n_head = 12
    n_layer = 12
    dropout = 0.1
    block_size = 64  # 1024
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_flash = True


class CausalSelfAttention(nn.Module):

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.n_head = config.n_head
        assert config.n_embd % self.n_head == 0
        self.head_dim = config.n_embd // self.n_head
        self.attn_proj = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.scale = 1 / math.sqrt(self.head_dim)
        self.attn_drop = nn.Dropout(config.dropout)
        self.resid_drop = nn.Dropout(config.dropout)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(
                1, 1, config.block_size, config.block_size
            ),
        )
        self.use_flash = config.use_flash
        self.dropout = config.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape

        qkv = self.attn_proj(x)
        q, k, v = qkv.chunk(3, dim=2)
        q = q.reshape(B, T, self.n_head, self.head_dim).transpose(
            1, 2
        )  # [B, NH, T, HD]
        k = k.reshape(B, T, self.n_head, self.head_dim).transpose(
            1, 2
        )  # [B, NH, T, HD]
        v = v.reshape(B, T, self.n_head, self.head_dim).transpose(
            1, 2
        )  # [B, NH, T, HD]

        # 2. Compute Attention
        if self.use_flash:
            x = F.scaled_dot_product_attention(
                query=q,
                key=k,
                value=v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0,
                is_causal=True,
            )
        else:
            attn = q @ k.transpose(-1, -2) * self.scale  # [B, NH, T, T]
            attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            probs = F.softmax(attn, dim=-1)
            probs = self.attn_drop(probs)
            x = probs @ v  # [B, NH, T, HD]

        x = x.transpose(1, 2).contiguous().view(B, T, D)  # [B, T, D]
        return self.resid_drop(self.c_proj(x))


class FFN(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.up_proj = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.gate_proj = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.down_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x: torch.Tensor):
        y = self.up_proj(x)  # [B, 4D]
        g = F.silu(self.gate_proj(x))  # [B, 4D]
        y = y * g  # [B, 4D]
        return self.down_proj(y)


class Block(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.ffn = FFN(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.block_size = config.block_size
        self.transformer = nn.ModuleDict(
            dict(
                wpe=nn.Embedding(config.block_size, config.n_embd),
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                input_drop=nn.Dropout(config.dropout),
            )
        )
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight
        # Inside GPT.__init__, after defining all layers:
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        idx : $[B, T]$
        targets : $[B, T]$ during training
        """
        B, T = idx.shape
        assert (
            T <= self.block_size
        ), f"GPT forward limited to shape {self.block_size} not {T}"

        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(torch.arange(T, device=tok_emb.device))
        x = self.transformer.input_drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # [B, T, V]

        loss = None
        if targets is not None:
            flat_logits = logits.view(-1, logits.size(-1))  # 2D
            targets = targets.view(-1)  # 1D
            loss = F.cross_entropy(flat_logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        pass idx through forward
        get last logits
        do topk
        sample
        append
        """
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
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))  # [B, K]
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

chars = sorted(list(set(text)))
config = Config()
config.vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[ch] for ch in s]
decode = lambda l: "".join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)
batch_size = 32


def get_batch(data, config):
    ix = torch.randint(len(data) - config.block_size - 1, (batch_size,))
    idx = torch.stack([data[i : i + config.block_size] for i in ix])
    targets = torch.stack([data[i + 1 : i + config.block_size + 1] for i in ix])
    return idx.to(config.device), targets.to(config.device)


model = GPT(config).to(config.device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
model.train()

steps = 1024
pow2 = math.ceil(math.log2(steps))
checks = set([0] + [2**i for i in range(pow2)] + [steps])

for step in range(steps):
    idx, targets = get_batch(data, config)
    logits, loss = model(idx, targets)
    optimizer.zero_grad(set_to_none=True)  # efficient zeroing
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if step in checks:
        print(f"At step {step} loss = {loss.item():.4f}")
        model.eval()
        start_context = torch.zeros(
            (1, 1), dtype=torch.long, device=config.device
        )
        gen_idx = model.generate(start_context, max_new_tokens=100)
        gen_str = decode(gen_idx[0].tolist()[1:])
        print(f"Sample: {gen_str}\n")
        model.train()

model.eval()
start_context = torch.zeros((1, 1), dtype=torch.long, device=config.device)
gen_idx = model.generate(start_context, max_new_tokens=100)
gen_str = decode(gen_idx[0].tolist()[1:])
print(f"Sample: {gen_str}\n")
