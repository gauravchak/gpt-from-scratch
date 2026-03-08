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
    """
    project x with MLPs for Q, K and V
    split into multi heads
    compute attention of Q and K per (head, batch item)
    mask fill to make attention causal
    apply softmax and dropout
    then multiply attention with values
    then merge back to remove heads
    """

    def __init__(self, config):
        super().__init__()
        # multiple of num heads
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        # num: config.n_embd * 3 * config.n_embd
        self.proj = nn.Linear(config.n_embd, 3 * config.n_embd)
        # num: config.n_embd * config.n_embd
        self.output_proj = nn.Linear(config.n_embd, config.n_embd)
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Causal mask: upper triangle = -inf so future tokens are invisible
        # the 1, 1, is added to broadcast to B, n_head
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size)
        )


    def forward(self, x):
        B, T, D = x.shape  # batch, seq_len, n_embd
        # 1. Generating the "Search" Roles (Q, K, V)The raw input $x$ is just a sequence of vectors representing words. To do attention, we need three distinct roles for every word
        # 2. Space TransformationThe input embedding space ($n\_embd = 768$) is a dense space where words are organized by meaning (e.g., "cat" is near "dog"). However, to determine relevance for a specific task, the model needs to move into a "Relational Space."For example, the word "bank" needs to project a Query that looks for "river" in one context and "money" in another. The linear layer provides the learnable weights to perform this rotation and scaling into those specific sub-spaces.
        # 3. 
        qkv = self.proj(x)  # [B, T, 3D]
        q, k, v = qkv.split(self.n_embd, dim=2)

        # ── Reshape into heads ──
        # (B, T, D) → (B, H, T, head_dim)
        def reshape(y):
            return y.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        q, k, v = reshape(q), reshape(k), reshape(v)
        attn = q @ k.transpose(-2, -1) * self.scale  # (B, H, T, T)
        attn = attn.masked_fill(self.mask[:, :, :T, :T]== 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)  # after this dim=-1 is a probability
        attn = self.attn_dropout(attn)

        # -- weighted sum of attn * v --
        out = attn @ v  # [B, H, T, D']
        # contiguous is needed otherwise .view can fail
        # reshape is another option I think
        out = out.transpose(1, 2).contiguous().view(B, T, D)  # [B, T, H * D']
        # Needed for
        # 1. Inter-Head Communication (The "Mixer" different heads as features)
        # 2. Same space for residual connection to work
        # 3. Recovering from Multi-Head Bottlenecks (64 dim --> 768 dim)
        out = self.output_proj(out)
        out = self.resid_dropout(out)
        return out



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
            nn.Linear(4 * config.n_embd, config.n_embd),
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
        super().__init__()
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
            wpe = nn.Embedding(config.block_size, config.n_embd),
            # input dropout
            drop = nn.Dropout(config.dropout),
            # transformer blocks
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            # norm
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # tie the weights to wte to be a regularizer and to save model size
        self.lm_head.weight = self.transformer.wte.weight


    def forward(self, idx, targets=None):
        """
        - idx (Inputs): $[B, T]$ (Batch size, Sequence length)
        - targets: $[B, T]$ (The "correct" token ID for every position in idx)

        We compute:
        - logits: $[B, T, V]$ (Batch, Sequence, Vocab size) — This is the model's prediction for every single slot.
        
        F.cross_entropy(input, target) onlyt accepts:
        - input: A 2D tensor of shape $[N, C]$ 
        - target: A 1D tensor of shape $[N]$ (the correct class index for each of the $N$ examples).

        Shift: a crucial detail. Typically we predict target i+1 using info upto i.
        Here we are assuming that the dataloader provides idx and targets already shifted, so targets at index 't' is already the token at 't+1', i.e. the token that follows idx at index t.
        """
        B, T = idx.shape
        assert T <= self.config.block_size

        # -- Embeddings --
        pos = torch.arange(T, device = idx.device)  # T
        pos_emb = self.transformer.wpe(pos)  # [T, D]
        input_emb = self.transformer.wte(idx)  # [B, T, D]
        x = pos_emb + input_emb  # [B, T, D]
        x = self.transformer.drop(x)

        for block in self.transformer.h:
            x = block(x)

        # compute logits
        x = self.transformer.ln_f(x)  # [B, T, V]
        logits = self.lm_head(x)  # [B, T, V] for each point in sequence
        loss = None
        # if targets then compute loss
        if targets:
            flat_logits = logits.view(-1, logits.size(-1))  # [B * T, V]
            targets = targets.view(-1)  # [B * T]
            loss = F.cross_entropy(flat_logits, targets)
        return logits, loss
    
    @torch.no_grad() # Disable gradient tracking for efficiency during inference
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (B,T)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        """
        for _ in range(max_new_tokens):
            # 1. Crop sequence to max block size
            # Use [:, -size:] to keep the B dimension and the last 'size' tokens
            idx_cond = idx if idx.size(-1) <= self.config.block_size else idx[:, -self.config.block_size:]
            
            # 2. Get logits
            logits, _ = self(idx_cond)

            # 3. Focus on the last step and scale
            # Shape goes from (B, T, V) -> (B, V)
            # When you do logits[:, -1, :], PyTorch automatically "consumes" that middle dimension.
            logits = logits[:, -1, :] / temperature  # [B, V]

            # 4. Optional top_k sampling
            if top_k is not None:
                # v is (B, k), we want the kth value (the smallest of the top k)
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))  # [B, k]
                # all values less than that are set to -inf for softmax ahead
                # v[:, [-1]] is the last value for each row in B
                logits[logits < v[:, [-1]]] = -float('Inf')

            # 5. Softmax to compute probs
            probs = F.softmax(logits, dim=-1)  # [B, V]

            # 6. sampling
            idx_next = torch.multinomial(probs, num_samples=1)  # [B, 1]

            # 7. append
            idx = torch.cat([idx, idx_next], dim=1)
        return idx