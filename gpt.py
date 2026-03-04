import json
import math
import time

import torch
import torch.nn as nn
from torch.nn import functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
import tqdm

# hyperparameters (quality-oriented defaults for full 7-book corpus)
batch_size = 16
gradient_accumulation_steps = 8
block_size = 512
max_iters = 20000
eval_interval = 500
learning_rate = 2e-4
min_lr = 2e-5
warmup_iters = 500
lr_decay_iters = max_iters
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
device = "cuda" if torch.cuda.is_available() else "cpu"
eval_iters = 200
n_embd = 512
n_head = 8
n_layer = 8
dropout = 0.1
vocab_size = 8000
# ------------

torch.manual_seed(1337)


def get_lr(it):
    if it < warmup_iters:
        return learning_rate * it / max(1, warmup_iters)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / max(1, (lr_decay_iters - warmup_iters))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        _, t, _ = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        wei = wei.masked_fill(self.tril[:t, :t] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out


class FeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        head_size = dim // num_heads
        self.sa = MultiHeadAttention(num_heads, head_size)
        self.ffwd = FeedForward(dim)
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, num_heads=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        _, t = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(t, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            b, t, c = logits.shape
            logits = logits.view(b * t, c)
            targets = targets.view(b * t)
            loss = F.cross_entropy(logits, targets)
        return logits, loss

    @staticmethod
    def _apply_top_p(logits, top_p):
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
        sorted_indices_to_remove[:, 0] = False
        remove_mask = torch.zeros_like(logits, dtype=torch.bool)
        remove_mask.scatter_(1, sorted_indices, sorted_indices_to_remove)
        return logits.masked_fill(remove_mask, float("-inf"))

    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=0.8,
        top_k=80,
        top_p=0.95,
        repetition_penalty=1.1,
        eos_token_id=None,
    ):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            if repetition_penalty and repetition_penalty > 1.0:
                for b in range(idx.size(0)):
                    seen = torch.unique(idx[b])
                    logits[b, seen] = logits[b, seen] / repetition_penalty

            if temperature is None:
                temperature = 1.0

            if temperature <= 0:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
                if top_p is not None and 0 < top_p < 1:
                    logits = self._apply_top_p(logits, top_p)
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, idx_next), dim=1)
            if eos_token_id is not None and (idx_next == eos_token_id).all():
                break
        return idx


if __name__ == "__main__":
    with open("harry_potter_books copy 2.txt", "r", encoding="utf-8") as f:
        text = f.read()

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        show_progress=True,
        special_tokens=["<unk>", "<pad>", "<bos>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    chunks = [text[i : i + 200_000] for i in range(0, len(text), 200_000)]
    tokenizer.train_from_iterator(chunks, trainer=trainer)
    tokenizer.decoder = decoders.ByteLevel()
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<bos> $A <eos>",
        special_tokens=[("<bos>", bos_id), ("<eos>", eos_id)],
    )

    tokenizer.save("bpe_tokenizer.json")
    vocab_size = tokenizer.get_vocab_size()
    print(f"vocab_size after BPE: {vocab_size}")

    encode = lambda s: tokenizer.encode(s, add_special_tokens=True).ids
    decode = lambda l: tokenizer.decode(l, skip_special_tokens=True)

    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    model = GPTLanguageModel()
    model = model.to(device)
    print(device)
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M parameters")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        betas=(beta1, beta2),
        weight_decay=weight_decay,
    )

    for iter_idx in tqdm.tqdm(range(max_iters)):
        lr = get_lr(iter_idx)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if iter_idx % eval_interval == 0 or iter_idx == max_iters - 1:
            losses = estimate_loss()
            print(
                f"step {iter_idx}: lr {lr:.6f}, "
                f"train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
            )
            prompt = "Harry looked at Professor McGonagall and said"
            context_ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
            sample = model.generate(
                context_ids,
                max_new_tokens=120,
                temperature=0.8,
                top_k=80,
                top_p=0.95,
                repetition_penalty=1.1,
                eos_token_id=eos_id,
            )[0].tolist()
            print(decode(sample))
            print()

        optimizer.zero_grad(set_to_none=True)
        for _ in range(gradient_accumulation_steps):
            xb, yb = get_batch("train")
            _, loss = model(xb, yb)
            (loss / gradient_accumulation_steps).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    model_path = f"gpt_model_{timestamp}.pt"
    torch.save(model.state_dict(), model_path)

    vocab_path = f"bpe_tokenizer_{timestamp}.json"
    tokenizer.save(vocab_path)

    hyperparams = {
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "block_size": block_size,
        "max_iters": max_iters,
        "eval_interval": eval_interval,
        "learning_rate": learning_rate,
        "min_lr": min_lr,
        "warmup_iters": warmup_iters,
        "lr_decay_iters": lr_decay_iters,
        "weight_decay": weight_decay,
        "beta1": beta1,
        "beta2": beta2,
        "grad_clip": grad_clip,
        "device": device,
        "eval_iters": eval_iters,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_layer": n_layer,
        "dropout": dropout,
        "vocab_size": vocab_size,
        "bos_id": bos_id,
        "eos_id": eos_id,
    }
    hyperparams_path = f"gpt_hyperparams_{timestamp}.json"
    with open(hyperparams_path, "w", encoding="utf-8") as f:
        json.dump(hyperparams, f, indent=2)

    prompt = "Harry looked at Professor McGonagall and said"
    context_ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    print(
        decode(
            model.generate(
                context_ids,
                max_new_tokens=300,
                temperature=0.8,
                top_k=80,
                top_p=0.95,
                repetition_penalty=1.1,
                eos_token_id=eos_id,
            )[0].tolist()
        )
    )
