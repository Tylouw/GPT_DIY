import argparse
import glob
import json
import math
import os
import time

import torch
import torch.nn as nn
from torch.nn import functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
import tqdm

# python gpt.py --steps 200
# python gpt.py --resume --steps 1000
# python gpt.py --resume 20250629_235249 --steps 1000
# python gpt_inference.py 20250629_235249
# python gpt.py --resume 20260310_231632 --steps 1000

# hyperparameters (quality-oriented defaults for full 7-book corpus)
batch_size = 16
gradient_accumulation_steps = 8
block_size = 768
max_iters = 200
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
n_embd = 768
n_head = 12
n_layer = 12
dropout = 0.1
vocab_size = 12000
# ------------

torch.manual_seed(1337)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
CORPUS_DIR = os.path.join(DATA_DIR, "corpora")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
MODELS_DIR = os.path.join(ARTIFACTS_DIR, "models")
TOKENIZERS_DIR = os.path.join(ARTIFACTS_DIR, "tokenizers")
HYPERPARAMS_DIR = os.path.join(ARTIFACTS_DIR, "hyperparams")
CHECKPOINTS_DIR = os.path.join(ARTIFACTS_DIR, "checkpoints")

DEFAULT_TRAINING_FILES = [
    os.path.join(CORPUS_DIR, "harry_potter_books copy 2.txt"),
    os.path.join(CORPUS_DIR, "training_wiki.txt"),
]


def ensure_project_dirs():
    for path in [DATA_DIR, RAW_DATA_DIR, CORPUS_DIR, ARTIFACTS_DIR, MODELS_DIR, TOKENIZERS_DIR, HYPERPARAMS_DIR, CHECKPOINTS_DIR]:
        os.makedirs(path, exist_ok=True)


def run_artifact_paths(run_id):
    return {
        "model_path": os.path.join(MODELS_DIR, f"gpt_model_{run_id}.pt"),
        "tokenizer_path": os.path.join(TOKENIZERS_DIR, f"bpe_tokenizer_{run_id}.json"),
        "hyperparams_path": os.path.join(HYPERPARAMS_DIR, f"gpt_hyperparams_{run_id}.json"),
        "checkpoint_path": os.path.join(CHECKPOINTS_DIR, f"gpt_checkpoint_{run_id}.pt"),
    }


def latest_tokenizer_path():
    return os.path.join(TOKENIZERS_DIR, "bpe_tokenizer.json")


def legacy_training_file_candidates(path):
    if os.path.isabs(path):
        return [path]
    return [
        path,
        os.path.join(BASE_DIR, path),
        os.path.join(CORPUS_DIR, path),
        os.path.join(RAW_DATA_DIR, path),
    ]


def latest_run_id():
    files = sorted(glob.glob(os.path.join(HYPERPARAMS_DIR, "gpt_hyperparams_*.json")))
    if not files:
        files = sorted(glob.glob(os.path.join(BASE_DIR, "gpt_hyperparams_*.json")))
    if not files:
        raise FileNotFoundError("No gpt_hyperparams_*.json files found.")
    return os.path.basename(files[-1]).replace("gpt_hyperparams_", "").replace(".json", "")


def resolve_training_files(patterns):
    resolved = []
    for pattern in patterns:
        candidates = [pattern] if os.path.isabs(pattern) else [pattern, os.path.join(BASE_DIR, pattern)]
        matches = []
        for candidate in candidates:
            matches.extend(sorted(glob.glob(candidate)))
        if matches:
            resolved.extend(matches)
            continue

        found = False
        for candidate in legacy_training_file_candidates(pattern):
            normalized_candidate = os.path.normpath(candidate)
            if os.path.exists(normalized_candidate):
                resolved.append(normalized_candidate)
                found = True
                break
        if not found:
            raise FileNotFoundError(f"Training file not found: {pattern}")

    unique_files = []
    seen = set()
    for path in resolved:
        normalized = os.path.normpath(path)
        if normalized in seen:
            continue
        seen.add(normalized)
        unique_files.append(normalized)
    return unique_files


def load_training_text(file_paths):
    corpus_parts = []
    for path in file_paths:
        with open(path, "r", encoding="utf-8") as f:
            corpus_parts.append(f.read().strip())
    text = "\n\n".join(part for part in corpus_parts if part)
    if not text:
        raise ValueError("Training corpus is empty after loading the selected text files.")
    return text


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


@torch.no_grad()
def estimate_metrics():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        accuracies = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            logits, loss = model(x, y)
            predictions = logits.argmax(dim=-1)
            losses[k] = loss.item()
            accuracies[k] = (predictions == y.view(-1)).float().mean().item()
        out[split] = {
            "loss": losses.mean().item(),
            "accuracy": accuracies.mean().item(),
        }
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


def build_tokenizer_from_text(text):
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
    return tokenizer, bos_id, eos_id


def build_datasets(tokenizer, text):
    encode = lambda s: tokenizer.encode(s, add_special_tokens=True).ids
    data = torch.tensor(encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:]


def load_run_artifacts(run_id):
    paths = run_artifact_paths(run_id)
    model_path = paths["model_path"]
    tokenizer_path = paths["tokenizer_path"]
    hyperparams_path = paths["hyperparams_path"]
    checkpoint_path = paths["checkpoint_path"]

    legacy_model_path = os.path.join(BASE_DIR, f"gpt_model_{run_id}.pt")
    legacy_tokenizer_path = os.path.join(BASE_DIR, f"bpe_tokenizer_{run_id}.json")
    legacy_hyperparams_path = os.path.join(BASE_DIR, f"gpt_hyperparams_{run_id}.json")
    legacy_checkpoint_path = os.path.join(BASE_DIR, f"gpt_checkpoint_{run_id}.pt")

    if not os.path.exists(model_path) and os.path.exists(legacy_model_path):
        model_path = legacy_model_path
    if not os.path.exists(tokenizer_path) and os.path.exists(legacy_tokenizer_path):
        tokenizer_path = legacy_tokenizer_path
    if not os.path.exists(hyperparams_path) and os.path.exists(legacy_hyperparams_path):
        hyperparams_path = legacy_hyperparams_path
    if not os.path.exists(checkpoint_path) and os.path.exists(legacy_checkpoint_path):
        checkpoint_path = legacy_checkpoint_path

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model file: {model_path}")
    if not os.path.exists(tokenizer_path):
        raise FileNotFoundError(f"Missing tokenizer file: {tokenizer_path}")
    if not os.path.exists(hyperparams_path):
        raise FileNotFoundError(f"Missing hyperparams file: {hyperparams_path}")

    with open(hyperparams_path, "r", encoding="utf-8") as f:
        hp = json.load(f)

    return {
        "run_id": run_id,
        "model_path": model_path,
        "tokenizer_path": tokenizer_path,
        "hyperparams_path": hyperparams_path,
        "checkpoint_path": checkpoint_path,
        "hyperparams": hp,
    }


def save_run_artifacts(run_id, tokenizer, model, optimizer, hyperparams, total_steps):
    ensure_project_dirs()
    paths = run_artifact_paths(run_id)
    model_path = paths["model_path"]
    tokenizer_path = paths["tokenizer_path"]
    hyperparams_path = paths["hyperparams_path"]
    checkpoint_path = paths["checkpoint_path"]

    torch.save(model.state_dict(), model_path)
    tokenizer.save(tokenizer_path)

    hyperparams_to_save = dict(hyperparams)
    hyperparams_to_save["trained_steps"] = total_steps
    with open(hyperparams_path, "w", encoding="utf-8") as f:
        json.dump(hyperparams_to_save, f, indent=2)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "trained_steps": total_steps,
        "run_id": run_id,
        "hyperparams": hyperparams_to_save,
    }
    torch.save(checkpoint, checkpoint_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Train or resume the GPT model.")
    parser.add_argument(
        "--steps",
        type=int,
        default=max_iters,
        help="Number of training steps to run in this session.",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="latest",
        help="Resume from a previous run id. Use without a value to resume the latest run.",
    )
    parser.add_argument(
        "--prompt",
        default="Harry looked at Professor McGonagall and said",
        help="Prompt used for sample generations during and after training.",
    )
    parser.add_argument(
        "--train-files",
        nargs="+",
        default=None,
        help="Text files or glob patterns to include in the training corpus.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    ensure_project_dirs()
    args = parse_args()
    resume_run_id = None
    if args.resume:
        resume_run_id = latest_run_id() if args.resume == "latest" else args.resume
        artifacts = load_run_artifacts(resume_run_id)
        hp = artifacts["hyperparams"]

        # Align globals with the saved architecture before rebuilding the model.
        batch_size = hp["batch_size"]
        gradient_accumulation_steps = hp["gradient_accumulation_steps"]
        block_size = hp["block_size"]
        eval_interval = hp["eval_interval"]
        learning_rate = hp["learning_rate"]
        min_lr = hp["min_lr"]
        warmup_iters = hp["warmup_iters"]
        weight_decay = hp["weight_decay"]
        beta1 = hp["beta1"]
        beta2 = hp["beta2"]
        grad_clip = hp["grad_clip"]
        eval_iters = hp["eval_iters"]
        n_embd = hp["n_embd"]
        n_head = hp["n_head"]
        n_layer = hp["n_layer"]
        dropout = hp["dropout"]
        vocab_size = hp["vocab_size"]

        training_file_patterns = args.train_files or hp.get("training_files") or DEFAULT_TRAINING_FILES
        training_files = resolve_training_files(training_file_patterns)
        text = load_training_text(training_files)

        tokenizer = Tokenizer.from_file(artifacts["tokenizer_path"])
        bos_id = hp.get("bos_id", tokenizer.token_to_id("<bos>"))
        eos_id = hp.get("eos_id", tokenizer.token_to_id("<eos>"))
        train_data, val_data = build_datasets(tokenizer, text)

        model = GPTLanguageModel().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            betas=(beta1, beta2),
            weight_decay=weight_decay,
        )

        if os.path.exists(artifacts["checkpoint_path"]):
            checkpoint = torch.load(artifacts["checkpoint_path"], map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            trained_steps = checkpoint.get("trained_steps", hp.get("trained_steps", 0))
        else:
            state_dict = torch.load(artifacts["model_path"], map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            trained_steps = hp.get("trained_steps", 0)

        run_id = resume_run_id
    else:
        training_file_patterns = args.train_files or DEFAULT_TRAINING_FILES
        training_files = resolve_training_files(training_file_patterns)
        text = load_training_text(training_files)

        tokenizer, bos_id, eos_id = build_tokenizer_from_text(text)
        vocab_size = tokenizer.get_vocab_size()
        tokenizer.save(latest_tokenizer_path())
        print(f"vocab_size after BPE: {vocab_size}")

        train_data, val_data = build_datasets(tokenizer, text)
        model = GPTLanguageModel().to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            betas=(beta1, beta2),
            weight_decay=weight_decay,
        )
        trained_steps = 0
        run_id = time.strftime("%Y%m%d_%H%M%S")

    encode = lambda s: tokenizer.encode(s, add_special_tokens=True).ids
    decode = lambda l: tokenizer.decode(l, skip_special_tokens=True)
    print(device)
    print(f"training files: {', '.join(training_files)}")
    print(f"corpus characters: {len(text):,}")
    print(sum(p.numel() for p in model.parameters()) / 1e6, "M parameters")

    max_iters = args.steps
    lr_decay_iters = max(trained_steps + max_iters, 1)

    progress = tqdm.tqdm(range(max_iters), desc="training", unit="step")
    for iter_idx in progress:
        current_step = trained_steps + iter_idx
        lr = get_lr(current_step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if current_step % eval_interval == 0 or iter_idx == max_iters - 1:
            metrics = estimate_metrics()
            print(
                f"step {current_step}: lr {lr:.6f}, "
                f"train loss {metrics['train']['loss']:.4f}, train acc {metrics['train']['accuracy']:.2%}, "
                f"val loss {metrics['val']['loss']:.4f}, val acc {metrics['val']['accuracy']:.2%}"
            )
            context_ids = torch.tensor([encode(args.prompt)], dtype=torch.long, device=device)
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
        train_loss_sum = 0.0
        train_acc_sum = 0.0
        for _ in range(gradient_accumulation_steps):
            xb, yb = get_batch("train")
            logits, loss = model(xb, yb)
            predictions = logits.argmax(dim=-1)
            train_loss_sum += loss.item()
            train_acc_sum += (predictions == yb.view(-1)).float().mean().item()
            (loss / gradient_accumulation_steps).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        progress.set_postfix(
            loss=f"{train_loss_sum / gradient_accumulation_steps:.4f}",
            acc=f"{train_acc_sum / gradient_accumulation_steps:.2%}",
            lr=f"{lr:.2e}",
        )

    total_steps = trained_steps + max_iters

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
        "training_files": training_files,
    }
    save_run_artifacts(run_id, tokenizer, model, optimizer, hyperparams, total_steps)

    context_ids = torch.tensor([encode(args.prompt)], dtype=torch.long, device=device)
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
    print(f"Saved run '{run_id}' after {total_steps} total training steps.")
