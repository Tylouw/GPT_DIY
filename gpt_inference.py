import glob
import json
import os
import sys

import torch
from tokenizers import Tokenizer

import gpt


def latest_run_id():
    files = sorted(glob.glob("gpt_hyperparams_*.json"))
    if not files:
        raise FileNotFoundError("No gpt_hyperparams_*.json files found.")
    return os.path.basename(files[-1]).replace("gpt_hyperparams_", "").replace(".json", "")


run_id = sys.argv[1] if len(sys.argv) > 1 else latest_run_id()
model_path = f"gpt_model_{run_id}.pt"
tokenizer_path = f"bpe_tokenizer_{run_id}.json"
hyperparams_path = f"gpt_hyperparams_{run_id}.json"

with open(hyperparams_path, "r", encoding="utf-8") as f:
    hp = json.load(f)

# Align gpt.py globals with checkpoint architecture before creating the model.
gpt.block_size = hp["block_size"]
gpt.n_embd = hp["n_embd"]
gpt.n_head = hp["n_head"]
gpt.n_layer = hp["n_layer"]
gpt.dropout = hp["dropout"]
gpt.vocab_size = hp["vocab_size"]
gpt.device = "cuda" if torch.cuda.is_available() else "cpu"
device = gpt.device

torch.manual_seed(1337)
tokenizer = Tokenizer.from_file(tokenizer_path)
encode = lambda s: tokenizer.encode(s, add_special_tokens=True).ids
decode = lambda l: tokenizer.decode(l, skip_special_tokens=True)

model = gpt.GPTLanguageModel()
state_dict = torch.load(model_path, map_location=device, weights_only=True)
model.load_state_dict(state_dict)
model = model.to(device)
model.eval()

eos_token_id = hp.get("eos_id")
if eos_token_id is None:
    eos_token_id = tokenizer.token_to_id("<eos>")

prompt = "Harry looked at Professor McGonagall and said"
context_ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

with torch.no_grad():
    out = model.generate(
        context_ids,
        max_new_tokens=260,
        temperature=0.8,
        top_k=80,
        top_p=0.95,
        repetition_penalty=1.1,
        eos_token_id=eos_token_id,
    )[0].tolist()

print(decode(out))
