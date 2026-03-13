import argparse
import json
import time

import torch
from tokenizers import Tokenizer

import gpt

# python gpt_inference.py
# python gpt_inference.py 20250629_235249
# python gpt_inference.py --delay 0.02 --max-new-tokens 300


def latest_run_id():
    return gpt.latest_run_id()


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive GPT inference.")
    parser.add_argument("run_id", nargs="?", default=None, help="Run id to load. Defaults to the latest run.")
    parser.add_argument("--max-new-tokens", type=int, default=260, help="Maximum number of new tokens to generate.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature.")
    parser.add_argument("--top-k", type=int, default=80, help="Top-k sampling cutoff.")
    parser.add_argument("--top-p", type=float, default=0.95, help="Top-p sampling cutoff.")
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.1,
        help="Penalty applied to already seen tokens.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.04,
        help="Delay in seconds between printed text chunks.",
    )
    return parser.parse_args()


def stream_generate(
    model,
    tokenizer,
    prompt,
    device,
    eos_token_id,
    max_new_tokens,
    temperature,
    top_k,
    top_p,
    repetition_penalty,
    delay,
):
    encode = lambda s: tokenizer.encode(s, add_special_tokens=True).ids
    generated = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    printed_text = ""

    print("Assistant: ", end="", flush=True)
    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = generated[:, -gpt.block_size :]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]

            if repetition_penalty and repetition_penalty > 1.0:
                seen = torch.unique(generated[0])
                logits[0, seen] = logits[0, seen] / repetition_penalty

            if temperature <= 0:
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(logits < values[:, [-1]], float("-inf"))
                if top_p is not None and 0 < top_p < 1:
                    logits = model._apply_top_p(logits, top_p)
                probs = torch.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)

            generated = torch.cat((generated, idx_next), dim=1)

            token_ids = generated[0].tolist()
            decoded_text = tokenizer.decode(token_ids, skip_special_tokens=True)
            new_text = decoded_text[len(printed_text) :]

            if new_text:
                print(new_text, end="", flush=True)
                printed_text = decoded_text
                if delay > 0:
                    time.sleep(delay)

            if eos_token_id is not None and idx_next.item() == eos_token_id:
                break

    print()


def main():
    args = parse_args()
    run_id = args.run_id or latest_run_id()
    artifacts = gpt.load_run_artifacts(run_id)
    model_path = artifacts["model_path"]
    tokenizer_path = artifacts["tokenizer_path"]
    hyperparams_path = artifacts["hyperparams_path"]

    with open(hyperparams_path, "r", encoding="utf-8") as f:
        hp = json.load(f)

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
    model = gpt.GPTLanguageModel()
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    eos_token_id = hp.get("eos_id")
    if eos_token_id is None:
        eos_token_id = tokenizer.token_to_id("<eos>")

    print(f"Loaded run {run_id} on {device}. Type 'exit' or 'quit' to stop.")

    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit"}:
            break

        stream_generate(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            eos_token_id=eos_token_id,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            delay=args.delay,
        )


if __name__ == "__main__":
    main()
