"""Text generation utilities and a small command-line interface.

Examples:
    python generate.py --prompt "to be or not to be" --tokens 40 --temperature 0.8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import MiniGPT, ModelConfig
from tokenizer import Tokenizer
from utils.helpers import MODELS_DIR, get_device

CHECKPOINT_PATH = MODELS_DIR / "mini_gpt.pt"
VOCAB_PATH = MODELS_DIR / "vocab.json"


def load_model_and_tokenizer(checkpoint: Path = CHECKPOINT_PATH, vocab: Path = VOCAB_PATH, device=None):
    """Load the trained model + vocabulary. Raises a friendly error if training has not been run."""
    device = device or get_device()
    if not Path(checkpoint).exists() or not Path(vocab).exists():
        raise FileNotFoundError("No trained model found in models/. Run `python train.py` first.")
    tokenizer = Tokenizer.load(vocab)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = MiniGPT(ModelConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tokenizer, ckpt


def _prompt_to_ids(prompt: str, tokenizer: Tokenizer, device) -> torch.Tensor:
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("The prompt is empty or contains no recognisable tokens.")
    return torch.tensor([ids], dtype=torch.long, device=device)


@torch.no_grad()
def predict_next_tokens(model: MiniGPT, tokenizer: Tokenizer, prompt: str, top_k: int = 5, temperature: float = 1.0):
    """Return the `top_k` most likely next tokens as a list of (token, probability)."""
    device = next(model.parameters()).device
    ids = _prompt_to_ids(prompt, tokenizer, device)
    probs = model.next_token_probs(ids, temperature)
    # never suggest <pad>; <unk> is allowed but rarely useful, so skip it too
    probs = probs.clone()
    probs[tokenizer.pad_id] = 0
    probs[tokenizer.unk_id] = 0
    probs = probs / probs.sum()
    values, indices = probs.topk(top_k)
    return [(tokenizer.id_to_token[i.item()], v.item()) for v, i in zip(values, indices)]


@torch.no_grad()
def generate(
    model: MiniGPT,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 30,
    temperature: float = 0.8,
    top_k: int | None = 40,
    seed: int | None = None,
) -> dict:
    """Autoregressive generation with temperature sampling.

    Each step: run the model on the context, take the logits of the last position,
    divide them by `temperature`, (optionally keep only the top_k), apply softmax,
    sample one token, append it to the context and repeat.

    temperature -> 0   : almost greedy (always the most likely token)
    temperature  = 1   : sample from the model's true distribution
    temperature  > 1   : flatter distribution, more random / creative
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1")
    if temperature <= 0:
        raise ValueError("temperature must be greater than 0")

    device = next(model.parameters()).device
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)
    else:
        generator.seed()

    ids = _prompt_to_ids(prompt, tokenizer, device)
    new_tokens: list[int] = []

    for _ in range(max_new_tokens):
        context = ids[:, -model.cfg.block_size :]
        logits, _, _ = model(context)
        logits = logits[:, -1, :] / temperature                        # (1, V)
        logits[:, tokenizer.pad_id] = float("-inf")                    # never generate <pad>
        logits[:, tokenizer.unk_id] = float("-inf")                    # nor <unk>
        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            kth_best = torch.topk(logits, k).values[:, -1, None]
            logits = logits.masked_fill(logits < kth_best, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs.cpu(), num_samples=1, generator=generator).to(device)
        ids = torch.cat([ids, next_id], dim=1)
        new_tokens.append(next_id.item())

    return {
        "prompt": prompt,
        "generated_text": tokenizer.decode(new_tokens),
        "full_text": tokenizer.decode(ids[0].tolist()),
        "new_token_ids": new_tokens,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with the trained mini GPT")
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    model, tokenizer, _ = load_model_and_tokenizer()
    print("Top-5 next-token predictions:")
    for tok, p in predict_next_tokens(model, tokenizer, args.prompt, 5):
        print(f"  {tok!r:>14}  {p*100:5.1f}%")
    result = generate(model, tokenizer, args.prompt, args.tokens, args.temperature, args.top_k, args.seed)
    print("\n--- Generated text ---")
    print(result["full_text"])


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as err:
        print(f"Error: {err}")
        raise SystemExit(1)
