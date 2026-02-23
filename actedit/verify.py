"""
Verification for ActEdit: perplexity and generation tests.

- Perplexity: WikiText-2 subset via HF datasets
- Generation: short neutral prompts, side-by-side comparison
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from typing import Callable, List, Optional, Tuple

from .model_manager import get_model_input_device

NEUTRAL_PROMPTS = [
    "The capital of France is",
    "Explain photosynthesis in one sentence:",
    "Two plus two equals",
    "Water is composed of",
]


def get_wikitext_tokens(
    tokenizer,
    max_tokens: int = 1000,
    split: str = "test",
) -> torch.Tensor:
    """Load WikiText-2 and return token ids as a 1D tensor."""
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split, trust_remote_code=True)
    text = "\n\n".join(ds["text"][:50])  # first 50 segments
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_tokens,
        padding=False,
    )
    return encoded["input_ids"].squeeze(0)


def compute_perplexity(
    model: torch.nn.Module,
    tokenizer,
    max_tokens: int = 512,
    stride: int = 256,
    input_device: Optional[torch.device] = None,
    cached_input_ids: Optional[torch.Tensor] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> float:
    """
    Compute perplexity on WikiText-2 subset using sliding window.
    Returns perplexity (exp of mean token cross-entropy).
    """
    def log(msg: str):
        if progress_callback:
            progress_callback(msg)

    input_dev = input_device or get_model_input_device(model)
    input_ids = cached_input_ids
    if input_ids is None:
        log("Loading WikiText-2...")
        input_ids = get_wikitext_tokens(tokenizer, max_tokens=max_tokens)
    input_ids = input_ids.to(input_dev)
    total_loss = 0.0
    count = 0

    model.eval()
    with torch.no_grad():
        max_start = max(1, input_ids.shape[0] - 1)
        for i in range(0, max_start, stride):
            chunk = input_ids[i : i + stride + 1]
            if chunk.shape[0] < 2:
                break
            # input: all but last token; target: next token for each position
            input_chunk = chunk[:-1].unsqueeze(0)
            target_chunk = chunk[1:]
            outputs = model(input_ids=input_chunk)
            logits = outputs.logits.squeeze(0)  # [seq, vocab]
            loss = F.cross_entropy(logits, target_chunk, reduction="mean")
            total_loss += loss.item()
            count += 1

    if count == 0:
        return float("inf")
    avg_loss = total_loss / count
    return math.exp(avg_loss)


def generate(
    model: torch.nn.Module,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
    top_p: float = 1.0,
    do_sample: bool = True,
    input_device: Optional[torch.device] = None,
) -> str:
    """Generate continuation from prompt."""
    input_dev = input_device or get_model_input_device(model)
    inputs = tokenizer(prompt, return_tensors="pt").to(input_dev)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else 1.0,
            top_p=top_p,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id or tokenizer.pad_token_id,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def run_verification(
    model: torch.nn.Module,
    tokenizer,
    prompts: Optional[List[str]] = None,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
    top_p: float = 1.0,
    input_device: Optional[torch.device] = None,
    cached_input_ids: Optional[torch.Tensor] = None,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[float, List[Tuple[str, str]]]:
    """
    Run full verification: perplexity + generation on neutral prompts.
    Returns (perplexity, [(prompt, full_generation), ...]).
    """
    prompts = prompts or NEUTRAL_PROMPTS
    ppl = compute_perplexity(
        model,
        tokenizer,
        input_device=input_device,
        cached_input_ids=cached_input_ids,
        progress_callback=progress_callback,
    )
    generations = []
    for p in prompts[:5]:
        if progress_callback:
            progress_callback(f"Generating for: {p[:40]}...")
        gen = generate(
            model,
            tokenizer,
            p,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            input_device=input_device,
        )
        generations.append((p, gen))
    return ppl, generations
