from types import SimpleNamespace

import torch

from actedit.verify import compute_perplexity, run_verification


class TokenBatch(dict):
    def to(self, device):
        return TokenBatch({k: v.to(device) for k, v in self.items()})


class FakeTokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def __call__(self, text, return_tensors="pt", **kwargs):
        length = max(2, min(6, len(text.split()) + 1))
        ids = torch.arange(1, length + 1).unsqueeze(0)
        return TokenBatch({"input_ids": ids})

    def decode(self, ids, skip_special_tokens=True):
        return "decoded"


class FakeModel(torch.nn.Module):
    def __init__(self, vocab_size=64, hidden_size=16):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.proj = torch.nn.Linear(hidden_size, vocab_size)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids):
        hidden = self.embed(input_ids)
        logits = self.proj(hidden)
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids, max_new_tokens=4, **kwargs):
        return input_ids


def test_compute_perplexity_uses_cached_input_ids():
    model = FakeModel()
    tokenizer = FakeTokenizer()
    cached = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])

    ppl = compute_perplexity(model, tokenizer, stride=3, cached_input_ids=cached)

    assert isinstance(ppl, float)
    assert ppl > 0


def test_run_verification_with_cached_ids_and_generation():
    model = FakeModel()
    tokenizer = FakeTokenizer()
    cached = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8])

    ppl, generations = run_verification(
        model,
        tokenizer,
        prompts=["hello world", "two plus two"],
        cached_input_ids=cached,
    )

    assert ppl > 0
    assert len(generations) == 2
    assert generations[0][1] == "decoded"
