"""
Model loading and state management for ActEdit.

Loads any Hugging Face causal LM with optional 4-bit/8-bit quantization
via bitsandbytes. Provides VRAM estimation and dual-model state
(original vs edited) for comparison.
"""

from __future__ import annotations

import logging
import torch
from typing import Optional, Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import AutoTokenizer

QuantizationType = Literal["4bit", "8bit", "fp16"]
LOGGER = logging.getLogger(__name__)


def estimate_vram_gb(
    model_id: str,
    quantization: QuantizationType,
) -> float:
    """
    Estimate VRAM usage in GB from model config (fetched from HF hub).

    bytes_per_param: 4-bit ~0.5, 8-bit ~1, fp16 ~2 (assuming fp16)
    Plus ~20% overhead for activations, kv-cache, etc.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id)
    num_params = getattr(config, "num_parameters", None)
    if num_params is None:
        # Estimate from architecture
        hidden = config.hidden_size
        num_layers = config.num_hidden_layers
        num_heads = config.num_attention_heads
        intermediate = getattr(config, "intermediate_size", 4 * hidden)
        vocab = config.vocab_size
        # Rough: embedding + layers + lm_head
        emb = vocab * hidden * 2  # fp16
        per_layer = (
            4 * hidden * hidden * 4  # q,k,v,o
            + hidden * intermediate * 3  # gate, up, down
        )
        num_params = emb + num_layers * per_layer + vocab * hidden

    bytes_per_param = {"4bit": 0.5, "8bit": 1.0, "fp16": 2.0}[quantization]
    base_gb = (num_params * bytes_per_param) / (1024**3)
    overhead = 1.2  # activations, kv-cache, temp buffers
    return round(base_gb * overhead, 1)


def get_transformer_layers(model: torch.nn.Module):
    """
    Get the list of transformer block modules (one per layer).
    Supports LLaMA, Mistral, Qwen, Gemma, Phi, GPT-2, etc.
    """
    # Common patterns: model.model.layers (LLaMA), model.transformer.h (GPT-2)
    candidates = [
        getattr(model, "model", None) and getattr(model.model, "layers", None),
        getattr(model, "transformer", None) and getattr(model.transformer, "h", None),
        getattr(model, "layers", None),
        getattr(model, "decoder", None) and getattr(model.decoder, "layers", None),
    ]
    for layers in candidates:
        if layers is not None and len(layers) > 0:
            return list(layers)
    raise ValueError("Could not find transformer layers in model architecture")


def get_target_projection_names(model: torch.nn.Module) -> set[str]:
    """
    Return the attribute names of linear projections we edit per block.
    Covers q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj.
    """
    names = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    # Also include gated mlp variants
    names |= {"gate_up_proj", "w1", "w2", "w3"}  # some models use w1/w2/w3
    return names


def resolve_model_device(model: torch.nn.Module) -> torch.device:
    """
    Resolve a usable device for model tensors.
    Handles normal modules and HF models loaded with device_map="auto".
    """
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device

    for buffer in model.buffers():
        if buffer.device.type != "meta":
            return buffer.device

    # device_map="auto" may keep placement metadata even when parameters
    # are lazily materialized across devices.
    hf_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_map, dict):
        for location in hf_map.values():
            if isinstance(location, int):
                return torch.device(f"cuda:{location}")
            if isinstance(location, str):
                if location == "disk":
                    continue
                return torch.device(location)

    return torch.device("cpu")


def get_model_input_device(model: torch.nn.Module) -> torch.device:
    """
    Resolve the preferred input device (usually token embeddings).
    Falls back to the first concrete model parameter/buffer device.
    """
    get_input_embeddings = getattr(model, "get_input_embeddings", None)
    if callable(get_input_embeddings):
        embeddings = get_input_embeddings()
        if embeddings is not None and hasattr(embeddings, "weight"):
            weight = embeddings.weight
            if weight is not None and weight.device.type != "meta":
                return weight.device
    return resolve_model_device(model)


class ModelManager:
    """
    Manages loading and state of original + edited models.
    Uses device_map="auto" for single/multi-GPU placement.
    """

    def __init__(
        self,
        model_id: str,
        quantization: QuantizationType = "4bit",
        progress_callback: Optional[callable] = None,
    ):
        self.model_id = model_id
        self.quantization = quantization
        self.progress_callback = progress_callback or (lambda msg: None)
        self._model: Optional[torch.nn.Module] = None
        self._tokenizer = None
        self._original_state: Optional[dict] = None  # For reverting / comparison
        self._input_device = torch.device("cpu")

    def _log(self, msg: str):
        LOGGER.info(msg)
        if self.progress_callback:
            self.progress_callback(msg)

    def load(self) -> tuple[torch.nn.Module, "AutoTokenizer"]:
        """Load model and tokenizer. Returns (model, tokenizer)."""
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self._log("Loading tokenizer...")
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=True,
        )

        load_kwargs = {
            "pretrained_model_name_or_path": self.model_id,
            "trust_remote_code": True,
            "device_map": "auto",
            "torch_dtype": torch.float16,
        }

        if self.quantization == "4bit":
            self._log("Loading model in 4-bit (bitsandbytes)...")
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=False,
                bnb_4bit_quant_type="nf4",
            )
        elif self.quantization == "8bit":
            self._log("Loading model in 8-bit (bitsandbytes)...")
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True,
            )
        else:
            self._log("Loading model in fp16...")

        self._model = AutoModelForCausalLM.from_pretrained(**load_kwargs)
        self._model.eval()
        self._input_device = get_model_input_device(self._model)

        self._log("Model loaded.")
        return self._model, self._tokenizer

    @property
    def model(self) -> torch.nn.Module:
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        return self._model

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            raise RuntimeError("Tokenizer not loaded. Call load() first.")
        return self._tokenizer

    @property
    def input_device(self) -> torch.device:
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        return self._input_device

    def get_layers(self):
        """Get transformer block modules for probing/editing."""
        return get_transformer_layers(self.model)
