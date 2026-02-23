"""
Export edited model to safetensors format.

Saves state dict (sharded at ~5GB per shard), tokenizer, and config
for a complete HF-compatible model directory.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Callable, Optional

import torch
from safetensors.torch import save_file

LOGGER = logging.getLogger(__name__)

def _convert_state_dict_to_safetensors(state_dict: dict, strict: bool = True) -> dict:
    """Convert state dict to standard tensors. Dequantize any bnb Params4bit/8bit."""
    out = {}
    failures = {}
    try:
        import bitsandbytes as bnb
    except ImportError:
        bnb = None

    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().contiguous().cpu()
        elif bnb is not None and hasattr(v, "quant_state") and v.quant_state is not None:
            # Dequantize 4-bit
            try:
                w = bnb.functional.dequantize_4bit(
                    v.data,
                    v.quant_state,
                    quant_type=getattr(v.quant_state, "quant_type", "nf4"),
                )
                out[k] = w.contiguous().cpu()
            except Exception as err_4bit:
                try:
                    w = bnb.functional.dequantize_blockwise(v.data, quant_state=v.quant_state)
                    out[k] = w.float().half().contiguous().cpu()
                except Exception as err_8bit:
                    failures[k] = (
                        f"4-bit dequantization failed: {err_4bit}; "
                        f"blockwise dequantization failed: {err_8bit}"
                    )
        else:
            failures[k] = f"Unsupported value type for safetensors export: {type(v).__name__}"

    if failures and strict:
        failed_keys = ", ".join(sorted(failures.keys())[:10])
        raise RuntimeError(
            f"Failed to convert {len(failures)} state_dict entries to safetensors. "
            f"First keys: {failed_keys}"
        )
    if failures:
        LOGGER.warning("Skipped %d state_dict entries during export.", len(failures))

    return out


def save_edited_model(
    model: torch.nn.Module,
    tokenizer,
    output_dir: str,
    shard_size_gb: float = 5.0,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> list[str]:
    """
    Save edited model to a directory in HF format.
    Returns list of created file paths.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    created = []

    def log(msg: str):
        LOGGER.info(msg)
        if progress_callback:
            progress_callback(msg)

    log("Collecting state dict...")
    state_dict = model.state_dict()
    state_dict = _convert_state_dict_to_safetensors(state_dict, strict=True)

    shard_size_bytes = int(shard_size_gb * 1024**3)
    total_size = sum(t.numel() * t.element_size() for t in state_dict.values())
    n_shards = max(1, (total_size + shard_size_bytes - 1) // shard_size_bytes)

    if n_shards == 1:
        log("Saving model.safetensors...")
        out_file = output_path / "model.safetensors"
        save_file(state_dict, str(out_file))
        created.append(str(out_file))
    else:
        weight_map = {}
        names = list(state_dict.keys())
        idx = 0
        for shard_i in range(n_shards):
            shard = {}
            shard_bytes = 0
            while idx < len(names) and (shard_bytes == 0 or shard_bytes < shard_size_bytes):
                n = names[idx]
                t = state_dict[n]
                shard[n] = t
                shard_bytes += t.numel() * t.element_size()
                weight_map[n] = f"model-{shard_i + 1:05d}-of-{n_shards:05d}.safetensors"
                idx += 1
            if not shard:
                break
            fname = f"model-{shard_i + 1:05d}-of-{n_shards:05d}.safetensors"
            out_file = output_path / fname
            save_file(shard, str(out_file))
            created.append(str(out_file))
            log(f"Saved {fname}...")

        index = {
            "metadata": {"total_size": total_size},
            "weight_map": weight_map,
        }
        index_file = output_path / "model.safetensors.index.json"
        with open(index_file, "w") as f:
            json.dump(index, f, indent=2)
        created.append(str(index_file))

    log("Saving config...")
    if hasattr(model, "config"):
        model.config.save_pretrained(str(output_path))
        created.append(str(output_path / "config.json"))

    log("Saving tokenizer...")
    tokenizer.save_pretrained(str(output_path))

    return created


def export_to_zip(
    model: torch.nn.Module,
    tokenizer,
    zip_path: str,
    progress_callback: Optional[object] = None,
) -> str:
    """
    Export edited model to a temporary directory, then zip it.
    Returns path to the zip file.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        save_edited_model(model, tokenizer, tmpdir, progress_callback=progress_callback)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(tmpdir):
                for f in files:
                    p = Path(root) / f
                    arcname = p.relative_to(tmpdir)
                    zf.write(p, arcname)
    return zip_path
