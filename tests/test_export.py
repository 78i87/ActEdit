import pytest
import torch

from actedit.export import _convert_state_dict_to_safetensors


def test_convert_state_dict_contiguous_and_cpu():
    weight = torch.randn(3, 4).t()  # non-contiguous
    out = _convert_state_dict_to_safetensors({"w": weight}, strict=True)

    assert "w" in out
    assert out["w"].is_contiguous()
    assert out["w"].device.type == "cpu"


def test_convert_state_dict_raises_on_unsupported_type():
    with pytest.raises(RuntimeError, match="Failed to convert"):
        _convert_state_dict_to_safetensors({"good": torch.ones(2), "bad": object()}, strict=True)
