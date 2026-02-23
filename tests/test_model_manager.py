import torch

from actedit.model_manager import get_model_input_device, resolve_model_device


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)


class EmbedModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(16, 8)

    def get_input_embeddings(self):
        return self.embed


class DeviceMapOnly(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hf_device_map = {"model.embed_tokens": "cpu"}


def test_resolve_model_device_uses_parameters():
    model = TinyModel()
    assert resolve_model_device(model).type == "cpu"


def test_get_model_input_device_prefers_embeddings():
    model = EmbedModel()
    assert get_model_input_device(model) == model.embed.weight.device


def test_resolve_model_device_from_hf_map_when_no_tensors():
    model = DeviceMapOnly()
    assert resolve_model_device(model).type == "cpu"
