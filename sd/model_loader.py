from pathlib import Path

import torch

from clip import CLIP
from encoder import VAE_Encoder
from decoder import VAE_Decoder
from diffusion import Diffusion
import model_converter


def preload_models_from_standard_weights(ckpt_path, device="cpu"):
    """Load the SD 1.x models without allocating a second set of random weights."""
    if not Path(ckpt_path).is_file():
        raise FileNotFoundError(ckpt_path)
    # Keep checkpoint tensors on CPU while converting. The pipeline can move
    # individual models to the inference device as they are needed.
    state_dict = model_converter.load_from_standard_weights(ckpt_path, "cpu")
    classes = {
        "clip": CLIP,
        "encoder": VAE_Encoder,
        "decoder": VAE_Decoder,
        "diffusion": Diffusion,
    }
    models = {}
    for name, model_class in classes.items():
        with torch.device("meta"):
            model = model_class()
        model.load_state_dict(state_dict.pop(name), strict=True, assign=True)
        models[name] = model.to(device).eval()
    return models
