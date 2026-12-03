import os
from pathlib import Path


def dataset_root() -> Path:
    default_root = Path(__file__).resolve().parents[1] / "data"
    return Path(os.environ.get("DEMTS_DATA_DIR", str(default_root))).expanduser()


def diffusion_checkpoint(backbone: str, variant: str = "Instruct") -> str:
    if backbone == "llada":
        variable = f"DEMTS_LLADA_{variant.upper()}_MODEL"
        default_checkpoint = f"GSAI-ML/LLaDA-8B-{variant}"
    elif backbone == "dream":
        variable = "DEMTS_DREAM_MODEL"
        default_checkpoint = "Dream-org/Dream-v0-Instruct-7B"
    else:
        raise ValueError(f"Unknown diffusion backbone: {backbone}")

    return os.path.expanduser(os.environ.get(variable, default_checkpoint))
