"""Shared settings, seeding and checkpoint loading."""
import random
from pathlib import Path

import numpy as np
import torch

from .model import QuantizedInput, ScaledLogits, SmallCNN

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 0

# Hyper-parameters of the experiments
EPOCHS = 15
EPS_TRAIN = 4 / 255      # L-inf budget used for adversarial training
PGD_TRAIN_STEPS = 7
QUANT_LEVELS = 8         # 8 gray levels = 3 bits
DISTILL_T = 100.0        # temperature of defensive distillation (as in Papernot et al.)
EPS_MAIN = 4 / 255       # budget used in the main results table
EPS_LIST = [0, 0.5 / 255, 1 / 255, 2 / 255, 3 / 255, 4 / 255, 6 / 255, 8 / 255]
PGD_STEPS = 20


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cnn(name: str) -> SmallCNN:
    path = CKPT_DIR / f"{name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run `python train.py` first.")
    model = SmallCNN().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model.eval()


def load_defended_models():
    """Every model we evaluate, as (name -> dict).

    'model' is what the defender deploys. 'adaptive' (if present) is the same
    classifier seen through the adaptive attacker's eyes: it gives the same
    predictions but usable gradients.
    """
    baseline = load_cnn("baseline")
    adv = load_cnn("adv_trained")
    quant = load_cnn("quant_trained")
    distilled = load_cnn("distilled")
    return {
        "baseline": {"label": "Baseline", "model": baseline},
        "adv_training": {"label": "Adversarial training", "model": adv},
        "quantization": {
            "label": "Input quantization",
            "model": QuantizedInput(quant, QUANT_LEVELS).eval(),
            "adaptive": QuantizedInput(quant, QUANT_LEVELS, bpda=True).eval(),
            "adaptive_name": "BPDA",
        },
        "distillation": {
            "label": "Defensive distillation",
            "model": distilled,
            "adaptive": ScaledLogits(distilled, DISTILL_T).eval(),
            "adaptive_name": "logits / T",
        },
    }
