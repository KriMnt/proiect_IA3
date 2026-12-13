"""Step 1: train the baseline and the defended models.

    python train.py

Writes checkpoints/{baseline,adv_trained,quant_trained,teacher,distilled}.pt
and results/train_log.json. Takes about 7 minutes on a GTX 1660
(adversarial training is most of it).

    python train.py --only quant_trained     # retrain a single model
"""
import argparse
import json

import torch

from src.common import (CKPT_DIR, DEVICE, DISTILL_T, EPOCHS, EPS_TRAIN, PGD_TRAIN_STEPS,
                        QUANT_LEVELS, RESULTS_DIR, set_seed)
from src.data import get_loaders
from src.defenses import (accuracy, fit, make_adversarial_loss, make_distillation_loss,
                          make_temperature_loss, standard_loss)
from src.model import QuantizedInput, SmallCNN


def train_one(name, loss_fn, loaders, log, quantize_inputs=False):
    set_seed()
    model = SmallCNN().to(DEVICE)
    trained = QuantizedInput(model, QUANT_LEVELS) if quantize_inputs else model
    history = fit(trained, loaders, loss_fn, DEVICE, epochs=EPOCHS, log_name=name)
    test_acc = accuracy(trained, loaders["test"], DEVICE)
    print(f"[{name}] test accuracy {test_acc:.4f}\n")
    torch.save(model.state_dict(), CKPT_DIR / f"{name}.pt")  # weights of the CNN only
    log[name] = {"history": history, "test_acc": test_acc}
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help="train only some models: baseline adv_trained quant_trained distilled")
    args = ap.parse_args()
    todo = set(args.only or ["baseline", "adv_trained", "quant_trained", "distilled"])

    CKPT_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    print("device:", DEVICE)
    loaders = get_loaders()
    log_path = RESULTS_DIR / "train_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}

    # Baseline: plain cross-entropy
    if "baseline" in todo:
        train_one("baseline", standard_loss, loaders, log)

    # Defense 1: adversarial training (50% clean + 50% PGD-7, eps = EPS_TRAIN)
    if "adv_trained" in todo:
        train_one("adv_trained", make_adversarial_loss(EPS_TRAIN, PGD_TRAIN_STEPS), loaders, log)

    # Defense 2: input quantization. The CNN is trained on quantized X-rays
    # (8 gray levels), so it does not lose clean accuracy when deployed behind
    # the quantizer.
    if "quant_trained" in todo:
        train_one("quant_trained", standard_loss, loaders, log, quantize_inputs=True)

    # Defense 3: defensive distillation (teacher at T, then student on soft labels at T)
    if "distilled" in todo:
        teacher = train_one("teacher", make_temperature_loss(DISTILL_T), loaders, log)
        train_one("distilled", make_distillation_loss(teacher, DISTILL_T), loaders, log)

    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)


if __name__ == "__main__":
    main()
