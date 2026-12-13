"""Step 2: evaluate every model against every attack (our own implementations).

    python evaluate.py

Writes results/results.json and results/results_tables.md.
"""
import json
import time

import torch

from src.attacks import deepfool, fgsm, pgd
from src.common import (DEVICE, EPS_LIST, EPS_MAIN, PGD_STEPS, QUANT_LEVELS, DISTILL_T,
                        EPS_TRAIN, RESULTS_DIR, load_defended_models, set_seed)
from src.data import load_split

L2_BUDGETS = [0.1, 0.25, 0.5, 1.0]
BATCH = 312  # the 624 test images in two batches


def in_batches(fn, x, y):
    return torch.cat([fn(x[i:i + BATCH], y[i:i + BATCH]) for i in range(0, len(x), BATCH)])


@torch.no_grad()
def predict(model, x):
    return torch.cat([model(x[i:i + BATCH]).argmax(1) for i in range(0, len(x), BATCH)])


def accuracy(model, x, y):
    return (predict(model, x) == y).float().mean().item()


def sweep(attack, deployed, attacker, x, y):
    """Accuracy of `deployed` on examples crafted with gradients of `attacker`."""
    out = {}
    for eps in EPS_LIST:
        if eps == 0:
            out["0"] = accuracy(deployed, x, y)
            continue
        set_seed()
        if attack == "fgsm":
            x_adv = in_batches(lambda a, b: fgsm(attacker, a, b, eps), x, y)
        else:
            x_adv = in_batches(lambda a, b: pgd(attacker, a, b, eps, steps=PGD_STEPS), x, y)
        out[f"{eps * 255:g}"] = accuracy(deployed, x_adv, y)
    return out


def deepfool_stats(deployed, attacker, x, y):
    t0 = time.time()
    x_adv, n_iter = [], []
    for i in range(0, len(x), BATCH):
        a, it = deepfool(attacker, x[i:i + BATCH], y[i:i + BATCH])
        x_adv.append(a)
        n_iter.append(it)
    x_adv, n_iter = torch.cat(x_adv), torch.cat(n_iter)
    seconds = time.time() - t0
    clean_ok = predict(deployed, x) == y
    fooled = clean_ok & (predict(deployed, x_adv) != y)
    norms = (x_adv - x).flatten(1).norm(dim=1)
    fooled_norms = norms[fooled]
    acc_at = {}
    for b in L2_BUDGETS:
        robust = clean_ok & (~fooled | (norms > b))
        acc_at[f"{b:g}"] = robust.float().mean().item()
    return {
        "success_rate": (fooled.sum() / clean_ok.sum()).item(),
        "median_l2": fooled_norms.median().item() if fooled.any() else None,
        "mean_l2": fooled_norms.mean().item() if fooled.any() else None,
        "mean_iters": n_iter[clean_ok].float().mean().item(),
        "acc_at_l2": acc_at,
        "seconds": seconds,
        # per-sample L2 norm needed to fool the model: 0 = already wrong on the
        # clean image, None = DeepFool did not succeed
        "norms": [
            (0.0 if not c else (n if f else None))
            for c, f, n in zip(clean_ok.tolist(), fooled.tolist(), norms.tolist())
        ],
    }


def zero_grad_fraction(model, x, y):
    """Share of test images whose input gradient is exactly zero (gradient masking)."""
    x = x.clone().requires_grad_(True)
    loss = torch.nn.functional.cross_entropy(model(x), y, reduction="sum")
    (g,) = torch.autograd.grad(loss, x)
    return (g.flatten(1).abs().sum(1) == 0).float().mean().item()


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    x, y = load_split("test")
    x, y = x.to(DEVICE), y.to(DEVICE)
    models = load_defended_models()
    res = {
        "config": {
            "eps_main": EPS_MAIN * 255, "eps_train": EPS_TRAIN * 255, "eps_list": [e * 255 for e in EPS_LIST],
            "pgd_steps": PGD_STEPS, "quant_levels": QUANT_LEVELS, "distill_T": DISTILL_T,
            "n_test": len(y),
        },
        "models": {},
    }
    for key, m in models.items():
        deployed = m["model"]
        print(f"== {m['label']}")
        r = {"label": m["label"], "clean_acc": accuracy(deployed, x, y)}
        r["zero_grad_frac"] = zero_grad_fraction(deployed, x, y)
        r["fgsm"] = sweep("fgsm", deployed, deployed, x, y)
        r["pgd"] = sweep("pgd", deployed, deployed, x, y)
        r["deepfool"] = deepfool_stats(deployed, deployed, x, y)
        if "adaptive" in m:
            att = m["adaptive"]
            r["adaptive_name"] = m["adaptive_name"]
            r["zero_grad_frac_adaptive"] = zero_grad_fraction(att, x, y)
            r["fgsm_adaptive"] = sweep("fgsm", deployed, att, x, y)
            r["pgd_adaptive"] = sweep("pgd", deployed, att, x, y)
            r["deepfool_adaptive"] = deepfool_stats(deployed, att, x, y)
        print(f"   clean {r['clean_acc']:.3f}  pgd@{EPS_MAIN * 255:g} {r['pgd'][f'{EPS_MAIN * 255:g}']:.3f}"
              + (f"  adaptive {r['pgd_adaptive'][f'{EPS_MAIN * 255:g}']:.3f}" if "adaptive" in m else ""))
        res["models"][key] = r

    # Transfer ("attacker does not know about the defense"): PGD examples crafted
    # on the baseline, then fed to the quantized model.
    base, quant = models["baseline"]["model"], models["quantization"]["model"]
    res["transfer_baseline_to_quantization"] = sweep("pgd", quant, base, x, y)

    with open(RESULTS_DIR / "results.json", "w") as f:
        json.dump(res, f, indent=1)
    write_tables(res)


def pct(v):
    return "-" if v is None else f"{100 * v:.1f}%"


def write_tables(res):
    e = f"{res['config']['eps_main']:g}"
    lines = [
        f"# Results (PneumoniaMNIST test set, {res['config']['n_test']} images)",
        "",
        f"Main budget: L-inf eps = {e}/255 for FGSM and PGD-{res['config']['pgd_steps']}; DeepFool is L2 and unbounded.",
        "",
        "| Model | Clean | FGSM | PGD | PGD adaptive | DeepFool success | DeepFool median L2 | Acc. at L2 <= 0.5 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res["models"].values():
        df = r["deepfool_adaptive"] if "deepfool_adaptive" in r and r["deepfool"]["success_rate"] == 0 else r["deepfool"]
        lines.append(
            f"| {r['label']} | {pct(r['clean_acc'])} | {pct(r['fgsm'][e])} | {pct(r['pgd'][e])} | "
            f"{pct(r['pgd_adaptive'][e]) + ' (' + r['adaptive_name'] + ')' if 'pgd_adaptive' in r else '-'} | "
            f"{pct(df['success_rate'])} | {df['median_l2']:.3f} | {pct(df['acc_at_l2']['0.5'])} |"
        )
    lines += ["", "## PGD accuracy for every eps (x/255)", ""]
    eps_keys = list(next(iter(res["models"].values()))["pgd"].keys())
    lines.append("| Model | " + " | ".join(eps_keys) + " |")
    lines.append("|---|" + "---|" * len(eps_keys))
    for r in res["models"].values():
        lines.append(f"| {r['label']} | " + " | ".join(pct(r["pgd"][k]) for k in eps_keys) + " |")
        if "pgd_adaptive" in r:
            lines.append(f"| {r['label']} ({r['adaptive_name']}) | "
                         + " | ".join(pct(r["pgd_adaptive"][k]) for k in eps_keys) + " |")
    t = res["transfer_baseline_to_quantization"]
    lines.append("| Input quantization (transfer from baseline) | " + " | ".join(pct(t[k]) for k in eps_keys) + " |")
    lines += ["", "## Gradient masking check", "",
              "| Model | Images with an exactly zero input gradient |", "|---|---|"]
    for r in res["models"].values():
        lines.append(f"| {r['label']} | {pct(r['zero_grad_frac'])} |")
        if "zero_grad_frac_adaptive" in r:
            lines.append(f"| {r['label']} ({r['adaptive_name']}) | {pct(r['zero_grad_frac_adaptive'])} |")
    (RESULTS_DIR / "results_tables.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
