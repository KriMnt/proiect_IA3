"""Step 3: compare our attacks with the official torchattacks implementations.

    python compare_official.py

Part A - same model (baseline), same settings: our FGSM / PGD / DeepFool vs
torchattacks.FGSM / PGD / DeepFool (accuracy, perturbation size, pixel-level
agreement, run time).
Part B - the defended models attacked with torchattacks.PGD, to check that the
defense results do not depend on our own attack code.

Writes results/official_comparison.json and results/official_comparison.md.
"""
import json
import time

import torch
import torchattacks

from src.attacks import deepfool, fgsm, pgd
from src.common import DEVICE, EPS_MAIN, PGD_STEPS, RESULTS_DIR, load_defended_models, set_seed
from src.data import load_split

BATCH = 312


def run(fn, x, y):
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out = torch.cat([fn(x[i:i + BATCH], y[i:i + BATCH]) for i in range(0, len(x), BATCH)])
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return out, time.time() - t0


@torch.no_grad()
def acc(model, x, y):
    return (torch.cat([model(x[i:i + BATCH]).argmax(1) for i in range(0, len(x), BATCH)]) == y).float().mean().item()


def describe(model, x, y, a_ours, a_off, t_ours, t_off):
    d_ours, d_off = (a_ours - x).flatten(1), (a_off - x).flatten(1)
    return {
        "acc_ours": acc(model, a_ours, y), "acc_official": acc(model, a_off, y),
        "linf_ours": d_ours.abs().max().item() * 255, "linf_official": d_off.abs().max().item() * 255,
        "mean_l2_ours": d_ours.norm(dim=1).mean().item(), "mean_l2_official": d_off.norm(dim=1).mean().item(),
        "max_pixel_diff": (a_ours - a_off).abs().max().item() * 255,
        "same_prediction": (model(a_ours).argmax(1) == model(a_off).argmax(1)).float().mean().item(),
        "seconds_ours": t_ours, "seconds_official": t_off,
    }


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    x, y = load_split("test")
    x, y = x.to(DEVICE), y.to(DEVICE)
    models = load_defended_models()
    base = models["baseline"]["model"]
    eps, alpha = EPS_MAIN, 2.5 * EPS_MAIN / PGD_STEPS
    out = {"eps": eps * 255, "pgd_steps": PGD_STEPS, "clean_acc": acc(base, x, y), "part_a": {}, "part_b": {}}

    # ---- A1. FGSM
    a1, t1 = run(lambda a, b: fgsm(base, a, b, eps), x, y)
    a2, t2 = run(lambda a, b: torchattacks.FGSM(base, eps=eps)(a, b), x, y)
    out["part_a"]["FGSM"] = describe(base, x, y, a1, a2, t1, t2)

    # ---- A2. PGD without random start (fully deterministic: should match exactly)
    a1, t1 = run(lambda a, b: pgd(base, a, b, eps, steps=PGD_STEPS, alpha=alpha, random_start=False), x, y)
    a2, t2 = run(lambda a, b: torchattacks.PGD(base, eps=eps, alpha=alpha, steps=PGD_STEPS,
                                                random_start=False)(a, b), x, y)
    out["part_a"]["PGD (no random start)"] = describe(base, x, y, a1, a2, t1, t2)

    # ---- A3. PGD with random start (different random draws, same distribution)
    set_seed(1)
    a1, t1 = run(lambda a, b: pgd(base, a, b, eps, steps=PGD_STEPS, alpha=alpha), x, y)
    set_seed(2)
    a2, t2 = run(lambda a, b: torchattacks.PGD(base, eps=eps, alpha=alpha, steps=PGD_STEPS)(a, b), x, y)
    out["part_a"]["PGD (random start)"] = describe(base, x, y, a1, a2, t1, t2)

    # ---- A4. DeepFool (L2, minimal perturbation)
    a1, t1 = run(lambda a, b: deepfool(base, a, b, overshoot=0.02, max_iter=50)[0], x, y)
    a2, t2 = run(lambda a, b: torchattacks.DeepFool(base, steps=50, overshoot=0.02)(a, b), x, y)
    d = describe(base, x, y, a1, a2, t1, t2)
    with torch.no_grad():
        ok = base(x).argmax(1) == y
    n1, n2 = (a1 - x).flatten(1).norm(dim=1)[ok], (a2 - x).flatten(1).norm(dim=1)[ok]
    d["median_l2_ours"], d["median_l2_official"] = n1.median().item(), n2.median().item()
    d["median_rel_diff_l2"] = ((n1 - n2).abs() / n2.clamp_min(1e-8)).median().item()
    out["part_a"]["DeepFool"] = d

    # ---- B. defended models under torchattacks.PGD vs our PGD
    for key, m in models.items():
        for variant, attacker in (("naive", m["model"]), ("adaptive", m.get("adaptive"))):
            if attacker is None:
                continue
            set_seed()
            a1, _ = run(lambda a, b: pgd(attacker, a, b, eps, steps=PGD_STEPS, alpha=alpha), x, y)
            set_seed()
            a2, _ = run(lambda a, b: torchattacks.PGD(attacker, eps=eps, alpha=alpha, steps=PGD_STEPS)(a, b), x, y)
            name = m["label"] + ("" if variant == "naive" else f" ({m['adaptive_name']})")
            out["part_b"][name] = {"acc_ours": acc(m["model"], a1, y), "acc_official": acc(m["model"], a2, y)}

    with open(RESULTS_DIR / "official_comparison.json", "w") as f:
        json.dump(out, f, indent=1)
    write_md(out)


def write_md(o):
    p = lambda v: f"{100 * v:.1f}%"
    L = [f"# Our attacks vs torchattacks (baseline model, eps = {o['eps']:g}/255, clean accuracy {p(o['clean_acc'])})", "",
         "| Attack | Acc. ours | Acc. torchattacks | Same prediction | Max pixel diff (x/255) | Time ours | Time torchattacks |",
         "|---|---|---|---|---|---|---|"]
    for k, d in o["part_a"].items():
        L.append(f"| {k} | {p(d['acc_ours'])} | {p(d['acc_official'])} | {p(d['same_prediction'])} | "
                 f"{d['max_pixel_diff']:.3f} | {d['seconds_ours']:.2f}s | {d['seconds_official']:.2f}s |")
    d = o["part_a"]["DeepFool"]
    L += ["", f"DeepFool median L2: ours {d['median_l2_ours']:.4f}, torchattacks {d['median_l2_official']:.4f} "
              f"(median per-image relative difference {100 * d['median_rel_diff_l2']:.1f}%).", "",
          "## Defended models: our PGD vs torchattacks.PGD", "",
          "| Model | Acc. ours | Acc. torchattacks |", "|---|---|---|"]
    for k, d in o["part_b"].items():
        L.append(f"| {k} | {p(d['acc_ours'])} | {p(d['acc_official'])} |")
    (RESULTS_DIR / "official_comparison.md").write_text("\n".join(L) + "\n", encoding="utf8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
