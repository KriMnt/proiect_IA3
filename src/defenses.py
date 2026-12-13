"""Training code for the baseline and for the defenses.

Defense 1 - adversarial training     -> train_adversarial()
Defense 2 - input quantization       -> model.QuantizedInput (no training needed)
Defense 3 - defensive distillation   -> train_distillation()
"""
import copy
import time

import torch
import torch.nn.functional as F

from .attacks import pgd


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def fit(model, loaders, loss_fn, device, epochs=15, lr=1e-3, log_name="model"):
    """Generic training loop. loss_fn(model, x, y) returns the batch loss.

    Keeps the weights of the epoch with the best validation accuracy.
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_acc, best_state, history = -1.0, None, []
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model, x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * y.numel()
        sched.step()
        val_acc = accuracy(model, loaders["val"], device)
        train_loss = tot / len(loaders["train"].dataset)
        history.append({"epoch": ep, "loss": train_loss, "val_acc": val_acc})
        print(f"[{log_name}] epoch {ep:2d}  loss {train_loss:.4f}  val acc {val_acc:.4f}  ({time.time() - t0:.1f}s)")
        if val_acc > best_acc:
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history


# ---------------------------------------------------------------- baseline
def standard_loss(model, x, y):
    return F.cross_entropy(model(x), y)


# ------------------------------------------------- 1. adversarial training
def make_adversarial_loss(eps, steps=7, mix=0.5):
    """Madry-style adversarial training with a mix of clean and PGD examples:

        L = (1 - mix) * CE(f(x), y) + mix * CE(f(x_pgd), y)

    The PGD examples are crafted with the model in eval mode (fixed BatchNorm
    statistics) and our own pgd() from attacks.py.
    """

    def loss_fn(model, x, y):
        model.eval()
        x_adv = pgd(model, x, y, eps=eps, steps=steps)
        model.train()
        return (1 - mix) * F.cross_entropy(model(x), y) + mix * F.cross_entropy(model(x_adv), y)

    return loss_fn


# ----------------------------------------------- 3. defensive distillation
def make_temperature_loss(T):
    """Teacher training: cross-entropy on softmax(z / T)."""

    def loss_fn(model, x, y):
        return F.cross_entropy(model(x) / T, y)

    return loss_fn


def make_distillation_loss(teacher, T):
    """Student training on the teacher's soft labels at the same temperature T
    (Papernot et al., 2016):

        L = - sum_k softmax(z_teacher / T)_k * log softmax(z_student / T)_k

    At test time the student is used at T = 1, i.e. with its raw logits.
    """
    teacher.eval()

    def loss_fn(model, x, y):
        with torch.no_grad():
            soft = F.softmax(teacher(x) / T, dim=1)
        return -(soft * F.log_softmax(model(x) / T, dim=1)).sum(1).mean()

    return loss_fn
