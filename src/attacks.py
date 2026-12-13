"""The three attacks, written from scratch (only torch autograd is used).

All functions take a model in eval mode, images x in [0, 1] of shape (N, 1, H, W)
and true labels y, and return adversarial images in [0, 1].
"""
import torch
import torch.nn.functional as F


def _input_grad(model, x, y):
    """Gradient of the cross-entropy loss with respect to the input pixels."""
    x = x.clone().detach().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    (grad,) = torch.autograd.grad(loss, x)
    return grad


def fgsm(model, x, y, eps):
    """Fast Gradient Sign Method (Goodfellow et al., 2015). L-inf, one step:

        x_adv = clip_[0,1]( x + eps * sign( grad_x L(f(x), y) ) )
    """
    grad = _input_grad(model, x, y)
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, steps=20, alpha=None, random_start=True):
    """Projected Gradient Descent (Madry et al., 2018). L-inf, iterative FGSM:

        x_0     = x + U(-eps, eps)                       (random start)
        x_{t+1} = Proj_{B_inf(x, eps) and [0,1]}( x_t + alpha * sign(grad L) )
    """
    if alpha is None:
        alpha = 2.5 * eps / steps
    x = x.detach()
    x_adv = x.clone()
    if random_start:
        x_adv = (x_adv + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        grad = _input_grad(model, x_adv, y)
        x_adv = x_adv + alpha * grad.sign()
        x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0, 1)  # projection
    return x_adv.detach()


def deepfool(model, x, y, overshoot=0.02, max_iter=50):
    """DeepFool (Moosavi-Dezfooli et al., 2016), L2 version, batched.

    Looks for the *smallest* perturbation that changes the decision. At each step
    the classifier is linearised around the current point and the image is moved
    to the closest linearised decision boundary:

        l*  = argmin_{k != y} |f_k - f_y| / ||w_k - w_y||,   w_k = grad_x f_k
        r_i = (|f_l* - f_y| + 1e-4) / ||w_l* - w_y||^2 * (w_l* - w_y)

    x_adv = x + (1 + overshoot) * sum_i r_i. Samples that are already
    misclassified get no perturbation. Works on logits, not on the softmax.
    Returns (x_adv, n_iter) where n_iter is the number of steps per sample.
    """
    x0 = x.detach()
    n = x0.size(0)
    view = (-1,) + (1,) * (x0.dim() - 1)
    r_tot = torch.zeros_like(x0)
    done = torch.zeros(n, dtype=torch.bool, device=x0.device)
    n_iter = torch.zeros(n, dtype=torch.long, device=x0.device)

    for _ in range(max_iter + 1):
        x_adv = (x0 + (1 + overshoot) * r_tot).clamp(0, 1).requires_grad_(True)
        logits = model(x_adv)
        done = done | (logits.argmax(1) != y)
        if done.all() or int(n_iter.max()) >= max_iter:
            break
        n_classes = logits.size(1)
        f_y = logits.gather(1, y[:, None]).squeeze(1)
        # In eval mode the samples are independent, so the gradient of the summed
        # logit gives every sample's own gradient in one backward pass.
        (g_y,) = torch.autograd.grad(f_y.sum(), x_adv, retain_graph=True)

        best_dist = torch.full((n,), float("inf"), device=x0.device)
        best_r = torch.zeros_like(x0)
        for k in range(n_classes):
            (g_k,) = torch.autograd.grad(logits[:, k].sum(), x_adv, retain_graph=True)
            w = g_k - g_y
            f = (logits[:, k] - f_y).detach()
            w_norm = w.flatten(1).norm(dim=1) + 1e-12
            dist = f.abs() / w_norm
            dist = torch.where(y == k, torch.full_like(dist, float("inf")), dist)
            better = dist < best_dist
            best_dist = torch.where(better, dist, best_dist)
            r_k = ((f.abs() + 1e-4) / w_norm**2).view(view) * w
            best_r = torch.where(better.view(view), r_k, best_r)

        active = ~done
        r_tot = r_tot + best_r * active.view(view).float()
        n_iter = n_iter + active.long()

    x_adv = (x0 + (1 + overshoot) * r_tot).clamp(0, 1).detach()
    return x_adv, n_iter
