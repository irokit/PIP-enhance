"""Additional attacks for LVLM detection evaluation.

These are deliberately lightweight, batched-by-1 implementations that reuse the
same LVLM cross-entropy loss as the PGD baseline in the PIP reproduction. They
are intended for generating held-out attack types for detection evaluation, not
for claiming an exact reproduction of the original classification benchmarks.

Attack list:
  * APGD_CE_Attack: Auto-PGD with cross-entropy loss (AutoAttack component).
  * APGD_DLR_Attack: Auto-PGD with DLR loss (AutoAttack component).
  * FAB_Attack: simplified untargeted fast adaptive boundary attack.
  * AutoAttack: worst-case over APGD-CE, APGD-DLR, FAB.
  * UAPAttack: learn one universal perturbation from a held-out image set.
"""
import torch


def _project_delta(delta, image, eps, norm):
    if norm == 'linf':
        return torch.clamp(delta, -eps, eps)
    if norm == 'l2':
        flat = delta.reshape(delta.shape[0], -1)
        norm_val = flat.norm(dim=1, keepdim=True).clamp(min=1e-12)
        flat = flat * torch.clamp(eps / norm_val, max=1.0)
        return flat.reshape(delta.shape)
    raise ValueError(norm)


def _clamp_image(image, delta):
    return torch.clamp(image + delta, 0, 1)


def _ce_loss(model, image, question, answer):
    return model.get_loss(image, question, answer)


def _dlr_loss(model, image, question, answer, sign=-1.0):
    """DLR-style loss from logits of the first target token.

    For generative LVLMs we use the gold next-token logit vs the best other
    logit at the first answer position, which is the natural analogue of the
    classification DLR objective.
    """
    inputs = model._build_inputs(image, question)
    label = torch.tensor(model.processor(text=answer).input_ids).view(image.shape[0], -1).to(image.device)
    dtype = next(model.parameters()).dtype
    out = model.model(**inputs, return_dict=True)
    logits = out.logits[:, -1, :].float()
    target = label[:, 0].long()
    target_logit = logits.gather(1, target[:, None]).squeeze(1)
    masked = logits.clone()
    masked.scatter_(1, target[:, None], float('-inf'))
    best_other = masked.max(dim=1).values
    # Minimizing this is equivalent to maximizing (best_other - target_logit).
    return sign * (best_other - target_logit).mean()


class APGD_CE_Attack:
    def __init__(self, model, eps=8/255, steps=20, restarts=1, momentum=0.75):
        self.model, self.eps, self.steps = model, eps, steps
        self.restarts, self.momentum = restarts, momentum

    def __call__(self, image, question, answer):
        best = None; best_loss = -float('inf')
        for r in range(self.restarts):
            delta = (torch.rand_like(image) * 2 - 1) * self.eps if r > 0 else torch.zeros_like(image)
            delta.requires_grad_(True)
            opt = torch.optim.SGD([delta], lr=self.eps / 4)
            prev_grad = torch.zeros_like(image)
            for t in range(self.steps):
                self.model.zero_grad()
                loss = _ce_loss(self.model, _clamp_image(image, delta), question, answer)
                loss.backward()
                grad = delta.grad.detach()
                # Momentum-update direction; step size decays in the second half.
                momentum_grad = grad + self.momentum * prev_grad
                prev_grad = momentum_grad
                step = self.eps / (4 if t < self.steps // 2 else 8)
                with torch.no_grad():
                    delta.add_(step * momentum_grad.sign())
                    delta.copy_(_project_delta(delta, image, self.eps, 'linf'))
                delta.grad.zero_()
            with torch.no_grad():
                loss_val = _ce_loss(self.model, _clamp_image(image, delta).detach(), question, answer).item()
                if loss_val > best_loss:
                    best_loss, best = loss_val, _clamp_image(image, delta).detach().clone()
        return best


class APGD_DLR_Attack(APGD_CE_Attack):
    def __call__(self, image, question, answer):
        best = None; best_obj = -float('inf')
        for r in range(self.restarts):
            delta = (torch.rand_like(image) * 2 - 1) * self.eps if r > 0 else torch.zeros_like(image)
            delta.requires_grad_(True)
            prev_grad = torch.zeros_like(image)
            for t in range(self.steps):
                self.model.zero_grad()
                # Maximize DLR objective = best_other - target_logit.
                obj = -_dlr_loss(self.model, _clamp_image(image, delta), question, answer)
                obj.backward()
                grad = delta.grad.detach(); mg = grad + self.momentum * prev_grad
                prev_grad = mg
                step = self.eps / (4 if t < self.steps // 2 else 8)
                with torch.no_grad():
                    delta.add_(step * mg.sign())
                    delta.copy_(_project_delta(delta, image, self.eps, 'linf'))
                delta.grad.zero_()
            with torch.no_grad():
                obj_val = -_dlr_loss(self.model, _clamp_image(image, delta).detach(), question, answer).item()
                if obj_val > best_obj:
                    best_obj, best = obj_val, _clamp_image(image, delta).detach().clone()
        return best


class FAB_Attack:
    """Simplified untargeted FAB: step along normalized decision-boundary gradient."""
    def __init__(self, model, eps=8/255, steps=20, eta=1.5):
        self.model, self.eps, self.steps, self.eta = model, eps, steps, eta

    def __call__(self, image, question, answer):
        delta = torch.zeros_like(image, requires_grad=True)
        for t in range(self.steps):
            self.model.zero_grad()
            loss = _ce_loss(self.model, _clamp_image(image, delta), question, answer)
            loss.backward()
            grad = delta.grad.detach()
            grad_norm = grad.reshape(grad.shape[0], -1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1).clamp(min=1e-12)
            with torch.no_grad():
                # FAB-style update with decaying step toward the eps ball boundary.
                alpha = self.eta * self.eps / (2 ** (t / 4 + 1))
                delta.add_(alpha * grad / grad_norm)
                delta.copy_(_project_delta(delta, image, self.eps, 'linf'))
            delta.grad.zero_()
        return _clamp_image(image, delta).detach()


class AutoAttack:
    def __init__(self, model, eps=8/255, steps=20):
        self.model = model
        self.attacks = [APGD_CE_Attack(model, eps, steps),
                        APGD_DLR_Attack(model, eps, steps),
                        FAB_Attack(model, eps, steps)]

    def __call__(self, image, question, answer):
        cands = [atk(image, question, answer) for atk in self.attacks]
        losses = [_ce_loss(self.model, c.detach(), question, answer).item() for c in cands]
        return cands[int(torch.tensor(losses).argmax())]


class UAPAttack:
    """Learn one universal delta over a held-out training subset (not per image)."""
    def __init__(self, model, eps=8/255, steps=20, lr=2/255):
        self.model, self.eps, self.steps, self.lr = model, eps, steps, lr
        self.delta = None

    def fit(self, images, questions, answers):
        self.delta = torch.zeros_like(images[0])
        for i, (img, q, a) in enumerate(zip(images, questions, answers)):
            delta = self.delta.clone().detach().requires_grad_(True)
            for t in range(self.steps):
                self.model.zero_grad()
                loss = _ce_loss(self.model, _clamp_image(img, delta), q, a)
                loss.backward()
                with torch.no_grad():
                    delta.add_(self.lr * delta.grad.detach().sign())
                    delta.copy_(_project_delta(delta, img, self.eps, 'linf'))
                delta.grad.zero_()
            self.delta = delta.detach().clone()
        return self

    def __call__(self, image, question, answer=None):
        return _clamp_image(image, self.delta.expand_as(image)).detach()
