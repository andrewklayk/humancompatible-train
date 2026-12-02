"""The single training loop.

Replaces train_loop_primal_dual / train_loop_sw / train_loop_adam. The per-batch
update is delegated to ``algorithm.step``; everything else (epoch-0 eval pass,
metric logging, validation) is shared. Slack variables (``use_slack``, never
enabled in the benchmark) were dropped.
"""
import time

import numpy as np
import torch
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR

from humancompatible.train.sqp.ghost.ghost_sqp import GhostSQP
from humancompatible.train.fairness.utils import BalancedBatchSampler
from humancompatible.train.dual_optim import PBM
from humancompatible.train.dual_optim.pbm import penalty_barrier_funcs

def calc_constraints(constraint_fn, bounds, fuse, constraints_to_eq, model, out, sens, labels, loss):
    """Raw constraints and their bounded(/equality) form (c - bound)."""
    if fuse:
        constraints = constraint_fn(model, out, sens, labels, loss=loss)
    else:
        constraints = constraint_fn(model, out, sens, labels)
    if constraints_to_eq:
        constraints_bounded_eq = torch.max(constraints - bounds, torch.zeros_like(constraints))
    else:
        constraints_bounded_eq = constraints - bounds
    return constraints, constraints_bounded_eq


def cgrad_cov_term(dual, c_eq_a, c_eq_b):
    """Extra objective term for split_cgrad + cgrad_var: puts back the covariance term
    that shared sampling has and split_cgrad drops.

    Shared samples:  E[lam phi'(c/p) grad c] = lam E[phi'(c/p)] grad c + lam Cov(phi'(c/p), grad c)
    split_cgrad:     E[lam phi'(c_A/p) grad c_B] = lam E[phi'(c/p)] grad c      (no Cov term)
    With A, B independent and identically distributed,
        1/2 (phi'(c_A/p) - phi'(c_B/p)) (grad c_A - grad c_B)
    is an unbiased estimate of Cov(phi'(c/p), grad c); this returns a scalar whose gradient
    is lam_j times that, summed over j. In the quadratic region of phi (c/p >= -1/2),
    phi'(c/p) = 1 + c/p and it equals the gradient of lam/(4p) (c_A - c_B)^2, whose
    expectation is lam/(2p) Var(c): the variance penalty. Uses the pre-update lam, p
    (call before algorithm.step), as PBM's surrogate does."""
    lam = dual.duals.detach().reshape(-1)
    pen = dual.penalties.detach().reshape(-1)
    phi_d = penalty_barrier_funcs[dual.param_groups[0]["pbf"]]["d"]
    c_a, c_b = c_eq_a.reshape(-1), c_eq_b.reshape(-1)
    dphi = phi_d(c_a.detach() / pen) - phi_d(c_b.detach() / pen)
    return (0.5 * lam * dphi) @ (c_a - c_b)


def calc_perclass_acc(group_onehot, labels, out):
    """Per-class/-group accuracy. ``out`` is a single logit for BCE tasks (argmax over
    dim=1 would be constant-0 there) vs. class logits for CE tasks."""
    if out.shape[-1] == 1:
        predictions = (out > 0).long().squeeze(-1)
    else:
        predictions = torch.argmax(out, dim=1)
    if labels.ndim > predictions.ndim:
        labels = labels.squeeze()
    correct = (predictions == labels).float()
    n_per = group_onehot.sum(dim=0)
    correct_per = group_onehot.T @ correct
    return (correct_per / (n_per + 1e-8)).detach().cpu().numpy()

def validate_model(model, val_data, loss_fn, constraint_fn, device):
    losses, constraints_list, acc_list = [], [], []
    with torch.no_grad():
        if isinstance(val_data, torch.utils.data.DataLoader):
            batches = val_data
        else:
            batches = [val_data]  # single full-dataset "batch"
        for feats, sens, labels in batches:
            feats = feats.to(device) if torch.is_tensor(feats) else feats
            sens = sens.to(device) if torch.is_tensor(sens) else sens
            labels = labels.to(device) if torch.is_tensor(labels) else labels
            out = model(feats)
            loss = loss_fn(out, labels)
            if loss.dim() > 0:
                loss = loss.mean()
            c = constraint_fn(model, out, sens, labels)
            acc = calc_perclass_acc(sens, labels, out)
            losses.append(loss.detach().cpu().numpy().item())
            constraints_list.append(c.detach().cpu().numpy())
            acc_list.append(acc)
    return np.mean(losses), np.mean(constraints_list, axis=0), np.mean(acc_list, axis=0)


def _epoch_record(epoch, train_time, losses, constraints, accs):
    return {
        "epoch": epoch,
        "time": train_time,
        "loss": np.mean(losses),
        "acc": np.mean(accs, axis=0),
    } | {f"c_{j}": c for j, c in enumerate(np.mean(constraints, axis=0))}


def _flat_grad_norm(scalar, params):
    """L2 norm of d(scalar)/d(params), via autograd (does NOT touch .grad / optimizer state)."""
    grads = torch.autograd.grad(scalar, params, retain_graph=False, allow_unused=True)
    total = torch.zeros((), device=scalar.device)
    for g in grads:
        if g is not None:
            total = total + g.pow(2).sum()
    return float(total.sqrt().detach().cpu())


def evaluate_optimality(model, algorithm, task, bundle, device):
    """KKT-style optimality metrics at the CURRENT iterate (end of epoch), computed
    in ONE forward + one ``autograd.grad`` over ``bundle.opt_eval`` (a FIXED sample,
    so the per-epoch curve carries no resampling noise).

    ``opt_eval`` is the WHOLE training set for tabular tasks (exact KKT residual), and
    a fixed class-balanced subsample for image tasks (exact for that subsampled
    empirical problem; CIFAR is class-balanced so a large subsample is representative).
    Returns ``None`` when ``bundle.opt_eval`` is ``None`` (e.g. ml mode).
    """
    if bundle.opt_eval is None:
        return None
    feats, sens, labels = bundle.opt_eval
    feats = feats.to(device) if torch.is_tensor(feats) else feats
    sens = sens.to(device) if torch.is_tensor(sens) else sens
    labels = labels.to(device) if torch.is_tensor(labels) else labels

    model.eval()
    bounds = torch.tensor([task.bound] * task.m, device=device)
    out = model(feats)
    loss = task.loss_fn(out, labels)
    f = loss.mean() if loss.dim() > 0 else loss
    # raw (signed, unbounded) constraints; pass the unreduced loss if the task fuses it
    if task.fuse_loss_constraint:
        c = task.constraint_fn(model, out, sens, labels, loss=loss)
    else:
        c = task.constraint_fn(model, out, sens, labels)
    g = c - bounds  # signed inequality residual c - bound <= 0

    params = [p for p in model.parameters() if p.requires_grad]
    dual = getattr(algorithm, "dual", None)
    has_duals = dual is not None and hasattr(dual, "duals")

    # f = full-batch objective (loss) at the frozen iterate; logged for every method so
    # tune.py's feasibility-first objective can read it (max_viol is the paired residual).
    # c are the RAW constraints (feasible <= bound)
    # g are the RESIDUALS/VIOLATIONS (feasible <= 0)
    # max_viol is the MAX RESIDUAL/VIOLATION (feasible <= 0)
    g_flat = g.detach().flatten()
    rec = {"loss": float(f.detach().cpu()), "max_viol": float(g_flat.max().cpu())}
    c_flat = c.detach().flatten()
    for j in range(c_flat.numel()):
        rec[f"c_{j}"] = float(c_flat[j].cpu())
    if has_duals:
        lam = dual.duals.detach().reshape(-1)
        if getattr(dual, "logscaled_dual_update", False):
            lam = lam.exp()
        lagrangian = f + lam @ g
        rec["L"] = float(lagrangian.detach().cpu())
        rec["grad_norm"] = _flat_grad_norm(lagrangian, params)
        rec["compl"] = float((lam * g).abs().sum().detach().cpu())
        for j in range(lam.numel()):
            rec[f"lambda_{j}"] = float(lam[j].cpu())
        if hasattr(dual, "penalties"):  # PBM
            for j, p in enumerate(dual.penalties.detach().reshape(-1).tolist()):
                rec[f"penalty_{j}"] = p
    else:
        rec["grad_norm"] = _flat_grad_norm(f, params)
    return rec


def train(model, algorithm, task, bundle, n_epochs, device, approach="ml", verbose=False,
          reweight_loss=False, split_batch=False, split_cgrad=False, cgrad_var=False):
    """Run training; returns (history_train, history_val, history_test, history_opt)
    as lists of dicts. ``history_opt`` holds the full-batch KKT optimality metrics
    (only populated when ``approach='opt'`` on a tabular task; empty otherwise).

    ``reweight_loss``: pass each sample's inverse-propensity group weight to
    ``loss_fn`` (as ``weight=``), correcting the training loss for
    ``BalancedBatchSampler``'s equal per-batch group representation. Requires
    ``bundle.train_loader``'s sampler to be a ``BalancedBatchSampler`` and
    ``loss_fn`` to accept a per-sample ``weight=`` kwarg (e.g. bce, not ce)."""
    model.to(device)
    if not device == "cpu": 
        print(torch.cuda.get_device_capability()[0])
        if torch.cuda.get_device_capability()[0] <= 7:
            print("Disabling cudnn")
            torch.backends.cudnn.enabled = False

    bounds = torch.tensor([task.bound] * task.m).to(device)
    constraint_fn = task.constraint_fn
    loss_fn = task.loss_fn
    fuse = task.fuse_loss_constraint
    c_to_eq = algorithm.constraints_to_eq

    group_weights = None
    if reweight_loss:
        sampler = getattr(bundle.train_loader, "batch_sampler", None)
        if not isinstance(sampler, BalancedBatchSampler):
            raise ValueError("reweight_loss=True requires a BalancedBatchSampler train loader")
        group_weights = sampler.group_weights.to(device)

    if split_batch and split_cgrad:
        raise ValueError("split_batch and split_cgrad are mutually exclusive")
    if cgrad_var and not (split_cgrad and isinstance(algorithm.dual, PBM)
                          and len(algorithm.dual.param_groups) == 1):
        raise ValueError("cgrad_var needs split_cgrad=True and a single-group PBM dual")
    if split_batch or split_cgrad:
        sampler = getattr(bundle.train_loader, "batch_sampler", None)
        if not isinstance(sampler, BalancedBatchSampler) or sampler._n_samples_per_group % 2:
            raise ValueError("split_batch / split_cgrad need a BalancedBatchSampler with an even "
                             "number of samples per group (batch_size / n_groups)")

    def _loss(out, labels, sens):
        if group_weights is None:
            return loss_fn(out, labels)
        w = (sens @ group_weights).unsqueeze(-1)
        return loss_fn(out, labels, weight=w)

    history_train, history_val, history_test, history_opt = [], [], [], []

    # setup scheduler
    steps_per_epoch = len(bundle.train_loader)
    total_steps  = n_epochs * steps_per_epoch
    warmup_steps = int(0.05 * total_steps)

    if not isinstance(algorithm.primal, GhostSQP): 
        sched = SequentialLR(
            algorithm.primal,
            schedulers=[
                LinearLR(algorithm.primal, 
                total_iters=warmup_steps),
                CosineAnnealingLR(algorithm.primal, T_max=total_steps - warmup_steps),
            ],
            milestones=[warmup_steps],
        )
    else:
        sched = None

    for epoch in range(n_epochs + 1):
        losses, constraints, accs = [], [], []
        train_start = time.perf_counter()

        if epoch == 0:
            model.eval()
            for feats, sens, labels in bundle.train_loader:
                feats, sens, labels = feats.to(device), sens.to(device), labels.to(device)
                out = model(feats)
                loss = _loss(out, labels, sens)
                c, _ = calc_constraints(constraint_fn, bounds, fuse, c_to_eq, model, out, sens, labels, loss)
                acc = calc_perclass_acc(sens, labels, out)
                losses.append((loss.mean() if loss.dim() > 0 else loss).detach().cpu().numpy().item())
                constraints.append(c.detach().cpu().numpy())
                accs.append(acc)
        else:
            model.train()
            for feats, sens, labels in bundle.train_loader:
                feats, sens, labels = feats.to(device), sens.to(device), labels.to(device)
                algorithm.zero_grad()
                out = model(feats)
                # split_batch: independent samples for loss and constraints. The sampler
                # SHUFFLES the batch, so first sort it by group (stable -> random order
                # within a group kept); with an even B/S per group, alternating positions
                # then give each half exactly B/(2S) samples of every group.
                if split_batch or split_cgrad:
                    order = torch.argsort(sens.argmax(dim=1), stable=True)
                    lo, co = order[0::2], order[1::2]
                else:
                    lo, co = slice(None), slice(None)
                pass_loss = algorithm.passes_loss_to_constraints
                if split_cgrad:
                    # split_cgrad: constraint VALUE on half A (lo), loss and constraint
                    # GRADIENT on half B (co). Straight-through: c_eq has the value of
                    # c_A and the gradient of c_B, so the dual sees c_A everywhere
                    # (phi'(c_A/p), dual + penalty updates) and backward gives
                    # lambda * phi'(c_A/p) * grad c_B -- no change to the dual optimizer.
                    loss = _loss(out[co], labels[co], sens[co])
                    c, c_eq_a = calc_constraints(constraint_fn, bounds, fuse, c_to_eq, model,
                                                 out[lo], sens[lo], labels[lo],
                                                 _loss(out[lo], labels[lo], sens[lo]) if pass_loss else None)
                    _, c_eq_b = calc_constraints(constraint_fn, bounds, fuse, c_to_eq, model,
                                                 out[co], sens[co], labels[co],
                                                 loss if pass_loss else None)
                    c_eq = c_eq_a.detach() + (c_eq_b - c_eq_b.detach())
                    # cgrad_var: add back the shared-sampling covariance (variance) term
                    extra = cgrad_cov_term(algorithm.dual, c_eq_a, c_eq_b) if cgrad_var else None
                else:
                    extra = None
                    loss = _loss(out[lo], labels[lo], sens[lo])
                    loss_for_c = None
                    if pass_loss:
                        loss_for_c = _loss(out[co], labels[co], sens[co]) if split_batch else loss
                    c, c_eq = calc_constraints(constraint_fn, bounds, fuse, c_to_eq, model,
                                               out[co], sens[co], labels[co], loss_for_c)
                loss_mean = loss.mean() if loss.dim() > 0 else loss
                
                # the extra term is optimized but not logged: losses keep the plain loss
                algorithm.step(loss_mean if extra is None else loss_mean + extra, c_eq)
                losses.append(loss_mean.detach().cpu().numpy().item())
                constraints.append(c.detach().cpu().numpy())
                accs.append(acc := calc_perclass_acc(sens, labels, out))

                if sched is not None:
                    # step the lr scheduler
                    sched.step()
            if algorithm.name == 'ssg' and (constraint_tol := getattr(algorithm, "constraint_tol", 0.0)):
                    algorithm.constraint_tol = constraint_tol * (1 - epoch / n_epochs)  # linear decay to 0


        train_time = time.perf_counter() - train_start
        history_train.append(_epoch_record(epoch, train_time, losses, constraints, accs))

        # print verbose if needed
        if verbose:
            constraints_print = np.mean(constraints, axis=0)
            constraints_max = constraints_print.max()
            print(
                f"epoch: {epoch}\n"
                f"time: {train_time}\n"
                f"loss: {np.mean(losses)}\n"
                f"acc: {np.mean(accs, axis=0)}\n"
                f"constraint max: {constraints_max}"
            )

        if bundle.val is not None:
            model.eval()
            v_loss, v_c, v_acc = validate_model(model, bundle.val, loss_fn, constraint_fn, device)
            history_val.append({"epoch": epoch, "time": train_time, "loss": v_loss, "acc": v_acc}
                               | {f"c_{j}": c for j, c in enumerate(v_c)})

        if bundle.test is not None:
            model.eval()
            t_loss, t_c, t_acc = validate_model(model, bundle.test, loss_fn, constraint_fn, device)
            history_test.append({"epoch": epoch, "time": train_time, "loss": t_loss, "acc": t_acc}
                                | {f"c_{j}": c for j, c in enumerate(t_c)})

        if approach == "opt":
            rec = evaluate_optimality(model, algorithm, task, bundle, device)
            if rec is not None:
                history_opt.append({"epoch": epoch, "time": train_time, **rec})

    return history_train, history_val, history_test, history_opt
