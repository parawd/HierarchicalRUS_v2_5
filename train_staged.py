"""单标签多分类专用：分阶段最优回载与两级对称校准训练 HierarchicalRUS v2.5（共享共性 R -> 有界条件瓶颈 U -> 解耦协同 S）。"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

from model import (
    EncS,
    RFeatureQueue,
    StagedRUS,
    branch_tcp_loss,
    classification_loss,
    excess_tcp_weight,
    fuse_branch_probs,
    fuse_prob_ru_s,
    hierarchical_r_supcon,
    s_kl_loss,
    true_class_prob,
    u_ib_loss,
)


def batches(loader, device):
    for views, labels in loader:
        yield tuple(view.to(device) for view in views), labels.to(device)


def corrupt_views(views, prob, noise_std, drop_prob, *, generator=None):
    """按样本以 prob 概率随机挑一个模态施加通道掩码与高斯噪声，返回 (views, clean_mask)。"""
    if prob <= 0.0 or (noise_std <= 0.0 and drop_prob <= 0.0):
        return views, None
    batch_size = views[0].size(0)
    num_views = len(views)
    device = views[0].device
    apply_mask = torch.rand(batch_size, device=device, generator=generator) < prob
    if not apply_mask.any():
        return views, torch.ones(batch_size, dtype=torch.bool, device=device)
    chosen_view = torch.randint(num_views, (batch_size,), device=device, generator=generator)
    corrupted = []
    for m, view in enumerate(views):
        sample_mask = (apply_mask & (chosen_view == m)).unsqueeze(1)
        if not sample_mask.any():
            corrupted.append(view)
            continue
        noisy = view.clone()
        if drop_prob > 0.0:
            keep = (torch.rand(view.shape, device=device, generator=generator) >= drop_prob).to(view.dtype)
            noisy = torch.where(sample_mask, noisy * keep, noisy)
        if noise_std > 0.0:
            eps = torch.randn(view.shape, device=device, dtype=view.dtype, generator=generator) * noise_std
            noisy = torch.where(sample_mask, noisy + eps, noisy)
        corrupted.append(noisy)
    return tuple(corrupted), ~apply_mask


@torch.no_grad()
def compute_r_key_weights(
    logits_r_list: list[torch.Tensor],
    labels: torch.Tensor,
    num_classes: int,
) -> list[torch.Tensor]:
    """计算各模态样本停止梯度的超额正确类概率，用作 R 跨模态对比的键可靠度权重。"""
    return [
        excess_tcp_weight(true_class_prob(z.detach(), labels).squeeze(1), num_classes, floor=0.05)
        for z in logits_r_list
    ]


@torch.no_grad()
def true_class_margin(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """计算真实类别相对于最高竞争类别的概率间隔 p_y - max_{c != y} p_c ∈ [-1, 1]，返回形状 [B, 1]。"""
    probs = F.softmax(logits.float(), dim=-1)
    y_idx = labels.long().unsqueeze(1)
    p_true = probs.gather(1, y_idx)
    masked = probs.scatter(1, y_idx, -1.0)
    p_other = masked.max(dim=-1, keepdim=True).values.clamp_min(0.0)
    return p_true - p_other


@torch.no_grad()
def true_class_rival_stats(
    logits: torch.Tensor,
    labels: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """计算类别数不变的 Top-2 竞争统计量 (p_true, p_other, pair_margin, rival_err)，形状均为 [B, 1]。

    当 C=2 时 p_true + p_other = 1，pair_margin 与 rival_err 严格恒等于 (p_true - p_other) 与 (1 - p_true)；
    当 C=257 (Caltech256) 且高置信预测正确 (如 0.45 vs 0.02) 时，rival_err 仅为 0.043 而非 0.55，消除多类门控虚高。
    """
    probs = F.softmax(logits.float(), dim=-1)
    y_idx = labels.long().unsqueeze(1)
    p_true = probs.gather(1, y_idx)
    masked = probs.scatter(1, y_idx, -1.0)
    p_other = masked.max(dim=-1, keepdim=True).values.clamp_min(0.0)
    denom = (p_true + p_other).clamp_min(eps)
    pair_margin = (p_true - p_other) / denom
    rival_err = (p_other / denom).clamp(0.0, 1.0)
    return p_true, p_other, pair_margin, rival_err


def compute_synergy_loss(
    model: StagedRUS | EncS,
    s_out: dict,
    labels: torch.Tensor,
    args,
) -> torch.Tensor:
    """在全开参考分布 cond_s_logits (w_s=1) 上直接训练 S，并在旁路用类别数不变竞争错误率 × 对数似然净增益监督门控。"""
    s_losses = []
    eps = 1e-6
    p_ru_true, _, m_ru_norm, rival_err = true_class_rival_stats(s_out["logits_ru"].detach(), labels, eps=eps)
    p_cond_true = true_class_prob(s_out["cond_s_logits"].detach(), labels).clamp_min(eps)
    need = ((0.20 - m_ru_norm) / 0.50).clamp(0.0, 1.0)

    if args.lambda_cls > 0.0:
        hard_weights = 1.0 + args.s_hard_weight * need.squeeze(1)
        s_losses.append(
            args.lambda_cls
            * classification_loss(
                s_out["cond_s_logits"],
                labels,
                sample_weights=hard_weights,
            )
        )

    if args.lambda_gate > 0.0:
        # 类别数不变 NLL 净增益门控目标：S 无净增益时严格为 0；S 有净增益时按 Top-2 竞争错误率打开
        nll_gain = p_cond_true.log() - p_ru_true.clamp_min(eps).log()
        soft_help = (nll_gain / 0.05).clamp(0.0, 1.0)
        g_target = (rival_err * soft_help).detach()
        gate_w = (1.0 + 2.0 * rival_err).float()
        bce = F.binary_cross_entropy_with_logits(
            s_out["gate_logit"].float(),
            g_target.float(),
            reduction="none",
        )
        s_losses.append(args.lambda_gate * (bce * gate_w).mean())

    if args.beta_s > 0.0 and s_out["S_dist"] is not None:
        s_losses.append(args.beta_s * s_kl_loss(s_out["S_dist"], s_out["S"]))

    if not s_losses:
        return s_out["cond_s_logits"].new_zeros(())
    return torch.stack(s_losses).sum()


def compute_total_loss(
    model: StagedRUS | EncS,
    out: dict,
    labels: torch.Tensor,
    args,
    *,
    include_u: bool = True,
    include_synergy: bool = True,
    u_scale: float = 1.0,
    s_scale: float = 1.0,
    r_queue: RFeatureQueue | None = None,
    r_key_weights: list[torch.Tensor] | None = None,
    aux_out: dict | None = None,
    train_r: bool = True,
    train_u: bool = True,
) -> torch.Tensor:
    """精简对称的三层总损失：
    1. 层级 1 (R): 共享头分类 + 键置信度加权 SupCon + R-TCP
    2. 层级 2 (U): 有界增量分类 + 类别条件 KL + 残差 RU-TCP
    3. 层级 3 (S): 全开难例分类 + S-VIB KL + 条件净增益门控 BCE（含无梯度单视角遮挡辅助流）
    """
    losses = []
    smooth = args.ru_label_smoothing

    if train_r:
        # ----- 1. 层级 1：跨模态类别共性 R -----
        loss_r_cls = torch.stack(
            [classification_loss(z, labels, label_smoothing=smooth) for z in out["logits_r_list"]]
        ).mean()
        losses.append(loss_r_cls)

        if args.lambda_r_con > 0.0:
            key_w = r_key_weights or compute_r_key_weights(out["logits_r_list"], labels, model.num_classes)
            losses.append(
                args.lambda_r_con
                * hierarchical_r_supcon(
                    out["R_list"],
                    labels,
                    key_weights=key_w,
                    mode=args.r_supcon_mode,
                    temperature=args.temperature,
                    queue=r_queue,
                )
            )
        if args.lambda_tcp > 0.0:
            losses.append(
                args.lambda_tcp
                * branch_tcp_loss(
                    out["r_tcp"],
                    out["r_branch_logits"],
                    labels,
                )
            )

    # ----- 2. 层级 2：单模态独特补充 U（第一级有界条件信息瓶颈）-----
    if train_u and include_u and u_scale > 0.0:
        u_losses = []
        u_logits_list = out.get("u_train_logits_list", out["logits_ru_list"])
        u_branch_logits = out.get("u_train_branch_logits", out["ru_branch_logits"])
        u_tcp = out.get("u_train_tcp", out["ru_modal_tcp"])
        if args.lambda_u_inc > 0.0:
            loss_u_inc = torch.stack(
                [classification_loss(z, labels, label_smoothing=smooth) for z in u_logits_list]
            ).mean()
            u_losses.append(args.lambda_u_inc * loss_u_inc)

        if args.beta_u > 0.0:
            kl_u = u_ib_loss(out["U_dists"], model.u_priors, labels)
            out["u_kl"] = kl_u.detach()
            u_losses.append(args.beta_u * kl_u)

        if args.lambda_tcp > 0.0:
            u_losses.append(
                args.lambda_tcp
                * branch_tcp_loss(
                    u_tcp,
                    u_branch_logits,
                    labels,
                )
            )

        if u_losses:
            losses.append(u_scale * torch.stack(u_losses).sum())

    # ----- 3. 层级 3：跨模态协同 S（第二级有界条件信息瓶颈 + 解耦净增益门控）-----
    if include_synergy and s_scale > 0.0:
        s_loss = compute_synergy_loss(model, out, labels, args)
        if aux_out is not None and args.s_aux_weight > 0.0:
            s_loss = s_loss + args.s_aux_weight * compute_synergy_loss(model, aux_out, labels, args)
        losses.append(s_scale * s_loss)

    if not losses:
        raise ValueError("没有任何激活的损失项，请检查损失权重配置。")
    return torch.stack(losses).sum()


def compute_ramp_scale(epoch: int, delay: int, warmup: int) -> float:
    """延迟静默 + 线性升温调度：前 delay 轮保持 0，之后用 warmup 轮线性升至 1。"""
    if epoch <= delay:
        return 0.0
    if warmup <= 0:
        return 1.0
    return min(1.0, (epoch - delay) / float(warmup))


def _build_optimizer(param_groups, base_lr: float, weight_decay: float):
    if weight_decay > 0.0:
        return torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=weight_decay)
    return torch.optim.Adam(param_groups, lr=base_lr)


def _metric_key(acc_val: float, ce_val: float, select_metric: str) -> tuple[float, float]:
    key = (-ce_val, acc_val) if select_metric == "ce" else (acc_val, -ce_val)
    if not all(math.isfinite(v) for v in key):
        raise FloatingPointError(f"验证指标非有限: acc={acc_val}, ce={ce_val}")
    return key


def _clone_state_cpu(model: torch.nn.Module) -> dict:
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def gamma_candidates(stage, max_gamma=1.0, fine=False):
    """U 包含四个角点，S 以 0 为回退。精调始终包含早停候选。"""
    if stage == "u":
        pairs = {(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)}
        if fine:
            pairs.update((i / 10, i / 10) for i in range(11))
            pairs.update((v, 0.0) for v in (0.25, 0.5, 0.75))
            pairs.add((0.0, 0.5))
        return sorted(pairs)
    grid = {0.0, 0.25, 0.5, 1.0, 1.5, 2.0, max_gamma}
    if fine:
        grid.update(i / 20 for i in range(21))
        grid.update((0.01, 0.02, 0.05))
        grid.update(i / 10 for i in range(11, int(10 * max_gamma) + 1))
    return sorted(v for v in grid if v <= max_gamma)


def safe_candidate(acc, ce, reference, tol):
    """以进入本阶段前固定的最佳预测为基准。-1 仅取消准确率增加时的 CE 上限。"""
    a0, c0 = reference
    if acc < a0 or not math.isfinite(ce):
        return False
    if acc == a0:
        return ce < c0 - 1e-6
    return tol == -1 or ce <= c0 * (1 + tol)


def _candidate_logits(model, out, stage, gamma):
    if stage == "u":
        gc, gt = gamma
        dz = torch.stack(out["unscaled_delta_u"], dim=1)
        tcp = (out["r_tcp_logits"] + gt * out["ru_tcp_delta"]).sigmoid()
        return fuse_branch_probs(out["r_branch_logits"] + gc * dz, tcp, model.num_classes)[0]
    return fuse_prob_ru_s(out["logits_ru"], out["s_logits"], gamma * out["gate_raw"], tau_s=model.tau_s)[0]


def choose_gamma(rows, reference, metric, tol):
    # None 代表恢复前一阶段整个模型。微调模式下，当前 gamma=0 未必等于之前的模型。
    best = None
    best_key = _metric_key(*reference, metric)
    for gamma, acc, ce in rows:
        if not safe_candidate(acc, ce, reference, tol):
            continue
        key = _metric_key(acc, ce, metric)
        if key > best_key:
            best, best_key = (gamma, acc, ce), key
    return best


def _calibrate(model, loader, device, stage, metric, max_gamma, tol, reference):
    scores = evaluate(
        model,
        loader,
        device,
        include_synergy=stage == "s",
        probe_gammas=gamma_candidates(stage, max_gamma, fine=True),
        probe_reference=reference,
        select_metric=metric,
        ce_tol=tol,
    )
    g = scores["probe_gamma"]
    if g is None and reference is not None:
        # 精调排序指标与早停指标可不同。保留早停时已验证的安全候选。
        return None
    if stage == "u":
        g = (0.0, 0.0) if g is None else g
        model.set_gamma_u(*g)
    else:
        g = 0.0 if g is None else g
        model.set_gamma(g)
    return g


def calibrate_gamma_u(model, val_loader, device, *, metric="acc", ce_tol=0.0, reference=None):
    return _calibrate(model, val_loader, device, "u", metric, 1.0, ce_tol, reference)


def calibrate_gamma(model, val_loader, device, *, metric="acc", max_gamma=1.0, ce_tol=0.0, reference=None):
    return _calibrate(model, val_loader, device, "s", metric, max_gamma, ce_tol, reference)


def _params(modules):
    return [p for m in modules for p in m.parameters() if p.requires_grad]


def stage_optimizer(model, stage, args):
    """每个阶段新建优化器。冻结时不构造前一级的损失或队列。"""
    if isinstance(model, EncS):
        if stage != "s":
            raise ValueError("EncS 只支持冻结编码器后的 S 训练")
        train_r = False
        groups = [{"params": model.s_parameters(), "lr": args.s_lr if args.s_lr is not None else args.lr}]
    elif stage == "r":
        model.set_stage("r")
        params = _params(model._r_modules())
        groups = [{"params": params}]
        train_r = True
    elif stage == "u":
        train_r = args.u_backbone_mode == "scaled" and args.u_r_lr_scale > 0
        model.set_stage("ru" if train_r else "u")
        groups = [{"params": _params(model._u_modules())}]
        if train_r:
            groups.append({"params": _params(model._r_modules()), "lr": args.lr * args.u_r_lr_scale})
    else:
        train_r = args.s_backbone_mode != "freeze" and args.s_ru_lr_scale > 0
        model.set_stage("joint" if train_r else "s")
        groups = [{"params": model.s_parameters(), "lr": args.s_lr if args.s_lr is not None else args.lr}]
        if train_r:
            groups.append({"params": model.ru_parameters(), "lr": args.lr * args.s_ru_lr_scale})
    model.zero_grad(set_to_none=True)
    return _build_optimizer(groups, args.lr, args.weight_decay), train_r


def _fit_stage(model, loaders, device, args, history, stage, tag):
    is_u, is_s = stage == "u", stage == "s"
    enc_s = isinstance(model, EncS)
    pred = {"r": "r", "u": "ru", "s": "rus"}[stage]
    base = "ru" if is_s else "r"
    if enc_s:
        base, pred = "enc", "es"
    epochs = {"r": args.epochs, "u": args.u_epochs, "s": args.s_epochs}[stage] or args.epochs
    patience = args.u_patience if is_u and args.u_patience is not None else args.patience
    warmup = args.s_warmup if is_s else (args.u_warmup if is_u else 0)
    use_cal = stage != "r" and not args.no_gamma_calibration and not (is_u and args.no_u_calibration)
    grid = gamma_candidates(stage, args.max_gamma) if use_cal else ()
    reference, best_key, best_state, best_ep = None, None, None, 0
    best_probe = None
    if is_u:
        model.set_gamma_u(1.0, 1.0)
    if is_s:
        model.set_gamma(1.0)
    if use_cal:
        anchor = evaluate(model, loaders["val"], device, include_u=is_s, include_synergy=False)
        reference = (anchor["acc_" + base], anchor["ce_" + base])
        best_key = _metric_key(*reference, args.select_metric)
        best_state = _clone_state_cpu(model)
        for name in ["_gamma"] if is_s else ["_gamma_u", "_gamma_u_tcp"]:
            best_state[name].zero_()

    optimizer, train_r = stage_optimizer(model, stage, args)
    # 冻结模式下若没有可用增益，保持 gamma=0，同时保留训练过的分支供原始消融。
    # 只保存新增分支的参数，R、RU 分别使用进入当前阶段时的原始快照。
    raw_key, raw_epoch = None, None
    params = [p for group in optimizer.param_groups for p in group["params"]]
    queue = RFeatureQueue(args.r_queue_size) if train_r and args.r_queue_size else None
    train_u = is_u or (is_s and train_r)
    for epoch in range(1, epochs + 1):
        model.train()
        if queue is not None:
            queue.reset()
        scale = compute_ramp_scale(epoch, 0, warmup)
        total, kl_sum, count = 0.0, 0.0, 0
        for views, labels in batches(loaders["train"], device):
            optimizer.zero_grad(set_to_none=True)
            if args.train_corrupt_prob > 0:
                views, _ = corrupt_views(
                    views, args.train_corrupt_prob, args.train_corrupt_noise, args.train_corrupt_drop
                )
            out = (
                model(views)
                if enc_s
                else model(
                    views,
                    include_u=stage != "r",
                    include_synergy=is_s,
                    u_enc_grad_scale=args.u_enc_grad_scale * (scale if is_u else 1.0) if train_r else 0.0,
                    s_enc_grad_scale=args.s_enc_grad_scale * scale
                    if is_s and args.s_backbone_mode == "scaled"
                    else 0.0,
                )
            )
            kw = compute_r_key_weights(out["logits_r_list"], labels, model.num_classes) if train_r else None
            aux = (
                model.forward_synergy_aux(out["H"], drop_prob=args.s_aux_drop, noise_std=args.s_aux_noise)
                if is_s and args.s_aux_weight > 0
                else None
            )
            loss = compute_total_loss(
                model,
                out,
                labels,
                args,
                include_u=stage != "r" and not enc_s,
                include_synergy=is_s,
                train_r=train_r,
                train_u=train_u,
                u_scale=scale if is_u else 1.0,
                s_scale=scale,
                r_queue=queue,
                r_key_weights=kw,
                aux_out=aux,
            )
            if not loss.isfinite():
                raise FloatingPointError(f"{tag} epoch={epoch} 损失非有限")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0, error_if_nonfinite=True)
            optimizer.step()
            if queue is not None:
                queue.enqueue(out["R_list"], labels, key_weights=kw)
            total += loss.item() * len(labels)
            if "u_kl" in out:
                kl_sum += out["u_kl"].item() * len(labels)
            count += len(labels)
        val = evaluate(
            model,
            loaders["val"],
            device,
            include_u=stage != "r",
            include_synergy=is_s,
            probe_gammas=grid,
            probe_reference=reference,
            select_metric=args.select_metric,
            ce_tol=args.gamma_ce_tol,
        )
        a, c = val["acc_" + pred], val["ce_" + pred]
        candidate = (val["probe_acc_" + pred], val["probe_ce_" + pred]) if grid else (a, c)
        key = _metric_key(*candidate, args.select_metric)
        if best_key is None or key > best_key:
            best_key, best_ep, best_state = key, epoch, _clone_state_cpu(model)
            best_probe = val.get("probe_gamma")
        if use_cal and not train_r and best_ep == 0:
            current_raw = _metric_key(a, c, args.select_metric)
            if raw_key is None or current_raw > raw_key:
                raw_key, raw_epoch = current_raw, epoch
                for name, param in model.named_parameters():
                    if param.requires_grad:
                        best_state[name] = param.detach().to("cpu", copy=True)
        history.append(
            dict(
                stage=tag,
                epoch=epoch,
                train_loss=total / count,
                scale=scale,
                u_kl=kl_sum / count if train_u and args.beta_u > 0 else None,
                val=val,
            )
        )
        line = f"{tag} {epoch}/{epochs} loss={total / count:.6f} val_acc_{pred}={a:.6f} val_ce_{pred}={c:.6f}"
        if train_u and args.beta_u > 0:
            line += f" KL_U={kl_sum / count:.5f}"
        if is_u:
            line += f" val_acc_r={val['acc_r']:.6f} gain_u={val['gain_u_acc']:+.6f}"
        if is_s:
            line += (
                f" val_acc_{base}={val['acc_' + base]:.6f} gain_s={val['gain_acc']:+.6f}"
                f" w_s(r/w)={val['gate_' + base + '_right']}/{val['gate_' + base + '_wrong']}"
                f" fix={val['fixed']}/brk={val['broken']} net={val['net_fixed']:+d}"
            )
        if grid:
            line += (
                f" probe_gamma={val['probe_gamma']} probe_acc={candidate[0]:.6f} probe_ce={candidate[1]:.6f}"
            )
        print(line, flush=True)
        if patience and epoch >= warmup and epoch - best_ep >= patience:
            break

    model.load_state_dict(best_state)
    model.eval()
    if use_cal and best_ep:
        opts = dict(metric=args.gamma_metric, ce_tol=args.gamma_ce_tol, reference=reference)
        if is_u:
            calibrated = calibrate_gamma_u(model, loaders["val"], device, **opts)
        else:
            calibrated = calibrate_gamma(model, loaders["val"], device, max_gamma=args.max_gamma, **opts)
        if calibrated is None:
            saved_gamma = best_probe
            if is_u:
                model.set_gamma_u(*saved_gamma)
            else:
                model.set_gamma(saved_gamma)
    val = evaluate(
        model, loaders["val"], device, include_u=stage != "r", include_synergy=is_s, report_raw=is_s
    )
    gamma = (
        [model.gamma_u.item(), model.gamma_u_tcp.item()] if is_u else (model.gamma.item() if is_s else None)
    )
    print(
        f"[{tag}] selected_epoch={best_ep} gamma={gamma} acc={val['acc_' + pred]:.6f} ce={val['ce_' + pred]:.6f}",
        flush=True,
    )
    return dict(
        epochs_run=epoch,
        selected_epoch=best_ep,
        best_epoch=best_ep,
        reference=reference,
        fallback=best_ep == 0,
        raw_epoch=best_ep or raw_epoch,
        gamma=gamma,
        val=val,
    )


def train_end_to_end(
    model,
    loaders,
    device,
    args,
    history,
    *,
    include_u=True,
    include_synergy=True,
    tag=None,
    start_stage="r",
    previous=None,
):
    """允许从已加载的 R 或校准 RU 继续。每个阶段独立早停，epoch 0 表示回退。"""
    if isinstance(model, EncS):
        result = _fit_stage(model, loaders, device, args, history, "s", f"{tag or 'enc_s'}[S]")
        return {
            "s_stage": result,
            "s_backbone_mode": "freeze",
            "s_selected_epoch": result["selected_epoch"],
            "gamma": result["gamma"],
            "epochs_run": result["epochs_run"],
        }
    if include_synergy and not include_u:
        raise ValueError("StagedRUS 的 S 需要 RU 输入。纯编码器协同实验请使用 EncS。")
    phases = ["r"] + (["u"] if include_u else []) + (["s"] if include_synergy else [])
    info = dict(previous or {})
    for stage in phases[phases.index(start_stage) :]:
        result = _fit_stage(model, loaders, device, args, history, stage, f"{tag or 'hier'}[{stage.upper()}]")
        info[stage + "_stage"] = result
        info["epochs_run"] = info.get("epochs_run", 0) + result["epochs_run"]
        info["selected_epoch"] = result["selected_epoch"]
        info["best_epoch"] = result["best_epoch"]
        if stage == "r":
            info["best_r_epoch"] = result["selected_epoch"]
        elif stage == "u":
            info["u_backbone_mode"] = args.u_backbone_mode
            info["gamma_u"] = result["gamma"]
            info["ru_selected_epoch"] = result["selected_epoch"]
        else:
            info["s_backbone_mode"] = args.s_backbone_mode
            info["s_selected_epoch"] = result["selected_epoch"]
            info["gamma"] = result["gamma"]
    return info


@torch.no_grad()
def evaluate(
    model: StagedRUS | EncS,
    loader,
    device,
    *,
    include_u: bool = True,
    include_synergy: bool = True,
    report_raw: bool = False,
    noise_std: float = 0.0,
    drop_prob: float = 0.0,
    corrupt_seed: int | None = None,
    probe_gammas=(),
    probe_reference=None,
    ce_tol: float = 0.0,
    select_metric: str = "acc",
) -> dict:
    model.eval()
    enc_s = isinstance(model, EncS)
    base, pred = ("enc", "es") if enc_s else ("ru", "rus")
    if enc_s:
        include_u = False
    totals: dict[str, float] = {}
    weights_all: list[torch.Tensor] = []
    ru_correct_all: list[torch.Tensor] = []
    fixed_total = broken_total = 0
    probe_stage = "s" if include_synergy else "u"
    probe_sums = None
    raw_fixed = raw_broken = 0
    raw_weights = []

    gen = None
    if noise_std > 0.0 or drop_prob > 0.0:
        gen = torch.Generator(device=device)
        gen.manual_seed(0 if corrupt_seed is None else corrupt_seed)

    for views, labels in batches(loader, device):
        if gen is not None:
            views, _ = corrupt_views(views, 1.0, noise_std, drop_prob, generator=gen)
        if enc_s:
            out = model(views, include_synergy=include_synergy)
            classifiers = {base: out["logits_ru"]}
        else:
            out = model(views, include_u=include_u, include_synergy=include_synergy)
            classifiers = {"r": out["logits_r"]}
        if include_u:
            classifiers["ru"] = out["logits_ru"]
            # 同权重 2x2 解耦诊断（基于未缩放 gamma_u=1 增量：B=RU+R_TCP, C=R+RU_TCP, D_raw=RU+RU_TCP）
            classifiers["ru_rtcp"], _ = fuse_branch_probs(
                out["u_train_branch_logits"], out["r_tcp"].detach(), model.num_classes
            )
            classifiers["r_rutcp"], _ = fuse_branch_probs(
                out["r_branch_logits"], out["u_train_tcp"].detach(), model.num_classes
            )
            classifiers["ru_raw"], _ = fuse_branch_probs(
                out["u_train_branch_logits"], out["u_train_tcp"].detach(), model.num_classes
            )
        if include_synergy and (include_u or enc_s):
            classifiers[pred] = out["logits_rus"]
            if report_raw:
                classifiers["raw_" + pred], _ = fuse_prob_ru_s(
                    out["logits_ru"],
                    out["s_logits"],
                    out["gate_raw"].clamp(0.0, 1.0),
                    tau_s=model.tau_s,
                )
                raw_ok = classifiers["raw_" + pred].argmax(1) == labels
                ru_ok = out["logits_ru"].argmax(1) == labels
                raw_fixed += int((raw_ok & ~ru_ok).sum().item())
                raw_broken += int((~raw_ok & ru_ok).sum().item())
                raw_weights.append(out["gate_raw"].flatten().cpu())
            weights_all.append(out["s_prob_weight"].reshape(-1).cpu())
            totals["s_kl"] = totals.get("s_kl", 0.0) + s_kl_loss(out["S_dist"], out["S"]).item() * len(labels)

        if probe_gammas:
            rows = []
            for g in probe_gammas:
                lp = _candidate_logits(model, out, probe_stage, g)
                rows.append(
                    torch.stack(
                        [
                            (lp.argmax(1) == labels).sum().double(),
                            F.cross_entropy(lp, labels, reduction="sum").double(),
                        ]
                    )
                )
            stats = torch.stack(rows)
            probe_sums = stats if probe_sums is None else probe_sums + stats
        for name, logits in classifiers.items():
            totals[f"ce_{name}"] = (
                totals.get(f"ce_{name}", 0.0) + F.cross_entropy(logits, labels, reduction="sum").item()
            )
            totals[f"acc_{name}"] = (
                totals.get(f"acc_{name}", 0.0) + (logits.argmax(dim=1) == labels).sum().item()
            )

        if include_synergy and (include_u or enc_s):
            ru_ok = out["logits_ru"].argmax(dim=1) == labels
            rus_ok = out["logits_rus"].argmax(dim=1) == labels
            fixed_total += int((~ru_ok & rus_ok).sum().item())
            broken_total += int((ru_ok & ~rus_ok).sum().item())
            ru_correct_all.append(ru_ok.cpu())

    n = len(loader.dataset)
    metrics = {name: value / n for name, value in totals.items()}

    if include_u:
        metrics["gain_u_acc"] = metrics["acc_ru"] - metrics["acc_r"]
        metrics["gain_u_ce"] = metrics["ce_r"] - metrics["ce_ru"]
        metrics["gain_u_cls_acc"] = metrics["acc_ru_rtcp"] - metrics["acc_r"]
        metrics["gain_u_tcp_acc"] = metrics["acc_r_rutcp"] - metrics["acc_r"]
        metrics["gain_u_raw_acc"] = metrics["acc_ru_raw"] - metrics["acc_r"]

    if include_synergy and (include_u or enc_s):
        w_cat = torch.cat(weights_all)
        ru_ok_cat = torch.cat(ru_correct_all)
        metrics["gate_mean"] = w_cat.mean().item()
        metrics["gate_std"] = w_cat.std(unbiased=False).item()
        metrics["fixed"] = fixed_total
        metrics["broken"] = broken_total
        metrics["gate_ru_right"] = w_cat[ru_ok_cat].mean().item() if ru_ok_cat.any() else None
        metrics["gate_ru_wrong"] = w_cat[~ru_ok_cat].mean().item() if (~ru_ok_cat).any() else None

        metrics["net_fixed"] = fixed_total - broken_total
        if report_raw:
            raw_w = torch.cat(raw_weights)
            metrics.update(
                raw_fixed=raw_fixed,
                raw_broken=raw_broken,
                raw_net_fixed=raw_fixed - raw_broken,
                raw_gate_ru_right=raw_w[ru_ok_cat].mean().item() if ru_ok_cat.any() else None,
                raw_gate_ru_wrong=raw_w[~ru_ok_cat].mean().item() if (~ru_ok_cat).any() else None,
            )

        for branch, suffix in ((pred, ""), ("raw_" + pred, "_raw")):
            if f"ce_{branch}" not in metrics:
                continue
            metrics[f"gain_cls{suffix}"] = metrics["ce_" + base] - metrics[f"ce_{branch}"]
            metrics[f"gain_acc{suffix}"] = metrics[f"acc_{branch}"] - metrics["acc_" + base]

    if probe_gammas:
        if not include_synergy:
            base, pred = "r", "ru"
        reference = probe_reference or (metrics["acc_" + base], metrics["ce_" + base])
        rows = [(g, a / n, c / n) for g, (a, c) in zip(probe_gammas, probe_sums.tolist())]
        choice = choose_gamma(rows, reference, select_metric, ce_tol)
        g, a, c = choice if choice is not None else (None, *reference)
        metrics.update(probe_gamma=g, probe_acc=a, probe_ce=c)
        metrics["probe_acc_" + pred] = a
        metrics["probe_ce_" + pred] = c
    if enc_s:
        metrics = {k.replace("gate_ru_", "gate_enc_"): v for k, v in metrics.items()}
    return metrics


def print_classification(stage: str, split: str, scores: dict):
    fields = ("acc_r", "acc_ru", "acc_rus", "gain_acc", "ce_r", "ce_ru", "ce_rus", "gain_cls")
    line = "  ".join(f"{name}={scores[name]:.6f}" for name in fields if name in scores)
    extra = ""
    if "gate_mean" in scores:
        gr = scores.get("gate_ru_right")
        gw = scores.get("gate_ru_wrong")
        gr_str = f"{gr:.4f}" if gr is not None else "n/a"
        gw_str = f"{gw:.4f}" if gw is not None else "n/a"
        extra = (
            f"  w_s={scores['gate_mean']:.4f}+/-{scores['gate_std']:.4f}"
            f"  w_right={gr_str}  w_wrong={gw_str}  fix={scores['fixed']}/brk={scores['broken']}"
        )
    if "acc_raw_rus" in scores:
        extra += f" raw_acc={scores['acc_raw_rus']:.6f} raw_ce={scores['ce_raw_rus']:.6f} net={scores['net_fixed']:+d}"
    print(f"[{stage}] {split:5}  {line}{extra}", flush=True)


def build_model_config(dataset, args) -> dict:
    share_r = (args.r_supcon_mode != "A") if args.share_r_classifier is None else args.share_r_classifier
    return {
        "input_dims": dataset.input_dims,
        "num_classes": dataset.num_classes,
        "hidden_dims": tuple(args.hidden_dims),
        "latent_dim": args.latent_dim,
        "r_dim": args.r_dim,
        "u_dim": args.u_dim,
        "s_dim": args.s_dim,
        "share_r_classifier": share_r,
        "isolate_u": args.isolate_u,
        "tau_u": args.tau_u,
        "attention_heads": args.attention_heads,
        "synergy_arch": args.synergy_arch,
        "use_s_vib": args.use_s_vib,
        "gate_mode": args.gate_mode,
        "gate_hidden_dim": args.gate_hidden_dim,
        "gate_init_bias": args.gate_init_bias,
        "tau_s": args.tau_s,
        "enc_dropout": args.enc_dropout,
        "ru_dropout": args.ru_dropout,
        "s_dropout": args.s_dropout,
    }


def add_shared_arguments(parser: argparse.ArgumentParser):
    from data import add_dataset_arguments

    add_dataset_arguments(parser.add_argument_group("数据"))

    training = parser.add_argument_group("无盲区递进回载与两级校准训练")
    training.add_argument("--epochs", "--ru-epochs", dest="epochs", type=int, default=40)
    training.add_argument(
        "--s-epochs",
        type=int,
        default=None,
        help="可选：协同阶段 S 的最大训练轮数（默认与 --epochs 相同，受 --patience 早停控制）",
    )
    training.add_argument("--patience", "--ru-patience", dest="patience", type=int, default=8)
    training.add_argument("--lr", "--ru-lr", dest="lr", type=float, default=1e-3)
    training.add_argument("--s-lr", type=float, default=None, help="可选：协同分支 S 与门控的独立学习率")
    training.add_argument("--u-delay", type=int, default=0, help="旧参数，已改为 R 完整早停后再训练 U")
    training.add_argument("--u-epochs", type=int, default=None)
    training.add_argument("--u-patience", type=int, default=None)
    training.add_argument("--u-backbone-mode", choices=("freeze", "scaled"), default="freeze")
    training.add_argument("--u-r-lr-scale", type=float, default=0.2)
    training.add_argument(
        "--gamma-ce-tol", type=float, default=0.0, help="相对 CE 容忍度，默认 0，-1 复现旧版准确率优先策略"
    )
    training.add_argument(
        "--u-warmup", type=int, default=2, help="延迟结束后的 U 损失与编码器回传线性升温轮数"
    )
    training.add_argument(
        "--u-enc-grad-scale",
        type=float,
        default=0.05,
        help="U 分支回传给模态编码器 E_m 的温和梯度比例（--isolate-u 时强制为 0）",
    )
    training.add_argument(
        "--s-delay",
        type=int,
        default=4,
        help="兼容保留参数（Phase 3 现统一从早停收敛的最佳 RU 权重回载启动）",
    )
    training.add_argument(
        "--s-warmup",
        "--s-reg-warmup",
        dest="s_warmup",
        type=int,
        default=3,
        help="Phase 3 启动后的 S 损失线性升温轮数",
    )
    training.add_argument(
        "--s-backbone-mode",
        choices=("freeze", "nograd", "scaled"),
        default="freeze",
        help="Phase 3 主干训练策略：freeze=冻结最佳 RU(默认, 方案A), nograd=微调 RU 且截断 S->E_m(方案B), scaled=微调 RU 且保留 S->E_m(方案C)",
    )
    training.add_argument(
        "--s-ru-lr-scale",
        type=float,
        default=0.2,
        help="当 --s-backbone-mode 为 nograd/scaled 时，Phase 3 中 RU 主干相对 --lr 的温和微调学习率比例",
    )
    training.add_argument(
        "--s-enc-grad-scale",
        type=float,
        default=0.2,
        help="当 --s-backbone-mode=scaled 时，S 回传给模态编码器 E_m 的基准比例（模型内自动除以 max(1, M-1)）",
    )
    training.add_argument(
        "--select-metric", "--s-select-metric", dest="select_metric", choices=("acc", "ce"), default="acc"
    )
    training.add_argument("--no-gamma-calibration", action="store_true")
    training.add_argument(
        "--no-u-calibration",
        action="store_true",
        help="禁用第一级瓶颈 (gamma_u, gamma_u_tcp) 验证集校准，保持固定 1.0",
    )
    training.add_argument("--gamma-metric", choices=("ce", "acc"), default="acc")
    training.add_argument("--max-gamma", type=float, default=1.0)
    training.add_argument("--weight-decay", type=float, default=1e-4)
    training.add_argument("--ru-label-smoothing", type=float, default=0.0)
    training.add_argument("--batch-size", type=int, default=256)
    training.add_argument("--num-workers", type=int, default=0)
    training.add_argument("--device", default="auto")

    arch = parser.add_argument_group("结构（共享共性底座 + 两级有界条件信息瓶颈）")
    arch.add_argument("--hidden-dims", type=int, nargs="*", default=(512, 256))
    arch.add_argument("--latent-dim", type=int, default=256)
    arch.add_argument("--r-dim", type=int, default=None, help="默认 max(latent_dim, num_classes)")
    arch.add_argument("--u-dim", type=int, default=None, help="默认 max(latent_dim // 2, num_classes, 32)")
    arch.add_argument("--s-dim", type=int, default=None, help="默认 max(latent_dim // 2, 32)")
    arch.add_argument(
        "--r-supcon-mode",
        choices=("A", "B", "C"),
        default="B",
        help="R 对比模式：A=仅同模态异样本, B=置信度加权同模态+跨模态异样本(默认), C=含同样本跨模态",
    )
    arch.add_argument(
        "--r-queue-size",
        type=int,
        default=1024,
        help="R 跨样本对比的轮内无梯度 FIFO 队列长度（0 表示禁用队列）",
    )
    arch.add_argument("--share-r-classifier", dest="share_r_classifier", action="store_true", default=None)
    arch.add_argument("--no-share-r-classifier", dest="share_r_classifier", action="store_false")
    arch.add_argument(
        "--isolate-u",
        action="store_true",
        default=False,
        help="启用后彻底截断 U -> E_m 梯度（等同于 --u-enc-grad-scale 0）",
    )
    arch.add_argument(
        "--tau-u", type=float, default=1.5, help="第一级单模态有界对数几率增量上界 tau_u * tanh(Delta_z_U)"
    )
    arch.add_argument("--attention-heads", type=int, default=4)
    arch.add_argument("--synergy-arch", choices=("attention", "bilinear", "hybrid"), default="hybrid")
    arch.add_argument("--use-s-vib", action="store_true", default=True)
    arch.add_argument("--no-s-vib", dest="use_s_vib", action="store_false")
    arch.add_argument(
        "--tau-s", type=float, default=2.5, help="第二级跨模态有界对数几率修正上界 tau_s * tanh(Delta_z_S)"
    )
    arch.add_argument("--gate-mode", choices=("global", "sample"), default="sample")
    arch.add_argument("--gate-hidden-dim", type=int, default=32)
    arch.add_argument("--gate-init-bias", type=float, default=-1.5)
    arch.add_argument("--enc-dropout", type=float, default=0.1)
    arch.add_argument("--ru-dropout", type=float, default=0.1)
    arch.add_argument("--s-dropout", type=float, default=0.1)

    corrupt = parser.add_argument_group("单视角遮挡重归一化辅助流与测试集抗噪评测")
    corrupt.add_argument(
        "--s-aux-weight",
        type=float,
        default=0.5,
        help="无梯度单视角遮挡重归一化辅助流对 S 与门控的训练权重（0 表示关闭）",
    )
    corrupt.add_argument("--s-aux-drop", type=float, default=0.5, help="辅助流随机遮挡单模态特征通道的比例")
    corrupt.add_argument(
        "--s-aux-noise", type=float, default=0.3, help="辅助流重归一化前的微弱方向扰动标准差"
    )
    corrupt.add_argument(
        "--train-corrupt-prob", "--s-corrupt-prob", dest="train_corrupt_prob", type=float, default=0.0
    )
    corrupt.add_argument(
        "--train-corrupt-noise", "--s-corrupt-noise", dest="train_corrupt_noise", type=float, default=1.0
    )
    corrupt.add_argument(
        "--train-corrupt-drop", "--s-corrupt-drop", dest="train_corrupt_drop", type=float, default=0.0
    )
    corrupt.add_argument("--eval-noise-stds", type=float, nargs="*", default=(0.5, 1.0, 2.0))

    losses = parser.add_argument_group("精简对称损失权重（3 层 × 核心项）")
    losses.add_argument(
        "--lambda-enc", type=float, default=1.0, help="Baseline 融合分类损失和 Enc+S 前级逐模态分类损失的权重"
    )
    losses.add_argument("--lambda-tcp", type=float, default=1.0, help="单模态 TCP 置信度回归权重")
    losses.add_argument("--lambda-r-con", type=float, default=0.1, help="R 键置信度加权监督对比权重")
    losses.add_argument("--lambda-u-inc", type=float, default=1.0, help="U 第一级有界增量分类权重")
    losses.add_argument("--beta-u", type=float, default=0.01, help="U U 类别条件 KL 权重，潜变量维度求和")
    losses.add_argument("--lambda-cls", type=float, default=1.0, help="S 全开参考分布难例加权分类权重")
    losses.add_argument(
        "--s-hard-weight", type=float, default=2.0, help="S 难例加权系数：1 + alpha * need_norm"
    )
    losses.add_argument(
        "--lambda-gate", type=float, default=0.3, help="旁路类别数不变竞争净增益门控 BCE 监督权重"
    )
    losses.add_argument("--beta-s", type=float, default=1e-3, help="S 第二级 VIB 标准高斯先验 KL 权重")
    losses.add_argument("--temperature", type=float, default=0.1)

    # 兼容旧命令行脚本的无操作废弃参数（隐藏帮助信息）
    for legacy_flag in (
        "--lambda-u-dec",
        "--lambda-b",
        "--lambda-s-sep",
        "--lambda-delta",
        "--lambda-s-tcp",
        "--s-kv-noise",
    ):
        losses.add_argument(legacy_flag, type=float, default=0.0, help=argparse.SUPPRESS)
    losses.add_argument("--sep-kind", default="cka", help=argparse.SUPPRESS)


def resolve_args(args, parser):
    if args.u_epochs is not None and args.u_epochs < 1:
        parser.error("u-epochs 必须为正")
    if args.u_patience is not None and args.u_patience < 0:
        parser.error("u-patience 必须非负")
    if not math.isfinite(args.gamma_ce_tol) or (args.gamma_ce_tol < 0 and args.gamma_ce_tol != -1):
        parser.error("gamma-ce-tol 必须非负或为 -1")
    if not math.isfinite(args.max_gamma) or args.max_gamma < 0 or args.u_r_lr_scale < 0:
        parser.error("max-gamma、u-r-lr-scale 必须非负")
    if args.epochs < 1:
        parser.error("epochs 必须至少为 1。")
    if args.s_epochs is not None and args.s_epochs < 1:
        parser.error("s-epochs 必须至少为 1。")
    if min(args.patience, args.u_delay, args.u_warmup, args.s_delay, args.s_warmup, args.r_queue_size) < 0:
        parser.error("patience、delay、warmup、r-queue-size 不能为负。")
    if args.s_ru_lr_scale < 0.0:
        parser.error("s-ru-lr-scale 不能为负。")
    if args.batch_size < 1 or args.num_workers < 0 or args.latent_dim < 1:
        parser.error("batch-size 和 latent-dim 必须为正整数。")
    return args


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_shared_arguments(parser)
    parser.add_argument("--output-dir", type=Path, help="本次运行输出目录")
    return resolve_args(parser.parse_args(), parser)


def main():
    from data import load_dataset_from_args

    args = parse_args()
    dataset = load_dataset_from_args(args)
    if getattr(dataset, "multilabel", False):
        raise ValueError(f"当前脚本为单标签多分类专用版本，不支持多标签数据集: {args.dataset}")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    model_config = build_model_config(dataset, args)
    model = StagedRUS(**model_config).to(device)
    loaders = dataset.make_dataloaders(
        args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = args.output_dir or Path("runs") / f"{args.dataset}_hier_v2_5-{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"{dataset.path}  views={dataset.modalities}  D/R/U/S={model.latent_dim}/{model.r_dim}/{model.u_dim}/{model.s_dim}"
        f"  r_mode={args.r_supcon_mode}  s_mode={args.s_backbone_mode}  tau_u/s={args.tau_u}/{args.tau_s}"
        f"  beta_u/s={args.beta_u}/{args.beta_s}  device={device}  output={output_dir}",
        flush=True,
    )

    metadata = {
        "model_config": model_config,
        "modalities": dataset.modalities,
        "class_values": dataset.class_values,
    }
    history = []
    info = train_end_to_end(
        model,
        loaders,
        device,
        args,
        history,
        include_u=True,
        include_synergy=True,
        tag="hier_rus",
    )
    print(f"[hier_rus] calibrated_gamma={info['gamma']:.4f}", flush=True)

    val = evaluate(model, loaders["val"], device, report_raw=True)
    test = evaluate(model, loaders["test"], device, report_raw=True)
    print_classification("hier_rus", "test", test)

    results = {"rus": {**info, "val": val, "test": test}}
    if args.eval_noise_stds:
        noisy_results = {}
        for idx, std in enumerate(args.eval_noise_stds):
            if std <= 0.0:
                continue
            noisy = evaluate(
                model,
                loaders["test"],
                device,
                report_raw=True,
                noise_std=std,
                corrupt_seed=args.seed + 1000 + idx,
            )
            noisy_results[f"std_{std:g}"] = noisy
            print_classification(f"hier_rus_noise_{std:g}", "test", noisy)
        results["rus"]["test_noisy"] = noisy_results

    torch.save(
        {**metadata, **info, "stage": "hier_rus", "model_state": model.state_dict()},
        output_dir / "hier_rus.pt",
    )
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    report = json.dumps({**metadata, "options": vars(args), **results}, indent=2, default=str)
    (output_dir / "metrics.json").write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
