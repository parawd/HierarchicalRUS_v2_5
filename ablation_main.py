"""四组单标签消融实验。Baseline、Enc+RU、Enc+S、Enc+RUS。"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

from model import (
    EncS,
    ModalBaseline,
    StagedRUS,
    TCPEncoder,
    branch_tcp_loss,
    classification_loss,
)
from train_staged import (
    _build_optimizer,
    _clone_state_cpu,
    _metric_key,
    add_shared_arguments,
    batches,
    build_model_config,
    corrupt_views,
    resolve_args,
    train_end_to_end,
)
from train_staged import evaluate as evaluate_rus


def seed_everything(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_encoder(
    model: ModalBaseline, loader, device, *, noise_std: float = 0.0, corrupt_seed: int | None = None
):
    model.eval()
    gen = None
    if noise_std > 0.0:
        gen = torch.Generator(device=device)
        gen.manual_seed(0 if corrupt_seed is None else corrupt_seed)

    ce_sum = 0.0
    correct_sum = 0.0
    for views, labels in batches(loader, device):
        if gen is not None:
            views, _ = corrupt_views(views, 1.0, noise_std, 0.0, generator=gen)
        out = model(views)
        log_probs = out["logits"]
        ce_sum += F.cross_entropy(log_probs, labels, reduction="sum").item()
        correct_sum += (log_probs.argmax(dim=1) == labels).sum().item()
    n = len(loader.dataset)
    return {"acc": correct_sum / n, "ce": ce_sum / n}


def train_encoder(model: ModalBaseline, loaders: dict, device, args, history, tag) -> dict:
    epochs = args.epochs
    patience = args.patience
    best_key, best_state, best_epoch = None, None, 0
    params = list(model.parameters())
    optimizer = _build_optimizer(params, args.lr, args.weight_decay)

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for views, labels in batches(loaders["train"], device):
            optimizer.zero_grad(set_to_none=True)
            if args.train_corrupt_prob > 0.0:
                views, _ = corrupt_views(
                    views,
                    args.train_corrupt_prob,
                    args.train_corrupt_noise,
                    args.train_corrupt_drop,
                )
            out = model(views)
            if isinstance(model, TCPEncoder):
                # Enc+S 前级沿用逐模态分类监督和 TCP 回归。
                modal_cls = torch.stack(
                    [
                        classification_loss(z, labels, label_smoothing=args.ru_label_smoothing)
                        for z in out["modal_logits"]
                    ]
                ).mean()
                loss = args.lambda_enc * modal_cls + args.lambda_tcp * branch_tcp_loss(
                    out["modal_tcp"], out["modal_branch_logits"], labels
                )
            else:
                # Baseline 的 logits 已经是 log(mean_m softmax(z_m))。
                # 只对融合预测计算一次 CE，梯度通过均值传回各模态。
                loss = args.lambda_enc * classification_loss(
                    out["logits"], labels, label_smoothing=args.ru_label_smoothing
                )
            if not loss.isfinite():
                raise FloatingPointError(f"{tag} 第 {epoch} 轮出现非有限损失。")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += loss.item() * len(labels)

        train_loss = loss_sum / len(loaders["train"].dataset)
        val = evaluate_encoder(model, loaders["val"], device)
        score, loss_val = val["acc"], val["ce"]
        key = _metric_key(score, loss_val, args.select_metric)
        history.append(dict(stage=tag, epoch=epoch, train_loss=train_loss, val=val))
        if best_key is None or key > best_key:
            best_key, best_epoch = key, epoch
            best_state = _clone_state_cpu(model)
        print(
            f"{tag} {epoch:>3}/{epochs}  loss={train_loss:.6f}  val_acc={score:.6f}  val_ce={loss_val:.6f}",
            flush=True,
        )
        if patience and epoch - best_epoch >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    selected = best_epoch or epoch
    print(f"[{tag}] epochs_run={epoch}  selected_epoch={selected}", flush=True)
    return {"epochs_run": epoch, "selected_epoch": selected, "best_epoch": best_epoch or None}


def eval_all_conditions(eval_fn, loader, device, seed: int, eval_noise_stds, **kwargs) -> dict:
    res = {"clean": eval_fn(loader, device, **kwargs)}
    for idx, std in enumerate(eval_noise_stds):
        if std > 0.0:
            res[f"std_{std:g}"] = eval_fn(
                loader, device, noise_std=std, corrupt_seed=seed + 1000 + idx, **kwargs
            )
    return res


def run_one_seed(seed: int, args, device) -> dict:
    from data import load_dataset_from_args

    args.seed = seed
    dataset = load_dataset_from_args(args)
    if getattr(dataset, "multilabel", False):
        raise ValueError(f"当前脚本为单标签多分类专用版本，不支持多标签数据集: {args.dataset}")

    model_config = build_model_config(dataset, args)
    r_dim = model_config["r_dim"] or max(args.latent_dim, dataset.num_classes)
    u_dim = model_config["u_dim"] or max(args.latent_dim // 2, dataset.num_classes, 32)
    s_dim = model_config["s_dim"] or max(args.latent_dim // 2, 32)

    print(
        f"\n================ seed={seed}  dataset={args.dataset}"
        f"  mode=Hier-v2.5(R:{args.r_supcon_mode},S:{args.s_backbone_mode})"
        f"  views={dataset.modalities}  D/R/U/S={args.latent_dim}/{r_dim}/{u_dim}/{s_dim}  device={device} ================",
        flush=True,
    )

    history = []

    def fresh_loaders():
        seed_everything(seed)
        return dataset.make_dataloaders(args.batch_size, seed=seed, num_workers=args.num_workers)

    def test_encoder(model, loaders):
        return eval_all_conditions(
            lambda ld, dev, **kw: evaluate_encoder(model, ld, dev, **kw),
            loaders["test"],
            device,
            seed,
            args.eval_noise_stds,
        )

    encoder_config = dict(
        input_dims=dataset.input_dims,
        num_classes=dataset.num_classes,
        hidden_dims=tuple(args.hidden_dims),
        latent_dim=args.latent_dim,
        dropout=args.enc_dropout,
    )
    # 1. Baseline 仅使用融合交叉熵更新所有模态的分类头和编码器。
    loaders_1 = fresh_loaders()
    base_model = ModalBaseline(**encoder_config).to(device)
    base_info = train_encoder(base_model, loaders_1, device, args, history, "baseline")
    base_eval = test_encoder(base_model, loaders_1)
    del base_model, loaders_1

    # 2. Enc+RU 内部依次训练 R、U，保留两个阶段的诊断。
    loaders_2 = fresh_loaders()
    r_model = StagedRUS(**model_config).to(device)
    r_info = train_end_to_end(
        r_model,
        loaders_2,
        device,
        args,
        history,
        include_u=False,
        include_synergy=False,
        tag="enc_ru",
    )
    r_raw_eval = eval_all_conditions(
        lambda ld, dev, **kw: evaluate_rus(r_model, ld, dev, include_u=False, include_synergy=False, **kw),
        loaders_2["test"],
        device,
        seed,
        args.eval_noise_stds,
    )
    r_eval = {cond: {"acc": m["acc_r"], "ce": m["ce_r"]} for cond, m in r_raw_eval.items()}

    ru_model = r_model
    ru_info = train_end_to_end(
        ru_model,
        loaders_2,
        device,
        args,
        history,
        include_u=True,
        include_synergy=False,
        tag="enc_ru",
        start_stage="u",
        previous=r_info,
    )
    ru_raw_eval = eval_all_conditions(
        lambda ld, dev, **kw: evaluate_rus(ru_model, ld, dev, include_u=True, include_synergy=False, **kw),
        loaders_2["test"],
        device,
        seed,
        args.eval_noise_stds,
    )
    ru_eval = {cond: {"acc": m["acc_ru"], "ce": m["ce_ru"]} for cond, m in ru_raw_eval.items()}
    r_inside_ru = {cond: {"acc": m["acc_r"], "ce": m["ce_r"]} for cond, m in ru_raw_eval.items()}
    u_2x2 = {
        cond: {
            "a_r_rtcp": {"acc": m["acc_r"], "ce": m["ce_r"]},
            "b_ru_rtcp": {"acc": m["acc_ru_rtcp"], "ce": m["ce_ru_rtcp"]},
            "c_r_rutcp": {"acc": m["acc_r_rutcp"], "ce": m["ce_r_rutcp"]},
            "d_ru_raw": {"acc": m["acc_ru_raw"], "ce": m["ce_ru_raw"]},
        }
        for cond, m in ru_raw_eval.items()
    }

    del loaders_2
    # 3. Enc+S 独立训练分类和 TCP 头，随后固定该编码器，只优化 S。
    enc_loaders = fresh_loaders()
    enc = TCPEncoder(**encoder_config).to(device)
    enc_info = train_encoder(enc, enc_loaders, device, args, history, "enc_s[Enc]")
    enc_eval = test_encoder(enc, enc_loaders)
    s_keys = (
        "s_dim",
        "attention_heads",
        "synergy_arch",
        "use_s_vib",
        "gate_mode",
        "gate_hidden_dim",
        "gate_init_bias",
        "tau_s",
        "s_dropout",
    )
    es_model = EncS(enc, **{k: model_config[k] for k in s_keys}).to(device)
    # 两组 S 使用相同初值，复制后独立训练。只复制 S 参数和 gamma 缓冲区。
    init = es_model.state_dict()
    source = ru_model.state_dict()
    for name in init:
        if not name.startswith("backbone."):
            init[name] = source[name]
    es_model.load_state_dict(init)
    del init, source, enc_loaders
    loaders_3 = fresh_loaders()
    es_info = train_end_to_end(es_model, loaders_3, device, args, history, tag="enc_s")
    es_info["encoder_stage"] = enc_info
    es_info["epochs_run"] += enc_info["epochs_run"]
    es_raw_eval = eval_all_conditions(
        lambda ld, dev, model=es_model, **kw: evaluate_rus(model, ld, dev, report_raw=True, **kw),
        loaders_3["test"],
        device,
        seed,
        args.eval_noise_stds,
    )
    es_eval = {cond: {"acc": m["acc_es"], "ce": m["ce_es"]} for cond, m in es_raw_eval.items()}
    del es_model, enc, loaders_3

    # 4. Enc+RUS 复用第 2 组已经选定并校准的 RU，直接进入 S 阶段。
    rus_model = ru_model
    loaders_4 = fresh_loaders()
    rus_info = train_end_to_end(
        rus_model,
        loaders_4,
        device,
        args,
        history,
        tag="enc_rus",
        start_stage="s",
        previous=ru_info,
    )
    rus_raw_eval = eval_all_conditions(
        lambda ld, dev, **kw: evaluate_rus(
            rus_model, ld, dev, include_u=True, include_synergy=True, report_raw=True, **kw
        ),
        loaders_4["test"],
        device,
        seed,
        args.eval_noise_stds,
    )
    rus_eval = {cond: {"acc": m["acc_rus"], "ce": m["ce_rus"]} for cond, m in rus_raw_eval.items()}
    r_inside_rus = {cond: {"acc": m["acc_r"], "ce": m["ce_r"]} for cond, m in rus_raw_eval.items()}
    ru_inside_rus = {cond: {"acc": m["acc_ru"], "ce": m["ce_ru"]} for cond, m in rus_raw_eval.items()}
    gate_diag = {
        cond: {
            "gate_mean": m["gate_mean"],
            "gate_std": m["gate_std"],
            "gate_ru_right": m.get("gate_ru_right"),
            "gate_ru_wrong": m.get("gate_ru_wrong"),
            "fixed": m.get("fixed"),
            "broken": m.get("broken"),
            "s_kl": m["s_kl"],
            "net_fixed": m["net_fixed"],
            **{k: v for k, v in m.items() if k.startswith("raw_")},
        }
        for cond, m in rus_raw_eval.items()
    }

    raw_eval = {cond: {"acc": m["acc_raw_rus"], "ce": m["ce_raw_rus"]} for cond, m in rus_raw_eval.items()}

    def consistent(a, b):
        return a["acc"] == b["acc"] and abs(a["ce"] - b["ce"]) < 1e-6

    for cond, reference in r_eval.items():
        es_base = {"acc": es_raw_eval[cond]["acc_enc"], "ce": es_raw_eval[cond]["ce_enc"]}
        if not consistent(es_base, enc_eval[cond]):
            raise RuntimeError(f"{cond} Enc+S 的冻结编码器评估不一致")
        if args.u_backbone_mode == "freeze" and not consistent(r_inside_ru[cond], reference):
            raise RuntimeError(f"{cond} 冻结 R 后评估不一致，请核查测试批次顺序")
        if args.s_backbone_mode == "freeze" and (
            not consistent(ru_inside_rus[cond], ru_eval[cond])
            or not consistent(r_inside_rus[cond], r_inside_ru[cond])
        ):
            raise RuntimeError(f"{cond} 冻结 RU 后评估不一致，请核查测试批次顺序")
    return {
        "history": history,
        "raw_rus": raw_eval,
        "enc_s_details": es_raw_eval,
        "r_reference": r_eval,
        "diagnostics": {
            cond: {
                "delta_ru": rus_eval[cond]["acc"] - es_eval[cond]["acc"],
                "delta_s": rus_eval[cond]["acc"] - ru_eval[cond]["acc"],
                "enc_drift": es_raw_eval[cond]["acc_enc"] - enc_eval[cond]["acc"],
                "r_drift": r_inside_ru[cond]["acc"] - r_eval[cond]["acc"],
                "u_direct": ru_eval[cond]["acc"] - r_inside_ru[cond]["acc"],
                "ru_drift": ru_inside_rus[cond]["acc"] - ru_eval[cond]["acc"],
            }
            for cond in r_eval
        },
        "seed": seed,
        "modalities": list(dataset.modalities),
        "dims": {"D": args.latent_dim, "R": r_dim, "U": u_dim, "S": s_dim},
        "train_info": {
            "baseline": base_info,
            "enc_ru": ru_info,
            "enc_s": es_info,
            "enc_rus": rus_info,
        },
        "baseline": base_eval,
        "enc_ru": ru_eval,
        "enc_s": es_eval,
        "enc_rus": rus_eval,
        "r_inside_ru": r_inside_ru,
        "u_2x2": u_2x2,
        "r_inside_rus": r_inside_rus,
        "ru_inside_rus": ru_inside_rus,
        "gate_diag": gate_diag,
    }


def fmt_stat(values, *, is_pct: bool = True, signed: bool = False) -> str:
    mean = statistics.mean(values)
    scale = 100.0 if is_pct else 1.0
    sign = "+" if signed else ""
    unit = (" pp" if signed else "%") if is_pct else ""
    if len(values) == 1:
        return f"{mean * scale:{sign}.2f}{unit}" if is_pct else f"{mean:{sign}.4f}"
    std = statistics.stdev(values)
    if is_pct:
        return f"{mean * scale:{sign}.2f}±{std * scale:.2f}{unit}"
    return f"{mean:{sign}.4f}±{std:.4f}"


def build_summary_text(dataset_name: str, seeds: list[int], runs: list[dict], args) -> str:
    conditions = list(runs[0]["baseline"].keys())
    dims = runs[0]["dims"]
    lines = [
        (
            f"Dataset: {dataset_name} | Views: {runs[0]['modalities']} | Seeds: {seeds}"
            f" | Mode: Hier-v2.5 (Baseline=FusedCE, R-SupCon={args.r_supcon_mode}, S-Backbone={args.s_backbone_mode})"
        ),
        (
            f"Config: D/R/U/S={dims['D']}/{dims['R']}/{dims['U']}/{dims['S']}, hidden={tuple(args.hidden_dims)}, "
            f"epochs={args.epochs}, r_con={args.lambda_r_con}(q={args.r_queue_size}), "
            f"tau_u/s={args.tau_u}/{args.tau_s}, beta_u/s={args.beta_u}/{args.beta_s}, "
            f"u_mode={args.u_backbone_mode}, u_warm={args.u_warmup}, max_gamma={args.max_gamma}, ce_tol={args.gamma_ce_tol}, s_warm={args.s_warmup}, "
            f"s_mode={args.s_backbone_mode}(ru_lr={args.s_ru_lr_scale}), "
            f"g_scale(u/s)={args.u_enc_grad_scale}/{args.s_enc_grad_scale}, s_aux={args.s_aux_weight}, "
            f"l_gate={args.lambda_gate}, bs={args.batch_size}"
        ),
        "=" * 124,
    ]

    groups = (
        ("1. Baseline", "baseline"),
        ("2. Enc+RU", "enc_ru"),
        ("3. Enc+S", "enc_s"),
        ("4. Enc+RUS", "enc_rus"),
    )
    lines.append("ΔAcc = Acc - Baseline Acc (pp)    ΔCE = Baseline CE - CE    Positive = better")
    for cond in conditions:
        header = f"{'Variant':<14} | {'Acc':>16} | {'CE':>16} | {'ΔAcc':>17} | {'ΔCE':>16}"
        lines.extend(["", f"[Test Condition: {cond}]", header, "-" * len(header)])
        for name, key in groups:
            acc = fmt_stat([r[key][cond]["acc"] for r in runs])
            ce = fmt_stat([r[key][cond]["ce"] for r in runs], is_pct=False)
            da = dc = "—"
            if key != "baseline":
                da = fmt_stat([r[key][cond]["acc"] - r["baseline"][cond]["acc"] for r in runs], signed=True)
                dc = fmt_stat(
                    [r["baseline"][cond]["ce"] - r[key][cond]["ce"] for r in runs], is_pct=False, signed=True
                )
            lines.append(f"{name:<14} | {acc:>16} | {ce:>16} | {da:>17} | {dc:>16}")
        ru = fmt_stat([r["diagnostics"][cond]["delta_ru"] for r in runs], signed=True)
        sy = fmt_stat([r["diagnostics"][cond]["delta_s"] for r in runs], signed=True)
        lines.append(f"ΔRU (4-3) = {ru}    ΔS (4-2) = {sy}")

    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_shared_arguments(parser)
    ablation = parser.add_argument_group("消融设置")
    ablation.add_argument("--seeds", type=int, nargs="+", default=[42])
    ablation.add_argument("--output-dir", type=Path)
    return resolve_args(parser.parse_args(), parser)


def main():
    args = parse_args()
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = args.output_dir or Path("runs") / f"ablation_hier_v2_5_{args.dataset}-{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = [run_one_seed(seed, args, device) for seed in args.seeds]
    summary = build_summary_text(args.dataset, args.seeds, runs, args)

    (output_dir / "ablation_summary.txt").write_text(summary, encoding="utf-8")
    (output_dir / "ablation_results.json").write_text(
        json.dumps(
            {"version": "2.5", "baseline_loss": "fused_probability_ce", "options": vars(args), "runs": runs},
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n" + summary, flush=True)
    print(f"结果已保存至: {output_dir / 'ablation_summary.txt'}", flush=True)


if __name__ == "__main__":
    main()
