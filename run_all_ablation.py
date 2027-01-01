"""批量运行四组消融实验并合并汇总表。"""

import argparse
import subprocess
import sys
from pathlib import Path

from data import dataset_name

_WIN_DATA_ROOT = Path(r"D:\Code\MyCode\tcp_rus_fixed\datasets")
_LOCAL_DATA_ROOT = Path(__file__).resolve().parent / "datasets"
DATA_ROOT = str(_WIN_DATA_ROOT if _WIN_DATA_ROOT.exists() else _LOCAL_DATA_ROOT)

# 15 个单标签多模态/多视角数据集（全部统一使用 --select-metric acc --gamma-metric acc，消除逐集指标特调）
DATASET_CONFIGS = {
    # ---------- 1. 跨模态情感 / 传感器 / 生物文本 ----------
    "mosi": [
        "--trust-pickle",
        "--batch-size",
        "64",
        "--hidden-dims",
        "256",
        "--latent-dim",
        "128",
        "--epochs",
        "40",
        "--patience",
        "8",
        "--weight-decay",
        "1e-3",
        "--enc-dropout",
        "0.2",
        "--ru-dropout",
        "0.2",
        "--s-dropout",
        "0.2",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    "mosei": [
        "--trust-pickle",
        "--batch-size",
        "256",
        "--hidden-dims",
        "512",
        "256",
        "--latent-dim",
        "256",
        "--epochs",
        "35",
        "--patience",
        "8",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    "har": [
        "--batch-size",
        "128",
        "--hidden-dims",
        "512",
        "256",
        "--latent-dim",
        "256",
        "--epochs",
        "35",
        "--patience",
        "8",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    "prokaryotic": [
        "--batch-size",
        "32",
        "--hidden-dims",
        "256",
        "--latent-dim",
        "128",
        "--epochs",
        "50",
        "--patience",
        "10",
        "--weight-decay",
        "1e-3",
        "--enc-dropout",
        "0.2",
        "--ru-dropout",
        "0.2",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    # ---------- 2. 图文多模态 ----------
    "esp-game": [
        "--batch-size",
        "256",
        "--hidden-dims",
        "512",
        "256",
        "--latent-dim",
        "256",
        "--epochs",
        "35",
        "--patience",
        "8",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    "nus-wide": [
        "--batch-size",
        "256",
        "--hidden-dims",
        "512",
        "256",
        "--latent-dim",
        "256",
        "--epochs",
        "35",
        "--patience",
        "8",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    "cub": [
        "--batch-size",
        "32",
        "--hidden-dims",
        "256",
        "--latent-dim",
        "128",
        "--epochs",
        "50",
        "--patience",
        "10",
        "--weight-decay",
        "1e-3",
        "--enc-dropout",
        "0.2",
        "--ru-dropout",
        "0.2",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    # ---------- 3. 中小型多视角视觉 ----------
    "mfeat": [
        "--batch-size",
        "128",
        "--hidden-dims",
        "256",
        "--latent-dim",
        "128",
        "--epochs",
        "40",
        "--patience",
        "8",
        "--weight-decay",
        "1e-3",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    "coil20": [
        "--batch-size",
        "64",
        "--hidden-dims",
        "256",
        "--latent-dim",
        "128",
        "--epochs",
        "40",
        "--patience",
        "8",
        "--weight-decay",
        "1e-3",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    "pie": [
        "--batch-size",
        "32",
        "--hidden-dims",
        "256",
        "--latent-dim",
        "128",
        "--epochs",
        "50",
        "--patience",
        "10",
        "--weight-decay",
        "1e-3",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    "scene15": [
        "--batch-size",
        "128",
        "--hidden-dims",
        "512",
        "256",
        "--latent-dim",
        "256",
        "--epochs",
        "40",
        "--patience",
        "8",
        "--weight-decay",
        "1e-3",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    # ---------- 4. 大规模高维多视角视觉 ----------
    "animal": [
        "--batch-size",
        "256",
        "--hidden-dims",
        "1024",
        "512",
        "--latent-dim",
        "512",
        "--epochs",
        "35",
        "--patience",
        "8",
        "--weight-decay",
        "1e-3",
        "--enc-dropout",
        "0.1",
        "--ru-dropout",
        "0.1",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    "caltech101": [
        "--batch-size",
        "256",
        "--hidden-dims",
        "1024",
        "512",
        "--latent-dim",
        "512",
        "--epochs",
        "35",
        "--patience",
        "8",
        "--weight-decay",
        "1e-3",
        "--enc-dropout",
        "0.1",
        "--ru-dropout",
        "0.1",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
    "caltech256": [
        "--batch-size",
        "256",
        "--hidden-dims",
        "1024",
        "512",
        "--latent-dim",
        "512",
        "--epochs",
        "35",
        "--patience",
        "8",
        "--weight-decay",
        "1e-3",
        "--enc-dropout",
        "0.1",
        "--ru-dropout",
        "0.1",
        "--synergy-arch",
        "hybrid",
        "--gate-mode",
        "sample",
        "--select-metric",
        "acc",
        "--gamma-metric",
        "acc",
    ],
}

# HMDB 使用与其他多视图视觉特征相同的初始配置，维度和类别数由数据读取器推断。
DATASET_CONFIGS["hmdb"] = DATASET_CONFIGS["caltech101"].copy()

DATASET_CONFIGS["cifar10"] = DATASET_CONFIGS["har"].copy()
DATASET_CONFIGS["100leaves"] = DATASET_CONFIGS["mfeat"].copy()
DATASET_CONFIGS["aloi100"] = DATASET_CONFIGS["caltech101"].copy()
DATASET_CONFIGS["outdoorscene"] = DATASET_CONFIGS["scene15"].copy()
DEFAULT_DATASETS = tuple(DATASET_CONFIGS)
DATASET_CONFIGS["landuse21"] = DATASET_CONFIGS["scene15"].copy()

COMMON_ARGS = [
    "--lambda-r-con",
    "0.1",
    "--lambda-u-inc",
    "1.0",
    "--lambda-tcp",
    "1.0",
    "--lambda-cls",
    "1.0",
    "--lambda-gate",
    "0.3",
    "--s-hard-weight",
    "2.0",
    "--beta-s",
    "0.001",
    "--u-warmup",
    "2",
    "--u-enc-grad-scale",
    "0.05",
    "--s-warmup",
    "3",
    "--s-enc-grad-scale",
    "0.2",
    "--s-aux-weight",
    "0.5",
    "--s-aux-drop",
    "0.5",
    "--s-aux-noise",
    "0.3",
    "--tau-u",
    "1.5",
    "--tau-s",
    "2.5",
    "--use-s-vib",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        type=dataset_name,
        default=DEFAULT_DATASETS,
        choices=list(DATASET_CONFIGS.keys()),
        help="要运行的单标签数据集列表，默认运行 19 个，LandUse_21 可另选",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--data-root", default=DATA_ROOT)
    parser.add_argument("--hmdb-view-keys", nargs="+", help="HMDB 的一个 cell 字段或多个特征矩阵字段")
    parser.add_argument("--hmdb-label-key", help="HMDB 自定义标签字段")
    parser.add_argument("--hmdb-sample-axis", choices=("rows", "cols", "auto"), default="auto")
    parser.add_argument("--out-root", type=Path, default=Path("runs/ablation_hier_v2_5_all19_s42"))
    parser.add_argument("--r-supcon-mode", choices=("A", "B", "C"), default="B")
    parser.add_argument("--r-queue-size", type=int, default=1024)
    parser.add_argument("--max-gamma", type=float, default=1.0)
    parser.add_argument("--gamma-ce-tol", type=float, default=0.0)
    parser.add_argument("--u-backbone-mode", choices=("freeze", "scaled"), default="freeze")
    parser.add_argument("--u-r-lr-scale", type=float, default=0.2)
    parser.add_argument("--u-epochs", type=int)
    parser.add_argument("--u-patience", type=int)
    parser.add_argument("--s-epochs", type=int)
    parser.add_argument("--beta-u", type=float, default=0.01)
    parser.add_argument("--isolate-u", action="store_true", default=False)
    parser.add_argument(
        "--s-backbone-mode",
        choices=("freeze", "nograd", "scaled"),
        default="freeze",
        help="Phase 3 主干训练策略：freeze=冻结最佳 RU(默认, 方案A), nograd=微调 RU 无 S->E_m(方案B), scaled=微调 RU 含 S->E_m(方案C)",
    )
    parser.add_argument(
        "--s-ru-lr-scale",
        type=float,
        default=None,
        help="覆盖 nograd/scaled 模式下 Phase 3 的 RU 学习率比例（默认 0.2）",
    )
    parser.add_argument(
        "--s-enc-grad-scale",
        type=float,
        default=None,
        help="覆盖 scaled 模式下 S->E_m 梯度基准比例（默认 0.2，模型内自动除以 max(1, M-1)）",
    )
    parser.add_argument(
        "--s-aux-weight",
        type=float,
        default=None,
        help="覆盖默认的无梯度单视角遮挡重归一化辅助流权重（默认 0.5）",
    )
    parser.add_argument("--no-gamma-calibration", action="store_true")
    parser.add_argument("--no-u-calibration", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--lambda-u-dec", type=float, default=0.0, help=argparse.SUPPRESS)
    args = parser.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    ablation_script = str(Path(__file__).resolve().parent / "ablation_main.py")
    merged_blocks = []
    failed = []

    for idx, ds in enumerate(args.datasets, 1):
        ds_dir = args.out_root / ds
        summary_file = ds_dir / "ablation_summary.txt"

        if args.skip_existing and summary_file.exists():
            if "Hier-v2.5" not in summary_file.read_text(encoding="utf-8").split("\n", 1)[0]:
                raise ValueError(f"{summary_file} 与四组消融格式不兼容，请更换输出目录。")
            print(f"\n[{idx}/{len(args.datasets)}][SKIP] {ds} 已有结果，直接读取: {summary_file}", flush=True)
            merged_blocks.append(summary_file.read_text(encoding="utf-8").strip())
            continue

        cmd = [
            sys.executable,
            ablation_script,
            "--dataset",
            ds,
            "--data-root",
            str(args.data_root),
            *COMMON_ARGS,
            "--r-supcon-mode",
            args.r_supcon_mode,
            "--r-queue-size",
            str(args.r_queue_size),
            "--beta-u",
            str(args.beta_u),
            "--max-gamma",
            str(args.max_gamma),
            "--gamma-ce-tol",
            str(args.gamma_ce_tol),
            "--u-backbone-mode",
            args.u_backbone_mode,
            "--u-r-lr-scale",
            str(args.u_r_lr_scale),
            "--s-backbone-mode",
            args.s_backbone_mode,
            *DATASET_CONFIGS[ds],
            "--seeds",
            *[str(s) for s in args.seeds],
            "--output-dir",
            str(ds_dir),
        ]
        if ds == "hmdb":
            if args.hmdb_view_keys:
                cmd.extend(["--hmdb-view-keys", *args.hmdb_view_keys])
            if args.hmdb_label_key:
                cmd.extend(["--label-key", args.hmdb_label_key])
            if args.hmdb_sample_axis != "auto":
                cmd.extend(["--mat-sample-axis", args.hmdb_sample_axis])
        for name in ("u_epochs", "u_patience", "s_epochs"):
            value = getattr(args, name)
            if value is not None:
                cmd.extend(["--" + name.replace("_", "-"), str(value)])
        if args.isolate_u:
            cmd.append("--isolate-u")
        if args.s_ru_lr_scale is not None:
            cmd.extend(["--s-ru-lr-scale", str(args.s_ru_lr_scale)])
        if args.s_enc_grad_scale is not None:
            cmd.extend(["--s-enc-grad-scale", str(args.s_enc_grad_scale)])
        if args.s_aux_weight is not None:
            cmd.extend(["--s-aux-weight", str(args.s_aux_weight)])
        if args.no_gamma_calibration:
            cmd.append("--no-gamma-calibration")
        if args.no_u_calibration:
            cmd.append("--no-u-calibration")

        print(f"\n>>> [{idx}/{len(args.datasets)}] Running [{ds}]: {' '.join(cmd)}\n", flush=True)
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            print(f"[ERROR] {ds} 运行失败 (returncode={proc.returncode})", flush=True)
            failed.append(ds)
            continue

        if summary_file.exists():
            merged_blocks.append(summary_file.read_text(encoding="utf-8").strip())

    merged_path = args.out_root / "all_datasets_summary.txt"
    merged_text = ("\n\n" + "#" * 124 + "\n\n").join(merged_blocks) + "\n"
    merged_path.write_text(merged_text, encoding="utf-8")

    print("\n" + "=" * 124)
    print(f"批量运行完成（成功 {len(merged_blocks)}/{len(args.datasets)}）。总表已保存至: {merged_path}")
    if failed:
        print(f"以下数据集运行失败: {failed}")
    print("=" * 124)
    print(merged_text)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
