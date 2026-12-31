"""对照 A/B/C/D 校准设置。默认在五个数据集运行，传 --all-datasets 切换到完整清单。"""

import argparse
import subprocess
import sys
from pathlib import Path

from data import dataset_name
from run_all_ablation import DATASET_CONFIGS

VARIANTS = {"A": (2, -1), "B": (1, -1), "C": (2, 0), "D": (1, 0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--out-root", type=Path, default=Path("runs/v25_comparison"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--all-datasets", action="store_true")
    selection.add_argument("--datasets", nargs="+", type=dataset_name, choices=list(DATASET_CONFIGS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    datasets = list(DATASET_CONFIGS) if args.all_datasets else args.datasets or ["animal", "mosei", "mosi", "nus-wide", "har"]
    script = Path(__file__).resolve().with_name("run_all_ablation.py")
    for v in args.variants:
        gamma, tol = VARIANTS[v]
        cmd = [
            sys.executable,
            str(script),
            "--datasets",
            *datasets,
            "--seeds",
            *map(str, args.seeds),
            "--max-gamma",
            str(gamma),
            "--gamma-ce-tol",
            str(tol),
            "--out-root",
            str(args.out_root / v),
        ]
        if args.data_root:
            cmd.extend(["--data-root", str(args.data_root)])
        print(f"[{v}] {subprocess.list2cmdline(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
