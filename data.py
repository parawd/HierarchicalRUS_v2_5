"""读取预提取特征数据集，供训练脚本和模型使用。

load_dataset() 返回训练、验证、测试集及模型所需的特征维度和类别数。
每个样本为 ((x1, x2, ...), y)，不同视图按同一行号对应同一个样本。
"""

from __future__ import annotations

import argparse
import io
import pickle
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


_EXTRA_MAT = {
    "100leaves": ("100Leaves.mat", "100leaves.mat", "100LeavesPlant.mat"),
    "aloi100": ("ALOI100.mat", "aloi100.mat", "Aloi100.mat"),
    "outdoorscene": ("OutdoorScene.mat", "outdoorscene.mat", "Outdoor_Scene.mat"),
    "landuse21": ("LandUse_21.mat", "LandUse21.mat", "landuse_21.mat", "landuse21.mat"),
}
_CIFAR_TRAIN = tuple(f"data_batch_{i}.mat" for i in range(1, 6))
_CIFAR_TEST = "test_batch.mat"
_FILENAMES = {
    **_EXTRA_MAT,
    "cifar10": ("cifar-10-matlab.tar.gz",),
    "hmdb": ("HMDB.mat", "hmdb.mat", "HMDB51.mat", "hmdb51.mat"),
    "animal": ("Animal.mat", "animal.mat"),
    "caltech101": ("Caltech101.mat", "caltech101.mat"),
    "caltech256": (
        "Caltech256_fea.mat", "caltech256_fea.mat", "Caltech256.mat", "caltech256.mat",
        "Caltech256.npz", "caltech256.npz", "Caltech256-images-features.npz",
    ),
    "scene15": ("Scene15.mat", "scene15.mat", "Scene-15.mat", "15Scene.mat", "scene15_mtv.mat"),
    "cub": ("CUB.mat", "cub.mat", "cub_googlenet_doc2vec_c10.mat"),
    "pie": ("PIE.mat", "pie.mat"),
    "coil20": ("COIL20.mat", "coil20.mat"),
    "esp-game": ("ESP-Game.mat", "esp_game.mat", "espgame.mat"),
    "mirflickr": ("MIRFlickr.mat", "mirflickr.mat"),
    "nus-wide": ("NUS-WIDE.mat", "NUS_WIDE.mat", "nuswide.mat"),
    "prokaryotic": ("Prokaryotic.mat", "prokaryotic.mat"),
    "event8": ("Event8.mat", "event8.mat", "Event8.npz", "event8.npz"),
    "nus22": ("NUS22.mat", "nus22.mat", "NUS22.npz", "nus22.npz"),
    "wvu": ("WVU.mat", "wvu.mat", "WVU.npz", "wvu.npz"),
    "mosi": ("aligned_50_pooled.pkl", "mosi_aligned_50.pkl", "aligned_50.pkl", "mosi.pkl"),
    "mosei": ("mosei.pkl", "MOSEI.pkl"),
}
DATASETS = (*_FILENAMES, "har", "mfeat")
_DATASET_ALIASES = {
    "cifar-10": "cifar10", "cifar-10-matlab": "cifar10", "cifar-10-matlab.tar.gz": "cifar10",
    "100-leaves": "100leaves", "aloi-100": "aloi100", "outdoor-scene": "outdoorscene",
    "landuse-21": "landuse21",
    "hmdb51": "hmdb", "hmdb-51": "hmdb",
    "caltech-256": "caltech256", "espgame": "esp-game",
    "nuswide": "nus-wide", "mir-flickr": "mirflickr",
}
_MFEAT_WIDTHS = {"fac": 216, "fou": 76, "kar": 64, "mor": 6, "pix": 240, "zer": 47}
_NUMBERED_VIEW = r"(x|view|fea|feature|data)_?\d+"
_MAT_LABELS = ("gt", "y", "gnd", "labels", "label", "truth", "truelabel")
_SENTIMENT_VIEWS = {
    "text": ("text", "language", "linguistic"),
    "vision": ("vision", "visual", "video"),
    "audio": ("audio", "acoustic", "acoustics"),
}
_SPLITS = {
    "train": ("train", "training"),
    "val": ("val", "valid", "validation", "dev"),
    "test": ("test",),
}


@dataclass
class DataSplit:
    """各视图为 float32 [N,D]，标签为 int64 [N] 或 float32 [N,L]。"""

    views: tuple[np.ndarray, ...]
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[tuple[np.ndarray, ...], np.int64 | np.ndarray]:
        return tuple(view[index] for view in self.views), self.labels[index]

    def subset(self, indices: np.ndarray) -> DataSplit:
        return DataSplit(tuple(view[indices] for view in self.views), self.labels[indices])


@dataclass
class DatasetBundle:
    train: DataSplit
    val: DataSplit
    test: DataSplit
    modalities: tuple[str, ...]
    class_values: tuple[int, ...]
    path: Path

    @property
    def multilabel(self) -> bool:
        return self.train.labels.ndim == 2

    @property
    def input_dims(self) -> tuple[int, ...]:
        return tuple(view.shape[1] for view in self.train.views)

    @property
    def num_classes(self) -> int:
        return len(self.class_values)

    def make_dataloaders(
        self, batch_size: int = 64, *, seed: int = 42, num_workers: int = 0
    ):
        """返回 train/val/test DataLoader。批次格式为 (views, labels)。"""
        import torch
        from torch.utils.data import DataLoader

        loaders = {}
        for name, split in (("train", self.train), ("val", self.val), ("test", self.test)):
            training = name == "train"
            loaders[name] = DataLoader(
                split,
                batch_size=batch_size,
                shuffle=training,
                generator=torch.Generator().manual_seed(seed),
                num_workers=num_workers,
            )
        return loaders


def _resolve_path(name: str, path: str | Path | None, data_root: str | Path) -> Path:
    root = Path(data_root if path is None else path).expanduser()
    if name == "cifar10":
        if root.is_file():
            return root
        for folder in (root, root / "cifar10", root / "cifar-10-matlab", root / "cifar-10-batches-mat"):
            archive = folder / _FILENAMES[name][0]
            if archive.is_file():
                return archive
            if (folder / _CIFAR_TRAIN[0]).is_file():
                return folder
        raise FileNotFoundError(f"在 {root} 中找不到 cifar-10-matlab.tar.gz 或 MATLAB 批次目录。")
    if name == "har":
        candidates = (root, root / "HAR", root / "UCI HAR Dataset")
        for folder in (*candidates, root / "HAR" / "UCI HAR Dataset"):
            if (folder / "features.txt").is_file() and (folder / "train").is_dir():
                return folder
        raise FileNotFoundError(f"在 {root} 中找不到 HAR 目录（需要 features.txt 和 train/）。")
    if name == "mfeat" and (path is None or root.is_dir()):
        for folder in (root, root / "mfeat", root / "mfeat" / "mfeat"):
            if ((folder / "mfeat.tar").is_file()
                    or any((folder / f"mfeat-{view}").is_file() for view in _MFEAT_WIDTHS)):
                return folder
        raise FileNotFoundError(f"在 {root} 中找不到 mfeat 特征文件或 mfeat.tar。")

    if path is not None:
        if name == "caltech256" and (root.is_dir() or root.suffix.lower() in (".zip", ".tar")):
            raise ValueError("请先用 prepare_caltech256.py 将 Caltech256 原图转换为 NPZ 特征。")
        if not root.is_file():
            raise FileNotFoundError(f"数据文件不存在：{root}")
        return root

    folders = {
        "animal": ("animal", "Animal"),
        "caltech101": ("caltech101", "Caltech101"),
        "caltech256": ("caltech256", "Caltech256"),
        "scene15": ("scene15", "Scene15", "Scene-15"),
        "cub": ("cub", "CUB", "Cub"),
        "pie": ("pie", "PIE", "Pie"),
        "mosi": ("mosi", "MOSI", "mosi_aligned_50"),
        "mosei": ("mosei", "MOSEI"),
    }
    filenames = _FILENAMES[name]
    if name == "hmdb":
        for filename in filenames:
            if (root / filename).is_file():
                return root / filename
    candidates = folders.get(name, (name, *(Path(filename).stem for filename in filenames)))
    for filename in filenames:
        for folder in (*candidates, ""):
            candidate = root / folder / filename
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(f"在 {root} 中找不到 {name}，请用 path 指定数据文件。")


def _field(data: dict, names: Sequence[str], context: str) -> str:
    for name in names:
        if name in data:
            return name
    raise ValueError(f"{context} 需要字段 {tuple(names)}，文件内找到 {tuple(data)}。")


def _numeric_array(value, context: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "biuf" or not array.size:
        raise ValueError(f"{context} 需要非空的实数数组，得到 {array.shape} / {array.dtype}。")
    return array


def _labels(value, context: str) -> np.ndarray:
    labels = np.atleast_1d(_numeric_array(value, context).squeeze())
    if labels.ndim != 1 or not np.isfinite(labels).all():
        raise ValueError(f"{context} 需要每个样本一个有限的数值标签，得到 {np.shape(value)}。")
    return labels


def _select_views(modalities: Sequence[str] | None, available: Sequence[str]) -> tuple[str, ...]:
    chosen = tuple(available) if modalities is None else tuple(name.lower() for name in modalities)
    if len(set(chosen)) != len(chosen) or len(chosen) < 2 or not set(chosen) <= set(available):
        raise ValueError(f"请选择至少两个不同的视图，可用视图为 {tuple(available)}。")
    return chosen


def _stratified_split(
    full: DataSplit, val_ratio: float, test_ratio: float, seed: int
) -> dict[str, DataSplit]:
    """在每个类别内划分，并给所有视图使用同一组样本索引。"""
    rng = np.random.default_rng(seed)
    buckets = {"train": [], "val": [], "test": []}
    for label in np.unique(full.labels):
        idx = rng.permutation(np.flatnonzero(full.labels == label))
        n = len(idx)
        min_test = int(test_ratio > 0)
        if n < 2 + min_test:
            raise ValueError(f"类别 {label} 只有 {n} 个样本，无法分到每个所需的子集。")
        n_test = min(max(1, round(n * test_ratio)), n - 2) if min_test else 0
        n_val = min(max(1, round(n * val_ratio)), n - n_test - 1)
        buckets["test"].extend(idx[:n_test])
        buckets["val"].extend(idx[n_test:n_test + n_val])
        buckets["train"].extend(idx[n_test + n_val:])
    return {name: full.subset(rng.permutation(idx)) for name, idx in buckets.items() if idx}


def _split_features(full: DataSplit, val_ratio: float, test_ratio: float, seed: int):
    if full.labels.ndim == 1:
        return _stratified_split(full, val_ratio, test_ratio, seed)

    # 多标签数据按样本划分，保留所有标签列和视图的对应关系。
    indices = np.random.default_rng(seed).permutation(len(full))
    n_val = max(1, round(len(full) * val_ratio))
    n_test = max(1, round(len(full) * test_ratio)) if test_ratio else 0
    if n_val + n_test >= len(full):
        raise ValueError("样本数量不足以按给定比例划分多标签数据集。")
    splits = {
        "train": full.subset(indices[n_val + n_test:]),
        "val": full.subset(indices[:n_val]),
    }
    if n_test:
        splits["test"] = full.subset(indices[n_val:n_val + n_test])
    return splits


def _cifar_batches(path: Path):
    """单次顺序读取归档，忽略元数据和目录前缀，不向磁盘解压。"""
    names = (*_CIFAR_TRAIN, _CIFAR_TEST)
    if path.is_dir():
        for name in names:
            yield name, (path / name).read_bytes()
        return
    seen = set()
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            name = Path(entry.name).name
            if name not in names or not entry.isfile():
                continue
            if name in seen:
                raise ValueError(f"CIFAR-10 批次重复：{name}")
            seen.add(name)
            with archive.extractfile(entry) as stream:
                yield name, stream.read()
    missing = set(names) - seen
    if missing:
        raise ValueError(f"CIFAR-10 缺少批次：{sorted(missing)}")


def _load_cifar10(path, modalities, val_ratio, seed):
    """官方 MATLAB 格式每行按 R、G、B 顺序存放三个 32×32 通道。"""
    from scipy.io import loadmat

    channels = ("red", "green", "blue")
    names = _select_views(modalities, channels)
    batches = {}
    for name, raw in _cifar_batches(path):
        fields = loadmat(io.BytesIO(raw), variable_names=["data", "labels"])
        if "data" not in fields or "labels" not in fields:
            raise ValueError(f"{name} 需要 data 和 labels 字段")
        labels = _labels(fields["labels"], name)
        if not np.isin(labels, np.arange(10)).all():
            raise ValueError(f"{name} 的 CIFAR-10 标签必须为 0 到 9 的整数")
        pixels = _numeric_array(fields["data"], name)
        if pixels.shape == (3072, len(labels)) and len(labels) != 3072:
            pixels = pixels.T
        if pixels.shape != (len(labels), 3072):
            raise ValueError(f"{name} 应为 [{len(labels)}, 3072]，实际为 {pixels.shape}")
        if pixels.dtype != np.uint8:
            if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 255:
                raise ValueError(f"{name} 的像素应在 [0,255] 内")
        batches[name] = (pixels, labels)

    def combine(files):
        labels = np.concatenate([batches[f][1] for f in files])
        pixels = np.concatenate([batches[f][0] for f in files]).reshape(len(labels), 3, 1024)
        return DataSplit(tuple(pixels[:, channels.index(key)] for key in names), labels)

    splits = _stratified_split(combine(_CIFAR_TRAIN), val_ratio, 0.0, seed)
    splits["test"] = combine([_CIFAR_TEST])
    for split in splits.values():
        split.views = tuple(view.astype(np.float32) for view in split.views)
    return splits, names


def _read_mat(path: Path) -> dict:
    from scipy.io import loadmat

    try:
        return {key.lower(): value for key, value in loadmat(path).items()
                if not key.startswith("__")}
    except NotImplementedError:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError("读取 MATLAB v7.3 文件需要安装 h5py。") from exc

    # MATLAB v7.3 在 HDF5 中颠倒了维度顺序，cell 元素保存为引用。
    with h5py.File(path, "r") as file:
        def read_array(node):
            array = node[()].T
            if h5py.check_dtype(ref=node.dtype) is not None:
                cells = np.empty(array.shape, dtype=object)
                for index in np.ndindex(array.shape):
                    ref = array[index]
                    cells[index] = read_array(file[ref]) if ref else None
                return cells
            return array

        return {key.lower(): read_array(node) for key, node in file.items()
                if not key.startswith("#") and isinstance(node, h5py.Dataset)}


def _mat_partition(
    data: dict, label_keys: Sequence[str], mat_sample_axis: str, *, multilabel=False,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    from scipy.sparse import issparse

    label_key = _field(data, label_keys, "MAT 标签")
    raw_labels = data[label_key]
    if multilabel:
        labels = _numeric_array(raw_labels.toarray() if issparse(raw_labels) else raw_labels, label_key)
        if labels.ndim != 2 or labels.shape[1] < 2 or not np.isin(labels, (0, 1)).all():
            raise ValueError(f"{label_key} 必须是 [样本数, 标签数] 的二值矩阵。")
    else:
        labels = _labels(raw_labels, label_key)
        if np.any(labels != np.floor(labels)):
            raise ValueError(f"{label_key} 必须包含整数类别标签。")
    numbered = sorted(
        (key for key in data if re.fullmatch(_NUMBERED_VIEW, key)),
        key=lambda key: int(re.search(r"\d+$", key)[0]),
    )
    if len(numbered) >= 2:
        sources = [data[key] for key in numbered]
    else:
        key = _field(data, ("x", "fea", "view", "views", "features", "data", "xcell"), "MAT 特征")
        cells = np.asarray(data[key])
        if cells.dtype != object:
            raise ValueError(f"MAT {key} 需要包含多个视图的 cell 数组。")
        sources = cells.ravel(order="F")

    views = {}
    for i, source in enumerate(sources, start=1):
        name = f"view{i}"
        matrix = _numeric_array(source.toarray() if issparse(source) else source, name)
        if matrix.ndim < 2:
            raise ValueError(f"{name} 至少需要样本轴和特征轴，得到 {matrix.shape}。")
        if mat_sample_axis == "auto" and matrix.shape[0] == matrix.shape[-1] == len(labels):
            raise ValueError(f"{name} 的样本轴不明确，请指定 mat_sample_axis='rows' 或 'cols'。")
        if mat_sample_axis == "cols" or (mat_sample_axis == "auto" and matrix.shape[0] != len(labels)):
            matrix = np.moveaxis(matrix, -1, 0)
        if matrix.shape[0] != len(labels):
            raise ValueError(f"{name} 有 {matrix.shape[0]} 行，标签有 {len(labels)} 项。")
        views[name] = np.asarray(matrix, dtype=np.float32).reshape(len(labels), -1)
    return labels, views


def _multiview_label_vector(raw, key):
    """单标签向量或每个样本恰好有一个正类的 one-hot 矩阵。"""
    from scipy.sparse import issparse

    y = np.asarray(raw.toarray() if issparse(raw) else raw)
    if y.dtype == object:
        # 部分 MATLAB 导出为每视图一份标签，需验证顺序一致。
        parts = y.ravel(order="F")
        if all(np.asarray(part).size == 1 for part in parts):
            y = np.array([np.asarray(part).item() for part in parts])
        else:
            labels = [_multiview_label_vector(part, key) for part in parts]
            if not labels or any(not np.array_equal(v, labels[0]) for v in labels[1:]):
                raise ValueError("MAT 各视图的标签不一致，请检查样本对齐。")
            return labels[0]
    if y.ndim == 2 and min(y.shape) > 1:
        axes = [axis for axis in (0, 1) if np.all(y.sum(axis=axis) == 1)]
        if not np.isin(y, (0, 1)).all() or len(axes) != 1:
            raise ValueError(f"MAT 标签 {key} {y.shape} 不是明确的单标签 one-hot 矩阵。")
        return y.argmax(axis=axes[0])
    return _labels(y, key)


def _multiview_fields(data, label_keys, view_keys):
    """规范化常见的 train_X、X_train、trainX 等命名。"""
    aliases = [alias for names in _SPLITS.values() for alias in names]
    fields = {}
    for key, value in data.items():
        for alias in aliases:
            if key.startswith(alias) and len(key) > len(alias):
                rest = key[len(alias):].lstrip("_")
            elif key.endswith(alias) and len(key) > len(alias):
                rest = key[:-len(alias)].rstrip("_")
            else:
                continue
            if rest in label_keys or rest in view_keys or re.fullmatch(
                r"(x|view|views|fea|feature|features|data|xcell|rgb|flow|audio|video|motion|appearance)_?\d*", rest
            ):
                key = f"{rest}_{alias}"
                break
        if key in fields:
            raise ValueError(f"MAT 存在重复字段 {key}。")
        fields[key] = value
    return fields


def _multiview_partition(data, label_keys, sample_axis, view_keys, dataset_name):
    key = _field(data, label_keys, "MAT 单标签")
    labels = _multiview_label_vector(data[key], key)
    numbered = any(re.fullmatch(_NUMBERED_VIEW, k) for k in data)
    if not view_keys and not numbered:
        if not any(k in data for k in ("x", "fea", "view", "views", "features", "data", "xcell")):
            for pair in (("margin", "shape", "texture"), ("rgb", "flow"), ("appearance", "motion"),
                         ("video", "audio"), ("hog", "hof")):
                if all(k in data for k in pair):
                    view_keys = pair
                    break
    if view_keys:
        if len(set(view_keys)) != len(view_keys) or set(view_keys).intersection(label_keys):
            raise ValueError("MAT 视图字段不能重复或包含标签。")
        missing = set(view_keys).difference(data)
        if missing:
            raise ValueError(f"MAT 缺少特征字段 {sorted(missing)}。")
        if len(view_keys) == 1:
            fields = {"x": data[view_keys[0]]}
        else:
            fields = {f"x{i}": data[k] for i, k in enumerate(view_keys, 1)}
    else:
        fields = dict(data)
    # 100Leaves 的三组原始描述符也可能合并为一个 192 维矩阵。
    if dataset_name == "100leaves" and not numbered:
        for name in ("x", "fea", "view", "views", "features", "data", "xcell"):
            if name not in fields:
                continue
            matrix = fields[name]
            if matrix.dtype != object and matrix.ndim == 2 and 192 in matrix.shape:
                transposed = sample_axis == "cols" or (sample_axis == "auto" and matrix.shape[0] != len(labels))
                axis = 0 if transposed else 1
                if matrix.shape[axis] == 192 and matrix.shape[1 - axis] == len(labels):
                    fields = {f"x{i}": part for i, part in enumerate(np.split(matrix, 3, axis=axis), 1)}
            break
    fields[key] = labels
    return _mat_partition(fields, label_keys, sample_axis)


def _multiview_index_splits(data, full, val_ratio, seed):
    """保留 MAT 文件中的单套划分，检查掩码和下标，拒绝有歧义或交叠的划分。"""
    raw = {}
    for split, aliases in _SPLITS.items():
        for alias in aliases:
            for suffix in ("idx", "index", "indices", "mask"):
                for key in (alias + suffix, alias + "_" + suffix, suffix + "_" + alias):
                    if key in data:
                        if split in raw:
                            raise ValueError(f"MAT 存在多套 {split} 下标。")
                        raw[split] = _labels(data[key], key)
    if not raw:
        return None
    if not {"train", "test"} <= raw.keys():
        raise ValueError("MAT 必须同时提供 train 和 test 索引。")
    n = len(full)
    if all(v.size == n and np.isin(v, (0, 1)).all() for v in raw.values()):
        idx = {k: np.flatnonzero(v) for k, v in raw.items()}
    else:
        values = np.concatenate(list(raw.values()))
        if not np.all(values == np.floor(values)) or values.min() < 0 or values.max() > n:
            raise ValueError("MAT 划分下标不是有效的整数索引。")
        if values.min() != 0 and values.max() != n:
            raise ValueError("无法判断 MAT 下标从 0 还是 1 开始，请将其转为长度 N 的布尔掩码。")
        offset = 0 if values.min() == 0 else 1
        idx = {k: v.astype(np.int64) - offset for k, v in raw.items()}
    all_idx = np.concatenate(list(idx.values()))
    if (any(not len(v) for v in idx.values()) or (all_idx >= n).any()
            or len(np.unique(all_idx)) != len(all_idx)):
        raise ValueError("MAT 索引有空集、重复、越界或训练/验证/测试集重叠。")
    splits = {key: full.subset(v) for key, v in idx.items()}
    if "val" not in splits:
        splits.update(_split_features(splits["train"], val_ratio, 0.0, seed))
    return splits


def _load_features(path, modalities, label_key, mat_sample_axis, val_ratio, test_ratio, seed,
                   *, multilabel, dataset_name, mat_view_keys=None):
    if path.suffix.lower() == ".npz":
        # 论文代码导出的视图以 view_0、view_1 等键保存，无需 pickle。
        with np.load(path, allow_pickle=False) as archive:
            data = {key.lower(): archive[key] for key in archive.files}
        if "n_views" in data:
            count = _numeric_array(data["n_views"], "NPZ n_views")
            indices = sorted(int(key[5:]) for key in data if re.fullmatch(r"view_\d+", key))
            if count.size != 1 or count.item() != len(indices) or indices != list(range(len(indices))):
                raise ValueError("NPZ n_views 必须与从 view_0 开始的连续视图字段一致。")
    else:
        data = _read_mat(path)
    label_keys = (label_key.lower(),) if label_key else _MAT_LABELS
    flexible = dataset_name == "hmdb" or dataset_name in _EXTRA_MAT or (bool(mat_view_keys) and not multilabel)
    if flexible:
        if not label_key:
            label_keys = (*label_keys, "class", "classes", "target", "targets", "groundtruth",
                          "true_label", "ground_truth", "truelabels", "gt_label")
        view_keys = tuple(k.lower() for k in mat_view_keys or ())
        data = _multiview_fields(data, label_keys, view_keys)

    def parse_partition(fields):
        if not flexible:
            return _mat_partition(fields, label_keys, mat_sample_axis, multilabel=multilabel)
        try:
            return _multiview_partition(fields, label_keys, mat_sample_axis, view_keys, dataset_name)
        except ValueError as exc:
            info = ", ".join(f"{k}={v.shape}" for k, v in fields.items())
            raise ValueError(
                f"无法解析 {path.name}，字段及维度 {info}。{exc} "
                "可通过 --mat-view-keys 和 --label-key 指定特征与标签字段。"
            ) from exc

    groups = {}
    for split, aliases in _SPLITS.items():
        for alias in aliases:
            suffix = "_" + alias
            group = {key[:-len(suffix)]: value for key, value in data.items()
                     if key.endswith(suffix)}
            if any(key in group for key in label_keys):
                if split in groups:
                    raise ValueError(f"MAT 文件包含多套 {split} 字段。")
                groups[split] = group

    if groups and not {"train", "test"} <= groups.keys():
        raise ValueError("MAT 文件有预设划分时，需要同时提供训练集和测试集。")
    training = groups.pop("train") if groups else data
    labels, views = parse_partition(training)
    names = _select_views(modalities, tuple(views))
    train = DataSplit(tuple(views[name] for name in names), labels)

    if not groups:
        if flexible:
            preset = _multiview_index_splits(data, train, val_ratio, seed)
            if preset is not None:
                print("[MAT] 按文件提供的索引划分数据。")
                return preset, names
            print(f"[MAT] 使用随机分层划分，验证比例 {val_ratio:g}，测试比例 {test_ratio:g}，seed={seed}")
        return _split_features(train, val_ratio, test_ratio, seed), names

    if flexible:
        print("[MAT] 使用文件中的训练集和测试集。" + ("沿用给定验证集。" if "val" in groups else "从训练集划出验证集。"))

    splits = {"train": train}
    for split, group in groups.items():
        labels, partition = parse_partition(group)
        if tuple(partition) != tuple(views):
            raise ValueError(f"MAT {split} 的视图与训练集不同。")
        splits[split] = DataSplit(tuple(partition[name] for name in names), labels)
    if "val" not in splits:
        splits.update(_split_features(train, val_ratio, 0.0, seed))
    return splits, names


def _load_har(path, modalities, val_ratio, seed):
    names = _select_views(modalities, ("accelerometer", "gyroscope"))
    features = np.loadtxt(path / "features.txt", dtype=str, ndmin=2)
    if features.shape[1] != 2 or not np.array_equal(
        features[:, 0], np.arange(1, len(features) + 1).astype(str),
    ):
        raise ValueError("HAR features.txt 需要逐行列出从 1 开始递增的特征编号和名称。")

    feature_names = np.char.lower(features[:, 1])
    gyro = np.char.find(feature_names, "gyro") >= 0
    accel = (np.char.find(feature_names, "acc") >= 0) | (np.char.find(feature_names, "gravity") >= 0)
    masks = {"accelerometer": accel & ~gyro, "gyroscope": gyro}
    if not (accel | gyro).all() or not all(masks[name].any() for name in names):
        raise ValueError("无法根据 HAR features.txt 将所有特征划分为加速度计和陀螺仪视图。")

    splits, subjects = {}, {}
    for split in ("train", "test"):
        folder = path / split
        matrix = np.loadtxt(folder / f"X_{split}.txt", dtype=np.float32, ndmin=2)
        labels = _labels(np.loadtxt(folder / f"y_{split}.txt", dtype=np.int64), f"HAR {split}")
        if matrix.shape != (len(labels), len(features)):
            raise ValueError(f"HAR {split} 的特征矩阵尺寸与标签数或 features.txt 不一致。")
        splits[split] = DataSplit(tuple(matrix[:, masks[name]] for name in names), labels)
        subject_path = folder / f"subject_{split}.txt"
        if subject_path.is_file():
            ids = np.loadtxt(subject_path, dtype=np.int64, ndmin=1)
            if ids.shape != labels.shape:
                raise ValueError(f"HAR {subject_path.name} 的参与者编号数量与标签数不一致。")
            subjects[split] = ids

    train = splits["train"]
    if "train" not in subjects:
        # 有些预处理副本只保留 X 和 y，仍保留官方测试集。
        splits.update(_stratified_split(train, val_ratio, 0.0, seed))
        return splits, names

    ids = subjects["train"]
    unique = np.unique(ids)
    if len(unique) < 2:
        raise ValueError("HAR 训练集至少需要两名参与者才能按参与者留出验证集。")
    if "test" in subjects and np.intersect1d(unique, subjects["test"]).size:
        raise ValueError("HAR 原始训练集与测试集的参与者存在重叠。")
    count = min(max(1, round(len(unique) * val_ratio)), len(unique) - 1)
    validation = np.random.default_rng(seed).permutation(unique)[:count]
    val_idx = np.isin(ids, validation)
    splits["train"] = train.subset(~val_idx)
    splits["val"] = train.subset(val_idx)
    return splits, names


def _load_mfeat(path, modalities, val_ratio, test_ratio, seed):
    requested = None if modalities is None else tuple(
        name.lower().removeprefix("mfeat-") for name in modalities
    )
    names = _select_views(requested, tuple(_MFEAT_WIDTHS))
    filenames = [f"mfeat-{name}" for name in names]
    if path.is_dir() and all((path / filename).is_file() for filename in filenames):
        views = [
            np.loadtxt(path / filename, dtype=np.float32, ndmin=2) for filename in filenames
        ]
    else:
        archive = path / "mfeat.tar" if path.is_dir() else path
        views = []
        with tarfile.open(archive, "r:*") as tar:
            for filename in filenames:
                members = [entry for entry in tar.getmembers()
                           if entry.isfile() and Path(entry.name).name == filename]
                if len(members) != 1:
                    raise ValueError(f"{archive} 中应有且仅有一个 {filename} 文件。")
                with tar.extractfile(members[0]) as stream:
                    views.append(np.loadtxt(stream, dtype=np.float32, ndmin=2))

    # UCI Multiple Features 的每个视图都按数字 0 到 9 排列，每类 200 行。
    for name, view in zip(names, views):
        expected = (2000, _MFEAT_WIDTHS[name])
        if view.shape != expected:
            raise ValueError(f"mfeat-{name} 需要 {expected}，得到 {view.shape}。")
    full = DataSplit(tuple(views), np.repeat(np.arange(10), 200))
    return _stratified_split(full, val_ratio, test_ratio, seed), names


def _pool_sentiment(
    group: dict, key: str, aliases: Sequence[str], context: str,
) -> tuple[np.ndarray, np.ndarray]:
    """利用时间步掩码、序列长度或非零帧将 [N,T,D] 汇总为 [N,D]。"""
    raw = _numeric_array(group[key], context)
    if raw.ndim == 2:
        values = raw.astype(np.float32, copy=True)
        return np.nan_to_num(values, copy=False, posinf=0.0, neginf=0.0), np.ones(len(raw), dtype=bool)
    if raw.ndim != 3:
        raise ValueError(f"{context} 需要 [N,D] 或 [N,T,D] 特征，得到 {raw.shape}。")

    n_samples, n_steps, width = raw.shape
    keys = (key, *aliases)
    mask_key = next((f"{name}_mask" for name in keys if f"{name}_mask" in group), None)
    length_key = next((f"{name}_lengths" for name in keys if f"{name}_lengths" in group), None)
    mask_all = lengths = None
    if mask_key is not None:
        mask_all = np.asarray(group[mask_key])
        if mask_all.shape != raw.shape[:2]:
            raise ValueError(f"{context} 的 {mask_key} 应为 [N,T] 的二值掩码。")
    elif length_key is not None:
        lengths = _labels(group[length_key], length_key)
        if (len(lengths) != n_samples or np.any((lengths < 0) | (lengths > n_steps))
                or np.any(lengths != np.floor(lengths))):
            raise ValueError(f"{context} 的 {length_key} 样本数或长度值有误。")

    # 大型 pickle 仍由 pickle.load 整体读取，聚合时只复制当前样本块。
    pooled = np.empty((n_samples, width), dtype=np.float32)
    valid = np.empty(n_samples, dtype=bool)
    chunk_size = max(1, (2 ** 20) // (n_steps * width))
    for start in range(0, n_samples, chunk_size):
        part = slice(start, start + chunk_size)
        values = raw[part].astype(np.float32, copy=True)
        np.nan_to_num(values, copy=False, posinf=0.0, neginf=0.0)
        if mask_all is not None:
            chunk_mask = mask_all[part]
            if not np.isin(chunk_mask, (0, 1)).all():
                raise ValueError(f"{context} 的 {mask_key} 应为二值掩码。")
            mask = chunk_mask.astype(bool)
        elif lengths is not None:
            mask = np.arange(n_steps) < lengths[part, None]
        else:
            mask = np.any(values != 0, axis=2)
        counts = mask.sum(axis=1)
        values[~mask] = 0
        pooled[part] = values.sum(axis=1, dtype=np.float64) / np.maximum(counts[:, None], 1)
        valid[part] = counts > 0
    return pooled, valid


def _load_sentiment(name, path, modalities, task, zero_policy, label_key, sentiment_offset, trust_pickle):
    context = name.upper()
    if not trust_pickle:
        raise ValueError(f"请确认 {context} 的 pickle 文件来源可信，再设置 trust_pickle=True。")
    aliases = {alias: view for view, keys in _SENTIMENT_VIEWS.items() for alias in keys}
    default_views = ("text", "vision") if name == "mosi" else ("text", "vision", "audio")
    requested = default_views if modalities is None else tuple(
        aliases.get(view.lower(), view.lower()) for view in modalities
    )
    names = _select_views(requested, tuple(_SENTIMENT_VIEWS))
    label_keys = ((label_key.lower(),) if label_key else
                  ("regression_labels", "labels", "y", "label", "sentiment"))
    with path.open("rb") as stream:
        data = pickle.load(stream, encoding="latin1")
    if not isinstance(data, dict):
        raise ValueError(f"{context} pickle 需要保存 train、valid/val、test 字典。")
    data = {key.lower(): value for key, value in data.items()}
    splits = {}
    for split, options in _SPLITS.items():
        group = data.pop(_field(data, options, f"{context} {split} 划分"))
        if not isinstance(group, dict):
            raise ValueError(f"{context} {split} 需要用字典保存特征和标签。")
        group = {key.lower(): value for key, value in group.items()}
        label_field = _field(group, label_keys, f"{context} {split} 标签")
        scores = _labels(group[label_field], label_field).astype(np.float64) - sentiment_offset
        if not np.isfinite(scores).all() or np.any(np.abs(scores) > 3.00001):
            raise ValueError(f"{context} 情感分数应在 [-3, 3]，请检查 label_key 和 sentiment_offset。")

        if task == 2:
            labels = (scores >= 0).astype(np.int64)
            keep = (scores != 0) if zero_policy == "drop" else np.ones(len(scores), dtype=bool)
        else:
            labels = (np.sign(scores) * np.floor(np.abs(scores) + 0.5) + 3).astype(np.int64)
            keep = np.ones(len(scores), dtype=bool)

        views = []
        for name in names:
            view_context = f"{context} {split} {name}"
            view_keys = _SENTIMENT_VIEWS[name]
            key = _field(group, view_keys, view_context)
            view, valid = _pool_sentiment(group, key, view_keys, view_context)
            if len(view) != len(labels):
                raise ValueError(f"{view_context} 的特征数量与标签数量不同。")
            keep &= valid
            views.append(view)
        splits[split] = DataSplit(tuple(view[keep] for view in views), labels[keep])
        del group
    return splits, names


def _prepare(splits, class_values, standardize):
    train = splits["train"]
    multilabel = train.labels.ndim == 2
    if multilabel:
        classes = np.arange(train.labels.shape[1])
    else:
        train_classes = np.unique(train.labels)
        if len(train_classes) < 2:
            raise ValueError("训练集预处理后需要至少两个类别。")
        classes = train_classes if class_values is None else class_values
    dims = tuple(view.shape[1] for view in train.views)
    for name, split in splits.items():
        if not len(split):
            raise ValueError(f"{name} 集在预处理后为空。")
        if tuple(view.shape for view in split.views) != tuple((len(split), d) for d in dims):
            raise ValueError(f"{name} 集的特征维度或样本数量与标签及训练集不一致。")
        if not all(np.isfinite(view).all() for view in split.views):
            raise ValueError(f"{name} 集包含非有限特征。")
        if multilabel:
            if split.labels.shape != (len(split), len(classes)):
                raise ValueError(f"{name} 集的标签列与训练集不一致。")
            split.labels = split.labels.astype(np.float32)
        else:
            if not np.isin(split.labels, classes).all():
                raise ValueError(f"{name} 集含有标签映射之外的类别。")
            split.labels = np.searchsorted(classes, split.labels).astype(np.int64)

    if standardize:
        # 按视图拟合训练集统计量，再应用到验证集和测试集。
        for i, view in enumerate(train.views):
            mean = view.mean(axis=0, dtype=np.float64).astype(np.float32)
            std = view.std(axis=0, dtype=np.float64).astype(np.float32)
            std[std < 1e-6] = 1.0
            for split in splits.values():
                split.views[i][:] -= mean
                split.views[i][:] /= std
                if not np.isfinite(split.views[i]).all():
                    raise ValueError("标准化后的特征超出了 float32 数值范围。")
    return tuple(int(label) for label in classes)


def dataset_name(name: str) -> str:
    normalized = name.casefold().removesuffix(".mat").replace("_", "-")
    return _DATASET_ALIASES.get(normalized, normalized)


_dataset_name = dataset_name  # 兼容 v2.4 的内部调用名


def load_dataset(
    name: str,
    path: str | Path | None = None,
    *,
    data_root: str | Path = Path(__file__).resolve().parent / "datasets",
    modalities: Sequence[str] | None = None,
    seed: int = 42,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    standardize: bool = True,
    label_key: str | None = None,
    mat_sample_axis: str = "auto",
    task: int = 2,
    zero_policy: str = "drop",
    sentiment_offset: float = 0.0,
    trust_pickle: bool = False,
    hmdb_view_keys: Sequence[str] | None = None,
    mat_view_keys: Sequence[str] | None = None,
) -> DatasetBundle:
    """加载一个支持的数据集。

    MAT/NPZ 默认读取全部视图，可通过 modalities=("view1", "view2") 指定。
    无预设划分时，单标签按类别划分，多标签按样本划分。MAT 已有独立测试集时，
    缺少的验证集从原训练集划分。HAR 保留官方测试集，优先按参与者划分验证集。
    CIFAR-10 将 RGB 通道作为三个视图，官方测试批次独立保留。
    MOSI/MOSEI 使用文件已有划分和预提取特征，二分类默认过滤零分样本，
    可设 zero_policy="nonnegative" 保留。
    """
    name = dataset_name(name)
    if name not in DATASETS:
        raise ValueError(f"未知数据集 {name}，可用数据集为 {DATASETS}。")
    if mat_view_keys and hmdb_view_keys:
        raise ValueError("请只指定 mat_view_keys 或 hmdb_view_keys 其中之一。")
    source = _resolve_path(name, path, data_root)
    if name in ("mosi", "mosei"):
        if task not in (2, 7) or zero_policy not in ("drop", "nonnegative"):
            raise ValueError("情感分类的 task 应为 2 或 7，zero_policy 应为 drop 或 nonnegative。")
        splits, names = _load_sentiment(
            name, source, modalities, task, zero_policy, label_key, sentiment_offset, trust_pickle,
        )
        class_values = np.arange(task)
    elif name == "cifar10":
        if not 0 < val_ratio < 1:
            raise ValueError("CIFAR-10 的 val_ratio 必须在 0 和 1 之间。")
        splits, names = _load_cifar10(source, modalities, val_ratio, seed)
        class_values = np.arange(10)
    elif name == "har":
        if not 0 < val_ratio < 1:
            raise ValueError("HAR 的 val_ratio 必须在 0 和 1 之间。")
        splits, names = _load_har(source, modalities, val_ratio, seed)
        class_values = None
    else:
        if not (0 < val_ratio and 0 < test_ratio and val_ratio + test_ratio < 1):
            raise ValueError("val_ratio 和 test_ratio 均应大于零，且两者之和小于 1。")
        if name == "mfeat":
            splits, names = _load_mfeat(source, modalities, val_ratio, test_ratio, seed)
        else:
            if mat_sample_axis not in ("auto", "rows", "cols"):
                raise ValueError("mat_sample_axis 应为 auto、rows 或 cols。")
            splits, names = _load_features(
                source, modalities, label_key, mat_sample_axis, val_ratio, test_ratio, seed,
                multilabel=name == "mirflickr", dataset_name=name,
                mat_view_keys=mat_view_keys or hmdb_view_keys,
            )
        class_values = None
    classes = _prepare(splits, class_values, standardize)
    if name == "hmdb":
        dims = {k: v.shape[1] for k, v in zip(names, splits["train"].views)}
        print(f"[HMDB] {source} | 视图维度 {dims} | 类别数 {len(classes)}"
              f" | train/val/test={len(splits['train'])}/{len(splits['val'])}/{len(splits['test'])}")
    return DatasetBundle(splits["train"], splits["val"], splits["test"], names, classes, source)


def add_dataset_arguments(parser) -> None:
    parser.add_argument("--dataset", required=True, type=dataset_name, choices=DATASETS)
    parser.add_argument("--data", dest="path", type=Path, help="数据文件、CIFAR-10 压缩包或数据目录")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parent / "datasets")
    parser.add_argument("--modalities", nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--label-key")
    parser.add_argument("--mat-view-keys", "--hmdb-view-keys", dest="hmdb_view_keys", nargs="+",
                        help="HMDB 和新增 MAT 数据集的特征字段，指定一个 cell 名或多个矩阵名")
    parser.add_argument("--mat-sample-axis", choices=("auto", "rows", "cols"), default="auto")
    parser.add_argument("--no-standardize", dest="standardize", action="store_false")
    parser.add_argument("--task", type=int, choices=(2, 7), default=2)
    parser.add_argument("--zero-policy", choices=("drop", "nonnegative"), default="drop")
    parser.add_argument("--sentiment-offset", type=float, default=0.0)
    parser.add_argument("--trust-pickle", action="store_true", help="允许加载来源可信的 MOSI/MOSEI pickle")


def load_dataset_from_args(args) -> DatasetBundle:
    return load_dataset(
        args.dataset, args.path, data_root=args.data_root, modalities=args.modalities,
        seed=args.seed, val_ratio=args.val_ratio, test_ratio=args.test_ratio,
        label_key=args.label_key, mat_sample_axis=args.mat_sample_axis,
        standardize=args.standardize, task=args.task, zero_policy=args.zero_policy,
        hmdb_view_keys=getattr(args, "hmdb_view_keys", None),
        sentiment_offset=args.sentiment_offset, trust_pickle=args.trust_pickle,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="检查数据读取、划分和特征维度。")
    add_dataset_arguments(parser)
    dataset = load_dataset_from_args(parser.parse_args())

    print(f"文件 {dataset.path}")
    label_kind = "标签数" if dataset.multilabel else "类别数"
    print(f"视图 {dict(zip(dataset.modalities, dataset.input_dims))}，{label_kind} {dataset.num_classes}")
    for name, split in (("train", dataset.train), ("val", dataset.val), ("test", dataset.test)):
        print(f"{name:>5}  {len(split):>5} 个样本")


if __name__ == "__main__":
    main()
