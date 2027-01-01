"""新增多视图数据集的格式、样本对齐和划分测试。"""

import io
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from data import load_dataset


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.y = np.arange(60) % 3
        self.x = np.arange(60 * 6).reshape(60, 6)

    def make_cifar(self, *, omit=None, duplicate=False):
        folder = self.root / "cifar-10-batches-mat"
        folder.mkdir()
        path = self.root / "cifar-10-matlab.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            for i in range(6):
                name = f"data_batch_{i}.mat" if i else "test_batch.mat"
                if name == omit:
                    continue
                pixels = np.zeros((10, 3072), dtype=np.uint8)
                pixels[:, :1024] = np.arange(10)[:, None]
                pixels[:, 1024:2048] = i
                pixels[:, 2048:] = i + 20
                savemat(folder / name, {"data": pixels, "labels": np.arange(10)[:, None]})
                archive.add(folder / name, arcname=folder.name + "/" + name)
                if duplicate and i == 2:
                    archive.add(folder / name, arcname=name)
            archive.addfile(tarfile.TarInfo("cifar-10-batches-mat/batches.meta.mat"), io.BytesIO())
        return path, folder

    def test_cifar_archive_and_directory(self):
        path, folder = self.make_cifar()
        data = load_dataset(path.name, data_root=self.root, standardize=False)
        direct = load_dataset("CIFAR-10", folder, standardize=False)
        self.assertEqual(data.modalities, ("red", "green", "blue"))
        self.assertEqual(data.input_dims, (1024, 1024, 1024))
        self.assertEqual([len(data.train), len(data.val), len(data.test)], [40, 10, 10])
        for split in ("train", "val", "test"):
            part = getattr(data, split)
            red, green, blue = part.views
            self.assertEqual(red.dtype, np.float32)
            np.testing.assert_array_equal(red[:, 0], part.labels)
            np.testing.assert_array_equal(blue, green + 20)
            np.testing.assert_array_equal(green, getattr(direct, split).views[1])
        np.testing.assert_array_equal(data.test.labels, np.arange(10))
        self.assertTrue((data.test.views[1] == 0).all())
        for label in range(10):
            ids = np.concatenate([s.views[1][s.labels == label, 0] for s in (data.train, data.val)])
            np.testing.assert_array_equal(np.sort(ids), np.arange(1, 6))
        norm = load_dataset("cifar10", path, modalities=["green", "red"])
        np.testing.assert_allclose(norm.train.views[0].mean(0), 0, atol=1e-6)
        train = data.train.views[1]
        np.testing.assert_allclose(norm.test.views[0][0], -train.mean(0) / train.std(0), rtol=1e-5)

    def test_cifar_missing(self):
        path, _ = self.make_cifar(omit="data_batch_4.mat")
        with self.assertRaisesRegex(ValueError, "data_batch_4"):
            load_dataset("cifar10", path)

    def test_cifar_duplicate(self):
        path, _ = self.make_cifar(duplicate=True)
        with self.assertRaisesRegex(ValueError, "重复"):
            load_dataset("cifar10", path)

    def test_leaves_cell_and_concatenated(self):
        cell = np.empty((1, 3), dtype=object)
        cell[0] = [self.x, self.x.T, self.x[:, :3]]
        path = self.root / "100Leaves.mat"
        savemat(path, {"X": cell, "Y": self.y[:, None]})
        data = load_dataset("100Leaves.mat", data_root=self.root)
        self.assertEqual(data.input_dims, (6, 6, 3))
        np.testing.assert_array_equal(data.train.views[0], data.train.views[1])
        savemat(path, {"features": np.tile(self.x, (1, 32)).T, "gt": self.y})
        data = load_dataset("100-leaves", path)
        self.assertEqual(data.input_dims, (64, 64, 64))

    def test_aloi_numbered_and_onehot(self):
        savemat(self.root / "ALOI100.mat", {"data_1": self.x, "data_2": self.x[:, :4].T,
                                            "Y": np.eye(3)[self.y].T})
        data = load_dataset("aloi100", data_root=self.root, standardize=False)
        self.assertEqual(data.input_dims, (6, 4))
        for split in (data.train, data.val, data.test):
            np.testing.assert_array_equal(split.views[1][:, 0] // 6 % 3, split.labels)

    def test_outdoor_named_splits(self):
        fields = {}
        for group, rows in (("train", slice(0, 42)), ("val", slice(42, 48)), ("test", slice(48, 60))):
            fields[group + "_X1"] = self.x[rows, :4]
            fields[group + "_X2"] = self.x[rows, :5]
            fields["labels_" + group] = self.y[rows]
        savemat(self.root / "OutdoorScene.mat", fields)
        data = load_dataset("OutdoorScene", data_root=self.root, standardize=False)
        np.testing.assert_array_equal(data.test.views[0], self.x[48:, :4])

    def test_landuse_custom_keys(self):
        savemat(self.root / "LandUse_21.mat", {"hog": self.x, "gist": self.x[:, :2], "land": self.y})
        data = load_dataset("LandUse_21", data_root=self.root, label_key="land",
                            mat_view_keys=["gist", "hog"])
        self.assertEqual(data.input_dims, (2, 6))


if __name__ == "__main__":
    unittest.main()
