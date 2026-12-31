"""CPU 自测。使用合成数据和临时 data 接口，无需下载数据集。"""

import argparse
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

import ablation_main as ab
import train_staged as tr
from model import (
    ClassConditionalPrior,
    EncS,
    ModalBaseline,
    RBranchEncoder,
    RFeatureQueue,
    StagedRUS,
    TCPEncoder,
    UBranchEncoder,
    u_ib_loss,
)


def fake_args(group):
    group.add_argument("--dataset", default="toy")
    group.add_argument("--seed", type=int, default=42)
    group.add_argument("--data-root")
    group.add_argument("--trust-pickle", action="store_true")


class Toy:
    input_dims = (7, 5)
    num_classes = 3
    modalities = ("a", "b")
    path = "synthetic"
    class_values = (0, 1, 2)

    def make_dataloaders(self, batch_size, seed, num_workers):
        gen = torch.Generator().manual_seed(seed)
        data = {}
        for name, size in [("train", 48), ("val", 24), ("test", 25)]:
            y = torch.arange(size) % 3
            signals = [torch.randn(size, d, generator=gen) * 0.6 for d in self.input_dims]
            for x in signals:
                x[torch.arange(size), y] += 2
            pairs = [((a, b), label) for a, b, label in zip(*signals, y)]
            data[name] = DataLoader(
                pairs,
                batch_size=batch_size,
                shuffle=name == "train",
                generator=torch.Generator().manual_seed(seed),
            )
        return data


def fake_module():
    return types.SimpleNamespace(add_dataset_arguments=fake_args, load_dataset_from_args=lambda args: Toy())


CLI = "--epochs 3 --u-epochs 3 --s-epochs 3 --patience 2 --batch-size 12 --hidden-dims 16 --latent-dim 12 --u-dim 6 --s-dim 6 --device cpu --eval-noise-stds 0.5 2".split()


def options(*extra):
    with patch.dict(sys.modules, data=fake_module()):
        parser = argparse.ArgumentParser()
        tr.add_shared_arguments(parser)
        return tr.resolve_args(parser.parse_args(CLI + list(extra)), parser)


class HMDBChecks(unittest.TestCase):
    """用临时 MAT 文件覆盖真实数据读取入口。"""

    def setUp(self):
        import numpy as np

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "HMDB.mat"
        self.y = np.arange(60) % 3 + 1
        self.x1 = np.arange(60 * 7).reshape(60, 7)
        self.x2 = np.arange(60 * 9).reshape(60, 9)

    def load(self, **kwargs):
        import data

        with contextlib.redirect_stdout(io.StringIO()):
            return data.load_dataset("HMDB.mat", data_root=self.tmp.name, **kwargs)

    def test_cell_and_training(self):
        import numpy as np
        from scipy.io import savemat

        x = np.empty((2, 1), dtype=object)
        x[0, 0], x[1, 0] = self.x1, self.x2.T
        savemat(self.path, {"X": x, "Y": self.y[:, None]})
        d = self.load()
        self.assertEqual(d.input_dims, (7, 9))
        self.assertEqual(d.num_classes, 3)
        self.assertEqual([len(v) for v in (d.train, d.val, d.test)], [42, 6, 12])
        np.testing.assert_allclose(d.train.views[0].mean(0), 0, atol=1e-5)
        args = ["ablation_main.py", *CLI, "--dataset", "HMDB", "--data-root", self.tmp.name,
                "--output-dir", self.tmp.name]
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
            torch.set_num_threads(1)
            ab.main()
        report = json.loads((self.path.parent / "ablation_results.json").read_text(encoding="utf-8"))
        self.assertEqual(report["options"]["dataset"], "hmdb")
        for model in ("baseline", "enc_ru", "enc_s", "enc_rus"):
            self.assertIn("clean", report["runs"][0][model])

    def test_split_named_onehot(self):
        import numpy as np
        from scipy.io import savemat

        payload = {}
        for split, rows in [("train", slice(0, 42)), ("val", slice(42, 48)), ("test", slice(48, 60))]:
            payload[split + "_RGB"] = self.x1[rows]
            payload["flow_" + split] = self.x2[rows]
            payload[split + "Y"] = np.eye(3)[self.y[rows] - 1].T
        savemat(self.path, payload)
        d = self.load(standardize=False)
        np.testing.assert_array_equal(d.test.views[0], self.x1[48:])
        np.testing.assert_array_equal(d.val.labels, self.y[42:48] - 1)
        np.testing.assert_array_equal(d.train.views[1], self.x2[:42])

    def test_custom_and_indices(self):
        import numpy as np
        from scipy.io import savemat

        payload = dict(A=self.x1, B=self.x2, action=self.y,
                       train_idx=np.arange(1, 49), test_idx=np.arange(49, 61))
        savemat(self.path, payload)
        opts = dict(standardize=False, hmdb_view_keys=["B", "A"], label_key="action")
        d = self.load(**opts)
        np.testing.assert_array_equal(d.test.views[0], self.x2[48:])
        self.assertEqual(len(d.val) + len(d.train), 48)
        payload["test_idx"][0] = 48
        savemat(self.path, payload)
        with self.assertRaisesRegex(ValueError, "重叠"):
            self.load(**opts)

    def test_invalid_labels(self):
        import numpy as np
        from scipy.io import savemat

        savemat(self.path, dict(X1=self.x1, X2=self.x2, gt=np.ones((60, 3))))
        with self.assertRaisesRegex(ValueError, "one-hot"):
            self.load()

    def test_v73(self):
        try:
            import h5py
        except ImportError:
            self.skipTest("可选依赖 h5py 未安装")
        import numpy as np

        with h5py.File(self.path, "w", userblock_size=512) as f:
            refs = f.create_group("#refs#")
            cells = f.create_dataset("X", (2, 1), dtype=h5py.ref_dtype)
            for i, feat in enumerate([self.x1, self.x2]):
                cells[i, 0] = refs.create_dataset(str(i), data=feat.T).ref
            f.create_dataset("labels", data=self.y[None, :])
        with self.path.open("r+b") as f:
            f.write(b"MATLAB 7.3 MAT-file".ljust(124) + bytes([0, 2]) + b"IM")
        d = self.load(standardize=False)
        self.assertEqual(d.input_dims, (7, 9))
        np.testing.assert_array_equal(d.train.views[0][:, 0] // 7 % 3, d.train.labels)


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        torch.set_num_threads(1)
        self.model = StagedRUS(**tr.build_model_config(Toy(), options()))
        self.x, self.y = next(iter(Toy().make_dataloaders(12, 42, 0)["train"]))

    def test_baseline(self):
        m = ModalBaseline(Toy.input_dims, 3, hidden_dims=(16,), latent_dim=12, dropout=0)
        self.assertFalse(any("tcp" in k for k in m.state_dict()))
        out = m(self.x)
        expected = torch.stack([z.softmax(dim=-1) for z in out["modal_logits"]]).mean(0)
        torch.testing.assert_close(out["logits"].exp(), expected)
        self.assertNotIn("modal_tcp", out)
        args = options()
        args.epochs = 1
        loaders = Toy().make_dataloaders(48, 42, 0)
        x, y = next(iter(loaders["train"]))
        branches = m(x)["modal_logits"]
        mean_p = torch.stack([z.softmax(-1) for z in branches]).mean(0)
        expected_loss = -mean_p[torch.arange(len(y)), y].log().mean()
        old_loss = torch.stack([torch.nn.functional.cross_entropy(z, y) for z in branches]).mean()
        self.assertGreater(old_loss.item() - expected_loss.item(), 1e-5)
        history = []
        with (
            patch.object(ab, "branch_tcp_loss", side_effect=AssertionError("Baseline 调用了 TCP")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            ab.train_encoder(m, loaders, "cpu", args, history, "baseline")
        self.assertAlmostEqual(expected_loss.item(), history[0]["train_loss"], places=5)

        for module in [*m.modal_encoders, *m.modal_cls_heads]:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))

    def test_enc_s(self):
        enc = TCPEncoder(Toy.input_dims, 3, hidden_dims=(16,), latent_dim=12)
        args = options()
        args.epochs = 1
        with contextlib.redirect_stdout(io.StringIO()):
            ab.train_encoder(enc, Toy().make_dataloaders(12, 42, 0), "cpu", args, [], "enc_s[Enc]")
        self.assertTrue(
            any(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.modal_tcp_heads.parameters())
        )
        original = tr._clone_state_cpu(enc)
        m = EncS(enc, s_dim=6)
        self.assertFalse(
            any(
                isinstance(mod, (RBranchEncoder, UBranchEncoder, ClassConditionalPrior))
                for mod in m.modules()
            )
        )
        opt, train_r = tr.stage_optimizer(m, "s", args)
        self.assertFalse(train_r)
        m.train()
        self.assertFalse(enc.training)
        self.assertTrue(all(not p.requires_grad for p in enc.parameters()))
        out = m(self.x)
        aux = m.forward_synergy_aux(out["H"])
        for branch in [out, aux]:
            self.assertNotIn("U_dists", branch)
            torch.testing.assert_close(branch["logits_ru"], enc.classify_features(branch["H"])["logits"])
        loss = tr.compute_total_loss(
            m, out, self.y, args, include_u=False, train_u=False, train_r=False, aux_out=aux
        )
        loss.backward()
        opt.step()
        self.assertTrue(m.s_classifier.weight.grad.abs().sum() > 0)
        self.assertTrue(all(p.grad is None for p in enc.parameters()))
        for k, v in enc.state_dict().items():
            self.assertTrue(torch.equal(v, original[k]))
        m.eval()
        m.set_gamma(0.0)
        torch.testing.assert_close(m(self.x)["logits"], enc(self.x)["logits"])

    def test_queue(self):
        for m, q in [(7, 1024), (5, 1024), (3, 1024), (2, 1), (2, 4), (2, 0)]:
            queue = RFeatureQueue(q)
            for n in [256, 256, 13]:
                idx = torch.arange(n)
                queue.enqueue(
                    [torch.eye(m)[k].expand(n, -1) for k in range(m)],
                    idx,
                    [idx.float() + k for k in range(m)],
                )
            if q < m:
                self.assertEqual(len(queue), 0)
                continue
            self.assertEqual(len(queue), q // m * m)
            self.assertTrue(torch.equal(queue.feats.argmax(1), queue.mod_ids))
            self.assertTrue(torch.equal(queue.weights, queue.labels + queue.mod_ids))
            self.assertTrue((queue.sample_ids.view(-1, m).diff(dim=1) == 0).all())
            self.assertTrue((queue.mod_ids.bincount() == q // m).all())

    def test_conditional_kl(self):
        m = self.model
        m.set_stage("u")
        m.train()
        out = m(self.x, include_synergy=False)
        self.assertFalse(m.r_encoders.training)
        self.assertFalse(m.modal_encoders.training)
        self.assertTrue(m.u_encoders.training)
        q = out["U_dists"]
        with torch.no_grad():
            for prior in m.u_priors:
                prior.stats.weight.normal_(0.0, 0.2)
        kl = u_ib_loss(q, m.u_priors, self.y)
        manual = []
        for d, p in zip(q, m.u_priors):
            r = p(self.y)
            v = d.variance
            vp = r.variance
            manual.append(0.5 * ((vp / v).log() + (v + (d.mean - r.mean).square()) / vp - 1).sum(1))
        torch.testing.assert_close(kl, torch.stack(manual).mean())
        kl.backward()
        for mod in [m.u_priors, m.u_encoders]:
            for item in mod:
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in item.parameters()))
        self.assertTrue(all(p.grad is None for p in tr._params(m._s_modules())))
        m.eval()
        with patch.object(m.u_priors[0], "forward", side_effect=AssertionError("推理访问先验")):
            o = m(self.x)
            for u, d in zip(o["U_list"], o["U_dists"]):
                torch.testing.assert_close(u, d.mean)
            torch.testing.assert_close(o["logits_rus"], m(self.x)["logits_rus"])

    def test_stage_gradients(self):
        m = self.model
        for phase in ["r", "u", "s"]:
            opt, train_r = tr.stage_optimizer(m, phase, options())
            m.train()
            fixed = {k: p.clone() for k, p in m.named_parameters() if not p.requires_grad}
            out = m(self.x, include_u=phase != "r", include_synergy=phase == "s")
            loss = tr.compute_total_loss(
                m,
                out,
                self.y,
                options(),
                train_r=train_r,
                train_u=phase == "u",
                include_u=phase != "r",
                include_synergy=phase == "s",
            )
            loss.backward()
            opt.step()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters()))
            for k, p in m.named_parameters():
                if k in fixed:
                    self.assertIsNone(p.grad)
                    self.assertTrue(torch.equal(p, fixed[k]))
            if phase == "u":
                self.assertTrue(m.u_priors[0].stats.weight.grad.abs().sum() > 0)

    def test_guard(self):
        ref = (0.70, 0.5)
        rows = [(0.25, 0.70, 0.49), (0.5, 0.71, 0.502), (1.0, 0.73, 0.57)]
        self.assertEqual(tr.choose_gamma(rows, ref, "acc", 0.0)[0], 0.25)
        self.assertEqual(tr.choose_gamma(rows, ref, "acc", 0.005)[0], 0.5)
        self.assertEqual(tr.choose_gamma(rows, ref, "acc", -1.0)[0], 1.0)
        self.assertIsNone(tr.choose_gamma(rows[1:], ref, "acc", 0.0))
        self.assertEqual(tr.gamma_candidates("s"), [0.0, 0.25, 0.5, 1.0])
        self.assertIn(2.0, tr.gamma_candidates("s", 2.0, True))
        self.assertTrue(set(tr.gamma_candidates("u")) <= set(tr.gamma_candidates("u", fine=True)))

    def test_fallback(self):
        m = self.model
        loaders = Toy().make_dataloaders(12, 42, 0)
        args = options("--u-backbone-mode", "scaled", "--s-backbone-mode", "scaled")
        with contextlib.redirect_stdout(io.StringIO()):
            tr.train_end_to_end(m, loaders, "cpu", args, [], include_u=False, include_synergy=False)
            base = m(self.x, include_u=False, include_synergy=False)["logits_r"].detach()
            with patch.object(tr, "safe_candidate", return_value=False):
                info = tr.train_end_to_end(m, loaders, "cpu", args, [], start_stage="u")
        self.assertEqual(info["gamma_u"], [0.0, 0.0])
        self.assertEqual(info["gamma"], 0.0)
        torch.testing.assert_close(base, m(self.x)["logits_rus"])

    def test_frozen_fallback(self):
        m = self.model
        loaders = Toy().make_dataloaders(12, 42, 0)
        args = options()
        with (
            contextlib.redirect_stdout(io.StringIO()),
            patch.object(tr, "safe_candidate", return_value=False),
        ):
            info = tr.train_end_to_end(m, loaders, "cpu", args, [])
        for phase in ("u_stage", "s_stage"):
            self.assertTrue(info[phase]["fallback"])
            self.assertGreater(info[phase]["raw_epoch"], 0)
        ref = m(self.x)
        self.assertGreater(sum(h.weight.abs().sum().item() for h in m.u_delta_heads), 0)
        for p in m.u_encoders.parameters():
            with torch.no_grad():
                p.add_(0.002)
        m.set_gamma(1.0)
        a = m(self.x)
        torch.testing.assert_close(a["logits_ru"], ref["logits_r"])
        torch.testing.assert_close(
            a["logits_rus"],
            tr.fuse_prob_ru_s(ref["logits_ru"], ref["s_logits"], ref["gate_raw"], tau_s=m.tau_s)[0],
        )

    def test_batch_configurations(self):
        import run_all_ablation as batch
        import run_variants

        for variant, (gamma, tol) in run_variants.VARIANTS.items():
            with (
                tempfile.TemporaryDirectory() as d,
                patch.object(
                    sys,
                    "argv",
                    [
                        "run_all_ablation.py",
                        "--out-root",
                        d,
                        "--max-gamma",
                        str(gamma),
                        "--gamma-ce-tol",
                        str(tol),
                    ],
                ),
                patch.object(
                    batch.subprocess, "run", return_value=types.SimpleNamespace(returncode=0)
                ) as run,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                batch.main()
            self.assertIn("hmdb", batch.DATASET_CONFIGS)
            self.assertEqual(run.call_count, 15)
            for call in run.call_args_list:
                with patch.object(sys, "argv", call.args[0][1:]):
                    parsed = ab.parse_args()
                self.assertEqual(parsed.max_gamma, gamma, variant)
                self.assertEqual(parsed.gamma_ce_tol, tol, variant)
                self.assertEqual(parsed.u_backbone_mode, "freeze")

    def test_reuse_and_independent_initialization(self):
        # 在各次训练调用的边界检查完整参数和校准缓冲区。
        saved = {}

        def inspect(model, *args, **kw):
            if kw.get("tag") == "enc_s":
                for k, v in model.state_dict().items():
                    if not k.startswith("backbone."):
                        self.assertTrue(torch.equal(v, saved[k]), k)
            if kw.get("tag") == "enc_rus":
                self.assertEqual(kw["start_stage"], "s")
                for k, v in model.state_dict().items():
                    self.assertTrue(torch.equal(v, saved[k]), k)
            result = tr.train_end_to_end(model, *args, **kw)
            if kw.get("start_stage") == "u":
                saved.update(tr._clone_state_cpu(model))
            return result

        with (
            patch.dict(sys.modules, data=fake_module()),
            patch.object(ab, "train_end_to_end", side_effect=inspect) as spy,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            ab.run_one_seed(42, options("--gate-mode", "global"), "cpu")
        self.assertEqual(
            [c.kwargs["tag"] for c in spy.call_args_list], ["enc_ru", "enc_ru", "enc_s", "enc_rus"]
        )

    def test_script(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(sys.modules, data=fake_module()),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with patch.object(
                sys, "argv", ["ablation_main.py", *CLI, "--seeds", "42", "43", "--output-dir", d]
            ):
                ab.main()
            report = json.loads((Path(d) / "ablation_results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(report["runs"]), 2)
            summary = (Path(d) / "ablation_summary.txt").read_text(encoding="utf-8")
            for section in summary.split("[Test Condition: ")[1:]:
                rows = [
                    line.split("|")[0].strip()
                    for line in section.splitlines()
                    if "|" in line and not line.startswith("Variant")
                ]
                self.assertEqual(rows, ["1. Baseline", "2. Enc+RU", "3. Enc+S", "4. Enc+RUS"])
            for run in report["runs"]:
                self.assertEqual(list(run["train_info"]), ["baseline", "enc_ru", "enc_s", "enc_rus"])
                self.assertEqual(
                    run["train_info"]["enc_ru"]["u_stage"], run["train_info"]["enc_rus"]["u_stage"]
                )
                self.assertEqual(
                    run["train_info"]["enc_ru"]["r_stage"], run["train_info"]["enc_rus"]["r_stage"]
                )
                self.assertEqual(run["ru_inside_rus"], run["enc_ru"])
                self.assertIn("clean", run["enc_s"])
                for k, v in run["diagnostics"].items():
                    self.assertEqual(v["enc_drift"], 0.0)
                    self.assertAlmostEqual(v["delta_ru"], run["enc_rus"][k]["acc"] - run["enc_s"][k]["acc"])
                    self.assertAlmostEqual(v["delta_s"], run["enc_rus"][k]["acc"] - run["enc_ru"][k]["acc"])
                    self.assertIn("gate_enc_right", run["enc_s_details"][k])
                    self.assertNotIn("acc_ru", run["enc_s_details"][k])
                    self.assertEqual(v["r_drift"], 0.0)
                    self.assertEqual(v["ru_drift"], 0.0)
                    self.assertIn("net_fixed", run["gate_diag"][k])
                for stage in ("u", "s"):
                    result = run["train_info"]["enc_rus"][stage + "_stage"]
                    val = result["val"]
                    pred = "ru" if stage == "u" else "rus"
                    self.assertGreaterEqual(val["acc_" + pred], result["reference"][0])
                    self.assertLessEqual(val["ce_" + pred], result["reference"][1] + 1e-6)
            with patch.object(
                sys,
                "argv",
                [
                    "train_staged.py",
                    *CLI,
                    "--u-backbone-mode",
                    "scaled",
                    "--s-backbone-mode",
                    "nograd",
                    "--max-gamma",
                    "2",
                    "--output-dir",
                    d,
                ],
            ):
                tr.main()
            ck = torch.load(Path(d) / "hier_rus.pt", map_location="cpu", weights_only=True)
            m = StagedRUS(**ck["model_config"])
            m.load_state_dict(ck["model_state"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
