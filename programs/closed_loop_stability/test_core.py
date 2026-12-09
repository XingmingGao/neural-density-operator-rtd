"""Synthetic tests only: no saved research checkpoint or MAT result is evaluated."""

import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import core
import diagnose_fno as cli

PHYSICS = {"q": 1.6, "k_b": 0.001, "temperature": 300,
           "epsilon_0": 1.0, "epsilon_r": 1.0, "dx": 1.0, "alpha": 0.5, "n_points": 8}


def synthetic_predictor(transform="zscore"):
    bridge_path = cli.PACKAGE / "experiments/full_grid_r2025b_20260804/FNO_pure_operator/n_operator_matlab_bridge.py"
    bridge = core.load_bridge(bridge_path)
    torch.manual_seed(11)
    predictor = bridge.DensityPredictor.__new__(bridge.DensityPredictor)
    predictor.device = torch.device("cpu")
    predictor.stats = {"u_mean": 0.05, "u_std": 0.12, "n_mean": 0.15, "n_std": 0.02,
                       "nd_heavy_log_mean": -1.0, "nd_heavy_log_std": 0.7,
                       "n_transform": transform, "n_scale": 0.2}
    predictor.train_n_points = 8
    predictor.input_names = ["u", "x_over_L", "log10_Nd_heavy"]
    predictor.model = bridge.FNODensityNet(3, 8, 8, 3, 1).eval()
    return predictor


class SyntheticMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def make_map(self, variable=True):
        u = np.linspace(0.04, -0.12, 8)
        M = torch.arange(64, dtype=torch.float64).reshape(8, 8) * 0.00005
        density = lambda U, nd: 0.2 + M @ U if variable else torch.full_like(U, 0.2)
        return core.ClosedLoop(density, u, np.full(8, 0.1), PHYSICS)

    def test_nonuniform_poisson_edges(self):
        actual = core.poisson_matrix([1, 2, 3, 4], 2).numpy()
        expected = np.array([[-3, 2, 0], [2, -5, 3], [0, 3, -7]]) / 4
        np.testing.assert_array_equal(actual, expected)

    def test_constant_density_jacobian(self):
        mapping = self.make_map(False)
        v = mapping.u[1:-1] / mapping.q
        J = torch.autograd.functional.jacobian(mapping, v)
        _, B, _, _ = mapping.components(v)
        expected = torch.eye(6) - mapping.alpha * torch.linalg.solve(B, mapping.A)
        torch.testing.assert_close(J, expected, rtol=1e-12, atol=1e-12)

    def test_matrix_derivative_is_included(self):
        mapping = self.make_map()
        v = mapping.u[1:-1] / mapping.q
        J = torch.autograd.functional.jacobian(mapping, v)
        analytic, dn = mapping.analytic_jacobian(v)
        torch.testing.assert_close(J, analytic, rtol=1e-12, atol=1e-12)
        _, B, _, _ = mapping.components(v)
        frozen_B = torch.eye(6) - mapping.alpha * torch.linalg.solve(B, mapping.A + mapping.q * dn)
        self.assertGreater(float(torch.linalg.norm(J-frozen_B)), 1e-5)
        direction = np.arange(1, 7) / 6
        rows = core.finite_difference_checks(mapping, v, J.numpy(), [1e-5, 1e-6], [("test", direction)])
        self.assertLess(min(row["relative_error"] for row in rows), 1e-8)

    def test_coordinate_scaling_and_fixed_boundaries(self):
        mapping = self.make_map()
        v = mapping.u[1:-1] / mapping.q
        Jv = torch.autograd.functional.jacobian(mapping, v)
        Ju = torch.autograd.functional.jacobian(lambda u: mapping(u / mapping.q) * mapping.q, mapping.u[1:-1])
        torch.testing.assert_close(Jv, Ju, rtol=1e-12, atol=1e-12)
        full = mapping.full_u(v + 0.5)
        torch.testing.assert_close(full[[0, -1]], mapping.u[[0, -1]])

    def test_float32_adapter_matches_original_bridge(self):
        for transform in ("zscore", "log1p"):
            predictor = synthetic_predictor(transform)
            density = core.DifferentiableDensity(predictor, torch.float32)
            u = np.linspace(-0.1, 0.2, 8, dtype=np.float32)
            expected = predictor.predict(u, nd_heavy=0.08)
            actual = core.as_numpy(density(torch.tensor(u), 0.08))
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-8)

    def test_complex_weights_and_double_gradients(self):
        predictor = synthetic_predictor()
        original = predictor.model.fno_blocks[0].spectral.weight.detach()
        density = core.DifferentiableDensity(predictor)
        actual = density.model.fno_blocks[0].spectral.weight
        self.assertEqual(actual.dtype, torch.complex128)
        torch.testing.assert_close(actual, original.to(torch.complex128), rtol=0, atol=0)
        self.assertTrue(bool((actual.imag != 0).any()))
        u = torch.linspace(-0.1, 0.2, 8, dtype=torch.float64)
        jac = torch.autograd.functional.jacobian(lambda U: density(U, 0.08), u)
        self.assertTrue(bool(torch.isfinite(jac).all()))
        self.assertGreater(float(torch.linalg.norm(jac)), 0)

    def test_log1p_clamp_is_preserved(self):
        predictor = synthetic_predictor("log1p")
        predictor.stats["n_mean"] = -10
        density = core.DifferentiableDensity(predictor)
        u = torch.zeros(8, dtype=torch.float64)
        clipped, raw = density.forward_with_raw(u, 0.08)
        self.assertTrue(bool((raw < 0).all()))
        self.assertTrue(bool((clipped == 0).all()))

    def test_directions_and_case_selection_are_deterministic(self):
        d1 = core.make_directions(6, np.ones(6), 3, 123)
        d2 = core.make_directions(6, np.ones(6), 3, 123)
        for (_, a), (_, b) in zip(d1, d2):
            np.testing.assert_array_equal(a, b)
            self.assertAlmostEqual(np.max(np.abs(a)), 1)
        config = json.loads((cli.HERE / "config.json").read_text())
        self.assertEqual(len(cli.selected_cases(config)), 12)
        self.assertEqual(len(cli.selected_cases(config, full_grid=True)), 144)
        with self.assertRaises(ValueError):
            cli.selected_cases(config, ["0.067097:18", "0.067097:18"])

    def test_source_hash_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "source.py").write_text("# synthetic fixture\n", encoding="utf-8")
            config = {"records": ".", "source_sha256": {"source.py": "0"*64},
                      "checkpoint": "not-loaded.pt", "checkpoint_sha256": "0"*64}
            with self.assertRaisesRegex(ValueError, "Source/checkpoint changed"):
                cli.check_inputs(root, config, [])

    def test_completion_status_distinguishes_warnings_from_failures(self):
        self.assertEqual(cli.completion_status([{"status": "ok"}]), ("complete", 0))
        self.assertEqual(cli.completion_status([{"status": "ok"}, {"status": "review_required"}]), ("review_required", 2))
        self.assertEqual(cli.completion_status([{"status": "review_required"}, {"status": "failed"}]), ("failed", 1))
        self.assertEqual(cli.completion_status([]), ("failed", 1))

    def test_powershell_launcher_warning_and_failure_branches(self):
        powershell = shutil.which("pwsh") or shutil.which("powershell")
        if not powershell:
            self.skipTest("PowerShell is not installed")
        launcher = str(cli.HERE / "run_diagnostic.ps1").replace("'", "''")
        with tempfile.TemporaryDirectory() as directory:
            stub = Path(directory) / "synthetic_python_stub.ps1"
            for code in (0, 2, 1):
                stub.write_text(f"exit {code}\n", encoding="utf-8")
                stub_path = str(stub).replace("'", "''")
                command = (
                    f"try {{ & '{launcher}' -Python '{stub_path}'; "
                    f"if ($LASTEXITCODE -ne {code}) {{ exit 98 }}; exit 0 }} "
                    "catch { Write-Output $_.Exception.Message; exit 99 }"
                )
                completed = subprocess.run([powershell, "-NoProfile", "-Command", command],
                                           capture_output=True, text=True, errors="replace", timeout=30)
                self.assertEqual(completed.returncode, 99 if code == 1 else 0, completed.stdout + completed.stderr)
                if code == 2:
                    self.assertIn("completed with review flags", completed.stdout)
                if code == 1:
                    self.assertIn("failed or was interrupted", completed.stdout)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            marker = Path(directory) / "keep.txt"
            marker.write_text("unchanged", encoding="utf-8")
            with patch.object(cli, "check_inputs", return_value=[]), patch.object(cli, "load_case"):
                with self.assertRaises(FileExistsError):
                    cli.main(["--run", "--case", "0.067097:18", "--output", directory])
            self.assertEqual(marker.read_text(), "unchanged")
            self.assertEqual(len(list(Path(directory).iterdir())), 1)

    def test_mat_alignment_and_convergence_validation(self):
        from scipy.io import savemat
        case = {"ef_parameter": 0.067097, "bias_index": 18}
        data = {"u": np.zeros(8), "NX": np.full(8, 0.08), "u_history": np.zeros((8, 3)),
                "n_history": np.ones((8, 2)), "du_history": np.zeros((8, 2)),
                "E_f": 0.067097, "bias_index": 18, "bias_voltage": 0.17,
                "strategy_diagnostics": {"converged": 1, "iterations": 2, "tolerance": 1e-6,
                                         "final_residual": 0.0, "damping_history": [1.0, 0.5]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.mat"
            savemat(path, data)
            loaded = cli.load_case(path, case, PHYSICS)
            self.assertEqual(loaded["previous_u"].shape, (8,))
            data["strategy_diagnostics"]["converged"] = 0
            savemat(path, data)
            with self.assertRaisesRegex(ValueError, "not a finite converged"):
                cli.load_case(path, case, PHYSICS)

    def test_synthetic_end_to_end_diagnostic_and_output(self):
        predictor = synthetic_predictor()
        d32 = core.DifferentiableDensity(predictor, torch.float32)
        d64 = core.DifferentiableDensity(predictor)
        u = np.linspace(0.0, -0.1, 8)
        doping = np.full(8, 0.08)
        mapping = core.ClosedLoop(d64, u, doping, PHYSICS)
        n = predictor.predict(u, nd_heavy=0.08)
        v = torch.tensor(u[1:-1] / PHYSICS["q"])
        with torch.no_grad():
            v_next, _, du = mapping.update_from_density(v, torch.tensor(n))
        u_next = u.copy()
        u_next[1:-1] = core.as_numpy(v_next) * PHYSICS["q"]
        data = {"u": u_next, "doping": doping, "previous_u": u, "last_density": n,
                "last_du": np.r_[0, core.as_numpy(du), 0], "iterations": 2,
                "stored_residual": float(torch.max(torch.abs(v_next-v))), "bias_voltage": 0.17}
        config = json.loads((cli.HERE / "config.json").read_text())
        config.update({"physics": PHYSICS, "random_directions": 1, "radii_u_over_q": [1e-5]})
        case = {"case": "SYNTHETIC_ONLY", "ef_parameter": 0.067097, "bias_index": 18}
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory)
            metrics = cli.run_case(data, case, predictor, d32, d64, config, output)
            self.assertLess(metrics["analytic_jacobian_relative_error"], 1e-10)
            self.assertLess(metrics["fd_worst_direction_best_relative_error"], 1e-5)
            self.assertEqual(metrics["perturbations_failed"], 0)
            arrays = np.load(output / "jacobian_arrays.npz", allow_pickle=False)
            self.assertEqual(arrays["jacobian"].shape, (6, 6))
            arrays.close()
            self.assertTrue((output / "perturbations.csv").is_file())
            json.loads((output / "metrics.json").read_text())
            row = {**case, **metrics, "status": "ok"}
            cli.write_report(output, [row])
            cli.make_plot(output, [row])
            self.assertGreater((output / "stability_summary.png").stat().st_size, 1000)
            self.assertGreater((output / "stability_summary.pdf").stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
