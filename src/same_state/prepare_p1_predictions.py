from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.io import loadmat, savemat


P1_ROOT = Path(__file__).resolve().parents[1]
CODE = P1_ROOT / "code"
INTERMEDIATE = P1_ROOT / "intermediate"
TABLES = P1_ROOT / "tables"
REPORTS = P1_ROOT / "reports"
TRADITIONAL = P1_ROOT.parent / "raw" / "strategies" / "traditional"

MODEL_SPECS = [
    {
        "name": "MLP historical closed-loop",
        "bridge": CODE / "mlp" / "n_operator_matlab_bridge.py",
        "checkpoint": (
            P1_ROOT / "checkpoints" / "mlp_historical" / "best_n_operator_full.pt"
        ),
        "sha256": (
            "0962AF7F19459E089E9E01419809D7DDBF0D7877CB4DA513CE2D01ED54D468BD"
        ),
    },
    {
        "name": "MLP offline-best",
        "bridge": CODE / "mlp" / "n_operator_matlab_bridge.py",
        "checkpoint": (
            P1_ROOT
            / "checkpoints"
            / "mlp_offline_best"
            / "overall_best_n_operator_full.pt"
        ),
        "sha256": (
            "583303558699AA7A3C3FBABC2427771BB77026C98E830A331358E1ABCB38FD01"
        ),
    },
    {
        "name": "FNO offline-best",
        "bridge": CODE / "fno" / "n_operator_matlab_bridge.py",
        "checkpoint": (
            P1_ROOT
            / "checkpoints"
            / "fno_offline_best"
            / "overall_best_n_operator_full.pt"
        ),
        "sha256": (
            "29E22160B651A0C44625C8CA7802BDE96C623B1EF00F6E99C1A393BA70EE4203"
        ),
    },
]
EF_VALUES = (0.023953, 0.067097, 0.098348, 0.123456)
BIAS_INDICES = (1, 10, 18, 27, 36)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().upper()


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import bridge: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def scalar(value: Any, default: float = float("nan")) -> float:
    array = np.asarray(value)
    if array.size != 1:
        return default
    try:
        return float(np.real(array.reshape(-1)[0]))
    except Exception:
        return default


def history(value: Any, n_points: int) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim == 1:
        return array.reshape(n_points, 1)
    if array.shape[0] == n_points:
        return array
    if array.shape[1] == n_points:
        return array.T
    raise ValueError(f"Unexpected history shape {array.shape}")


def find_case(ef: float, bias_index: int) -> Path:
    folder = TRADITIONAL / f"Ef{ef:.6f}_IV"
    path = folder / f"NT1_Ef{ef:.6f}_outputuv{bias_index}.mat"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def select_indices(eligible_count: int) -> np.ndarray:
    if eligible_count <= 0:
        return np.asarray([], dtype=int)
    last = eligible_count - 1
    indices = np.rint(np.linspace(0, last, 5)).astype(int)
    return np.unique(indices)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    for path in (INTERMEDIATE, TABLES, REPORTS):
        path.mkdir(parents=True, exist_ok=True)
    if list(INTERMEDIATE.glob("predictions_*.mat")):
        raise RuntimeError(
            f"Prediction output directory is not empty: {INTERMEDIATE}"
        )

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictors = []
    for index, model in enumerate(MODEL_SPECS):
        actual = sha256(model["checkpoint"])
        if actual != model["sha256"]:
            raise RuntimeError(
                f"Checkpoint hash mismatch for {model['name']}: {actual}"
            )
        module = import_module(model["bridge"], f"p1_bridge_{index}")
        predictor = module.make_predictor(model["checkpoint"], device)
        predictors.append(predictor)
        print(f"Loaded {model['name']} on {device}: {actual}")

    selection_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    total_model_state_probes = 0
    for ef in EF_VALUES:
        for bias_index in BIAS_INDICES:
            source = find_case(ef, bias_index)
            data = loadmat(source, simplify_cells=True)
            diagnostics = data["strategy_diagnostics"]
            u_final = np.asarray(data["u"], dtype=float).reshape(-1)
            n_points = u_final.size
            u_history = history(data["u_history"], n_points)
            n_history = history(data["n_history"], n_points)
            du_history = history(data["du_history"], n_points)
            damping = np.asarray(
                diagnostics["damping_history"], dtype=float
            ).reshape(-1)
            eligible_count = min(
                n_history.shape[1] - 1,
                du_history.shape[1] - 1,
                damping.size - 1,
                u_history.shape[1] - 2,
            )
            indices = select_indices(eligible_count)
            if indices.size < 5:
                failures.append(
                    {
                        "ef": ef,
                        "bias_index": bias_index,
                        "reason": (
                            f"Only {indices.size} unique states from "
                            f"{eligible_count} eligible positions"
                        ),
                    }
                )
            nd_heavy = scalar(
                diagnostics.get(
                    "NX_left", np.asarray(data["NX"]).reshape(-1)[0]
                )
            )
            u_states = u_history[:, indices]
            n_reference = n_history[:, indices]
            predictions = np.empty(
                (n_points, indices.size, len(MODEL_SPECS)),
                dtype=np.float64,
            )
            for model_index, (model, predictor) in enumerate(
                zip(MODEL_SPECS, predictors)
            ):
                for state_index, column in enumerate(indices):
                    prediction = np.asarray(
                        predictor.predict(
                            u_history[:, column], nd_heavy=nd_heavy
                        ),
                        dtype=float,
                    ).reshape(-1)
                    if (
                        prediction.size != n_points
                        or not np.all(np.isfinite(prediction))
                    ):
                        raise RuntimeError(
                            f"Non-finite prediction: Ef={ef}, bias={bias_index}, "
                            f"state={column + 1}, model={model['name']}"
                        )
                    predictions[:, state_index, model_index] = prediction
                    total_model_state_probes += 1

            output = INTERMEDIATE / (
                f"predictions_Ef{ef:.6f}_bias{bias_index:02d}.mat"
            )
            source_hash = sha256(source)
            savemat(
                output,
                {
                    "Ef": ef,
                    "bias_index": bias_index,
                    "bias_voltage": scalar(data.get("bias_voltage")),
                    "nd_heavy": nd_heavy,
                    "source_mat": str(source),
                    "source_mat_sha256": source_hash,
                    "state_columns_1based": indices + 1,
                    "normalized_state_position": (
                        indices / max(eligible_count - 1, 1)
                    ),
                    "u_states": u_states,
                    "n_traditional": n_reference,
                    "u_next_stored": u_history[:, indices + 1],
                    "du_current_stored": du_history[:, indices],
                    "du_next_stored": du_history[:, indices + 1],
                    "alpha_current": damping[indices],
                    "alpha_next": damping[indices + 1],
                    "n_predictions": predictions,
                    "model_names": np.asarray(
                        [model["name"] for model in MODEL_SPECS],
                        dtype=object,
                    ),
                    "checkpoint_paths": np.asarray(
                        [str(model["checkpoint"]) for model in MODEL_SPECS],
                        dtype=object,
                    ),
                    "checkpoint_sha256": np.asarray(
                        [model["sha256"] for model in MODEL_SPECS],
                        dtype=object,
                    ),
                },
                do_compression=True,
            )
            for state_order, column in enumerate(indices, start=1):
                selection_rows.append(
                    {
                        "ef": ef,
                        "bias_index": bias_index,
                        "bias_voltage": scalar(data.get("bias_voltage")),
                        "state_order": state_order,
                        "state_column_1based": int(column + 1),
                        "normalized_state_position": float(
                            column / max(eligible_count - 1, 1)
                        ),
                        "eligible_state_count": eligible_count,
                        "source_mat": str(source),
                        "source_mat_sha256": source_hash,
                        "prediction_mat": str(output),
                    }
                )
            print(
                f"Prepared Ef={ef:.6f}, bias={bias_index:02d}, "
                f"states={indices.size}"
            )

    write_csv(TABLES / "p1_selection_manifest.csv", selection_rows)
    metadata = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device": device,
        "conditions": len(EF_VALUES) * len(BIAS_INDICES),
        "selected_states": len(selection_rows),
        "model_state_probes": total_model_state_probes,
        "models": [
            {
                "name": model["name"],
                "checkpoint": str(model["checkpoint"]),
                "sha256": model["sha256"],
            }
            for model in MODEL_SPECS
        ],
        "selection_failures": failures,
        "training_runs": 0,
        "closed_loop_strategy_runs": 0,
    }
    (REPORTS / "p1_prediction_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    print(metadata)
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
