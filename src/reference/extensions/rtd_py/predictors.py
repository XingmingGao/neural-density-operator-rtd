"""Load the four trained density surrogates and predict n(u) in solver units.

Mirrors n_operator_matlab_bridge.py (input channels [u, x/L, log10 Nd_heavy],
log1p inverse transform with clamp at 0).  Model classes are imported from the
original training sources in study/programs/offline_training_sources.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "study"
SRC = STUDY / "programs" / "offline_training_sources"
sys.path.insert(0, str(STUDY / "programs"))


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_mods = {}


def model_class(kind):
    kind = kind.lower()
    if kind not in _mods:
        if kind == "mlp":
            _mods[kind] = _load_module("train_mlp", SRC / "MLP" / "train_mlp_n_operator.py")
        elif kind == "fno":
            _mods[kind] = _load_module("train_fno", SRC / "FNO" / "train_fno_n_operator.py")
        elif kind == "unet":
            _mods[kind] = _load_module("train_unet", SRC / "U-Net" / "train_n_operator.py")
        elif kind == "deeponet":
            _mods[kind] = _load_module("train_deeponet", SRC / "DeepONet" / "train_deeponet_n_operator.py")
    m = _mods[kind]
    return {"mlp": "MLPDensityNet", "fno": "FNODensityNet", "unet": "UNet1D",
            "deeponet": "DeepONetDensityNet"}[kind], m


def build_model(cfg):
    name = str(cfg.get("model_type", cfg.get("name", ""))).lower()
    if "mlp" in name:
        cls_name, m = model_class("mlp")
        return getattr(m, cls_name)(int(cfg["in_channels"]), int(cfg["n_points"]), hidden=int(cfg["hidden"]),
                                    layers=int(cfg["layers"]), dropout=float(cfg.get("dropout", 0.0)))
    if "fno" in name:
        cls_name, m = model_class("fno")
        return getattr(m, cls_name)(in_channels=int(cfg["in_channels"]), n_points=int(cfg["n_points"]),
                                    width=int(cfg["width"]), modes=int(cfg["modes"]), blocks=int(cfg["blocks"]),
                                    dropout=float(cfg.get("dropout", 0.0)))
    if "deeponet" in name:
        cls_name, m = model_class("deeponet")
        return getattr(m, cls_name)(int(cfg["in_channels"]), int(cfg["n_points"]),
                                    branch_width=int(cfg["branch_width"]), branch_layers=int(cfg["branch_layers"]),
                                    trunk_width=int(cfg["trunk_width"]), trunk_layers=int(cfg["trunk_layers"]),
                                    latent_dim=int(cfg["latent_dim"]), dropout=float(cfg.get("dropout", 0.0)),
                                    coord_channel=int(cfg.get("coord_channel", 1)),
                                    branch_use_coord=bool(cfg.get("branch_use_coord", False)))
    cls_name, m = model_class("unet")
    return getattr(m, cls_name)(in_channels=int(cfg["in_channels"]), out_channels=int(cfg.get("out_channels", 1)),
                                base_channels=int(cfg["channels"]), depth=int(cfg["depth"]))


class Surrogate:
    def __init__(self, ckpt_path, device="cpu", dtype=torch.float32):
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.cfg = ck.get("model", ck.get("model_config"))
        self.stats = ck["stats"]
        self.input_names = ck.get("input_names") or ["u", "x_over_L", "log10_Nd_heavy"]
        self.model = build_model(self.cfg)
        self.model.load_state_dict(ck["model_state"], strict=True)
        self.model.eval().to(device)
        self.device = device
        self.dtype = dtype
        self.n_points = int(self.cfg.get("n_points", 136))
        self.calls = 0

    @classmethod
    def from_name(cls, name, **kw):
        folder = {"mlp": "MLP", "fno": "FNO", "unet": "U-Net", "deeponet": "DeepONet"}[name.lower()]
        return cls(STUDY / "data" / "models" / folder / "overall_best_n_operator_full.pt", **kw)

    def channels(self, U, nd_heavy):
        """U: [B, N] potentials (solver units). Returns [B, 3, N] float array."""
        st = self.stats
        U = np.atleast_2d(U).astype(np.float64)
        B, N = U.shape
        x = np.linspace(0.0, 1.0, N)
        lognd = (np.log10(max(float(nd_heavy), float(st.get("nd_heavy_floor", 1e-30))))
                 - float(st["nd_heavy_log_mean"])) / float(st["nd_heavy_log_std"])
        ch = []
        for name in self.input_names:
            if name == "u":
                ch.append((U - float(st["u_mean"])) / float(st["u_std"]))
            elif name == "x_over_L":
                ch.append(np.broadcast_to(x, (B, N)))
            elif name == "log10_Nd_heavy":
                ch.append(np.full((B, N), lognd))
            else:
                raise ValueError(name)
        return np.stack(ch, axis=1)

    def inverse(self, n_norm):
        st = self.stats
        nt = n_norm * float(st["n_std"]) + float(st["n_mean"])
        if st.get("n_transform", "zscore") == "log1p":
            return torch.clamp(torch.expm1(nt) * float(st["n_scale"]), min=0.0)
        return nt

    @torch.no_grad()
    def __call__(self, U, nd_heavy):
        single = np.ndim(U) == 1
        X = torch.as_tensor(self.channels(U, nd_heavy), dtype=self.dtype, device=self.device)
        y = self.model(X)[:, 0, :]
        n = self.inverse(y).double().cpu().numpy()
        self.calls += X.shape[0]
        return n[0] if single else n

    def raw_inverse_unclamped(self, U, nd_heavy):
        """Prediction before the clamp at zero (to detect negative densities)."""
        with torch.no_grad():
            X = torch.as_tensor(self.channels(U, nd_heavy), dtype=self.dtype, device=self.device)
            y = self.model(X)[:, 0, :]
            st = self.stats
            nt = y * float(st["n_std"]) + float(st["n_mean"])
            return (torch.expm1(nt) * float(st["n_scale"])).double().cpu().numpy()
