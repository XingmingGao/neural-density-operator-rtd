from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        groups = min(8, out_ch)
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=5, padding=2),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Conv1d(out_ch, out_ch, kernel_size=5, padding=2),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class UNet1D(nn.Module):
    def __init__(self, in_channels=2, out_channels=1, base_channels=32, depth=3):
        super().__init__()
        self.depth = depth

        enc = []
        skip_channels = []
        ch = in_channels
        for d in range(depth):
            out_ch = base_channels * (2 ** d)
            enc.append(ConvBlock(ch, out_ch))
            skip_channels.append(out_ch)
            ch = out_ch
        self.enc = nn.ModuleList(enc)
        self.pool = nn.AvgPool1d(2)

        self.bottleneck = ConvBlock(ch, ch * 2)
        ch = ch * 2

        up = []
        dec = []
        for d in reversed(range(depth)):
            skip_ch = skip_channels[d]
            up.append(nn.Conv1d(ch, skip_ch, kernel_size=1))
            dec.append(ConvBlock(skip_ch * 2, skip_ch))
            ch = skip_ch
        self.up = nn.ModuleList(up)
        self.dec = nn.ModuleList(dec)
        self.out = nn.Conv1d(ch, out_channels, kernel_size=1)

    def forward(self, x):
        original_len = x.shape[-1]
        pad_to = 2 ** self.depth
        pad = (pad_to - original_len % pad_to) % pad_to
        if pad:
            x = F.pad(x, (0, pad), mode="replicate")

        skips = []
        h = x
        for block in self.enc:
            h = block(h)
            skips.append(h)
            h = self.pool(h)

        h = self.bottleneck(h)

        for up, block, skip in zip(self.up, self.dec, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-1], mode="linear", align_corners=False)
            h = up(h)
            h = torch.cat([h, skip], dim=1)
            h = block(h)

        y = self.out(h)
        if pad:
            y = y[..., :original_len]
        return y


def _safe_torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


class DensityPredictor:
    def __init__(self, checkpoint_path, device="auto"):
        checkpoint_path = str(checkpoint_path)
        ckpt = _safe_torch_load(checkpoint_path)
        if "model_state" not in ckpt:
            raise ValueError("Use best_n_operator_full.pt, not only best_n_operator_unet1d.pt.")

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        model_cfg = ckpt.get("model", {})
        self.stats = ckpt["stats"]
        self.input_names = ckpt.get("input_names", None)
        if self.input_names is None:
            in_channels = int(model_cfg.get("in_channels", 2))
            if in_channels == 2:
                self.input_names = ["u", "x_over_L"]
            elif in_channels == 3:
                self.input_names = ["u", "x_over_L", "log10_Nd_heavy"]
            else:
                raise ValueError(
                    "Checkpoint does not contain input_names, and in_channels is not 2 or 3."
                )
        self.model = UNet1D(
            in_channels=int(model_cfg.get("in_channels", len(self.input_names))),
            out_channels=int(model_cfg.get("out_channels", 1)),
            base_channels=int(model_cfg.get("channels", 32)),
            depth=int(model_cfg.get("depth", 3)),
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state"], strict=True)
        self.model.eval()

    def _inverse_n_norm(self, n_norm):
        stats = self.stats
        n_trans = n_norm * float(stats["n_std"]) + float(stats["n_mean"])
        if stats.get("n_transform", "zscore") == "log1p":
            n = torch.expm1(n_trans) * float(stats["n_scale"])
            return torch.clamp(n, min=0.0)
        return n_trans

    def _normalized_input(self, u, nd_heavy=None, nx_profile=None, f0=None):
        u_np = np.asarray(u, dtype=np.float32).reshape(-1)
        n_points = u_np.shape[0]
        x_np = np.linspace(0.0, 1.0, n_points, dtype=np.float32)
        channels = []

        for name in self.input_names:
            if name == "u":
                ch = (u_np - float(self.stats["u_mean"])) / float(self.stats["u_std"])
            elif name == "x_over_L":
                ch = x_np
            elif name == "log10_Nd_heavy":
                if nd_heavy is None:
                    raise ValueError("This model requires nd_heavy, e.g. predictor.predict(u, NX[0]).")
                nd_value = float(np.asarray(nd_heavy, dtype=np.float64).reshape(-1)[0])
                nd_floor = float(self.stats.get("nd_heavy_floor", 1e-30))
                log_nd = np.log10(max(nd_value, nd_floor))
                ch_value = (
                    (log_nd - float(self.stats["nd_heavy_log_mean"]))
                    / float(self.stats["nd_heavy_log_std"])
                )
                ch = np.full(n_points, ch_value, dtype=np.float32)
            elif name == "log10_NX":
                if nx_profile is None:
                    raise ValueError("This model requires nx_profile for the log10_NX input channel.")
                nx_np = np.asarray(nx_profile, dtype=np.float32).reshape(-1)
                if nx_np.shape[0] != n_points:
                    raise ValueError("nx_profile must have the same length as u.")
                nx_floor = float(self.stats.get("nx_floor", 1e-30))
                log_nx = np.log10(np.maximum(nx_np, nx_floor))
                ch = (
                    (log_nx - float(self.stats["nx_log_mean"]))
                    / float(self.stats["nx_log_std"])
                ).astype(np.float32)
            elif name == "F0":
                if f0 is None:
                    raise ValueError("This model requires f0 for the F0 input channel.")
                f0_value = float(np.asarray(f0, dtype=np.float64).reshape(-1)[0])
                ch_value = (
                    (f0_value - float(self.stats["f0_mean"]))
                    / float(self.stats["f0_std"])
                )
                ch = np.full(n_points, ch_value, dtype=np.float32)
            else:
                raise ValueError(f"Unsupported input channel name: {name}")
            channels.append(np.asarray(ch, dtype=np.float32))

        return np.stack(channels, axis=0)[None, :, :]

    def predict(self, u, nd_heavy=None, nx_profile=None, f0=None):
        inp_np = self._normalized_input(u, nd_heavy=nd_heavy, nx_profile=nx_profile, f0=f0)
        inp = torch.from_numpy(inp_np).to(self.device)

        with torch.no_grad():
            n_norm = self.model(inp)
            n = self._inverse_n_norm(n_norm).detach().cpu().numpy()[0, 0]
        return n.astype(np.float64)

    def predict_batch(self, u_batch, nd_heavy=None, nx_profile=None, f0=None):
        u_np = np.asarray(u_batch, dtype=np.float32)
        if u_np.ndim == 1:
            return self.predict(u_np, nd_heavy=nd_heavy, nx_profile=nx_profile, f0=f0)[None, :]
        if u_np.ndim != 2:
            raise ValueError("u_batch must have shape [num_cases, num_points].")

        batches = []
        nd_values = None if nd_heavy is None else np.asarray(nd_heavy).reshape(-1)
        f0_values = None if f0 is None else np.asarray(f0).reshape(-1)
        nx_values = None if nx_profile is None else np.asarray(nx_profile)
        for i in range(u_np.shape[0]):
            nd_i = None if nd_values is None else nd_values[0 if nd_values.size == 1 else i]
            nx_i = None if nx_values is None else nx_values[0 if nx_values.ndim == 1 else i]
            f0_i = None if f0_values is None else f0_values[0 if f0_values.size == 1 else i]
            batches.append(
                self._normalized_input(u_np[i], nd_heavy=nd_i, nx_profile=nx_i, f0=f0_i)[0]
            )
        inp_np = np.stack(batches, axis=0)
        inp = torch.from_numpy(inp_np).to(self.device)

        with torch.no_grad():
            n_norm = self.model(inp)
            n = self._inverse_n_norm(n_norm).detach().cpu().numpy()[:, 0]
        return n.astype(np.float64)


def make_predictor(checkpoint_path, device="auto"):
    return DensityPredictor(checkpoint_path, device=device)
