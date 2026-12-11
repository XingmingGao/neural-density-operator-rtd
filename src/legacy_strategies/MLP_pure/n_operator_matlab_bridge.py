import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPDensityNet(nn.Module):
    def __init__(self, in_channels, n_points, hidden=512, layers=4, dropout=0.0):
        super().__init__()
        self.in_channels = int(in_channels)
        self.n_points = int(n_points)
        dims = [self.in_channels * self.n_points] + [int(hidden)] * max(int(layers), 1) + [self.n_points]
        modules = []
        for i in range(len(dims) - 2):
            modules.append(nn.Linear(dims[i], dims[i + 1]))
            modules.append(nn.GELU())
            if dropout > 0.0:
                modules.append(nn.Dropout(float(dropout)))
        modules.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*modules)

    def forward(self, x):
        return self.net(x.flatten(start_dim=1)).unsqueeze(1)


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
        self.depth = int(depth)
        enc = []
        skip_channels = []
        ch = int(in_channels)
        for d in range(self.depth):
            out_ch = int(base_channels) * (2 ** d)
            enc.append(ConvBlock(ch, out_ch))
            skip_channels.append(out_ch)
            ch = out_ch
        self.enc = nn.ModuleList(enc)
        self.pool = nn.AvgPool1d(2)
        self.bottleneck = ConvBlock(ch, ch * 2)
        ch = ch * 2
        up = []
        dec = []
        for d in reversed(range(self.depth)):
            skip_ch = skip_channels[d]
            up.append(nn.Conv1d(ch, skip_ch, kernel_size=1))
            dec.append(ConvBlock(skip_ch * 2, skip_ch))
            ch = skip_ch
        self.up = nn.ModuleList(up)
        self.dec = nn.ModuleList(dec)
        self.out = nn.Conv1d(ch, int(out_channels), kernel_size=1)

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
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location="cpu")
    except Exception:
        return torch.load(str(path), map_location="cpu", weights_only=False)


class DensityPredictor:
    def __init__(self, checkpoint_path, device="auto"):
        ckpt = _safe_torch_load(checkpoint_path)
        if "model_state" not in ckpt:
            raise ValueError("Use a full checkpoint containing model_state, stats, and model metadata.")

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.ckpt = ckpt
        self.stats = ckpt["stats"]
        self.model_cfg = ckpt.get("model", ckpt.get("model_config", {}))
        self.input_names = ckpt.get("input_names", None)
        if self.input_names is None:
            in_channels = int(self.model_cfg.get("in_channels", 2))
            self.input_names = ["u", "x_over_L"] if in_channels == 2 else ["u", "x_over_L", "log10_Nd_heavy"]

        self.model_type = str(self.model_cfg.get("model_type", self.model_cfg.get("name", "unet1d"))).lower()
        self.train_n_points = int(
            self.model_cfg.get(
                "n_points",
                self.model_cfg.get("num_points", self.model_cfg.get("grid_points", 0)),
            )
        )
        if self.train_n_points <= 0:
            first_weight = next(iter(ckpt["model_state"].values()))
            if first_weight.ndim == 2 and "mlp" in self.model_type:
                self.train_n_points = int(first_weight.shape[1] // max(len(self.input_names), 1))

        if "mlp" in self.model_type:
            self.model = MLPDensityNet(
                in_channels=int(self.model_cfg.get("in_channels", len(self.input_names))),
                n_points=int(self.model_cfg.get("n_points", self.train_n_points)),
                hidden=int(self.model_cfg.get("hidden", 512)),
                layers=int(self.model_cfg.get("layers", 4)),
                dropout=float(self.model_cfg.get("dropout", 0.0)),
            ).to(self.device)
            self.train_n_points = self.model.n_points
        else:
            self.model = UNet1D(
                in_channels=int(self.model_cfg.get("in_channels", len(self.input_names))),
                out_channels=int(self.model_cfg.get("out_channels", 1)),
                base_channels=int(self.model_cfg.get("channels", self.model_cfg.get("base_channels", 32))),
                depth=int(self.model_cfg.get("depth", 3)),
            ).to(self.device)

        self.model.load_state_dict(ckpt["model_state"], strict=True)
        self.model.eval()
        if self.train_n_points > 0:
            self.model_x = np.linspace(0.0, 1.0, self.train_n_points, dtype=np.float32)
        else:
            self.model_x = None

    def _inverse_n_norm(self, n_norm):
        stats = self.stats
        n_trans = n_norm * float(stats["n_std"]) + float(stats["n_mean"])
        if stats.get("n_transform", "zscore") == "log1p":
            n = torch.expm1(n_trans) * float(stats["n_scale"])
            return torch.clamp(n, min=0.0)
        return n_trans

    @staticmethod
    def _x_grid(n_points, x_over_l=None):
        if x_over_l is None:
            return np.linspace(0.0, 1.0, n_points, dtype=np.float32)
        x = np.asarray(x_over_l, dtype=np.float32).reshape(-1)
        if x.shape[0] != n_points:
            raise ValueError("x_over_L must have the same length as u.")
        if np.any(np.diff(x) <= 0):
            raise ValueError("x_over_L must be strictly increasing.")
        x0, x1 = float(x[0]), float(x[-1])
        if x1 <= x0:
            raise ValueError("x_over_L has invalid endpoints.")
        return ((x - x0) / (x1 - x0)).astype(np.float32)

    def _normalize_channels(self, u_model, x_model, nd_heavy=None, nx_profile=None, f0=None):
        channels = []
        for name in self.input_names:
            if name == "u":
                ch = (u_model - float(self.stats["u_mean"])) / float(self.stats["u_std"])
            elif name == "x_over_L":
                ch = x_model
            elif name == "log10_Nd_heavy":
                if nd_heavy is None:
                    raise ValueError("This model requires nd_heavy, e.g. predict_n_operator(u, NX(1)).")
                nd_value = float(np.asarray(nd_heavy, dtype=np.float64).reshape(-1)[0])
                nd_floor = float(self.stats.get("nd_heavy_floor", 1e-30))
                log_nd = np.log10(max(nd_value, nd_floor))
                ch_value = (log_nd - float(self.stats["nd_heavy_log_mean"])) / float(self.stats["nd_heavy_log_std"])
                ch = np.full_like(u_model, ch_value, dtype=np.float32)
            elif name == "log10_NX":
                if nx_profile is None:
                    raise ValueError("This model requires nx_profile.")
                nx_np = np.asarray(nx_profile, dtype=np.float32).reshape(-1)
                if nx_np.shape[0] != u_model.shape[0]:
                    nx_np = np.interp(x_model, np.linspace(0.0, 1.0, nx_np.shape[0]), nx_np).astype(np.float32)
                nx_floor = float(self.stats.get("nx_floor", 1e-30))
                log_nx = np.log10(np.maximum(nx_np, nx_floor))
                ch = ((log_nx - float(self.stats["nx_log_mean"])) / float(self.stats["nx_log_std"])).astype(np.float32)
            elif name == "F0":
                if f0 is None:
                    raise ValueError("This model requires f0.")
                f0_value = float(np.asarray(f0, dtype=np.float64).reshape(-1)[0])
                ch_value = (f0_value - float(self.stats["f0_mean"])) / float(self.stats["f0_std"])
                ch = np.full_like(u_model, ch_value, dtype=np.float32)
            else:
                raise ValueError(f"Unsupported input channel name: {name}")
            channels.append(np.asarray(ch, dtype=np.float32))
        return np.stack(channels, axis=0)[None, :, :]

    def predict(self, u, nd_heavy=None, x_over_L=None, nx_profile=None, f0=None):
        u_np = np.asarray(u, dtype=np.float32).reshape(-1)
        input_n = u_np.shape[0]
        input_x = self._x_grid(input_n, x_over_L)

        if "mlp" in self.model_type:
            if self.model_x is None:
                raise ValueError("MLP checkpoint does not contain training grid size.")
            u_model = np.interp(self.model_x, input_x, u_np).astype(np.float32)
            x_model = self.model_x
        else:
            u_model = u_np
            x_model = input_x

        inp_np = self._normalize_channels(
            u_model,
            x_model,
            nd_heavy=nd_heavy,
            nx_profile=nx_profile,
            f0=f0,
        )
        inp = torch.from_numpy(inp_np).to(self.device)
        with torch.no_grad():
            n_norm = self.model(inp)
            n_model = self._inverse_n_norm(n_norm).detach().cpu().numpy()[0, 0]

        if "mlp" in self.model_type and input_n != n_model.shape[0]:
            n_out = np.interp(input_x, self.model_x, n_model).astype(np.float64)
        else:
            n_out = n_model.astype(np.float64)
        return n_out


def make_predictor(checkpoint_path, device="auto"):
    return DensityPredictor(checkpoint_path, device=device)
