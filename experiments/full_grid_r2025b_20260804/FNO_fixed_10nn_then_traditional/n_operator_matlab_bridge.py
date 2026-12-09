import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.modes = int(modes)
        scale = 1.0 / max(1, self.in_channels * self.out_channels)
        weight = scale * torch.randn(self.in_channels, self.out_channels, self.modes, dtype=torch.cfloat)
        self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, n_points = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        n_freq = x_ft.shape[-1]
        modes = min(self.modes, n_freq)
        out_ft = torch.zeros(
            batch_size,
            self.out_channels,
            n_freq,
            dtype=torch.cfloat,
            device=x.device,
        )
        out_ft[:, :, :modes] = torch.einsum("bim,iom->bom", x_ft[:, :, :modes], self.weight[:, :, :modes])
        return torch.fft.irfft(out_ft, n=n_points, dim=-1)


class FNOBlock1d(nn.Module):
    def __init__(self, width: int, modes: int, dropout: float = 0.0):
        super().__init__()
        self.spectral = SpectralConv1d(width, width, modes)
        self.pointwise = nn.Conv1d(width, width, kernel_size=1)
        self.norm = nn.GroupNorm(min(8, width), width)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.spectral(x) + self.pointwise(x)
        y = self.norm(y)
        y = F.gelu(y)
        return self.dropout(y)


class FNODensityNet(nn.Module):
    def __init__(self, in_channels: int, n_points: int, width: int, modes: int, blocks: int, dropout: float = 0.0):
        super().__init__()
        self.in_channels = int(in_channels)
        self.n_points = int(n_points)
        self.width = int(width)
        self.modes = int(modes)
        self.blocks = int(blocks)
        self.lift = nn.Conv1d(self.in_channels, self.width, kernel_size=1)
        self.fno_blocks = nn.ModuleList([FNOBlock1d(self.width, self.modes, dropout) for _ in range(self.blocks)])
        self.proj = nn.Sequential(
            nn.Conv1d(self.width, self.width, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(self.width, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for block in self.fno_blocks:
            h = h + block(h)
        return self.proj(h)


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
            self.input_names = ["u", "x_over_L", "log10_Nd_heavy"]

        model_type = str(self.model_cfg.get("model_type", self.model_cfg.get("name", ""))).lower()
        if "fno" not in model_type:
            raise ValueError(f"Expected an FNO checkpoint, got model_type={model_type!r}.")

        self.train_n_points = int(self.model_cfg.get("n_points", self.model_cfg.get("num_points", 0)))
        self.model = FNODensityNet(
            in_channels=int(self.model_cfg.get("in_channels", len(self.input_names))),
            n_points=self.train_n_points,
            width=int(self.model_cfg.get("width", 64)),
            modes=int(self.model_cfg.get("modes", 16)),
            blocks=int(self.model_cfg.get("blocks", 4)),
            dropout=float(self.model_cfg.get("dropout", 0.0)),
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

    def _normalize_channels(self, u_model, x_model, nd_heavy=None):
        channels = []
        for name in self.input_names:
            if name == "u":
                ch = (u_model - float(self.stats["u_mean"])) / float(self.stats["u_std"])
            elif name == "x_over_L":
                ch = x_model
            elif name == "log10_Nd_heavy":
                if nd_heavy is None:
                    raise ValueError("This FNO model requires nd_heavy, e.g. predict_n_operator(u, NX(1)).")
                nd_value = float(np.asarray(nd_heavy, dtype=np.float64).reshape(-1)[0])
                nd_floor = float(self.stats.get("nd_heavy_floor", 1e-30))
                log_nd = np.log10(max(nd_value, nd_floor))
                ch_value = (log_nd - float(self.stats["nd_heavy_log_mean"])) / float(self.stats["nd_heavy_log_std"])
                ch = np.full_like(u_model, ch_value, dtype=np.float32)
            else:
                raise ValueError(f"Unsupported input channel name: {name}")
            channels.append(np.asarray(ch, dtype=np.float32))
        return np.stack(channels, axis=0)[None, :, :]

    def predict(self, u, nd_heavy=None, x_over_L=None):
        u_np = np.asarray(u, dtype=np.float32).reshape(-1)
        input_x = self._x_grid(u_np.shape[0], x_over_L)
        inp_np = self._normalize_channels(u_np, input_x, nd_heavy=nd_heavy)
        inp = torch.from_numpy(inp_np).to(self.device)
        with torch.no_grad():
            n_norm = self.model(inp)
            n_out = self._inverse_n_norm(n_norm).detach().cpu().numpy()[0, 0]
        return n_out.astype(np.float64)


def make_predictor(checkpoint_path, device="auto"):
    return DensityPredictor(checkpoint_path, device=device)
