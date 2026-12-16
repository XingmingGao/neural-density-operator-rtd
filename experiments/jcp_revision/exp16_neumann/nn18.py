"""Grid-independent inference; use the verified weights and architecture unchanged."""
import numpy as np
import torch
from nn16 import Predictor


class GridPredictor(Predictor):
    def __init__(self, job):
        if job not in ("FNO_50", "C_50", "UNet_50"):
            raise ValueError("fixed-grid or unregistered model")
        super().__init__(job)

    @torch.inference_mode()
    def raw(self, X):
        x = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        if x.ndim != 3 or x.shape[1] != 5 or x.shape[2] not in (136, 271):
            raise ValueError("expected (batch, 5, 136 or 271)")
        assert (x[:, 0, 0] == 0).all()
        return self.net(x)[:, 0].double().numpy().copy()
