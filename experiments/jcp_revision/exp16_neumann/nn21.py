"""Input derivatives of a loaded predictor in standardized network coordinates.

The two input blocks returned here are derivatives with respect to the
normalized potential and the normalized left reservoir channel. MATLAB
performs all physical variable transformations and matrix diagnostics.
"""
import torch
import numpy as np
from nn17 import smooth


def raw_jacobian(model, data):
    x = torch.as_tensor(np.asarray(data).reshape(5, 136), dtype=torch.float32)
    assert x[0, 0] == 0 and not model.net.training

    def forward(v):
        y = model.net(v.unsqueeze(0))[0, 0]
        if getattr(model, "positive", False):
            st = model.st
            y = (smooth(y, st).double() - st["nmean"]) / st["nstd"]
        return y

    # Avoid differentiating the clipped physical density in Python. MATLAB
    # applies its own projection with the exact masks used in the solve.
    with torch.enable_grad():
        a = torch.func.jacrev(forward, chunk_size=16)(x)
    return a[:, [0, 3], :].reshape(136, 272).detach().double().numpy().copy()
