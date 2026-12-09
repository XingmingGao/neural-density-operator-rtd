"""Differentiable FNO + Poisson update. Importing this file runs no experiment."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch import nn


def load_bridge(path: Path):
    spec = importlib.util.spec_from_file_location("stability_source_bridge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PrecisionSpectralConv(nn.Module):
    """Keep the original FFT operation, allowing complex128 accumulation."""

    def __init__(self, source, dtype):
        super().__init__()
        self.modes = source.modes
        self.out_channels = source.out_channels
        complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        self.weight = nn.Parameter(source.weight.detach().to(complex_dtype), requires_grad=False)

    def forward(self, x):
        x_ft = torch.fft.rfft(x, dim=-1)
        modes = min(self.modes, x_ft.shape[-1])
        out = x_ft.new_zeros(x.shape[0], self.out_channels, x_ft.shape[-1])
        out[:, :, :modes] = torch.einsum(
            "bim,iom->bom", x_ft[:, :, :modes], self.weight[:, :, :modes]
        )
        return torch.fft.irfft(out, n=x.shape[-1], dim=-1)


class DifferentiableDensity(nn.Module):
    def __init__(self, predictor, dtype=torch.float64):
        super().__init__()
        self.stats = dict(predictor.stats)
        self.input_names = list(predictor.input_names)
        if self.input_names != ["u", "x_over_L", "log10_Nd_heavy"]:
            raise ValueError(f"Unexpected input channels: {self.input_names}")
        if self.stats.get("n_transform", "zscore") not in {"zscore", "log1p"}:
            raise ValueError("Unsupported density transform")
        for key in ("u_std", "n_std", "nd_heavy_log_std"):
            if not np.isfinite(float(self.stats[key])) or float(self.stats[key]) <= 0:
                raise ValueError(f"Invalid normalizer {key}")
        if self.stats.get("n_transform") == "log1p" and float(self.stats["n_scale"]) <= 0:
            raise ValueError("Invalid log1p density scale")
        self.model = copy.deepcopy(predictor.model).cpu().eval()
        # Module.double() preserves complex tensors; explicitly promote FFT weights.
        if dtype == torch.float64:
            self.model.double()
        for block in self.model.fno_blocks:
            block.spectral = PrecisionSpectralConv(block.spectral, dtype)
        self.model.requires_grad_(False)
        self.n_points = int(predictor.train_n_points)
        self.dtype = dtype

    def forward_with_raw(self, u, nd_heavy):
        if u.ndim != 1 or u.numel() != self.n_points:
            raise ValueError("Potential has an unexpected grid shape")
        s = self.stats
        # Preserve the fixed coordinate/condition channels used by the float32 bridge.
        x = torch.as_tensor(np.linspace(0, 1, u.numel(), dtype=np.float32), dtype=u.dtype)
        log_nd = np.log10(max(float(nd_heavy), float(s.get("nd_heavy_floor", 1e-30))))
        nd_ch = np.float32((log_nd - float(s["nd_heavy_log_mean"])) / float(s["nd_heavy_log_std"]))
        channels = torch.stack((
            (u - float(s["u_mean"])) / float(s["u_std"]),
            x,
            torch.full_like(u, float(nd_ch)),
        ))[None]
        normalized = self.model(channels)[0, 0]
        raw = normalized * float(s["n_std"]) + float(s["n_mean"])
        if s.get("n_transform", "zscore") == "log1p":
            raw = torch.expm1(raw) * float(s["n_scale"])
            return raw.clamp(min=0), raw
        return raw, raw

    def forward(self, u, nd_heavy):
        return self.forward_with_raw(u, nd_heavy)[0]


def poisson_matrix(epsilon_edges, dx):
    """N nodes have N-1 edges and N-2 free (Dirichlet) unknowns."""
    edges = torch.as_tensor(epsilon_edges, dtype=torch.float64)
    if edges.ndim != 1 or edges.numel() < 3 or bool((edges <= 0).any()) or dx <= 0:
        raise ValueError("Invalid permittivity edges or spacing")
    diagonal = -(edges[:-1] + edges[1:]) / dx**2
    off = edges[1:-1] / dx**2
    return torch.diag(diagonal) + torch.diag(off, 1) + torch.diag(off, -1)


class ClosedLoop:
    """Terminal alpha=0.5 map in v=U/q, with both boundary values fixed."""

    def __init__(self, density, u, doping, physics):
        self.density = density
        self.u = torch.as_tensor(u, dtype=torch.float64)
        self.doping = torch.as_tensor(doping, dtype=torch.float64)
        if self.u.shape != self.doping.shape or self.u.ndim != 1:
            raise ValueError("u and doping must be equally sized vectors")
        self.q = float(physics["q"])
        self.alpha = float(physics["alpha"])
        self.beta = self.q**2 / (float(physics["k_b"]) * float(physics["temperature"]))
        eps = float(physics["epsilon_0"]) * float(physics["epsilon_r"])
        self.A = poisson_matrix(np.full(self.u.numel() - 1, eps), float(physics["dx"]))
        self.boundary = torch.zeros(self.u.numel() - 2, dtype=torch.float64)
        self.boundary[0] = eps / float(physics["dx"])**2 * self.u[0]
        self.boundary[-1] = eps / float(physics["dx"])**2 * self.u[-1]
        self.nd_heavy = float(self.doping[0])

    def full_u(self, v):
        return torch.cat((self.u[:1], self.q * v, self.u[-1:]))

    def density_at(self, v):
        return self.density(self.full_u(v), self.nd_heavy)

    def update_from_density(self, v, density):
        n = density[1:-1]
        residual = self.A @ (self.q * v) + self.q**2 * (n - self.doping[1:-1]) + self.boundary
        B = self.A - self.beta * torch.diag(n)
        du = torch.linalg.solve(B, residual)
        return v - self.alpha * du / self.q, B, du

    def components(self, v):
        density = self.density_at(v)
        result, B, du = self.update_from_density(v, density)
        return result, B, du, density

    def __call__(self, v):
        return self.components(v)[0]

    def analytic_jacobian(self, v):
        _, B, du, _ = self.components(v)
        density_jac_v = torch.autograd.functional.jacobian(
            lambda value: self.density_at(value)[1:-1], v, vectorize=False
        )
        # d(B^-1 R) = B^-1(dR - dB B^-1 R); do not freeze B(n).
        row_factors = self.q**2 + self.beta * du
        rhs = self.A + row_factors[:, None] * density_jac_v / self.q
        identity = torch.eye(v.numel(), dtype=v.dtype)
        return identity - self.alpha * torch.linalg.solve(B, rhs), density_jac_v


def as_numpy(value):
    return value.detach().cpu().numpy()


def relative_error(actual, reference):
    a, b = np.asarray(actual), np.asarray(reference)
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


def jacobian_diagnostics(mapping, v):
    jac = torch.autograd.functional.jacobian(mapping, v, vectorize=False)
    analytic, density_jac = mapping.analytic_jacobian(v)
    if not bool(torch.isfinite(jac).all() and torch.isfinite(analytic).all()):
        raise FloatingPointError("Non-finite Jacobian")
    J = as_numpy(jac)
    _, singular, vh = np.linalg.svd(J, full_matrices=False)
    eigenvalues = np.linalg.eigvals(J)
    output, B, du, density = mapping.components(v)
    b_singular = np.linalg.svd(as_numpy(B), compute_uv=False)
    metrics = {
        "jacobian_norm_2": float(singular[0]),
        "jacobian_norm_inf": float(np.linalg.norm(J, ord=np.inf)),
        "spectral_radius": float(np.max(np.abs(eigenvalues))),
        "B_sigma_min": float(b_singular[-1]),
        "B_condition_2": float(b_singular[0] / b_singular[-1]),
        "B_inverse_norm_2": float(1 / b_singular[-1]),
        "analytic_jacobian_relative_error": relative_error(as_numpy(analytic), J),
        "center_step_residual_u_over_q": float(torch.max(torch.abs(output - v))),
        "density_min": float(density.min()),
        "negative_density_count": int((density < 0).sum()),
        "density_jacobian_norm_2_per_u_over_q": float(np.linalg.norm(as_numpy(density_jac), ord=2)),
    }
    arrays = {"jacobian": J, "jacobian_analytic": as_numpy(analytic),
              "density_jacobian_v": as_numpy(density_jac), "B": as_numpy(B),
              "eigenvalues": eigenvalues, "singular_values": singular,
              "leading_right_singular_vector": vh[0], "v_center": as_numpy(v),
              "v_next": as_numpy(output), "density": as_numpy(density), "du": as_numpy(du)}
    return metrics, arrays


def make_directions(n, leading, count, seed):
    rng = np.random.default_rng(seed)
    directions = [("leading_singular", np.asarray(leading))]
    x = np.arange(1, n + 1) / (n + 1)
    directions += [(f"sine_{mode}", np.sin(mode * np.pi * x)) for mode in (1, 2, 4)]
    directions += [(f"random_{i:02d}", rng.normal(size=n)) for i in range(count)]
    return [(name, d / np.max(np.abs(d))) for name, d in directions]


def finite_difference_checks(mapping, v, J, steps, directions):
    rows = []
    with torch.no_grad():
        for name, direction in directions:
            d = torch.as_tensor(direction, dtype=v.dtype)
            target = J @ direction
            for h in steps:
                approximation = as_numpy((mapping(v + h*d) - mapping(v - h*d)) / (2*h))
                rows.append({"direction": name, "h_u_over_q": h,
                             "absolute_error_2": float(np.linalg.norm(approximation - target)),
                             "relative_error": relative_error(approximation, target)})
    return rows


def perturbation_checks(mapping, v, J, radii, directions, clamp_enabled):
    rows = []
    with torch.no_grad():
        center = mapping(v)
        center_n = mapping.density_at(v)
        for name, direction in directions:
            for radius in radii:
                for sign in (-1, 1):
                    row = {"direction": name, "radius_inf_u_over_q": radius, "sign": sign}
                    try:
                        delta = torch.as_tensor(sign * radius * direction, dtype=v.dtype)
                        result, B, _, n = mapping.components(v + delta)
                        if not bool(torch.isfinite(result).all() and torch.isfinite(n).all()):
                            raise FloatingPointError("Non-finite perturbed update/density")
                        difference = as_numpy(result - center)
                        delta_np = as_numpy(delta)
                        remainder = difference - J @ delta_np
                        sigma = np.linalg.svd(as_numpy(B), compute_uv=False)
                        row.update({"status": "ok", "gain_2": float(np.linalg.norm(difference) / np.linalg.norm(delta_np)),
                                    "gain_inf": float(np.max(np.abs(difference)) / radius),
                                    "linearization_remainder_2": float(np.linalg.norm(remainder)),
                                    "remainder_over_delta_2_squared": float(np.linalg.norm(remainder) / np.linalg.norm(delta_np)**2),
                                    "B_sigma_min": float(sigma[-1]), "B_condition_2": float(sigma[0] / sigma[-1]),
                                    "density_min": float(n.min()), "negative_density_count": int((n < 0).sum()),
                                    "clamp_active_set_changes": int(((n == 0) != (center_n == 0)).sum()) if clamp_enabled else 0})
                    except (RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
                        row.update({"status": "failed", "error": str(exc)})
                    rows.append(row)
    return rows
