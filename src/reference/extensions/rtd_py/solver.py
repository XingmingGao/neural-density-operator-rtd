"""Python port of the MATLAB RTD Poisson-Schrodinger solver used in the paper.

Ported from study/experiments/full_grid_r2025b_20260804/traditional/
(dlmd.m, dznd_k.m, taizsysimpson_k.m, sequation.m, sequationrl.m,
sequation2.m, gummel.m, func.m).  Internal units follow the MATLAB code:
length nm, mass 1e-31 kg, energy 1e-19 J.  Note: as in the MATLAB driver,
E_f is passed in internal energy units (it is NOT multiplied by ev).

The adaptive Simpson rule is evaluated breadth-first instead of depth-first;
each node's accept/refine decision is local, so the accepted node set is
identical and results differ only by floating-point summation order.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

H_BAR = 1.05467
EV = 1.60218
Q = 1.60218
ME = 9.10938
K_B = 1.380650524e-4
T_K = 300.0
EPS0 = 0.08854187817
KT = K_B * T_K


@dataclass
class Device:
    bcxs: int = 1
    L: float = 135.0
    barrier: float = 0.3          # eV
    mass_rel: float = 0.067
    eps_rel: float = 11.4
    E_max: complex = (0.5 + 1e-10j) * EV
    # derived
    J: int = field(init=False)
    dx: float = field(init=False)

    def __post_init__(self):
        bc = self.bcxs
        self.dx = 1.0 / bc
        self.J = int(round(135 * bc))
        J = self.J
        J1, J2, J3, J4 = 60 * bc + 1, 65 * bc + 1, 70 * bc + 1, 75 * bc + 1
        self.JJ1, self.JJ2 = 50 * bc + 1, 85 * bc + 1
        self.m = self.mass_rel * ME * np.ones(J)
        self.m1 = self.m2 = self.mass_rel * ME
        self.varepsilon = self.eps_rel * EPS0 * np.ones(J + 1)
        sl = self.barrier
        j1 = np.arange(1, J + 2)  # MATLAB 1-based node index
        V = np.where(((j1 < J2) & (j1 > J1)) | ((j1 < J4) & (j1 > J3)), sl * EV, 0.0)
        VL = V.copy(); VR = V.copy()
        VL[J1 - 1] = 0.0;    VR[J1 - 1] = sl * EV
        VL[J2 - 1] = sl * EV; VR[J2 - 1] = 0.0
        VL[J3 - 1] = 0.0;    VR[J3 - 1] = sl * EV
        VL[J4 - 1] = sl * EV; VR[J4 - 1] = 0.0
        self.VL0, self.VR0 = VL, VR
        self.b = np.arange(1, J + 1) * self.dx
        self.A = self._poisson_matrix()

    def _poisson_matrix(self):
        J, e, dx = self.J, self.varepsilon, self.dx
        n = J - 1
        lower = e[1:n] / dx**2          # A(j,j-1)=eps(j)   (1-based j=2..J-1)
        upper = e[1:n] / dx**2          # A(j,j+1)=eps(j+1) (1-based j=1..J-2)
        diag = -(e[0:n] + e[1:n + 1]) / dx**2
        return diag, lower, upper

    def doping(self, F0):
        j1 = np.arange(1, self.J + 2)
        return np.where((j1 < self.JJ1) | (j1 > self.JJ2), F0, 1e-3 * F0)

    def bias_increment(self, dV=0.01):
        """MATLAB u1: incremental linear-bias potential for one 0.01 V step."""
        j1 = np.arange(1, self.J + 2)
        JJ1, JJ2 = self.JJ1, self.JJ2
        u1 = np.where((j1 < JJ2) & (j1 > JJ1), -dV * Q * (j1 - JJ1 - 1) / (JJ2 - JJ1 - 1), 0.0)
        u1 = np.where(j1 >= JJ2, -dV * Q, u1)
        return u1


# ---------------------------------------------------------------- transfer matrices
def _ldiv(a11, a12, a21, a22, b11, b12, b21, b22):
    det = a11 * a22 - a12 * a21
    return ((a22 * b11 - a12 * b21) / det, (a22 * b12 - a12 * b22) / det,
            (-a21 * b11 + a11 * b21) / det, (-a21 * b12 + a11 * b22) / det)


def _solve(a11, a12, a21, a22, y1, y2):
    det = a11 * a22 - a12 * a21
    return (a22 * y1 - a12 * y2) / det, (-a21 * y1 + a11 * y2) / det


def _cell_matrices(dev, E, VR, VL, mode):
    """Return M11..M22 arrays of shape [K, J+1] for energies E (shape [K]).

    mode: 'left' (sequation), 'right' (sequationrl), 'trans' (sequation2)."""
    J, m, b, m1, m2 = dev.J, dev.m, dev.b, dev.m1, dev.m2
    E = np.asarray(E, dtype=complex)[:, None]
    kf = np.sqrt(2 * m[None, :] * (E - (VL[1:J + 1] + VR[0:J])[None, :] / 2)) / H_BAR
    if mode == 'right':
        kN = np.sqrt(2 * m1 * E[:, 0]) / H_BAR
        k0 = np.sqrt(2 * m2 * (E[:, 0] - VR[-1])) / H_BAR
        k = kf[:, ::-1]
    else:
        k0 = np.sqrt(2 * m1 * E[:, 0]) / H_BAR
        kN = np.sqrt(2 * m2 * (E[:, 0] - VR[-1])) / H_BAR
        k = kf
    K = E.shape[0]
    M = [np.empty((K, J + 1), dtype=complex) for _ in range(4)]
    # j = 1
    if mode == 'left':
        a = (1, 1, 1j * k0 / m1, -1j * k0 / m1); c = (1, 1, 1j * k[:, 0] / m[0], -1j * k[:, 0] / m[0])
    else:
        a = (1, 1, 1j * k0, -1j * k0); c = (1, 1, 1j * k[:, 0], -1j * k[:, 0])
    r = _ldiv(*[np.broadcast_to(x, (K,)) for x in a], *[np.broadcast_to(x, (K,)) for x in c])
    for i in range(4):
        M[i][:, 0] = r[i]
    # interior j = 2..J  (0-based column jj = 1..J-1)
    kl = k[:, 0:J - 1]; kr = k[:, 1:J]; bb = b[0:J - 1][None, :]
    pl, pli = np.exp(1j * kl * bb), np.exp(-1j * kl * bb)
    pr, pri = np.exp(1j * kr * bb), np.exp(-1j * kr * bb)
    if mode == 'right':
        ml = m[::-1][0:J - 1][None, :]   # m(J+2-j), j=2..J -> m(J..2)
        mr = m[::-1][1:J][None, :]       # m(J+1-j)
    else:
        ml = m[0:J - 1][None, :]; mr = m[1:J][None, :]
    r = _ldiv(pl, pli, 1j * kl * pl / ml, -1j * kl * pli / ml,
              pr, pri, 1j * kr * pr / mr, -1j * kr * pri / mr)
    for i in range(4):
        M[i][:, 1:J] = r[i]
    # j = J+1
    kl = k[:, J - 1]; bJ = b[J - 1]
    pl, pli = np.exp(1j * kl * bJ), np.exp(-1j * kl * bJ)
    pr, pri = np.exp(1j * kN * bJ), np.exp(-1j * kN * bJ)
    if mode == 'left':
        r = _ldiv(pl, pli, 1j * kl * pl / m[J - 1], -1j * kl * pli / m[J - 1],
                  pr, pri, 1j * kN * pr / m2, -1j * kN * pri / m2)
    else:
        r = _ldiv(pl, pli, 1j * kl * pl, -1j * kl * pli, pr, pri, 1j * kN * pr, -1j * kN * pri)
    for i in range(4):
        M[i][:, J] = r[i]
    return M, k, kN


def _product(M):
    K, nM = M[0].shape
    s11 = np.ones(K, complex); s12 = np.zeros(K, complex); s21 = np.zeros(K, complex); s22 = np.ones(K, complex)
    for j in range(nM):
        t11 = s11 * M[0][:, j] + s12 * M[2][:, j]
        t12 = s11 * M[1][:, j] + s12 * M[3][:, j]
        t21 = s21 * M[0][:, j] + s22 * M[2][:, j]
        t22 = s21 * M[1][:, j] + s22 * M[3][:, j]
        s11, s12, s21, s22 = t11, t12, t21, t22
    return s11, s12, s21, s22


def wavefunction(dev, E, VR, VL, mode):
    """|psi|^2-ready complex wave functions, shape [K, J+1] (sequation / sequationrl)."""
    J, b = dev.J, dev.b
    M, k, kN = _cell_matrices(dev, E, VR, VL, mode)
    M11, M12, M21, M22 = M
    s11, _, s21, _ = _product(M)
    T = 1 / s11
    R = s21 * T
    K = T.shape[0]
    A1 = np.empty((K, J), complex); B1 = np.empty((K, J), complex)
    A2 = np.empty((K, J), complex); B2 = np.empty((K, J), complex)
    A1[:, 0], B1[:, 0] = _solve(M11[:, 0], M12[:, 0], M21[:, 0], M22[:, 0], np.ones(K), R)
    for j in range(1, J):
        A1[:, j], B1[:, j] = _solve(M11[:, j], M12[:, j], M21[:, j], M22[:, j], A1[:, j - 1], B1[:, j - 1])
    A2[:, J - 1] = M11[:, J] * T
    B2[:, J - 1] = M21[:, J] * T
    for jj in range(2, J + 1):           # MATLAB j = 2..J
        idx = J + 2 - jj                 # 1-based matrix index
        i0 = idx - 1
        A2[:, J - jj] = M11[:, i0] * A2[:, J + 1 - jj] + M12[:, i0] * B2[:, J + 1 - jj]
        B2[:, J - jj] = M21[:, i0] * A2[:, J + 1 - jj] + M22[:, i0] * B2[:, J + 1 - jj]
    t11, t12 = _solve(M11[:, J], M12[:, J], M21[:, J], M22[:, J], A2[:, J - 1], B2[:, J - 1])
    t21 = M11[:, 0] * A2[:, 0] + M12[:, 0] * B2[:, 0]
    t22 = M21[:, 0] * A2[:, 0] + M22[:, 0] * B2[:, 0]
    t31, t32 = _solve(M11[:, J], M12[:, J], M21[:, J], M22[:, J], A1[:, J - 1], B1[:, J - 1])
    t41 = M11[:, 0] * A1[:, 0] + M12[:, 0] * B1[:, 0]
    t42 = M21[:, 0] * A1[:, 0] + M22[:, 0] * B1[:, 0]
    e1 = abs(t31 - T)**2 + abs(t32)**2 + abs(t41 - 1)**2 + abs(t42 - R)**2
    e2 = abs(t11 - T)**2 + abs(t12)**2 + abs(t21 - 1)**2 + abs(t22 - R)**2
    use1 = (e1 < e2)[:, None]
    A = np.where(use1, A1, A2); B = np.where(use1, B1, B2)
    psi = np.empty((K, J + 1), complex)
    psi[:, 0] = (1 + R + A[:, 0] + B[:, 0]) / 2
    kl = k[:, 0:J - 1]; kr = k[:, 1:J]; bb = b[0:J - 1][None, :]
    psi[:, 1:J] = (A[:, 0:J - 1] * np.exp(1j * kl * bb) + B[:, 0:J - 1] * np.exp(-1j * kl * bb)
                   + A[:, 1:J] * np.exp(1j * kr * bb) + B[:, 1:J] * np.exp(-1j * kr * bb)) / 2
    bJ = b[J - 1]
    psi[:, J] = (A[:, J - 1] * np.exp(1j * k[:, J - 1] * bJ) + B[:, J - 1] * np.exp(-1j * k[:, J - 1] * bJ)
                 + T * np.exp(1j * kN * bJ)) / 2
    if mode == 'right':
        psi = psi[:, ::-1]
    return psi


def transmission(dev, E, VR, VL):
    M, _, _ = _cell_matrices(dev, E, VR, VL, 'trans')
    s11, _, _, _ = _product(M)
    return abs(1 / s11)**2


# ---------------------------------------------------------------- density
def _integrand(dev, kpts, VR, VL, V_L, E_f, m1):
    """density_integrand_k for an array of (complex) k; returns [K, J+1]."""
    kpts = np.asarray(kpts, complex)
    out = np.zeros((kpts.size, dev.J + 1), complex)
    E = kpts * kpts * H_BAR * H_BAR / 2 / m1
    pos = kpts.real > 0
    neg = kpts.real < 0  # exact zero (real==0 and imag==0) handled as zero; imag-only zero never occurs
    if pos.any():
        psi = wavefunction(dev, E[pos], VR, VL, 'left')
        occ = np.log(1 + np.exp((E_f - E[pos]) / KT))
        out[pos] = occ[:, None] * np.abs(psi)**2
    if neg.any():
        psi = wavefunction(dev, E[neg] + VR[-1], VR, VL, 'right')
        occ = np.log(1 + np.exp((E_f - E[neg] + V_L - VR[-1]) / KT))
        out[neg] = occ[:, None] * np.abs(psi)**2
    zero_mask = (kpts.real == 0) & (kpts.imag != 0)
    if zero_mask.any():  # MATLAB: k>0 false, k==0 false -> left-going branch
        psi = wavefunction(dev, E[zero_mask] + VR[-1], VR, VL, 'right')
        occ = np.log(1 + np.exp((E_f - E[zero_mask] + V_L - VR[-1]) / KT))
        out[zero_mask] = occ[:, None] * np.abs(psi)**2
    return out


class DensityCounter:
    calls = 0
    k_evals = 0


def density_fixed_nodes(dev, u, V_L, E_f, nodes):
    """Evaluate the adaptive-Simpson density on a frozen set of accepted intervals.

    Reproduces density() exactly when nodes come from density(..., return_nodes=True)
    at the same u; used for smooth finite-difference Jacobians."""
    A, B = nodes
    VR = dev.VR0 + u; VL = dev.VL0 + u
    m1 = dev.m1
    beta1 = m1 * K_B * T_K / np.pi / H_BAR / H_BAR / np.pi / 2
    h = (B - A) / 2
    pts = np.concatenate([A, A + h / 2, A + h, A + 3 * h / 2, B])
    f = _integrand(dev, pts, VR, VL, V_L, E_f, m1)
    n = A.size
    fA, fLM, fM, fRM, fB = f[:n], f[n:2 * n], f[2 * n:3 * n], f[3 * n:4 * n], f[4 * n:]
    S = (fA + 4 * fM + fB) / 6 * (B - A)[:, None]
    S1 = (fA + 4 * fLM + fM) / 6 * h[:, None]
    S2 = (fM + 4 * fRM + fB) / 6 * h[:, None]
    return np.real((S1 + S2 + np.abs(S - S1 - S2) / 15).sum(axis=0) * beta1)


def density(dev, u, V_L, E_f, eps=1e-4, return_nodes=False):
    """Conventional TMM density n(u) on all J+1 nodes (dznd_k)."""
    accA, accB = [], []
    DensityCounter.calls += 1
    VR = dev.VR0 + u
    VL = dev.VL0 + u
    m1 = dev.m1
    kmax = np.sqrt(2 * m1 * dev.E_max) / H_BAR
    beta1 = m1 * K_B * T_K / np.pi / H_BAR / H_BAR / np.pi / 2
    f_end = _integrand(dev, np.array([-kmax, kmax]), VR, VL, V_L, E_f, m1)
    fA, fB = f_end[0], f_end[1]
    fM = np.zeros(dev.J + 1, complex)
    S0 = fA / 6 * kmax * 2 + fB / 6 * kmax * 2
    # breadth-first adaptive Simpson
    nodes_A = np.array([-kmax]); nodes_B = np.array([kmax]); nodes_eps = np.array([eps])
    nodes_S = S0[None, :]; nfA = fA[None, :]; nfM = fM[None, :]; nfB = fB[None, :]
    total = np.zeros(dev.J + 1, complex)
    while nodes_A.size:
        h = (nodes_B - nodes_A) / 2
        kLM = nodes_A + h / 2
        kRM = nodes_A + 3 * h / 2
        f = _integrand(dev, np.concatenate([kLM, kRM]), VR, VL, V_L, E_f, m1)
        DensityCounter.k_evals += f.shape[0]
        n = nodes_A.size
        fLM, fRM = f[:n], f[n:]
        S1 = (nfA + 4 * fLM + nfM) / 6 * h[:, None]
        S2 = (nfM + 4 * fRM + nfB) / 6 * h[:, None]
        tmp = np.abs(nodes_S - S1 - S2)
        acc = (tmp.max(axis=1) / 15 < nodes_eps) | (nodes_eps < 1e-8)
        if acc.any():
            total += (S1[acc] + S2[acc] + tmp[acc] / 15).sum(axis=0)
            accA.append(nodes_A[acc]); accB.append(nodes_B[acc])
        r = ~acc
        if not r.any():
            break
        Ar, Br, hr = nodes_A[r], nodes_B[r], h[r]
        nodes_A = np.concatenate([Ar, Ar + hr])
        nodes_B = np.concatenate([Ar + hr, Br])
        nodes_eps = np.concatenate([nodes_eps[r] / 2, nodes_eps[r] / 2])
        nodes_S = np.concatenate([S1[r], S2[r]])
        nfA, nfM, nfB = (np.concatenate([nfA[r], nfM[r]]), np.concatenate([fLM[r], fRM[r]]),
                         np.concatenate([nfM[r], nfB[r]]))
    n_out = np.real(total * beta1)
    if return_nodes:
        return n_out, (np.concatenate(accA), np.concatenate(accB))
    return n_out


def current_density(dev, u, V_L, E_f):
    VR = dev.VR0 + u; VL = dev.VL0 + u
    dE = dev.E_max / 5000
    Ev = dE * np.arange(1, 5000)
    fw = 2 * np.log((1 + np.exp((E_f - Ev) / KT)) / (1 + np.exp((E_f - Ev + V_L) / KT)))
    T1 = transmission(dev, Ev, VR, VL)
    Jb = (T1 * fw).sum()
    E = dev.E_max
    T1e = transmission(dev, np.array([E]), VR, VL)[0]
    fwe = np.log((1 + np.exp((E_f - E) / KT)) / (1 + np.exp((E_f - E + V_L) / KT)))
    return np.real(dE / 2 * (Jb + T1e * fwe))


def contact_density(dev, E_f):
    return density(dev, np.zeros(dev.J + 1), 0.0, E_f)[0]


# ---------------------------------------------------------------- Poisson-Newton
def tridiag_solve(diag, lower, upper, rhs):
    """Thomas algorithm, same recursion as purse.m. lower[i]=A(i+1,i), upper[i]=A(i,i+1)."""
    n = diag.size
    beta = np.empty(n - 1); y = np.empty(n); x = np.empty(n)
    beta[0] = upper[0] / diag[0]
    for i in range(1, n - 1):
        beta[i] = upper[i] / (diag[i] - lower[i - 1] * beta[i - 1])
    y[0] = rhs[0] / diag[0]
    for i in range(1, n):
        y[i] = (rhs[i] - lower[i - 1] * y[i - 1]) / (diag[i] - lower[i - 1] * beta[i - 1])
    x[-1] = y[-1]
    for i in range(n - 2, -1, -1):
        x[i] = y[i] - beta[i] * x[i + 1]
    return x


def newton_direction(dev, u, n, NX):
    """d = B(n)^{-1} r(n;u) on interior nodes (MATLAB du), plus pieces for analysis."""
    J, e, dx = dev.J, dev.varepsilon, dev.dx
    diag, lower, upper = dev.A
    ui = u[1:J]
    Au = diag * ui
    Au[1:] += lower * ui[:-1]
    Au[:-1] += upper * ui[1:]
    Dwx = np.zeros(J - 1)
    Dwx[0] = e[0] / dx / dx * u[0]
    Dwx[-1] = e[J - 1] / dx / dx * u[J]
    r = Au - Q * Q * NX[1:J] + Q * Q * n[1:J] + Dwx
    Bdiag = diag - Q * Q / KT * n[1:J]
    d = tridiag_solve(Bdiag, lower, upper, r)
    return d, r, Bdiag


def apply_update(u, d, alpha):
    v = u.copy()
    v[1:-1] = u[1:-1] - alpha * d
    return v


def step_residual(u_new, u_old):
    return np.max(np.abs(u_new - u_old)) / Q


@dataclass
class SolveResult:
    u: np.ndarray
    converged: bool
    iterations: int
    residuals: list
    density_calls: int
    nn_calls: int = 0
    u_history: list = None
    n_history: list = None


def gummel(dev, u0, V_L, E_f, NX, tol=1e-6, max_updates=2001, density_fn=None,
           damping=lambda k: 1.0 if k == 1 else 0.5, keep_history=False):
    """Conventional (or surrogate, via density_fn) damped Poisson-Newton iteration."""
    dens = density_fn or (lambda u: density(dev, u, V_L, E_f))
    u = u0.copy()
    res = []
    calls = 0
    uh, nh = ([u.copy()], []) if keep_history else (None, None)
    converged = False
    for k in range(1, max_updates + 1):
        n = dens(u)
        calls += 1
        if keep_history:
            nh.append(n.copy())
        d, _, _ = newton_direction(dev, u, n, NX)
        u_old = u
        u = apply_update(u, d, damping(k))
        if keep_history:
            uh.append(u.copy())
        e1 = step_residual(u, u_old)
        res.append(e1)
        if not np.isfinite(e1):
            break
        if k > 1 and e1 < tol:
            converged = True
            break
    converged = converged and np.all(np.isfinite(u))
    return SolveResult(u, converged, len(res), res, calls, u_history=uh, n_history=nh)
