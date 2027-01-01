"""Exact C4-interior / C2-boundary piecewise quintic MINCO spline linear operator.

Parameterizes a smooth minimum-jerk trajectory over M segments of durations [h_0..h_{M-1}]
purely by z = [q_1, ..., q_M, v_M] in R^{(M+1) x 2} given fixed initial state (p_0, v_0, a_0)
and natural terminal acceleration a_M = 0.

Because the polynomial coefficients depend linearly on z and (p_0, v_0, a_0), evaluating
positions, velocities, accelerations, and jerks over all T discrete steps—as well as
exact backpropagation of arbitrary trajectory costs to z—reduces to tiny dense matrix
multiplications.
"""

from __future__ import annotations

import numpy as np

from ..core.types import F64Array


class QuinticMincoBasis:
    """Precomputed linear evaluation & adjoint operator for a piecewise quintic MINCO spline."""

    def __init__(self, segment_durations: F64Array, dt: float) -> None:
        h = np.asarray(segment_durations, dtype=np.float64)
        if h.ndim != 1 or len(h) < 1 or np.any(h <= 0.0):
            raise ValueError(f"segment_durations must be 1D positive array, got {h}")
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        self.segment_durations = h
        self.num_segments = len(h)
        self.total_duration = float(np.sum(h))
        self.dt = float(dt)
        self.num_vars = self.num_segments + 1  # [q_1, ..., q_M, v_M]

        # Build square 6M x 6M boundary + continuity system: M_sys @ c = E_init @ b_init + E_var @ z
        m = self.num_segments
        n_coeff = 6 * m
        mat_m = np.zeros((n_coeff, n_coeff), dtype=np.float64)
        e_init = np.zeros((n_coeff, 3), dtype=np.float64)        # [p0, v0, a0]
        e_var = np.zeros((n_coeff, self.num_vars), dtype=np.float64)  # [q1..qM, vM]

        row = 0

        # 1. Initial conditions at seg 0, tau = 0: p(0)=p0, p'(0)=v0, p''(0)=a0
        mat_m[row, 0] = 1.0
        e_init[row, 0] = 1.0
        row += 1

        mat_m[row, 1] = 1.0
        e_init[row, 1] = 1.0
        row += 1

        mat_m[row, 2] = 2.0
        e_init[row, 2] = 1.0
        row += 1

        # 2. Interior knots i = 0 .. M-2 between seg i (at tau = h_i) and seg i+1 (at tau = 0)
        for i in range(m - 1):
            hi = float(h[i])
            c_left = 6 * i
            c_right = 6 * (i + 1)

            # p_i(h_i) = q_{i+1}
            mat_m[row, c_left : c_left + 6] = _poly_basis(hi, 0)
            e_var[row, i] = 1.0
            row += 1

            # p_{i+1}(0) = q_{i+1}
            mat_m[row, c_right] = 1.0
            e_var[row, i] = 1.0
            row += 1

            # C1 .. C4 continuity: p_i^(d)(h_i) - p_{i+1}^(d)(0) = 0
            for d in (1, 2, 3, 4):
                mat_m[row, c_left : c_left + 6] = _poly_basis(hi, d)
                mat_m[row, c_right : c_right + 6] = -_poly_basis(0.0, d)
                row += 1

        # 3. Terminal conditions at seg M-1, tau = h_{M-1}: p=q_M, p'=v_M, p''=0
        hm = float(h[-1])
        c_last = 6 * (m - 1)

        mat_m[row, c_last : c_last + 6] = _poly_basis(hm, 0)
        e_var[row, m - 1] = 1.0  # q_M
        row += 1

        mat_m[row, c_last : c_last + 6] = _poly_basis(hm, 1)
        e_var[row, m] = 1.0      # v_M
        row += 1

        mat_m[row, c_last : c_last + 6] = _poly_basis(hm, 2)
        # a_M = 0 (natural terminal acceleration)
        row += 1

        assert row == n_coeff

        # Solve once: c = K_init @ b_init + K_var @ z
        k_init = np.linalg.solve(mat_m, e_init)  # (6M, 3)
        k_var = np.linalg.solve(mat_m, e_var)    # (6M, M+1)

        # Build discrete evaluation grids at t = 0, dt, ..., T_total
        num_steps = int(round(self.total_duration / self.dt)) + 1
        self.times = np.linspace(0.0, self.total_duration, num_steps, dtype=np.float64)
        self.num_steps = num_steps

        cum_h = np.concatenate([[0.0], np.cumsum(h)])
        self.knot_times = cum_h

        eval_p = np.zeros((num_steps, n_coeff), dtype=np.float64)
        eval_v = np.zeros((num_steps, n_coeff), dtype=np.float64)
        eval_a = np.zeros((num_steps, n_coeff), dtype=np.float64)
        eval_j = np.zeros((num_steps, n_coeff), dtype=np.float64)

        for idx, t_val in enumerate(self.times):
            seg = int(np.searchsorted(cum_h, t_val, side="right")) - 1
            seg = min(max(seg, 0), m - 1)
            tau = float(t_val - cum_h[seg])
            col = 6 * seg
            eval_p[idx, col : col + 6] = _poly_basis(tau, 0)
            eval_v[idx, col : col + 6] = _poly_basis(tau, 1)
            eval_a[idx, col : col + 6] = _poly_basis(tau, 2)
            eval_j[idx, col : col + 6] = _poly_basis(tau, 3)

        # Linear maps from b_init (3, 2) and z (M+1, 2) directly to (T, 2)
        self.bp_init = eval_p @ k_init
        self.bv_init = eval_v @ k_init
        self.ba_init = eval_a @ k_init
        self.bj_init = eval_j @ k_init

        self.bp_var = eval_p @ k_var
        self.bv_var = eval_v @ k_var
        self.ba_var = eval_a @ k_var
        self.bj_var = eval_j @ k_var

    def make_init_offsets(
        self, p0: F64Array, v0: F64Array, a0: F64Array
    ) -> tuple[F64Array, F64Array, F64Array, F64Array]:
        """Precompute constant initial-condition offsets (p_off, v_off, a_off, j_off) of shape (T, 2)."""
        b_init = np.stack([p0, v0, a0], axis=0)  # (3, 2)
        return (
            self.bp_init @ b_init,
            self.bv_init @ b_init,
            self.ba_init @ b_init,
            self.bj_init @ b_init,
        )

    def evaluate(
        self,
        z: F64Array,
        offsets: tuple[F64Array, F64Array, F64Array, F64Array],
    ) -> tuple[F64Array, F64Array, F64Array, F64Array]:
        """Evaluate (pos, vel, acc, jerk) each of shape (T, 2) from decision variables z (M+1, 2)."""
        p_off, v_off, a_off, j_off = offsets
        return (
            p_off + self.bp_var @ z,
            v_off + self.bv_var @ z,
            a_off + self.ba_var @ z,
            j_off + self.bj_var @ z,
        )

    def backprop(
        self,
        grad_p: F64Array,
        grad_v: F64Array,
        grad_a: F64Array,
        grad_j: F64Array,
    ) -> F64Array:
        """Exact adjoint gradient dL/dz of shape (M+1, 2) from per-step derivative gradients."""
        return (
            self.bp_var.T @ grad_p
            + self.bv_var.T @ grad_v
            + self.ba_var.T @ grad_a
            + self.bj_var.T @ grad_j
        )


def _poly_basis(tau: float, deriv: int) -> F64Array:
    """Return [d^k/dtau^k (tau^0 .. tau^5)] for k in {0..4}."""
    if deriv == 0:
        return np.array([1.0, tau, tau**2, tau**3, tau**4, tau**5], dtype=np.float64)
    if deriv == 1:
        return np.array([0.0, 1.0, 2.0 * tau, 3.0 * tau**2, 4.0 * tau**3, 5.0 * tau**4], dtype=np.float64)
    if deriv == 2:
        return np.array([0.0, 0.0, 2.0, 6.0 * tau, 12.0 * tau**2, 20.0 * tau**3], dtype=np.float64)
    if deriv == 3:
        return np.array([0.0, 0.0, 0.0, 6.0, 24.0 * tau, 60.0 * tau**2], dtype=np.float64)
    if deriv == 4:
        return np.array([0.0, 0.0, 0.0, 0.0, 24.0, 120.0 * tau], dtype=np.float64)
    raise ValueError(f"Unsupported derivative order {deriv}")
