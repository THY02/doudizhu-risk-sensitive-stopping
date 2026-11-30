#!/usr/bin/env python3
"""
V6.0 Submission-Ready Numerical Verification Suite for:
"Risk-Sensitive Optimal Stopping under Asymmetric Payoffs and Exponential Stake Multipliers:
 Analytical Thresholds, 2D Snell Envelopes, and Application to Dou Dizhu"

V6.0 numerical verification suite:
  1. Unified constant bomb win-probability gain Delta p_t = Delta = 0.14 across
     theory, Algorithm 1, 20,000-trial MC, 12-cell (gamma, eta) sensitivity,
     Delta sensitivity (Delta in {0.06, 0.10, 0.14, 0.18, 0.22}), grid convergence,
     and out-of-sample misspecification tests.
  2. Exact 2D DP theoretical CE under p_0 ~ Beta(2.2, 2.2) for ALL 6 policies
     (Never-Bomb, Always-Bomb, Static-RN, Dynamic-RN-2DSnell, Static-CARA,
     Dynamic-CARA-2DSnell) evaluated under the SAME CARA utility parameter gamma,
     eliminating rare-event (k=4) Monte Carlo tail noise:
       CE_DP(pi) = -(1/gamma) * ln( int_0^1 (-gamma * W_0^pi(p, M_0)) f_Beta(p) dp ).
  3. 5,000-resample episode-level paired Bootstrap (Common Random Numbers) as
     auxiliary MC uncertainty quantification.
  4. Grid convergence across nested grids N_g in {101, 201, 401}: reports Beta DP CE,
     p_0=0.5 DP CE, max |V_0^(N_g) - V_0^(2N_g-1)| (and CE diff), and policy action
     disagreement rate on shared grid points.
  5. Out-of-sample misspecification & perturbation suite across 6 environments with
     5 independent seeds x 20,000 trials each (reporting Mean +/- SD of BOTH CE and
     5% CVaR for Dynamic-RN, Static-CARA, and Nominal Dynamic-CARA), using exact
     martingale-preserving Gaussian and Asymmetric Two-Point (s = 0.07/sqrt(3) ~ 0.0404)
     boundary rules.
"""

import csv
import json
import math
import os
import numpy as np

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))

DELTA_FIXED = 0.14  # Unified constant bomb win-probability gain across all experiments


def delta_p_rn(p):
    return (1.0 - 2.0 * p) / 4.0


def delta_p_cara(p, alpha):
    if np.ndim(alpha) == 0 and alpha <= 1e-12:
        return delta_p_rn(p)
    x = np.exp(alpha)
    return ((1.0 - p) * (x ** 3) - p) / ((x + 1.0) * (x ** 2 + 1.0))


def certainty_equivalent(payoffs, gamma):
    if gamma <= 1e-12:
        return float(np.mean(payoffs))
    scaled = -gamma * payoffs
    m = np.max(scaled)
    return float(-(m + np.log(np.mean(np.exp(scaled - m)))) / gamma)


def cara_value_to_ce(v_val, gamma):
    """Convert exact CARA utility V = -(1/gamma) E[exp(-gamma R)] to CE = -(1/gamma) ln(-gamma V)."""
    return float(-math.log(max(-gamma * v_val, 1e-300)) / gamma)


def beta_pdf_weights(p_grid, a=2.2, b=2.2):
    """Normalized trapezoidal quadrature weights for Beta(a, b) density on uniform p_grid in [0, 1]."""
    raw = (p_grid ** (a - 1.0)) * ((1.0 - p_grid) ** (b - 1.0))
    # Composite trapezoidal weights
    trap = np.ones_like(p_grid)
    trap[0] = 0.5
    trap[-1] = 0.5
    w = raw * trap
    w /= np.sum(w)
    return w


def cvar_lower(payoffs, q=0.05):
    """Lower q-tail CVaR (mean of worst q% payoffs; higher/less negative is better)."""
    k = max(1, int(math.floor(q * len(payoffs))))
    return float(np.mean(np.partition(payoffs, k - 1)[:k]))


def bootstrap_ci(payoffs, stat_fn, n_boot=5000, seed=12345):
    rng = np.random.default_rng(seed)
    n = len(payoffs)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals[b] = stat_fn(payoffs[idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_ce_diff(pay_a, pay_b, gamma, n_boot=5000, seed=54321):
    """Episode-level paired Bootstrap (CRN) 95% CI for Delta CE = CE(pay_a) - CE(pay_b)."""
    rng = np.random.default_rng(seed)
    n = len(pay_a)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = certainty_equivalent(pay_a[idx], gamma) - certainty_equivalent(pay_b[idx], gamma)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point = certainty_equivalent(pay_a, gamma) - certainty_equivalent(pay_b, gamma)
    return float(point), float(lo), float(hi)


def build_binomial_martingale_kernel(n_grid=101, sigma=0.07):
    p_grid = np.linspace(0.0, 1.0, n_grid)
    step_idx = max(1, int(round(sigma / (p_grid[1] - p_grid[0]))))
    P_mat = np.zeros((n_grid, n_grid))
    for i in range(n_grid):
        d = min(step_idx, i, n_grid - 1 - i)
        if d == 0:
            P_mat[i, i] = 1.0
        else:
            P_mat[i, i - d] = 0.5
            P_mat[i, i + d] = 0.5
    return p_grid, P_mat


def solve_2d_snell(T=7, n_grid=101, K_max=4, sigma=0.07, delta_p=DELTA_FIXED,
                   gamma=0.5, c_i=1.0, M0=1.0, lam=0.08, eta=0.05, risk_neutral=False):
    """
    Backward computation of the capped 2D Snell envelope over (p_grid, k in {0..K_max}).
    Horizon T is the terminal decision epoch index (so epochs are t = 0, 1, ..., T).
    Uses exact CARA utility U_gamma(w) = -(1/gamma) exp(-gamma w) when risk_neutral=False,
    and linear utility c_i * M_k * (2p - 1) when risk_neutral=True.
    Returns (p_grid, V, cont, G, H, stop_policy).
    """
    p_grid, P_mat = build_binomial_martingale_kernel(n_grid=n_grid, sigma=sigma)
    K_cnt = K_max + 1
    U_imm = np.zeros((K_cnt, n_grid))
    for k in range(K_cnt):
        M_k = M0 * (2.0 ** k)
        if risk_neutral:
            U_imm[k] = c_i * M_k * (2.0 * p_grid - 1.0)
        else:
            alpha_k = gamma * c_i * M_k
            U_imm[k] = -(1.0 / gamma) * (p_grid * math.exp(-alpha_k) + (1.0 - p_grid) * math.exp(alpha_k))

    H = np.zeros((T + 1, K_cnt, n_grid))
    H[T] = U_imm
    for t in range(T - 1, -1, -1):
        for k in range(K_cnt):
            k_up = min(k + 1, K_max)
            H[t, k] = lam * U_imm[k] + (1.0 - lam) * ((1.0 - eta) * H[t + 1, k] + eta * H[t + 1, k_up])

    p_bomb_idx = np.minimum(n_grid - 1, np.round((p_grid + delta_p) * (n_grid - 1)).astype(int))
    G = np.zeros((T + 1, K_cnt, n_grid))
    for t in range(T + 1):
        for k in range(K_cnt):
            k_b = min(k + 1, K_max)
            G[t, k] = H[t, k_b, p_bomb_idx]

    V = np.zeros((T + 1, K_cnt, n_grid))
    cont = np.zeros((T + 1, K_cnt, n_grid))
    stop_pol = np.zeros((T + 1, K_cnt, n_grid), dtype=bool)
    V[T] = np.maximum(G[T], H[T])
    cont[T] = H[T]
    stop_pol[T] = G[T] >= H[T]

    for t in range(T - 1, -1, -1):
        for k in range(K_cnt):
            k_up = min(k + 1, K_max)
            ev_same = P_mat @ V[t + 1, k]
            ev_jump = P_mat @ V[t + 1, k_up]
            cont[t, k] = lam * U_imm[k] + (1.0 - lam) * ((1.0 - eta) * ev_same + eta * ev_jump)
            stop_pol[t, k] = G[t, k] >= cont[t, k]
            V[t, k] = np.where(stop_pol[t, k], G[t, k], cont[t, k])

    return p_grid, V, cont, G, H, stop_pol


def evaluate_policy_dp_cara(stop_pol, T=7, n_grid=101, K_max=4, sigma=0.07, delta_p=DELTA_FIXED,
                            gamma=0.5, c_i=1.0, M0=1.0, lam=0.08, eta=0.05):
    """
    Exact 2D DP evaluation of ANY fixed stopping rule stop_pol[t, k, j] under CARA utility
    U_gamma(w) = -(1/gamma) exp(-gamma w).
    Returns:
      W: value array [T+1, K_max+1, n_grid]
      ce_beta: exact DP theoretical CE under p_0 ~ Beta(2.2, 2.2)
      ce_p05: exact DP theoretical CE at p_0 = 0.50
    """
    p_grid, P_mat = build_binomial_martingale_kernel(n_grid=n_grid, sigma=sigma)
    K_cnt = K_max + 1
    U_imm = np.zeros((K_cnt, n_grid))
    for k in range(K_cnt):
        M_k = M0 * (2.0 ** k)
        alpha_k = gamma * c_i * M_k
        U_imm[k] = -(1.0 / gamma) * (p_grid * math.exp(-alpha_k) + (1.0 - p_grid) * math.exp(alpha_k))

    H = np.zeros((T + 1, K_cnt, n_grid))
    H[T] = U_imm
    for t in range(T - 1, -1, -1):
        for k in range(K_cnt):
            k_up = min(k + 1, K_max)
            H[t, k] = lam * U_imm[k] + (1.0 - lam) * ((1.0 - eta) * H[t + 1, k] + eta * H[t + 1, k_up])

    p_bomb_idx = np.minimum(n_grid - 1, np.round((p_grid + delta_p) * (n_grid - 1)).astype(int))
    G = np.zeros((T + 1, K_cnt, n_grid))
    for t in range(T + 1):
        for k in range(K_cnt):
            k_b = min(k + 1, K_max)
            G[t, k] = H[t, k_b, p_bomb_idx]

    W = np.zeros((T + 1, K_cnt, n_grid))
    W[T] = np.where(stop_pol[T], G[T], H[T])
    for t in range(T - 1, -1, -1):
        for k in range(K_cnt):
            k_up = min(k + 1, K_max)
            ev_same = P_mat @ W[t + 1, k]
            ev_jump = P_mat @ W[t + 1, k_up]
            cont_pi = lam * U_imm[k] + (1.0 - lam) * ((1.0 - eta) * ev_same + eta * ev_jump)
            W[t, k] = np.where(stop_pol[t, k], G[t, k], cont_pi)

    w_beta = beta_pdf_weights(p_grid, 2.2, 2.2)
    # Integrate exponential utility (-gamma * W_0) over Beta(2.2, 2.2), then take -ln(.)/gamma
    exp_util_integral = float(np.sum(w_beta * (-gamma * W[0, 0])))
    ce_beta = float(-math.log(max(exp_util_integral, 1e-300)) / gamma)
    mid_idx = (n_grid - 1) // 2
    ce_p05 = cara_value_to_ce(float(W[0, 0, mid_idx]), gamma)
    return W, ce_beta, ce_p05


def build_all_policies_on_grid(T=7, n_grid=101, K_max=4, sigma=0.07, delta_p=DELTA_FIXED,
                               gamma=0.5, c_i=1.0, M0=1.0, lam=0.08, eta=0.05):
    """Build deterministic grid stopping tables for all 6 policies."""
    p_grid = np.linspace(0.0, 1.0, n_grid)
    K_cnt = K_max + 1

    _, _, _, _, _, pol_dyn_rn = solve_2d_snell(
        T=T, n_grid=n_grid, K_max=K_max, sigma=sigma, delta_p=delta_p,
        gamma=gamma, c_i=c_i, M0=M0, lam=lam, eta=eta, risk_neutral=True
    )
    _, _, _, _, _, pol_dyn_cara = solve_2d_snell(
        T=T, n_grid=n_grid, K_max=K_max, sigma=sigma, delta_p=delta_p,
        gamma=gamma, c_i=c_i, M0=M0, lam=lam, eta=eta, risk_neutral=False
    )

    pol_never = np.zeros((T + 1, K_cnt, n_grid), dtype=bool)
    pol_always = np.ones((T + 1, K_cnt, n_grid), dtype=bool)

    pol_static_rn = np.zeros((T + 1, K_cnt, n_grid), dtype=bool)
    pol_static_cara = np.zeros((T + 1, K_cnt, n_grid), dtype=bool)
    rn_thresh = delta_p_rn(p_grid)
    for k in range(K_cnt):
        alpha_k = gamma * c_i * M0 * (2.0 ** k)
        cara_thresh = delta_p_cara(p_grid, alpha_k)
        if k == K_max:
            pol_static_rn[:, k, :] = (delta_p > 0.0)
            pol_static_cara[:, k, :] = (delta_p > 0.0)
        else:
            pol_static_rn[:, k, :] = (delta_p > rn_thresh)[None, :]
            pol_static_cara[:, k, :] = (delta_p > cara_thresh)[None, :]

    return {
        "Never-Bomb": pol_never,
        "Always-Bomb": pol_always,
        "Static-RN": pol_static_rn,
        "Dynamic-RN-2DSnell": pol_dyn_rn,
        "Static-CARA": pol_static_cara,
        "Dynamic-CARA-2DSnell": pol_dyn_cara,
    }


def generate_paths(n_trials, T_steps, K_max, sigma, lam, eta, seed, kernel="binomial", fixed_p0=None):
    """
    Generate paired trajectories of length T_steps (decision epochs t = 0, 1, ..., T_steps - 1,
    so terminal decision epoch is T = T_steps - 1) with unified constant Delta p_t = 0.14.
    All three kernels satisfy exact martingale condition E[p_{t+1} | p_t] = p_t.
    """
    rng = np.random.default_rng(seed)
    if fixed_p0 is None:
        p0_arr = rng.beta(2.2, 2.2, size=n_trials)
    else:
        p0_arr = np.full(n_trials, float(fixed_p0))

    early_end = rng.random(size=(n_trials, T_steps)) < lam
    ext_bomb = rng.random(size=(n_trials, T_steps)) < eta
    u_win = rng.random(size=n_trials)

    p_paths = np.zeros((n_trials, T_steps))
    p_paths[:, 0] = p0_arr

    if kernel == "binomial":
        signs = rng.choice([-1.0, 1.0], size=(n_trials, T_steps))
        for t in range(T_steps - 1):
            curr = p_paths[:, t]
            step = np.minimum(sigma, np.minimum(curr, 1.0 - curr))
            p_paths[:, t + 1] = curr + signs[:, t] * step
    elif kernel == "gaussian":
        # Symmetric bounded Gaussian martingale: clip N(0, sigma^2) symmetrically to [-m, +m], m=min(p, 1-p)
        z = rng.normal(0.0, sigma, size=(n_trials, T_steps))
        for t in range(T_steps - 1):
            curr = p_paths[:, t]
            bound = np.minimum(curr, 1.0 - curr)
            p_paths[:, t + 1] = curr + np.clip(z[:, t], -bound, bound)
    elif kernel == "asym_jump":
        # Exact martingale two-point kernel: +3s w.p. 1/4, -s w.p. 3/4, s_nom = sigma/sqrt(3) ~ 0.04041
        # Boundary rule s(p) = min(s_nom, p, (1-p)/3) guarantees p_{t+1} in [0,1] and E[p_{t+1}|p_t] = p_t
        u_j = rng.random(size=(n_trials, T_steps))
        s_nom = sigma / math.sqrt(3.0)
        for t in range(T_steps - 1):
            curr = p_paths[:, t]
            s = np.minimum(s_nom, np.minimum(curr, (1.0 - curr) / 3.0))
            inc = np.where(u_j[:, t] < 0.25, 3.0 * s, -s)
            p_paths[:, t + 1] = curr + inc
    else:
        raise ValueError(f"Unknown kernel: {kernel}")

    term_t = np.full(n_trials, T_steps - 1, dtype=int)
    for t in range(T_steps - 1):
        mask = (term_t == T_steps - 1) & early_end[:, t]
        term_t[mask] = t

    k_paths = np.zeros((n_trials, T_steps), dtype=int)
    for t in range(1, T_steps):
        k_paths[:, t] = np.minimum(K_max, k_paths[:, t - 1] + ext_bomb[:, t - 1].astype(int))
    k_total = k_paths[np.arange(n_trials), term_t]

    return p_paths, k_paths, k_total, term_t, u_win


def eval_policy_vectorized(stop_pol, c_i, M0, K_max, p_paths, k_paths, k_total, term_t, u_win, delta_p=DELTA_FIXED):
    """Fast vectorized rollout of any grid stopping policy stop_pol[t, k, j] with constant delta_p."""
    n_trials, T_steps = p_paths.shape
    max_idx = stop_pol.shape[2] - 1
    p_idx = np.rint(p_paths * max_idx).astype(int)
    p_idx = np.clip(p_idx, 0, max_idx)

    # Evaluate stopping decision at every (trial, t)
    t_grid = np.arange(T_steps)[None, :]
    decisions = stop_pol[t_grid, k_paths, p_idx]  # shape (n_trials, T_steps)
    # Mask out steps strictly after termination
    valid = t_grid <= term_t[:, None]
    valid_dec = decisions & valid

    did_bomb = np.any(valid_dec, axis=1)
    first_bomb_t = np.argmax(valid_dec, axis=1)  # valid only where did_bomb is True

    rows = np.arange(n_trials)
    final_p = np.where(
        did_bomb,
        np.minimum(1.0, p_paths[rows, first_bomb_t] + delta_p),
        p_paths[rows, term_t]
    )
    final_k = np.minimum(K_max, k_total + did_bomb.astype(int))
    stake = c_i * M0 * (2.0 ** final_k)
    win = np.where(u_win < final_p, 1.0, -1.0)
    payoffs = win * stake
    return payoffs, did_bomb


def run_main_2x2_experiment(n_trials=20000, T_steps=8, K_max=4, sigma=0.07, lam=0.08, eta=0.05,
                            gamma=0.50, M0=1.0, seed=42, n_boot=5000):
    T = T_steps - 1
    p_paths, k_paths, k_total, term_t, u_win = generate_paths(
        n_trials, T_steps, K_max, sigma, lam, eta, seed=seed, kernel="binomial"
    )
    pol_names = [
        "Never-Bomb", "Always-Bomb",
        "Static-RN", "Dynamic-RN-2DSnell",
        "Static-CARA", "Dynamic-CARA-2DSnell"
    ]

    rows = []
    dp_diffs = {}
    boot_diffs = {}
    for role, c_i in [("Peasant", 1.0), ("Landlord", 2.0)]:
        pol_tables = build_all_policies_on_grid(
            T=T, n_grid=101, K_max=K_max, sigma=sigma, delta_p=DELTA_FIXED,
            gamma=gamma, c_i=c_i, M0=M0, lam=lam, eta=eta
        )
        dp_ce_map = {}
        payoffs_map = {}
        for pol in pol_names:
            _, dp_ce_beta, dp_ce_p05 = evaluate_policy_dp_cara(
                pol_tables[pol], T=T, n_grid=101, K_max=K_max, sigma=sigma, delta_p=DELTA_FIXED,
                gamma=gamma, c_i=c_i, M0=M0, lam=lam, eta=eta
            )
            payoffs, bombed = eval_policy_vectorized(
                pol_tables[pol], c_i, M0, K_max, p_paths, k_paths, k_total, term_t, u_win
            )
            dp_ce_map[pol] = dp_ce_beta
            payoffs_map[pol] = payoffs

            ce_mc = certainty_equivalent(payoffs, gamma)
            cv_mc = cvar_lower(payoffs, 0.05)
            ce_lo, ce_hi = bootstrap_ci(payoffs, lambda a: certainty_equivalent(a, gamma), n_boot=n_boot, seed=seed + 2)
            cv_lo, cv_hi = bootstrap_ci(payoffs, lambda a: cvar_lower(a, 0.05), n_boot=n_boot, seed=seed + 3)

            rows.append({
                "role": role,
                "policy": pol,
                "dp_ce_beta": round(dp_ce_beta, 4),
                "dp_ce_p05": round(dp_ce_p05, 4),
                "mc_mean": round(float(np.mean(payoffs)), 4),
                "mc_ce": round(ce_mc, 4),
                "mc_ce_ci_lo": round(ce_lo, 4),
                "mc_ce_ci_hi": round(ce_hi, 4),
                "mc_cvar5": round(cv_mc, 4),
                "mc_cvar5_ci_lo": round(cv_lo, 4),
                "mc_cvar5_ci_hi": round(cv_hi, 4),
                "mc_bomb_rate": round(float(np.mean(bombed)), 4),
            })

        dp_diffs[role] = {
            "cara2d_minus_dyn_rn": round(dp_ce_map["Dynamic-CARA-2DSnell"] - dp_ce_map["Dynamic-RN-2DSnell"], 4),
            "cara2d_minus_static_rn": round(dp_ce_map["Dynamic-CARA-2DSnell"] - dp_ce_map["Static-RN"], 4),
            "cara2d_minus_static_cara": round(dp_ce_map["Dynamic-CARA-2DSnell"] - dp_ce_map["Static-CARA"], 4),
        }
        boot_diffs[role] = {}
        for tag, base_pol, sd_off in [
            ("cara2d_minus_dyn_rn", "Dynamic-RN-2DSnell", 10),
            ("cara2d_minus_static_rn", "Static-RN", 11),
            ("cara2d_minus_static_cara", "Static-CARA", 12),
        ]:
            pt, lo, hi = paired_bootstrap_ce_diff(
                payoffs_map["Dynamic-CARA-2DSnell"], payoffs_map[base_pol], gamma, n_boot=n_boot, seed=seed + sd_off
            )
            boot_diffs[role][tag] = [round(pt, 4), round(lo, 4), round(hi, 4)]

    with open(os.path.join(OUT_DIR, "mc_20k_bootstrap_ci.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows, dp_diffs, boot_diffs


def run_12_cell_sensitivity(T_steps=8, K_max=4, sigma=0.07, lam=0.08, M0=1.0):
    """
    Complete 4 x 3 = 12-cell sensitivity grid using EXACT DP theoretical CE under Beta(2.2, 2.2)
    plus 5-seed x 5,000-trial MC bomb rates for Dynamic-RN vs. Dynamic-CARA.
    """
    T = T_steps - 1
    seeds = [42, 101, 202, 303, 404]
    rows = []
    for gamma in [0.10, 0.25, 0.50, 1.00]:
        for eta in [0.00, 0.05, 0.15]:
            # Exact DP CE for Landlord & Peasant
            l_pols = build_all_policies_on_grid(T=T, n_grid=101, K_max=K_max, sigma=sigma, delta_p=DELTA_FIXED,
                                                gamma=gamma, c_i=2.0, M0=M0, lam=lam, eta=eta)
            p_pols = build_all_policies_on_grid(T=T, n_grid=101, K_max=K_max, sigma=sigma, delta_p=DELTA_FIXED,
                                                gamma=gamma, c_i=1.0, M0=M0, lam=lam, eta=eta)

            _, l_drn_dp, _ = evaluate_policy_dp_cara(l_pols["Dynamic-RN-2DSnell"], T=T, n_grid=101, K_max=K_max,
                                                     sigma=sigma, delta_p=DELTA_FIXED, gamma=gamma, c_i=2.0, M0=M0, lam=lam, eta=eta)
            _, l_dca_dp, _ = evaluate_policy_dp_cara(l_pols["Dynamic-CARA-2DSnell"], T=T, n_grid=101, K_max=K_max,
                                                     sigma=sigma, delta_p=DELTA_FIXED, gamma=gamma, c_i=2.0, M0=M0, lam=lam, eta=eta)
            _, p_drn_dp, _ = evaluate_policy_dp_cara(p_pols["Dynamic-RN-2DSnell"], T=T, n_grid=101, K_max=K_max,
                                                     sigma=sigma, delta_p=DELTA_FIXED, gamma=gamma, c_i=1.0, M0=M0, lam=lam, eta=eta)
            _, p_dca_dp, _ = evaluate_policy_dp_cara(p_pols["Dynamic-CARA-2DSnell"], T=T, n_grid=101, K_max=K_max,
                                                     sigma=sigma, delta_p=DELTA_FIXED, gamma=gamma, c_i=1.0, M0=M0, lam=lam, eta=eta)

            l_brs, p_brs = [], []
            for sd in seeds:
                p_paths, k_paths, k_total, term_t, u_win = generate_paths(
                    5000, T_steps, K_max, sigma, lam, eta, seed=sd, kernel="binomial"
                )
                _, lb = eval_policy_vectorized(l_pols["Dynamic-CARA-2DSnell"], 2.0, M0, K_max, p_paths, k_paths, k_total, term_t, u_win)
                _, pb = eval_policy_vectorized(p_pols["Dynamic-CARA-2DSnell"], 1.0, M0, K_max, p_paths, k_paths, k_total, term_t, u_win)
                l_brs.append(float(np.mean(lb)))
                p_brs.append(float(np.mean(pb)))

            rows.append({
                "gamma": gamma,
                "eta": eta,
                "landlord_dyn_rn_dp_ce": round(l_drn_dp, 4),
                "landlord_dyn_cara_dp_ce": round(l_dca_dp, 4),
                "landlord_dp_ce_gain": round(l_dca_dp - l_drn_dp, 4),
                "peasant_dyn_rn_dp_ce": round(p_drn_dp, 4),
                "peasant_dyn_cara_dp_ce": round(p_dca_dp, 4),
                "peasant_dp_ce_gain": round(p_dca_dp - p_drn_dp, 4),
                "landlord_bomb_rate": round(float(np.mean(l_brs)), 4),
                "peasant_bomb_rate": round(float(np.mean(p_brs)), 4),
            })

    with open(os.path.join(OUT_DIR, "sensitivity_gamma_eta.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_delta_sensitivity(n_trials=20000, T_steps=8, K_max=4, sigma=0.07, lam=0.08, eta=0.05,
                          gamma=0.50, M0=1.0, seed=42, deltas=(0.06, 0.10, 0.14, 0.18, 0.22)):
    """
    Sensitivity to bomb win-probability gain Delta in {0.06, 0.10, 0.14, 0.18, 0.22}
    at baseline (gamma=0.50, eta=0.05, lambda=0.08, K_max=4, T=7).
    Reports exact DP theoretical CE under p_0 ~ Beta(2.2, 2.2) for Dynamic-RN,
    Static-CARA, and Dynamic-CARA, plus 20,000-trial simulated Dynamic-CARA bomb rates.
    """
    T = T_steps - 1
    p_paths, k_paths, k_total, term_t, u_win = generate_paths(
        n_trials, T_steps, K_max, sigma, lam, eta, seed=seed, kernel="binomial"
    )
    rows = []
    for d in deltas:
        row = {"delta": d}
        for role, c_i in [("Landlord", 2.0), ("Peasant", 1.0)]:
            pols = build_all_policies_on_grid(
                T=T, n_grid=101, K_max=K_max, sigma=sigma, delta_p=d,
                gamma=gamma, c_i=c_i, M0=M0, lam=lam, eta=eta
            )
            _, ce_rn, _ = evaluate_policy_dp_cara(
                pols["Dynamic-RN-2DSnell"], T=T, n_grid=101, K_max=K_max,
                sigma=sigma, delta_p=d, gamma=gamma, c_i=c_i, M0=M0, lam=lam, eta=eta
            )
            _, ce_sc, _ = evaluate_policy_dp_cara(
                pols["Static-CARA"], T=T, n_grid=101, K_max=K_max,
                sigma=sigma, delta_p=d, gamma=gamma, c_i=c_i, M0=M0, lam=lam, eta=eta
            )
            _, ce_dc, _ = evaluate_policy_dp_cara(
                pols["Dynamic-CARA-2DSnell"], T=T, n_grid=101, K_max=K_max,
                sigma=sigma, delta_p=d, gamma=gamma, c_i=c_i, M0=M0, lam=lam, eta=eta
            )
            _, bombed = eval_policy_vectorized(
                pols["Dynamic-CARA-2DSnell"], c_i, M0, K_max,
                p_paths, k_paths, k_total, term_t, u_win, delta_p=d
            )
            row[f"{role}_DynRN_CE"] = ce_rn
            row[f"{role}_StaticCARA_CE"] = ce_sc
            row[f"{role}_DynCARA_CE"] = ce_dc
            row[f"{role}_Gain_vs_RN"] = ce_dc - ce_rn
            row[f"{role}_Gain_vs_SC"] = ce_dc - ce_sc
            row[f"{role}_BombPct"] = 100.0 * float(np.mean(bombed))
        rows.append(row)

    with open(os.path.join(OUT_DIR, "sensitivity_delta_v6.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_grid_convergence(n_trials=20000, T_steps=8, K_max=4, sigma=0.07, lam=0.08, eta=0.05,
                         gamma=0.50, M0=1.0, seed=42):
    """
    Grid convergence across nested grids N_g in {101, 201, 401} (constant Delta p = 0.14):
      - Beta(2.2, 2.2) DP Theoretical CE
      - p_0 = 0.50 DP Theoretical CE
      - max_{p, k} |CE_0^(N_g)(p, k) - CE_0^(401)(p, k)| on shared grid points
      - Policy action disagreement rate vs N_g = 401 across all (t, k, j)
      - 20,000-trial simulated bomb rate under Beta(2.2, 2.2)
    """
    T = T_steps - 1
    p_paths, k_paths, k_total, term_t, u_win = generate_paths(
        n_trials, T_steps, K_max, sigma, lam, eta, seed=seed, kernel="binomial"
    )

    rows = []
    for role, c_i in [("Peasant", 1.0), ("Landlord", 2.0)]:
        sols = {}
        for ng in [101, 201, 401]:
            p_grid, V, cont, G, H, stop_pol = solve_2d_snell(
                T=T, n_grid=ng, K_max=K_max, sigma=sigma, delta_p=DELTA_FIXED,
                gamma=gamma, c_i=c_i, M0=M0, lam=lam, eta=eta, risk_neutral=False
            )
            _, ce_beta, ce_p05 = evaluate_policy_dp_cara(
                stop_pol, T=T, n_grid=ng, K_max=K_max, sigma=sigma, delta_p=DELTA_FIXED,
                gamma=gamma, c_i=c_i, M0=M0, lam=lam, eta=eta
            )
            sols[ng] = (p_grid, V, stop_pol, ce_beta, ce_p05)

        _, V_ref, pol_ref, _, _ = sols[401]
        # Convert V_0 to CE_0 elementwise for interpretable scale
        ce0_ref = -np.log(np.maximum(-gamma * V_ref[0], 1e-300)) / gamma

        for ng in [101, 201, 401]:
            p_grid, V, stop_pol, ce_beta, ce_p05 = sols[ng]
            stride = (401 - 1) // (ng - 1)  # 4 for 101, 2 for 201, 1 for 401
            ce0 = -np.log(np.maximum(-gamma * V[0], 1e-300)) / gamma
            max_ce_err = float(np.max(np.abs(ce0 - ce0_ref[:, ::stride])))
            max_v_err = float(np.max(np.abs(V[0] - V_ref[0, :, ::stride])))
            disagree = float(np.mean(stop_pol != pol_ref[:, :, ::stride]))

            _, bombed = eval_policy_vectorized(stop_pol, c_i, M0, K_max, p_paths, k_paths, k_total, term_t, u_win)
            rows.append({
                "role": role,
                "n_grid": ng,
                "dp_ce_beta": round(ce_beta, 4),
                "dp_ce_p05": round(ce_p05, 4),
                "max_ce0_err_vs_401": round(max_ce_err, 6),
                "max_v0_err_vs_401": round(max_v_err, 6),
                "policy_disagree_vs_401": round(disagree, 4),
                "sim_bomb_rate": round(float(np.mean(bombed)), 4),
            })

    with open(os.path.join(OUT_DIR, "grid_convergence_v6.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_misspecification_5seeds(n_trials=20000, T_steps=8, K_max=4, gamma=0.50, M0=1.0):
    """
    Out-of-sample misspecification & perturbation robustness (Scheme B + 5 independent seeds):
    Nominal policies solved ONCE at Binomial(sigma=0.07, lam=0.08, eta=0.05, Delta=0.14).
    Evaluated WITHOUT re-solving across 6 environments x 5 seeds x 20,000 trials.
    Reports Mean +/- SD of BOTH CE and 5% CVaR for Dynamic-RN, Static-CARA, and Nominal Dynamic-CARA.
    """
    T = T_steps - 1
    nom_sigma, nom_lam, nom_eta = 0.07, 0.08, 0.05
    seeds = [701, 702, 703, 704, 705]
    scenarios = [
        ("Nominal (Binomial)", "binomial", 0.07, 0.08, 0.05),
        ("Gaussian Martingale", "gaussian", 0.07, 0.08, 0.05),
        ("Asym-Jump Martingale", "asym_jump", 0.07, 0.08, 0.05),
        ("Perturbed eta=0.10", "binomial", 0.07, 0.08, 0.10),
        ("Perturbed lam=0.15", "binomial", 0.07, 0.15, 0.05),
        ("Perturbed sigma=0.12", "binomial", 0.12, 0.08, 0.05),
    ]

    nom_pols = {}
    for role, c_i in [("Peasant", 1.0), ("Landlord", 2.0)]:
        nom_pols[role] = build_all_policies_on_grid(
            T=T, n_grid=101, K_max=K_max, sigma=nom_sigma, delta_p=DELTA_FIXED,
            gamma=gamma, c_i=c_i, M0=M0, lam=nom_lam, eta=nom_eta
        )

    rows = []
    for idx_s, (sc_name, kern, sig_t, lam_t, eta_t) in enumerate(scenarios):
        for role, c_i in [("Peasant", 1.0), ("Landlord", 2.0)]:
            pols = nom_pols[role]
            stats = {k: [] for k in [
                "drn_ce", "sc_ce", "dca_ce", "gain_drn",
                "drn_cv", "sc_cv", "dca_cv"
            ]}
            for sd in seeds:
                p_paths, k_paths, k_total, term_t, u_win = generate_paths(
                    n_trials, T_steps, K_max, sig_t, lam_t, eta_t, seed=sd + 100 * idx_s, kernel=kern
                )
                p_drn, _ = eval_policy_vectorized(pols["Dynamic-RN-2DSnell"], c_i, M0, K_max, p_paths, k_paths, k_total, term_t, u_win)
                p_sc, _ = eval_policy_vectorized(pols["Static-CARA"], c_i, M0, K_max, p_paths, k_paths, k_total, term_t, u_win)
                p_dca, _ = eval_policy_vectorized(pols["Dynamic-CARA-2DSnell"], c_i, M0, K_max, p_paths, k_paths, k_total, term_t, u_win)

                c_drn = certainty_equivalent(p_drn, gamma)
                c_sc = certainty_equivalent(p_sc, gamma)
                c_dca = certainty_equivalent(p_dca, gamma)
                stats["drn_ce"].append(c_drn)
                stats["sc_ce"].append(c_sc)
                stats["dca_ce"].append(c_dca)
                stats["gain_drn"].append(c_dca - c_drn)
                stats["drn_cv"].append(cvar_lower(p_drn, 0.05))
                stats["sc_cv"].append(cvar_lower(p_sc, 0.05))
                stats["dca_cv"].append(cvar_lower(p_dca, 0.05))

            def ms(arr):
                a = np.array(arr)
                return round(float(np.mean(a)), 4), round(float(np.std(a, ddof=1)), 4)

            row = {"scenario": sc_name, "role": role}
            for k, arr in stats.items():
                m, s = ms(arr)
                row[f"{k}_mean"] = m
                row[f"{k}_sd"] = s
            rows.append(row)

    with open(os.path.join(OUT_DIR, "misspecification_robustness_v6.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    mc_rows, dp_diffs, boot_diffs = run_main_2x2_experiment()
    sens_rows = run_12_cell_sensitivity()
    delta_rows = run_delta_sensitivity()
    grid_rows = run_grid_convergence()
    misspec_rows = run_misspecification_5seeds()

    out = {
        "delta_fixed": DELTA_FIXED,
        "main_2x2": mc_rows,
        "dp_ce_diffs_beta": dp_diffs,
        "paired_bootstrap_5000_ce_diffs": boot_diffs,
        "sensitivity_12_cells_dp": sens_rows,
        "sensitivity_delta": delta_rows,
        "grid_convergence": grid_rows,
        "misspecification_5seeds": misspec_rows,
    }
    with open(os.path.join(OUT_DIR, "summary_v6.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
