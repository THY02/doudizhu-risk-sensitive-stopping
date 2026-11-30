# Risk-Sensitive Optimal Stopping under Asymmetric Payoffs and Exponential Multipliers

Reproducible code and numerical datasets for:

> **Risk-Sensitive Optimal Stopping under Asymmetric Payoffs and Exponential Multipliers: Analytical Thresholds, 2D Snell Envelopes, and Application to Dou Dizhu**  
> Hongyu Tang  
> School of Economics and Finance, Huaqiao University, Quanzhou 362021, Fujian, China  
> Contact: `hongyu.tang@stu.hqu.edu.cn`

## Repository Structure

```text
.
├── code/
│   ├── simulate_v2_comprehensive.py      # 2D DP Snell solver, 2x2 factorial MC + 5,000-resample CRN Bootstrap,
│   │                                     # 12-cell DP sensitivity grid, nested grid convergence (N_g=101/201/401),
│   │                                     # and 5-seed out-of-sample misspecification robustness tests
│   └── simulate_real_deck_doudizhu.py    # Restricted-pattern 52-card & 54-card three-player proof-of-concept
├── data/
│   ├── mc_20k_bootstrap_ci.csv           # Table 2: 2x2 factorial DP theoretical CE + 20,000-trial MC & 95% CIs
│   ├── sensitivity_gamma_eta.csv         # Table 3: 4x3 = 12-cell DP theoretical CE & 5-seed bomb rates
│   ├── grid_convergence_v6.csv           # Table 4: Nested grid convergence (N_g in {101, 201, 401})
│   ├── misspecification_robustness_v6.csv# Table 5: 5-seed out-of-sample misspecification (CE & 5% CVaR)
│   ├── real_deck_validation.csv          # Table 6: 52/54-card restricted-pattern proof-of-concept (5,000 deals/deck)
│   ├── theorem1_2_thresholds.csv         # Figure 1 data: Static RN & CARA thresholds
│   ├── theorem4_deterrence.csv           # Figure 2 data: Two-stage sequential deterrence margin
│   └── summary_v6.json                   # Complete machine-readable V6.0 verification summary
├── requirements.txt
└── LICENSE
```

## Quick Reproduction

Requires Python 3.9+ and `numpy`.

```bash
pip install -r requirements.txt

# 1. Run full 2D DP, 20,000-trial 2x2 factorial MC (5,000 Bootstrap resamples),
#    12-cell sensitivity, grid convergence, and 5-seed misspecification tests:
python3 code/simulate_v2_comprehensive.py

# 2. Run 52-card and 54-card restricted-pattern three-player card-deck proof-of-concept:
python3 code/simulate_real_deck_doudizhu.py
```

All random seeds (`42`, `101`--`404`, `701`--`705`, `2026`) and parameters (`Delta = 0.14`, `T = 7`, `K_max = 4`, `sigma = 0.07`, `lambda = 0.08`, `eta = 0.05`, `gamma = 0.50`) are hard-coded inside the scripts for exact reproducibility.

## License

This repository is released under the [MIT License](LICENSE).
