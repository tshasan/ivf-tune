# Temperature-grid sensitivity: 28 pre-registered arms

Grid fixed before any result: tau_frac [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0] x gamma [0.0, 0.5, 1.0, 2.0], lam 1e-4, 400 Adam steps, fitted on the same fit rows as ivf_tune.fit (api._split, seed = index seed). `Select` is the fit-data number ivf_tune.fit picks its arm by (interpolated work at 0.95 on 3,000 held-out fit queries). Test columns: work change vs centroids at equal test recall (0.95). Chosen = arm with the lowest select work over the 28; its rank is among the 28 by test work at 0.95 (1 = best). Accepted = arms whose select gain passes fit's 1% check.

| Index | Default-8 choice: test | 28-grid choice (tau, gamma) | Its test change | Best test arm | Worst test arm | Rank of choice | Accepted arms |
|---|---:|---|---:|---:|---:|---:|---:|
| deep-1M.seed0 | -6.8% | 0.2, 1.0 | -6.8% | -6.8% | +1004.7% | 1/28 | 13/28 |
| deep-1M.seed1 | -6.8% | 0.2, 1.0 | -6.8% | -6.8% | +991.9% | 1/28 | 12/28 |
| deep-1M.seed2 | -6.9% | 0.2, 1.0 | -6.9% | -6.9% | +996.4% | 1/28 | 13/28 |
| t2i-1M.seed0 | -7.5% | 0.2, 1.0 | -7.5% | -7.5% | +813.5% | 1/28 | 12/28 |
| t2i-1M.seed1 | -6.7% | 0.1, 2.0 | -6.9% | -8.0% | +804.0% | 3/28 | 12/28 |
| t2i-1M.seed2 | -7.3% | 0.2, 1.0 | -7.3% | -7.3% | +830.1% | 1/28 | 12/28 |
| turing-1M.seed0 | -10.8% | 0.3, 0.5 | -10.8% | -11.0% | +102.6% | 2/28 | 16/28 |
| turing-1M.seed1 | -12.5% | 0.3, 1.0 | -12.5% | -12.5% | +104.7% | 1/28 | 18/28 |
| turing-1M.seed2 | -11.7% | 0.3, 1.0 | -11.7% | -11.7% | +102.2% | 1/28 | 17/28 |

## 28-grid choice, mean over index seeds, two-level CI

| Dataset | Target | Change | 95% CI |
|---|---:|---:|---|
| t2i-1M | 0.90 | -10.0% | [-11.7%, -8.4%] |
| t2i-1M | 0.95 | -7.2% | [-8.7%, -5.6%] |
| t2i-1M | 0.99 | -3.2% | [-6.1%, +0.1%] |
| deep-1M | 0.90 | -5.0% | [-6.0%, -4.1%] |
| deep-1M | 0.95 | -6.8% | [-7.7%, -5.9%] |
| deep-1M | 0.99 | -6.5% | [-8.6%, -4.7%] |
| turing-1M | 0.90 | -11.8% | [-13.0%, -10.6%] |
| turing-1M | 0.95 | -11.7% | [-13.1%, -10.3%] |
| turing-1M | 0.99 | -8.3% | [-9.7%, -7.2%] |
