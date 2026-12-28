# DARTH-style and Quake-APS-style stopping vs patience, LAET-style and the oracle (1,024 lists)

Work change vs fixed nprobe (centroid order) at the test recall each rule actually reached (in parentheses), mean of index seeds 0-2, 95% two-level (seed x query) bootstrap interval, then the share of the oracle's saving the rule recovers. Oracle: per-query budget chosen with the test truth at exactly the target (a ceiling, = 100%). Tuned rules are tuned on ivf-tune's check slice; *declared* rows run the published rule with its threshold set to the target and no tuning. DARTH-style and Quake-APS-style are reimplementations on our fixed index (see darth_quake.py); patience+bias is patience in ivf-tune's biased order (no biases were kept on NYTimes). No test query is used for training or tuning.

| Dataset | Target | Patience | Patience+bias | LAET-style | DARTH-style (declared) | DARTH-style (tuned) | Quake-APS-style (declared) | Quake-APS-style (tuned) | Oracle |
|---|---:|---|---|---|---|---|---|---|---|
| nytimes-256-angular | 0.90 | -26.6% [-29.4%, -23.5%] (0.896) 35% | - | -41.8% [-43.0%, -40.3%] (0.896) 56% | -39.9% [-41.4%, -38.2%] (0.932) 53% | -36.3% [-38.0%, -34.5%] (0.896) 48% | -19.3% [-20.1%, -18.5%] (0.870) 26% | -24.8% [-26.1%, -23.6%] (0.895) 33% | -75.1% [-76.0%, -74.2%] |
| nytimes-256-angular | 0.95 | -25.5% [-27.6%, -23.2%] (0.947) 33% | - | -42.7% [-44.1%, -41.2%] (0.947) 55% | -43.0% [-44.4%, -41.6%] (0.964) 56% | -42.8% [-44.2%, -41.4%] (0.948) 56% | -16.5% [-17.2%, -15.8%] (0.878) 21% | -26.9% [-28.1%, -25.6%] (0.947) 35% | -77.1% [-77.6%, -76.5%] |
| nytimes-256-angular | 0.99 | -21.1% [-22.6%, -19.6%] (0.990) 27% | - | -34.5% [-36.5%, -32.6%] (0.989) 44% | -39.2% [-40.6%, -37.7%] (0.991) 49% | -39.6% [-40.9%, -38.0%] (0.990) 50% | -11.8% [-12.3%, -11.2%] (0.883) 15% | -22.8% [-24.0%, -21.6%] (0.989) 29% | -79.2% [-79.7%, -78.7%] |
| turing-1M | 0.90 | -6.7% [-8.7%, -4.9%] (0.900) 12% | -17.9% [-19.7%, -16.3%] (0.902) 31% | -9.0% [-10.3%, -7.6%] (0.899) 16% | -4.0% [-5.1%, -2.8%] (0.902) 7% | -4.4% [-5.8%, -3.0%] (0.900) 8% | -5.2% [-5.7%, -4.7%] (0.845) 9% | -7.4% [-8.3%, -6.6%] (0.900) 13% | -57.0% [-57.9%, -56.1%] |
| turing-1M | 0.95 | -6.1% [-8.0%, -4.3%] (0.950) 10% | -17.8% [-19.9%, -15.6%] (0.950) 29% | -8.0% [-9.5%, -6.5%] (0.949) 13% | -4.5% [-5.5%, -3.4%] (0.951) 7% | -4.3% [-5.3%, -3.3%] (0.951) 7% | -3.9% [-4.3%, -3.6%] (0.864) 6% | -7.2% [-8.2%, -6.1%] (0.950) 12% | -61.0% [-61.8%, -60.2%] |
| turing-1M | 0.99 | -3.2% [-4.8%, -1.1%] (0.990) 5% | -13.9% [-15.4%, -12.2%] (0.990) 20% | +7.1% [+4.6%, +9.5%] (0.990) -10% | -2.7% [-3.9%, -1.5%] (0.990) 4% | -2.7% [-3.9%, -1.5%] (0.991) 4% | -1.5% [-1.7%, -1.3%] (0.878) 2% | -4.8% [-5.6%, -4.1%] (0.991) 7% | -68.2% [-68.9%, -67.6%] |

## Settings chosen (mean over seeds) and model fit

| Dataset | Target | DARTH tuned Rt | Quake tuned (f_M, threshold) | Quake declared mean lists | Quake ceiling f_M=0.10 |
|---|---:|---:|---|---:|---:|
| nytimes-256-angular | 0.90 | [0.835, 0.83, 0.82] | [(0.25, 0.755), (0.25, 0.7475), (0.25, 0.74)] | 64.4 | 0.884 |
| nytimes-256-angular | 0.95 | [0.9225, 0.9225, 0.92] | [(0.5, 0.7925), (0.5, 0.79), (0.5, 0.79)] | 75.6 | 0.884 |
| nytimes-256-angular | 0.99 | [0.99, 0.99, 0.9875] | [('cap', 0.9225), ('cap', 0.935), ('cap', 0.93)] | 87.7 | 0.884 |
| turing-1M | 0.90 | [0.895, 0.9025, 0.895] | [(0.25, 0.8375), (0.25, 0.8475), (0.25, 0.8375)] | 68.2 | 0.881 |
| turing-1M | 0.95 | [0.945, 0.9525, 0.95] | [(0.5, 0.8625), (0.5, 0.87), (0.5, 0.87)] | 83.1 | 0.881 |
| turing-1M | 0.99 | [0.99, 0.99, 0.9925] | [('cap', 0.975), ('cap', 0.9775), ('cap', 0.98)] | 97.7 | 0.881 |

| Dataset | DARTH train R^2 (recall) | DARTH check / test R^2 (sampled) | seconds per seed |
|---|---:|---:|---:|
| nytimes-256-angular | 0.733 | 0.659 / 0.661 | 143 |
| turing-1M | 0.635 | 0.588 / 0.590 | 402 |

## Notes

- Implementation: both rules are reimplemented in this harness after the authors' MIT-licensed code (DARTH: github.com/MChatzakis/DARTH, classic IVF predictor, 11 features, LightGBM 100 trees, ipi/mpi = distsRt/8, /40; Quake: github.com/marius-team/quake, geometry.h recall profile and serial_scan stopping). Not the authors' binaries: DARTH's repo is a Faiss fork and Quake maintains its own partitions; here both run on the same cached Faiss IVF-Flat indexes. DARTH training keeps 300 of each training query's every-10-distance observations (uniform draw) to bound cost.
- Datasets: NYTimes (largest patience gain) and Turing (smallest). Total machine time 27.4 min under the shared lock (GPU scan, peak 3.2 GB VRAM, 2.7 GB RSS), plus about 3 min of smoke tests.
- Quake-APS declared (f_M = 0.10, the code default) never reaches the target: its 102 candidate lists cap test recall at 0.88. It is compared at the recall it reached, which flatters it.
- No DARTH-style or Quake-APS-style row does more work than fixed nprobe (every interval is below zero). LAET-style on Turing at 0.99 does (+7.1%), from learned_stop.py.
- Oracle share: the rule's saving divided by the oracle's saving at the target (the oracle uses the test truth).
