# ivf-tune's 8 arms on the select slice (fit data only)

Interpolated work at 0.95 recall on the select slice (3,000 fit queries never used to fit the biases), per arm, vs centroids on the same rows. These are the numbers `ivf_tune.fit` chose the arm from; no test query is involved. Grid: tau_frac {0.1, 0.2, 0.3, 0.5} x gamma {0.5, 1.0}.

| Index | Routing | Best arm (tau, gamma) | Best | 2nd best | Worst | Best tau at grid edge |
|---|---|---|---:|---:|---:|---|
| deep-1M.nlist4096.seed0 | biases | 0.2, 1.0 | -4.8% | -3.9% | +17.0% | no |
| deep-1M.nlist4096.seed1 | biases | 0.2, 1.0 | -4.1% | -3.2% | +16.7% | no |
| deep-1M.nlist4096.seed2 | biases | 0.2, 1.0 | -5.3% | -4.6% | +15.4% | no |
| deep-1M.seed0 | biases | 0.2, 1.0 | -6.1% | -6.0% | +51.3% | no |
| deep-1M.seed1 | biases | 0.2, 1.0 | -5.6% | -5.4% | +61.2% | no |
| deep-1M.seed2 | biases | 0.2, 1.0 | -5.9% | -5.2% | +55.8% | no |
| glove-100-angular.seed0 | centroids | 0.2, 1.0 | -0.4% | +3.1% | +73.1% | no |
| glove-100-angular.seed1 | centroids | 0.1, 1.0 | +2.1% | +2.5% | +75.2% | yes |
| glove-100-angular.seed2 | centroids | 0.2, 1.0 | +1.2% | +3.5% | +77.7% | no |
| nytimes-256-angular.nlist4096.seed0 | centroids | 0.2, 1.0 | +11.1% | +12.2% | +116.6% | no |
| nytimes-256-angular.nlist4096.seed1 | centroids | 0.2, 1.0 | +9.0% | +9.1% | +110.2% | no |
| nytimes-256-angular.nlist4096.seed2 | centroids | 0.1, 1.0 | +7.1% | +7.8% | +124.9% | yes |
| nytimes-256-angular.seed0 | centroids | 0.2, 1.0 | +1.5% | +2.4% | +38.5% | no |
| nytimes-256-angular.seed1 | centroids | 0.2, 1.0 | +2.0% | +2.3% | +42.3% | no |
| nytimes-256-angular.seed2 | centroids | 0.2, 1.0 | +4.5% | +5.1% | +53.1% | no |
| sift-128-euclidean.seed0 | centroids | 0.2, 1.0 | +0.0% | +0.0% | +0.0% | no |
| sift-128-euclidean.seed1 | centroids | 0.5, 1.0 | -0.1% | -0.1% | -0.0% | yes |
| sift-128-euclidean.seed2 | centroids | 0.5, 0.5 | -0.0% | -0.0% | +0.0% | yes |
| spacev-1M.seed0 | centroids | 0.5, 0.5 | -0.4% | -0.3% | -0.1% | yes |
| spacev-1M.seed1 | centroids | 0.5, 0.5 | -0.4% | -0.3% | -0.0% | yes |
| spacev-1M.seed2 | centroids | 0.5, 0.5 | -0.7% | -0.7% | -0.2% | yes |
| t2i-1M.nlist4096.seed0 | biases | 0.2, 1.0 | -6.6% | -4.9% | +75.0% | no |
| t2i-1M.nlist4096.seed1 | biases | 0.2, 1.0 | -8.3% | -7.1% | +62.7% | no |
| t2i-1M.nlist4096.seed2 | biases | 0.2, 1.0 | -8.6% | -8.0% | +67.4% | no |
| t2i-1M.seed0 | biases | 0.2, 1.0 | -9.9% | -8.0% | +80.2% | no |
| t2i-1M.seed1 | biases | 0.1, 1.0 | -7.4% | -6.7% | +80.4% | yes |
| t2i-1M.seed2 | biases | 0.2, 1.0 | -9.0% | -7.7% | +85.9% | no |
| turing-1M.seed0 | biases | 0.3, 0.5 | -10.9% | -10.3% | +2.4% | no |
| turing-1M.seed1 | biases | 0.3, 1.0 | -12.8% | -12.1% | -4.2% | no |
| turing-1M.seed2 | biases | 0.3, 1.0 | -11.4% | -10.7% | +1.6% | no |

Best tau across indexes: 0.1: 3, 0.2: 19, 0.3: 3, 0.5: 5
