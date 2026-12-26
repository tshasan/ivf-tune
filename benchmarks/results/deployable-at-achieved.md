# Deployable stopping rules at the recall they reached

Each rule's parameter is tuned per target on ivf-tune's check slice (fit queries), then run once on the test queries. It reaches a test recall r near the target. Here its mean work is compared with fixed nprobe interpolated to exactly r along the same index's sweep, centroid order and ivf-tune order. Mean over index seeds 0-2. CI: two-level bootstrap (seed x query); the rule's resampled work comes from the cached v8 resamples, but its recall is held at the full-sample r (the per-query stops were not cached), so the interval covers work noise only.

| Dataset | Target | Rule | Achieved recall | vs fixed@target (old) | vs fixed cent. @achieved | vs fixed ivf-tune @achieved |
|---|---:|---|---:|---:|---|---|
| t2i-1M | 0.90 | patience_centroids | 0.905 | -7.3% | -12.1% [-14.4%, -9.7%] | -2.2% [-5.0%, +0.6%] |
| t2i-1M | 0.90 | patience_ivf_tune | 0.904 | -16.6% | -20.1% [-22.4%, -17.6%] | -11.0% [-13.4%, -8.7%] |
| t2i-1M | 0.90 | gap_centroids | 0.899 | -8.1% | -6.9% [-9.6%, -4.2%] | +3.5% [+0.4%, +6.7%] |
| t2i-1M | 0.90 | relaxed_ball | 0.902 | +131.0% | +125.3% [+116.7%, +134.3%] | +150.8% [+141.0%, +160.7%] |
| t2i-1M | 0.95 | patience_centroids | 0.951 | -13.2% | -14.2% [-16.8%, -11.6%] | -7.7% [-10.7%, -4.8%] |
| t2i-1M | 0.95 | patience_ivf_tune | 0.950 | -19.7% | -19.8% [-22.1%, -17.2%] | -13.6% [-16.5%, -10.9%] |
| t2i-1M | 0.95 | gap_centroids | 0.950 | +1.6% | +1.6% [-1.7%, +4.9%] | +9.3% [+5.5%, +13.3%] |
| t2i-1M | 0.95 | relaxed_ball | 0.950 | +114.4% | +115.9% [+108.2%, +123.8%] | +132.2% [+123.1%, +141.6%] |
| t2i-1M | 0.99 | patience_centroids | 0.990 | -15.9% | -17.3% [-20.7%, -13.7%] | -15.1% [-18.5%, -11.3%] |
| t2i-1M | 0.99 | patience_ivf_tune | 0.990 | -17.4% | -18.8% [-22.5%, -15.0%] | -16.4% [-19.8%, -13.1%] |
| t2i-1M | 0.99 | gap_centroids | 0.990 | +77.6% | +72.6% [+64.2%, +80.9%] | +76.9% [+69.1%, +87.1%] |
| t2i-1M | 0.99 | relaxed_ball | 0.990 | +70.7% | +72.3% [+65.2%, +79.5%] | +76.9% [+69.0%, +85.8%] |
| deep-1M | 0.90 | patience_centroids | 0.911 | -3.5% | -12.1% [-13.9%, -10.2%] | -7.4% [-9.3%, -5.4%] |
| deep-1M | 0.90 | patience_ivf_tune | 0.900 | -15.8% | -15.7% [-17.3%, -14.0%] | -11.2% [-12.9%, -9.3%] |
| deep-1M | 0.90 | gap_centroids | 0.895 | -2.7% | +1.0% [-1.3%, +3.5%] | +6.3% [+4.1%, +8.8%] |
| deep-1M | 0.90 | relaxed_ball | 0.898 | -0.6% | +1.2% [-0.5%, +2.9%] | +6.6% [+4.6%, +8.5%] |
| deep-1M | 0.95 | patience_centroids | 0.951 | -14.9% | -16.6% [-18.5%, -14.6%] | -10.9% [-13.0%, -8.7%] |
| deep-1M | 0.95 | patience_ivf_tune | 0.948 | -22.9% | -20.8% [-22.5%, -18.9%] | -15.3% [-17.3%, -13.3%] |
| deep-1M | 0.95 | gap_centroids | 0.946 | -6.3% | -0.8% [-3.2%, +1.9%] | +6.4% [+3.9%, +9.2%] |
| deep-1M | 0.95 | relaxed_ball | 0.948 | -5.4% | -3.3% [-5.2%, -1.3%] | +3.9% [+1.7%, +6.0%] |
| deep-1M | 0.99 | patience_centroids | 0.989 | -24.2% | -20.1% [-22.5%, -17.3%] | -14.2% [-17.8%, -11.1%] |
| deep-1M | 0.99 | patience_ivf_tune | 0.990 | -26.5% | -25.7% [-28.4%, -23.0%] | -20.8% [-23.2%, -17.9%] |
| deep-1M | 0.99 | gap_centroids | 0.988 | -5.0% | +3.9% [+0.3%, +7.3%] | +11.0% [+6.8%, +15.4%] |
| deep-1M | 0.99 | relaxed_ball | 0.990 | -10.6% | -8.9% [-11.7%, -6.2%] | -2.1% [-5.5%, +1.8%] |
| turing-1M | 0.90 | patience_centroids | 0.900 | -6.9% | -6.7% [-8.7%, -4.9%] | +5.8% [+3.6%, +7.9%] |
| turing-1M | 0.90 | patience_ivf_tune | 0.902 | -16.3% | -17.9% [-19.7%, -16.3%] | -6.9% [-8.9%, -5.2%] |
| turing-1M | 0.90 | gap_centroids | 0.899 | +34.0% | +35.2% [+30.9%, +39.3%] | +53.3% [+48.1%, +58.6%] |
| turing-1M | 0.90 | relaxed_ball | 0.900 | +31.3% | +31.4% [+28.4%, +34.3%] | +49.1% [+45.5%, +52.6%] |
| turing-1M | 0.95 | patience_centroids | 0.950 | -6.2% | -6.1% [-8.0%, -4.3%] | +6.2% [+4.1%, +8.2%] |
| turing-1M | 0.95 | patience_ivf_tune | 0.950 | -17.9% | -17.8% [-19.9%, -15.6%] | -7.0% [-8.9%, -5.3%] |
| turing-1M | 0.95 | gap_centroids | 0.950 | +45.7% | +46.6% [+42.3%, +50.7%] | +65.7% [+60.3%, +71.1%] |
| turing-1M | 0.95 | relaxed_ball | 0.949 | +35.3% | +37.6% [+33.8%, +41.5%] | +55.4% [+52.0%, +58.8%] |
| turing-1M | 0.99 | patience_centroids | 0.990 | -3.6% | -3.2% [-4.8%, -1.1%] | +5.8% [+3.9%, +7.8%] |
| turing-1M | 0.99 | patience_ivf_tune | 0.990 | -14.1% | -13.9% [-15.4%, -12.2%] | -5.9% [-7.6%, -4.1%] |
| turing-1M | 0.99 | gap_centroids | 0.990 | +35.3% | +33.2% [+30.3%, +36.0%] | +45.4% [+42.2%, +48.9%] |
| turing-1M | 0.99 | relaxed_ball | 0.989 | +28.9% | +31.3% [+28.3%, +34.3%] | +43.3% [+40.4%, +46.3%] |
| spacev-1M | 0.90 | patience_centroids | 0.899 | -12.2% | -11.3% [-13.9%, -8.5%] | -11.3% [-13.9%, -8.5%] |
| spacev-1M | 0.90 | patience_ivf_tune | 0.899 | -12.2% | -11.3% [-13.9%, -8.5%] | -11.3% [-13.9%, -8.5%] |
| spacev-1M | 0.90 | gap_centroids | 0.898 | -3.6% | -1.3% [-4.5%, +1.9%] | -1.3% [-4.5%, +1.9%] |
| spacev-1M | 0.90 | relaxed_ball | 0.896 | +11.8% | +17.1% [+13.8%, +20.5%] | +17.1% [+13.8%, +20.5%] |
| spacev-1M | 0.95 | patience_centroids | 0.948 | -16.8% | -14.3% [-17.1%, -11.2%] | -14.3% [-17.1%, -11.2%] |
| spacev-1M | 0.95 | patience_ivf_tune | 0.948 | -16.8% | -14.3% [-17.1%, -11.2%] | -14.3% [-17.1%, -11.2%] |
| spacev-1M | 0.95 | gap_centroids | 0.948 | +13.3% | +17.2% [+12.9%, +21.7%] | +17.2% [+12.9%, +21.7%] |
| spacev-1M | 0.95 | relaxed_ball | 0.945 | +10.8% | +21.1% [+16.6%, +26.3%] | +21.1% [+16.6%, +26.3%] |
| spacev-1M | 0.99 | patience_centroids | 0.989 | -21.9% | -18.6% [-21.5%, -15.6%] | -18.6% [-21.5%, -15.6%] |
| spacev-1M | 0.99 | patience_ivf_tune | 0.989 | -21.9% | -18.6% [-21.5%, -15.6%] | -18.6% [-21.5%, -15.6%] |
| spacev-1M | 0.99 | gap_centroids | 0.990 | +66.7% | +69.2% [+62.4%, +76.0%] | +69.2% [+62.4%, +76.0%] |
| spacev-1M | 0.99 | relaxed_ball | 0.988 | +4.0% | +15.8% [+11.7%, +20.4%] | +15.8% [+11.7%, +20.4%] |
| sift-128-euclidean | 0.90 | patience_centroids | 0.914 | +1.3% | -8.8% [-10.1%, -7.4%] | -8.8% [-10.1%, -7.4%] |
| sift-128-euclidean | 0.90 | patience_ivf_tune | 0.914 | +1.3% | -8.8% [-10.1%, -7.4%] | -8.8% [-10.1%, -7.4%] |
| sift-128-euclidean | 0.90 | gap_centroids | 0.891 | -7.7% | -1.7% [-3.5%, +0.1%] | -1.7% [-3.5%, +0.1%] |
| sift-128-euclidean | 0.90 | relaxed_ball | 0.904 | +22.5% | +19.2% [+17.0%, +21.5%] | +19.2% [+17.0%, +21.5%] |
| sift-128-euclidean | 0.95 | patience_centroids | 0.949 | -12.6% | -11.3% [-13.0%, -9.5%] | -11.3% [-13.0%, -9.5%] |
| sift-128-euclidean | 0.95 | patience_ivf_tune | 0.949 | -12.6% | -11.3% [-13.0%, -9.5%] | -11.3% [-13.0%, -9.5%] |
| sift-128-euclidean | 0.95 | gap_centroids | 0.947 | -4.9% | -1.2% [-3.2%, +0.7%] | -1.2% [-3.2%, +0.7%] |
| sift-128-euclidean | 0.95 | relaxed_ball | 0.954 | +25.5% | +18.9% [+16.7%, +21.1%] | +18.9% [+16.7%, +21.1%] |
| sift-128-euclidean | 0.99 | patience_centroids | 0.990 | -15.8% | -14.8% [-16.8%, -12.8%] | -14.8% [-16.8%, -12.8%] |
| sift-128-euclidean | 0.99 | patience_ivf_tune | 0.990 | -15.8% | -14.8% [-16.8%, -12.8%] | -14.8% [-16.8%, -12.8%] |
| sift-128-euclidean | 0.99 | gap_centroids | 0.989 | -2.8% | +1.1% [-1.3%, +3.8%] | +1.1% [-1.3%, +3.8%] |
| sift-128-euclidean | 0.99 | relaxed_ball | 0.991 | +22.2% | +15.4% [+12.2%, +18.4%] | +15.4% [+12.2%, +18.4%] |
| glove-100-angular | 0.90 | patience_centroids | 0.902 | -20.2% | -22.7% [-25.2%, -19.9%] | -22.7% [-25.2%, -19.9%] |
| glove-100-angular | 0.90 | patience_ivf_tune | 0.902 | -20.2% | -22.7% [-25.2%, -19.9%] | -22.7% [-25.2%, -19.9%] |
| glove-100-angular | 0.90 | gap_centroids | 0.897 | +1.2% | +5.6% [+1.7%, +10.3%] | +5.6% [+1.7%, +10.3%] |
| glove-100-angular | 0.90 | relaxed_ball | 0.898 | +1.7% | +4.4% [+1.0%, +8.1%] | +4.4% [+1.0%, +8.1%] |
| glove-100-angular | 0.95 | patience_centroids | 0.950 | -25.7% | -25.5% [-27.6%, -23.1%] | -25.5% [-27.6%, -23.1%] |
| glove-100-angular | 0.95 | patience_ivf_tune | 0.950 | -25.7% | -25.5% [-27.6%, -23.1%] | -25.5% [-27.6%, -23.1%] |
| glove-100-angular | 0.95 | gap_centroids | 0.950 | +57.5% | +57.8% [+51.9%, +64.7%] | +57.8% [+51.9%, +64.7%] |
| glove-100-angular | 0.95 | relaxed_ball | 0.948 | -4.2% | -0.8% [-4.0%, +2.6%] | -0.8% [-4.0%, +2.6%] |
| glove-100-angular | 0.99 | patience_centroids | 0.990 | -22.7% | -22.9% [-24.9%, -20.8%] | -22.9% [-24.9%, -20.8%] |
| glove-100-angular | 0.99 | patience_ivf_tune | 0.990 | -22.7% | -22.9% [-24.9%, -20.8%] | -22.9% [-24.9%, -20.8%] |
| glove-100-angular | 0.99 | gap_centroids | 0.989 | +84.0% | +89.2% [+82.9%, +96.2%] | +89.2% [+82.9%, +96.2%] |
| glove-100-angular | 0.99 | relaxed_ball | 0.990 | -4.0% | -2.3% [-5.2%, +0.9%] | -2.3% [-5.2%, +0.9%] |
| nytimes-256-angular | 0.90 | patience_centroids | 0.896 | -30.4% | -26.6% [-29.4%, -23.5%] | -26.6% [-29.4%, -23.5%] |
| nytimes-256-angular | 0.90 | patience_ivf_tune | 0.896 | -30.4% | -26.6% [-29.4%, -23.5%] | -26.6% [-29.4%, -23.5%] |
| nytimes-256-angular | 0.90 | gap_centroids | 0.895 | +161.9% | +183.2% [+166.9%, +199.9%] | +183.2% [+166.9%, +199.9%] |
| nytimes-256-angular | 0.90 | relaxed_ball | 0.898 | -36.3% | -33.7% [-36.0%, -31.4%] | -33.7% [-36.0%, -31.4%] |
| nytimes-256-angular | 0.95 | patience_centroids | 0.947 | -28.6% | -25.5% [-27.6%, -23.2%] | -25.5% [-27.6%, -23.2%] |
| nytimes-256-angular | 0.95 | patience_ivf_tune | 0.947 | -28.6% | -25.5% [-27.6%, -23.2%] | -25.5% [-27.6%, -23.2%] |
| nytimes-256-angular | 0.95 | gap_centroids | 0.948 | +123.5% | +131.9% [+122.5%, +141.1%] | +131.9% [+122.5%, +141.1%] |
| nytimes-256-angular | 0.95 | relaxed_ball | 0.948 | -36.1% | -33.7% [-35.8%, -31.6%] | -33.7% [-35.8%, -31.6%] |
| nytimes-256-angular | 0.99 | patience_centroids | 0.990 | -21.6% | -21.1% [-22.6%, -19.6%] | -21.1% [-22.6%, -19.6%] |
| nytimes-256-angular | 0.99 | patience_ivf_tune | 0.990 | -21.6% | -21.1% [-22.6%, -19.6%] | -21.1% [-22.6%, -19.6%] |
| nytimes-256-angular | 0.99 | gap_centroids | 0.990 | +36.6% | +37.3% [+34.3%, +40.7%] | +37.3% [+34.3%, +40.7%] |
| nytimes-256-angular | 0.99 | relaxed_ball | 0.989 | -28.9% | -27.0% [-28.6%, -25.3%] | -27.0% [-28.6%, -25.3%] |

## Ranges over 7 datasets x 3 targets (savings are negative)

- patience_centroids_tuned: -26.6% to -3.2% at achieved recall (old reading vs fixed@target: -30.4% to +1.3%)
- patience_ivf_tune_tuned: -26.6% to -8.8% at achieved recall (old reading vs fixed@target: -30.4% to +1.3%)
- gap_centroids_tuned: -6.9% to +183.2% at achieved recall (old reading vs fixed@target: -8.1% to +161.9%)
- relaxed_ball_tuned: -33.7% to +125.3% at achieved recall (old reading vs fixed@target: -36.3% to +131.0%)
- Patience cells worse than fixed nprobe at equal achieved recall: none
