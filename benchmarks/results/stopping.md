Stopping rules at k=10 on the cached 1024-list IVF-Flat indexes. Work = nlist + number of
vectors in the opened lists (a work count, not a time). Cells are the change in mean work vs.
fixed nprobe with centroid routing, averaged over index seeds 0, 1, 2, with a 95% paired-bootstrap CI
(2,000 resamples over the 10,000 test queries, the same resamples for every method and seed).

**Equal recall.** Every rule except the exact safe stops is read at exactly the target mean
test recall@10, by linear interpolation along its own parameter (nprobe, patience, beta, tau),
the same way for all of them. This is a mixture of two neighbouring settings, as fixed nprobe
is in summarize.py. The oracles pick a per-query budget with the test truth: ceilings, not
rules. Exact safe stops always return recall 1.000 and are shown at that recall.

### Target recall@10 = 0.90

| Dataset | Fixed cent. work | Fixed ivf-tune | Patience cent. | Patience ivf-tune | Norm-gap | Relaxed ball | Oracle cent. | Oracle ivf-tune | Exact safe stop (best of 4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t2i-1M | 17,835 | -10.1% [-11.1%, -9.1%] | -11.5% [-12.2%, -10.8%] | -19.8% [-20.7%, -18.8%] | -6.8% [-7.4%, -6.2%] | +125.6% [+118.4%, +133.6%] | -55.3% [-56.4%, -54.2%] | -58.5% [-59.5%, -57.4%] | +5512.8% |
| deep-1M | 11,665 | -5.0% [-5.6%, -4.5%] | -10.8% [-11.4%, -10.3%] | -15.6% [-16.2%, -14.9%] | +1.1% [+0.4%, +1.7%] | +1.0% [-0.3%, +2.5%] | -45.3% [-46.2%, -44.3%] | -46.8% [-47.7%, -45.8%] | +6962.6% |
| turing-1M | 125,609 | -11.8% [-12.8%, -10.9%] | -6.7% [-7.4%, -6.0%] | -17.9% [-18.8%, -17.0%] | +35.5% [+33.8%, +37.1%] | +31.4% [+29.0%, +34.0%] | -57.0% [-57.7%, -56.2%] | -60.9% [-61.7%, -60.2%] | +696.6% |
| spacev-1M | 30,432 | +0.0% [+0.0%, +0.0%] | -11.2% [-12.0%, -10.5%] | -11.2% [-12.0%, -10.5%] | -0.7% [-1.2%, -0.3%] | +17.9% [+15.5%, +20.5%] | -57.5% [-58.6%, -56.3%] | -57.5% [-58.6%, -56.3%] | +3180.9% |
| sift-128-euclidean | 13,501 | +0.0% [+0.0%, +0.0%] | -7.7% [-8.3%, -7.2%] | -7.7% [-8.3%, -7.2%] | -1.4% [-1.9%, -1.0%] | +19.2% [+17.5%, +20.8%] | -43.7% [-44.4%, -42.9%] | -43.7% [-44.4%, -42.9%] | +3138.8% |
| glove-100-angular | 48,591 | +0.0% [+0.0%, +0.0%] | -22.4% [-23.1%, -21.7%] | -22.4% [-23.1%, -21.7%] | +7.2% [+5.6%, +8.6%] | +4.3% [+1.8%, +6.6%] | -63.8% [-64.8%, -62.7%] | -63.8% [-64.8%, -62.7%] | +2234.4% |
| nytimes-256-angular | 32,963 | +0.0% [+0.0%, +0.0%] | -26.5% [-27.4%, -25.5%] | -26.5% [-27.4%, -25.5%] | +184.9% [+179.4%, +190.3%] | -34.1% [-35.5%, -32.5%] | -75.1% [-75.9%, -74.2%] | -75.1% [-75.9%, -74.2%] | +624.8% |

### Target recall@10 = 0.95

| Dataset | Fixed cent. work | Fixed ivf-tune | Patience cent. | Patience ivf-tune | Norm-gap | Relaxed ball | Oracle cent. | Oracle ivf-tune | Exact safe stop (best of 4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t2i-1M | 33,853 | -7.1% [-8.4%, -5.7%] | -14.2% [-15.1%, -13.3%] | -19.8% [-21.0%, -18.7%] | +1.5% [+0.6%, +2.6%] | +115.3% [+108.8%, +122.5%] | -64.2% [-65.0%, -63.3%] | -66.6% [-67.3%, -65.7%] | +2857.2% |
| deep-1M | 19,793 | -6.8% [-7.6%, -6.1%] | -16.5% [-17.2%, -15.8%] | -20.9% [-21.7%, -20.2%] | -0.8% [-1.4%, -0.2%] | -3.5% [-5.3%, -1.6%] | -56.7% [-57.4%, -55.8%] | -58.1% [-58.8%, -57.3%] | +4062.4% |
| turing-1M | 232,219 | -11.7% [-12.6%, -10.7%] | -6.3% [-7.1%, -5.5%] | -17.9% [-18.9%, -16.9%] | +46.4% [+44.5%, +48.4%] | +37.5% [+34.6%, +40.4%] | -61.0% [-61.6%, -60.4%] | -65.0% [-65.6%, -64.4%] | +330.9% |
| spacev-1M | 65,514 | +0.0% [+0.0%, +0.0%] | -14.4% [-15.2%, -13.4%] | -14.4% [-15.2%, -13.4%] | +18.5% [+16.6%, +20.6%] | +21.4% [+18.0%, +24.7%] | -66.4% [-67.4%, -65.4%] | -66.4% [-67.4%, -65.4%] | +1424.1% |
| sift-128-euclidean | 21,147 | +0.0% [+0.0%, +0.0%] | -11.3% [-11.9%, -10.5%] | -11.3% [-11.9%, -10.5%] | -1.2% [-1.7%, -0.7%] | +19.1% [+17.2%, +21.3%] | -52.3% [-53.0%, -51.6%] | -52.3% [-53.0%, -51.6%] | +1967.9% |
| glove-100-angular | 105,055 | +0.0% [+0.0%, +0.0%] | -25.5% [-26.3%, -24.7%] | -25.5% [-26.3%, -24.7%] | +58.3% [+54.5%, +62.3%] | -0.8% [-3.5%, +1.7%] | -71.5% [-72.1%, -70.8%] | -71.5% [-72.1%, -70.8%] | +979.5% |
| nytimes-256-angular | 71,841 | +0.0% [+0.0%, +0.0%] | -25.1% [-26.1%, -24.1%] | -25.1% [-26.1%, -24.1%] | +127.2% [+121.7%, +132.8%] | -33.6% [-35.3%, -31.9%] | -77.1% [-77.6%, -76.6%] | -77.1% [-77.6%, -76.6%] | +232.5% |

### Target recall@10 = 0.99

| Dataset | Fixed cent. work | Fixed ivf-tune | Patience cent. | Patience ivf-tune | Norm-gap | Relaxed ball | Oracle cent. | Oracle ivf-tune | Exact safe stop (best of 4) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t2i-1M | 106,327 | -2.6% [-5.1%, -0.3%] | -17.3% [-19.1%, -15.7%] | -18.5% [-20.7%, -16.2%] | +70.0% [+64.0%, +76.2%] | +72.5% [+65.9%, +79.4%] | -79.0% [-79.6%, -78.3%] | -79.9% [-80.5%, -79.2%] | +841.5% |
| deep-1M | 51,030 | -6.5% [-8.0%, -5.3%] | -20.3% [-21.4%, -19.2%] | -25.7% [-27.1%, -24.5%] | +5.4% [+3.9%, +6.8%] | -8.8% [-12.2%, -5.9%] | -74.1% [-74.9%, -73.5%] | -75.3% [-75.9%, -74.7%] | +1514.5% |
| turing-1M | 508,820 | -8.3% [-9.4%, -7.4%] | -3.3% [-4.4%, -2.2%] | -13.7% [-14.9%, -12.6%] | +33.7% [+31.8%, +35.6%] | +30.4% [+27.6%, +33.0%] | -68.2% [-68.7%, -67.7%] | -71.7% [-72.2%, -71.2%] | +96.7% |
| spacev-1M | 234,850 | +0.0% [+0.0%, +0.0%] | -18.9% [-20.4%, -17.4%] | -18.9% [-20.4%, -17.4%] | +70.0% [+65.4%, +74.7%] | +15.6% [+10.8%, +20.7%] | -80.4% [-81.0%, -79.8%] | -80.4% [-81.0%, -79.8%] | +325.1% |
| sift-128-euclidean | 45,914 | +0.0% [+0.0%, +0.0%] | -14.8% [-16.0%, -13.7%] | -14.8% [-16.0%, -13.7%] | +2.1% [+1.0%, +2.9%] | +15.6% [+12.5%, +18.9%] | -68.0% [-68.7%, -67.5%] | -68.0% [-68.7%, -67.5%] | +852.4% |
| glove-100-angular | 319,479 | +0.0% [+0.0%, +0.0%] | -22.9% [-23.9%, -21.5%] | -22.9% [-23.9%, -21.5%] | +88.0% [+84.7%, +91.4%] | -2.1% [-5.5%, +0.8%] | -80.9% [-81.3%, -80.5%] | -80.9% [-81.3%, -80.5%] | +255.0% |
| nytimes-256-angular | 159,277 | +0.0% [+0.0%, +0.0%] | -21.0% [-22.1%, -19.8%] | -21.0% [-22.1%, -19.8%] | +36.8% [+34.4%, +39.2%] | -26.4% [-28.4%, -24.2%] | -79.2% [-79.6%, -78.8%] | -79.2% [-79.6%, -78.8%] | +50.0% |

### Deployable: parameters tuned on held-out queries

Patience, norm-gap tau and relaxed-ball beta tuned per target on ivf-tune's check slice of the
fit queries (3,000 queries per index seed that ivf_tune.fit used neither to fit the biases nor
to pick its arm), then run once on the test queries. Cells: work change (test recall@10
achieved). Patience is an integer, so its recall can overshoot.

| Dataset | Target | Patience cent. | Patience ivf-tune | Norm-gap | Relaxed ball |
|---|---:|---:|---:|---:|---:|
| t2i-1M | 0.90 | -7.3% (0.905) | -16.6% (0.904) | -8.1% (0.899) | +131.0% (0.902) |
| t2i-1M | 0.95 | -13.2% (0.951) | -19.7% (0.950) | +1.6% (0.950) | +114.4% (0.950) |
| t2i-1M | 0.99 | -15.9% (0.990) | -17.4% (0.990) | +77.6% (0.990) | +70.7% (0.990) |
| deep-1M | 0.90 | -3.5% (0.911) | -15.8% (0.900) | -2.7% (0.895) | -0.6% (0.898) |
| deep-1M | 0.95 | -14.9% (0.951) | -22.9% (0.948) | -6.3% (0.946) | -5.4% (0.948) |
| deep-1M | 0.99 | -24.2% (0.989) | -26.5% (0.990) | -5.0% (0.988) | -10.6% (0.990) |
| turing-1M | 0.90 | -6.9% (0.900) | -16.3% (0.902) | +34.0% (0.899) | +31.3% (0.900) |
| turing-1M | 0.95 | -6.2% (0.950) | -17.9% (0.950) | +45.7% (0.950) | +35.3% (0.949) |
| turing-1M | 0.99 | -3.6% (0.990) | -14.1% (0.990) | +35.3% (0.990) | +28.9% (0.989) |
| spacev-1M | 0.90 | -12.2% (0.899) | -12.2% (0.899) | -3.6% (0.898) | +11.8% (0.896) |
| spacev-1M | 0.95 | -16.8% (0.948) | -16.8% (0.948) | +13.3% (0.948) | +10.8% (0.945) |
| spacev-1M | 0.99 | -21.9% (0.989) | -21.9% (0.989) | +66.7% (0.990) | +4.0% (0.988) |
| sift-128-euclidean | 0.90 | +1.3% (0.914) | +1.3% (0.914) | -7.7% (0.891) | +22.5% (0.904) |
| sift-128-euclidean | 0.95 | -12.6% (0.949) | -12.6% (0.949) | -4.9% (0.947) | +25.5% (0.954) |
| sift-128-euclidean | 0.99 | -15.8% (0.990) | -15.8% (0.990) | -2.8% (0.989) | +22.2% (0.991) |
| glove-100-angular | 0.90 | -20.2% (0.902) | -20.2% (0.902) | +1.2% (0.897) | +1.7% (0.898) |
| glove-100-angular | 0.95 | -25.7% (0.950) | -25.7% (0.950) | +57.5% (0.950) | -4.2% (0.948) |
| glove-100-angular | 0.99 | -22.7% (0.990) | -22.7% (0.990) | +84.0% (0.989) | -4.0% (0.990) |
| nytimes-256-angular | 0.90 | -30.4% (0.896) | -30.4% (0.896) | +161.9% (0.895) | -36.3% (0.898) |
| nytimes-256-angular | 0.95 | -28.6% (0.947) | -28.6% (0.947) | +123.5% (0.948) | -36.1% (0.948) |
| nytimes-256-angular | 0.99 | -21.6% (0.990) | -21.6% (0.990) | +36.6% (0.990) | -28.9% (0.989) |

### Exact safe stops (recall 1.000)

| Dataset | Work change: ball prefix / ball skip / strong prefix / strong skip | Lists opened (strong skip, mean) |
|---|---|---:|
| t2i-1M | +2857.2% / +2857.2% / +2857.2% / +2857.2% (vs fixed @0.95) | 1,024 |
| deep-1M | +4892.8% / +4837.4% / +4273.5% / +4062.4% (vs fixed @0.95) | 849 |
| turing-1M | +331.1% / +331.1% / +331.0% / +330.9% (vs fixed @0.95) | 1,024 |
| spacev-1M | +1427.6% / +1427.5% / +1425.8% / +1424.1% (vs fixed @0.95) | 1,022 |
| sift-128-euclidean | +3440.2% / +2855.7% / +2306.3% / +1967.9% (vs fixed @0.95) | 483 |
| glove-100-angular | +980.0% / +979.9% / +979.8% / +979.5% (vs fixed @0.95) | 1,024 |
| nytimes-256-angular | +235.5% / +235.5% / +232.7% / +232.5% (vs fixed @0.95) | 1,015 |

Exact-safe-stop notes:
- Ball bound uses each list's exact maximum Euclidean radius around its centroid.
- Strong bound adds the exact all-Voronoi-bisector lower bound for L2, or the exact spherical-cap
  half-angle for unit-norm inner-product base vectors; T2I vectors are not unit norm, so it uses
  the ball bound only. SpaceV and SIFT are L2 datasets; NYTimes has 204 all-zero vectors, handled
  explicitly by the cap bound.
- The prefix and skipping ranks are computed exactly from the bound (see the module docstring),
  not by scanning lists. For verification, every opened list is scanned for 24 test queries per
  seed (12 random, 12 earliest stops): the retrieved distance multiset matches the exact truth
  distance multiset and the cached list-coverage recall is 1.000 for every query. Id-set recall
  can be below 1 when vectors tie or duplicate (NYTimes, int8 SpaceV) though distances are exact.
- 'prefix' opens lists in probe order until no remaining list can beat the running 10th score.
  'skip' additionally never opens a list whose bound is already below the running 10th score.

Patience is simulated exactly from each list's top-10 scores (cached per query): it counts the
same work a real search would do, but no wall-clock time is measured here.
