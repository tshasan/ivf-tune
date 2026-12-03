#!/usr/bin/env bash
# Fetch the benchmark data into benchmarks/data/ (about 3.2 GB). The 1B-vector big-ann files are cut to
# their first 1M rows with HTTP range requests.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data && cd data

ANN=http://ann-benchmarks.com
YANDEX=https://storage.yandexcloud.net/yandex-research/ann-datasets
MSFT=https://comp21storage.z5.web.core.windows.net/comp21

get() { [ -s "$1" ] || curl -fL --retry 3 ${3:+-r "$3"} -o "$1" "$2"; }

get sift-128-euclidean.hdf5   $ANN/sift-128-euclidean.hdf5 &
get glove-100-angular.hdf5    $ANN/glove-100-angular.hdf5 &
get nytimes-256-angular.hdf5  $ANN/nytimes-256-angular.hdf5 &
get deep-base.fbin            $YANDEX/DEEP/base.1B.fbin              0-384000007 &
get deep-learn.fbin           $YANDEX/DEEP/learn.350M.fbin           0-19200007 &
get deep-query.fbin           $YANDEX/DEEP/query.public.10K.fbin &
get t2i-base.fbin             $YANDEX/T2I/base.1B.fbin               0-800000007 &
get t2i-image-shift.raw       $YANDEX/T2I/base.1B.fbin               800000008-808000007 &
get t2i-learn.fbin            $YANDEX/T2I/query.learn.50M.fbin       0-40000007 &
get t2i-query.fbin            $YANDEX/T2I/query.public.100K.fbin     0-8000007 &
get turing-base.fbin          $MSFT/MSFT-TURING-ANNS/base1b.fbin     0-400000007 &
get turing-learn.fbin         $MSFT/MSFT-TURING-ANNS/query100K.fbin &
get turing-query.fbin         $MSFT/MSFT-TURING-ANNS/testQuery10K.fbin &
get spacev-base.i8bin         $MSFT/spacev1b/spacev1b_base.i8bin     0-100000007 &
get spacev-query.i8bin        $MSFT/spacev1b/query.i8bin &
wait
ls -l
