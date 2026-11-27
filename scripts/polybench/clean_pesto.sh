#!/usr/bin/env bash

# shellcheck source=benchmarks.sh
source "$(dirname "${BASH_SOURCE[0]}")/benchmarks.sh"

ALL_BENCHMARKS=("${PB_KERNELS[@]}" "${PB_STENCILS_NO_ADI[@]}")

# if there is at least one argument
if [ $# -lt 1 ]; then
    suffix="pesto"
else
    suffix="$1"
fi

for benchmark in "${ALL_BENCHMARKS[@]}"; do
    benchmark_name=$(basename "$benchmark")
    benchmark_dir=$(dirname "$benchmark")
    pesto_file="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.$suffix.c"

    if [ ! -f "$pesto_file" ]; then
        echo "Source file $pesto_file does not exist. Skipping benchmark $benchmark_name."
        continue
    fi
    echo "Cleaning $pesto_file"
    rm -f "$pesto_file" "${POLYBENCH_DIR}/${benchmark_dir}/${benchmark_name}.$suffix.trahrhe."*.h

done
