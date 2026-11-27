#!/usr/bin/env bash
# Finetune Pesto trapezoidal-tiled PolyBench stencils (<bench>.tpz.c, see
# gen_pesto.sh with suffix "tpz").

# shellcheck source=benchmarks.sh
source "$(dirname "${BASH_SOURCE[0]}")/benchmarks.sh"

ALL_BENCHMARKS=("${PB_STENCILS[@]}")

pb_require_polybench_dir
if [ -z "$CC" ]; then
    echo "CC is not set, defaulting to gcc"
    CC="gcc"
fi
if [ -z "$ENV_FILE" ]; then
    ENV_FILE="${ROOT_DIR}/env/omp32_spread.env"
    echo "ENV_FILE is not set, defaulting to ${ENV_FILE}"
fi

LOG_DIR="results/pesto_tpz/$(date +%Y-%m-%d)/"
FAILURE_DIR="failure/pesto_tpz/$(date +%Y-%m-%d)"

mkdir -p "${LOG_DIR}"
mkdir -p "${FAILURE_DIR}"

SUFFIX="tpz"

EXTRA_FLAGS="-lm -DEXTRALARGE_DATASET -DPOLYBENCH_TIME"

for benchmark in "${ALL_BENCHMARKS[@]}"; do
    benchmark_name=$(basename "$benchmark")

    orig_src="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.c"
    pesto_src="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.$SUFFIX.c"

    if [ ! -f "$pesto_src" ]; then
        echo "Source file $pesto_src does not exist. Skipping benchmark $benchmark_name."
        continue
    fi

    log_file="${LOG_DIR}/$(date +%Y-%m-%d-%H%M%S)_${benchmark_name}_pesto.log"

    echo "Benching $orig_src"
    echo "PESTO TPZ"
    cmd=(
        python3
        "${FINETUNE_BIN}"
        "${POLYBENCH_DIR}/utilities/polybench.c"
        "${pesto_src}"
        -I "${POLYBENCH_DIR}/utilities"
        --log-file "${log_file}"
        --compiler-bin "${CC}"
        --output-dump-baseline "${POLYBENCH_DIR}/utilities/polybench.c" "${orig_src}"
        "--compiler-extra-flags=${EXTRA_FLAGS}"
        --env "${ENV_FILE}"
        --save-incorrect-sources "${FAILURE_DIR}"
        --param DIV0 "[2,256,pow2]"
        --param DIV2 "[4,512,pow2]"
        --param D1_MIN_VOL "dyn[min,1]"
        --timeout 5
    )
    echo "Running command:"
    echo "${cmd[@]}"
    "${cmd[@]}"

done
