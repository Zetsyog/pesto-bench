#!/usr/bin/env bash
# Finetune Pesto-generated PolyBench kernels (<bench>.pesto.c, see gen_pesto.sh).

# shellcheck source=benchmarks.sh
source "$(dirname "${BASH_SOURCE[0]}")/benchmarks.sh"

ALL_BENCHMARKS=("${PB_KERNELS[@]}")

pb_require_polybench_dir
if [ -z "$CC" ]; then
    echo "CC is not set, defaulting to gcc"
    CC="gcc"
fi
if [ -z "$ENV_FILE" ]; then
    ENV_FILE="${ROOT_DIR}/env/omp32.env"
    echo "ENV_FILE is not set, defaulting to ${ENV_FILE}"
fi

LOG_DIR="results/pesto/$(date +%Y-%m-%d)/"
FAILURE_DIR="failure/pesto/$(date +%Y-%m-%d)"

mkdir -p "${LOG_DIR}"
mkdir -p "${FAILURE_DIR}"

LOG_SUFFIX="pesto"
SRC_SUFFIX="pesto"

EXTRA_FLAGS="-lm -DEXTRALARGE_DATASET -DPOLYBENCH_TIME"

for benchmark in "${ALL_BENCHMARKS[@]}"; do
    benchmark_name=$(basename "$benchmark")

    orig_src="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.c"
    pesto_src="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.${SRC_SUFFIX}.c"

    if [ ! -f "$pesto_src" ]; then
        echo "Source file $pesto_src does not exist. Skipping benchmark $benchmark_name."
        continue
    fi

    log_file="${LOG_DIR}/$(date +%Y-%m-%d-%H%M%S)_${benchmark_name}_$LOG_SUFFIX.log"

    echo "Benching $orig_src"
    echo "PESTO STATIC"
    cmd=(
        python3
        "${FINETUNE_BIN}"
        "${POLYBENCH_DIR}/utilities/polybench.c"
        "${pesto_src}"
        -I "${POLYBENCH_DIR}/utilities"
        --log-file "${log_file}"
        --compiler-bin "${CC}"
        --output-dump-baseline "${POLYBENCH_DIR}/utilities/polybench.c" "${orig_src}"
        --compiler-extra-flags="${EXTRA_FLAGS}"
        --env "${ENV_FILE}"
        --force-omp-schedule static
        --save-incorrect-sources "${FAILURE_DIR}"
        --param DIV0 "[8, 256, pow2]"
        --param DIV1 "[8, 512, pow2]"
        --param DIV2 "[8, 512, pow2]"
    )
    echo "Running command:"
    echo "${cmd[@]}"
    "${cmd[@]}"

done
