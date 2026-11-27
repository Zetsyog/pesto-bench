#!/usr/bin/env bash
# Finetune Pluto tile sizes on PolyBench kernels, with static and dynamic
# OpenMP schedules.

# shellcheck source=benchmarks.sh
source "$(dirname "${BASH_SOURCE[0]}")/benchmarks.sh"

ALL_BENCHMARKS=("${PB_KERNELS[@]}" "${PB_STENCILS[@]}")

pb_require_polybench_dir
pb_require_pluto_bin
if [ -z "$CC" ]; then
    echo "CC is not set, defaulting to gcc"
    CC="gcc"
fi
if [ -z "$ENV_FILE" ]; then
    ENV_FILE="${ROOT_DIR}/env/omp32.env"
    echo "ENV_FILE is not set, defaulting to ${ENV_FILE}"
fi

LOG_DIR="./results/pluto_all/$(date +%Y-%m-%d)/"
FAILURE_DIR="./failure/pluto_all/$(date +%Y-%m-%d)/"

mkdir -p "${LOG_DIR}"
mkdir -p "${FAILURE_DIR}"

EXTRA_FLAGS="-lm -DEXTRALARGE_DATASET -DPOLYBENCH_TIME"

PLUTO_FLAGS="--tile --parallel --diamond-tile --nounroll --prevector"
PLUTO_VEC_PRAGMA="#pragma GCC ivdep"

mkdir -p "${FAILURE_DIR}/static/"
mkdir -p "${FAILURE_DIR}/dynamic/"

for benchmark in "${ALL_BENCHMARKS[@]}"; do
    benchmark_name=$(basename "$benchmark")

    orig_src="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.c"

    for schedule in "static" "dynamic"; do
        log_file="${LOG_DIR}/$(date +%Y-%m-%d-%H%M%S)_${benchmark_name}_pluto_$schedule.log"

        echo "Benching $orig_src"
        echo "OMP $schedule"
        cmd=(
            python3
            "${FINETUNE_BIN}"
            "${POLYBENCH_DIR}/utilities/polybench.c"
            "${orig_src}"
            -I "${POLYBENCH_DIR}/utilities"
            --log-file "${log_file}"
            --compiler-bin "${CC}"
            --pluto "${PLUTO_BIN}"
            --pluto-flags="${PLUTO_FLAGS}"
            --pluto-custom-vec-pragma="${PLUTO_VEC_PRAGMA}"
            --output-dump-baseline "${POLYBENCH_DIR}/utilities/polybench.c" "${orig_src}"
            --compiler-extra-flags="${EXTRA_FLAGS}"
            --env "$ENV_FILE"
            --force-omp-schedule "$schedule"
            --save-incorrect-sources "${FAILURE_DIR}/$schedule/"
            --param T0 "[4,512,pow2]"
            --param T1 "[4,512,pow2]"
            --param T2 "[4,512,pow2]"
            --param T3 "[4,256,pow2]"
            --timeout 4
        )
        echo "Running command:"
        echo "${cmd[@]}"
        "${cmd[@]}"
    done
done
