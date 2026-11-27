#!/usr/bin/env bash
# Finetune Pluto tile sizes on NPDP benchmarks, with static and dynamic
# OpenMP schedules.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FINETUNE_BIN="${ROOT_DIR}/tools/finetune.py"

ALL_BENCHMARKS=(
    "counting"
    "counting_im"
    "knuth"
    "mcc"
    "mcm"
    "mea"
    "nussinov"
    "nw"
    "sw"
    "sw3d"
    "triang"
    "zuker"
)

if [ -z "$NPDP_DIR" ] || [ ! -d "$NPDP_DIR" ]; then
    echo "NPDP_DIR ('$NPDP_DIR') is not a valid directory. Run 'source sourceme' first."
    exit 1
fi
if [ -z "$PLUTO_BIN" ] || [ ! -x "$PLUTO_BIN" ]; then
    echo "PLUTO_BIN ('$PLUTO_BIN') is not a valid executable. Run 'source sourceme' first."
    exit 1
fi
if [ -z "$CC" ]; then
    echo "CC is not set, defaulting to gcc"
    CC="gcc"
fi
if [ -z "$ENV_FILE" ]; then
    ENV_FILE="${ROOT_DIR}/env/omp32.env"
    echo "ENV_FILE is not set, defaulting to ${ENV_FILE}"
fi

LOG_DIR="./results/npdp_pluto/$(date +%Y-%m-%d)/"

mkdir -p "${LOG_DIR}"

# -ffp-contract=off: required by NPDP_Bench so that original and transformed
# results match (mcc, mea).
CFLAGS="-march=native -O3 -fopenmp -ffp-contract=off"
PLUTO_FLAGS="--tile --parallel --diamond-tile --nounroll --prevector"
PLUTO_VEC_PRAGMA="#pragma GCC ivdep"

# NPDP_RSEED is fixed so that the baseline and the variants dump the same results.
EXTRA_FLAGS="-lm -DN=2000 -DNPDP_TIME -DNPDP_RSEED=42"
DUMP_FLAGS="-DNPDP_DUMP"

for benchmark in "${ALL_BENCHMARKS[@]}"; do
    orig_src="${NPDP_DIR}/${benchmark}/${benchmark}.c"

    for schedule in "static" "dynamic"; do
        log_file="${LOG_DIR}/$(date +%Y-%m-%d-%H%M%S)_${benchmark}_pluto_$schedule.log"

        echo "Benching $orig_src"
        echo "OMP $schedule"
        cmd=(
            python3
            "${FINETUNE_BIN}"
            "${orig_src}"
            -I "${NPDP_DIR}/include"
            --log-file "${log_file}"
            --compiler-bin "${CC}"
            --compiler-cflags "${CFLAGS}"
            --pluto "${PLUTO_BIN}"
            --pluto-flags="${PLUTO_FLAGS}"
            --pluto-custom-vec-pragma="${PLUTO_VEC_PRAGMA}"
            --output-dump-baseline "${orig_src}"
            --output-dump-flags="${DUMP_FLAGS}"
            --compiler-extra-flags="${EXTRA_FLAGS}"
            --env "$ENV_FILE"
            --force-omp-schedule "$schedule"
            --timeout 5
            --param T0 "[2,512,pow2]"
            --param T1 "[2,512,pow2]"
            --param T2 "[2,512,pow2]"
            --perf-nrun 5
            --perf-nmedianrun 3
        )
        echo "Running command:"
        echo "${cmd[@]}"
        "${cmd[@]}"
    done
done
