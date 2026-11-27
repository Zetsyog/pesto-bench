#!/usr/bin/env bash
# Finetune Pesto-generated NPDP benchmarks (<bench>.pesto.c, see gen_pesto.py),
# with static and dynamic OpenMP schedules.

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
if [ -z "$CC" ]; then
    echo "CC is not set, defaulting to gcc"
    CC="gcc"
fi
if [ -z "$ENV_FILE" ]; then
    ENV_FILE="${ROOT_DIR}/env/omp32.env"
    echo "ENV_FILE is not set, defaulting to ${ENV_FILE}"
fi

LOG_DIR="./results/npdp_pesto/$(date +%Y-%m-%d)/"

mkdir -p "${LOG_DIR}"

# -ffp-contract=off: required by NPDP_Bench so that original and transformed
# results match (mcc, mea).
CFLAGS="-march=native -O3 -fopenmp -ffp-contract=off"

# NPDP_RSEED is fixed so that the baseline and the variants dump the same results.
EXTRA_FLAGS="-lm -DN=2000 -DNPDP_TIME -DNPDP_RSEED=42"
DUMP_FLAGS="-DNPDP_DUMP"

for benchmark in "${ALL_BENCHMARKS[@]}"; do
    orig_src="${NPDP_DIR}/${benchmark}/${benchmark}.c"
    bench_src="${NPDP_DIR}/${benchmark}/${benchmark}.pesto.c"

    if [ ! -f "$bench_src" ]; then
        echo "Source file $bench_src does not exist. Skipping benchmark $benchmark."
        continue
    fi

    for schedule in "static" "dynamic"; do
        log_file="${LOG_DIR}/$(date +%Y-%m-%d-%H%M%S)_${benchmark}_pesto_$schedule.log"

        echo "Benching $bench_src"
        echo "OMP $schedule"
        cmd=(
            python3
            "${FINETUNE_BIN}"
            "${bench_src}"
            -I "${NPDP_DIR}/include"
            --log-file "${log_file}"
            --compiler-bin "${CC}"
            --compiler-cflags "${CFLAGS}"
            --output-dump-baseline "${orig_src}"
            --output-dump-flags="${DUMP_FLAGS}"
            --compiler-extra-flags="${EXTRA_FLAGS}"
            --env "$ENV_FILE"
            --force-omp-schedule "$schedule"
            --timeout 5
            --param DIV0 "[2,512,pow2]"
            --param DIV1 "[32,128,pow2]"
            --param DIV2 "[2,512,pow2]"
            --perf-nrun 5
            --perf-nmedianrun 3
        )
        echo "Running command:"
        echo "${cmd[@]}"
        "${cmd[@]}"
    done
done
