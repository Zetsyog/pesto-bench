#!/usr/bin/env bash

ALL_BENCHMARKS=(
    # "datamining/correlation"
    # "datamining/covariance"
    # "linear-algebra/blas/gemm"
    # "linear-algebra/blas/gemver"
    # "linear-algebra/blas/gesummv"
    # "linear-algebra/blas/symm"
    # "linear-algebra/blas/syr2k"
    # "linear-algebra/blas/syrk"
    # "linear-algebra/blas/trmm"
    # "linear-algebra/kernels/2mm"
    # "linear-algebra/kernels/3mm"
    # "linear-algebra/kernels/atax"
    # "linear-algebra/kernels/bicg"
    "linear-algebra/kernels/doitgen"
    # "linear-algebra/kernels/mvt"
    # "linear-algebra/solvers/gramschmidt"
    # "medley/deriche"

    # "linear-algebra/solvers/cholesky" # handle by tpz
    # "linear-algebra/solvers/durbin" # not supported
    # "linear-algebra/solvers/lu" # handled by tpz
    # "linear-algebra/solvers/ludcmp" # not supported
    # "linear-algebra/solvers/trisolv" # handled by tpz
    # "medley/floyd-warshall" # not supported
    # "medley/nussinov" # handled by tpz
    # "stencils/adi"
    # "stencils/fdtd-2d"  # handled by tpz
    # "stencils/heat-3d" # handled by tpz
    # "stencils/jacobi-1d" # handled by tpz
    # "stencils/jacobi-2d" # handled by tpz
    # "stencils/seidel-2d" # handled by tpz
)

non3dKernels=(
    "linear-algebra/kernels/atax"
    "linear-algebra/kernels/bicg"
    "linear-algebra/kernels/mvt"
    "linear-algebra/kernels/doitgen"
    "linear-algebra/blas/gesummv"
    "linear-algebra/blas/gemver"
    "linear-algebra/solvers/gramschmidt"
    "linear-algebra/solvers/lu"
    "medley/nussinov"
    "stencils/adi"
    "stencils/jacobi-1d"
)

FINETUNE_BIN="./tools/finetune.py"

if [ -z "$POLYBENCH_DIR" ]; then
    echo "Please set POLYBENCH_DIR environment variable to point to the PolyBench directory."
    exit 1
fi
if [ ! -d "$POLYBENCH_DIR" ]; then
    echo "POLYBENCH_DIR ($POLYBENCH_DIR) is not a valid directory."
    exit 1
fi
if [ -z "$CC" ]; then
    echo "CC is not set, defaulting to gcc"
    CC="gcc"
fi
if [ -z "$ENV_FILE" ]; then
    echo "ENV_FILE is not set, defaulting to env/omp32.env"
    ENV_FILE="./env/omp32.env"
fi

LOG_DIR="results/pesto_article/$(date +%Y-%m-%d)/"
FAILURE_DIR="failure/pesto_article/$(date +%Y-%m-%d)"

mkdir -p "${LOG_DIR}"
mkdir -p "${FAILURE_DIR}"

LOG_SUFFIX="hybrid"
SRC_SUFFIX="hybrid"

CFLAGS="-march=native -O3 -fopenmp"
EXTRA_FLAGS="-lm -DEXTRALARGE_DATASET -DPOLYBENCH_TIME -DREAD_FROM_INPUT_FILE=/home/rossetti/repos/pesto-bench/dataset/cholesky_xl.bin"

for benchmark in "${ALL_BENCHMARKS[@]}"; do
    benchmark_name=$(basename "$benchmark")

    orig_src="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.c"
    pesto_src="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.${SRC_SUFFIX}.c"

    if [ ! -f "$orig_src" ]; then
        echo "Source file $orig_src does not exist. Skipping benchmark $benchmark_name."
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
        --compiler-cflags="${CFLAGS}"
        --output-dump-baseline "${POLYBENCH_DIR}/utilities/polybench.c" "${orig_src}"
        --compiler-extra-flags="${EXTRA_FLAGS}"
        --env "$ENV_FILE"
        --save-incorrect-sources "${FAILURE_DIR}"
        --perf-nrun 40
        --perf-nmedianrun 20
        --timeout 3
        --param DIV0 "{64,96,128}"
        --param DIV1 "[8, 512, pow2]"
    )
    if [[ ! " ${non3dKernels[*]} " =~ [[:space:]]${benchmark}[[:space:]] ]]; then
        cmd+=(
            --param DIV2 "[2, 512, pow2]"
        )
    fi
    echo "Running command:"
    echo "${cmd[@]}"
    "${cmd[@]}"

done
