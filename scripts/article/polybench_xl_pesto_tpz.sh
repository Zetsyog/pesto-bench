#!/usr/bin/env bash

ALL_BENCHMARKS=(
	# "stencils/adi"
	# "stencils/fdtd-2d"
	# "stencils/heat-3d"
	# "stencils/jacobi-1d"
	# "stencils/jacobi-2d"
	"stencils/seidel-2d"
	# "linear-algebra/blas/symm"
	# "linear-algebra/solvers/cholesky"
	# "linear-algebra/solvers/lu"
	# "linear-algebra/solvers/trisolv"
	# "medley/nussinov"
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

SUFFIX="tpz"

EXTRA_FLAGS="-lm -DEXTRALARGE_DATASET -DPOLYBENCH_TIME -DREAD_FROM_INPUT_FILE=/home/rossetti/repos/pesto-bench/dataset/cholesky_xl.bin"

for benchmark in "${ALL_BENCHMARKS[@]}"; do
	benchmark_name=$(basename "$benchmark")

	orig_src="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.c"
	pesto_src="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.$SUFFIX.c"

	if [ ! -f "$orig_src" ]; then
		echo "Source file $orig_src does not exist. Skipping benchmark $benchmark_name."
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
		--output-dump-baseline "${POLYBENCH_DIR}/utilities/polybench.c" "${orig_src}"
		--compiler-bin "${CC}"
		"--compiler-extra-flags=${EXTRA_FLAGS}"
		--env "${ENV_FILE}"
		--timeout 3
		--gen-maxcut /home/rossetti/repos/pesto-bench/pesto/utilities/gen_maxcut.py
		# --param DIV0 "[2,64,pow2]"
		# --param DIV1 "[8,128,pow2]"
		# --param DIV2 "[4,256,pow2]"
		--param DIV0 "{5}"
		--param DIV1 "{64}"
		--param DIV2 "{2}"
		--perf-nrun 40
		--perf-nmedianrun 20
	)
	if [[ "$benchmark" == "stencils/heat-3d" ]]; then
		cmd+=("--param" "DIV3" "[4,128,pow2]")
	fi
	echo "Running command:"
	echo "${cmd[@]}"
	"${cmd[@]}"

done
