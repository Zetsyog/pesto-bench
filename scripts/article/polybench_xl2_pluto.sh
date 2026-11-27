#!/usr/bin/env bash

ALL_BENCHMARKS=(
	"datamining/correlation"
	"datamining/covariance"
	"linear-algebra/blas/gemm"
	"linear-algebra/blas/gemver"
	"linear-algebra/blas/gesummv"
	# "linear-algebra/blas/symm"
	"linear-algebra/blas/syr2k"
	"linear-algebra/blas/syrk"
	"linear-algebra/blas/trmm"
	"linear-algebra/kernels/2mm"
	"linear-algebra/kernels/3mm"
	"linear-algebra/kernels/atax"
	"linear-algebra/kernels/bicg"
	# "linear-algebra/kernels/doitgen"
	"linear-algebra/kernels/mvt"
	"linear-algebra/solvers/cholesky"
	# "linear-algebra/solvers/durbin"
	"linear-algebra/solvers/gramschmidt"
	"linear-algebra/solvers/lu"
	# "linear-algebra/solvers/ludcmp"
	"linear-algebra/solvers/trisolv"
	# "medley/deriche"
	# "medley/floyd-warshall"
	"medley/nussinov"
	# "stencils/adi"
	"stencils/fdtd-2d"
	# "stencils/heat-3d"
	"stencils/jacobi-1d"
	"stencils/jacobi-2d"
	"stencils/seidel-2d"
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
if [ -z "$PLUTO_BIN" ]; then
	echo "Please set PLUTO_BIN environment variable to point to the Pluto binary."
	exit 1
fi
if [ ! -x "$PLUTO_BIN" ]; then
	echo "PLUTO_BIN ($PLUTO_BIN) is not a valid executable."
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

LOG_DIR="./results/pluto_article/$(date +%Y-%m-%d)/"
FAILURE_DIR="./failure/pluto_article/$(date +%Y-%m-%d)/"

mkdir -p "${LOG_DIR}"
mkdir -p "${FAILURE_DIR}"

EXTRA_FLAGS="-lm -DPOLYBENCH_TIME -DXL2_DATASET -DREAD_FROM_INPUT_FILE=/home/rossetti/repos/pesto-bench/dataset/cholesky_2xl.bin"
# EXTRA_FLAGS="-lm  -DN=10400 -DM=10000 -DPOLYBENCH_TIME "

CFLAGS="-march=native -O3 -fopenmp"
PLUTO_FLAGS="--tile --parallel --nounroll --prevector"
PLUTO_VEC_PRAGMA="#pragma GCC ivdep"

mkdir -p "${FAILURE_DIR}/static/"
mkdir -p "${FAILURE_DIR}/dynamic/"

for benchmark in "${ALL_BENCHMARKS[@]}"; do
	benchmark_name=$(basename "$benchmark")

	orig_src="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.c"

	# for schedule in "static" "dynamic" "guided"; do
	for schedule in "guided, 1" "guided, 4" "guided, 8"; do
		schedule_name="${schedule//, /_}"
		log_file="${LOG_DIR}/$(date +%Y-%m-%d-%H%M%S)_${benchmark_name}_pluto_$schedule_name.log"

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
			--compiler-cflags "${CFLAGS}"
			--pluto "${PLUTO_BIN}"
			--pluto-flags="${PLUTO_FLAGS}"
			--pluto-custom-vec-pragma="${PLUTO_VEC_PRAGMA}"
			--output-dump-baseline "${POLYBENCH_DIR}/utilities/polybench.c" "${orig_src}"
			--compiler-extra-flags="${EXTRA_FLAGS}"
			--env "$ENV_FILE"
			--force-omp-schedule "$schedule"
			--save-incorrect-sources "${FAILURE_DIR}/$schedule_name/"
			--timeout 10
			# --param T0 "{128}"
			# --param T1 "{32}"
			--param T0 "[8,512,pow2]"
			--param T1 "[8,512,pow2]"
			--perf-nrun 5
			--perf-nmedianrun 3
		)
		if [[ ! " ${non3dKernels[*]} " =~ [[:space:]]${benchmark}[[:space:]] ]]; then
			cmd+=(
				--param T2 "[4, 512, pow2]"
			)
		fi
		if [[ "$benchmark" == "stencils/heat-3d" ]]; then
			cmd+=(
				--param T3 "[8,512,pow2]"
			)
		fi
		echo "Running command:"
		echo "${cmd[@]}"
		"${cmd[@]}"
	done
done
