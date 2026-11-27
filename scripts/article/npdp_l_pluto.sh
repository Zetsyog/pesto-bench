#!/usr/bin/env bash

FINETUNE_BIN="./tools/finetune.py"

ALL_BENCHMARKS=(
    # "counting"
	# "counting_im"
	# "mcm"
	# "knuth"
	# "triang"
	# "nussinov"
	"mcc"
	# "mea" # not supported by pesto
	# "nw"
	# "sw"
	# "sw3d" # not supported by pesto
	# "zuker" #not supported by pesto
)

smallKernels=(
	"knuth"
	"mcm"
	"nussinov"
)

if [ -z "$NPDP_DIR" ]; then
	echo "Please set NPDP_DIR environment variable to point to the NPDP directory."
	exit 1
fi
if [ ! -d "$NPDP_DIR" ]; then
	echo "NPDP_DIR ($NPDP_DIR) is not a valid directory."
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

mkdir -p "${LOG_DIR}"

EXTRA_FLAGS="-lm -DNPDP_TIME -DNPDP_RSEED=42 -DNPDP_FLUSH_CACHE"
# EXTRA_FLAGS="-lm  -DN=10400 -DM=10000 -DPOLYBENCH_TIME "

CFLAGS="-march=native -O3 -fopenmp"
PLUTO_FLAGS="--tile --parallel --diamond-tile --nounroll --prevector"
PLUTO_VEC_PRAGMA="#pragma GCC ivdep"

for benchmark in "${ALL_BENCHMARKS[@]}"; do
	orig_src="${NPDP_DIR}/${benchmark}/${benchmark}.c"

	OLD_EXTRA_FLAGS="$EXTRA_FLAGS"

	if [[ ! " ${smallKernels[*]} " =~ [[:space:]]${benchmark}[[:space:]] ]]; then
		EXTRA_FLAGS="$EXTRA_FLAGS -DN=2000"
	else
		EXTRA_FLAGS="$EXTRA_FLAGS -DN=4000"
	fi

	for schedule in "static" "dynamic" "guided"; do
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
			--compiler-extra-flags="${EXTRA_FLAGS}"
			--pluto "${PLUTO_BIN}"
			--pluto-flags="${PLUTO_FLAGS}"
			--pluto-custom-vec-pragma="${PLUTO_VEC_PRAGMA}"
			--output-dump-baseline "${orig_src}"
			--output-dump-flags="-DNPDP_DUMP"
			--env "$ENV_FILE"
			--force-omp-schedule "$schedule"
			--timeout 3
			--param T0 "[2,512,pow2]"
			--param T1 "[2,512,pow2]"
			--param T2 "[2,512,pow2]"
			# --param T0 "{256,128}"
			# --param T1 "{4,32}"
			# --param T2 "{256,64}"
			--perf-nrun 40
			--perf-nmedianrun 20
		)
		echo "Running command:"
		echo "${cmd[@]}"
		"${cmd[@]}"
	done

	EXTRA_FLAGS="$OLD_EXTRA_FLAGS"
done
