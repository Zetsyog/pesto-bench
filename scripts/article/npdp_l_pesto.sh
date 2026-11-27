#!/usr/bin/env bash

FINETUNE_BIN="./tools/finetune.py"

ALL_BENCHMARKS=(
    "counting"
	"counting_im"
	"mcm"
	"knuth"
	"triang"
	"nussinov"
	"mcc"
	# "mea" # not supported by pesto
	"nw"
	"sw"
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
if [ -z "$CC" ]; then
	echo "CC is not set, defaulting to gcc"
	CC="gcc"
fi
if [ -z "$ENV_FILE" ]; then
	echo "ENV_FILE is not set, defaulting to env/omp32.env"
	ENV_FILE="./env/omp32.env"
fi

LOG_DIR="./results/pesto_article/$(date +%Y-%m-%d)/"

mkdir -p "${LOG_DIR}"

EXTRA_FLAGS="-lm -DNPDP_TIME -DNPDP_RSEED=42 -DNPDP_FLUSH_CACHE"
# EXTRA_FLAGS="-lm  -DN=10400 -DM=10000 -DPOLYBENCH_TIME "

CFLAGS="-march=native -O3 -fopenmp"

for benchmark in "${ALL_BENCHMARKS[@]}"; do
	orig_src="${NPDP_DIR}/${benchmark}/${benchmark}.c"
	target_src="${NPDP_DIR}/${benchmark}/${benchmark}.pesto.c"

	OLD_EXTRA_FLAGS="$EXTRA_FLAGS"

	if [[ ! " ${smallKernels[*]} " =~ [[:space:]]${benchmark}[[:space:]] ]]; then
		EXTRA_FLAGS="$EXTRA_FLAGS -DN=2000"
	else
		EXTRA_FLAGS="$EXTRA_FLAGS -DN=4000"
	fi

	log_file="${LOG_DIR}/$(date +%Y-%m-%d-%H%M%S)_${benchmark}_pesto.log"

	echo "Benching $target_src"
	cmd=(
		python3
		"${FINETUNE_BIN}"
		"${target_src}"
		-I "${NPDP_DIR}/include"
		--log-file "${log_file}"
		--compiler-bin "${CC}"
		--compiler-cflags "${CFLAGS}"
		--compiler-extra-flags="${EXTRA_FLAGS}"
		--output-dump-baseline "${orig_src}"
		--output-dump-flags="-DNPDP_DUMP"
		--env "$ENV_FILE"
		--timeout 5
		--gen-maxcut /home/rossetti/repos/pesto-bench/pesto/utilities/gen_maxcut.py
		--param DIV0 "[2,128,pow2]"
		--param DIV1 "[8,256,pow2]"
		--param DIV2 "[16,1024,pow2]"
		# --param DIV0 "{4}"
		# --param DIV1 "{64}"
		# --param DIV2 "{1024}"
		--perf-nrun 40
		--perf-nmedianrun 20
	)
	echo "Running command:"
	echo "${cmd[@]}"
	"${cmd[@]}"

	EXTRA_FLAGS="$OLD_EXTRA_FLAGS"
done
