#!/usr/bin/env bash
# Generate the input matrices read by cholesky and lu with
# -DREAD_FROM_INPUT_FILE=<file> (patches/polybench_init_from_data_file.patch),
# which skips their slow init_array.
#
# Usage: scripts/polybench/gen_input_files.sh [SIZE...]
#   SIZE: a PolyBench dataset name without _DATASET (default: EXTRALARGE XL2).
# Output: $PB_DATASET_DIR (default <repo>/dataset)/cholesky_<suffix>.bin, with
#   suffix xl for EXTRALARGE, <n>xl for XL<n>, the lowercase name otherwise.
# lu uses the same matrix as cholesky (same N, same init), so one file serves both.
#
# The program runs to completion after writing the matrix, so large sizes take
# a while (sequential cholesky).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DATASET_DIR="${PB_DATASET_DIR:-${ROOT_DIR}/dataset}"
CC="${CC:-gcc}"

if [ -z "${POLYBENCH_DIR:-}" ] || [ ! -d "${POLYBENCH_DIR}" ]; then
	echo "POLYBENCH_DIR ('${POLYBENCH_DIR:-}') is not a valid directory. Run 'source sourceme' first."
	exit 1
fi
CHOLESKY="${POLYBENCH_DIR}/linear-algebra/solvers/cholesky"
if ! grep -q STORE_IN_ARRAY "${CHOLESKY}/cholesky.c"; then
	echo "cholesky.c is not patched: run scripts/fetch_deps.sh."
	exit 1
fi

function suffix_of() {
	case "$1" in
	EXTRALARGE) echo "xl" ;;
	XL[0-9]*) echo "${1#XL}xl" ;;
	*) echo "${1,,}" ;;
	esac
}

SIZES=("$@")
if [ "${#SIZES[@]}" -eq 0 ]; then
	SIZES=(EXTRALARGE XL2)
fi

mkdir -p "${DATASET_DIR}"
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT

for size in "${SIZES[@]}"; do
	out="${DATASET_DIR}/cholesky_$(suffix_of "${size}").bin"
	echo "cholesky ${size}_DATASET -> ${out}"
	"${CC}" -O2 -I "${POLYBENCH_DIR}/utilities" -I "${CHOLESKY}" \
		"${POLYBENCH_DIR}/utilities/polybench.c" "${CHOLESKY}/cholesky.c" \
		-o "${work}/cholesky" -lm -DSTORE_IN_ARRAY "-D${size}_DATASET"
	(cd "${work}" && ./cholesky >/dev/null)
	mv "${work}/input.dump" "${out}"
done
