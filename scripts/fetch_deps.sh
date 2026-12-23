#!/usr/bin/env bash

# Fetch and build all dependencies (Pesto, Pluto, PolyBench, NPDP_Bench)
# into the repository root.

############################
# Configuration
############################
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PESTO_DIR="${ROOT_DIR}/pesto"
PESTO_BUILD_DIR="${PESTO_DIR}/build"
PESTO_GIT="https://gitlab.inria.fr/crossett/pesto.git"
PESTO_TAG="b9cf68e5feb64eafabff16a175c9ffde12e1fd4d"

PLUTO_DIR="${ROOT_DIR}/pluto"
PLUTO_VERSION=0.13.0
PLUTO_URL="https://github.com/bondhugula/pluto/releases/download/${PLUTO_VERSION}/pluto-${PLUTO_VERSION}.tgz"

POLYBENCH_DIR="${ROOT_DIR}/polybench"
POLYBENCH_VERSION="4.2.1-beta"
POLYBENCH_URL="https://downloads.sourceforge.net/project/polybench/polybench-c-${POLYBENCH_VERSION}.tar.gz"
POLYBENCH_SHA256="426519ee8443a5f2175de6a3e9328cda8917a5e33053d0e8f59855ab56d689a4"

NPDP_DIR="${ROOT_DIR}/NPDP_bench"
NPDP_GIT="https://github.com/Zetsyog/NPDP_Bench.git"
NPDP_TAG="d884c3819514fa128ee358db5f064aec7585f490"

############################
# Functions
############################

function fetch_pesto() {
	if [ -d "${PESTO_DIR}" ]; then
		if [ -f "${PESTO_BUILD_DIR}/cli/pesto" ]; then
			echo "Pesto already built. Skipping fetch."
			return
		else
			echo "Pesto directory exists but not built. Removing and re-fetching."
			rm -rf "${PESTO_DIR}"
		fi
	fi
	git clone "$PESTO_GIT" "${PESTO_DIR}" || exit 1
	git -C "${PESTO_DIR}" checkout "$PESTO_TAG" || exit 1
	(
		mkdir -p "${PESTO_BUILD_DIR}"
		cd "${PESTO_BUILD_DIR}" || exit 1
		cmake .. -DCMAKE_BUILD_TYPE=Release
		cmake --build . -j
	)
}

function fetch_pluto() {
	if [ -d "${PLUTO_DIR}" ]; then
		if [ -f "${PLUTO_DIR}/polycc" ]; then
			echo "Pluto already built. Skipping fetch."
			return
		else
			echo "Pluto directory exists but not built. Removing and re-fetching."
			rm -rf "${PLUTO_DIR}"
		fi
	fi
	(
		cd "${ROOT_DIR}" || exit 1
		wget -q "$PLUTO_URL" -O pluto.tar.gz || exit 1
		tar -xzf pluto.tar.gz
		rm pluto.tar.gz
		mv "pluto-${PLUTO_VERSION}" "${PLUTO_DIR}"
	) || exit 1
	(
		cd "${PLUTO_DIR}" || exit 1
		patch -p1 <"${ROOT_DIR}/patches/pluto-shebang-fix.patch"
		patch -p1 <"${ROOT_DIR}/patches/pluto-inscop-cc-fix.patch"
		# Pluto's bundled libs (piplib, ...) use pre-C23 code such as
		# K&R-style "f()" prototypes, which break under C23 (the default
		# since GCC 15). Pin gnu17 through CC rather than CFLAGS: pluto runs
		# its sub-configures without forwarding arguments, and piplib's
		# configure overwrites CFLAGS unconditionally.
		# ac_cv_prog_TEXI2DVI= : skip cloog's PDF manual, which needs a TeX
		# install whenever texi2dvi is on PATH.
		CC="${CC:-gcc} -std=gnu17" ac_cv_prog_TEXI2DVI='' ./configure
		make -j
	)
}

# Local patches to PolyBench, applied once (idempotent):
# - polybench_init_from_data_file.patch: cholesky and lu can read their input
#   matrix from a file (-DREAD_FROM_INPUT_FILE=<path>) instead of the slow
#   init_array, or write it (-DSTORE_IN_ARRAY, see
#   scripts/polybench/gen_input_files.sh).
POLYBENCH_PATCHES=(
	"polybench_init_from_data_file.patch"
)

function patch_polybench() {
	local p
	for p in "${POLYBENCH_PATCHES[@]}"; do
		if patch -d "${POLYBENCH_DIR}" -p1 -R --dry-run -s -f <"${ROOT_DIR}/patches/${p}" >/dev/null 2>&1; then
			echo "PolyBench patch ${p} already applied."
			continue
		fi
		patch -d "${POLYBENCH_DIR}" -p1 -s -N <"${ROOT_DIR}/patches/${p}" || {
			echo "Failed to apply PolyBench patch ${p}."
			exit 1
		}
		echo "Applied PolyBench patch ${p}."
	done
}

function fetch_polybench() {
	if [ -f "${POLYBENCH_DIR}/utilities/polybench.c" ]; then
		echo "PolyBench already fetched. Skipping."
		patch_polybench
		return
	fi
	rm -rf "${POLYBENCH_DIR}"
	(
		cd "${ROOT_DIR}" || exit 1
		wget -q "$POLYBENCH_URL" -O polybench.tar.gz || exit 1
		if ! echo "${POLYBENCH_SHA256}  polybench.tar.gz" | sha256sum -c --quiet; then
			echo "PolyBench archive checksum mismatch."
			rm -f polybench.tar.gz
			exit 1
		fi
		tar -xzf polybench.tar.gz
		rm polybench.tar.gz
		mv "polybench-c-${POLYBENCH_VERSION}" "${POLYBENCH_DIR}"
	) || exit 1
	# Extra XL2..XL6 dataset sizes (EXTRALARGE x2..x6)
	python3 "${ROOT_DIR}/scripts/polybench/add_xl_datasets.py" "${POLYBENCH_DIR}" || exit 1
	patch_polybench
}

function fetch_npdp_bench() {
	if [ -d "${NPDP_DIR}" ]; then
		if [ "$(git -C "${NPDP_DIR}" rev-parse HEAD 2>/dev/null)" == "${NPDP_TAG}" ]; then
			echo "NPDP_Bench already at ${NPDP_TAG}. Skipping."
			return
		fi
		echo "NPDP_Bench is not at ${NPDP_TAG}. Updating."
		if ! git -C "${NPDP_DIR}" fetch origin || ! git -C "${NPDP_DIR}" checkout "$NPDP_TAG"; then
			echo "Update failed. Re-cloning."
			rm -rf "${NPDP_DIR}"
		else
			return
		fi
	fi
	git clone "$NPDP_GIT" "${NPDP_DIR}" || exit 1
	git -C "${NPDP_DIR}" checkout "$NPDP_TAG" || exit 1
}

echo "Fetching dependencies..."
echo "Fetching pesto..."
fetch_pesto
echo "done."
echo "Syncing handtuned configs from Pesto tests..."
"${ROOT_DIR}/scripts/sync_configs.sh" || exit 1
echo "done."
echo "Fetching pluto..."
fetch_pluto
echo "done."
echo "Fetching PolyBench..."
fetch_polybench
echo "done."
echo "Fetching NPDP_Bench..."
fetch_npdp_bench
echo "done."
echo "All dependencies fetched."
