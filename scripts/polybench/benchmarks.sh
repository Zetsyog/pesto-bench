# shellcheck shell=bash
# Shared PolyBench benchmark lists and paths. Source this file from the
# scripts in scripts/polybench/.
# shellcheck disable=SC2034 # variables are used by the sourcing scripts

PB_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${PB_SCRIPT_DIR}/../.." && pwd)"
FINETUNE_BIN="${ROOT_DIR}/tools/finetune"

# Non-stencil kernels (symm, durbin, ludcmp, deriche, floyd-warshall and
# nussinov are not in this list; the article experiments have their own
# lists in experiments/article.toml).
PB_KERNELS=(
    "datamining/correlation"
    "datamining/covariance"
    "linear-algebra/blas/gemm"
    "linear-algebra/blas/gemver"
    "linear-algebra/blas/gesummv"
    "linear-algebra/blas/syr2k"
    "linear-algebra/blas/syrk"
    "linear-algebra/blas/trmm"
    "linear-algebra/kernels/2mm"
    "linear-algebra/kernels/3mm"
    "linear-algebra/kernels/atax"
    "linear-algebra/kernels/bicg"
    "linear-algebra/kernels/doitgen"
    "linear-algebra/kernels/mvt"
    "linear-algebra/solvers/cholesky"
    "linear-algebra/solvers/gramschmidt"
    "linear-algebra/solvers/lu"
)

# Stencils without adi
PB_STENCILS_NO_ADI=(
    "stencils/fdtd-2d"
    "stencils/heat-3d"
    "stencils/jacobi-1d"
    "stencils/jacobi-2d"
    "stencils/seidel-2d"
)

PB_STENCILS=(
    "stencils/adi"
    "${PB_STENCILS_NO_ADI[@]}"
)

# Exit if POLYBENCH_DIR is not a valid directory.
function pb_require_polybench_dir() {
    if [ -z "$POLYBENCH_DIR" ] || [ ! -d "$POLYBENCH_DIR" ]; then
        echo "POLYBENCH_DIR ('$POLYBENCH_DIR') is not a valid directory. Run 'source sourceme' first."
        exit 1
    fi
}

# Exit if PLUTO_BIN is not an executable.
function pb_require_pluto_bin() {
    if [ -z "$PLUTO_BIN" ] || [ ! -x "$PLUTO_BIN" ]; then
        echo "PLUTO_BIN ('$PLUTO_BIN') is not a valid executable. Run 'source sourceme' first."
        exit 1
    fi
}
