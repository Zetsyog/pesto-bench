#!/usr/bin/env bash
# Generate Pesto-transformed PolyBench sources (<bench>.<suffix>.c), which
# run_pesto.sh and run_pesto_tpz.sh then finetune.
#
# Usage: scripts/polybench/gen_pesto.sh CONFIG [SUFFIX] [SOURCE]
#   CONFIG: Pesto JSON config (see configuration_files/polybench/).
#   SUFFIX: output suffix (default: pesto). An empty string also means pesto,
#           so a SOURCE can be given with the default suffix: CONFIG "" SOURCE.
#   SOURCE: a single PolyBench .c file to transform. Without it, every
#           benchmark in PB_KERNELS and PB_STENCILS_NO_ADI (benchmarks.sh) is
#           transformed with the same CONFIG; missing sources are skipped.
# Output: <dir>/<bench>.<suffix>.c next to each source, plus the
#   <bench>.<suffix>.trahrhe.*.h headers Pesto writes alongside it.
#
# Requires PESTO_BIN (and POLYBENCH_DIR without SOURCE): run
# scripts/fetch_deps.sh, then `source sourceme`. Exits at the first benchmark
# Pesto fails on. Remove the outputs with clean_pesto.sh.
#
# Examples, from the repository root (all per-benchmark configs are listed
# in the README):
#   PB=configuration_files/polybench
#   gen() { scripts/polybench/gen_pesto.sh "$PB/$1" "$2" "$POLYBENCH_DIR/$3"; }
#
#   # Stencils, trapezoidal tiling (<bench>.tpz.c, for run_pesto_tpz.sh)
#   for b in fdtd-2d heat-3d jacobi-1d jacobi-2d; do
#       gen default-tpz.json tpz "stencils/$b/$b.c"
#   done
#   gen seidel-2d-tpz.json tpz stencils/seidel-2d/seidel-2d.c
#
#   # Other trapezoidal-tiled programs (<bench>.pesto.c)
#   gen lu.json       pesto linear-algebra/solvers/lu/lu.c
#   gen cholesky.json pesto linear-algebra/solvers/cholesky/cholesky.c
#   gen symm.json     pesto linear-algebra/blas/symm/symm.c
#   gen trisolv.json  pesto linear-algebra/solvers/trisolv/trisolv.c  # + skew
#   gen nussinov.json pesto medley/nussinov/nussinov.c                # + skew
#
#   # Non-trapezoidal kernels, hybrid tiling: algebraic + rectangular
#   # (<bench>.hybrid.c)
#   for b in datamining/correlation datamining/covariance \
#            linear-algebra/blas/{gemm,gemver,gesummv,syr2k,syrk,trmm} \
#            linear-algebra/kernels/{2mm,3mm,atax,bicg,mvt} \
#            linear-algebra/solvers/gramschmidt; do
#       gen default-hybrid.json hybrid "$b/$(basename "$b").c"
#   done
#   gen lu-hybrid.json hybrid linear-algebra/solvers/lu/lu.c

# shellcheck source=benchmarks.sh
source "$(dirname "${BASH_SOURCE[0]}")/benchmarks.sh"

ALL_BENCHMARKS=("${PB_KERNELS[@]}" "${PB_STENCILS_NO_ADI[@]}")

if [ -z "$PESTO_BIN" ]; then
    echo "PESTO_BIN is not set. Run scripts/fetch_deps.sh then 'source sourceme'."
    exit 1
fi
if [ ! -x "$PESTO_BIN" ]; then
    echo "PESTO_BIN ($PESTO_BIN) is not executable. Please check the path."
    exit 1
fi

# Check if there is at least one argument
if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <pesto_json_config> [suffix] [source file]"
    exit 1
fi

suffix="pesto"
if [ "$#" -gt 1 ]; then
    suffix="$2"
    if [ -z "$suffix" ]; then
        suffix="pesto"
    fi
fi

gen_single_src=0

if [ "$#" -eq 3 ]; then
    gen_single_src=1
    echo "Generating single source file: $3"
    source_file="$3"
fi

if [ $gen_single_src -eq 1 ] && [ ! -f "$source_file" ]; then
    echo "Source file $source_file does not exist."
    exit 1
fi

config_file="$1"

function gen_pesto_source() {
    local config_file="$1"
    local src_file="$2"
    local output_file

    output_file="$(dirname "$src_file")/$(basename "$src_file" .c).$suffix.c"

    echo "Generating PESTO source for $src_file"
    cmd=(
        "$PESTO_BIN"
        "--config" "$config_file"
        "$src_file"
        "-o" "$output_file"
    )

    echo "Running command: ${cmd[*]}"
    if ! "${cmd[@]}"; then
        echo "PESTO failed for $src_file."
        exit 1
    fi

    if [ ! -f "$output_file" ]; then
        echo "PESTO did not generate output file $output_file."
        return 1
    fi

    echo "PESTO source generated at $output_file"
    return 0
}

if [ $gen_single_src -eq 1 ]; then

    gen_pesto_source "$config_file" "$source_file"
    exit $?
else
    for benchmark in "${ALL_BENCHMARKS[@]}"; do
        benchmark_name=$(basename "$benchmark")
        src_file="${POLYBENCH_DIR}/${benchmark}/${benchmark_name}.c"

        if [ ! -f "$src_file" ]; then
            echo "Source file $src_file does not exist. Skipping."
            continue
        fi

        if ! gen_pesto_source "$config_file" "$src_file"; then
            exit 1
        fi
    done
fi
