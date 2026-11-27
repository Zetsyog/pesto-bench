#!/usr/bin/env bash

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
    echo "Generating single source file: $2"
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

        gen_pesto_source "$config_file" "$src_file"
    done
fi
