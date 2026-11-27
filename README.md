# Pesto bench

Scripts to benchmark [Pesto](https://gitlab.inria.fr/crossett/pesto) against
[Pluto](https://github.com/bondhugula/pluto) on two benchmark suites:

- [PolyBench/C 4.2.1](https://sourceforge.net/projects/polybench/), unmodified
  except for the extra `XL2`–`XL6` datasets (see below);
- [NPDP_Bench](https://github.com/Zetsyog/NPDP_Bench), non-serial polyadic
  dynamic programming kernels.

The benchmark sources are not stored in this repository. `scripts/fetch_deps.sh`
downloads them.

## Prerequisites

`bash`, `git`, `wget`, `python3`, `gcc` (or `clang`) with OpenMP, and what is
needed to build Pesto (`cmake`) and Pluto (autotools, LLVM/clang).

## Setup

```bash
scripts/fetch_deps.sh   # fetch and build pesto, pluto; fetch polybench and NPDP_bench
source sourceme         # export POLYBENCH_DIR, NPDP_DIR, PESTO_BIN, PLUTO_BIN, CC
```

The pinned versions (Pesto branch, Pluto release, PolyBench archive checksum,
NPDP_Bench commit) are at the top of `scripts/fetch_deps.sh`.
`scripts/clean_deps.sh` removes everything that was fetched.

## Layout

| Path | Content |
|---|---|
| `scripts/fetch_deps.sh`, `scripts/clean_deps.sh` | fetch / remove dependencies |
| `scripts/polybench/` | PolyBench scripts (generation, finetuning, studies) |
| `scripts/npdp/` | NPDP_Bench scripts |
| `scripts/load_env.sh` | `source scripts/load_env.sh env/<file>.env` exports an env file |
| `tools/finetune.py` | compiles, runs and finetunes parameters of a benchmark ([doc](doc/Finetune.md)) |
| `tools/gen_plot.py` | parses finetune logs and plots the results |
| `tools/gen_likwid.py` | adds LIKWID markers to a source file |
| `configuration_files/polybench/`, `configuration_files/NPDP/` | Pesto configuration files |
| `env/` | OpenMP environments for the runs (`OMP_NUM_THREADS`, `OMP_PLACES`, ...) |
| `patches/` | patches applied to Pluto when it is built |
| `polybench_data.json` | PolyBench dataset sizes and FLOP counts (used by `gen_plot.py`) |

## PolyBench

```bash
# Generate <bench>.<suffix>.c next to each benchmark source (default suffix: pesto)
scripts/polybench/gen_pesto.sh configuration_files/polybench/default-atiling.json
scripts/polybench/gen_pesto.sh configuration_files/polybench/default-tpz.json tpz
# or a single file:
scripts/polybench/gen_pesto.sh configuration_files/polybench/lu-atiling.json pesto \
    "$POLYBENCH_DIR/linear-algebra/solvers/lu/lu.c"

scripts/polybench/run_pesto.sh       # finetune <bench>.pesto.c
scripts/polybench/run_pesto_tpz.sh   # finetune stencils <bench>.tpz.c
scripts/polybench/run_pluto.sh       # finetune Pluto tile sizes (static and dynamic schedules)

scripts/polybench/clean_pesto.sh [suffix]   # remove generated sources
```

The benchmark lists are in `scripts/polybench/benchmarks.sh`. Other scripts:

- `pb_run.sh <src> [flags]` compiles a PolyBench source and runs it 5 times;
- `pluto_with_tile.sh <src> <out> <tile sizes...>` runs Pluto with fixed tile sizes;
- `scale_dataset.sh [csv]` re-runs the best configurations on LARGE to XL6 datasets;
- `vectorization_study.sh <out_dir>` collects gcc vectorization reports for Pluto and Pesto;
- `add_xl_datasets.py <polybench_dir>` adds the XL datasets (`fetch_deps.sh` runs it).

### Extra datasets

On top of the standard `MINI`–`EXTRALARGE` datasets, each benchmark header has
`XL2_DATASET` to `XL6_DATASET`: the `EXTRALARGE` sizes multiplied by 2 to 6.
They are selected like the standard ones, e.g. `-DXL4_DATASET`.

## NPDP

```bash
python3 scripts/npdp/gen_pesto.py    # generate <bench>.pesto.c from configuration_files/NPDP/
scripts/npdp/run_pesto.sh            # finetune Pesto sources
scripts/npdp/run_pluto.sh            # finetune Pluto tile sizes
```

Runs use `-DN=2000 -DNPDP_TIME`. Correctness is checked against the original
program with `-DNPDP_DUMP` and a fixed seed (`-DNPDP_RSEED=42`), compiled with
`-ffp-contract=off` as NPDP_Bench requires.

## Results

The run scripts write finetune logs to `results/<experiment>/<date>/` and
sources that give wrong results to `failure/<experiment>/<date>/`, relative to
the current directory. Plot them with:

```bash
python3 tools/gen_plot.py results/pesto/<date>/*.log results/pluto_all/<date>/*.log \
    --pb-data polybench_data.json --pb-dataset EXTRALARGE -o plot.pdf
```

The default thread count and placement come from `env/omp32.env`. Pass another
environment with `ENV_FILE=env/<file>.env scripts/...`.
