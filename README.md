# Pesto bench

Scripts to benchmark [Pesto](https://gitlab.inria.fr/crossett/pesto) against
[Pluto](https://github.com/bondhugula/pluto) on two benchmark suites:

- [PolyBench/C 4.2.1](https://sourceforge.net/projects/polybench/), unmodified
  except for the extra `XL2`–`XL6` datasets (see below) and a patch that lets
  cholesky and lu read their input matrix from a file (see
  [Article experiments](#article-experiments));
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
| `tools/finetune/` | compiles, runs and finetunes parameters of a benchmark ([doc](doc/Finetune.md)); `-o results.json` / `-o results.csv` write machine-readable results ([format](doc/Finetune.md#outputs)) |
| `tests/` | tests of `tools/finetune/`: `python3 -m unittest discover -s tests -v` |
| `tools/gen_likwid.py` | adds LIKWID markers to a source file |
| `configuration_files/polybench/`, `configuration_files/NPDP/` | Pesto configuration files |
| `scripts/sync_configs.sh` | syncs the handtuned NPDP/PolyBench configs from Pesto's tests (`pesto/test/regression/pipelines/handtuned/`); run by `fetch_deps.sh`. The `default-*` PolyBench configs are local-only |
| `env/` | OpenMP environments for the runs (`OMP_NUM_THREADS`, `OMP_PLACES`, ...) |
| `patches/` | patches applied to Pluto when it is built, and to PolyBench when it is fetched |
| [doc/Reproduce.md](doc/Reproduce.md) | every command to reproduce the runs, tables and figures of the article, in order |
| `experiments/scaling.toml`, `env/scaling/` | strong scaling experiment, 1 to 64 threads ([doc](doc/Reproduce.md#9-scaling)) |
| `experiments/article.toml`, `scripts/article/run.py` | the article experiments: one config, one runner ([doc](doc/Experiments.md)) |
| `scripts/article/loadbalance.py`, `tools/loadbalance/` | load-balance evaluation of the best configuration of each article run: instrumentation, LIKWID counters, report ([doc](doc/LoadBalance.md)) |
| `scripts/article/overhead.py`, `tools/overhead/` | cost of the Trahrhe functions in the best Pesto configurations, and comparison of their dichotomy and exact forms ([doc](doc/Overhead.md)) |
| `scripts/article/plots.py` | figures of the article: times, speedups, load balance, tuning ([doc](doc/Experiments.md#figures)) |
| `polybench_data.json` | PolyBench dataset sizes and FLOP counts |

## PolyBench

### Generating the Pesto sources

All the generation commands, including hybrid tiling, are in
[doc/GenPolybench.md](doc/GenPolybench.md).

`gen_pesto.sh <config> [suffix] [source file]` writes `<bench>.<suffix>.c`
(default suffix: `pesto`) and its `<bench>.<suffix>.trahrhe.*.h` headers next
to the benchmark source. Without a source file it processes every benchmark
of `PB_KERNELS` and `PB_STENCILS_NO_ADI` (`scripts/polybench/benchmarks.sh`)
with the same config, and stops at the first one Pesto fails on.

All commands below are run from the repository root after `source sourceme`.

```bash
PB=configuration_files/polybench
gen() { scripts/polybench/gen_pesto.sh "$PB/$1" "$2" "$POLYBENCH_DIR/$3"; }
```

**`<bench>.pesto.c`**: algebraic tiling only, the sources finetuned by the
`polybench-pesto-atiling` experiment (also read by `vectorization_study.sh`).
All use the default algebraic-tiling config:

```bash
for b in datamining/correlation datamining/covariance \
         linear-algebra/blas/{gemm,gemver,gesummv,syr2k,syrk,trmm} \
         linear-algebra/kernels/{2mm,3mm,atax,bicg,doitgen,mvt} \
         linear-algebra/solvers/gramschmidt \
         medley/{deriche,nussinov}; do
    gen default-atiling.json pesto "$b/$(basename "$b").c"
done
```

**`<bench>.hybrid.c`**: the sources finetuned by the `polybench-pesto-hybrid`
experiment. Uses the default hybrid config (algebraic + rectangular tiling).

```bash
for b in datamining/correlation datamining/covariance \
         linear-algebra/blas/{gemm,gemver,gesummv,syr2k,syrk,trmm} \
         linear-algebra/kernels/{2mm,3mm,atax,bicg,doitgen,mvt} \
         linear-algebra/solvers/gramschmidt \
         medley/{deriche,nussinov}; do
    gen default-hybrid.json hybrid "$b/$(basename "$b").c"
done
```

**`<bench>.ldr.c`**: the sources finetuned by the `polybench-pesto-last-dim-rect`
experiment: algebraic tiling, except the innermost loop of each nest, which gets
rectangular tiles.

```bash
for b in datamining/correlation datamining/covariance \
         linear-algebra/blas/{gemm,gemver,gesummv,syr2k,syrk,trmm} \
         linear-algebra/kernels/{2mm,3mm,atax,bicg,mvt} \
         linear-algebra/solvers/gramschmidt \
         medley/deriche; do
    gen default-last-dim-rect.json ldr "$b/$(basename "$b").c"
done
```

**`<bench>.rect.c`**: the sources finetuned by the `polybench-pesto-rect`
experiment, a baseline with rectangular tiles at every level, as Pluto.

```bash
for b in datamining/correlation datamining/covariance \
         linear-algebra/blas/{gemm,gemver,gesummv,syr2k,syrk,trmm} \
         linear-algebra/kernels/{2mm,3mm,atax,bicg,doitgen,mvt} \
         linear-algebra/solvers/gramschmidt \
         medley/deriche; do
    gen default-rect.json rect "$b/$(basename "$b").c"
done
```

**`<bench>.tpz.c`**: the sources finetuned by the `polybench-pesto-tpz`
experiment (trapezoidal tiling):

```bash
for b in fdtd-2d heat-3d jacobi-1d jacobi-2d; do
    gen default-tpz.json tpz "stencils/$b/$b.c"
done
gen seidel-2d-tpz.json tpz stencils/seidel-2d/seidel-2d.c   # minimum-volume tiles
# Non stencil tpz kernels (trapezoidal tiling)
gen lu.json              tpz linear-algebra/solvers/lu/lu.c            # trapezoidal tiling
gen cholesky.json        tpz linear-algebra/solvers/cholesky/cholesky.c  # trapezoidal tiling
gen symm.json            tpz linear-algebra/blas/symm/symm.c          # trapezoidal tiling
gen trisolv.json         tpz linear-algebra/solvers/trisolv/trisolv.c # skew + trapezoidal tiling
gen nussinov.json        tpz medley/nussinov/nussinov.c               # skew + trapezoidal tiling
```

`adi` is not benchmarked: Pesto does not transform it correctly yet.
PolyBench `nussinov` is not benchmarked either for now; the commands above
still generate its sources.

To remove the generated sources, run `scripts/polybench/clean_pesto.sh [suffix]`.

### Running

The PolyBench finetuning runs (Pesto hybrid, Pesto trapezoidal, Pluto) are
the `polybench-*` experiments of `scripts/article/run.py`, see
[Article experiments](#article-experiments).

The benchmark lists used by `gen_pesto.sh` and the scripts below are in
`scripts/polybench/benchmarks.sh`. Other scripts:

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

### Generating the Pesto sources

Every NPDP kernel has its own config, `configuration_files/NPDP/<bench>.json`.
`gen_pesto.py` generates `<bench>.pesto.c` for all of them:

```bash
python3 scripts/npdp/gen_pesto.py
```

The script only prints Pesto's errors and does not stop on them, so check its
output. To generate one kernel by hand, for example after changing its config:

```bash
for b in counting counting_im knuth mcc mcm nussinov nw sw triang; do
    "$PESTO_BIN" -i --config "configuration_files/NPDP/$b.json" \
        "$NPDP_DIR/$b/$b.c" -o "$NPDP_DIR/$b/$b.pesto.c"
done
```

`mea`, `sw3d` and `zuker` have no config yet and are commented out in
`gen_pesto.py`.

### Running

```bash
scripts/npdp/run_pesto.sh            # finetune Pesto sources
scripts/npdp/run_pluto.sh            # finetune Pluto tile sizes
```

Runs use `-DN=2000 -DNPDP_TIME`. Correctness is checked against the original
program with `-DNPDP_DUMP` and a fixed seed (`-DNPDP_RSEED=42`), compiled with
`-ffp-contract=off` as NPDP_Bench requires.

## Article experiments

All the article experiments (PolyBench and NPDP, Pesto and Pluto, two dataset
sizes each) are described in `experiments/article.toml` and launched by
`scripts/article/run.py` ([doc](doc/Experiments.md)):

```bash
source sourceme
scripts/article/run.py --list                              # what would run
scripts/article/run.py                                     # everything
scripts/article/run.py -e polybench-pluto -b gemm -z xl2   # one quick rerun
scripts/article/run.py -s npdp -b mcm --dry-run            # print the commands
```

Results go to `results/article/<date>/<suite>/<size>/<experiment>/` (a log and a
JSON per run) and incorrect runs to `failure/article/<date>/...`.

cholesky and lu read their input matrix from `dataset/cholesky_{xl,2xl}.bin`
(or `$PB_DATASET_DIR`) to skip their slow initialization. Generate the files
once with `scripts/polybench/gen_input_files.sh`, or copy them from another
machine.

## Results

`scripts/article/run.py` writes to `results/article/...` (see above). The NPDP
run scripts write finetune logs to `results/npdp_{pesto,pluto}/<date>/` and
sources that give wrong results to `failure/...`, relative to the current
directory. Draw the figures of the article experiments with
([doc](doc/Experiments.md#figures)):

```bash
scripts/article/plots.py all    # -> export/article/
```

The shell run scripts take their thread count and placement from
`env/omp32.env`; pass another environment with
`ENV_FILE=env/<file>.env scripts/...`. The article experiments set theirs with
`env` in `experiments/article.toml`.
