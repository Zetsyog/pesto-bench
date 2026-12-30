# Reproducing the article

Every command needed to go from a fresh clone to the tables and figures of the article, in
order. Each step links to the page that explains its options.

- [Machine and software](#machine-and-software)
- [1. Setup](#1-setup)
- [2. Generate the Pesto sources](#2-generate-the-pesto-sources)
- [3. Input matrices](#3-input-matrices)
- [4. Main experiments](#4-main-experiments)
- [5. Load balance](#5-load-balance)
- [6. Tables](#6-tables)
- [7. Figures](#7-figures)
- [8. Supporting measurements](#8-supporting-measurements)
- [9. Scaling](#9-scaling)
- [Differences with the recorded results](#differences-with-the-recorded-results)

Order of the steps:

```text
1 setup -> 2 sources -> 3 input matrices -> 4 main experiments -> 5 load balance -> 6 tables, 7 figures
                                                               \-> 8 supporting measurements
                                         \-> 9 scaling
```

## Machine and software

The best tile sizes, the times and the balance depend on the machine. The article uses:

| | |
|---|---|
| CPU | 2 x AMD EPYC 7502 (Zen 2), 64 cores in all, SMT off |
| Frequency | fixed at 2.5 GHz: `performance` governor, boost off |
| Cache | 32 kB L1d and 512 kB L2 per core, 16 MB L3 per 4 cores |
| Memory | 2 NUMA nodes, 755 GiB, transparent huge pages set to `always` |
| System | Ubuntu 24.04, Linux 6.8 |
| Compiler | GCC 14.3.0, `-march=native -O3 -fopenmp` |
| Threads | 64, one per core, `OMP_PROC_BIND=close` ([env/omp64.env](../env/omp64.env)) |

The versions of Pesto, Pluto, PolyBench and NPDP_Bench are pinned in
[scripts/fetch_deps.sh](../scripts/fetch_deps.sh).

Besides the [prerequisites](../README.md#prerequisites), the runs need:

| tool | for |
|---|---|
| `iscc` (barvinok) in the `PATH` | every trapezoidal and NPDP run of Pesto (`gen_maxcut.py`) |
| Python `sympy` | the same runs. Without it, `gen_maxcut.py` does not fail but can write wrong coefficients |
| LIKWID, with access to the counters | load balance |
| Python `matplotlib` | figures |
| `numactl` | the NUMA variant of the scaling experiment |

`nix develop` provides the build tools, LIKWID and `matplotlib`, but not `iscc`, `sympy` or
`numactl`.

## 1. Setup

From the repository root:

```bash
./scripts/fetch_deps.sh      # fetch and build Pesto, Pluto, PolyBench, NPDP_Bench
source sourceme
export CC=/path/to/gcc-14.3  # after sourceme, which sets CC=gcc
```

Check the environment before going further:

```bash
"$CC" --version
command -v iscc
python3 -c 'import sympy, matplotlib'
likwid-perfctr -a            # lists the groups: CLOCK, FLOPS_DP and MEM are used
```

Run the last two lines of the setup (`source`, `export CC`) again in every new shell. All the
steps must use the same compiler.

## 2. Generate the Pesto sources

Details in [GenPolybench.md](GenPolybench.md).

```bash
PB=configuration_files/polybench
gen() { ./scripts/polybench/gen_pesto.sh "$PB/$1" "$2" "$POLYBENCH_DIR/$3"; }

RECT="datamining/correlation datamining/covariance
      linear-algebra/blas/gemm linear-algebra/blas/gemver linear-algebra/blas/gesummv
      linear-algebra/blas/syr2k linear-algebra/blas/syrk linear-algebra/blas/trmm
      linear-algebra/kernels/2mm linear-algebra/kernels/3mm linear-algebra/kernels/atax
      linear-algebra/kernels/bicg linear-algebra/kernels/doitgen linear-algebra/kernels/mvt
      linear-algebra/solvers/gramschmidt medley/deriche"

# hybrid tiling, full algebraic tiling for the ablation, and the rectangular baseline
for b in $(echo $RECT); do
    gen default-hybrid.json  hybrid "$b/$(basename "$b").c"
    gen default-atiling.json pesto  "$b/$(basename "$b").c"
    gen default-rect.json    rect   "$b/$(basename "$b").c"
done

# trapezoidal tiling
for b in fdtd-2d heat-3d jacobi-1d jacobi-2d; do
    gen default-tpz.json tpz "stencils/$b/$b.c"
done
gen seidel-2d-tpz.json tpz stencils/seidel-2d/seidel-2d.c
gen symm.json          tpz linear-algebra/blas/symm/symm.c
gen cholesky.json      tpz linear-algebra/solvers/cholesky/cholesky.c
gen lu.json            tpz linear-algebra/solvers/lu/lu.c
gen trisolv.json       tpz linear-algebra/solvers/trisolv/trisolv.c
gen nussinov.json      tpz medley/nussinov/nussinov.c

# NPDP: errors are printed but do not stop the script, so read its output
python3 scripts/npdp/gen_pesto.py
```

## 3. Input matrices

cholesky and lu read their input from a file instead of computing it
([details](Experiments.md#input-files-for-cholesky-and-lu)). Once per machine:

```bash
./scripts/polybench/gen_input_files.sh   # -> dataset/cholesky_{xl,2xl}.bin
```

## 4. Main experiments

[experiments/article.toml](../experiments/article.toml) describes every run and
[run.py](../scripts/article/run.py) launches them ([details](Experiments.md)). For each
benchmark, size and OpenMP schedule, a run tries every tile size once, measures the 20 best
40 times, and keeps the fastest one whose output is correct.

Look for missing sources or input files first. This must print nothing:

```bash
./scripts/article/run.py -n -e polybench-pesto-hybrid -e polybench-pesto-atiling \
    -e polybench-pesto-rect -e polybench-pesto-tpz -e polybench-pluto -e npdp-pesto -e npdp-pluto | grep missing
```

Then run each experiment. Keep the machine idle otherwise, and never run two at once:

```bash
D=$(date +%F)   # one date for the whole campaign, even if it lasts several days
./scripts/article/run.py --date $D --skip-done -e polybench-pesto-hybrid
./scripts/article/run.py --date $D --skip-done -e polybench-pesto-tpz
./scripts/article/run.py --date $D --skip-done -e polybench-pluto
./scripts/article/run.py --date $D --skip-done -e polybench-pesto-rect
./scripts/article/run.py --date $D --skip-done -e npdp-pesto
./scripts/article/run.py --date $D --skip-done -e npdp-pluto
./scripts/article/run.py --date $D --skip-done -e polybench-pesto-atiling -z xl   # ablation
```

To resume after an interruption, set `D` to the same date and repeat the command:
`--skip-done` skips what is finished. On a machine with a job queue, submit each line as a
job (`tsp-add ./scripts/article/run.py ...`).

| experiment | content | recorded duration |
|---|---|---|
| `polybench-pesto-hybrid` | Pesto, hybrid tiling, xl and xl2 | 9 h |
| `polybench-pesto-tpz` | Pesto, trapezoidal tiling, xl and xl2 | 32 h |
| `polybench-pluto` | Pluto, 3 schedules, xl and xl2 | 220 h |
| `polybench-pesto-rect` | Pesto, rectangular baseline, 3 schedules, xl and xl2 | not recorded yet, more than 30 h |
| `npdp-pesto` | Pesto, l and xl | 14 h |
| `npdp-pluto` | Pluto, 3 schedules, l and xl | 67 h |
| `polybench-pesto-atiling` | Pesto, full algebraic tiling, xl | 4 h |

These durations include some reruns. They add up to about two weeks of machine time. To try
the whole chain on one benchmark first, add `-b syr2k -z xl` to the commands of steps 4 and 5.

Results go to `results/article/<date>/`, wrong programs to `failure/article/<date>/`.

## 5. Load balance

Measures the best configuration of each run of step 4, on the same machine
([details](LoadBalance.md)):

```bash
LB=./scripts/article/loadbalance.py
$LB best --since $D             # -> results/loadbalance/best.json
$LB run --date $D --skip-done   # points, busy time and LIKWID counters of each thread
$LB report --date $D
```

Without LIKWID, `run --variants volume,time` is enough for every figure except
`balance-box/likwid-*`.

Repeat this step if step 4 is run again, as the best configurations may change.

## 6. Tables

```bash
./scripts/article/results.py --since $D      # times and speedups, in the terminal
./scripts/article/results.py --since $D --format ods -o data_article.best.generated.ods --force
$LB report --date $D --view pivot --format ods -o results/loadbalance/lb-pivot.generated.ods --force
```

## 7. Figures

```bash
./scripts/article/plots.py all --since $D    # -> export/article/
```

Each figure has its folder of PDF files, with the plotted values in `data/`. To draw only
some of them, name them: `./scripts/article/plots.py time speedup --since $D`. The
[description of the figures](Experiments.md#figures) says how to read them.

| figure | needs |
|---|---|
| `time`, `speedup` | step 4 (the rectangular baseline is drawn once it has results); step 5 to mark the codes that Pluto left sequential |
| `tuning-curve`, `tuning-bars`, `tuning-heatmap` | step 4; step 5 to leave out the same codes |
| `ablation` | `polybench-pesto-hybrid` and `polybench-pesto-atiling` of step 4 |
| `overhead`, `maxcut` | [step 8](#8-supporting-measurements). Skipped by `all`, with a note, without their results |
| `scaling` | [step 9](#9-scaling). Skipped by `all`, with a note, without its results |
| `balance` | step 5 |
| `balance-box/time-*` | step 5, `time` variant |
| `balance-box/likwid-*` | step 5, `likwid-regions` variant (preview, not for the article) |

To draw the figures from the recorded results instead of new ones, copy the recorded
`results/` directory to the repository root (it is not tracked by git) and leave out
`--since`: the default is the start of the recorded campaign, 2026-12-14.

```bash
./scripts/article/plots.py all
./scripts/article/results.py --since 2026-12-14
```

## 8. Supporting measurements

The first and the last one feed the figures `overhead` and `maxcut`: run step 7 again after them.

**Cost of the Trahrhe functions** ([details](Overhead.md)), for the best Pesto
configurations of step 4:

```bash
./scripts/article/overhead.py run --since $D --date $D --skip-done
./scripts/article/overhead.py report --date $D
```

**Dichotomy against exact form** of these functions, on syr2k, syrk, atax and bicg. It needs
the `polybench-pesto-atiling` results:

```bash
for b in blas/syr2k blas/syrk kernels/atax kernels/bicg; do
    gen default-atiling-exact.json pesto-exact "linear-algebra/$b/$(basename "$b").c"
done
./scripts/article/overhead.py run --exact -z xl --since $D --date $D --skip-done
```

**The two implementations of `max_cut_volume()`** ([details](Maxcut.md)), for the best
trapezoidal configurations:

```bash
./scripts/maxcut_eval.py gen
./scripts/maxcut_eval.py run --since $D --date $D --skip-done
./scripts/maxcut_eval.py report --date $D
```

## 9. Scaling

Strong scaling on 1, 4, 16, 32 and 64 threads, at a fixed problem size
([experiments/scaling.toml](../experiments/scaling.toml)). It needs steps 1 to 3 only.

| benchmark | size | why |
|---|---|---|
| syr2k | xl | triangular domain; hybrid and full algebraic tiling |
| gemm | xl | rectangular domain: no imbalance to correct |
| jacobi-2d | xl | stencil |
| cholesky | xl | Pluto is faster at 64 threads |
| nw, counting | l | NPDP |

In this config, the "sizes" are thread counts: `-z t16` selects 16 threads, with
[env/scaling/t16.env](../env/scaling/t16.env). Threads are placed with `close`, so they fill
one core, one L3 cache, half a socket, one socket, then both.

```bash
S="-c experiments/scaling.toml"
./scripts/article/run.py $S --list
./scripts/article/run.py $S -n | grep missing      # must print nothing
./scripts/article/run.py $S --date $D --skip-done
./scripts/article/results.py $S --since $D         # one row per thread count and benchmark
./scripts/article/plots.py scaling --since $D      # -> export/article/scaling/all.pdf
```

Expect about 6 hours. This is an estimate from the 64-thread times, assuming perfect scaling,
without initialization and compilation.

- **Speedup.** The figure divides the time of the original code on one thread (the
  `*-sequential` experiments) by the time of each version, so every version has the same
  reference. The speedup columns of `results.py` are something else: they compare with the
  best Pluto time of the same row.
- **Full algebraic tiling** has its own curve, for syr2k only. The "Pesto" curve is the same
  version as in the other figures.
- **Tile sizes.** Each version is tuned again at each thread count, on a small grid that
  contains its best 64-thread configurations. The number of parallel tiles of Pesto is always
  a multiple of the number of threads.
- **Fewer repetitions** than in step 4: the 3 best configurations, 10 times each. The `t64`
  rows should still be close to the results of step 4.
- **Efficiency.** It is in `export/article/scaling/data/all.csv`, next to the speedups.

**NUMA.** PolyBench initializes its arrays on one thread, which can place them all on the
first socket and limit the step from 32 to 64 threads. To tell this from load imbalance, run
64 threads again with interleaved memory. The copy of the config keeps these results apart:

```bash
sed 's#"results/scaling"#"results/scaling-interleave"#' experiments/scaling.toml > /tmp/scaling-interleave.toml
numactl --interleave=all ./scripts/article/run.py -c /tmp/scaling-interleave.toml -z t64 --date $D
./scripts/article/results.py -c /tmp/scaling-interleave.toml --since $D
```

## Differences with the recorded results

The recorded campaign (from 2026-12-14) was not made in one go, and the config changed
meanwhile. A new campaign can differ on these points:

- **Timeouts.** They are now 10 s for every run but NPDP l (5 s). Most recorded runs of
  `polybench-pesto-hybrid` xl and `polybench-pesto-tpz` xl used 4 s, those of
  `polybench-pesto-tpz` xl2 7 s, and those of NPDP xl 7 s. Benchmarks recorded as timed out
  may now have a time.
- **gramschmidt.** It has no correct result in the recorded runs. Its output check now uses
  `-ffp-contract=off`, added after them.
- **Ablation.** Full algebraic tiling was only recorded for xl. Remove `-z xl` from its
  command to add xl2.
- **Not recorded.** `article.toml` also has `polybench-pesto-last-dim-rect`, which has no
  recorded results. It would count as Pesto in the figures. Running `run.py` without `-e` includes it.
