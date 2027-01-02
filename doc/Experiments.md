# Article experiments

The article experiments are one config file, [experiments/article.toml](../experiments/article.toml),
and one runner, [scripts/article/run.py](../scripts/article/run.py). The runner expands the
config into finetune runs (experiment × dataset size × benchmark × OpenMP schedule) and
runs them one after another. See [Finetune.md](Finetune.md) for what each run does.

- [Running](#running)
- [Outputs](#outputs)
- [Results](#results)
- [The config](#the-config)
- [Settings and layering](#settings-and-layering)
- [Input files for cholesky and lu](#input-files-for-cholesky-and-lu)
- [Recipes](#recipes)

## Running

```bash
source sourceme          # POLYBENCH_DIR, NPDP_DIR, PLUTO_BIN, ...
scripts/article/run.py [FILTERS] [OPTIONS] [-- FINETUNE OPTIONS]
```

With no filter, everything runs: every experiment, both sizes of its suite, all its
benchmarks and, for Pluto and the rectangular baseline, all the suite's schedules. Filters narrow it down; each can be
repeated:

| filter | selects | example |
|---|---|---|
| `-s, --suite` | a suite | `-s npdp` |
| `-e, --experiment` | an experiment | `-e polybench-pluto` |
| `-b, --bench` | a benchmark, by name or path | `-b gemm`, `-b linear-algebra/blas/gemm` |
| `-z, --size` | a dataset size | `-z xl2` |
| `--schedule` | an OpenMP schedule (Pluto, rectangular baseline) | `--schedule "guided, 4"` |

An unknown name is an error that lists the valid ones.

| option | |
|---|---|
| `-l, --list` | list the selected runs (`-v`: with the merged settings of each run) |
| `-n, --dry-run` | print the finetune commands, run nothing; reports missing sources and input files |
| `--skip-done` | skip runs whose JSON result already exists for `--date` (to resume a batch) |
| `--date D` | date part of the output directories (default: today) |
| `-c, --config FILE` | another config (default `experiments/article.toml`) |
| `-- ARGS` | appended to every finetune command, e.g. `-- --top-n 5 --timeout 20` |

Environment: `POLYBENCH_DIR` / `NPDP_DIR` for the suites that are selected,
`PLUTO_BIN` for Pluto runs, `CC` (default `gcc`), and `PB_DATASET_DIR` (see
[Input files](#input-files-for-cholesky-and-lu)).

Behavior:

- A run whose source file doesn't exist (e.g. a Pesto source that wasn't generated) is
  **skipped**.
- A run whose input file is missing **fails** without starting finetune.
- A run that fails doesn't stop the batch.
- Ctrl-C stops the batch. finetune writes the partial results of the current run.
- At the end, a summary gives one line per run, with its best correct configuration and
  trimmed mean, or why it failed.
- The exit code is 1 if a run failed, found no correct configuration, or was
  interrupted.

## Outputs

```text
results/article/<date>/<suite>/<size>/<experiment>/<bench>[_<schedule>].log   finetune log
                                                     .../<bench>[_<schedule>].json  finetune results (-o)
failure/article/<date>/<suite>/<size>/<experiment>/                           --save-incorrect
```

The schedule part is the schedule with non-alphanumerics replaced: `guided, 4` →
`guided_4`. Running the same run twice on the same day appends to its log (finetune's `--log-file`)
and overwrites its JSON. The
directories are set by `results_dir` and `failures_dir` in `[defaults]`, relative to the
repository root.

## Results

`scripts/article/results.py` reads the JSON results of every date since 2026-12-14 and prints one table per
suite: one row per size and benchmark, one column per experiment (and per schedule for
Pluto), with the trimmed mean of the **best correct** configuration, and the speedup of
each Pesto experiment over the best Pluto result of the row.

```bash
scripts/article/results.py                         # best correct result of every run
scripts/article/results.py -s npdp --pick latest   # most recent result instead
scripts/article/results.py --pick all -b gemm      # every result of gemm, oldest first
scripts/article/results.py --view long --params    # one line per run, with its parameters
scripts/article/results.py --format csv > best.csv # for the spreadsheet
scripts/article/results.py --format ods -o results/article/data_article.generated.ods
# the numbers of the figures (see Figures)
scripts/article/results.py --format ods -o data_article.best.generated.ods --force
```

`--format ods -o FILE` writes a spreadsheet, one sheet per suite and size, laid out like the
"64 threads" sheet of `data_article.ods`: a row per benchmark (Category, Benchmark), Time and
Best Tile Size (parameters joined by `,`) per experiment and Pluto schedule, then, as
formulas with their geometric means in the last row:

- `Best volume-guided`: the fastest Pesto experiment, without the rectangular baseline;
- its speedup over each Pluto schedule;
- its speedup over each schedule of the baseline: same code generator, so the effect of the
  tiling;
- the speedup of the baseline over Pluto with the same schedule: same tiling, so the effect of
  the code generator.

"Volume-guided" covers the hybrid, full algebraic, last-dim-rect and trapezoidal tilings. The
rectangular baseline is `polybench-pesto-rect`: rectangular tiles at every level, generated by
Pesto, on the kernels of `polybench-pesto-hybrid`. The means only cover the kernels that both
versions have. Speedups show two decimals and are
conditionally formatted: green above 1, red below 1. A run where every configuration timed
out shows its timeout as text (`>10 s`), without speedup; the timeout applies to the whole
program, initialization included, not only to the kernel. Markers, stddev, date and failure reasons are cell comments.
With `--view long` (or `--pick all`) it writes a single `runs` sheet instead. It never writes
a file named `data_article.ods` and does not overwrite an existing file without `--force`.

When a run (suite, size, experiment, benchmark, schedule) has results on several dates,
`--pick` chooses which one is shown:

| `--pick` | result shown |
|---|---|
| `best` (default) | the fastest, among the dates that `RUN_SINCE` (in the script) allows for the run |
| `latest` | the most recent complete one (date directory, then file time); an interrupted one if there is no other |
| `median` | the one with the median time: not one lucky or noisy run |
| `all` | every result (long view) |

The results of a benchmark that is no longer in the `benchmarks` of its experiment are ignored
(`floyd-warshall`: no correct program with Pluto, no source generated by Pesto).

Interrupted runs count, as their partial results, unless `--complete-only`. `--date`,
`--since` and `--until` restrict the date directories, and `-s -e -b -z --schedule` filter
as in `run.py`. By default, only the results from 2026-12-14 on are read, as in the figures: older
runs used older Pesto sources. This limit does not apply with `--date` or `--until`, and
`--since ''` removes it.

A run without a correct result shows why instead of a time: `no correct result`,
`all timed out (5 s)` (every sweep configuration hit the timeout), `baseline error`,
`interrupted` or `unreadable`. The long view gives the number of timeouts of each run
(`timeouts`). Other options:

| option | |
|---|---|
| `--incorrect` | also show the best incorrect result (faster than the best correct one) and its max relative error |
| `--collapse-schedules` | keep only the fastest OpenMP schedule of each benchmark, named in the cell |
| `--params` | show the parameters |
| `--view long` | one row per run, with its date, number of results, stddev and timeouts |
| `--format table\|markdown\|csv` | |
| `--noise PCT` | stddev threshold of the `!` marker (default 5%) |

Markers: `*` interrupted run, `!` stddev above `--noise`, `~` the results of the run were
not all made with the same finetune options (e.g. another timeout or compiler), so they are
not quite comparable, `s` sequential code: Pluto found no parallel loop, as seen by
`loadbalance.py` (`mcc`), so the run is left out of the geometric means.

## Figures

`scripts/article/plots.py` draws the figures of the article (vector PDF, sized for a
two-column page) into `export/article/`, in one folder per figure, with the plotted
values in its `data/` folder. Run it
again after syncing new results. Each figure is written for every size together
(`time/npdp.pdf`) and for each size (`time/npdp-l.pdf`, `time/npdp-xl.pdf`). It needs matplotlib, which the dev shell provides.

The PolyBench kernels are separated by the tiling that Pesto uses, each with its own files,
scales and geometric means:

| files | tiling | kernels |
|---|---|---|
| `polybench-rect*` | rectangular | those of `polybench-pesto-hybrid` |
| `polybench-tpz*` | trapezoidal | those of `polybench-pesto-tpz` |

The kernels come from the lists of `experiments/article.toml` (`TILINGS` in the script).
`tuning-curve/all`, `small` and `large` have one column per tiling, `ablation` only has rectangular kernels, and
`tuning-heatmap` has one file per kernel.

```bash
scripts/article/plots.py all                              # everything
scripts/article/plots.py time speedup -s npdp             # some figures of one suite
scripts/article/plots.py tuning-heatmap -b gemm -b lu     # other kernels
scripts/article/plots.py tuning-curve --pluto-min-tile 8 -o export/min-tile-8
```

| figure | content |
|---|---|
| `time` | time of the best correct configuration: Pesto, and Pluto and the rectangular baseline (hatched) under each schedule |
| `speedup` | time of Pluto, and of the rectangular baseline (hatched), / time of volume-guided Pesto for each schedule, above 1 when Pesto is faster |
| `balance` | average / maximum of the points (volume) and busy time of the threads, from [loadbalance.py](LoadBalance.md) |
| `balance-box` | busy time of each thread in seconds: quartiles, and whiskers at the fastest and the slowest thread. One file per size |
| `ablation` | time of full algebraic tiling (`-atiling`) / time of the hybrid, above 1 when the hybrid is faster. One file per size, once both have results |
| `tuning-curve` | share of the sweep's configurations at most X% slower than the best one, median over the benchmarks. One column per tiling and suite; `all` pools the sizes, `small` and `large` have the smallest and the largest size of each suite |
| `tuning-bars` | the same share at 10%, for each benchmark |
| `tuning-heatmap` | time over the first two tile parameters (best value of the others) |
| `overhead` | share of the kernel time spent in the Trahrhe functions, from [overhead.py](Overhead.md): mean of the threads, and the thread that spends the most in them |
| `maxcut` | the two implementations of `max_cut_volume()`, from [maxcut_eval.py](Maxcut.md): kernel time of the Trahrhe header / that of `gen_maxcut.py` (the line spans the quartiles of the runs), and the share of the kernel time spent in the function. One file per size |
| `maxcut-pluto` | time of the fastest Pluto schedule / kernel time with each `max_cut_volume()`, above 1 when Pesto is faster. Pluto's times come from the article runs and Pesto's from `maxcut_eval.py`, another session: the black tick is Pesto in the article runs, and its distance to the `gen_maxcut.py` bar is the drift between both. One file per size |
| `scaling` | speedup over the original sequential code against the number of threads, one panel per benchmark, from [another config](Reproduce.md#9-scaling) |

"Pesto", or "Pesto, volume-guided", is the fastest of the Pesto experiments that have the benchmark (hybrid, full
algebraic, trapezoidal...; `PESTO_EXPERIMENTS` in the script), like `Best volume-guided`
in the spreadsheet of `results.py`. The rectangular baseline is never part of it: only `time` and
`speedup` draw it, on the kernels with rectangular tiles, once one of its runs has a result. Only `ablation` and `scaling` separate them. When the load balance
or the overhead was measured on another experiment or other parameters than that one, its value
is drawn all the same, listed on stderr and marked in the `other_configuration` column of the CSV. Only date directories from
2026-12-14 on are read (`--since`), or from a later date for the runs of `RUN_SINCE` in
`results.py` (`trisolv` xl2, `seidel-2d` xl). `-s -b -z --schedule` filter as above; `tuning-heatmap`
compares with Pluto `static` unless `--schedule` is given.

To know when reading or captioning them:

- A version without a value has a marker instead of a bar: timeout, no correct result, or
  not measured (no run, or load balance still to do). In `speedup`, the markers of Pluto and of the
  rectangular baseline are at the top and Pesto's at the bottom.
- A square marks a code that Pluto did not parallelize (`mcc`), as found by `loadbalance.py`.
  Its time and speedup are drawn, but it is left out of the geometric means and of
  `tuning-curve`.
- Geometric means only cover the benchmarks where both have a time; stderr lists the others.
- In `balance`, a black tick gives the balance over every core when Pesto runs on fewer
  threads, and `*` marks runs with regions that are not counted. Stderr lists what was not
  measured, and what was measured on another configuration than the current best one.
- `balance-box` has two sources, in separate files (`--box-source`). `time-*` is for the
  article: the `thread_time` of the `time` variant of `loadbalance.py`. `likwid-*` is a
  preview from the LIKWID regions, whose markers inflate the times, mostly those of codes
  with many short regions. Both are totals over the run: an imbalance that alternates between
  regions cancels out, unlike in `balance`. They only cover the parallel loops (`deriche`
  spends most of its time elsewhere), and an idle core counts as 0.
- Tuning: pruned and timed-out configurations count as not close to the best. The curves
  stop at 50% because sweeps prune from 1.5 times the wall time of the 20th best run. Pesto and Pluto
  sweep different spaces, both in size and in range (`DIV0` is only 64, 96 or 128 in the
  hybrid experiment, Pluto's tiles start at 2), which weighs on the shares:
  `--pluto-min-tile` drops Pluto's small tiles. Sweep configurations are timed but not
  checked for correctness.

## NUMA test

`experiments/numa.toml` is a copy of `article.toml` that writes to `results/numa`, so that
runs with interleaved memory never mix with the results of the article. It tells whether
memory placement limits a benchmark:

```bash
numactl --interleave=all scripts/article/run.py -c experiments/numa.toml -z xl \
    -e polybench-pesto-hybrid -e polybench-pluto -b 2mm -b 3mm -b gemver
```

## The config

```toml
[defaults]                       # settings shared by every run
[suite.<suite>]                  # how to find and build the benchmarks of a suite
[suite.<suite>.sizes.<size>]     # one table per dataset size
[suite.<suite>.bench.<bench>]    # settings for one benchmark, in every experiment of the suite
[experiment.<name>]              # one experiment: a suite, a tool, benchmarks, parameters
[experiment.<name>.bench.<bench>]  # settings for one benchmark in this experiment
```

### Suite keys

| key | meaning |
|---|---|
| `root` | root directory, usually an environment variable: `"$POLYBENCH_DIR"` |
| `bench_dir` | directory of a benchmark, default `"{root}/{path}"` |
| `extra_sources` | sources compiled with every benchmark and baseline (`polybench.c`) |
| `include_dirs` | `-I` directories |
| `dump_flags` | `--output-dump-flags` (finetune's default is PolyBench's) |
| `pluto_schedules` | OpenMP schedules of the Pluto experiments of this suite |
| `non_3d` | benchmarks that don't get the experiment's `params_3d` |
| `small` | NPDP: benchmarks that use the size's `N_small` instead of `N` |
| `sizes.<size>` | settings of the size; NPDP sizes also define `N` and `N_small` |

### Experiment keys

| key | meaning |
|---|---|
| `suite`, `tool` | the suite, and `pesto` or `pluto` |
| `benchmarks` | benchmark paths relative to the suite root (`linear-algebra/blas/gemm`, `nw`) |
| `params_3d` | parameters added to the benchmarks that are not in the suite's `non_3d` |

A benchmark `B` at path `P` is built from `<bench_dir>/<source>` (default `{bench}.c`) and
compared with `<bench_dir>/B.c`, both with the suite's `extra_sources`.

## Settings and layering

These keys can appear in any settings table. Lowest to highest priority:
`[defaults]` < `[suite.S]` < `[suite.S.sizes.Z]` < `[suite.S.bench.B]` <
`[experiment.E]` < (`params_3d`) < `[experiment.E.bench.B]`.

| key | merge | finetune option |
|---|---|---|
| `flags` | appended | `--compiler-extra-flags` (also used for the baseline) |
| `cflags` | replaced | `--compiler-cflags` |
| `params` | merged by name; `""` removes a parameter | `--param NAME EXPR` |
| `timeout`, `perf_nrun`, `perf_nmedianrun` | replaced | `--timeout`, `--perf-nrun`, `--perf-nmedianrun` |
| `sweep_timeout_ratio`, `sweep_order` | replaced | `--sweep-timeout-ratio`, `--sweep-order` (the defaults set 1.5 and `shuffle`; `0` / `"product"` turns them off) |
| `sweep_timeout_min` | replaced | `--sweep-timeout-min` (the defaults set 1 s; `0` removes the minimum) |
| `source` | replaced | the source file name |
| `env` | replaced | `--env` (relative to the repository root) |
| `schedules` | replaced | the OpenMP schedules (`--force-omp-schedule`); default: the suite's `pluto_schedules` for Pluto, none for Pesto (`polybench-pesto-rect` sets them) |
| `pluto_flags` | replaced | `--pluto-flags` |
| `pluto_flags_extra` | appended | added to `--pluto-flags` |
| `pluto_vec_pragma` | replaced | `--pluto-custom-vec-pragma` |
| `gen_maxcut` | replaced | `true`: `--gen-maxcut pesto/utilities/gen_maxcut.py --maxcut-instantiate` |
| `maxcut_params` | merged by name | `--maxcut-param NAME=VALUE` (with `gen_maxcut`) |
| `extra_args` | appended | any other finetune option, e.g. `["--top-n", "10"]` |

**Per size.** Any value can be a table keyed by the suite's size names, and the run takes
the entry for its size. A size missing from the table leaves the value unset at that level:

```toml
timeout = { xl = 3, xl2 = 5 }
source  = { l = "{bench}.pesto.c", xl = "{bench}.pesto.xl2.c" }
params.l  = { DIV0 = "[2,128,pow2]" }
params.xl = { DIV0 = "[2,512,pow2]" }
params    = { DIV0 = { l = "[2,128,pow2]", xl = "[2,512,pow2]" } }   # same thing, per parameter
```

**Placeholders**, replaced in every string:

| placeholder | value |
|---|---|
| `{bench}` | benchmark name (`gemm`) |
| `{path}` | benchmark path (`linear-algebra/blas/gemm`) |
| `{size}` | size name (`xl2`) |
| `{N}` | NPDP problem size of the run (`N` or `N_small`) |
| `{datasets}` | `$PB_DATASET_DIR`, or `<repo>/dataset` |
| `{root}` | the suite root |

Other braces are left alone, so parameter lists like `"{64,96,128}"` are unaffected.

Unknown keys are an error (a typo like `timout` doesn't go unnoticed), and so is a
`bench.B` table for a benchmark that isn't in the experiment.

`scripts/article/run.py --list -v -b heat-3d` shows the merged settings of each run.

## Input files for cholesky and lu

cholesky's and lu's `init_array` takes a long time at XL sizes.
`patches/polybench_init_from_data_file.patch`, applied by `scripts/fetch_deps.sh` (once,
also on an already-fetched PolyBench), adds two macros to both programs:

- `-DREAD_FROM_INPUT_FILE=<file>` reads the matrix `A` from `<file>` instead of calling
  `init_array`;
- `-DSTORE_IN_ARRAY` writes `A` to `input.dump` in the current directory after
  initialization.

lu has the same `N` and the same initialization as cholesky, so both read the same file.
The config sets the flag for both, in every experiment, and the baseline reads the same
file:

```toml
[suite.polybench.bench.cholesky]
flags = { xl = "-DREAD_FROM_INPUT_FILE={datasets}/cholesky_xl.bin",
          xl2 = "-DREAD_FROM_INPUT_FILE={datasets}/cholesky_2xl.bin" }
```

Create the files once per machine:

```bash
scripts/polybench/gen_input_files.sh              # EXTRALARGE and XL2 -> dataset/cholesky_{xl,2xl}.bin
scripts/polybench/gen_input_files.sh XL3 LARGE    # other sizes: cholesky_3xl.bin, cholesky_large.bin
```

Or copy existing files to `dataset/`, or point `PB_DATASET_DIR` at their directory. The
program runs to completion after writing the matrix, so the XL sizes take a while.

## Recipes

Rerun one benchmark of one experiment at one size:

```bash
scripts/article/run.py -e polybench-pluto -b heat-3d -z xl2
```

Only one schedule, with fewer configurations re-measured:

```bash
scripts/article/run.py -e npdp-pluto -b mcm --schedule static -- --top-n 5
```

Resume an interrupted batch on the same day:

```bash
scripts/article/run.py --skip-done
```

Give a benchmark a Pluto flag in one experiment:

```toml
[experiment.polybench-pluto.bench.heat-3d]
pluto_flags_extra = "--nocloogbacktrack"
```

Sweep a narrower range for one benchmark and size:

```toml
[experiment.npdp-pesto.bench.nw]
params = { DIV0 = { xl = "{16,32}" } }
```

Add a dataset size to a suite: add `[suite.polybench.sizes.xl3]` with
`flags = "-DXL3_DATASET"`, and give the per-size values (`timeout`, `source`, input
files) an `xl3` entry where they are per size.
