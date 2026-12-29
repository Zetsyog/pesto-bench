# Load-balance evaluation

[scripts/article/loadbalance.py](../scripts/article/loadbalance.py) measures how the work of
the best configuration of every article run is spread over the cores: Pluto under each
OpenMP schedule (`static`, `dynamic`, `guided`) and Pesto.

- [Workflow](#workflow)
- [Which configuration](#which-configuration)
- [Indicators](#indicators)
- [Reading the results](#reading-the-results)
- [Outputs](#outputs)
- [How the code is instrumented](#how-the-code-is-instrumented)
- [Checks](#checks)

## Workflow

On the machine of the sweeps (the indicators depend on the machine), after `source sourceme`:

```bash
likwid-topology; likwid-perfctr -a                 # LIKWID access and groups (CLOCK, FLOPS_DP, MEM)
scripts/article/loadbalance.py best --list         # best configurations, nothing written
scripts/article/loadbalance.py best                # -> results/loadbalance/best.json
scripts/article/loadbalance.py run -b gemm -z xl2  # smoke test
scripts/article/loadbalance.py run --skip-done     # everything; resumes a batch of the same --date
scripts/article/loadbalance.py report
scripts/article/loadbalance.py report --format ods -o results/loadbalance/lb.generated.ods
scripts/article/loadbalance.py report --view pivot -z xl --columns balance_volume,balance_time  # compare versions
```

`-s -e -b -z --schedule` filter as in `run.py`, for the three subcommands.

| `run` option | |
|---|---|
| `--variants` | comma-separated subset of `volume,time,likwid-kernel,likwid-regions` (default: all) |
| `--groups` | LIKWID groups (default `CLOCK,FLOPS_DP,MEM`; `CLOCK,MEM` for NPDP, whose kernels are integer) |
| `--nrun-volume`, `--nrun-time` | runs of the `volume` (3) and `time` (5) variants; the median is kept |
| `--timeout` | seconds per run (600, `0` for none) |
| `--date` | date directory of the outputs (default: today) |
| `--skip-done` | keep the variants of an entry already measured for `--date`, except a `time` variant without `thread_time`. Without it, the summary restarts from scratch: the variants that are not run again are lost |
| `--likwid-cpus` | `likwid-perfctr -C` list, default `N:0-<OMP_NUM_THREADS-1>` (one thread per physical core) |

| `report` option | |
|---|---|
| `--view long\|pivot` | `long` (default): one row per run. `pivot`: compare the versions of each benchmark, see below |
| `--columns` | indicators shown, default `balance_volume,balance_time,util64_time,team,busy,flops,worst_region,overhead`; also `best_time,util64_volume,regions,uncounted,total_points,mem_bw` |
| `-f table\|markdown\|csv\|ods`, `-o FILE`, `--force` | output; ods: one sheet per suite and size |
| `--date` | only this date directory; by default the latest result of each entry |

`--view pivot` puts the versions of a benchmark side by side: one row per benchmark, one column
per version (experiment without its suite prefix, and schedule: `pesto-hybrid`, `pluto static`,
`pluto dynamic`...), for each suite and size. `best_time` is added before the default columns.

- `table`, `markdown`: one table per indicator, then the notes; `-` is a version without a result,
  an empty cell an indicator that was not measured;
- `csv`: a single table, one row per benchmark and indicator;
- `ods`: one sheet per suite and size, the versions grouped under each indicator. The best version
  of each benchmark is green (all of them when equal at the displayed precision), by conditional
  formatting: the colors follow the values when a cell is edited. `team`, `regions`, `uncounted`,
  `total_points`, `overhead` and `mem_bw` don't rank the versions and have no color.

The `.ods` of both views ends with a `Metrics` sheet that explains the indicators it contains.

`-e` and `--schedule` choose the versions; `--schedule` drops Pesto, which has no schedule.

## Which configuration

The parameters (tile sizes, `DIV*`) of an entry are those of its **best re-measured
configuration**, not the fastest of the sweep: finetune re-runs the `--top-n` best sweep
configurations `perf_nrun` = 40 times, keeps the trimmed mean of the `perf_nmedianrun` = 20
median runs, and `best_correct` in its JSON is the fastest of them that passes the output
comparison. Over several dates, the lowest such trimmed mean wins (as `results.py --pick best`).
Single sweep times are noisy: on the article results, the fastest sweep configuration is not the
best re-measured one in more than half of the runs.

An entry is skipped (and listed) when the run has no correct result, when its best
configuration has no complete perf record (fewer than `perf_nmedianrun` times), or when the run
was interrupted (`best --include-interrupted` to keep them).

`run` rebuilds each entry from the current config, exactly as finetune does (Pluto, OpenMP
schedule, maxcut, same flags and environment file), and only adds the instrumentation before
compilation. If an option differs from the sweep's (compiler version, flags, Pluto flags,
schedule, environment, maxcut), it is reported in `changed_options` and in the report notes.

## Indicators

| variant | build | indicators |
|---|---|---|
| `volume` | `instrument_omp.awk` + `-DPESTO_LOADBALANCE` | points (entries into an innermost loop body) per thread, per parallel region |
| `time` | same + `-DPESTO_LB_TIME_ONLY` | busy time per thread, per parallel region; no counter, so vectorization is kept |
| `likwid-kernel` | marker region `kernel` around the timed kernel | hardware counters per core over the kernel |
| `likwid-regions` | one marker region `r<k>` per parallel loop nest | hardware counters per core and per nest |

The `time` variant also saves `thread_time`, the busy time of each thread over the run (0 for a
core that no region used), drawn by the `balance-box` figure of `plots.py`. To add it to results
made before, keeping their other variants:

```bash
scripts/article/loadbalance.py run --variants time --skip-done --date <their date>
```

Columns of the report:

| column | meaning |
|---|---|
| `volume avg/max`, `time avg/max` | Σ_regions avg over the team / Σ_regions max: 1 is perfect, 0.5 means the busiest thread does twice the average, half of the team waits at the barriers. Summed region by region, so an imbalance that reverses between regions does not cancel out |
| `volume util64`, `time util64` | Σ_regions Σ_threads work / Σ_regions (max × `omp_get_max_threads()`): the same over every core, not only the team. Pesto's `num_threads(min(NTHREADS, ...))` can run a region on fewer threads: the team is then balanced, but the other cores idle |
| `team` | smallest..largest team of the regions |
| `time overhead` | kernel time of the `time` build / trimmed mean of the sweep: how much the timers disturb |
| `likwid busy` | `CLOCK` group, avg/max over the cores of unhalted core cycles in the kernel, run with `OMP_WAIT_POLICY=passive GOMP_SPINCOUNT=0` (threads sleep at the barriers instead of spinning, which would count as busy). Covers the whole kernel and every core, sequential parts included; the passive wait slows the run, so its time is not comparable |
| `likwid flops` | `FLOPS_DP`, avg/max over the cores of the double-precision operations: useful work, vectorization included (PolyBench) |
| `likwid MB/s` | `MEM`, memory bandwidth (measured per socket): explains a `time` imbalance that `volume` doesn't show (NUMA, saturation) |
| `worst nest` | `likwid-regions` + `CLOCK`, smallest avg/max of the per-core runtime over the nests: which nest is the least balanced. The markers stop before the barrier (`for nowait`), so the default (active) wait policy is kept. Values are summed over every instance of a nest |

The full per-region and per-event data are in `summary.json` and the LIKWID CSV files.

## Reading the results

- Pesto vs Pluto `static`: the balance each tiling **builds**. This is the comparison that
  supports the argument.
- Pluto `static` vs `dynamic` / `guided`: what the OpenMP runtime recovers, hence what the
  initial imbalance costs when left to run time.
- Pesto vs Pluto `dynamic`: mixes the two effects and supports no conclusion.
- `volume` is exact and reproducible for `static` (for `dynamic`/`guided` the assignment changes
  between runs: median of 3); `time` and LIKWID capture locality, NUMA and frequency effects.

## Outputs

```text
results/loadbalance/best.json                                            manifest (best)
results/loadbalance/<date>/<suite>/<size>/<experiment>/<bench>[_<schedule>]/
    summary.json                 entry, indicators of each variant, build commands, errors
    volume.c, time.c, likwid-*.c instrumented sources (as compiled)
    volume.stderr, time.stderr   loadbalance.h reports of every run
    likwid-<variant>_<group>.csv likwid-perfctr output; .stderr next to it
```

## How the code is instrumented

- `volume`, `time`: Pesto's
  [instrument_omp.awk](../pesto/utilities/load-balance-evaluation/README_loadbalance_en.md)
  (unchanged) with [tools/loadbalance/loadbalance.h](../tools/loadbalance/loadbalance.h), a copy
  of Pesto's header with the same macros that adds `util64`, the count of uncounted regions
  and a `[loadbalance-json]` line on stderr. Before the awk script, multi-line `for` headers are
  joined (only whitespace changes): clang-format splits them in the Pesto sources, and the awk
  script would not count the points of such innermost loops.
- `likwid-kernel`: `LIKWID_MARKER_START/STOP("kernel")` in a parallel region right after
  `polybench_start_instruments;` / `NPDP_TIMER_START;` and before the matching stop, so the
  initialization isn't measured.
- `likwid-regions`: `#pragma omp parallel for C` becomes
  `#pragma omp parallel C₁ { START("r<k>"); #pragma omp for C₂ nowait <loop> STOP("r<k>"); }`,
  with `num_threads`, `if`, `proc_bind`, `shared`, `default` and `copyin` in C₁ and the other
  clauses in C₂.
- Only the benchmark source is instrumented, not `polybench.c`.
- The LIKWID runs use `likwid-perfctr -C <cpus> -g <group> -m`, which pins the threads, so
  `OMP_PLACES` and `OMP_PROC_BIND` are unset for them. LIKWID's prefix is taken from
  `likwid-perfctr`'s location, or `$LIKWID_PREFIX`.

## Checks

The report notes:

- `uncounted regions`: regions with time but no counted point, i.e. the awk script missed an
  innermost loop; `volume` is then wrong for that entry;
- `total points differ between variants`: the Pluto schedules of a benchmark must count the same
  points; Pesto may differ when it fuses statements that Pluto distributes (or the reverse), so
  between Pesto and Pluto this is only a hint;
- `options changed`: see [Which configuration](#which-configuration);
- the error of a variant that failed (build, run, timeout, missing LIKWID CSV).
