# Load-balance evaluation

[scripts/article/loadbalance.py](../scripts/article/loadbalance.py) measures how the work of
the best configuration of every article run is spread over the cores: Pluto under each
OpenMP schedule (`static`, `dynamic`, `guided`) and Pesto.

- [Workflow](#workflow)
- [Which configuration](#which-configuration)
- [Indicators](#indicators)
- [Reading the results](#reading-the-results)
- [Speedup without better balance](#speedup-without-better-balance)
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
scripts/article/loadbalance.py report --view speedup -z xl  # causes of each speedup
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
| `--view long\|pivot\|speedup` | `long` (default): one row per run. `pivot`: compare the versions of each benchmark, see below. `speedup`: split the speedup of Pesto into its causes, see [Speedup without better balance](#speedup-without-better-balance) |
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

## Speedup without better balance

Algebraic tiling is meant to be faster because it balances the load. Some benchmarks are faster
with an equal or worse balance. This section separates the causes, gives what is known, and lists
the runs that remain to be done.

### Splitting a speedup

`report --view speedup` compares every Pesto version with every Pluto schedule. From the `time`
variant, it splits the speedup into three factors:

```text
instrumented speedup = busy x balance x outside

busy     Pluto / Pesto time spent working, summed over the threads
balance  Pluto / Pesto time of the busiest thread of each region, for the same total work
outside  Pluto / Pesto share of the time outside the work of the parallel regions
```

Above 1, a factor is in favor of Pesto. A gain that comes from `balance` supports the claim. A gain
that comes from `busy` means that the code itself is cheaper to run.

`article` is the speedup of the article sweeps. Two notes warn about the measurement:

- `not comparable with the article`: the instrumented run takes less than 0.8 or more than 1.25
  times the article time. Its balance may not be that of the run whose speedup is reported.
- `LIKWID unreliable`: the run under LIKWID takes more than twice the time of the `time` variant, so
  its counters do not describe the kernel. This affects most trapezoidal and NPDP codes of Pesto
  (nw xl: up to 50 s instead of 1 s), maybe because the size of the team changes between regions.

### What is known

Load-balance results of 2026-12-28, against the Pluto schedule that is the fastest in the article:

| benchmark | article | instrumented | busy | balance | outside |
|---|---|---|---|---|---|
| syr2k xl2 (dynamic) | 1.42 | 1.33 | 1.00 | 1.33 | 1.00 |
| nw xl (dynamic) | 3.19 | 3.14 | 3.79 | 0.86 | 0.96 |
| sw xl (dynamic) | 2.68 | 2.63 | 3.61 | 0.75 | 0.97 |
| jacobi-2d xl (static) | 1.84 | 0.99 | 1.73 | 0.57 | 1.00 |
| gesummv xl (guided) | 2.94 | 0.88 | 0.57 | 1.59 | 0.98 |

| cause | benchmarks | evidence | status |
|---|---|---|---|
| Better balance | syr2k | The gain is in `balance`. On one thread (xl), Pesto and Pluto take the same time: 7.22 and 7.18 s | supported |
| Cheaper work | jacobi-2d | On one thread, where balance plays no role, Pesto takes 10.9 s and Pluto 19.1 s: 1.74x, close to `busy` | supported |
| Cheaper work | nw, sw | The gain is in `busy`. Pluto fuses the row scan and the column scan in one innermost loop and does not tile `k`. Pesto splits them and tiles `k` | mechanism to confirm |
| Memory placement | gemver; maybe gesummv, atax, bicg | gemver xl: 1.47x in the article, 0.90x with interleaved memory | to confirm: the dates differ too |

The one-thread times come from the scaling experiment, which was still running.

Memory placement matters because PolyBench initializes its arrays on one thread, on a machine with
two NUMA nodes. Complete sweeps with `numactl --interleave=all` (`results/numa`, 2026-12-30) change
the three speedups that they cover, over the best Pluto schedule:

| xl | article | interleaved |
|---|---|---|
| 2mm | 1.03 | 1.22 |
| 3mm | 0.99 | 1.18 |
| gemver | 1.47 | 0.90 |

These runs are from 2026-12-30, those of the article from 2026-12-15 (Pluto) and 2026-12-25 (Pesto).
The state of the machine may have changed as well: the same configuration of gesummv xl takes 3.9 ms
in the article and 11.3 ms in the load-balance run. Each series is stable, so repeating a run in the
same session does not reveal the problem.

### Runs to do

No sweep and no full rerun: `loadbalance.py run` rebuilds only the best configurations. The commands
start from the root of the repository, on the machine of the sweeps, after `source sourceme`. They
write to new directories. Set the date once, so that a batch that runs past midnight stays together:

```bash
D=$(date +%F)
LB=./scripts/article/loadbalance.py
MAIN=results/loadbalance/best-main.json   # hybrid, NPDP, and every Pluto run
TPZ=results/loadbalance/best-tpz.json     # trapezoidal
```

**1. Memory placement** (about 25 minutes). Three passes with both tools and 64 threads: default
memory, interleaved, then default again to detect a drift of the machine.

```bash
B="-b 2mm -b 3mm -b gemver -b gesummv -b atax -b bicg -b mvt -b gemm -b syr2k -b jacobi-2d -b fdtd-2d -b heat-3d"
for pass in default1 interleave default2; do
  N=""; [ $pass = interleave ] && N="numactl --interleave=all"
  for m in $MAIN $TPZ; do
    tsp-add $N $LB --out results/numa-lb/$pass --manifest $m \
      run --variants time --nrun-time 10 -z xl $B --date $D
  done
done
```

| result | conclusion |
|---|---|
| default1 = default2, interleaved differs | memory placement is the cause |
| default1 and default2 differ | the machine drifts: the two tools must be measured in the same session |
| all three agree | placement does not matter for this benchmark |

The tile sizes were tuned with default memory, so a small difference proves nothing. Compare the
passes with each other, not with the article: the timers have a cost.

**2. One thread** (about an hour). Balance plays no role, so what remains is the cost of the code.
One thread also avoids the changing teams that may disturb LIKWID. NPDP uses size `l` to stay short.

```bash
sed 's#^env = .*#env = "env/scaling/t1.env"#' experiments/article.toml > /tmp/lb-t1.toml
T1="$LB -c /tmp/lb-t1.toml --out $PWD/results/lb-t1"
R="run --variants time,likwid-kernel --groups CLOCK,L2,L3,TLB,MEM --nrun-time 3 --date $D"
tsp-add $T1 --manifest $MAIN $R -z l -b nw -b sw -b triang
tsp-add $T1 --manifest $MAIN $R -z xl -b jacobi-1d -b heat-3d
tsp-add $T1 --manifest $TPZ $R -z xl -b jacobi-1d -b heat-3d
```

The LIKWID runs of 2026-12-30 failed: `loadbalance.py` did not accept a relative `--out` for them. Their
times are valid. To measure only the missing counters, set `D=2026-12-30` and add `--skip-done` to `R`.

The cause is cheaper work if the speedup on one thread is close to `busy` on 64 threads. The groups
then tell cache misses (`L2`, `L3`), page walks (`TLB`) and memory traffic (`MEM`) apart. The report
notes these runs as not comparable with the article, which is expected on one thread. The tiles of
Pesto do not change: `NTHREADS` only bounds the size of the teams.

**3. Loop fission in nw and sw** (about 5 minutes). With `--nofuse`, Pluto splits the two scans as
Pesto does, but still does not tile `k`.

```bash
sed 's/--parallel --diamond-tile --nounroll --prevector/& --nofuse/' experiments/article.toml > /tmp/lb-nofuse.toml
tsp-add $LB -c /tmp/lb-nofuse.toml --out results/lb-nofuse --manifest $MAIN \
  run --variants time -z xl -b nw -b sw --date $D
```

If `busy` drops from 3.6-3.8 to about 1, splitting the loop explains the gain. What remains comes from
tiling `k` and from the order of the iterations. The tile sizes are those tuned for the fused code.

**4. Code generator** (already queued). `polybench-pesto-rect` has the rectangular tiles of Pluto and
the code generator of Pesto. Pluto / rect measures the code generator, rect / hybrid the tiling. It
covers the benchmarks of the hybrid experiment, not the trapezoidal ones or NPDP.

Then read each batch:

```bash
for pass in default1 interleave default2; do $LB --out results/numa-lb/$pass report --view speedup; done
$LB --out results/lb-t1 report --view speedup
$LB --out results/lb-nofuse report --view speedup
```

### Using the results

1. Give each benchmark one main cause: balance, cheaper work, memory placement, or mixed.
2. If interleaving does not change which tool wins, keep the numbers of the article and cite the test as a
   control. If it does, rerun only that benchmark with interleaved memory, or state the limit.
3. Credit algebraic tiling with the gains in `balance` only. Report the others as gains of the
   generated code.

A campaign on 32 threads (one socket) would also avoid the NUMA effects, but it needs new sweeps,
takes weeks, and leaves half of the machine idle. It is not planned.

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
