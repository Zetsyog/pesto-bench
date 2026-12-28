# Finetune

`tools/finetune/` searches the parameters (tile sizes, divisors, ...) that give the
best performance for one benchmark compiled with Pesto or Pluto. It checks that the
fastest configuration still computes the right result, and writes the results to a
log and, optionally, to JSON/CSV files.

`scripts/article/run.py` and the `scripts/npdp/run_*.sh` scripts call it for every
benchmark. This page describes the tool itself.

- [Overview](#overview)
- [Running it](#running-it)
- [What the benchmark must do](#what-the-benchmark-must-do)
- [Examples](#examples)
- [Parameters](#parameters)
- [How a configuration is built](#how-a-configuration-is-built)
- [Measurement](#measurement)
- [Correctness check](#correctness-check)
- [Outputs](#outputs)
- [Interrupting](#interrupting)
- [Options reference](#options-reference)
- [For maintainers](#for-maintainers)

## Overview

An experiment has four phases:

1. **Sweep**: every configuration (the Cartesian product of the `--param` values) is
   built and run **once**. The `--top-n` fastest (default 20) are kept. With
   `--sweep-timeout-ratio`, runs that are too slow to be kept are cut short (see
   [Pruning slow sweep runs](#pruning-slow-sweep-runs)).
2. **Re-measurement**: each kept configuration is run `--perf-nrun` times (default 5).
   They are ranked by trimmed mean (see [Measurement](#measurement)).
3. **Correctness check** (with `--output-dump-baseline`): the configurations are checked
   in ranking order against a reference program, until one matches. That one is the
   *best correct run*.
4. **Outputs**: the log (always), and the `-o` JSON/CSV files.

## Running it

```bash
python3 tools/finetune [OPTIONS] SOURCE...
# or, with tools/ on the module path:
PYTHONPATH=tools python3 -m finetune [OPTIONS] SOURCE...
```

`SOURCE...` are the C files compiled together into the benchmark binary, for example
`polybench.c gemm.pesto.c`.

## What the benchmark must do

- **Parameters** reach the program as macros: every configuration is compiled with
  `-DNAME=value` for each `--param NAME ...`.
- **Time**: the program prints its kernel time on **stdout**, as **exactly one line
  holding only a number** (e.g. `printf("%0.6f\n", t)`). Other stdout lines are allowed if
  they aren't bare numbers. No such line, or several, is an error
  (`no time output` / `ambiguous time output`).
- **Exit code** 0 on success. Anything else marks the run as failed.
- **Output dump** (only for the correctness check): compiled with the
  `--output-dump-flags`, the program writes its results on **stderr**.

PolyBench and NPDP_Bench already do this:

| | time | dump flags | notes |
|---|---|---|---|
| PolyBench | `-DPOLYBENCH_TIME` | `-DPOLYBENCH_DUMP_ARRAYS` (default) | values printed with `%0.2lf` |
| NPDP_Bench | `-DNPDP_TIME` | `-DNPDP_DUMP` | needs a fixed `-DNPDP_RSEED=<seed>` so both programs get the same input |

The program runs with the per-run work directory as its current directory, so it must
not depend on files relative to the directory finetune was started from.

## Examples

The PolyBench examples assume `source sourceme` and
`U=$POLYBENCH_DIR/utilities; G=$POLYBENCH_DIR/linear-algebra/blas/gemm`.

Pesto source, two divisors, with the correctness check and JSON/CSV results:

```bash
python3 tools/finetune "$U/polybench.c" "$G/gemm.pesto.c" -I "$U" \
    --compiler-extra-flags="-lm -DEXTRALARGE_DATASET -DPOLYBENCH_TIME" \
    --env env/omp32.env --force-omp-schedule static \
    --param DIV0 "[8,256,pow2]" --param DIV1 "[8,512,pow2]" \
    --output-dump-baseline "$U/polybench.c" "$G/gemm.c" \
    --log-file gemm.log -o gemm.json -o gemm.csv
```

Pluto, tile sizes `T0..T2`. Pass flags that start with `-` as one `=` argument:

```bash
python3 tools/finetune "$U/polybench.c" "$G/gemm.c" -I "$U" \
    --pluto "$PLUTO_BIN" \
    --pluto-flags="--tile --parallel --diamond-tile --nounroll --prevector" \
    --pluto-custom-vec-pragma="#pragma GCC ivdep" \
    --compiler-extra-flags="-lm -DEXTRALARGE_DATASET -DPOLYBENCH_TIME" \
    --param T0 "[16,256,pow2]" --param T1 "[16,256,pow2]" --param T2 "[16,256,pow2]" \
    --output-dump-baseline "$U/polybench.c" "$G/gemm.c"
```

NPDP, dynamic schedule, 5 s per timed run:

```bash
python3 tools/finetune "$NPDP_DIR/nussinov/nussinov.pesto.c" -I "$NPDP_DIR/include" \
    --compiler-cflags "-march=native -O3 -fopenmp" \
    --compiler-extra-flags="-lm -DN=2000 -DNPDP_TIME -DNPDP_RSEED=42" \
    --force-omp-schedule dynamic --timeout 5 \
    --param DIV0 "[2,512,pow2]" \
    --output-dump-baseline "$NPDP_DIR/nussinov/nussinov.c" --output-dump-flags=-DNPDP_DUMP
```

## Parameters

`--param NAME EXPR`, repeated once per parameter.

| EXPR | values | example |
|---|---|---|
| `[MIN,MAX]` | MIN, MIN+10, ... up to MAX | `[0,30]` → 0 10 20 30 |
| `[MIN,MAX,STEP]` | MIN, MIN+STEP, ... up to MAX | `[16,64,16]` → 16 32 48 64 |
| `[MIN,MAX,pow2]` | powers of two in [MIN, MAX] | `[3,32,pow2]` → 4 8 16 32 |
| `{a,b,c}` | exactly these values | `{16,32,64}` |
| `{=a,b,c=}` | a *set*: see below | `{=16,32=}` |

- All parameters are combined as a **Cartesian product**: `--param A "{1,2}" --param B
  "{3,4}"` gives (1,3) (1,4) (2,3) (2,4).
- **Sets** (`{=...=}`) are **zipped** instead: `--param A "{=1,2=}" --param B "{=3,4=}"`
  gives (1,3) (2,4). Either all parameters are sets of the same length, or none is.
- **Pluto tile sizes** come from the parameters named `T<n>`. They are written to
  Pluto's `tile.sizes` file ordered by `n`. Only the order matters: `T0 T1 T2` and
  `T1 T2 T3` both give three sizes. The `T<n>` parameters are also passed as `-D` macros
  like any other.
- **Dynamic parameters** (`dyn[min,INIT]`, `dyn[tpz_vol,INIT,MAX]`) search one parameter
  with a heuristic instead of enumerating it. At most one is allowed, and it is searched
  for each combination of the others. The scripts no longer use them; the code is kept
  unchanged in `dynamic.py`.

## How a configuration is built

Each configuration is built in its **own temporary work directory**:

1. the sources are **copied** into the work directory;
2. **Pluto** (`--pluto`): `polycc` runs in the work directory on every source that has a
   `#pragma scop`, with the `T<n>` tile sizes;
3. **OpenMP schedule** (`--force-omp-schedule S`): adds `schedule(S)` to every
   `#pragma omp ... for ...` line without a `schedule` clause (other OpenMP pragmas are
   left alone, since the clause is invalid there);
4. **includes** (`--insert-include`): adds `#include <h>` at the top of each source,
   unless it already includes `h`;
5. **maxcut** (`--gen-maxcut`): generates `maxcut.h` in the work directory (see the
   option below);
6. **compile**: `<compiler> <cflags> <sources> -o <bin> <extra flags> -DNAME=value...`,
   plus `-iquote <dir>` for the directory of each original source. Quoted includes
   such as `#include "gemm.h"`, or Pesto's `*.trahrhe.*.h` headers, still resolve next to
   the original file. A `maxcut.h` generated in the work directory takes precedence over
   one left next to the source.

The re-measurement and the correctness check go through the same steps, so the checked
binary is the one that was timed (plus the dump flags).

The work directory is removed after the run, including after Ctrl-C or an error. So
nothing is written next to the sources, and several finetunes can run at the same time
(though concurrent runs disturb each other's timings). Use `--work-dir` to create the
work directories somewhere other than `$TMPDIR` (or `/tmp`), e.g. if `/tmp` is mounted
`noexec`.

A configuration whose build fails (compile error, Pluto error, ...) is logged as
`N/A (Build failed: <step> failed)` and the sweep continues.

## Measurement

- The sweep runs each configuration **once**, so it is only a coarse filter. That is
  why the `--top-n` best are re-measured.
- Re-measurement: `--perf-nrun` runs (default 5). The **trimmed mean** is the mean of the
  `--perf-nmedianrun` values (default 3) around the median. With 5 runs
  `[1.0, 1.1, 1.2, 1.3, 5.0]` and 3 median runs it averages `1.1 1.2 1.3`, which removes
  the outliers. `STD Dev %` is the standard deviation of all runs over the trimmed mean.
- Configurations are ranked by trimmed mean. One that fails during re-measurement is
  dropped (`Not enough runs completed`).
- `--timeout S` applies to every timed run (sweep and re-measurement). A run that times
  out is killed and logged as `S.00 (Timeout expired)`. It counts as a failure.
- `--dump-timeout S` applies to the dump runs of the correctness check. It is separate
  because the baseline is usually sequential and dumping is slow. Default: no timeout.

### Pruning slow sweep runs

`--sweep-timeout-ratio K` (off by default) shortens the sweep of slow benchmarks. Once
`--top-n` sweep runs have succeeded, a run that takes longer than the `--top-n`-th best
one cannot be kept anyway. So each later sweep run is killed after `K` times the **wall
time** of that run, and logged as `S.SS (Pruned)` (`"error": "Pruned"` in the JSON). The
limit tightens as faster runs are found.

- It doesn't change which configurations are kept, apart from the noise of a single
  run, which `K` covers: `K` must be at least 1; 1.5 is a safe value.
- No run is killed before `--sweep-timeout-min` seconds of wall time (default 1):
  the noise of a quick run is large compared to its time, so a ratio is not
  meaningful. A benchmark whose configurations all take less than that is swept in
  full; on a quick benchmark, a much slower configuration is still killed at that
  minimum. `0` removes the minimum.
- It uses the wall time, not the kernel time: the run also includes startup and
  initialization, which can be long (e.g. the arrays of heat-3d).
- `--timeout` still applies: the limit is the smaller of the two, and a run killed by
  `--timeout` is still logged as `Timeout expired`.
- It applies to the sweep only, not to the re-measurement or the correctness check,
  and not to a sweep with a dynamic parameter. The end of the sweep logs how many
  runs were pruned.

The order of the sweep matters: in the default `--sweep-order product`, the smallest
values come first, often the slowest configurations, so the limit tightens late.
`--sweep-order shuffle` runs the middle configuration first (the median value of each
parameter), then the others in a random order with a fixed seed, so the same command
always runs them in the same order.

## Correctness check

Enabled by `--output-dump-baseline SOURCE...` (the reference program, e.g. the original
PolyBench kernel). The baseline and the candidates are compiled with
`--output-dump-flags`, and their stderr dumps are compared.

- Dumps are split into whitespace-separated words. Line layout doesn't matter.
- **Numbers** match when `|run − baseline| ≤ atol + rtol × |baseline|`. The defaults,
  `--output-compare-rtol 1e-5` and `--output-compare-atol 1e-2`, absorb the last-digit
  rounding of PolyBench's 2-decimal output and small differences from reordering or FMA
  contraction. `nan` only matches `nan`. Set both to `0` for an exact comparison.
- **Text** (`begin dump: C`, ...) must match exactly, and both dumps must have the same
  number of words.
- Candidates are checked in trimmed-mean order. The check **stops at the first match**,
  logged as `Best correct run: {...}`. If none matches, finetune logs
  `No run produced an output matching the baseline.`
- For each candidate the log gives the number of values, mismatches, max absolute and
  relative error, and the first mismatch:
  `Run {T0=32} output comparison: 44000 values, 0 mismatches, max abs err 0, max rel err 0`.
- A warning is printed when a dump has no number at all: the dump flags are probably wrong.
When nothing matches, look at the first mismatch. A large relative error means a real
bug. A tiny one just above the tolerance may only need a looser `--output-compare-rtol`.

### Saving incorrect runs

With `--save-incorrect [DIR]` (default `incorrect`), each candidate whose output doesn't
match is kept for debugging, with everything needed to reproduce it:

```text
DIR/<YYYYmmdd-HHMMSS>_<benchmark>/     one per experiment (benchmark = stem of the last source)
  baseline/                            copy of the baseline build, created at the first incorrect run
    <baseline sources>  <name>.bin  baseline.dump.gz
  T0=1_T1=16/                          one per incorrect configuration
    <copied sources>  <generated files: *.pluto.c, *.omp.c, maxcut.h, ...>  <name>.bin
    output.dump.gz                     its output dump
    info.json                          what went wrong and how it was built
    rerun.sh                           re-run it and compare again
```

The configuration folder is the run's [work directory](#how-a-configuration-is-built),
moved instead of deleted, so it holds exactly what was compiled. Dumps are gzipped; read
them with `zless`. Since only the candidates checked before the first correct one are
compared, those are the ones that can be saved. Several experiments can share the same
DIR (the scripts use one per day); a name clash adds `_2`, `_3`, ... The JSON results
give each saved folder in `comparison.runs[].saved_to`.

`info.json` contains:

| field | content |
|---|---|
| `params` | the configuration |
| `saved_at`, `sources`, `baseline_sources` | when, and from which sources |
| `comparison` | `n_values`, `n_mismatches`, `max_abs_err`, `max_rel_err`, `rtol`, `atol`, `first_mismatch`, `output_hash`, `baseline_hash` |
| `mismatches` | the first 20 differences: `index` (token position), `line` (in the baseline dump), `expected`, `got`, `abs_err`, `rel_err` |
| `commands` | every command, in order (`pluto`, `gen_maxcut` with its concrete domain, `compile`, `run`), with paths pointing into the saved folder |
| `env` | the `--env` variables of the run |

`rerun.sh` runs the saved binary with the same environment, writes its dump to
`output.rerun.dump`, and compares it with `../baseline/baseline.dump.gz` using the same
tolerances. It exits with 0 if the output now matches and 1 if it is still wrong, so it
also tells you whether a failure is reproducible (a race shows up as a varying result).
To rebuild after editing a generated file, take the `compile` command from `info.json`.

The comparison itself can be run by hand on any two dumps (`.gz` or not):

```bash
python3 tools/finetune/compare.py baseline.dump.gz output.dump.gz --rtol 1e-5 --atol 1e-2
```

## Outputs

### Log

The log goes to stderr and, with `--log-file`, is also appended to that file. Every line
is `YYYY-MM-DD HH:MM:SS [LEVEL] finetune: message`.

`tools/gen_plot.py` parses it and depends on:

- the `Parsed options:` block, up to `Starting experiment...` (`Key: value` lines,
  continuation lines indented, keys such as `Sources`, `Compiler version`,
  `Compiler extra flags`, `Top N runs`, `Pluto`);
- the line `Measuring performance of the best runs...`, followed by a header line and one
  line per configuration: `<param values> <score> <trimmed mean> <stddev> <stddev %>`.

Keep these unchanged, or update `gen_plot.py` at the same time.

### JSON (`-o results.json`)

```jsonc
{
  "version": 1,
  "interrupted": false,          // true after Ctrl-C / SIGTERM / crash: partial results
  "options": {                   // what defines the experiment
    "sources": [...], "parameters": ["T0: [8, 256]pow2", ...],
    "compiler": "...", "compiler_version": "gcc (GCC) 16.2.0",
    "compiler_cflags": [...], "compiler_extra_flags": [...],
    "pluto": {"enabled": false, "binary": null, "flags": [...], "custom_vec_pragma": null},
    "force_omp_schedule": "static", "env": {"OMP_NUM_THREADS": "32", ...},
    "timeout": 0, "dump_timeout": 0, "perf_nrun": 5, "perf_nmedianrun": 3, "top_n": 20,
    "save_best": null, "load_best": null,
    "output_dump_baseline": [...], "output_dump_flags": [...],
    "output_compare_rtol": 1e-05, "output_compare_atol": 0.01,
    "gen_maxcut": null, "maxcut_instantiate": false, "maxcut_params": {}
  },
  "sweep": [                     // one entry per sweep run, in run order
    {"params": {"T0": 8}, "time": 0.0034, "error": null},
    {"params": {"T0": 16}, "time": null, "error": "Build failed: FTRunBuilderStepCompile failed"}
  ],
  "perf": [                      // one entry per re-measured configuration
    {"params": {"T0": 8}, "sweep_time": 0.0034, "times": [0.0033, 0.0032, 0.0035],
     "trimmed_mean": 0.0033, "stddev": 0.00015, "stddev_pct": 4.6, "error": null}
  ],
  "comparison": {                // null without --output-dump-baseline
    "baseline_hash": "d470…",    // sha256 of the baseline dump
    "baseline_error": null,      // set if the baseline itself failed
    "runs": [                    // checked candidates, in check order
      {"params": {"T0": 8}, "hash": "d470…", "equal": true, "n_values": 44000,
       "n_mismatches": 0, "max_abs_err": 0.0, "max_rel_err": 0.0,
       "first_mismatch": null, "error": null,
       "saved_to": null}         // --save-incorrect folder of an incorrect run
    ]
  },
  "best": {"params": {"T0": 8}, "trimmed_mean": 0.0033},          // fastest, correct or not
  "best_correct": {"params": {"T0": 8}, "trimmed_mean": 0.0033}   // fastest correct; null if none
}
```

Times are in seconds. A value that can't be computed (e.g. an infinite relative error) is
`null`.

### CSV (`-o results.csv`)

One row per re-measured configuration, fastest trimmed mean first, failed ones last:

| column | content |
|---|---|
| one per parameter | its value |
| `sweep_time` | time of the single sweep run |
| `trimmed_mean`, `stddev`, `stddev_pct` | re-measurement statistics (empty if it failed) |
| `error` | why re-measurement failed, empty otherwise |
| `correct` | `true` / `false`; empty if not checked (the check stops at the first match) |
| `max_abs_err`, `max_rel_err` | comparison errors, empty if not checked |

## Interrupting

Ctrl-C (SIGINT) or `kill` (SIGTERM) stops the experiment right away. The running
benchmark is killed, the work directories are removed, and the `-o` files are written
with what was measured so far (`"interrupted": true`). The exit code is 130.

## Restarting from the best runs

The sweep is usually the long part. `--save-best FILE` writes the `--top-n` best
configurations of the sweep to FILE (JSON) as soon as the sweep ends, or when it is
interrupted. `--load-best FILE` then skips the sweep: those configurations go straight
to re-measurement and the correctness check, which run as usual with the current options
(`--perf-nrun`, tolerances, baseline, ...).

```bash
python3 tools/finetune ... --param T0 "[8,256,pow2]" --save-best best.json
# later, without the sweep; --param can be left out
python3 tools/finetune ... --load-best best.json --perf-nrun 10
```

```jsonc
{
  "version": 1,
  "complete": true,               // false if the sweep was interrupted
  "options": {...},               // options of the run that wrote it, as in the JSON results
  "param_names": ["T0"],
  "runs": [                       // fastest first
    {"params": {"T0": 32}, "time": 0.0031}   // time of the single sweep run, in seconds
  ]
}
```

- Without `--param`, the parameter names come from the file. With `--param`, its names
  must be the same as in the file, otherwise finetune exits with an error.
- If the file has more runs than `--top-n`, only the `--top-n` best are used.
- A file from an interrupted sweep (`"complete": false`) is accepted, with a warning.
- The sources, compiler and flags are taken from the command line, not from the file:
  give the same ones as for the original run.
- In the JSON results of a restarted run, `sweep` is empty and `options.load_best` gives
  the file.

### From a log file

For a run made without `--save-best`, `tools/best_from_log.py` builds the same file from
the sweep lines of its log (`--log-file`, or the captured stderr):

```bash
python3 tools/best_from_log.py run.log -o best.json            # last experiment of the log
python3 tools/best_from_log.py run.log --list                  # experiments with a sweep
python3 tools/best_from_log.py run.log --experiment 0 --top-n 10 -o best.json
```

- `--log-file` appends, so a log can hold several experiments. The last one with a sweep
  is used by default; `--experiment K` picks another (numbered as `--list` prints them,
  negative values count from the end).
- `--top-n` defaults to the experiment's `Top N runs`.
- Failed sweep runs (`N/A ...`, timeouts) are skipped. A sweep that never reached
  `Measuring performance of the best runs...` gives `"complete": false`.
- Times have the 6 decimals of the log. Parameter names truncated to 15 characters in the
  sweep header are restored from the `Parameters` block of the options.
- `options` holds the `Parsed options` block of the log (as strings), plus `log_file` and
  `log_start`.

## Options reference

### Sources and compiler

| option | default | description |
|---|---|---|
| `SOURCE...` | | C files compiled together into the benchmark binary |
| `--compiler-bin BIN` | `gcc` | compiler (name in `PATH` or path) |
| `--compiler-cflags FLAGS` | `-march=native -O3 -fopenmp` | **replaces** the default flags; placed before the sources |
| `--compiler-extra-flags FLAGS` | | added after `-o <bin>` (libraries, macros: `-lm -DEXTRALARGE_DATASET`) |
| `-I, --include-dir DIR...` | | include directories, added to the extra flags |
| `--insert-include HEADER...` | | headers inserted as `#include <HEADER>` at the top of each source |
| `--work-dir DIR` | `$TMPDIR` or `/tmp` | where the per-run work directories are created |

Options taking flags accept a single string split on spaces. For flags starting with `-`,
use the `=` form: `--compiler-extra-flags="-lm -DN=2000"`.

### Parameters

| option | description |
|---|---|
| `--param NAME EXPR` | parameter to sweep, see [Parameters](#parameters) |
| `--gen-maxcut SCRIPT` | path to Pesto's `utilities/gen_maxcut.py`; see below |
| `--maxcut-instantiate` | instantiate the parametric gen_maxcut domain from the benchmark macros; see [Parametric domains](#parametric-domains---maxcut-instantiate---maxcut-param) |
| `--maxcut-param NAME=VALUE` | value of a domain parameter (repeatable); implies `--maxcut-instantiate` |

`--gen-maxcut`: sources generated by Pesto's trapezoidal tiling document the command that
generates their `maxcut.h`, in a comment:

```c
/* max_cut_volume() comes from maxcut.h.
 * Regenerate it for THIS transformed domain (set --t to your DIV0 value):
    python3 gen_maxcut.py \
      --domain "[N] -> { ... }" \
      --t $((DIV0 * 2)) \
      --f1 0 \
      --func max_cut_volume \
      --out maxcut.h
 * The --f1 above is min(x1) on this domain; it changes with the domain.
 */
```

For each configuration finetune extracts this command (from `python3 gen_maxcut.py` to
the next line starting with `*`). It replaces `$NAME`, `${NAME}` and `$((expression))`
with the parameter values (integer `+ - * / %`), `gen_maxcut.py` with `SCRIPT`, and the
`--out` file with `maxcut.h` in the work directory. It runs the command (which needs
`iscc`) in the work directory. A parameter used by the command but not given with
`--param` fails the build of that configuration.

#### Parametric domains (`--maxcut-instantiate`, `--maxcut-param`)

Pesto writes the domain with the problem size as isl parameters, e.g.
`[_PB_N] -> { [t2, t4] : 0 <= t2 < _PB_N and ... and _PB_N >= 10 }` for PolyBench or
`[n, l] -> { ... }` for NPDP. With a parametric domain, gen_maxcut generates a
`max_cut_volume` that also takes the parameters, while the generated code calls
`max_cut_volume(b)`. lexmin(x1) can also be piecewise in a parameter, which gen_maxcut
can't use. Pesto's own test harness therefore instantiates the domain before calling
gen_maxcut, and these options do the same:

- `--maxcut-instantiate` replaces each parameter by its value for the benchmark being
  built. Values are read from the benchmark's macros: parameter `_PB_X` takes the value of
  macro `X` (PolyBench's `_PB_X` is the runtime variable `x` by default, while `X` is the
  dataset size), and any other parameter `P` takes macro `P`. A small probe program, made of
  the source's `#include` lines (except `maxcut.h`) and a `main` printing these macros, is
  compiled with the benchmark's flags (`--compiler-cflags`, `--compiler-extra-flags`, `-I`,
  the dataset `-D...`) and run once per experiment.
- `--maxcut-param NAME=VALUE` (repeatable) gives a value explicitly and implies
  `--maxcut-instantiate`. Explicit values win over macros. NPDP's `n` and `l` are not
  macros, so give them: `--maxcut-param n=2000 --maxcut-param l=0` (`l` is
  `NPDP_MIN_LOOP`, 0 by default).

Instantiation substitutes the values (`4_PB_N` becomes `4*2000`). Constraints left
without any variable (the parameter context, such as `_PB_N >= 10`) are **checked** and
then dropped: a value that violates one fails that configuration's build with the
constraint in the log. A parameter that has no value also fails the build, and the error
names it. The values used are logged once (`gen_maxcut domain parameters: _PB_N=2000
(macro N)`), and the concrete command is in the `commands` of a saved incorrect run.

Example, a PolyBench TPZ source:

```bash
python3 tools/finetune "$U/polybench.c" "$G/gemm.pesto.c" -I "$U" \
    --compiler-extra-flags="-lm -DEXTRALARGE_DATASET -DPOLYBENCH_TIME" \
    --param DIV0 "[2,256,pow2]" --param DIV2 "[4,512,pow2]" \
    --gen-maxcut pesto/utilities/gen_maxcut.py --maxcut-instantiate
```

### Pluto

| option | default | description |
|---|---|---|
| `--pluto [POLYCC]` | | use Pluto; without a value, `polycc` from `PATH` |
| `--pluto-flags FLAGS` | `--tile --nounrolljam --parallel` | **replaces** the default flags |
| `--pluto-custom-vec-pragma PRAGMA` | | removes Pluto's `#pragma ivdep` and replaces `#pragma vector always` with `PRAGMA` |

### OpenMP and environment

| option | description |
|---|---|
| `--env FILE` | variables added on top of the current environment for every run. One `KEY=value` per line; empty lines and `#` comments are skipped; surrounding quotes are removed. See `env/*.env` |
| `--force-omp-schedule S` | adds `schedule(S)` to the OpenMP loop pragmas (see [How a configuration is built](#how-a-configuration-is-built)) and sets `OMP_SCHEDULE=S` |

### Measurement

| option | default | description |
|---|---|---|
| `--top-n N` | 20 | configurations of the sweep that are re-measured |
| `--perf-nrun N` | 5 | runs per re-measured configuration |
| `--perf-nmedianrun K` | 3 | runs around the median averaged by the trimmed mean (1 ≤ K ≤ N) |
| `--timeout S` | 0 (none) | timeout of each timed run, in seconds |
| `--dump-timeout S` | 0 (none) | timeout of each dump run of the correctness check |
| `--sweep-timeout-ratio K` | 0 (off) | kill a sweep run after `K` × the wall time of the `--top-n`-th best (`K` ≥ 1); see [Pruning slow sweep runs](#pruning-slow-sweep-runs) |
| `--sweep-timeout-min S` | 1 | `--sweep-timeout-ratio` never kills a run before `S` seconds of wall time (0: no minimum) |
| `--sweep-order O` | `product` | `product`: Cartesian product order; `shuffle`: middle configuration first, then a fixed random order |

### Correctness check

| option | default | description |
|---|---|---|
| `--output-dump-baseline SOURCE...` | | reference program; enables the check |
| `--output-dump-flags FLAGS` | `-DPOLYBENCH_DUMP_ARRAYS` | flags added to the baseline and candidates for the dump runs (adds to the default) |
| `--output-compare-rtol R` | `1e-5` | relative tolerance |
| `--output-compare-atol A` | `1e-2` | absolute tolerance |
| `--save-incorrect [DIR]` | `incorrect` | keep each incorrect candidate (sources, binary, dump, `info.json`, `rerun.sh`); see [Saving incorrect runs](#saving-incorrect-runs). `--save-incorrect-sources` is an alias |

### Outputs

| option | description |
|---|---|
| `--log-file FILE` | append the log to FILE (it is also printed on stderr) |
| `-o, --output FILE` | write the results to FILE; `.json` or `.csv`, repeatable |
| `--save-best FILE` | write the best configurations of the sweep to FILE; see [Restarting from the best runs](#restarting-from-the-best-runs) |
| `--load-best FILE` | skip the sweep and use the configurations of FILE |

## For maintainers

### Code layout

The code is in the [tools/finetune/](../tools/finetune/) package:

| module | content |
|---|---|
| `__main__.py`, `cli.py` | entry point, logging, signals, writing the outputs |
| `options.py` | `FTOptions`: command line parsing and validation |
| `params.py` | `FTParameter*`, `FTParamInstance`, `parse_param_expr`, `FixedSizeSortedList` |
| `builder.py` | `FTRunBuilder`: work directory, chain of steps; `tile_sizes_from_params` |
| `transforms.py` | the steps (`FTRunBuilderStep*`), `FTBuildContext` (work dir, source dirs, commands run), `add_omp_schedule` |
| `maxcut.py` | gen_maxcut command extraction, `$NAME`/`$((expr))` substitution, domain instantiation (ported from Pesto's `test/harness/run_bench.py`), macro probe |
| `workdir.py` | creation and cleanup of the work directories |
| `run.py` | `FTRun`: runs a binary; `parse_kernel_time` |
| `experiment.py` | `FTExperiment`: sweep, re-measurement, correctness check; `trimmed_mean` |
| `compare.py` | `compare_dumps`: tolerant comparison; also a command-line tool (stdlib only) used by `rerun.sh` |
| `save.py` | `IncorrectRunSaver`: the `--save-incorrect` folders, `info.json`, `rerun.sh` |
| `results.py` | result records, JSON and CSV writers |
| `bestruns.py` | the `--save-best` / `--load-best` file (`tools/best_from_log.py` builds one from a log) |
| `dynamic.py` | dynamic parameter searches (unused by the scripts, kept as is) |

### Extending

- **New parameter syntax**: subclass `FTParameter` and recognize it in
  `parse_param_expr` (`params.py`). Enumerate it in `FTExperiment._gen_param_instances`.
- **New build step**: subclass `FTRunBuilderTransform` and implement
  `apply(bundle, params, ctx)`. Read `bundle.sources`, write new files in
  `ctx.workdir`, and return a new `FTTransformSourceBundle`, or `None` on failure (the
  configuration is then reported as a failed build). Add it in
  `FTExperiment._ftrun_from_options` so every phase uses it.
- Log format: see [Outputs](#log) before changing a log line.

### Tests

```bash
python3 -m unittest discover -s tests -v
```

The unit tests cover parameter parsing, the comparison, and the helpers (trimmed mean,
time parsing, tile order, OpenMP and include insertion). `test_maxcut.py` covers the
gen_maxcut command, domain instantiation, the macro probe and the step with a fake
`gen_maxcut.py`. `test_end_to_end.py` runs finetune on `tests/fixtures/toy/` (a compile
error, a fast but wrong configuration and a correct one) and checks the JSON/CSV results,
the saved incorrect run and its `rerun.sh`, the cleanup, and two concurrent runs. It is skipped without a C compiler (`$CC`, `gcc` or `cc`).
