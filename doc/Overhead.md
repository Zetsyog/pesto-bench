# Cost of the Trahrhe functions

`scripts/article/overhead.py` measures the time that Pesto codes spend computing their
algebraic tile bounds: every call to `*_trahrhe_*`, `*_Ehrhart` and `max_cut_volume` in the
kernel.

```bash
source sourceme
scripts/article/overhead.py run -b syr2k -z xl     # one benchmark
scripts/article/overhead.py run --skip-done        # every article run
scripts/article/overhead.py report --format csv
scripts/article/plots.py overhead                  # figure, see Experiments.md
```

Use the compiler of the article runs (`CC=...`), otherwise the report says `options changed`.

`run` takes the best re-measured configuration of each run, as `loadbalance.py best` does
(results since 2026-12-14, `--since`), and only for the Pesto experiments of the article
figures (`-e` selects others). It builds it twice, as finetune does and with the calls
wrapped (`tools/overhead/`), and runs both in turn `--nrun` times (5 by default). Medians
and raw counters go to `results/overhead/<date>/<suite>/<size>/<experiment>/<bench>/summary.json`,
next to the instrumented source.

## Indicators

| column | |
|---|---|
| `calls` | timed calls, over all the threads. A call in the arguments of another one is part of it |
| `ns/call` | mean time of a call |
| `sum %` | time in the calls, over all the threads / (threads x kernel time) |
| `max %` | time in the calls of the thread that spends the most in them / kernel time |
| `plain time` | kernel time without instrumentation, used in both percentages |
| `slowdown` | kernel time with / without instrumentation: how much the measurement disturbs the run |

The times come from the TSC, with fences around each call, so that a call cannot overlap the
code around it as it does in the normal program: they are an upper bound. The cost of an
empty measurement is subtracted. With a `slowdown` far from 1, or few calls, the percentages
are only orders of magnitude.

## Dichotomy and exact forms

`--exact` compares both forms of the Trahrhe functions on full algebraic tiling
(`polybench-pesto-atiling`, by default `syr2k`, `syrk`, `atax` and `bicg`), with the best
tile sizes of the dichotomy form for both. It also checks that the outputs match, with the
tolerances of finetune. It needs results of that experiment, and the sources of the exact form:

```bash
scripts/article/run.py -e polybench-pesto-atiling -z xl
for b in blas/syr2k blas/syrk kernels/atax kernels/bicg; do
    scripts/polybench/gen_pesto.sh configuration_files/polybench/default-atiling-exact.json \
        pesto-exact "$POLYBENCH_DIR/linear-algebra/$b/$(basename "$b").c"
done
scripts/article/overhead.py run --exact -z xl
```

Trapezoidal tiling is not covered: Pesto always generates the dichotomy form for it.
