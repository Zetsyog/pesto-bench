# Trahrhe's maxcut header against gen_maxcut.py

Trapezoidal codes size their tiles with `max_cut_volume()`. It has two implementations:

| form | header | function |
|---|---|---|
| `script` (default, used by the sweeps) | written by `gen_maxcut.py` for one `DIV0` and one problem size, so generated again for every configuration | closed form of an upper bound (barvinok) |
| `trahrhe` (`"maxcut": "trahrhe"` in Pesto) | written once by Pesto, for every `DIV0` and size | exact maximum, with a loop over the window positions |

`scripts/maxcut_eval.py` compares them with the best parameters that the sweeps found for
`polybench-pesto-tpz`, without a new sweep. It is separate from the article: its results go to
`results/maxcut/`. `scripts/article/plots.py maxcut` draws them
([figures](Experiments.md#figures)).

```bash
source sourceme
scripts/maxcut_eval.py gen               # <bench>.tpz-trahrhe.c, next to <bench>.tpz.c
scripts/maxcut_eval.py run --skip-done   # -b cholesky -z xl for one benchmark
scripts/maxcut_eval.py report            # -f csv or markdown
```

`gen` needs the `<bench>.tpz.c` of the sweep. It copies them and changes only the header and the
arguments of `max_cut_volume()`, after checking that Pesto still generates the same domain and
the same call. `run` needs `iscc` in the `PATH`, as the sweeps do, and the compiler of the
article runs.

## Columns

| column | |
|---|---|
| `script time`, `trahrhe time`, `ratio` | median kernel times of `--nrun` alternated runs (default 15), and trahrhe / script |
| `IQR %` | interquartile range of each form. A ratio closer to 1 than this is noise |
| `script maxcut ms (%)`, `trahrhe maxcut ms (%)` | time in `max_cut_volume()`, and its share of the kernel time, from an instrumented build |
| `script/exact` | smallest and largest ratio of the script's value to the exact one, over the bands |
| `bands below` | bands where the script is below the exact maximum: it should be an upper bound |
| `header gen (s)` | time of one `gen_maxcut.py` |
| `sweep gen (s)` | the same x configurations of the sweep: what the trahrhe form saves |

The outputs of both forms are compared too, with the tolerances of finetune.

## Limits

- The parameters are the best ones for the `script` form. The `trahrhe` form may have a better
  optimum elsewhere, for example a larger `DIV0`, which means fewer calls.
- The instrumentation times each call separately, while the compiler can merge the two calls
  of a band in the normal build. The kernel times are the reference.
- `gen_maxcut.py` needs `sympy`. Without it, it does not fail but its fallback writes wrong
  coefficients for some bands (nussinov, seidel-2d). The report then says
  `gen_maxcut.py without sympy`.
