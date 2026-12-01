# Generating the PolyBench Pesto sources

[scripts/polybench/gen_pesto.sh](../scripts/polybench/gen_pesto.sh) runs Pesto on
PolyBench sources:

```
scripts/polybench/gen_pesto.sh CONFIG [SUFFIX] [SOURCE]
```

It writes `<bench>.<suffix>.c` (default suffix: `pesto`) and its
`<bench>.<suffix>.trahrhe.*.h` headers next to the source. Without `SOURCE` it
processes every benchmark of `PB_KERNELS` and `PB_STENCILS_NO_ADI`
([benchmarks.sh](../scripts/polybench/benchmarks.sh)) with the same config, and
stops at the first one that fails. Remove the outputs with
`scripts/polybench/clean_pesto.sh [suffix]`.

- [Setup](#setup)
- [Algebraic tiling](#algebraic-tiling-benchpestoc)
- [Stencils, trapezoidal tiling](#stencils-trapezoidal-tiling-benchtpzc)
- [Other trapezoidal-tiled programs](#other-trapezoidal-tiled-programs-benchpestoc)
- [Hybrid tiling](#hybrid-tiling-benchhybridc)
- [Other variants](#other-variants)

## Setup

Run everything from the repository root, after `scripts/fetch_deps.sh` and
`source sourceme` (which set `PESTO_BIN` and `POLYBENCH_DIR`). The commands below
use this helper:

```bash
PB=configuration_files/polybench
gen() { scripts/polybench/gen_pesto.sh "$PB/$1" "$2" "$POLYBENCH_DIR/$3"; }
```

## Algebraic tiling (`<bench>.pesto.c`)

These are the sources finetuned by `run_pesto.sh`.

```bash
# Kernels with the default config
for b in datamining/correlation datamining/covariance \
         linear-algebra/blas/{gemm,gemver,gesummv,syr2k,syrk,trmm} \
         linear-algebra/kernels/{2mm,3mm,atax,bicg,mvt} \
         linear-algebra/solvers/gramschmidt; do
    gen default-atiling.json pesto "$b/$(basename "$b").c"
done

# doitgen: volume check disabled
gen doitgen-atiling.json pesto linear-algebra/kernels/doitgen/doitgen.c
```

## Stencils, trapezoidal tiling (`<bench>.tpz.c`)

These are the sources finetuned by `run_pesto_tpz.sh`.

```bash
for b in fdtd-2d heat-3d jacobi-1d jacobi-2d; do
    gen default-tpz.json tpz "stencils/$b/$b.c"
done
gen seidel-2d-tpz.json tpz stencils/seidel-2d/seidel-2d.c   # minimum-volume tiles
```

`run_pesto_tpz.sh` also lists `adi`, but no config generates `adi.tpz.c`. It
only runs if you generated that file by hand.

## Other trapezoidal-tiled programs (`<bench>.pesto.c`)

lu and cholesky are finetuned by `run_pesto.sh`. symm, trisolv and nussinov are
not in the benchmark lists.

```bash
gen lu.json       pesto linear-algebra/solvers/lu/lu.c
gen cholesky.json pesto linear-algebra/solvers/cholesky/cholesky.c
gen symm.json     pesto linear-algebra/blas/symm/symm.c
gen trisolv.json  pesto linear-algebra/solvers/trisolv/trisolv.c   # + skew
gen nussinov.json pesto medley/nussinov/nussinov.c                 # + skew
```

## Hybrid tiling (`<bench>.hybrid.c`)

Hybrid tiling combines algebraic and rectangular tiling.

```bash
for b in datamining/correlation datamining/covariance \
         linear-algebra/blas/{gemm,gemver,gesummv,syr2k,syrk,trmm} \
         linear-algebra/kernels/{2mm,3mm,atax,bicg,mvt} \
         linear-algebra/solvers/gramschmidt; do
    gen default-hybrid.json hybrid "$b/$(basename "$b").c"
done
gen lu-hybrid.json hybrid linear-algebra/solvers/lu/lu.c
```

There is no hybrid config for doitgen (`default-hybrid.json` keeps the volume
check on) or for cholesky.

## Other variants

```bash
# lu with algebraic tiling and the identity schedule, instead of lu.json
gen lu-atiling.json pesto linear-algebra/solvers/lu/lu.c
# any kernel with the identity schedule
gen default-atiling-identity.json pesto linear-algebra/blas/gemm/gemm.c
```
