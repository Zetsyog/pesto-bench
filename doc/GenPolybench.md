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

- [Generating the PolyBench Pesto sources](#generating-the-polybench-pesto-sources)
  - [Setup](#setup)
  - [Algebraic tiling (`<bench>.pesto.c`)](#algebraic-tiling-benchpestoc)
  - [Hybrid tiling (`<bench>.hybrid.c`)](#hybrid-tiling-benchhybridc)
  - [Algebraic tiling with a rectangular innermost loop (`<bench>.ldr.c`)](#algebraic-tiling-with-a-rectangular-innermost-loop-benchldrc)
  - [Rectangular tiling (`<bench>.rect.c`)](#rectangular-tiling-benchrectc)
  - [Trapezoidal tiling (`<bench>.tpz.c`)](#trapezoidal-tiling-benchtpzc)

## Setup

Run everything from the repository root, after `scripts/fetch_deps.sh` and
`source sourceme` (which set `PESTO_BIN` and `POLYBENCH_DIR`). The commands below
use this helper:

```bash
PB=configuration_files/polybench
gen() { scripts/polybench/gen_pesto.sh "$PB/$1" "$2" "$POLYBENCH_DIR/$3"; }
```

## Algebraic tiling (`<bench>.pesto.c`)

These are the sources finetuned by the `polybench-pesto-atiling` experiment
([experiments/article.toml](../experiments/article.toml)). `vectorization_study.sh`
also reads them.

```bash
for b in datamining/correlation datamining/covariance \
         linear-algebra/blas/{gemm,gemver,gesummv,syr2k,syrk,trmm} \
         linear-algebra/kernels/{2mm,3mm,atax,bicg,doitgen,mvt} \
         linear-algebra/solvers/gramschmidt \
         medley/{deriche,nussinov}; do
    gen default-atiling.json pesto "$b/$(basename "$b").c"
done
```

## Hybrid tiling (`<bench>.hybrid.c`)

Hybrid tiling combines algebraic and rectangular tiling. These are the sources
finetuned by the `polybench-pesto-hybrid` experiment
([experiments/article.toml](../experiments/article.toml)).

```bash
for b in datamining/correlation datamining/covariance \
         linear-algebra/blas/{gemm,gemver,gesummv,syr2k,syrk,trmm} \
         linear-algebra/kernels/{2mm,3mm,atax,bicg,doitgen,mvt} \
         linear-algebra/solvers/gramschmidt \
         medley/{deriche,nussinov}; do
    gen default-hybrid.json hybrid "$b/$(basename "$b").c"
done
```

## Algebraic tiling with a rectangular innermost loop (`<bench>.ldr.c`)

Pesto's `last-dim-rect` tiling type: algebraic tiling, except the innermost loop of
each nest, which gets rectangular tiles. Where that loop is tiled by a parallel loop,
Pesto warns and keeps algebraic tiling. This happens in some nests of several
benchmarks, and in all of `doitgen`, which is therefore not generated. These are the
sources finetuned by the `polybench-pesto-last-dim-rect` experiment.

```bash
for b in datamining/correlation datamining/covariance \
         linear-algebra/blas/{gemm,gemver,gesummv,syr2k,syrk,trmm} \
         linear-algebra/kernels/{2mm,3mm,atax,bicg,mvt} \
         linear-algebra/solvers/gramschmidt \
         medley/deriche; do
    gen default-last-dim-rect.json ldr "$b/$(basename "$b").c"
done
```

## Rectangular tiling (`<bench>.rect.c`)

Parametric rectangular tiles at every level: every `DIVk` is a tile size, as in Pluto, not a
number of tiles. There is no Trahrhe header. These are the sources of the
`polybench-pesto-rect` experiment, the baseline that has the tiling of Pluto and the code
generator of Pesto.

```bash
for b in datamining/correlation datamining/covariance \
         linear-algebra/blas/{gemm,gemver,gesummv,syr2k,syrk,trmm} \
         linear-algebra/kernels/{2mm,3mm,atax,bicg,doitgen,mvt} \
         linear-algebra/solvers/gramschmidt \
         medley/deriche; do
    gen default-rect.json rect "$b/$(basename "$b").c"
done
```

## Trapezoidal tiling (`<bench>.tpz.c`)

These are the sources finetuned by the `polybench-pesto-tpz` experiment.

```bash
# Stencils
for b in fdtd-2d heat-3d jacobi-1d jacobi-2d; do
    gen default-tpz.json tpz "stencils/$b/$b.c"
done
gen seidel-2d-tpz.json tpz stencils/seidel-2d/seidel-2d.c   # minimum-volume tiles

# Other kernels
gen lu.json       tpz linear-algebra/solvers/lu/lu.c
gen cholesky.json tpz linear-algebra/solvers/cholesky/cholesky.c
gen symm.json     tpz linear-algebra/blas/symm/symm.c
gen trisolv.json  tpz linear-algebra/solvers/trisolv/trisolv.c   # + skew
gen nussinov.json tpz medley/nussinov/nussinov.c                 # + skew
```

`adi` is not benchmarked: Pesto does not transform it correctly yet.
PolyBench `nussinov` is not benchmarked either for now; the commands above
still generate its sources.
