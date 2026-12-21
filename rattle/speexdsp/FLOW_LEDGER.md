# Rattle DSP Flow Ledger — `speexdsp`

- **Upstream:** `xiph/speexdsp` (commit `7a15878`), BSD-3-Clause
- **Target hardware:** `x86_64-linux`
- **Locked numerical contract:** **Regime B** (`0 ULP` Rattle vs pure-Rust; frozen `f32` resampler and `i16` MDF AEC + preprocessor baselines).

## Stage 1 — Oracle Freeze
- **Status:** `done` (lead coordinator)
- **Build:** `gcc -O2 -fno-fast-math -DFLOATING_POINT -DUSE_KISS_FFT -DEXPORT= ... resample.c mdf.c preprocess.c filterbank.c fftwrap.c kiss_fft.c kiss_fftr.c -lm`
- **Fixtures:** 3 inputs + 5 goldens under `dsp_flow/speexdsp/oracle/` (`manifest.json`, `sha256sums.txt`), verified deterministic across 2 runs, `0` NaN/Inf.

## Stage 2 — GEDK Pure-Rust Port
- **Status:** `done` (delegated to [stage2-gedk: speexdsp](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A5a2cda2d-7b8e-4bad-af17-002b7a1ca1ce))
- **Parity:** `5/5` tests passed; **`0 ULP`** across all 3 resampler fixtures + **`0 LSB` (`16,000/16,000` exact)** on `mdf_aec_16k` and `preprocess_16k`, `0` NaN/Inf.
- **Snapshot:** `gedk_app/orig_snapshot/dsp.rs` (`cmp -s` verified).
- **Pinned baseline (`taskset -c 0`, 35 rounds):** `resamp_48k_44k1_q5 = 660.39 us`, `resamp_16k_48k_q4 = 178.99 us`, `mdf_aec_16k = 1813.80 us`, `preprocess_16k = 1015.40 us`, `end_to_end = 3691.28 us`.

## Stage 3 — Proved Rattle Baseline
- **Status:** `done` (delegated to [rattle-dsp-flow: speexdsp (Stages 3-6)](t3-thread://v2/1b5c15e2-c8bc-4fd4-a262-ad855a7ed409/thread:delegated-task:command%3Amcp%3A96770c81-b5c7-41b6-8bb0-f05d99b43fa3%3Adelegate-task%3A4c5991fa-8528-4b96-91e7-d758be32dec4))
- **Crates (`3` total, `#![total]`, `proved = True`, `0` axioms / `0` unproved):**
  - `//speexdsp/base:speexdsp_base`: 17 scalar baseline functions + 8 mechanized `ℚ` algebraic theorems (`SpeexDspTheorems.antt`).
  - `//speexdsp:speexdsp_bridge` + `libspeexdsp_rattle.so` (`o3 = True, whole_program = True`, `-fuse-ld=bfd`, 28 `extern "C"` exports).
- **Parity:** `5/5` tests pass across `SPEEXDSP_RATTLE=rust|base|opt|all` (`0 ULP` across all 3 resampler fixtures; `0 LSB` / `16,000/16,000` exact on `mdf_aec_16k` and `preprocess_16k`).

## Stage 4 — Proved Rattle Optimization
- **Status:** `done`
- **Crate:** `//speexdsp/opt:speexdsp_opt` — AVX2 `f32x8`/`f32x4`/`f64x4` resampler, register-blocked 8-complex-bin `spectral_mul_accum_opt`, fused `weighted_spectral_mul_conj_accum_all_opt`, SoA KissFFT (`n=320`) `spx_fftr_n320_{forward,inverse}_opt`, `f64x4::sqrt()` `preprocess_gain_pass_opt`, plus 7 lane-exact IEEE-754 SIMD proofs.
- **Planted bugs (2/2 rejected & cleanly restored):** `speexdsp_base::resampler_basic_direct_single_base` off-by-one loop bound (`exit 1`); `speexdsp_opt::cmul_accum_f32x8` sign flip (`exit 1`).
- **`objdump -d` audit:** `2,148` `%ymm`, `13,048` `%xmm`, `0` `ud2` in all 28 hot kernels (only the 2 standard runtime stubs `_overflow` / `_panic`).

## Stage 5 — Backport & 3-Way Benchmark
- **Status:** `done`
- **Bucket A backported (`gedk_app/src/dsp.rs`, `orig_snapshot/dsp.rs` untouched):** 4-output ILP resampler loops with strength-reduced `sinc_table` indexing, non-recursive SoA KissFFT (`n=320`) with precomputed `perm` and SoA twiddles, 8-complex-bin register-blocked `spectral_mul_accum_slice`, and fused weight gradient update.
- **Bucket B (Rattle-only gap):** Proof-discharged bounds-check elision (`0 ud2`), explicit `core::simd` (`f32x8`/`f32x4`/`f64x4::sqrt()`), and `rattle_join(o3=True, whole_program=True)`.
- **Pinned 3-way benchmark (`taskset -c 0`, 15 seeded-shuffled rounds, `bench/{run.json,timings.csv}`):**
  - `resamp_48k_44k1_q5`: `722.28 -> 203.18 -> 276.56 us` (**`3.55x`** Rattle, **`2.61x`** backport, `85.9%` cap)
  - `resamp_16k_48k_q4`: `192.63 -> 60.79 -> 91.93 us` (**`3.17x`** Rattle, **`2.10x`** backport, `76.4%` cap)
  - `mdf_aec_16k`: `1843.41 -> 1233.15 -> 1296.63 us` (`1.49x` Rattle, `1.42x` backport, `89.6%` cap)
  - `preprocess_16k`: `1024.73 -> 745.15 -> 890.84 us` (`1.38x` Rattle, `1.15x` backport, `47.9%` cap)
  - `end_to_end`: `3774.30 -> 2267.15 -> 2582.18 us` (**`1.66x`** Rattle, **`1.46x`** backport, `79.1%` cap)

## Stage 6 — Final Check
- **Status:** `done` — `./dsp_flow/speexdsp/check` exited `0`, `0` axioms, zero-Rattle default build green, `/home/offlineartisan/.t3/projects/gedk/` untouched.
