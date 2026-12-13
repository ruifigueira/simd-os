# simd-os — SIMD On Steroids

**simd-os** (`.sos`) is a statically typed, natively compiled programming language where **every value is a 128-bit 4-lane vector** and **every compiled function runs exclusively on ARM64 Advanced SIMD (NEON) instructions** — zero branches (`b`/`b.cc`/`cbz`), zero `ldr`/`str` (not even `ldr q`!), zero `.data_region` constant pools, zero scalar GP/FP instructions, and zero `libm` calls.

Every compilation is checked by a built-in `objdump` binary auditor (`simdos audit`) that disassembles the native Mach-O object file and verifies **0 branches, 0 `ldr`/`str`, and 0 scalar GP/FP instructions**.

## How It Achieves 100% Pure Advanced SIMD

1. **Vector-Only Types**: `f32x4` (`vec4`/`f4`), `i32x4` (`ivec4`/`i4`), and `mask4` (`b4`/`mask`). Scalars like `3.14` or `42` automatically splat across all 4 lanes.
2. **Zero `ldr` / Zero `.data_region` Constant Materialization**: Every 128-bit float/int/mask constant is materialized directly inside NEON registers via `movi.4s`, `mvni.4s`, `fmov.4s`, `orr.4s #imm, lsl #s`, and `ins.s` — zero memory loads!
3. **Branchless Predicated `if / else`**: Compiles to lane-masked execution using NEON `bsl.16b` (Bitwise Select). Even nested `if / else` and per-lane early `return` execute branchlessly in parallel across all 4 lanes.
4. **100% SIMD-PC Loop Control (`while`, `break`, `continue`)**: Zero branch instructions (`b`, `b.eq`, `cbz`, `fcmp`) exist anywhere in the compiled kernel. Programs with `while` loops compile into a **branchless SIMD-PC State Machine**: persistent state stays live in `v0..v15` across ticks (overflowing only via pure NEON `ld1.4s`/`st1.4s` on `x1..x15` — never `ldr`/`str`), with `cmeq.4s`, `umaxv.4s`, `dup.4s`, and `bsl.16b` driving all control flow.
5. **Pure-SIMD Transcendental Math & Swizzles**: `sin`, `cos`, `tan`, `exp2`, `exp`, `log2`, `log`, `pow`, `sqrt`, `rsqrt`, `rcp`, `smoothstep`, `dot`, `cross`, `normalize`, `popcount`, `clz`, GLSL swizzles (`.wzyx`, `.xyxy`, `.x`), and 2-vector `shuffle` all lower strictly to NEON vector instructions.

## Build & Run

Requires macOS on Apple Silicon (`arm64`), `cargo`, and Apple `clang`/`objdump`.

```sh
cargo build --release
```

### Run & Audit Examples

```sh
# Basic vector ops, swizzles, predicated if/else, pure-SIMD sin()
./target/release/simdos run examples/hello.sos --audit

# 4 divergent Collatz trajectories [3, 7, 15, 27] in lockstep SIMD!
./target/release/simdos run examples/collatz.sos --audit

# 4-wide parallel trial-division primality + hardware popcount & clz
./target/release/simdos run examples/primes.sos --audit

# 4-pixels-at-once Mandelbrot fractal (renders 24-bit TrueColor in terminal!)
./target/release/simdos run examples/mandelbrot.sos --palette turbo --audit

# 4-pixels-at-once RGB plasma shader (~110 MPix/s)
./target/release/simdos run examples/plasma.sos --audit

# 3D Raymarched SDF scene with soft shadows & Phong shading (1,118 pure NEON ops!)
./target/release/simdos run examples/raymarch.sos --width 100 --height 56 --audit

# Pure-SIMD 4-samples-at-once FM synth chord (~1,700x realtime -> WAV)
./target/release/simdos run examples/synth.sos --wav chord.wav --duration 2.5 --audit
```

### Inspect Generated Assembly & Binary Audit

```sh
./target/release/simdos asm examples/collatz.sos
./target/release/simdos audit examples/collatz.sos --disasm
./target/release/simdos build examples/mandelbrot.sos -o mandelbrot
```

## Example: Divergent Collatz in Lockstep SIMD

```rust
fn main() -> i32x4 {
    let mut n = [3, 7, 15, 27];
    let mut steps = 0;
    let mut peak = n;

    while (n != 1) {
        if ((n & 1) == 0) {
            n = n >> 1;
        } else {
            n = n * 3 + 1;
        }
        peak = max(peak, n);
        steps += 1;
    }

    emit(peak); // [16, 52, 160, 9232]
    steps       // [7, 16, 17, 111]
}
```

Auditing `examples/collatz.sos`:

```text
┌────────────────────────────────────────────────────────────────┐
│             SIMD-OS PURE-NEON BINARY AUDIT REPORT              │
├────────────────────────────────────────────────────────────────┤
│  Symbol:                   _simdos_main                        │
│  Control mode:             SIMD-PC State Machine               │
│  Total instructions:       152                                 │
│  NEON vector compute:        130 ( 85.5%)                      │
│  NEON vector control:         21 ( 13.8%)  (bsl/cmp/umaxv)     │
│  NEON ld1/st1 memory:          0 (  0.0%)                      │
│  ABI epilogue (ret):           1 (  0.7%)                      │
│  Branch violations:            0 (  0.0%)                      │
│  ldr / str violations:         0 (  0.0%)                      │
│  Scalar GP/FP violations:      0 (  0.0%)                      │
├────────────────────────────────────────────────────────────────┤
│  Verdict: 100% PURE NEON (0 branches, 0 ldr/str, 0 scalar)     │
└────────────────────────────────────────────────────────────────┘
```

## Entry Point Kinds

| Entry Point | Purpose |
|-------------|---------|
| `fn main() -> f32x4 \| i32x4 \| mask4` | Runs once, prints `emit(...)` stream and final vector |
| `kernel field(x, y, w, h) -> f32x4` | 4 pixels/call intensity field -> TrueColor ANSI / `--ppm` |
| `kernel rgb4(x, y, w, h) -> f32x4` | 4 pixels/call full RGB (`emit(r); emit(g); b`) -> ANSI / `--ppm` |
| `kernel shader(uv, res) -> f32x4` | 4D vector shader (`[r, g, b, a]`) -> ANSI / `--ppm` |
| `kernel audio(t, sr) -> f32x4` | 4 samples/call audio synth -> ASCII waveform / `--wav` |

## Run Tests

```sh
cargo test
```
