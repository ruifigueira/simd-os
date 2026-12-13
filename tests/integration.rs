use std::fs;
use std::path::Path;

use simd_os::audit::audit_compiled;
use simd_os::compile_source;
use simd_os::runtime::{RunOptions, run_program};

fn compile_audit_run(src: &str) -> String {
    let prog = compile_source(src).expect("compilation should succeed");
    let report = audit_compiled(&prog).expect("audit should succeed");
    assert!(
        report.is_pure(),
        "expected 100% pure SIMD, found violations:\n{}",
        report.format_pretty()
    );
    let opts = RunOptions {
        width: 32,
        height: 16,
        no_ansi: true,
        duration_secs: 0.05,
        ..Default::default()
    };
    run_program(&prog, &opts).expect("execution should succeed")
}

fn parse_result_f32(stdout: &str) -> [f32; 4] {
    let line = stdout
        .lines()
        .find(|l| l.starts_with("result = "))
        .expect("missing result line");
    let inner = line
        .trim_start_matches("result = [")
        .trim_end_matches(']');
    let vals: Vec<f32> = inner
        .split(',')
        .map(|s| s.trim().parse::<f32>().unwrap())
        .collect();
    [vals[0], vals[1], vals[2], vals[3]]
}

fn parse_result_i32(stdout: &str) -> [i32; 4] {
    let line = stdout
        .lines()
        .find(|l| l.starts_with("result = "))
        .expect("missing result line");
    let inner = line
        .trim_start_matches("result = [")
        .trim_end_matches(']');
    let vals: Vec<i32> = inner
        .split(',')
        .map(|s| s.trim().parse::<i32>().unwrap())
        .collect();
    [vals[0], vals[1], vals[2], vals[3]]
}

#[test]
fn test_arithmetic_and_swizzles() {
    let out = compile_audit_run(
        r#"
        fn main() -> f32x4 {
            let a = [1.0, 2.0, 3.0, 4.0];
            let b = a.wzyx;
            let c = a.xyxy + b.zzww;
            // a.xyxy = [1, 2, 1, 2], b = [4, 3, 2, 1], b.zzww = [2, 2, 1, 1] -> [3, 4, 2, 3]
            c
        }
        "#,
    );
    assert_eq!(parse_result_f32(&out), [3.0, 4.0, 2.0, 3.0]);
}

#[test]
fn test_shuffle_two_vectors_and_rotations() {
    let out = compile_audit_run(
        r#"
        fn main() -> i32x4 {
            let a = [10, 20, 30, 40];
            let b = [100, 200, 300, 400];
            let s = shuffle(a, b, 0, 5, 2, 7); // [10, 200, 30, 400]
            rotl_lanes(s)                      // [200, 30, 400, 10]
        }
        "#,
    );
    assert_eq!(parse_result_i32(&out), [200, 30, 400, 10]);
}

#[test]
fn test_nested_predicated_if_else() {
    let out = compile_audit_run(
        r#"
        fn main() -> i32x4 {
            let x = [-5, 0, 3, 12];
            let mut out = 0;
            if (x > 0) {
                if (x > 5) {
                    out = x * 10;
                } else {
                    out = x + 100;
                }
            } else {
                if (x == 0) {
                    out = 999;
                } else {
                    out = -x;
                }
            }
            out
        }
        "#,
    );
    assert_eq!(parse_result_i32(&out), [5, 999, 103, 120]);
}

#[test]
fn test_divergent_while_collatz() {
    let out = compile_audit_run(
        r#"
        fn main() -> i32x4 {
            let mut n = [3, 7, 15, 27];
            let mut steps = 0;
            while (n != 1) {
                if ((n & 1) == 0) {
                    n = n >> 1;
                } else {
                    n = n * 3 + 1;
                }
                steps += 1;
            }
            steps
        }
        "#,
    );
    assert_eq!(parse_result_i32(&out), [7, 16, 17, 111]);
}

#[test]
fn test_early_per_lane_return_in_helper() {
    let out = compile_audit_run(
        r#"
        fn safe_sqrt(x: f32x4) -> f32x4 {
            if (x < 0.0) {
                return -1.0;
            }
            return sqrt(x);
        }
        fn main() -> f32x4 {
            safe_sqrt([-9.0, 0.0, 16.0, 25.0])
        }
        "#,
    );
    assert_eq!(parse_result_f32(&out), [-1.0, 0.0, 4.0, 5.0]);
}

#[test]
fn test_pure_simd_transcendentals() {
    let out = compile_audit_run(
        r#"
        fn main() -> f32x4 {
            let s = sin([0.0, 1.5707964, 3.1415927, -1.5707964]);
            let e = exp2([0.0, 1.0, 3.0, 4.0]); // [1, 2, 8, 16]
            let l = log2(e);                    // [0, 1, 3, 4]
            s + l
        }
        "#,
    );
    let r = parse_result_f32(&out);
    let expected = [0.0f32, 2.0, 3.0, 3.0];
    for i in 0..4 {
        assert!(
            (r[i] - expected[i]).abs() < 1e-3,
            "lane {} mismatch: got {}, expected {}",
            i,
            r[i],
            expected[i]
        );
    }
}

#[test]
fn test_repeat_unroll_and_fma() {
    let out = compile_audit_run(
        r#"
        fn main() -> f32x4 {
            let mut acc = [1.0, 2.0, 3.0, 4.0];
            repeat 4 {
                acc = fma(acc, 2.0, 1.0);
            }
            // f(x) = 2x + 1 applied 4 times: 16x + 15 -> [31, 47, 63, 79]
            acc
        }
        "#,
    );
    assert_eq!(parse_result_f32(&out), [31.0, 47.0, 63.0, 79.0]);
}

#[test]
fn test_heavy_register_pressure_spilling() {
    // Force >25 simultaneously live vector variables to stress [x1, #off] spill slots!
    let out = compile_audit_run(
        r#"
        fn main() -> i32x4 {
            let v0 = lanes() + 1;
            let v1 = v0 + 1;  let v2 = v1 + 1;  let v3 = v2 + 1;  let v4 = v3 + 1;
            let v5 = v4 + 1;  let v6 = v5 + 1;  let v7 = v6 + 1;  let v8 = v7 + 1;
            let v9 = v8 + 1;  let v10 = v9 + 1; let v11 = v10 + 1; let v12 = v11 + 1;
            let v13 = v12 + 1; let v14 = v13 + 1; let v15 = v14 + 1; let v16 = v15 + 1;
            let v17 = v16 + 1; let v18 = v17 + 1; let v19 = v18 + 1; let v20 = v19 + 1;
            let v21 = v20 + 1; let v22 = v21 + 1; let v23 = v22 + 1; let v24 = v23 + 1;
            let v25 = v24 + 1;
            // Sum all 26 live vectors: for lane k, sum_{j=1}^{26} (k + j) = 26*k + 351
            v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 + v8 + v9
            + v10 + v11 + v12 + v13 + v14 + v15 + v16 + v17 + v18 + v19
            + v20 + v21 + v22 + v23 + v24 + v25
        }
        "#,
    );
    assert_eq!(parse_result_i32(&out), [351, 377, 403, 429]);
}

#[test]
fn test_bit_ops_and_reductions() {
    let out = compile_audit_run(
        r#"
        fn main() -> i32x4 {
            let v = [0x0f, 0xff, 0x101, 0x7fff];
            let pc = popcount(v); // [4, 8, 2, 15]
            let s = sum(pc);      // [29, 29, 29, 29]
            let mn = min_lane(pc);// [2, 2, 2, 2]
            let mx = max_lane(pc);// [15, 15, 15, 15]
            [s.x, mn.x, mx.x, pc.y]
        }
        "#,
    );
    assert_eq!(parse_result_i32(&out), [29, 2, 15, 8]);
}

#[test]
fn test_per_lane_break_and_continue_zero_branches() {
    let out = compile_audit_run(
        r#"
        fn main() -> i32x4 {
            let limits = [3, 6, 9, 12];
            let mut i = 0;
            let mut acc = 0;
            while (i < 20) {
                i += 1;
                // Skip multiples of 3 using per-lane continue (pure bsl.16b!)
                if (i - (i / 3) * 3 == 0) {
                    continue;
                }
                // Stop each lane when i > its personal limit using per-lane break!
                if (i > limits) {
                    break;
                }
                acc += i;
            }
            // Lane 0 (<=3, no mult of 3): 1 + 2 = 3
            // Lane 1 (<=6): 1 + 2 + 4 + 5 = 12
            // Lane 2 (<=9): 1 + 2 + 4 + 5 + 7 + 8 = 27
            // Lane 3 (<=12): 1 + 2 + 4 + 5 + 7 + 8 + 10 + 11 = 48
            acc
        }
        "#,
    );
    assert_eq!(parse_result_i32(&out), [3, 12, 27, 48]);
}

#[test]
fn test_nested_while_loops_zero_branches() {
    let out = compile_audit_run(
        r#"
        fn main() -> i32x4 {
            let rows = [1, 2, 3, 4];
            let mut r = 1;
            let mut total = 0;
            while (r <= rows) {
                let mut c = 1;
                while (c <= r) {
                    total += c;
                    c += 1;
                }
                r += 1;
            }
            // Tetrahedral numbers: sum_{r=1..n} sum_{c=1..r} c = n(n+1)(n+2)/6 -> [1, 4, 10, 20]
            total
        }
        "#,
    );
    assert_eq!(parse_result_i32(&out), [1, 4, 10, 20]);
}

#[test]
fn test_while_inside_if_and_emit_in_loop() {
    let out = compile_audit_run(
        r#"
        fn main() -> i32x4 {
            let x = [1, 4, 2, 5];
            let mut res = 0;
            if (x > 2) {
                let mut k = x;
                while (k > 0) {
                    res += k;
                    k -= 1;
                }
            } else {
                res = x * 100;
            }
            // lane 0: 1*100=100; lane 1: 4+3+2+1=10; lane 2: 2*100=200; lane 3: 5+4+3+2+1=15
            res
        }
        "#,
    );
    assert_eq!(parse_result_i32(&out), [100, 10, 200, 15]);
}

#[test]
fn test_all_examples_compile_audit_and_run() {
    let examples = [
        "examples/hello.sos",
        "examples/collatz.sos",
        "examples/primes.sos",
        "examples/mandelbrot.sos",
        "examples/plasma.sos",
        "examples/raymarch.sos",
        "examples/synth.sos",
    ];
    for path in examples {
        let src = fs::read_to_string(Path::new(path))
            .unwrap_or_else(|e| panic!("failed to read {}: {}", path, e));
        let out = compile_audit_run(&src);
        assert!(
            !out.trim().is_empty(),
            "example {} produced empty output",
            path
        );
    }
}

#[test]
fn test_type_errors_are_rejected() {
    let bad = r#"
        fn main() -> f32x4 {
            let a: f32x4 = 1;
            a
        }
    "#;
    assert!(compile_source(bad).is_err());

    let bad_recursion = r#"
        fn rec(x: f32x4) -> f32x4 { rec(x) }
        fn main() -> f32x4 { rec(1.0) }
    "#;
    assert!(compile_source(bad_recursion).is_err());
}
