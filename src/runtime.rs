use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::CompiledProgram;
use crate::ast::EntryKind;
use crate::types::Ty;

static RUN_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct RunOptions {
    pub width: u32,
    pub height: u32,
    pub palette: String,
    pub ppm_out: Option<PathBuf>,
    pub wav_out: Option<PathBuf>,
    pub duration_secs: f32,
    pub no_ansi: bool,
    pub bench_iters: u32,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            width: 80,
            height: 44,
            palette: "turbo".to_string(),
            ppm_out: None,
            wav_out: None,
            duration_secs: 2.0,
            no_ansi: false,
            bench_iters: 1,
        }
    }
}

pub fn build_native_binary(prog: &CompiledProgram, output_bin: &Path) -> Result<(), String> {
    let id = RUN_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("simdos-build-{}-{}", pid, id));
    fs::create_dir_all(&dir).map_err(|e| format!("failed to create temp dir: {}", e))?;

    let asm_path = dir.join("kernel.s");
    let driver_path = dir.join("driver.c");
    fs::write(&asm_path, &prog.asm).map_err(|e| format!("failed to write asm: {}", e))?;
    let c_src = generate_driver_c(prog);
    fs::write(&driver_path, &c_src).map_err(|e| format!("failed to write C driver: {}", e))?;

    let cc = Command::new("clang")
        .args(["-O2", "-arch", "arm64"])
        .arg(&driver_path)
        .arg(&asm_path)
        .arg("-o")
        .arg(output_bin)
        .output()
        .map_err(|e| format!("failed to invoke clang: {}", e))?;

    let _ = fs::remove_dir_all(&dir);
    if !cc.status.success() {
        return Err(format!(
            "clang build failed:\n{}",
            String::from_utf8_lossy(&cc.stderr)
        ));
    }
    Ok(())
}

pub fn run_program(prog: &CompiledProgram, opts: &RunOptions) -> Result<String, String> {
    let id = RUN_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let bin_path = std::env::temp_dir().join(format!("simdos-run-{}-{}", pid, id));
    build_native_binary(prog, &bin_path)?;

    let mut cmd = Command::new(&bin_path);
    cmd.arg("--width").arg(opts.width.to_string());
    cmd.arg("--height").arg(opts.height.to_string());
    cmd.arg("--palette").arg(&opts.palette);
    cmd.arg("--duration").arg(format!("{}", opts.duration_secs));
    cmd.arg("--bench").arg(opts.bench_iters.to_string());
    if opts.no_ansi {
        cmd.arg("--no-ansi");
    }
    if let Some(ref ppm) = opts.ppm_out {
        cmd.arg("--ppm").arg(ppm);
    }
    if let Some(ref wav) = opts.wav_out {
        cmd.arg("--wav").arg(wav);
    }

    let out = cmd
        .output()
        .map_err(|e| format!("failed to execute compiled binary: {}", e))?;
    let _ = fs::remove_file(&bin_path);

    if !out.status.success() {
        return Err(format!(
            "runtime error (exit {:?}):\n{}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

fn ty_code(ty: Ty) -> u32 {
    match ty {
        Ty::F32x4 => 0,
        Ty::I32x4 => 1,
        Ty::Mask4 => 2,
    }
}

fn generate_simd_pc_emit_collector(prog: &CompiledProgram) -> String {
    if prog.simd_pc_emits.is_empty() {
        return String::new();
    }
    let mut s = String::new();
    for site in &prog.simd_pc_emits {
        s.push_str(&format!(
            "if (g_state[{flag} * 4] != 0 && emit_count < 65536) {{ \
                memcpy(&g_emit_buf[emit_count * 4], &g_state[{val} * 4], 16); \
                g_emit_ty[emit_count] = {ty}; \
                emit_count++; \
            }}\n",
            flag = site.flag_slot,
            val = site.val_slot,
            ty = ty_code(site.ty)
        ));
    }
    s
}

/// Emits host inline-asm setup of `x1..x(mem_slots)` pointing to `&base[(base_slot + k) * 4]`.
fn gen_ptr_setup_asm(base_slot: usize, mem_slots: usize) -> String {
    let mut s = String::new();
    for k in 0..mem_slots {
        let off = (base_slot + k) * 16;
        s.push_str(&format!("        \"add x{}, %[base], #{}\\n\"\n", 1 + k, off));
    }
    s
}

/// Emits host inline-asm loading/storing `q0..q(R-1)` from `[%[base], #k*16]`.
fn gen_reg_state_load_asm(reg_slots: usize) -> String {
    let mut s = String::new();
    for k in 0..reg_slots {
        s.push_str(&format!("        \"ldr q{}, [%[base], #{}]\\n\"\n", k, k * 16));
    }
    s
}

fn gen_reg_state_store_asm(reg_slots: usize) -> String {
    let mut s = String::new();
    for k in 0..reg_slots {
        s.push_str(&format!("        \"str q{}, [%[base], #{}]\\n\"\n", k, k * 16));
    }
    s
}

/// Generates a host C helper `simdos_run_pc_fast()` that keeps `v0..v(R-1)` resident in NEON
/// registers across ALL ticks (used when there are no per-tick emits) or `simdos_run_pc_tick()`
/// (used when emits must be collected after each tick).
fn gen_simd_pc_trampoline(prog: &CompiledProgram) -> String {
    let sym = &prog.entry_symbol;
    let r = prog.reg_state_slots;
    let m = prog.mem_slots_used;
    let ptr_setup = gen_ptr_setup_asm(r, m);
    let load_regs = gen_reg_state_load_asm(r);
    let store_regs = gen_reg_state_store_asm(r);

    format!(
        r#"
static uint32_t g_state[64 * 4] __attribute__((aligned(16)));

static inline uint64_t simdos_run_pc_all(void) {{
    void *base_ptr = g_state;
    uint64_t ticks = 0;
    asm volatile(
{ptr_setup}{load_regs}        "mov %[ticks], #0\n"
        "1:\n"
        "bl {sym}\n"
        "add %[ticks], %[ticks], #1\n"
        "fmov w16, s0\n"
        "cmn w16, #1\n"
        "b.ne 1b\n"
{store_regs}        : [ticks] "=&r"(ticks)
        : [base] "r"(base_ptr)
        : "x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x30",
          "v0","v1","v2","v3","v4","v5","v6","v7",
          "v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27","v28","v29","v30","v31",
          "cc", "memory"
    );
    return ticks;
}}

static inline void simdos_run_pc_tick(void) {{
    void *base_ptr = g_state;
    asm volatile(
{ptr_setup}{load_regs}        "bl {sym}\n"
{store_regs}        :
        : [base] "r"(base_ptr)
        : "x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x30",
          "v0","v1","v2","v3","v4","v5","v6","v7",
          "v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27","v28","v29","v30","v31",
          "cc", "memory"
    );
}}
"#
    )
}

fn gen_direct_invoke(prog: &CompiledProgram, num_params: usize) -> String {
    let sym = &prog.entry_symbol;
    let m = prog.mem_slots_used;
    let ptr_setup = gen_ptr_setup_asm(0, m);

    let mut load_params = String::new();
    for i in 0..num_params {
        load_params.push_str(&format!("        \"ldr q{}, [%[pbuf], #{}]\\n\"\n", i, i * 16));
    }

    format!(
        r#"
static uint32_t g_spill[32 * 4] __attribute__((aligned(16)));

static inline size_t simdos_invoke_direct(const void *params_buf, void *emit_buf, void *ret_out) {{
    void *base_ptr = g_spill;
    void *emit_end = emit_buf;
    asm volatile(
        "mov x0, %[ebuf]\n"
{ptr_setup}{load_params}        "bl {sym}\n"
        "str q0, [%[rout]]\n"
        "mov %[eend], x0\n"
        : [eend] "=&r"(emit_end)
        : [base] "r"(base_ptr), [pbuf] "r"(params_buf), [ebuf] "r"(emit_buf), [rout] "r"(ret_out)
        : "x0","x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x30",
          "v0","v1","v2","v3","v4","v5","v6","v7",
          "v8","v9","v10","v11","v12","v13","v14","v15",
          "v16","v17","v18","v19","v20","v21","v22","v23",
          "v24","v25","v26","v27","v28","v29","v30","v31",
          "cc", "memory"
    );
    return ((uintptr_t)emit_end - (uintptr_t)emit_buf) / 16;
}}
"#
    )
}

fn generate_driver_c(prog: &CompiledProgram) -> String {
    let ret_ty = ty_code(prog.return_type);
    let emit_ty_list: String = if prog.emit_types.is_empty() {
        "0".to_string()
    } else {
        prog.emit_types
            .iter()
            .map(|t| ty_code(*t).to_string())
            .collect::<Vec<_>>()
            .join(", ")
    };
    let emit_ty_len = prog.emit_types.len();
    let uses_simd_pc = prog.uses_simd_pc;
    let has_pc_emits = !prog.simd_pc_emits.is_empty();
    let simd_pc_emit_code = generate_simd_pc_emit_collector(prog);

    let header = r#"#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void print_vec(const uint32_t w[4], int ty) {
    if (ty == 0) {
        float f[4];
        memcpy(f, w, 16);
        printf("[%.6g, %.6g, %.6g, %.6g]", f[0], f[1], f[2], f[3]);
    } else if (ty == 1) {
        int32_t s[4];
        memcpy(s, w, 16);
        printf("[%d, %d, %d, %d]", s[0], s[1], s[2], s[3]);
    } else {
        printf("[%s, %s, %s, %s]",
            w[0] ? "true" : "false",
            w[1] ? "true" : "false",
            w[2] ? "true" : "false",
            w[3] ? "true" : "false");
    }
}

static uint8_t clamp_u8(float x) {
    if (x < 0.0f) x = 0.0f;
    if (x > 1.0f) x = 1.0f;
    return (uint8_t)(x * 255.0f + 0.5f);
}

static void palette_rgb(const char *pal, float t, uint8_t out[3]) {
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    if (strcmp(pal, "gray") == 0) {
        uint8_t v = clamp_u8(t);
        out[0] = v; out[1] = v; out[2] = v;
        return;
    }
    if (strcmp(pal, "cyber") == 0) {
        float r = 0.5f + 0.5f * cosf(6.2831853f * (t * 0.9f + 0.00f));
        float g = 0.5f + 0.5f * cosf(6.2831853f * (t * 0.9f + 0.33f));
        float b = 0.5f + 0.5f * cosf(6.2831853f * (t * 0.9f + 0.67f));
        float fade = t <= 0.001f ? 0.0f : (0.15f + 0.85f * sqrtf(t));
        out[0] = clamp_u8(r * fade);
        out[1] = clamp_u8(g * fade);
        out[2] = clamp_u8(b * fade);
        return;
    }
    if (strcmp(pal, "inferno") == 0) {
        float r = fminf(1.0f, fmaxf(0.0f, 1.85f * t - 0.08f + 0.25f * sinf(t * 3.14159f)));
        float g = fminf(1.0f, fmaxf(0.0f, 1.55f * powf(t, 1.8f)));
        float b = fminf(1.0f, fmaxf(0.0f, 0.75f * sinf(t * 3.14159f * 1.15f) + 0.75f * powf(t, 4.0f)));
        out[0] = clamp_u8(r);
        out[1] = clamp_u8(g);
        out[2] = clamp_u8(b);
        return;
    }
    if (strcmp(pal, "plasma") == 0) {
        float r = fminf(1.0f, fmaxf(0.0f, 0.05f + 1.15f * powf(t, 0.7f)));
        float g = fminf(1.0f, fmaxf(0.0f, 1.1f * powf(t, 2.0f)));
        float b = fminf(1.0f, fmaxf(0.0f, 0.55f + 0.45f * sinf(3.14159f * (t + 0.15f)) - 0.7f * powf(t, 2.2f)));
        out[0] = clamp_u8(r);
        out[1] = clamp_u8(g);
        out[2] = clamp_u8(b);
        return;
    }
    if (t <= 0.0005f) {
        out[0] = 6; out[1] = 8; out[2] = 18;
        return;
    }
    float r = 0.1357f + t * (4.6154f + t * (-42.6603f + t * (132.1311f + t * (-152.9424f + t * 59.2864f))));
    float g = 0.0914f + t * (2.2642f + t * (1.2981f + t * (-17.5263f + t * (26.6470f - t * 12.6953f))));
    float b = 0.1067f + t * (12.6419f + t * (-60.5820f + t * (110.3628f + t * (-89.9031f + t * 27.3482f))));
    out[0] = clamp_u8(r);
    out[1] = clamp_u8(g);
    out[2] = clamp_u8(b);
}

static void render_ansi(const uint8_t *rgb, int w, int h) {
    for (int y = 0; y < h; y += 2) {
        for (int x = 0; x < w; x++) {
            const uint8_t *top = &rgb[(y * w + x) * 3];
            const uint8_t *bot = (y + 1 < h) ? &rgb[((y + 1) * w + x) * 3] : top;
            printf("\x1b[38;2;%u;%u;%u;48;2;%u;%u;%um\xe2\x96\x80",
                top[0], top[1], top[2], bot[0], bot[1], bot[2]);
        }
        printf("\x1b[0m\n");
    }
}

static void write_ppm(const char *path, const uint8_t *rgb, int w, int h) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror("fopen ppm"); exit(1); }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    fwrite(rgb, 1, (size_t)w * (size_t)h * 3, f);
    fclose(f);
}
"#;

    let body = match prog.entry_kind {
        EntryKind::Main if !uses_simd_pc => {
            let inv = gen_direct_invoke(prog, 0);
            format!(
                r#"
static uint32_t g_emit_buf[65536 * 4] __attribute__((aligned(16)));
{inv}
int main(int argc, char **argv) {{
    int bench = 1;
    for (int i = 1; i < argc; i++) {{
        if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench = atoi(argv[++i]);
    }}
    if (bench < 1) bench = 1;

    uint32_t dummy_params[4] __attribute__((aligned(16))) = {{0}};
    uint32_t rw[4] __attribute__((aligned(16))) = {{0}};
    size_t count = 0;
    double t0 = now_sec();
    for (int it = 0; it < bench; it++) {{
        count = simdos_invoke_direct(dummy_params, g_emit_buf, rw);
    }}
    double elapsed = now_sec() - t0;

    static const int emit_types[] = {{ {emit_ty_list} }};
    const int emit_type_len = {emit_ty_len};
    for (size_t i = 0; i < count; i++) {{
        int ty = emit_type_len > 0 ? emit_types[i < (size_t)emit_type_len ? i : (size_t)(emit_type_len - 1)] : 0;
        printf("emit[%zu] = ", i);
        print_vec(&g_emit_buf[i * 4], ty);
        printf("\n");
    }}
    printf("result = ");
    print_vec(rw, {ret_ty});
    printf("\n");
    if (bench > 1) {{
        printf("bench: %d runs in %.4f ms (%.2f ns/run)\n",
            bench, elapsed * 1000.0, (elapsed * 1e9) / (double)bench);
    }}
    return 0;
}}
"#
            )
        }
        EntryKind::Main => {
            let tramp = gen_simd_pc_trampoline(prog);
            let run_loop = if has_pc_emits {
                format!(
                    r#"
        do {{
            simdos_run_pc_tick();
            ticks++;
            {simd_pc_emit_code}
        }} while (g_state[0] != 0xFFFFFFFFu);
"#
                )
            } else {
                "        ticks = simdos_run_pc_all();\n".to_string()
            };
            format!(
                r#"
static uint32_t g_emit_buf[65536 * 4] __attribute__((aligned(16)));
static int g_emit_ty[65536];
{tramp}
int main(int argc, char **argv) {{
    int bench = 1;
    for (int i = 1; i < argc; i++) {{
        if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench = atoi(argv[++i]);
    }}
    if (bench < 1) bench = 1;

    size_t emit_count = 0;
    uint64_t ticks = 0;
    double t0 = now_sec();
    for (int it = 0; it < bench; it++) {{
        emit_count = 0;
        ticks = 0;
        vst1q_u32(&g_state[0], vdupq_n_u32(0));
        vst1q_u32(&g_state[4], vdupq_n_u32(0));
        vst1q_u32(&g_state[8], vdupq_n_u32(0xFFFFFFFFu));
{run_loop}    }}
    double elapsed = now_sec() - t0;

    for (size_t i = 0; i < emit_count; i++) {{
        printf("emit[%zu] = ", i);
        print_vec(&g_emit_buf[i * 4], g_emit_ty[i]);
        printf("\n");
    }}
    printf("result = ");
    print_vec(&g_state[4], {ret_ty});
    printf("\n");
    if (bench > 1) {{
        printf("bench: %d runs (%llu SIMD-PC ticks/run) in %.4f ms (%.2f ns/run)\n",
            bench, (unsigned long long)ticks, elapsed * 1000.0, (elapsed * 1e9) / (double)bench);
    }}
    return 0;
}}
"#
            )
        }
        EntryKind::Field => {
            let helper = if !uses_simd_pc {
                let inv = gen_direct_invoke(prog, 4);
                format!(
                    r#"
static uint32_t g_emit_buf[64 * 4] __attribute__((aligned(16)));
{inv}
static inline void call_field(float x, float y, float w, float h, float out[4]) {{
    float p[16] __attribute__((aligned(16))) = {{
        x, x+1.0f, x+2.0f, x+3.0f,
        y, y, y, y,
        w, w, w, w,
        h, h, h, h
    }};
    simdos_invoke_direct(p, g_emit_buf, out);
}}
"#
                )
            } else {
                let tramp = gen_simd_pc_trampoline(prog);
                format!(
                    r#"
{tramp}
static inline void call_field(float x, float y, float w, float h, float out[4]) {{
    vst1q_u32(&g_state[0], vdupq_n_u32(0));
    vst1q_u32(&g_state[4], vdupq_n_u32(0));
    vst1q_u32(&g_state[8], vdupq_n_u32(0xFFFFFFFFu));
    float vx[4] = {{x, x+1.0f, x+2.0f, x+3.0f}};
    memcpy(&g_state[12], vx, 16);
    vst1q_f32((float *)&g_state[16], vdupq_n_f32(y));
    vst1q_f32((float *)&g_state[20], vdupq_n_f32(w));
    vst1q_f32((float *)&g_state[24], vdupq_n_f32(h));
    simdos_run_pc_all();
    memcpy(out, &g_state[4], 16);
}}
"#
                )
            };
            format!(
                r#"
{helper}
int main(int argc, char **argv) {{
    int w = 80, h = 44, no_ansi = 0, bench = 1;
    const char *palette = "turbo";
    const char *ppm = NULL;
    for (int i = 1; i < argc; i++) {{
        if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) w = atoi(argv[++i]);
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) h = atoi(argv[++i]);
        else if (strcmp(argv[i], "--palette") == 0 && i + 1 < argc) palette = argv[++i];
        else if (strcmp(argv[i], "--ppm") == 0 && i + 1 < argc) ppm = argv[++i];
        else if (strcmp(argv[i], "--no-ansi") == 0) no_ansi = 1;
        else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench = atoi(argv[++i]);
    }}
    if (w < 4) w = 4;
    if (h < 2) h = 2;
    if (bench < 1) bench = 1;

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3);
    double t0 = now_sec();
    for (int it = 0; it < bench; it++) {{
        for (int y = 0; y < h; y++) {{
            for (int x = 0; x < w; x += 4) {{
                float vals[4] __attribute__((aligned(16)));
                call_field((float)x, (float)y, (float)w, (float)h, vals);
                if (it == bench - 1) {{
                    for (int k = 0; k < 4 && (x + k) < w; k++) {{
                        palette_rgb(palette, vals[k], &rgb[(y * w + x + k) * 3]);
                    }}
                }}
            }}
        }}
    }}
    double elapsed = now_sec() - t0;

    if (!no_ansi) render_ansi(rgb, w, h);
    if (ppm) {{
        write_ppm(ppm, rgb, w, h);
        printf("wrote %s (%dx%d)\n", ppm, w, h);
    }}
    double mpix = ((double)w * (double)h * (double)bench) / (elapsed * 1e6);
    printf("rendered %dx%d (4px/call 100%% pure NEON) x%d in %.2f ms (%.2f MPix/s)\n",
        w, h, bench, elapsed * 1000.0, mpix);
    free(rgb);
    return 0;
}}
"#
            )
        }
        EntryKind::Rgb4 => {
            let helper = if !uses_simd_pc {
                let inv = gen_direct_invoke(prog, 4);
                format!(
                    r#"
static float g_emit_buf[256 * 4] __attribute__((aligned(16)));
{inv}
static inline size_t call_rgb4(float x, float y, float w, float h, float out_b[4]) {{
    float p[16] __attribute__((aligned(16))) = {{
        x, x+1.0f, x+2.0f, x+3.0f,
        y, y, y, y,
        w, w, w, w,
        h, h, h, h
    }};
    return simdos_invoke_direct(p, g_emit_buf, out_b);
}}
"#
                )
            } else {
                let tramp = gen_simd_pc_trampoline(prog);
                format!(
                    r#"
static float g_emit_buf[256 * 4] __attribute__((aligned(16)));
static int g_emit_ty[256];
{tramp}
static inline size_t call_rgb4(float x, float y, float w, float h, float out_b[4]) {{
    vst1q_u32(&g_state[0], vdupq_n_u32(0));
    vst1q_u32(&g_state[4], vdupq_n_u32(0));
    vst1q_u32(&g_state[8], vdupq_n_u32(0xFFFFFFFFu));
    float vx[4] = {{x, x+1.0f, x+2.0f, x+3.0f}};
    memcpy(&g_state[12], vx, 16);
    vst1q_f32((float *)&g_state[16], vdupq_n_f32(y));
    vst1q_f32((float *)&g_state[20], vdupq_n_f32(w));
    vst1q_f32((float *)&g_state[24], vdupq_n_f32(h));
    size_t emit_count = 0;
    do {{
        simdos_run_pc_tick();
        {simd_pc_emit_code}
    }} while (g_state[0] != 0xFFFFFFFFu);
    memcpy(out_b, &g_state[4], 16);
    return emit_count;
}}
"#
                )
            };
            format!(
                r#"
{helper}
int main(int argc, char **argv) {{
    int w = 80, h = 44, no_ansi = 0, bench = 1;
    const char *ppm = NULL;
    for (int i = 1; i < argc; i++) {{
        if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) w = atoi(argv[++i]);
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) h = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ppm") == 0 && i + 1 < argc) ppm = argv[++i];
        else if (strcmp(argv[i], "--no-ansi") == 0) no_ansi = 1;
        else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench = atoi(argv[++i]);
    }}
    if (w < 4) w = 4;
    if (h < 2) h = 2;
    if (bench < 1) bench = 1;

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3);
    double t0 = now_sec();
    for (int it = 0; it < bench; it++) {{
        for (int y = 0; y < h; y++) {{
            for (int x = 0; x < w; x += 4) {{
                float bvals[4] __attribute__((aligned(16)));
                size_t n = call_rgb4((float)x, (float)y, (float)w, (float)h, bvals);
                if (it == bench - 1) {{
                    const float *rptr = n >= 1 ? &g_emit_buf[0] : bvals;
                    const float *gptr = n >= 2 ? &g_emit_buf[4] : bvals;
                    const float *bptr = n >= 3 ? &g_emit_buf[8] : bvals;
                    for (int k = 0; k < 4 && (x + k) < w; k++) {{
                        uint8_t *p = &rgb[(y * w + x + k) * 3];
                        p[0] = clamp_u8(rptr[k]);
                        p[1] = clamp_u8(gptr[k]);
                        p[2] = clamp_u8(bptr[k]);
                    }}
                }}
            }}
        }}
    }}
    double elapsed = now_sec() - t0;

    if (!no_ansi) render_ansi(rgb, w, h);
    if (ppm) {{
        write_ppm(ppm, rgb, w, h);
        printf("wrote %s (%dx%d)\n", ppm, w, h);
    }}
    double mpix = ((double)w * (double)h * (double)bench) / (elapsed * 1e6);
    printf("rendered %dx%d (4px RGB 100%% pure NEON) x%d in %.2f ms (%.2f MPix/s)\n",
        w, h, bench, elapsed * 1000.0, mpix);
    free(rgb);
    return 0;
}}
"#
            )
        }
        EntryKind::Shader => {
            let helper = if !uses_simd_pc {
                let inv = gen_direct_invoke(prog, 2);
                format!(
                    r#"
static uint32_t g_emit_buf[64 * 4] __attribute__((aligned(16)));
{inv}
static inline void call_shader(const float uv[4], const float res[4], float out[4]) {{
    float p[8] __attribute__((aligned(16)));
    memcpy(&p[0], uv, 16);
    memcpy(&p[4], res, 16);
    simdos_invoke_direct(p, g_emit_buf, out);
}}
"#
                )
            } else {
                let tramp = gen_simd_pc_trampoline(prog);
                format!(
                    r#"
{tramp}
static inline void call_shader(const float uv[4], const float res[4], float out[4]) {{
    vst1q_u32(&g_state[0], vdupq_n_u32(0));
    vst1q_u32(&g_state[4], vdupq_n_u32(0));
    vst1q_u32(&g_state[8], vdupq_n_u32(0xFFFFFFFFu));
    memcpy(&g_state[12], uv, 16);
    memcpy(&g_state[16], res, 16);
    simdos_run_pc_all();
    memcpy(out, &g_state[4], 16);
}}
"#
                )
            };
            format!(
                r#"
{helper}
int main(int argc, char **argv) {{
    int w = 80, h = 44, no_ansi = 0, bench = 1;
    const char *ppm = NULL;
    for (int i = 1; i < argc; i++) {{
        if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) w = atoi(argv[++i]);
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) h = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ppm") == 0 && i + 1 < argc) ppm = argv[++i];
        else if (strcmp(argv[i], "--no-ansi") == 0) no_ansi = 1;
        else if (strcmp(argv[i], "--bench") == 0 && i + 1 < argc) bench = atoi(argv[++i]);
    }}
    if (w < 4) w = 4;
    if (h < 2) h = 2;
    if (bench < 1) bench = 1;

    uint8_t *rgb = (uint8_t *)malloc((size_t)w * (size_t)h * 3);
    float res_arr[4] = {{(float)w, (float)h, (float)w / (float)h, 0.0f}};

    double t0 = now_sec();
    for (int it = 0; it < bench; it++) {{
        for (int y = 0; y < h; y++) {{
            float v = 1.0f - 2.0f * (((float)y + 0.5f) / (float)h);
            for (int x = 0; x < w; x++) {{
                float u = (2.0f * (((float)x + 0.5f) / (float)w) - 1.0f) * res_arr[2];
                float uv_arr[4] = {{u, v, (float)x, (float)y}};
                float c[4] __attribute__((aligned(16)));
                call_shader(uv_arr, res_arr, c);
                if (it == bench - 1) {{
                    uint8_t *p = &rgb[(y * w + x) * 3];
                    p[0] = clamp_u8(c[0]);
                    p[1] = clamp_u8(c[1]);
                    p[2] = clamp_u8(c[2]);
                }}
            }}
        }}
    }}
    double elapsed = now_sec() - t0;

    if (!no_ansi) render_ansi(rgb, w, h);
    if (ppm) {{
        write_ppm(ppm, rgb, w, h);
        printf("wrote %s (%dx%d)\n", ppm, w, h);
    }}
    double mpix = ((double)w * (double)h * (double)bench) / (elapsed * 1e6);
    printf("rendered %dx%d (4D vec 100%% pure NEON shader) x%d in %.2f ms (%.2f MPix/s)\n",
        w, h, bench, elapsed * 1000.0, mpix);
    free(rgb);
    return 0;
}}
"#
            )
        }
        EntryKind::Audio => {
            let helper = if !uses_simd_pc {
                let inv = gen_direct_invoke(prog, 2);
                format!(
                    r#"
static uint32_t g_emit_buf[64 * 4] __attribute__((aligned(16)));
{inv}
static inline void call_audio(const float vt[4], float sr, float out[4]) {{
    float p[8] __attribute__((aligned(16))) = {{
        vt[0], vt[1], vt[2], vt[3],
        sr, sr, sr, sr
    }};
    simdos_invoke_direct(p, g_emit_buf, out);
}}
"#
                )
            } else {
                let tramp = gen_simd_pc_trampoline(prog);
                format!(
                    r#"
{tramp}
static inline void call_audio(const float vt[4], float sr, float out[4]) {{
    vst1q_u32(&g_state[0], vdupq_n_u32(0));
    vst1q_u32(&g_state[4], vdupq_n_u32(0));
    vst1q_u32(&g_state[8], vdupq_n_u32(0xFFFFFFFFu));
    memcpy(&g_state[12], vt, 16);
    vst1q_f32((float *)&g_state[16], vdupq_n_f32(sr));
    simdos_run_pc_all();
    memcpy(out, &g_state[4], 16);
}}
"#
                )
            };
            format!(
                r#"
{helper}
static void write_u16(FILE *f, uint16_t v) {{ fwrite(&v, 2, 1, f); }}
static void write_u32(FILE *f, uint32_t v) {{ fwrite(&v, 4, 1, f); }}

int main(int argc, char **argv) {{
    float duration = 2.0f;
    const char *wav = NULL;
    int no_ansi = 0;
    for (int i = 1; i < argc; i++) {{
        if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) duration = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) wav = argv[++i];
        else if (strcmp(argv[i], "--no-ansi") == 0) no_ansi = 1;
    }}
    if (duration <= 0.01f) duration = 0.1f;

    const uint32_t sr = 44100;
    uint32_t total_samples = ((uint32_t)(duration * (float)sr) + 3u) & ~3u;
    int16_t *pcm = (int16_t *)malloc(total_samples * sizeof(int16_t));
    float inv_sr = 1.0f / (float)sr;

    double t0 = now_sec();
    float peak = 0.0f;
    for (uint32_t i = 0; i < total_samples; i += 4) {{
        float base_t = (float)i * inv_sr;
        float vt[4] = {{base_t, base_t + inv_sr, base_t + 2.0f * inv_sr, base_t + 3.0f * inv_sr}};
        float vals[4] __attribute__((aligned(16)));
        call_audio(vt, (float)sr, vals);
        for (int k = 0; k < 4; k++) {{
            float v = vals[k];
            if (v > 1.0f) v = 1.0f;
            if (v < -1.0f) v = -1.0f;
            if (fabsf(v) > peak) peak = fabsf(v);
            pcm[i + k] = (int16_t)(v * 32767.0f);
        }}
    }}
    double elapsed = now_sec() - t0;

    if (!no_ansi) {{
        int cols = 72, rows = 9;
        uint32_t win = total_samples < 1800 ? total_samples : 1800;
        for (int r = 0; r < rows; r++) {{
            float hi = 1.0f - 2.0f * ((float)r / (float)rows);
            float lo = 1.0f - 2.0f * ((float)(r + 1) / (float)rows);
            putchar('|');
            for (int c = 0; c < cols; c++) {{
                uint32_t idx = (uint32_t)((uint64_t)c * win / (uint64_t)cols);
                float sample = (float)pcm[idx] / 32767.0f;
                if (sample >= lo && sample <= hi) putchar('*');
                else if (r == rows / 2) putchar('-');
                else putchar(' ');
            }}
            putchar('\n');
        }}
    }}

    if (wav) {{
        FILE *f = fopen(wav, "wb");
        if (!f) {{ perror("fopen wav"); exit(1); }}
        uint32_t data_bytes = total_samples * 2;
        fwrite("RIFF", 1, 4, f);
        write_u32(f, 36 + data_bytes);
        fwrite("WAVEfmt ", 1, 8, f);
        write_u32(f, 16);
        write_u16(f, 1);
        write_u16(f, 1);
        write_u32(f, sr);
        write_u32(f, sr * 2);
        write_u16(f, 2);
        write_u16(f, 16);
        fwrite("data", 1, 4, f);
        write_u32(f, data_bytes);
        fwrite(pcm, 2, total_samples, f);
        fclose(f);
        printf("wrote %s (%u samples, %.2fs @ %uHz)\n", wav, total_samples, duration, sr);
    }}

    double msamp = (double)total_samples / (elapsed * 1e6);
    printf("synthesized %u samples (4 samples/call 100%% pure NEON) in %.2f ms (%.2f MSamp/s, %.1fx realtime, peak=%.3f)\n",
        total_samples, elapsed * 1000.0, msamp, duration / elapsed, peak);
    free(pcm);
    return 0;
}}
"#
            )
        }
    };

    format!("{}\n{}", header, body)
}
