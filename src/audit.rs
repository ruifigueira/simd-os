use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::CompiledProgram;

static AUDIT_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct AuditReport {
    pub symbol: String,
    pub uses_simd_pc: bool,
    pub total_instructions: usize,
    pub simd_compute: usize,
    pub simd_control: usize,
    pub simd_ldst: usize, // ONLY Advanced SIMD ld1/st1 (ldr/str are BANNED!)
    pub abi_ret: usize,
    pub branch_violations: Vec<String>,
    pub ldr_str_violations: Vec<String>,
    pub scalar_violations: Vec<String>,
    pub mnemonic_counts: BTreeMap<String, usize>,
    pub disassembly: String,
}

impl AuditReport {
    pub fn is_pure(&self) -> bool {
        self.scalar_violations.is_empty()
            && self.branch_violations.is_empty()
            && self.ldr_str_violations.is_empty()
            && self.abi_ret == 1
            && self.total_instructions > 0
    }

    pub fn format_pretty(&self) -> String {
        let total = self.total_instructions.max(1) as f64;
        let pct_c = (self.simd_compute as f64 / total) * 100.0;
        let pct_k = (self.simd_control as f64 / total) * 100.0;
        let pct_m = (self.simd_ldst as f64 / total) * 100.0;
        let pct_r = (self.abi_ret as f64 / total) * 100.0;
        let pct_b = (self.branch_violations.len() as f64 / total) * 100.0;
        let pct_l = (self.ldr_str_violations.len() as f64 / total) * 100.0;
        let pct_s = (self.scalar_violations.len() as f64 / total) * 100.0;

        let mode = if self.uses_simd_pc {
            "SIMD-PC State Machine"
        } else {
            "Straight-Line NEON"
        };
        let badge = if self.is_pure() {
            "100% PURE NEON (0 branches, 0 ldr/str, 0 scalar)"
        } else {
            "IMPURE — NON-NEON INSTRUCTIONS DETECTED!"
        };

        let mut out = String::new();
        out.push_str("┌────────────────────────────────────────────────────────────────┐\n");
        out.push_str("│             SIMD-OS PURE-NEON BINARY AUDIT REPORT              │\n");
        out.push_str("├────────────────────────────────────────────────────────────────┤\n");
        out.push_str(&format!("│  Symbol:                   {:<35} │\n", self.symbol));
        out.push_str(&format!("│  Control mode:             {:<35} │\n", mode));
        out.push_str(&format!(
            "│  Total instructions:       {:<35} │\n",
            self.total_instructions
        ));
        out.push_str(&format!(
            "│  NEON vector compute:      {:>5} ({:>5.1}%)                      │\n",
            self.simd_compute, pct_c
        ));
        out.push_str(&format!(
            "│  NEON vector control:      {:>5} ({:>5.1}%)  (bsl/cmp/umaxv)     │\n",
            self.simd_control, pct_k
        ));
        out.push_str(&format!(
            "│  NEON ld1/st1 memory:      {:>5} ({:>5.1}%)                      │\n",
            self.simd_ldst, pct_m
        ));
        out.push_str(&format!(
            "│  ABI epilogue (ret):       {:>5} ({:>5.1}%)                      │\n",
            self.abi_ret, pct_r
        ));
        out.push_str(&format!(
            "│  Branch violations:        {:>5} ({:>5.1}%)                      │\n",
            self.branch_violations.len(),
            pct_b
        ));
        out.push_str(&format!(
            "│  ldr / str violations:     {:>5} ({:>5.1}%)                      │\n",
            self.ldr_str_violations.len(),
            pct_l
        ));
        out.push_str(&format!(
            "│  Scalar GP/FP violations:  {:>5} ({:>5.1}%)                      │\n",
            self.scalar_violations.len(),
            pct_s
        ));
        out.push_str("├────────────────────────────────────────────────────────────────┤\n");
        out.push_str(&format!("│  Verdict: {:<52} │\n", badge));
        out.push_str("└────────────────────────────────────────────────────────────────┘\n");

        let mut pairs: Vec<(&String, &usize)> = self.mnemonic_counts.iter().collect();
        pairs.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        if !pairs.is_empty() {
            out.push_str("  Top NEON instructions: ");
            let top: Vec<String> = pairs
                .iter()
                .take(8)
                .map(|(m, c)| format!("{} ({})", m, c))
                .collect();
            out.push_str(&top.join(", "));
            out.push('\n');
        }
        if !self.branch_violations.is_empty() {
            out.push_str("\n  BRANCH VIOLATIONS:\n");
            for v in &self.branch_violations {
                out.push_str(&format!("    ! {}\n", v));
            }
        }
        if !self.ldr_str_violations.is_empty() {
            out.push_str("\n  LDR/STR VIOLATIONS:\n");
            for v in &self.ldr_str_violations {
                out.push_str(&format!("    ! {}\n", v));
            }
        }
        if !self.scalar_violations.is_empty() {
            out.push_str("\n  SCALAR VIOLATIONS:\n");
            for v in &self.scalar_violations {
                out.push_str(&format!("    ! {}\n", v));
            }
        }
        out
    }
}

pub fn audit_compiled(prog: &CompiledProgram) -> Result<AuditReport, String> {
    let id = AUDIT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("simdos-audit-{}-{}", pid, id));
    fs::create_dir_all(&dir).map_err(|e| format!("failed to create temp dir: {}", e))?;

    let asm_path = dir.join("kernel.s");
    let obj_path = dir.join("kernel.o");
    fs::write(&asm_path, &prog.asm).map_err(|e| format!("failed to write asm: {}", e))?;

    let cc = Command::new("clang")
        .args(["-c", "-arch", "arm64"])
        .arg(&asm_path)
        .arg("-o")
        .arg(&obj_path)
        .output()
        .map_err(|e| format!("failed to run clang: {}", e))?;
    if !cc.status.success() {
        let _ = fs::remove_dir_all(&dir);
        return Err(format!(
            "clang assembly failed:\n{}",
            String::from_utf8_lossy(&cc.stderr)
        ));
    }

    let report = audit_object_file(&obj_path, &prog.entry_symbol, prog.uses_simd_pc);
    let _ = fs::remove_dir_all(&dir);
    report
}

pub fn audit_object_file(
    obj_path: &Path,
    symbol: &str,
    uses_simd_pc: bool,
) -> Result<AuditReport, String> {
    let out = Command::new("objdump")
        .args([
            "-d",
            "--no-show-raw-insn",
            &format!("--disassemble-symbols={}", symbol),
        ])
        .arg(obj_path)
        .output()
        .map_err(|e| format!("failed to run objdump: {}", e))?;

    if !out.status.success() {
        return Err(format!(
            "objdump failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }

    let disasm = String::from_utf8_lossy(&out.stdout).to_string();
    let mut total = 0usize;
    let mut simd_compute = 0usize;
    let mut simd_control = 0usize;
    let mut simd_ldst = 0usize;
    let mut abi_ret = 0usize;
    let mut branch_violations = Vec::new();
    let mut ldr_str_violations = Vec::new();
    let mut scalar_violations = Vec::new();
    let mut mnemonic_counts: BTreeMap<String, usize> = BTreeMap::new();

    let mut in_symbol = false;
    for line in disasm.lines() {
        let trimmed = line.trim();
        if trimmed.ends_with(&format!("<{}>:", symbol)) {
            in_symbol = true;
            continue;
        }
        if !in_symbol || trimmed.is_empty() {
            continue;
        }
        let Some((_, rest)) = trimmed.split_once(':') else {
            continue;
        };
        let instr = rest.trim();
        if instr.is_empty() {
            continue;
        }

        let mut parts = instr.splitn(2, char::is_whitespace);
        let mnemonic = parts.next().unwrap_or("").trim();
        let operands = parts.next().unwrap_or("").trim();

        total += 1;
        *mnemonic_counts.entry(mnemonic.to_string()).or_insert(0) += 1;

        match classify_arm64_instr(mnemonic, operands) {
            InstrClass::SimdCompute => simd_compute += 1,
            InstrClass::SimdControl => simd_control += 1,
            InstrClass::SimdLdSt => simd_ldst += 1,
            InstrClass::AbiRet => abi_ret += 1,
            InstrClass::BranchViolation => branch_violations.push(instr.to_string()),
            InstrClass::LdrStrViolation => ldr_str_violations.push(instr.to_string()),
            InstrClass::ScalarViolation => scalar_violations.push(instr.to_string()),
        }
    }

    Ok(AuditReport {
        symbol: symbol.to_string(),
        uses_simd_pc,
        total_instructions: total,
        simd_compute,
        simd_control,
        simd_ldst,
        abi_ret,
        branch_violations,
        ldr_str_violations,
        scalar_violations,
        mnemonic_counts,
        disassembly: disasm,
    })
}

enum InstrClass {
    SimdCompute,
    SimdControl,
    SimdLdSt,
    AbiRet,
    BranchViolation,
    LdrStrViolation,
    ScalarViolation,
}

fn has_gp_register_operand(operands: &str) -> bool {
    for tok in operands.split(|c: char| !c.is_ascii_alphanumeric()) {
        if tok.is_empty() {
            continue;
        }
        if matches!(tok, "sp" | "wsp" | "xzr" | "wzr" | "lr" | "fp") {
            return true;
        }
        let bytes = tok.as_bytes();
        if (bytes[0] == b'x' || bytes[0] == b'w')
            && bytes.len() >= 2
            && bytes[1..].iter().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

fn classify_arm64_instr(mnemonic: &str, operands: &str) -> InstrClass {
    // Only a single ABI `ret` at function exit is permitted outside pure NEON!
    if mnemonic == "ret" && operands.is_empty() {
        return InstrClass::AbiRet;
    }

    // ALL branches are BANNED!
    if mnemonic == "b"
        || mnemonic.starts_with("b.")
        || matches!(mnemonic, "bl" | "br" | "blr" | "cbz" | "cbnz" | "tbz" | "tbnz")
    {
        return InstrClass::BranchViolation;
    }

    // ALL `ldr`/`str`/`ldp`/`stp` (even `ldr q` / `str q`) are BANNED!
    if matches!(mnemonic, "ldr" | "str" | "ldp" | "stp" | "ldur" | "stur") {
        return InstrClass::LdrStrViolation;
    }

    // Pure Advanced SIMD structure load/store (`ld1.*` / `st1.*`)
    if mnemonic.starts_with("ld1.") || mnemonic.starts_with("st1.") {
        if operands.contains("{ v") || operands.contains("{v") {
            return InstrClass::SimdLdSt;
        }
        return InstrClass::ScalarViolation;
    }

    // Every remaining instruction must be a pure NEON vector op with ZERO GP registers!
    if has_gp_register_operand(operands) {
        return InstrClass::ScalarViolation;
    }

    let Some((base, suffix)) = mnemonic.split_once('.') else {
        return InstrClass::ScalarViolation;
    };

    let is_vec_suffix = matches!(
        suffix,
        "4s" | "2s" | "2d" | "4h" | "8h" | "8b" | "16b" | "s" | "d"
    );
    if !is_vec_suffix {
        return InstrClass::ScalarViolation;
    }

    // Pure-SIMD vector control & predication instructions
    if matches!(
        base,
        "bsl" | "bit" | "bif" | "fcmeq" | "fcmgt" | "fcmge" | "cmeq" | "cmgt" | "cmge" | "umaxv"
            | "uminv"
    ) {
        return InstrClass::SimdControl;
    }

    // Pure-SIMD vector compute instructions (including immediate materialization `movi`/`mvni`/`fmov`/`orr`)
    let allowed_compute = matches!(
        base,
        "fadd"
            | "fsub"
            | "fmul"
            | "fdiv"
            | "fmla"
            | "fmls"
            | "fsqrt"
            | "fabs"
            | "fneg"
            | "fmin"
            | "fmax"
            | "frintm"
            | "frintp"
            | "frintn"
            | "frecpe"
            | "frecps"
            | "frsqrte"
            | "frsqrts"
            | "faddp"
            | "fminv"
            | "fmaxv"
            | "fmov"
            | "add"
            | "sub"
            | "mul"
            | "neg"
            | "abs"
            | "smin"
            | "smax"
            | "sshl"
            | "shl"
            | "ushr"
            | "sshr"
            | "addv"
            | "sminv"
            | "smaxv"
            | "clz"
            | "cnt"
            | "uaddlp"
            | "and"
            | "orr"
            | "eor"
            | "bic"
            | "not"
            | "mvn"
            | "mov"
            | "movi"
            | "mvni"
            | "scvtf"
            | "fcvtzs"
            | "dup"
            | "ins"
            | "rev64"
            | "ext"
            | "tbl"
    );

    if allowed_compute {
        InstrClass::SimdCompute
    } else {
        InstrClass::ScalarViolation
    }
}
