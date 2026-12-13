use std::fmt::Write as _;

use crate::CompileError;
use crate::ir::{IrFunction, IrInstr, VReg};

/// Maximum persistent SIMD-PC state slots kept live directly in NEON registers `v0..v15`.
pub const MAX_REG_STATE_SLOTS: usize = 16;
/// Maximum overflow memory slots addressed via pre-positioned host pointers `x1..x15` using pure NEON `ld1`/`st1`.
pub const MAX_LD1_MEM_SLOTS: usize = 15;

// Reserved scratch NEON registers (never allocated to VRegs or persistent state):
const SCRATCH0: u8 = 29;
const SCRATCH1: u8 = 30;
const SCRATCH2: u8 = 31;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Loc {
    Reg(u8),
    /// Pure-NEON `ld1`/`st1` overflow slot backed by pre-set pointer register `x(1 + mem_idx)`.
    Mem(usize),
}

struct Interval {
    vreg: usize,
    start: usize,
    end: usize,
    pinned: Option<u8>,
}

pub struct CodegenOutput {
    pub asm: String,
    pub reg_state_slots: usize,
    pub mem_slots_used: usize,
}

fn allocate_registers(
    func: &IrFunction,
    reg_state_slots: usize,
    mem_state_slots: usize,
) -> Result<(Vec<Loc>, usize), CompileError> {
    let n = func.num_vregs;
    let mut start = vec![usize::MAX; n];
    let mut end = vec![0usize; n];

    for &p in &func.param_regs {
        start[p.0] = 0;
        end[p.0] = 0;
    }

    for (idx, ins) in func.instrs.iter().enumerate() {
        let pos = idx + 1;
        let mut mark = |r: VReg| {
            if start[r.0] == usize::MAX {
                start[r.0] = pos;
            }
            if end[r.0] < pos {
                end[r.0] = pos;
            }
        };

        match ins {
            IrInstr::Const { dst, .. } | IrInstr::StateLoad { dst, .. } => mark(*dst),
            IrInstr::StateStore { src, .. } | IrInstr::Emit { src } => mark(*src),
            IrInstr::Mov { dst, src }
            | IrInstr::FSqrt { dst, src }
            | IrInstr::FRsqrt { dst, src }
            | IrInstr::FRcp { dst, src }
            | IrInstr::FAbs { dst, src }
            | IrInstr::FNeg { dst, src }
            | IrInstr::FFloor { dst, src }
            | IrInstr::FCeil { dst, src }
            | IrInstr::FRound { dst, src }
            | IrInstr::FSum { dst, src }
            | IrInstr::FMinLane { dst, src }
            | IrInstr::FMaxLane { dst, src }
            | IrInstr::INeg { dst, src }
            | IrInstr::IAbs { dst, src }
            | IrInstr::IShrImmU { dst, src, .. }
            | IrInstr::IShlImm { dst, src, .. }
            | IrInstr::ISum { dst, src }
            | IrInstr::IMinLane { dst, src }
            | IrInstr::IMaxLane { dst, src }
            | IrInstr::IPopcount { dst, src }
            | IrInstr::IClz { dst, src }
            | IrInstr::BitNot { dst, src }
            | IrInstr::AnyMask { dst, src }
            | IrInstr::AllMask { dst, src }
            | IrInstr::IntToFloat { dst, src }
            | IrInstr::FloatToInt { dst, src }
            | IrInstr::Swizzle { dst, src, .. } => {
                mark(*src);
                mark(*dst);
            }
            IrInstr::InsLane0 { dst, src, .. } => {
                mark(*dst);
                mark(*src);
            }
            IrInstr::FAdd { dst, a, b }
            | IrInstr::FSub { dst, a, b }
            | IrInstr::FMul { dst, a, b }
            | IrInstr::FDiv { dst, a, b }
            | IrInstr::FMin { dst, a, b }
            | IrInstr::FMax { dst, a, b }
            | IrInstr::IAdd { dst, a, b }
            | IrInstr::ISub { dst, a, b }
            | IrInstr::IMul { dst, a, b }
            | IrInstr::IDiv { dst, a, b }
            | IrInstr::IMin { dst, a, b }
            | IrInstr::IMax { dst, a, b }
            | IrInstr::IShl { dst, a, b }
            | IrInstr::IShr { dst, a, b }
            | IrInstr::BitAnd { dst, a, b }
            | IrInstr::BitOr { dst, a, b }
            | IrInstr::BitXor { dst, a, b }
            | IrInstr::FCmpEq { dst, a, b }
            | IrInstr::FCmpGt { dst, a, b }
            | IrInstr::FCmpGe { dst, a, b }
            | IrInstr::ICmpEq { dst, a, b }
            | IrInstr::ICmpGt { dst, a, b }
            | IrInstr::ICmpGe { dst, a, b }
            | IrInstr::Shuffle2 { dst, a, b, .. } => {
                mark(*a);
                mark(*b);
                mark(*dst);
            }
            IrInstr::FMla { dst, acc, a, b } => {
                mark(*acc);
                mark(*a);
                mark(*b);
                mark(*dst);
            }
            IrInstr::Select { dst, mask, a, b } => {
                mark(*mask);
                mark(*a);
                mark(*b);
                mark(*dst);
            }
        }
    }

    if !func.uses_simd_pc {
        let exit_pos = func.instrs.len() + 1;
        if start[func.return_reg.0] == usize::MAX {
            start[func.return_reg.0] = exit_pos;
        }
        end[func.return_reg.0] = exit_pos;
    }

    let mut intervals: Vec<Interval> = Vec::with_capacity(n);
    for v in 0..n {
        if start[v] == usize::MAX {
            continue;
        }
        let pinned = func
            .param_regs
            .iter()
            .position(|&p| p.0 == v)
            .map(|i| i as u8);
        intervals.push(Interval {
            vreg: v,
            start: start[v],
            end: end[v],
            pinned,
        });
    }
    intervals.sort_by_key(|iv| (iv.start, iv.vreg));

    // All 29 registers `v0..=v28` minus those pinned to persistent SIMD-PC state (`v0..v(reg_state_slots-1)`).
    let mut free_regs: Vec<u8> = ((reg_state_slots as u8)..=28u8).rev().collect();
    let mut locs = vec![Loc::Reg(0); n];
    let mut active: Vec<(usize, usize, u8)> = Vec::new();
    let mut active_mem: Vec<(usize, usize)> = Vec::new(); // (end, mem_idx)
    let mut free_mem: Vec<usize> = Vec::new();
    let mut next_spill = 0usize;

    let alloc_spill = |active_mem: &mut Vec<(usize, usize)>,
                       free_mem: &mut Vec<usize>,
                       next_spill: &mut usize,
                       end: usize|
     -> usize {
        let mem_idx = if let Some(reused) = free_mem.pop() {
            reused
        } else {
            let idx = mem_state_slots + *next_spill;
            *next_spill += 1;
            idx
        };
        active_mem.push((end, mem_idx));
        mem_idx
    };

    for iv in intervals {
        active.retain(|&(a_end, _, reg)| {
            if a_end < iv.start {
                free_regs.push(reg);
                false
            } else {
                true
            }
        });
        active_mem.retain(|&(m_end, mem_idx)| {
            if m_end < iv.start {
                free_mem.push(mem_idx);
                false
            } else {
                true
            }
        });

        if let Some(pin) = iv.pinned {
            if let Some(pos) = free_regs.iter().position(|&r| r == pin) {
                free_regs.remove(pos);
            }
            locs[iv.vreg] = Loc::Reg(pin);
            active.push((iv.end, iv.vreg, pin));
            active.sort_by_key(|x| x.0);
            continue;
        }

        if let Some(reg) = free_regs.pop() {
            locs[iv.vreg] = Loc::Reg(reg);
            active.push((iv.end, iv.vreg, reg));
            active.sort_by_key(|x| x.0);
        } else {
            let longest_idx = active
                .iter()
                .enumerate()
                .rev()
                .find(|&(_, &(_, v, _))| !func.param_regs.iter().any(|&p| p.0 == v))
                .map(|(i, _)| i);

            if let Some(idx) = longest_idx {
                if active[idx].0 > iv.end {
                    let (spill_end, spill_v, reg) = active.remove(idx);
                    let mem_idx = alloc_spill(&mut active_mem, &mut free_mem, &mut next_spill, spill_end);
                    locs[spill_v] = Loc::Mem(mem_idx);
                    locs[iv.vreg] = Loc::Reg(reg);
                    active.push((iv.end, iv.vreg, reg));
                    active.sort_by_key(|x| x.0);
                    continue;
                }
            }
            let mem_idx = alloc_spill(&mut active_mem, &mut free_mem, &mut next_spill, iv.end);
            locs[iv.vreg] = Loc::Mem(mem_idx);
        }
    }

    let total_mem = mem_state_slots + next_spill;
    if total_mem > MAX_LD1_MEM_SLOTS {
        return Err(CompileError::new(
            format!(
                "program needs {} pure-NEON ld1/st1 overflow slots (max {} with zero ldr/str)",
                total_mem, MAX_LD1_MEM_SLOTS
            ),
            None,
        ));
    }

    Ok((locs, total_mem))
}

pub fn emit_arm64_neon(func: &IrFunction) -> Result<CodegenOutput, CompileError> {
    let reg_state_slots = if func.uses_simd_pc {
        func.num_state_slots.min(MAX_REG_STATE_SLOTS)
    } else {
        0
    };
    let mem_state_slots = if func.uses_simd_pc {
        func.num_state_slots.saturating_sub(reg_state_slots)
    } else {
        0
    };

    let (locs, total_mem) = allocate_registers(func, reg_state_slots, mem_state_slots)?;
    let mut e = Emitter {
        code: String::new(),
        locs,
        reg_state_slots,
    };

    writeln!(
        e.code,
        "// Generated by simd-os (SIMD On Steroids) — 100% Pure ARM64 Advanced SIMD"
    )
    .unwrap();
    writeln!(
        e.code,
        "// ZERO branches | ZERO scalar GP/FP ops | ZERO ldr | ZERO str | ZERO .data_region"
    )
    .unwrap();
    writeln!(
        e.code,
        "// Entry: {} | Control: {} | State regs: v0..v{} | ld1/st1 overflow: {}",
        func.symbol,
        if func.uses_simd_pc {
            "SIMD-PC State Machine"
        } else {
            "Straight-Line NEON"
        },
        reg_state_slots.saturating_sub(1),
        total_mem
    )
    .unwrap();
    writeln!(e.code, ".section __TEXT,__text,regular,pure_instructions").unwrap();
    writeln!(e.code, ".globl {}", func.symbol).unwrap();
    writeln!(e.code, ".p2align 4").unwrap();
    writeln!(e.code, "{}:", func.symbol).unwrap();

    for ins in &func.instrs {
        e.emit_instr(ins);
    }

    // In straight-line mode, return value goes in v0.
    // In SIMD-PC mode, v0 holds SLOT_PC and v1 holds SLOT_RET across ticks!
    if !func.uses_simd_pc {
        let ret_r = e.load(func.return_reg, SCRATCH0);
        if ret_r != 0 {
            writeln!(e.code, "  orr v0.16b, v{}.16b, v{}.16b", ret_r, ret_r).unwrap();
        }
    }
    writeln!(e.code, "  ret").unwrap();

    Ok(CodegenOutput {
        asm: e.code,
        reg_state_slots,
        mem_slots_used: total_mem,
    })
}

struct Emitter {
    code: String,
    locs: Vec<Loc>,
    reg_state_slots: usize,
}

impl Emitter {
    fn ptr_reg(mem_idx: usize) -> usize {
        // Pre-positioned host pointer registers x1..x15 (x0 is emit buffer)
        1 + mem_idx
    }

    fn load(&mut self, v: VReg, scratch: u8) -> u8 {
        match self.locs[v.0] {
            Loc::Reg(r) => r,
            Loc::Mem(idx) => {
                writeln!(
                    self.code,
                    "  ld1 {{v{}.4s}}, [x{}]",
                    scratch,
                    Self::ptr_reg(idx)
                )
                .unwrap();
                scratch
            }
        }
    }

    fn dst_reg(&self, dst: VReg, scratch: u8) -> u8 {
        match self.locs[dst.0] {
            Loc::Reg(r) => r,
            Loc::Mem(_) => scratch,
        }
    }

    fn finish_dst(&mut self, dst: VReg, reg: u8) {
        match self.locs[dst.0] {
            Loc::Reg(r) => {
                if r != reg {
                    writeln!(self.code, "  orr v{}.16b, v{}.16b, v{}.16b", r, reg, reg).unwrap();
                }
            }
            Loc::Mem(idx) => {
                writeln!(
                    self.code,
                    "  st1 {{v{}.4s}}, [x{}]",
                    reg,
                    Self::ptr_reg(idx)
                )
                .unwrap();
            }
        }
    }

    /// Materializes a 32-bit constant splatted across all 4 lanes of `v{reg}` using ONLY NEON
    /// immediate instructions (`movi`, `mvni`, `fmov`, `orr`) — ZERO `ldr`, ZERO memory!
    fn emit_splat_u32(&mut self, reg: u8, w: u32) {
        if w == 0 {
            writeln!(self.code, "  movi v{}.4s, #0", reg).unwrap();
            return;
        }
        if w == 0xFFFF_FFFF {
            writeln!(self.code, "  movi v{}.2d, #0xffffffffffffffff", reg).unwrap();
            return;
        }
        // Check exact ARM64 8-bit float immediate (1 instruction!)
        if let Some(fstr) = encode_neon_fmov_imm(w) {
            writeln!(self.code, "  fmov v{}.4s, #{}", reg, fstr).unwrap();
            return;
        }
        // Single non-zero byte -> single `movi`
        for shift in [0u32, 8, 16, 24] {
            let mask = 0xFFu32 << shift;
            if (w & !mask) == 0 {
                let byte = (w >> shift) & 0xFF;
                if shift == 0 {
                    writeln!(self.code, "  movi v{}.4s, #0x{:x}", reg, byte).unwrap();
                } else {
                    writeln!(
                        self.code,
                        "  movi v{}.4s, #0x{:x}, lsl #{}",
                        reg, byte, shift
                    )
                    .unwrap();
                }
                return;
            }
        }
        // Inverted single byte -> single `mvni`
        let inv = !w;
        for shift in [0u32, 8, 16, 24] {
            let mask = 0xFFu32 << shift;
            if (inv & !mask) == 0 {
                let byte = (inv >> shift) & 0xFF;
                if shift == 0 {
                    writeln!(self.code, "  mvni v{}.4s, #0x{:x}", reg, byte).unwrap();
                } else {
                    writeln!(
                        self.code,
                        "  mvni v{}.4s, #0x{:x}, lsl #{}",
                        reg, byte, shift
                    )
                    .unwrap();
                }
                return;
            }
        }
        // General 32-bit word: first non-zero byte via `movi`, remaining non-zero bytes via `orr`
        let mut first = true;
        for shift in [0u32, 8, 16, 24] {
            let byte = (w >> shift) & 0xFF;
            if byte == 0 {
                continue;
            }
            if first {
                if shift == 0 {
                    writeln!(self.code, "  movi v{}.4s, #0x{:x}", reg, byte).unwrap();
                } else {
                    writeln!(
                        self.code,
                        "  movi v{}.4s, #0x{:x}, lsl #{}",
                        reg, byte, shift
                    )
                    .unwrap();
                }
                first = false;
            } else if shift == 0 {
                writeln!(self.code, "  orr v{}.4s, #0x{:x}", reg, byte).unwrap();
            } else {
                writeln!(
                    self.code,
                    "  orr v{}.4s, #0x{:x}, lsl #{}",
                    reg, byte, shift
                )
                .unwrap();
            }
        }
    }

    /// Materializes an arbitrary 128-bit `[w0, w1, w2, w3]` constant into `v{reg}` using `v{tmp}`
    /// (`tmp != reg`) and ZERO memory loads!
    fn emit_const_words(&mut self, reg: u8, tmp: u8, words: [u32; 4]) {
        self.emit_splat_u32(reg, words[0]);
        for k in 1..4 {
            if words[k] == words[0] {
                continue;
            }
            if let Some(prev) = (1..k).find(|&j| words[j] == words[k]) {
                writeln!(self.code, "  ins v{}.s[{}], v{}.s[{}]", reg, k, reg, prev).unwrap();
            } else {
                self.emit_splat_u32(tmp, words[k]);
                writeln!(self.code, "  ins v{}.s[{}], v{}.s[0]", reg, k, tmp).unwrap();
            }
        }
    }

    fn emit_instr(&mut self, ins: &IrInstr) {
        match *ins {
            IrInstr::Const { dst, words } => {
                let d = self.dst_reg(dst, SCRATCH0);
                let tmp = if d == SCRATCH0 { SCRATCH1 } else { SCRATCH0 };
                self.emit_const_words(d, tmp, words);
                self.finish_dst(dst, d);
            }
            IrInstr::Mov { dst, src } => {
                if self.locs[dst.0] == self.locs[src.0] {
                    return;
                }
                let s = self.load(src, SCRATCH0);
                self.finish_dst(dst, s);
            }
            IrInstr::InsLane0 { dst, src, lane } => {
                let d = self.load(dst, SCRATCH0);
                let s = self.load(src, SCRATCH1);
                writeln!(self.code, "  ins v{}.s[{}], v{}.s[0]", d, lane, s).unwrap();
                self.finish_dst(dst, d);
            }
            IrInstr::StateLoad { dst, slot } => {
                if slot < self.reg_state_slots {
                    // Register-resident state slot: ZERO memory access!
                    self.finish_dst(dst, slot as u8);
                } else {
                    let mem_idx = slot - self.reg_state_slots;
                    let d = self.dst_reg(dst, SCRATCH0);
                    writeln!(
                        self.code,
                        "  ld1 {{v{}.4s}}, [x{}]",
                        d,
                        Self::ptr_reg(mem_idx)
                    )
                    .unwrap();
                    self.finish_dst(dst, d);
                }
            }
            IrInstr::StateStore { src, slot } => {
                let s = self.load(src, SCRATCH0);
                if slot < self.reg_state_slots {
                    let r = slot as u8;
                    if r != s {
                        writeln!(self.code, "  orr v{}.16b, v{}.16b, v{}.16b", r, s, s).unwrap();
                    }
                } else {
                    let mem_idx = slot - self.reg_state_slots;
                    writeln!(
                        self.code,
                        "  st1 {{v{}.4s}}, [x{}]",
                        s,
                        Self::ptr_reg(mem_idx)
                    )
                    .unwrap();
                }
            }

            IrInstr::FAdd { dst, a, b } => self.emit_bin3("fadd", "4s", dst, a, b),
            IrInstr::FSub { dst, a, b } => self.emit_bin3("fsub", "4s", dst, a, b),
            IrInstr::FMul { dst, a, b } => self.emit_bin3("fmul", "4s", dst, a, b),
            IrInstr::FDiv { dst, a, b } => self.emit_bin3("fdiv", "4s", dst, a, b),
            IrInstr::FMin { dst, a, b } => self.emit_bin3("fmin", "4s", dst, a, b),
            IrInstr::FMax { dst, a, b } => self.emit_bin3("fmax", "4s", dst, a, b),
            IrInstr::IAdd { dst, a, b } => self.emit_bin3("add", "4s", dst, a, b),
            IrInstr::ISub { dst, a, b } => self.emit_bin3("sub", "4s", dst, a, b),
            IrInstr::IMul { dst, a, b } => self.emit_bin3("mul", "4s", dst, a, b),
            IrInstr::IMin { dst, a, b } => self.emit_bin3("smin", "4s", dst, a, b),
            IrInstr::IMax { dst, a, b } => self.emit_bin3("smax", "4s", dst, a, b),
            IrInstr::IShl { dst, a, b } => self.emit_bin3("sshl", "4s", dst, a, b),
            IrInstr::IShr { dst, a, b } => {
                let ra = self.load(a, SCRATCH0);
                let rb = self.load(b, SCRATCH1);
                let d = self.dst_reg(dst, SCRATCH2);
                writeln!(self.code, "  neg v{}.4s, v{}.4s", SCRATCH2, rb).unwrap();
                writeln!(self.code, "  sshl v{}.4s, v{}.4s, v{}.4s", d, ra, SCRATCH2).unwrap();
                self.finish_dst(dst, d);
            }
            IrInstr::IDiv { dst, a, b } => {
                let ra = self.load(a, SCRATCH0);
                let rb = self.load(b, SCRATCH1);
                let d = self.dst_reg(dst, SCRATCH0);
                writeln!(self.code, "  scvtf v{}.4s, v{}.4s", SCRATCH0, ra).unwrap();
                writeln!(self.code, "  scvtf v{}.4s, v{}.4s", SCRATCH1, rb).unwrap();
                writeln!(
                    self.code,
                    "  fdiv v{}.4s, v{}.4s, v{}.4s",
                    SCRATCH0, SCRATCH0, SCRATCH1
                )
                .unwrap();
                writeln!(self.code, "  fcvtzs v{}.4s, v{}.4s", d, SCRATCH0).unwrap();
                self.finish_dst(dst, d);
            }
            IrInstr::BitAnd { dst, a, b } => self.emit_bin3("and", "16b", dst, a, b),
            IrInstr::BitOr { dst, a, b } => self.emit_bin3("orr", "16b", dst, a, b),
            IrInstr::BitXor { dst, a, b } => self.emit_bin3("eor", "16b", dst, a, b),
            IrInstr::FCmpEq { dst, a, b } => self.emit_bin3("fcmeq", "4s", dst, a, b),
            IrInstr::FCmpGt { dst, a, b } => self.emit_bin3("fcmgt", "4s", dst, a, b),
            IrInstr::FCmpGe { dst, a, b } => self.emit_bin3("fcmge", "4s", dst, a, b),
            IrInstr::ICmpEq { dst, a, b } => self.emit_bin3("cmeq", "4s", dst, a, b),
            IrInstr::ICmpGt { dst, a, b } => self.emit_bin3("cmgt", "4s", dst, a, b),
            IrInstr::ICmpGe { dst, a, b } => self.emit_bin3("cmge", "4s", dst, a, b),

            IrInstr::FMla { dst, acc, a, b } => {
                let racc = self.load(acc, SCRATCH0);
                let ra = self.load(a, SCRATCH1);
                let rb = self.load(b, SCRATCH2);
                if racc != SCRATCH0 {
                    writeln!(
                        self.code,
                        "  orr v{}.16b, v{}.16b, v{}.16b",
                        SCRATCH0, racc, racc
                    )
                    .unwrap();
                }
                writeln!(
                    self.code,
                    "  fmla v{}.4s, v{}.4s, v{}.4s",
                    SCRATCH0, ra, rb
                )
                .unwrap();
                self.finish_dst(dst, SCRATCH0);
            }

            IrInstr::FSqrt { dst, src } => self.emit_un2("fsqrt", "4s", dst, src),
            IrInstr::FAbs { dst, src } => self.emit_un2("fabs", "4s", dst, src),
            IrInstr::FNeg { dst, src } => self.emit_un2("fneg", "4s", dst, src),
            IrInstr::FFloor { dst, src } => self.emit_un2("frintm", "4s", dst, src),
            IrInstr::FCeil { dst, src } => self.emit_un2("frintp", "4s", dst, src),
            IrInstr::FRound { dst, src } => self.emit_un2("frintn", "4s", dst, src),
            IrInstr::INeg { dst, src } => self.emit_un2("neg", "4s", dst, src),
            IrInstr::IAbs { dst, src } => self.emit_un2("abs", "4s", dst, src),
            IrInstr::IClz { dst, src } => self.emit_un2("clz", "4s", dst, src),
            IrInstr::BitNot { dst, src } => self.emit_un2("not", "16b", dst, src),
            IrInstr::IntToFloat { dst, src } => self.emit_un2("scvtf", "4s", dst, src),
            IrInstr::FloatToInt { dst, src } => self.emit_un2("fcvtzs", "4s", dst, src),

            IrInstr::IShrImmU { dst, src, shift } => {
                let s = self.load(src, SCRATCH0);
                let d = self.dst_reg(dst, SCRATCH0);
                writeln!(self.code, "  ushr v{}.4s, v{}.4s, #{}", d, s, shift).unwrap();
                self.finish_dst(dst, d);
            }
            IrInstr::IShlImm { dst, src, shift } => {
                let s = self.load(src, SCRATCH0);
                let d = self.dst_reg(dst, SCRATCH0);
                writeln!(self.code, "  shl v{}.4s, v{}.4s, #{}", d, s, shift).unwrap();
                self.finish_dst(dst, d);
            }
            IrInstr::FRsqrt { dst, src } => {
                let s = self.load(src, SCRATCH2);
                let d = self.dst_reg(dst, SCRATCH0);
                writeln!(self.code, "  frsqrte v{}.4s, v{}.4s", SCRATCH0, s).unwrap();
                writeln!(
                    self.code,
                    "  fmul v{}.4s, v{}.4s, v{}.4s",
                    SCRATCH1, SCRATCH0, SCRATCH0
                )
                .unwrap();
                writeln!(
                    self.code,
                    "  frsqrts v{}.4s, v{}.4s, v{}.4s",
                    SCRATCH1, s, SCRATCH1
                )
                .unwrap();
                writeln!(
                    self.code,
                    "  fmul v{}.4s, v{}.4s, v{}.4s",
                    d, SCRATCH0, SCRATCH1
                )
                .unwrap();
                self.finish_dst(dst, d);
            }
            IrInstr::FRcp { dst, src } => {
                let s = self.load(src, SCRATCH2);
                let d = self.dst_reg(dst, SCRATCH0);
                writeln!(self.code, "  frecpe v{}.4s, v{}.4s", SCRATCH0, s).unwrap();
                writeln!(
                    self.code,
                    "  frecps v{}.4s, v{}.4s, v{}.4s",
                    SCRATCH1, s, SCRATCH0
                )
                .unwrap();
                writeln!(
                    self.code,
                    "  fmul v{}.4s, v{}.4s, v{}.4s",
                    d, SCRATCH0, SCRATCH1
                )
                .unwrap();
                self.finish_dst(dst, d);
            }
            IrInstr::IPopcount { dst, src } => {
                let s = self.load(src, SCRATCH0);
                let d = self.dst_reg(dst, SCRATCH0);
                writeln!(self.code, "  cnt v{}.16b, v{}.16b", SCRATCH0, s).unwrap();
                writeln!(self.code, "  uaddlp v{}.8h, v{}.16b", SCRATCH0, SCRATCH0).unwrap();
                writeln!(self.code, "  uaddlp v{}.4s, v{}.8h", d, SCRATCH0).unwrap();
                self.finish_dst(dst, d);
            }

            IrInstr::FSum { dst, src } => {
                let s = self.load(src, SCRATCH0);
                let d = self.dst_reg(dst, SCRATCH0);
                writeln!(self.code, "  faddp v{}.4s, v{}.4s, v{}.4s", SCRATCH0, s, s).unwrap();
                writeln!(
                    self.code,
                    "  faddp v{}.4s, v{}.4s, v{}.4s",
                    d, SCRATCH0, SCRATCH0
                )
                .unwrap();
                self.finish_dst(dst, d);
            }
            IrInstr::FMinLane { dst, src } => self.emit_across("fminv", dst, src),
            IrInstr::FMaxLane { dst, src } => self.emit_across("fmaxv", dst, src),
            IrInstr::ISum { dst, src } => self.emit_across("addv", dst, src),
            IrInstr::IMinLane { dst, src } => self.emit_across("sminv", dst, src),
            IrInstr::IMaxLane { dst, src } => self.emit_across("smaxv", dst, src),
            IrInstr::AnyMask { dst, src } => self.emit_across("umaxv", dst, src),
            IrInstr::AllMask { dst, src } => self.emit_across("uminv", dst, src),

            IrInstr::Select { dst, mask, a, b } => {
                let rm = self.load(mask, SCRATCH0);
                if rm != SCRATCH0 {
                    writeln!(
                        self.code,
                        "  orr v{}.16b, v{}.16b, v{}.16b",
                        SCRATCH0, rm, rm
                    )
                    .unwrap();
                }
                let ra = self.load(a, SCRATCH1);
                let rb = self.load(b, SCRATCH2);
                writeln!(
                    self.code,
                    "  bsl v{}.16b, v{}.16b, v{}.16b",
                    SCRATCH0, ra, rb
                )
                .unwrap();
                self.finish_dst(dst, SCRATCH0);
            }

            IrInstr::Swizzle { dst, src, lanes } => {
                if lanes[0] == lanes[1] && lanes[1] == lanes[2] && lanes[2] == lanes[3] {
                    let s = self.load(src, SCRATCH0);
                    let d = self.dst_reg(dst, SCRATCH1);
                    writeln!(self.code, "  dup v{}.4s, v{}.s[{}]", d, s, lanes[0]).unwrap();
                    self.finish_dst(dst, d);
                } else if lanes == [1, 2, 3, 0] {
                    let s = self.load(src, SCRATCH0);
                    let d = self.dst_reg(dst, SCRATCH1);
                    writeln!(self.code, "  ext v{}.16b, v{}.16b, v{}.16b, #4", d, s, s).unwrap();
                    self.finish_dst(dst, d);
                } else if lanes == [2, 3, 0, 1] {
                    let s = self.load(src, SCRATCH0);
                    let d = self.dst_reg(dst, SCRATCH1);
                    writeln!(self.code, "  ext v{}.16b, v{}.16b, v{}.16b, #8", d, s, s).unwrap();
                    self.finish_dst(dst, d);
                } else if lanes == [3, 0, 1, 2] {
                    let s = self.load(src, SCRATCH0);
                    let d = self.dst_reg(dst, SCRATCH1);
                    writeln!(self.code, "  ext v{}.16b, v{}.16b, v{}.16b, #12", d, s, s).unwrap();
                    self.finish_dst(dst, d);
                } else if lanes == [1, 0, 3, 2] {
                    let s = self.load(src, SCRATCH0);
                    let d = self.dst_reg(dst, SCRATCH1);
                    writeln!(self.code, "  rev64 v{}.4s, v{}.4s", d, s).unwrap();
                    self.finish_dst(dst, d);
                } else if lanes == [3, 2, 1, 0] {
                    let s = self.load(src, SCRATCH0);
                    let d = self.dst_reg(dst, SCRATCH1);
                    writeln!(self.code, "  rev64 v{}.4s, v{}.4s", SCRATCH1, s).unwrap();
                    writeln!(
                        self.code,
                        "  ext v{}.16b, v{}.16b, v{}.16b, #8",
                        d, SCRATCH1, SCRATCH1
                    )
                    .unwrap();
                    self.finish_dst(dst, d);
                } else {
                    // Materialize TBL index mask in SCRATCH2 using SCRATCH1 BEFORE loading src into SCRATCH0!
                    let tbl_words = lane_indices_to_tbl_words(lanes);
                    self.emit_const_words(SCRATCH2, SCRATCH1, tbl_words);
                    let s = self.load(src, SCRATCH0);
                    let d = self.dst_reg(dst, SCRATCH1);
                    writeln!(
                        self.code,
                        "  tbl v{}.16b, {{v{}.16b}}, v{}.16b",
                        d, s, SCRATCH2
                    )
                    .unwrap();
                    self.finish_dst(dst, d);
                }
            }
            IrInstr::Shuffle2 { dst, a, b, indices } => {
                // Materialize TBL index mask into SCRATCH2 FIRST (using SCRATCH0 as temp),
                // then stage a -> SCRATCH0 and b -> SCRATCH1!
                let tbl_words = lane_indices_to_tbl_words(indices);
                self.emit_const_words(SCRATCH2, SCRATCH0, tbl_words);
                let ra = self.load(a, SCRATCH0);
                if ra != SCRATCH0 {
                    writeln!(
                        self.code,
                        "  orr v{}.16b, v{}.16b, v{}.16b",
                        SCRATCH0, ra, ra
                    )
                    .unwrap();
                }
                let rb = self.load(b, SCRATCH1);
                if rb != SCRATCH1 {
                    writeln!(
                        self.code,
                        "  orr v{}.16b, v{}.16b, v{}.16b",
                        SCRATCH1, rb, rb
                    )
                    .unwrap();
                }
                let d = self.dst_reg(dst, SCRATCH2);
                writeln!(
                    self.code,
                    "  tbl v{}.16b, {{v{}.16b, v{}.16b}}, v{}.16b",
                    d, SCRATCH0, SCRATCH1, SCRATCH2
                )
                .unwrap();
                self.finish_dst(dst, d);
            }

            IrInstr::Emit { src } => {
                let s = self.load(src, SCRATCH0);
                writeln!(self.code, "  st1 {{v{}.4s}}, [x0], #16", s).unwrap();
            }
        }
    }

    fn emit_bin3(&mut self, op: &str, arr: &str, dst: VReg, a: VReg, b: VReg) {
        let ra = self.load(a, SCRATCH0);
        let rb = self.load(b, SCRATCH1);
        let d = self.dst_reg(dst, SCRATCH0);
        writeln!(
            self.code,
            "  {} v{}.{}, v{}.{}, v{}.{}",
            op, d, arr, ra, arr, rb, arr
        )
        .unwrap();
        self.finish_dst(dst, d);
    }

    fn emit_un2(&mut self, op: &str, arr: &str, dst: VReg, src: VReg) {
        let s = self.load(src, SCRATCH0);
        let d = self.dst_reg(dst, SCRATCH0);
        writeln!(self.code, "  {} v{}.{}, v{}.{}", op, d, arr, s, arr).unwrap();
        self.finish_dst(dst, d);
    }

    fn emit_across(&mut self, op: &str, dst: VReg, src: VReg) {
        let s = self.load(src, SCRATCH0);
        let d = self.dst_reg(dst, SCRATCH0);
        writeln!(self.code, "  {} s{}, v{}.4s", op, SCRATCH0, s).unwrap();
        writeln!(self.code, "  dup v{}.4s, v{}.s[0]", d, SCRATCH0).unwrap();
        self.finish_dst(dst, d);
    }
}

/// Checks whether a 32-bit IEEE-754 float word is exactly encodable as an ARM64 NEON `fmov.4s`
/// 8-bit floating-point immediate: `(-1)^s * (16 + m)/16 * 2^e` for `e in -3..=4, m in 0..=15`.
fn encode_neon_fmov_imm(bits: u32) -> Option<String> {
    let f = f32::from_bits(bits);
    if !f.is_finite() || f == 0.0 {
        return None;
    }
    for sign in [1.0f32, -1.0f32] {
        for exp in -3i32..=4i32 {
            for mant in 0u32..16u32 {
                let candidate = sign * ((16 + mant) as f32 / 16.0) * (2.0f32).powi(exp);
                if candidate.to_bits() == bits {
                    let s = format!("{}", candidate);
                    return Some(if s.contains('.') {
                        s
                    } else {
                        format!("{}.0", s)
                    });
                }
            }
        }
    }
    None
}

fn lane_indices_to_tbl_words(lanes: [u8; 4]) -> [u32; 4] {
    let mut words = [0u32; 4];
    for (k, &lane) in lanes.iter().enumerate() {
        let base = (lane as u32) * 4;
        words[k] = base | ((base + 1) << 8) | ((base + 2) << 16) | ((base + 3) << 24);
    }
    words
}
