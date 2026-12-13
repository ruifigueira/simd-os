use std::collections::HashMap;

use crate::CompileError;
use crate::ast::{AssignOp, BinOp, EntryKind, UnaryOp};
use crate::types::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VReg(pub usize);

pub const SLOT_PC: usize = 0;
pub const SLOT_RET: usize = 1;
pub const SLOT_ALIVE: usize = 2;
pub const SLOT_PARAMS_BASE: usize = 3;

#[derive(Debug, Clone)]
pub struct EmitSite {
    pub ty: Ty,
    pub val_slot: usize,
    pub flag_slot: usize,
}

#[derive(Debug, Clone)]
pub struct IrFunction {
    pub entry_kind: EntryKind,
    pub symbol: String,
    pub param_regs: Vec<VReg>,
    pub param_types: Vec<Ty>,
    pub return_type: Ty,
    pub return_reg: VReg,
    pub emit_types: Vec<Ty>,
    pub has_dynamic_emit: bool,
    /// When true, all loops use 100% branchless SIMD-PC state-machine control flow!
    pub uses_simd_pc: bool,
    pub num_state_slots: usize,
    pub simd_pc_emits: Vec<EmitSite>,
    pub num_vregs: usize,
    pub instrs: Vec<IrInstr>,
}

/// 100% straight-line pure-SIMD IR — ZERO branches, ZERO labels, ZERO scalar ops!
#[derive(Debug, Clone)]
pub enum IrInstr {
    // Constants (4 x 32-bit raw words)
    Const { dst: VReg, words: [u32; 4] },
    // Register move
    Mov { dst: VReg, src: VReg },
    // Insert lane 0 of src into lane `lane` of dst
    InsLane0 { dst: VReg, src: VReg, lane: u8 },

    // Persistent SIMD state load/store (for SIMD-PC control flow: ldr/str qN, [x1, #off])
    StateLoad { dst: VReg, slot: usize },
    StateStore { src: VReg, slot: usize },

    // Float ops
    FAdd { dst: VReg, a: VReg, b: VReg },
    FSub { dst: VReg, a: VReg, b: VReg },
    FMul { dst: VReg, a: VReg, b: VReg },
    FDiv { dst: VReg, a: VReg, b: VReg },
    FMla { dst: VReg, acc: VReg, a: VReg, b: VReg },
    FSqrt { dst: VReg, src: VReg },
    FRsqrt { dst: VReg, src: VReg },
    FRcp { dst: VReg, src: VReg },
    FAbs { dst: VReg, src: VReg },
    FNeg { dst: VReg, src: VReg },
    FMin { dst: VReg, a: VReg, b: VReg },
    FMax { dst: VReg, a: VReg, b: VReg },
    FFloor { dst: VReg, src: VReg },
    FCeil { dst: VReg, src: VReg },
    FRound { dst: VReg, src: VReg },
    FSum { dst: VReg, src: VReg },
    FMinLane { dst: VReg, src: VReg },
    FMaxLane { dst: VReg, src: VReg },

    // Integer ops
    IAdd { dst: VReg, a: VReg, b: VReg },
    ISub { dst: VReg, a: VReg, b: VReg },
    IMul { dst: VReg, a: VReg, b: VReg },
    IDiv { dst: VReg, a: VReg, b: VReg },
    INeg { dst: VReg, src: VReg },
    IAbs { dst: VReg, src: VReg },
    IMin { dst: VReg, a: VReg, b: VReg },
    IMax { dst: VReg, a: VReg, b: VReg },
    IShl { dst: VReg, a: VReg, b: VReg },
    IShr { dst: VReg, a: VReg, b: VReg },
    IShrImmU { dst: VReg, src: VReg, shift: u8 },
    IShlImm { dst: VReg, src: VReg, shift: u8 },
    ISum { dst: VReg, src: VReg },
    IMinLane { dst: VReg, src: VReg },
    IMaxLane { dst: VReg, src: VReg },
    IPopcount { dst: VReg, src: VReg },
    IClz { dst: VReg, src: VReg },

    // Bitwise / Mask / Pure-SIMD Control ops
    BitAnd { dst: VReg, a: VReg, b: VReg },
    BitOr { dst: VReg, a: VReg, b: VReg },
    BitXor { dst: VReg, a: VReg, b: VReg },
    BitNot { dst: VReg, src: VReg },
    Select { dst: VReg, mask: VReg, a: VReg, b: VReg },
    AnyMask { dst: VReg, src: VReg },
    AllMask { dst: VReg, src: VReg },

    // Comparisons (producing mask4)
    FCmpEq { dst: VReg, a: VReg, b: VReg },
    FCmpGt { dst: VReg, a: VReg, b: VReg },
    FCmpGe { dst: VReg, a: VReg, b: VReg },
    ICmpEq { dst: VReg, a: VReg, b: VReg },
    ICmpGt { dst: VReg, a: VReg, b: VReg },
    ICmpGe { dst: VReg, a: VReg, b: VReg },

    // Conversions
    IntToFloat { dst: VReg, src: VReg },
    FloatToInt { dst: VReg, src: VReg },

    // Shuffles / Swizzles
    Swizzle { dst: VReg, src: VReg, lanes: [u8; 4] },
    Shuffle2 { dst: VReg, a: VReg, b: VReg, indices: [u8; 4] },

    // Direct stream emit (used in straight-line non-SIMD-PC mode): st1 {src.4s}, [x0], #16
    Emit { src: VReg },
}

fn block_has_while(b: &TypedBlock) -> bool {
    for s in &b.stmts {
        if stmt_has_while(s) {
            return true;
        }
    }
    b.tail_expr.as_deref().is_some_and(expr_has_while)
}

fn stmt_has_while(s: &TypedStmt) -> bool {
    match s {
        TypedStmt::While { .. } => true,
        TypedStmt::Let { value, .. }
        | TypedStmt::Assign { value, .. }
        | TypedStmt::Emit { value, .. }
        | TypedStmt::Return { value } => expr_has_while(value),
        TypedStmt::Expr { expr } => expr_has_while(expr),
        TypedStmt::If {
            cond,
            then_block,
            else_block,
        } => {
            expr_has_while(cond)
                || block_has_while(then_block)
                || else_block.as_ref().is_some_and(block_has_while)
        }
        TypedStmt::Repeat { body, .. } => block_has_while(body),
        TypedStmt::Break | TypedStmt::Continue => false,
    }
}

fn expr_has_while(e: &TypedExpr) -> bool {
    match &e.kind {
        TypedExprKind::IntLit(_)
        | TypedExprKind::FloatLit(_)
        | TypedExprKind::BoolLit(_)
        | TypedExprKind::Var(_) => false,
        TypedExprKind::VecLit(es) => es.iter().any(expr_has_while),
        TypedExprKind::Unary { expr, .. } | TypedExprKind::Swizzle { expr, .. } => {
            expr_has_while(expr)
        }
        TypedExprKind::Binary { lhs, rhs, .. } => expr_has_while(lhs) || expr_has_while(rhs),
        TypedExprKind::Builtin { args, .. } => args.iter().any(expr_has_while),
        TypedExprKind::IfExpr {
            cond,
            then_block,
            else_block,
        } => expr_has_while(cond) || block_has_while(then_block) || block_has_while(else_block),
        TypedExprKind::InlineCall { params, body, .. } => {
            params.iter().any(|(_, _, pe)| expr_has_while(pe)) || block_has_while(body)
        }
    }
}

fn expr_mentions_var(e: &TypedExpr, target: &str) -> bool {
    match &e.kind {
        TypedExprKind::Var(n) => n == target,
        TypedExprKind::IntLit(_) | TypedExprKind::FloatLit(_) | TypedExprKind::BoolLit(_) => false,
        TypedExprKind::VecLit(es) => es.iter().any(|x| expr_mentions_var(x, target)),
        TypedExprKind::Unary { expr, .. } | TypedExprKind::Swizzle { expr, .. } => {
            expr_mentions_var(expr, target)
        }
        TypedExprKind::Binary { lhs, rhs, .. } => {
            expr_mentions_var(lhs, target) || expr_mentions_var(rhs, target)
        }
        TypedExprKind::Builtin { args, .. } => args.iter().any(|x| expr_mentions_var(x, target)),
        TypedExprKind::IfExpr {
            cond,
            then_block,
            else_block,
        } => {
            expr_mentions_var(cond, target)
                || block_mentions_var(then_block, target)
                || block_mentions_var(else_block, target)
        }
        TypedExprKind::InlineCall { params, .. } => {
            // Callee body has isolated scopes (only top-level consts visible, which already have slots)
            params.iter().any(|(_, _, pe)| expr_mentions_var(pe, target))
        }
    }
}

fn stmt_mentions_var(s: &TypedStmt, target: &str) -> bool {
    match s {
        TypedStmt::Let { value, .. }
        | TypedStmt::Emit { value, .. }
        | TypedStmt::Return { value } => expr_mentions_var(value, target),
        TypedStmt::Assign { name, value, .. } => name == target || expr_mentions_var(value, target),
        TypedStmt::Expr { expr } => expr_mentions_var(expr, target),
        TypedStmt::If {
            cond,
            then_block,
            else_block,
        } => {
            expr_mentions_var(cond, target)
                || block_mentions_var(then_block, target)
                || else_block
                    .as_ref()
                    .is_some_and(|b| block_mentions_var(b, target))
        }
        TypedStmt::While { cond, body } => {
            expr_mentions_var(cond, target) || block_mentions_var(body, target)
        }
        TypedStmt::Repeat { body, .. } => block_mentions_var(body, target),
        TypedStmt::Break | TypedStmt::Continue => false,
    }
}

fn block_mentions_var(b: &TypedBlock, target: &str) -> bool {
    for s in &b.stmts {
        if stmt_mentions_var(s, target) {
            return true;
        }
        // If shadowed by a later `let target = ...`, stop checking for outer target
        if let TypedStmt::Let { name, .. } = s {
            if name == target {
                return false;
            }
        }
    }
    b.tail_expr
        .as_deref()
        .is_some_and(|e| expr_mentions_var(e, target))
}

fn var_crosses_while_in_block(stmts: &[TypedStmt], tail: Option<&TypedExpr>, idx: usize, name: &str) -> bool {
    let mut seen_while = false;
    for s in &stmts[idx + 1..] {
        if stmt_has_while(s) {
            seen_while = true;
        }
        if seen_while && stmt_mentions_var(s, name) {
            return true;
        }
        if let TypedStmt::Let { name: n, .. } = s {
            if n == name {
                return false;
            }
        }
    }
    if let Some(te) = tail {
        if seen_while || expr_has_while(te) {
            return expr_mentions_var(te, name);
        }
    }
    false
}

#[derive(Debug, Clone, Copy)]
enum Binding {
    Reg(VReg),
    Slot(usize),
}

struct ReturnFrame {
    ret_loc: Binding,
    alive_loc: Binding,
    used_return: bool,
}

struct LoopFrame {
    not_broken_slot: usize,
    iter_mask_loc: Binding,
}

pub fn lower(prog: &TypedProgram) -> Result<IrFunction, CompileError> {
    let uses_simd_pc = block_has_while(&prog.body)
        || prog.consts.iter().any(|c| expr_has_while(&c.value));

    let symbol = match prog.entry_kind {
        EntryKind::Main => "_simdos_main",
        EntryKind::Field => "_simdos_field",
        EntryKind::Rgb4 => "_simdos_rgb4",
        EntryKind::Shader => "_simdos_shader",
        EntryKind::Audio => "_simdos_audio",
    }
    .to_string();

    if uses_simd_pc {
        lower_simd_pc(prog, symbol)
    } else {
        lower_direct(prog, symbol)
    }
}

fn lower_direct(prog: &TypedProgram, symbol: String) -> Result<IrFunction, CompileError> {
    let mut b = Builder::new(false);

    let mut param_regs = Vec::new();
    let mut param_types = Vec::new();
    for (_, ty) in &prog.params {
        param_regs.push(b.fresh());
        param_types.push(*ty);
    }

    for c in &prog.consts {
        let v = b.lower_expr(&c.value);
        b.consts.insert(c.name.clone(), Binding::Reg(v));
    }

    b.scopes.push(HashMap::new());
    for ((name, _), &reg) in prog.params.iter().zip(param_regs.iter()) {
        b.scopes
            .last_mut()
            .unwrap()
            .insert(name.clone(), Binding::Reg(reg));
    }

    let ret_val = b.fresh();
    let zero = b.const_words([0, 0, 0, 0]);
    b.emit_instr(IrInstr::Mov {
        dst: ret_val,
        src: zero,
    });
    let alive = b.const_words([0xFFFF_FFFF; 4]);
    b.return_frames.push(ReturnFrame {
        ret_loc: Binding::Reg(ret_val),
        alive_loc: Binding::Reg(alive),
        used_return: false,
    });

    let tail = b.lower_block(&prog.body);
    let frame = b.return_frames.pop().unwrap();
    b.scopes.pop();

    let final_ret = match (tail, frame.used_return) {
        (Some(t), false) => t,
        (Some(t), true) => {
            let alive_v = b.read_binding(frame.alive_loc);
            let old_ret = b.read_binding(frame.ret_loc);
            let out = b.fresh();
            b.emit_instr(IrInstr::Select {
                dst: out,
                mask: alive_v,
                a: t,
                b: old_ret,
            });
            out
        }
        (None, _) => b.read_binding(frame.ret_loc),
    };

    Ok(IrFunction {
        entry_kind: prog.entry_kind,
        symbol,
        param_regs,
        param_types,
        return_type: prog.return_ty,
        return_reg: final_ret,
        emit_types: b.emit_types,
        has_dynamic_emit: false,
        uses_simd_pc: false,
        num_state_slots: 0,
        simd_pc_emits: Vec::new(),
        num_vregs: b.next_vreg,
        instrs: b.instrs,
    })
}

fn lower_simd_pc(prog: &TypedProgram, symbol: String) -> Result<IrFunction, CompileError> {
    let mut b = Builder::new(true);
    // Reserve fixed slots: 0=PC, 1=RET, 2=ALIVE, 3..3+params=PARAMS
    b.next_slot = SLOT_PARAMS_BASE + prog.params.len();

    let mut param_types = Vec::new();
    for (_, ty) in &prog.params {
        param_types.push(*ty);
    }

    // Reserve placeholder prefix to zero all emit flags on every tick (patched after lowering)
    b.start_bb(0);

    // Top-level consts initialized in BB 0
    for c in &prog.consts {
        let slot = b.alloc_slot();
        let v = b.lower_expr(&c.value);
        b.masked_write_slot(slot, v);
        b.consts.insert(c.name.clone(), Binding::Slot(slot));
    }

    // Bind entry parameters to their pre-populated state slots
    b.scopes.push(HashMap::new());
    for (idx, (name, _)) in prog.params.iter().enumerate() {
        b.scopes
            .last_mut()
            .unwrap()
            .insert(name.clone(), Binding::Slot(SLOT_PARAMS_BASE + idx));
    }

    b.return_frames.push(ReturnFrame {
        ret_loc: Binding::Slot(SLOT_RET),
        alive_loc: Binding::Slot(SLOT_ALIVE),
        used_return: true, // Always respect SLOT_ALIVE in SIMD-PC mode
    });

    let tail = b.lower_block(&prog.body);
    let _frame = b.return_frames.pop().unwrap();
    b.scopes.pop();

    // Write tail expression into SLOT_RET if active & alive
    if let Some(t) = tail {
        let eff = b.effective_mask().unwrap();
        b.write_slot_with_mask(SLOT_RET, t, eff);
    }

    // Transition final block -> PC_DONE (-1 = 0xFFFFFFFF)
    let done_pc = b.const_words([0xFFFF_FFFF; 4]);
    let bb_mask = b.cur_bb_mask.unwrap();
    b.write_slot_with_mask(SLOT_PC, done_pc, bb_mask);

    // Prepend zeroing of all emit flag slots at start of tick
    if !b.simd_pc_emits.is_empty() {
        let mut prefix = Vec::with_capacity(b.simd_pc_emits.len() + 1);
        let z = b.fresh();
        prefix.push(IrInstr::Const {
            dst: z,
            words: [0, 0, 0, 0],
        });
        for site in &b.simd_pc_emits {
            prefix.push(IrInstr::StateStore {
                src: z,
                slot: site.flag_slot,
            });
        }
        prefix.extend(b.instrs);
        b.instrs = prefix;
    }

    // Also return SLOT_RET in v0
    let ret_v = b.fresh();
    b.emit_instr(IrInstr::StateLoad {
        dst: ret_v,
        slot: SLOT_RET,
    });

    if b.next_slot > 3800 {
        return Err(CompileError::new(
            format!(
                "program requires {} persistent SIMD state slots (max 3800)",
                b.next_slot
            ),
            None,
        ));
    }

    Ok(IrFunction {
        entry_kind: prog.entry_kind,
        symbol,
        param_regs: Vec::new(), // Passed via state buffer [x1]
        param_types,
        return_type: prog.return_ty,
        return_reg: ret_v,
        emit_types: b.emit_types,
        has_dynamic_emit: true,
        uses_simd_pc: true,
        num_state_slots: b.next_slot,
        simd_pc_emits: b.simd_pc_emits,
        num_vregs: b.next_vreg,
        instrs: b.instrs,
    })
}

struct Builder {
    simd_pc: bool,
    next_vreg: usize,
    next_slot: usize,
    next_bb: i32,
    cur_bb_mask: Option<VReg>,
    instrs: Vec<IrInstr>,
    consts: HashMap<String, Binding>,
    scopes: Vec<HashMap<String, Binding>>,
    emit_types: Vec<Ty>,
    simd_pc_emits: Vec<EmitSite>,
    active_mask: Option<VReg>,
    return_frames: Vec<ReturnFrame>,
    loop_frames: Vec<LoopFrame>,
}

impl Builder {
    fn new(simd_pc: bool) -> Self {
        Self {
            simd_pc,
            next_vreg: 0,
            next_slot: 0,
            next_bb: 1,
            cur_bb_mask: None,
            instrs: Vec::new(),
            consts: HashMap::new(),
            scopes: Vec::new(),
            emit_types: Vec::new(),
            simd_pc_emits: Vec::new(),
            active_mask: None,
            return_frames: Vec::new(),
            loop_frames: Vec::new(),
        }
    }

    fn fresh(&mut self) -> VReg {
        let r = VReg(self.next_vreg);
        self.next_vreg += 1;
        r
    }

    fn alloc_slot(&mut self) -> usize {
        let s = self.next_slot;
        self.next_slot += 1;
        s
    }

    fn alloc_bb(&mut self) -> i32 {
        let id = self.next_bb;
        self.next_bb += 1;
        id
    }

    fn emit_instr(&mut self, ins: IrInstr) {
        self.instrs.push(ins);
    }

    fn const_words(&mut self, words: [u32; 4]) -> VReg {
        let dst = self.fresh();
        self.emit_instr(IrInstr::Const { dst, words });
        dst
    }

    fn const_f32(&mut self, v: f32) -> VReg {
        let w = v.to_bits();
        self.const_words([w, w, w, w])
    }

    fn const_i32(&mut self, v: i32) -> VReg {
        let w = v as u32;
        self.const_words([w, w, w, w])
    }

    fn load_slot(&mut self, slot: usize) -> VReg {
        let dst = self.fresh();
        self.emit_instr(IrInstr::StateLoad { dst, slot });
        dst
    }

    fn store_slot(&mut self, slot: usize, src: VReg) {
        self.emit_instr(IrInstr::StateStore { src, slot });
    }

    fn write_slot_with_mask(&mut self, slot: usize, val: VReg, mask: VReg) {
        let old = self.load_slot(slot);
        let blended = self.fresh();
        self.emit_instr(IrInstr::Select {
            dst: blended,
            mask,
            a: val,
            b: old,
        });
        self.store_slot(slot, blended);
    }

    fn masked_write_slot(&mut self, slot: usize, val: VReg) {
        if let Some(m) = self.effective_mask() {
            self.write_slot_with_mask(slot, val, m);
        } else {
            self.store_slot(slot, val);
        }
    }

    fn start_bb(&mut self, bb_id: i32) -> VReg {
        let pc = self.load_slot(SLOT_PC);
        let id_v = self.const_i32(bb_id);
        let eq = self.fresh();
        self.emit_instr(IrInstr::ICmpEq {
            dst: eq,
            a: pc,
            b: id_v,
        });
        self.cur_bb_mask = Some(eq);
        eq
    }

    fn read_binding(&mut self, loc: Binding) -> VReg {
        match loc {
            Binding::Reg(r) => r,
            Binding::Slot(s) => self.load_slot(s),
        }
    }

    fn write_binding(&mut self, loc: Binding, val: VReg, mask: Option<VReg>) {
        match (loc, mask) {
            (Binding::Reg(dst), None) => {
                self.emit_instr(IrInstr::Mov { dst, src: val });
            }
            (Binding::Reg(dst), Some(m)) => {
                let blended = self.fresh();
                self.emit_instr(IrInstr::Select {
                    dst: blended,
                    mask: m,
                    a: val,
                    b: dst,
                });
                self.emit_instr(IrInstr::Mov { dst, src: blended });
            }
            (Binding::Slot(s), None) => {
                self.store_slot(s, val);
            }
            (Binding::Slot(s), Some(m)) => {
                self.write_slot_with_mask(s, val, m);
            }
        }
    }

    fn lookup_var(&self, name: &str) -> Binding {
        for s in self.scopes.iter().rev() {
            if let Some(&loc) = s.get(name) {
                return loc;
            }
        }
        *self
            .consts
            .get(name)
            .unwrap_or_else(|| panic!("ICE: unknown variable '{}'", name))
    }

    fn combine_opt(&mut self, a: Option<VReg>, b: Option<VReg>) -> Option<VReg> {
        match (a, b) {
            (None, None) => None,
            (Some(x), None) | (None, Some(x)) => Some(x),
            (Some(x), Some(y)) => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::BitAnd { dst, a: x, b: y });
                Some(dst)
            }
        }
    }

    fn combine_mask(&mut self, outer: Option<VReg>, cond: VReg) -> VReg {
        match outer {
            None => cond,
            Some(m) => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::BitAnd { dst, a: m, b: cond });
                dst
            }
        }
    }

    fn effective_mask(&mut self) -> Option<VReg> {
        let mut m = self.cur_bb_mask;
        m = self.combine_opt(m, self.active_mask);
        if let Some(frame) = self.return_frames.last() {
            if frame.used_return {
                let alive_loc = frame.alive_loc;
                let alive = self.read_binding(alive_loc);
                m = self.combine_opt(m, Some(alive));
            }
        }
        if let Some(lf) = self.loop_frames.last() {
            let iter_loc = lf.iter_mask_loc;
            let iter_m = self.read_binding(iter_loc);
            m = self.combine_opt(m, Some(iter_m));
        }
        m
    }

    fn lower_block(&mut self, block: &TypedBlock) -> Option<VReg> {
        self.scopes.push(HashMap::new());
        for (i, s) in block.stmts.iter().enumerate() {
            let needs_slot = if self.simd_pc {
                if let TypedStmt::Let { name, .. } = s {
                    var_crosses_while_in_block(&block.stmts, block.tail_expr.as_deref(), i, name)
                } else {
                    false
                }
            } else {
                false
            };
            self.lower_stmt(s, needs_slot);
        }
        let tail = block.tail_expr.as_ref().map(|e| self.lower_expr(e));
        self.scopes.pop();
        tail
    }

    fn lower_stmt(&mut self, stmt: &TypedStmt, let_needs_slot: bool) {
        match stmt {
            TypedStmt::Let { name, value, .. } => {
                let v = self.lower_expr(value);
                if self.simd_pc && let_needs_slot {
                    let slot = self.alloc_slot();
                    let m = self.cur_bb_mask.unwrap();
                    self.write_slot_with_mask(slot, v, m);
                    self.scopes
                        .last_mut()
                        .unwrap()
                        .insert(name.clone(), Binding::Slot(slot));
                } else {
                    let var_reg = self.fresh();
                    self.emit_instr(IrInstr::Mov {
                        dst: var_reg,
                        src: v,
                    });
                    self.scopes
                        .last_mut()
                        .unwrap()
                        .insert(name.clone(), Binding::Reg(var_reg));
                }
            }
            TypedStmt::Assign {
                name,
                ty,
                op,
                value,
            } => {
                let loc = self.lookup_var(name);
                let rhs = self.lower_expr(value);
                let cur_val = self.read_binding(loc);
                let new_val = match op {
                    AssignOp::Set => rhs,
                    AssignOp::Add => self.emit_arith(*ty, BinOp::Add, cur_val, rhs),
                    AssignOp::Sub => self.emit_arith(*ty, BinOp::Sub, cur_val, rhs),
                    AssignOp::Mul => self.emit_arith(*ty, BinOp::Mul, cur_val, rhs),
                    AssignOp::Div => self.emit_arith(*ty, BinOp::Div, cur_val, rhs),
                };
                let eff = self.effective_mask();
                self.write_binding(loc, new_val, eff);
            }
            TypedStmt::If {
                cond,
                then_block,
                else_block,
            } => {
                let c = self.lower_expr(cond);
                let has_inner_while = self.simd_pc
                    && (block_has_while(then_block)
                        || else_block.as_ref().is_some_and(block_has_while));

                if has_inner_while {
                    // Persist outer, then, and else masks across SIMD-PC ticks!
                    let outer_slot = self.alloc_slot();
                    let then_slot = self.alloc_slot();
                    let else_slot = self.alloc_slot();
                    let bb_m = self.cur_bb_mask.unwrap();

                    let outer_v = self
                        .active_mask
                        .unwrap_or_else(|| self.const_words([0xFFFF_FFFF; 4]));
                    self.write_slot_with_mask(outer_slot, outer_v, bb_m);

                    let then_v = self.combine_mask(self.active_mask, c);
                    self.write_slot_with_mask(then_slot, then_v, bb_m);

                    let not_c = self.fresh();
                    self.emit_instr(IrInstr::BitNot { dst: not_c, src: c });
                    let else_v = self.combine_mask(self.active_mask, not_c);
                    self.write_slot_with_mask(else_slot, else_v, bb_m);

                    let loaded_then = self.load_slot(then_slot);
                    self.active_mask = Some(loaded_then);
                    let _ = self.lower_block(then_block);

                    if let Some(eb) = else_block {
                        let loaded_else = self.load_slot(else_slot);
                        self.active_mask = Some(loaded_else);
                        let _ = self.lower_block(eb);
                    }

                    let restored_outer = self.load_slot(outer_slot);
                    self.active_mask = Some(restored_outer);
                } else {
                    let outer = self.active_mask;
                    let then_mask = self.combine_mask(outer, c);
                    self.active_mask = Some(then_mask);
                    let _ = self.lower_block(then_block);

                    if let Some(eb) = else_block {
                        let not_c = self.fresh();
                        self.emit_instr(IrInstr::BitNot { dst: not_c, src: c });
                        let else_mask = self.combine_mask(outer, not_c);
                        self.active_mask = Some(else_mask);
                        let _ = self.lower_block(eb);
                    }
                    self.active_mask = outer;
                }
            }
            TypedStmt::While { cond, body } => {
                // 100% BRANCHLESS SIMD-PC CONTROL FLOW!
                assert!(self.simd_pc, "ICE: While requires SIMD-PC mode");
                let prev_bb_mask = self.cur_bb_mask.unwrap();

                // Save outer active mask ONLY if inside a predicated block (top-level is always all-true!)
                let outer_slot = if let Some(outer_v) = self.active_mask {
                    let s = self.alloc_slot();
                    self.write_slot_with_mask(s, outer_v, prev_bb_mask);
                    Some(s)
                } else {
                    None
                };
                let not_broken_slot = self.alloc_slot();

                let all_true = self.const_words([0xFFFF_FFFF; 4]);
                self.write_slot_with_mask(not_broken_slot, all_true, prev_bb_mask);

                let bb_loop = self.alloc_bb();
                let bb_after = self.alloc_bb();

                // Transition predecessor BB -> bb_loop (pure NEON bsl.16b!)
                let bb_loop_v = self.const_i32(bb_loop);
                self.write_slot_with_mask(SLOT_PC, bb_loop_v, prev_bb_mask);

                let nested_while = block_has_while(body) || expr_has_while(cond);

                if !nested_while {
                    // Leaf while: single pure-SIMD block bb_loop!
                    let in_loop_bb = self.start_bb(bb_loop);
                    let nb = self.load_slot(not_broken_slot);
                    let cond_v = self.lower_expr(cond);

                    let mut active = if let Some(os) = outer_slot {
                        let outer_m = self.load_slot(os);
                        self.combine_mask(Some(in_loop_bb), outer_m)
                    } else {
                        in_loop_bb
                    };
                    active = self.combine_mask(Some(active), nb);
                    if let Some(rf) = self.return_frames.last() {
                        if rf.used_return {
                            let al = self.read_binding(rf.alive_loc);
                            active = self.combine_mask(Some(active), al);
                        }
                    }
                    if let Some(lf) = self.loop_frames.last() {
                        let parent_iter = self.read_binding(lf.iter_mask_loc);
                        active = self.combine_mask(Some(active), parent_iter);
                    }
                    active = self.combine_mask(Some(active), cond_v);

                    let any_run = self.fresh();
                    self.emit_instr(IrInstr::AnyMask {
                        dst: any_run,
                        src: active,
                    });

                    // Leaf loop iter_mask lives in a register (zero persistent slot needed!)
                    let iter_reg = self.fresh();
                    self.emit_instr(IrInstr::Mov {
                        dst: iter_reg,
                        src: active,
                    });

                    let saved_active = self.active_mask;
                    self.active_mask = None;
                    self.loop_frames.push(LoopFrame {
                        not_broken_slot,
                        iter_mask_loc: Binding::Reg(iter_reg),
                    });
                    let _ = self.lower_block(body);
                    self.loop_frames.pop();
                    self.active_mask = saved_active;

                    let bb_loop_c = self.const_i32(bb_loop);
                    let bb_after_c = self.const_i32(bb_after);
                    let next_pc_for_loop = self.fresh();
                    self.emit_instr(IrInstr::Select {
                        dst: next_pc_for_loop,
                        mask: any_run,
                        a: bb_loop_c,
                        b: bb_after_c,
                    });
                    self.write_slot_with_mask(SLOT_PC, next_pc_for_loop, in_loop_bb);
                } else {
                    // Nested while: header block -> body blocks -> back-edge -> bb_after!
                    let iter_mask_slot = self.alloc_slot();
                    let in_hdr = self.start_bb(bb_loop);
                    let nb = self.load_slot(not_broken_slot);
                    let cond_v = self.lower_expr(cond);

                    let mut active = if let Some(os) = outer_slot {
                        let outer_m = self.load_slot(os);
                        self.combine_mask(Some(in_hdr), outer_m)
                    } else {
                        in_hdr
                    };
                    active = self.combine_mask(Some(active), nb);
                    if let Some(rf) = self.return_frames.last() {
                        if rf.used_return {
                            let al = self.read_binding(rf.alive_loc);
                            active = self.combine_mask(Some(active), al);
                        }
                    }
                    if let Some(lf) = self.loop_frames.last() {
                        let parent_iter = self.read_binding(lf.iter_mask_loc);
                        active = self.combine_mask(Some(active), parent_iter);
                    }
                    active = self.combine_mask(Some(active), cond_v);

                    let any_run = self.fresh();
                    self.emit_instr(IrInstr::AnyMask {
                        dst: any_run,
                        src: active,
                    });

                    self.write_slot_with_mask(iter_mask_slot, active, in_hdr);

                    let bb_body = self.alloc_bb();
                    let bb_body_c = self.const_i32(bb_body);
                    let bb_after_c = self.const_i32(bb_after);
                    let next_pc = self.fresh();
                    self.emit_instr(IrInstr::Select {
                        dst: next_pc,
                        mask: any_run,
                        a: bb_body_c,
                        b: bb_after_c,
                    });
                    self.write_slot_with_mask(SLOT_PC, next_pc, in_hdr);

                    self.start_bb(bb_body);
                    let saved_active = self.active_mask;
                    self.active_mask = None;
                    self.loop_frames.push(LoopFrame {
                        not_broken_slot,
                        iter_mask_loc: Binding::Slot(iter_mask_slot),
                    });
                    let _ = self.lower_block(body);
                    self.loop_frames.pop();
                    self.active_mask = saved_active;

                    let end_body_mask = self.cur_bb_mask.unwrap();
                    let bb_loop_c = self.const_i32(bb_loop);
                    self.write_slot_with_mask(SLOT_PC, bb_loop_c, end_body_mask);
                }

                // Start post-loop block bb_after and restore outer active mask
                self.start_bb(bb_after);
                self.active_mask = outer_slot.map(|os| self.load_slot(os));
            }
            TypedStmt::Repeat { count, body } => {
                for _ in 0..*count {
                    let _ = self.lower_block(body);
                }
            }
            TypedStmt::Break => {
                let eff = self.effective_mask().unwrap();
                let lf = self.loop_frames.last().expect("ICE: break outside loop");
                let nb_slot = lf.not_broken_slot;
                let iter_loc = lf.iter_mask_loc;

                let zero = self.const_words([0, 0, 0, 0]);
                self.write_slot_with_mask(nb_slot, zero, eff);
                self.write_binding(iter_loc, zero, Some(eff));
            }
            TypedStmt::Continue => {
                let eff = self.effective_mask().unwrap();
                let lf = self.loop_frames.last().expect("ICE: continue outside loop");
                let iter_loc = lf.iter_mask_loc;

                let zero = self.const_words([0, 0, 0, 0]);
                self.write_binding(iter_loc, zero, Some(eff));
            }
            TypedStmt::Emit { ty, value } => {
                let v = self.lower_expr(value);
                self.emit_types.push(*ty);
                if self.simd_pc {
                    let val_slot = self.alloc_slot();
                    let flag_slot = self.alloc_slot();
                    let eff = self.effective_mask().unwrap();
                    let fired = self.fresh();
                    self.emit_instr(IrInstr::AnyMask {
                        dst: fired,
                        src: eff,
                    });
                    self.write_slot_with_mask(val_slot, v, fired);
                    self.store_slot(flag_slot, fired);
                    self.simd_pc_emits.push(EmitSite {
                        ty: *ty,
                        val_slot,
                        flag_slot,
                    });
                } else {
                    self.emit_instr(IrInstr::Emit { src: v });
                }
            }
            TypedStmt::Return { value } => {
                let v = self.lower_expr(value);
                let eff = self.effective_mask();
                let frame = self.return_frames.last_mut().unwrap();
                let ret_loc = frame.ret_loc;
                let alive_loc = frame.alive_loc;
                frame.used_return = true;

                match eff {
                    None => {
                        self.write_binding(ret_loc, v, None);
                        let zero = self.const_words([0, 0, 0, 0]);
                        self.write_binding(alive_loc, zero, None);
                    }
                    Some(mask) => {
                        self.write_binding(ret_loc, v, Some(mask));
                        let zero = self.const_words([0, 0, 0, 0]);
                        self.write_binding(alive_loc, zero, Some(mask));
                    }
                }
            }
            TypedStmt::Expr { expr } => {
                let _ = self.lower_expr(expr);
            }
        }
    }

    fn emit_arith(&mut self, ty: Ty, op: BinOp, a: VReg, b: VReg) -> VReg {
        let dst = self.fresh();
        match (ty, op) {
            (Ty::F32x4, BinOp::Add) => self.emit_instr(IrInstr::FAdd { dst, a, b }),
            (Ty::F32x4, BinOp::Sub) => self.emit_instr(IrInstr::FSub { dst, a, b }),
            (Ty::F32x4, BinOp::Mul) => self.emit_instr(IrInstr::FMul { dst, a, b }),
            (Ty::F32x4, BinOp::Div) => self.emit_instr(IrInstr::FDiv { dst, a, b }),
            (Ty::I32x4, BinOp::Add) => self.emit_instr(IrInstr::IAdd { dst, a, b }),
            (Ty::I32x4, BinOp::Sub) => self.emit_instr(IrInstr::ISub { dst, a, b }),
            (Ty::I32x4, BinOp::Mul) => self.emit_instr(IrInstr::IMul { dst, a, b }),
            (Ty::I32x4, BinOp::Div) => self.emit_instr(IrInstr::IDiv { dst, a, b }),
            _ => unreachable!("ICE: invalid arith {:?} on {:?}", op, ty),
        }
        dst
    }

    /// Evaluates a list of sub-expressions, spilling earlier values to state slots if any later
    /// expression contains a `while` loop that crosses SIMD-PC ticks.
    fn lower_exprs_safe(&mut self, exprs: &[TypedExpr]) -> Vec<VReg> {
        let simd_pc = self.simd_pc;
        let any_later_while = |idx: usize| -> bool {
            simd_pc && exprs[idx + 1..].iter().any(expr_has_while)
        };
        let mut slots: Vec<Option<usize>> = Vec::with_capacity(exprs.len());
        let mut regs: Vec<VReg> = Vec::with_capacity(exprs.len());
        for (i, e) in exprs.iter().enumerate() {
            let v = self.lower_expr(e);
            if any_later_while(i) {
                let slot = self.alloc_slot();
                let m = self.cur_bb_mask.unwrap();
                self.write_slot_with_mask(slot, v, m);
                slots.push(Some(slot));
                regs.push(v);
            } else {
                slots.push(None);
                regs.push(v);
            }
        }
        for (i, slot_opt) in slots.into_iter().enumerate() {
            if let Some(s) = slot_opt {
                regs[i] = self.load_slot(s);
            }
        }
        regs
    }

    fn lower_expr(&mut self, expr: &TypedExpr) -> VReg {
        match &expr.kind {
            TypedExprKind::IntLit(v) => self.const_i32(*v),
            TypedExprKind::FloatLit(v) => self.const_f32(*v),
            TypedExprKind::BoolLit(v) => {
                let w = if *v { 0xFFFF_FFFF } else { 0 };
                self.const_words([w, w, w, w])
            }
            TypedExprKind::VecLit(elems) => {
                let mut const_words = [0u32; 4];
                let mut all_const = true;
                for (i, e) in elems.iter().enumerate() {
                    match e.kind {
                        TypedExprKind::FloatLit(f) => const_words[i] = f.to_bits(),
                        TypedExprKind::IntLit(n) => const_words[i] = n as u32,
                        TypedExprKind::BoolLit(b) => {
                            const_words[i] = if b { 0xFFFF_FFFF } else { 0 }
                        }
                        _ => {
                            all_const = false;
                            break;
                        }
                    }
                }
                if all_const {
                    return self.const_words(const_words);
                }
                let lane_regs = self.lower_exprs_safe(elems);
                let dst = self.fresh();
                self.emit_instr(IrInstr::Mov {
                    dst,
                    src: lane_regs[0],
                });
                for i in 1..4 {
                    self.emit_instr(IrInstr::InsLane0 {
                        dst,
                        src: lane_regs[i],
                        lane: i as u8,
                    });
                }
                dst
            }
            TypedExprKind::Var(name) => {
                let loc = self.lookup_var(name);
                self.read_binding(loc)
            }
            TypedExprKind::Unary { op, expr: inner } => {
                let src = self.lower_expr(inner);
                let dst = self.fresh();
                match (op, inner.ty) {
                    (UnaryOp::Neg, Ty::F32x4) => self.emit_instr(IrInstr::FNeg { dst, src }),
                    (UnaryOp::Neg, Ty::I32x4) => self.emit_instr(IrInstr::INeg { dst, src }),
                    (UnaryOp::Not, _) | (UnaryOp::BitNot, _) => {
                        self.emit_instr(IrInstr::BitNot { dst, src })
                    }
                    _ => unreachable!(),
                }
                dst
            }
            TypedExprKind::Binary { op, lhs, rhs } => {
                let a_raw = self.lower_expr(lhs);
                let a = if self.simd_pc && expr_has_while(rhs) {
                    let s = self.alloc_slot();
                    let m = self.cur_bb_mask.unwrap();
                    self.write_slot_with_mask(s, a_raw, m);
                    let b = self.lower_expr(rhs);
                    let a_reloaded = self.load_slot(s);
                    return self.lower_binary_op(*op, lhs.ty, a_reloaded, b);
                } else {
                    a_raw
                };
                let b = self.lower_expr(rhs);
                self.lower_binary_op(*op, lhs.ty, a, b)
            }
            TypedExprKind::Swizzle { expr: inner, lanes } => {
                let src = self.lower_expr(inner);
                if *lanes == [0, 1, 2, 3] {
                    return src;
                }
                let dst = self.fresh();
                self.emit_instr(IrInstr::Swizzle {
                    dst,
                    src,
                    lanes: *lanes,
                });
                dst
            }
            TypedExprKind::IfExpr {
                cond,
                then_block,
                else_block,
            } => {
                let c = self.lower_expr(cond);
                let has_inner_while =
                    self.simd_pc && (block_has_while(then_block) || block_has_while(else_block));

                if has_inner_while {
                    let c_slot = self.alloc_slot();
                    let outer_slot = self.alloc_slot();
                    let then_slot = self.alloc_slot();
                    let else_slot = self.alloc_slot();
                    let tv_slot = self.alloc_slot();
                    let bb_m = self.cur_bb_mask.unwrap();

                    self.write_slot_with_mask(c_slot, c, bb_m);
                    let outer_v = self
                        .active_mask
                        .unwrap_or_else(|| self.const_words([0xFFFF_FFFF; 4]));
                    self.write_slot_with_mask(outer_slot, outer_v, bb_m);

                    let then_v = self.combine_mask(self.active_mask, c);
                    self.write_slot_with_mask(then_slot, then_v, bb_m);
                    let not_c = self.fresh();
                    self.emit_instr(IrInstr::BitNot { dst: not_c, src: c });
                    let else_v = self.combine_mask(self.active_mask, not_c);
                    self.write_slot_with_mask(else_slot, else_v, bb_m);

                    let loaded_then = self.load_slot(then_slot);
                    self.active_mask = Some(loaded_then);
                    let tv = self.lower_block(then_block).expect("ICE: if-expr then tail");
                    let cur_m = self.cur_bb_mask.unwrap();
                    self.write_slot_with_mask(tv_slot, tv, cur_m);

                    let loaded_else = self.load_slot(else_slot);
                    self.active_mask = Some(loaded_else);
                    let ev = self.lower_block(else_block).expect("ICE: if-expr else tail");

                    let restored_outer = self.load_slot(outer_slot);
                    self.active_mask = Some(restored_outer);
                    let c_reloaded = self.load_slot(c_slot);
                    let tv_reloaded = self.load_slot(tv_slot);
                    let dst = self.fresh();
                    self.emit_instr(IrInstr::Select {
                        dst,
                        mask: c_reloaded,
                        a: tv_reloaded,
                        b: ev,
                    });
                    dst
                } else {
                    let outer = self.active_mask;
                    let then_mask = self.combine_mask(outer, c);
                    self.active_mask = Some(then_mask);
                    let tv = self.lower_block(then_block).expect("ICE: if-expr then tail");

                    let not_c = self.fresh();
                    self.emit_instr(IrInstr::BitNot { dst: not_c, src: c });
                    let else_mask = self.combine_mask(outer, not_c);
                    self.active_mask = Some(else_mask);
                    let ev = self.lower_block(else_block).expect("ICE: if-expr else tail");

                    self.active_mask = outer;
                    let dst = self.fresh();
                    self.emit_instr(IrInstr::Select {
                        dst,
                        mask: c,
                        a: tv,
                        b: ev,
                    });
                    dst
                }
            }
            TypedExprKind::InlineCall { params, body, .. } => {
                let param_exprs: Vec<TypedExpr> = params.iter().map(|(_, _, e)| e.clone()).collect();
                let arg_vals = self.lower_exprs_safe(&param_exprs);

                let saved_scopes = std::mem::take(&mut self.scopes);
                let saved_loops = std::mem::take(&mut self.loop_frames);
                self.scopes.push(HashMap::new());

                if self.simd_pc && block_has_while(body) {
                    let bb_m = self.cur_bb_mask.unwrap();
                    for ((pname, _, _), val) in params.iter().zip(arg_vals.into_iter()) {
                        let slot = self.alloc_slot();
                        self.write_slot_with_mask(slot, val, bb_m);
                        self.scopes
                            .last_mut()
                            .unwrap()
                            .insert(pname.clone(), Binding::Slot(slot));
                    }
                    let ret_slot = self.alloc_slot();
                    let alive_slot = self.alloc_slot();
                    let zero = self.const_words([0, 0, 0, 0]);
                    let all_true = self.const_words([0xFFFF_FFFF; 4]);
                    self.write_slot_with_mask(ret_slot, zero, bb_m);
                    self.write_slot_with_mask(alive_slot, all_true, bb_m);

                    self.return_frames.push(ReturnFrame {
                        ret_loc: Binding::Slot(ret_slot),
                        alive_loc: Binding::Slot(alive_slot),
                        used_return: false,
                    });

                    let tail = self.lower_block(body);
                    let frame = self.return_frames.pop().unwrap();
                    self.scopes = saved_scopes;
                    self.loop_frames = saved_loops;

                    match (tail, frame.used_return) {
                        (Some(t), false) => t,
                        (Some(t), true) => {
                            let al = self.load_slot(alive_slot);
                            let old_r = self.load_slot(ret_slot);
                            let out = self.fresh();
                            self.emit_instr(IrInstr::Select {
                                dst: out,
                                mask: al,
                                a: t,
                                b: old_r,
                            });
                            out
                        }
                        (None, _) => self.load_slot(ret_slot),
                    }
                } else {
                    for ((pname, _, _), val) in params.iter().zip(arg_vals.into_iter()) {
                        let reg = self.fresh();
                        self.emit_instr(IrInstr::Mov { dst: reg, src: val });
                        self.scopes
                            .last_mut()
                            .unwrap()
                            .insert(pname.clone(), Binding::Reg(reg));
                    }
                    let ret_val = self.fresh();
                    let zero = self.const_words([0, 0, 0, 0]);
                    self.emit_instr(IrInstr::Mov {
                        dst: ret_val,
                        src: zero,
                    });
                    let alive = self.const_words([0xFFFF_FFFF; 4]);
                    self.return_frames.push(ReturnFrame {
                        ret_loc: Binding::Reg(ret_val),
                        alive_loc: Binding::Reg(alive),
                        used_return: false,
                    });

                    let tail = self.lower_block(body);
                    let frame = self.return_frames.pop().unwrap();
                    self.scopes = saved_scopes;
                    self.loop_frames = saved_loops;

                    match (tail, frame.used_return) {
                        (Some(t), false) => t,
                        (Some(t), true) => {
                            let al = self.read_binding(frame.alive_loc);
                            let old_r = self.read_binding(frame.ret_loc);
                            let out = self.fresh();
                            self.emit_instr(IrInstr::Select {
                                dst: out,
                                mask: al,
                                a: t,
                                b: old_r,
                            });
                            out
                        }
                        (None, _) => self.read_binding(frame.ret_loc),
                    }
                }
            }
            TypedExprKind::Builtin {
                name,
                args,
                shuffle_indices,
            } => self.lower_builtin(name, args, *shuffle_indices),
        }
    }

    fn lower_binary_op(&mut self, op: BinOp, ty: Ty, a: VReg, b: VReg) -> VReg {
        match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => self.emit_arith(ty, op, a, b),
            BinOp::Shl => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::IShl { dst, a, b });
                dst
            }
            BinOp::Shr => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::IShr { dst, a, b });
                dst
            }
            BinOp::BitAnd | BinOp::And => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::BitAnd { dst, a, b });
                dst
            }
            BinOp::BitOr | BinOp::Or => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::BitOr { dst, a, b });
                dst
            }
            BinOp::BitXor => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::BitXor { dst, a, b });
                dst
            }
            BinOp::Eq => {
                let dst = self.fresh();
                match ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FCmpEq { dst, a, b }),
                    Ty::I32x4 | Ty::Mask4 => self.emit_instr(IrInstr::ICmpEq { dst, a, b }),
                }
                dst
            }
            BinOp::Ne => {
                let eq = self.fresh();
                match ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FCmpEq { dst: eq, a, b }),
                    Ty::I32x4 | Ty::Mask4 => self.emit_instr(IrInstr::ICmpEq { dst: eq, a, b }),
                }
                let dst = self.fresh();
                self.emit_instr(IrInstr::BitNot { dst, src: eq });
                dst
            }
            BinOp::Gt => {
                let dst = self.fresh();
                match ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FCmpGt { dst, a, b }),
                    Ty::I32x4 => self.emit_instr(IrInstr::ICmpGt { dst, a, b }),
                    Ty::Mask4 => unreachable!(),
                }
                dst
            }
            BinOp::Ge => {
                let dst = self.fresh();
                match ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FCmpGe { dst, a, b }),
                    Ty::I32x4 => self.emit_instr(IrInstr::ICmpGe { dst, a, b }),
                    Ty::Mask4 => unreachable!(),
                }
                dst
            }
            BinOp::Lt => {
                let dst = self.fresh();
                match ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FCmpGt { dst, a: b, b: a }),
                    Ty::I32x4 => self.emit_instr(IrInstr::ICmpGt { dst, a: b, b: a }),
                    Ty::Mask4 => unreachable!(),
                }
                dst
            }
            BinOp::Le => {
                let dst = self.fresh();
                match ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FCmpGe { dst, a: b, b: a }),
                    Ty::I32x4 => self.emit_instr(IrInstr::ICmpGe { dst, a: b, b: a }),
                    Ty::Mask4 => unreachable!(),
                }
                dst
            }
        }
    }

    fn lower_builtin(
        &mut self,
        name: &str,
        args: &[TypedExpr],
        shuffle_indices: Option<[u8; 4]>,
    ) -> VReg {
        let a = self.lower_exprs_safe(args);
        match name {
            "lanes" => self.const_words([0, 1, 2, 3]),
            "lanes_f" => self.const_words([
                0.0f32.to_bits(),
                1.0f32.to_bits(),
                2.0f32.to_bits(),
                3.0f32.to_bits(),
            ]),
            "sqrt" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::FSqrt { dst, src: a[0] });
                dst
            }
            "rsqrt" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::FRsqrt { dst, src: a[0] });
                dst
            }
            "rcp" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::FRcp { dst, src: a[0] });
                dst
            }
            "floor" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::FFloor { dst, src: a[0] });
                dst
            }
            "ceil" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::FCeil { dst, src: a[0] });
                dst
            }
            "round" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::FRound { dst, src: a[0] });
                dst
            }
            "fract" => {
                let fl = self.fresh();
                self.emit_instr(IrInstr::FFloor { dst: fl, src: a[0] });
                let dst = self.fresh();
                self.emit_instr(IrInstr::FSub {
                    dst,
                    a: a[0],
                    b: fl,
                });
                dst
            }
            "abs" => {
                let dst = self.fresh();
                match args[0].ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FAbs { dst, src: a[0] }),
                    Ty::I32x4 => self.emit_instr(IrInstr::IAbs { dst, src: a[0] }),
                    Ty::Mask4 => unreachable!(),
                }
                dst
            }
            "min" => {
                let dst = self.fresh();
                match args[0].ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FMin {
                        dst,
                        a: a[0],
                        b: a[1],
                    }),
                    Ty::I32x4 => self.emit_instr(IrInstr::IMin {
                        dst,
                        a: a[0],
                        b: a[1],
                    }),
                    Ty::Mask4 => unreachable!(),
                }
                dst
            }
            "max" => {
                let dst = self.fresh();
                match args[0].ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FMax {
                        dst,
                        a: a[0],
                        b: a[1],
                    }),
                    Ty::I32x4 => self.emit_instr(IrInstr::IMax {
                        dst,
                        a: a[0],
                        b: a[1],
                    }),
                    Ty::Mask4 => unreachable!(),
                }
                dst
            }
            "clamp" => {
                let t = self.fresh();
                let dst = self.fresh();
                match args[0].ty {
                    Ty::F32x4 => {
                        self.emit_instr(IrInstr::FMax {
                            dst: t,
                            a: a[0],
                            b: a[1],
                        });
                        self.emit_instr(IrInstr::FMin {
                            dst,
                            a: t,
                            b: a[2],
                        });
                    }
                    Ty::I32x4 => {
                        self.emit_instr(IrInstr::IMax {
                            dst: t,
                            a: a[0],
                            b: a[1],
                        });
                        self.emit_instr(IrInstr::IMin {
                            dst,
                            a: t,
                            b: a[2],
                        });
                    }
                    Ty::Mask4 => unreachable!(),
                }
                dst
            }
            "fma" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::FMla {
                    dst,
                    acc: a[2],
                    a: a[0],
                    b: a[1],
                });
                dst
            }
            "mix" | "lerp" => {
                let diff = self.fresh();
                self.emit_instr(IrInstr::FSub {
                    dst: diff,
                    a: a[1],
                    b: a[0],
                });
                let dst = self.fresh();
                self.emit_instr(IrInstr::FMla {
                    dst,
                    acc: a[0],
                    a: diff,
                    b: a[2],
                });
                dst
            }
            "step" => {
                let mask = self.fresh();
                self.emit_instr(IrInstr::FCmpGe {
                    dst: mask,
                    a: a[1],
                    b: a[0],
                });
                let one = self.const_f32(1.0);
                let dst = self.fresh();
                self.emit_instr(IrInstr::BitAnd {
                    dst,
                    a: mask,
                    b: one,
                });
                dst
            }
            "smoothstep" => {
                let num = self.fresh();
                let den = self.fresh();
                let raw = self.fresh();
                self.emit_instr(IrInstr::FSub {
                    dst: num,
                    a: a[2],
                    b: a[0],
                });
                self.emit_instr(IrInstr::FSub {
                    dst: den,
                    a: a[1],
                    b: a[0],
                });
                self.emit_instr(IrInstr::FDiv {
                    dst: raw,
                    a: num,
                    b: den,
                });
                let zero = self.const_f32(0.0);
                let one = self.const_f32(1.0);
                let t0 = self.fresh();
                let t = self.fresh();
                self.emit_instr(IrInstr::FMax {
                    dst: t0,
                    a: raw,
                    b: zero,
                });
                self.emit_instr(IrInstr::FMin {
                    dst: t,
                    a: t0,
                    b: one,
                });
                let three = self.const_f32(3.0);
                let neg_two = self.const_f32(-2.0);
                let poly = self.fresh();
                self.emit_instr(IrInstr::FMla {
                    dst: poly,
                    acc: three,
                    a: neg_two,
                    b: t,
                });
                let t2 = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst: t2,
                    a: t,
                    b: t,
                });
                let dst = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst,
                    a: t2,
                    b: poly,
                });
                dst
            }
            "mod" => {
                let q = self.fresh();
                let fl = self.fresh();
                let prod = self.fresh();
                let dst = self.fresh();
                self.emit_instr(IrInstr::FDiv {
                    dst: q,
                    a: a[0],
                    b: a[1],
                });
                self.emit_instr(IrInstr::FFloor { dst: fl, src: q });
                self.emit_instr(IrInstr::FMul {
                    dst: prod,
                    a: a[1],
                    b: fl,
                });
                self.emit_instr(IrInstr::FSub {
                    dst,
                    a: a[0],
                    b: prod,
                });
                dst
            }
            "sum" => {
                let dst = self.fresh();
                match args[0].ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FSum { dst, src: a[0] }),
                    Ty::I32x4 => self.emit_instr(IrInstr::ISum { dst, src: a[0] }),
                    Ty::Mask4 => unreachable!(),
                }
                dst
            }
            "min_lane" => {
                let dst = self.fresh();
                match args[0].ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FMinLane { dst, src: a[0] }),
                    Ty::I32x4 => self.emit_instr(IrInstr::IMinLane { dst, src: a[0] }),
                    Ty::Mask4 => unreachable!(),
                }
                dst
            }
            "max_lane" => {
                let dst = self.fresh();
                match args[0].ty {
                    Ty::F32x4 => self.emit_instr(IrInstr::FMaxLane { dst, src: a[0] }),
                    Ty::I32x4 => self.emit_instr(IrInstr::IMaxLane { dst, src: a[0] }),
                    Ty::Mask4 => unreachable!(),
                }
                dst
            }
            "dot" => {
                let prod = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst: prod,
                    a: a[0],
                    b: a[1],
                });
                let dst = self.fresh();
                self.emit_instr(IrInstr::FSum { dst, src: prod });
                dst
            }
            "dot3" => {
                let prod = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst: prod,
                    a: a[0],
                    b: a[1],
                });
                let mask3 = self.const_words([0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0]);
                let masked = self.fresh();
                self.emit_instr(IrInstr::BitAnd {
                    dst: masked,
                    a: prod,
                    b: mask3,
                });
                let dst = self.fresh();
                self.emit_instr(IrInstr::FSum { dst, src: masked });
                dst
            }
            "cross" => {
                let a_yzxw = self.fresh();
                let b_zxyw = self.fresh();
                let a_zxyw = self.fresh();
                let b_yzxw = self.fresh();
                self.emit_instr(IrInstr::Swizzle {
                    dst: a_yzxw,
                    src: a[0],
                    lanes: [1, 2, 0, 3],
                });
                self.emit_instr(IrInstr::Swizzle {
                    dst: b_zxyw,
                    src: a[1],
                    lanes: [2, 0, 1, 3],
                });
                self.emit_instr(IrInstr::Swizzle {
                    dst: a_zxyw,
                    src: a[0],
                    lanes: [2, 0, 1, 3],
                });
                self.emit_instr(IrInstr::Swizzle {
                    dst: b_yzxw,
                    src: a[1],
                    lanes: [1, 2, 0, 3],
                });
                let p1 = self.fresh();
                let p2 = self.fresh();
                let diff = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst: p1,
                    a: a_yzxw,
                    b: b_zxyw,
                });
                self.emit_instr(IrInstr::FMul {
                    dst: p2,
                    a: a_zxyw,
                    b: b_yzxw,
                });
                self.emit_instr(IrInstr::FSub {
                    dst: diff,
                    a: p1,
                    b: p2,
                });
                let mask3 = self.const_words([0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0]);
                let dst = self.fresh();
                self.emit_instr(IrInstr::BitAnd {
                    dst,
                    a: diff,
                    b: mask3,
                });
                dst
            }
            "length" => {
                let prod = self.fresh();
                let s = self.fresh();
                let dst = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst: prod,
                    a: a[0],
                    b: a[0],
                });
                self.emit_instr(IrInstr::FSum { dst: s, src: prod });
                self.emit_instr(IrInstr::FSqrt { dst, src: s });
                dst
            }
            "length3" => {
                let prod = self.fresh();
                let mask3 = self.const_words([0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0]);
                let m = self.fresh();
                let s = self.fresh();
                let dst = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst: prod,
                    a: a[0],
                    b: a[0],
                });
                self.emit_instr(IrInstr::BitAnd {
                    dst: m,
                    a: prod,
                    b: mask3,
                });
                self.emit_instr(IrInstr::FSum { dst: s, src: m });
                self.emit_instr(IrInstr::FSqrt { dst, src: s });
                dst
            }
            "normalize" => {
                let prod = self.fresh();
                let s = self.fresh();
                let len = self.fresh();
                let dst = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst: prod,
                    a: a[0],
                    b: a[0],
                });
                self.emit_instr(IrInstr::FSum { dst: s, src: prod });
                self.emit_instr(IrInstr::FSqrt { dst: len, src: s });
                self.emit_instr(IrInstr::FDiv {
                    dst,
                    a: a[0],
                    b: len,
                });
                dst
            }
            "normalize3" => {
                let mask3 = self.const_words([0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0]);
                let v3 = self.fresh();
                self.emit_instr(IrInstr::BitAnd {
                    dst: v3,
                    a: a[0],
                    b: mask3,
                });
                let prod = self.fresh();
                let s = self.fresh();
                let len = self.fresh();
                let dst = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst: prod,
                    a: v3,
                    b: v3,
                });
                self.emit_instr(IrInstr::FSum { dst: s, src: prod });
                self.emit_instr(IrInstr::FSqrt { dst: len, src: s });
                self.emit_instr(IrInstr::FDiv {
                    dst,
                    a: v3,
                    b: len,
                });
                dst
            }
            "popcount" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::IPopcount { dst, src: a[0] });
                dst
            }
            "clz" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::IClz { dst, src: a[0] });
                dst
            }
            "any" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::AnyMask { dst, src: a[0] });
                dst
            }
            "all" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::AllMask { dst, src: a[0] });
                dst
            }
            "select" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::Select {
                    dst,
                    mask: a[0],
                    a: a[1],
                    b: a[2],
                });
                dst
            }
            "to_float" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::IntToFloat { dst, src: a[0] });
                dst
            }
            "to_int" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::FloatToInt { dst, src: a[0] });
                dst
            }
            "bitcast_float" | "bitcast_int" | "mask_to_int" | "int_to_mask" => a[0],
            "rotl_lanes" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::Swizzle {
                    dst,
                    src: a[0],
                    lanes: [1, 2, 3, 0],
                });
                dst
            }
            "rotr_lanes" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::Swizzle {
                    dst,
                    src: a[0],
                    lanes: [3, 0, 1, 2],
                });
                dst
            }
            "rev_lanes" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::Swizzle {
                    dst,
                    src: a[0],
                    lanes: [3, 2, 1, 0],
                });
                dst
            }
            "shuffle" => {
                let dst = self.fresh();
                self.emit_instr(IrInstr::Shuffle2 {
                    dst,
                    a: a[0],
                    b: a[1],
                    indices: shuffle_indices.unwrap(),
                });
                dst
            }
            "sin" => self.lower_sin(a[0]),
            "cos" => {
                let half_pi = self.const_f32(std::f32::consts::FRAC_PI_2);
                let shifted = self.fresh();
                self.emit_instr(IrInstr::FAdd {
                    dst: shifted,
                    a: a[0],
                    b: half_pi,
                });
                self.lower_sin(shifted)
            }
            "tan" => {
                let s = self.lower_sin(a[0]);
                let half_pi = self.const_f32(std::f32::consts::FRAC_PI_2);
                let shifted = self.fresh();
                self.emit_instr(IrInstr::FAdd {
                    dst: shifted,
                    a: a[0],
                    b: half_pi,
                });
                let c = self.lower_sin(shifted);
                let dst = self.fresh();
                self.emit_instr(IrInstr::FDiv { dst, a: s, b: c });
                dst
            }
            "exp2" => self.lower_exp2(a[0]),
            "exp" => {
                let log2e = self.const_f32(std::f32::consts::LOG2_E);
                let scaled = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst: scaled,
                    a: a[0],
                    b: log2e,
                });
                self.lower_exp2(scaled)
            }
            "log2" => self.lower_log2(a[0]),
            "log" => {
                let l2 = self.lower_log2(a[0]);
                let ln2 = self.const_f32(std::f32::consts::LN_2);
                let dst = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst,
                    a: l2,
                    b: ln2,
                });
                dst
            }
            "pow" => {
                let l2 = self.lower_log2(a[0]);
                let prod = self.fresh();
                self.emit_instr(IrInstr::FMul {
                    dst: prod,
                    a: a[1],
                    b: l2,
                });
                self.lower_exp2(prod)
            }
            _ => unreachable!("ICE: unhandled builtin '{}'", name),
        }
    }

    fn lower_sin(&mut self, x: VReg) -> VReg {
        let inv_tau = self.const_f32(1.0 / std::f32::consts::TAU);
        let q = self.fresh();
        let k = self.fresh();
        let neg_tau = self.const_f32(-std::f32::consts::TAU);
        self.emit_instr(IrInstr::FMul {
            dst: q,
            a: x,
            b: inv_tau,
        });
        self.emit_instr(IrInstr::FRound { dst: k, src: q });
        let y = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: y,
            acc: x,
            a: k,
            b: neg_tau,
        });

        let half_pi = self.const_f32(std::f32::consts::FRAC_PI_2);
        let neg_half_pi = self.const_f32(-std::f32::consts::FRAC_PI_2);
        let pi = self.const_f32(std::f32::consts::PI);
        let neg_pi = self.const_f32(-std::f32::consts::PI);

        let gt = self.fresh();
        self.emit_instr(IrInstr::FCmpGt {
            dst: gt,
            a: y,
            b: half_pi,
        });
        let pi_minus_y = self.fresh();
        self.emit_instr(IrInstr::FSub {
            dst: pi_minus_y,
            a: pi,
            b: y,
        });
        let y1 = self.fresh();
        self.emit_instr(IrInstr::Select {
            dst: y1,
            mask: gt,
            a: pi_minus_y,
            b: y,
        });

        let lt = self.fresh();
        self.emit_instr(IrInstr::FCmpGt {
            dst: lt,
            a: neg_half_pi,
            b: y1,
        });
        let npi_minus_y = self.fresh();
        self.emit_instr(IrInstr::FSub {
            dst: npi_minus_y,
            a: neg_pi,
            b: y1,
        });
        let r = self.fresh();
        self.emit_instr(IrInstr::Select {
            dst: r,
            mask: lt,
            a: npi_minus_y,
            b: y1,
        });

        let r2 = self.fresh();
        self.emit_instr(IrInstr::FMul {
            dst: r2,
            a: r,
            b: r,
        });
        let c9 = self.const_f32(2.755_731_9e-6);
        let c7 = self.const_f32(-1.984_127e-4);
        let c5 = self.const_f32(8.333_331e-3);
        let c3 = self.const_f32(-1.666_666_7e-1);
        let one = self.const_f32(1.0);

        let p = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: p,
            acc: c7,
            a: c9,
            b: r2,
        });
        let p2 = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: p2,
            acc: c5,
            a: p,
            b: r2,
        });
        let p3 = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: p3,
            acc: c3,
            a: p2,
            b: r2,
        });
        let p4 = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: p4,
            acc: one,
            a: p3,
            b: r2,
        });
        let out = self.fresh();
        self.emit_instr(IrInstr::FMul {
            dst: out,
            a: r,
            b: p4,
        });
        out
    }

    fn lower_exp2(&mut self, x: VReg) -> VReg {
        let lo = self.const_f32(-126.0);
        let hi = self.const_f32(127.0);
        let xc0 = self.fresh();
        let xc = self.fresh();
        self.emit_instr(IrInstr::FMax {
            dst: xc0,
            a: x,
            b: lo,
        });
        self.emit_instr(IrInstr::FMin {
            dst: xc,
            a: xc0,
            b: hi,
        });

        let nf = self.fresh();
        self.emit_instr(IrInstr::FFloor { dst: nf, src: xc });
        let f = self.fresh();
        self.emit_instr(IrInstr::FSub {
            dst: f,
            a: xc,
            b: nf,
        });

        let ni = self.fresh();
        self.emit_instr(IrInstr::FloatToInt { dst: ni, src: nf });
        let bias = self.const_i32(127);
        let biased = self.fresh();
        self.emit_instr(IrInstr::IAdd {
            dst: biased,
            a: ni,
            b: bias,
        });
        let pow2n = self.fresh();
        self.emit_instr(IrInstr::IShlImm {
            dst: pow2n,
            src: biased,
            shift: 23,
        });

        let c4 = self.const_f32(0.013_555_7);
        let c3 = self.const_f32(0.052_032_3);
        let c2 = self.const_f32(0.241_379_3);
        let c1 = self.const_f32(0.693_032_1);
        let c0 = self.const_f32(1.0);

        let p1 = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: p1,
            acc: c3,
            a: c4,
            b: f,
        });
        let p2 = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: p2,
            acc: c2,
            a: p1,
            b: f,
        });
        let p3 = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: p3,
            acc: c1,
            a: p2,
            b: f,
        });
        let p4 = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: p4,
            acc: c0,
            a: p3,
            b: f,
        });

        let out = self.fresh();
        self.emit_instr(IrInstr::FMul {
            dst: out,
            a: pow2n,
            b: p4,
        });
        out
    }

    fn lower_log2(&mut self, x: VReg) -> VReg {
        let shifted = self.fresh();
        self.emit_instr(IrInstr::IShrImmU {
            dst: shifted,
            src: x,
            shift: 23,
        });
        let mask_ff = self.const_i32(0xff);
        let exp_u = self.fresh();
        self.emit_instr(IrInstr::BitAnd {
            dst: exp_u,
            a: shifted,
            b: mask_ff,
        });
        let bias = self.const_i32(127);
        let exp_i = self.fresh();
        self.emit_instr(IrInstr::ISub {
            dst: exp_i,
            a: exp_u,
            b: bias,
        });
        let exp_f = self.fresh();
        self.emit_instr(IrInstr::IntToFloat {
            dst: exp_f,
            src: exp_i,
        });

        let mant_mask = self.const_i32(0x007F_FFFF);
        let one_bits = self.const_i32(0x3F80_0000);
        let low = self.fresh();
        self.emit_instr(IrInstr::BitAnd {
            dst: low,
            a: x,
            b: mant_mask,
        });
        let m = self.fresh();
        self.emit_instr(IrInstr::BitOr {
            dst: m,
            a: low,
            b: one_bits,
        });

        let one = self.const_f32(1.0);
        let num = self.fresh();
        let den = self.fresh();
        let t = self.fresh();
        self.emit_instr(IrInstr::FSub {
            dst: num,
            a: m,
            b: one,
        });
        self.emit_instr(IrInstr::FAdd {
            dst: den,
            a: m,
            b: one,
        });
        self.emit_instr(IrInstr::FDiv {
            dst: t,
            a: num,
            b: den,
        });
        let t2 = self.fresh();
        self.emit_instr(IrInstr::FMul {
            dst: t2,
            a: t,
            b: t,
        });

        let c6 = self.const_f32(2.0 / (7.0 * std::f32::consts::LN_2));
        let c4 = self.const_f32(2.0 / (5.0 * std::f32::consts::LN_2));
        let c2 = self.const_f32(2.0 / (3.0 * std::f32::consts::LN_2));
        let c0 = self.const_f32(2.0 / std::f32::consts::LN_2);

        let p1 = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: p1,
            acc: c4,
            a: c6,
            b: t2,
        });
        let p2 = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: p2,
            acc: c2,
            a: p1,
            b: t2,
        });
        let p3 = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: p3,
            acc: c0,
            a: p2,
            b: t2,
        });

        let out = self.fresh();
        self.emit_instr(IrInstr::FMla {
            dst: out,
            acc: exp_f,
            a: t,
            b: p3,
        });
        out
    }
}
