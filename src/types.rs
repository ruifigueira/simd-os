use std::collections::HashMap;
use std::fmt;

use crate::CompileError;
use crate::ast::*;
use crate::token::Span;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ty {
    F32x4,
    I32x4,
    Mask4,
}

impl Ty {
    pub fn parse(name: &str, span: Span) -> Result<Self, CompileError> {
        match name {
            "f32x4" | "vec4" | "f4" => Ok(Ty::F32x4),
            "i32x4" | "ivec4" | "i4" => Ok(Ty::I32x4),
            "mask4" | "b4" | "mask" => Ok(Ty::Mask4),
            _ => Err(CompileError::new(
                format!(
                    "unknown type '{}' (expected f32x4/vec4/f4, i32x4/ivec4/i4, or mask4/b4/mask)",
                    name
                ),
                Some(span),
            )),
        }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ty::F32x4 => write!(f, "f32x4"),
            Ty::I32x4 => write!(f, "i32x4"),
            Ty::Mask4 => write!(f, "mask4"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TypedProgram {
    pub entry_kind: EntryKind,
    pub entry_name: String,
    pub params: Vec<(String, Ty)>,
    pub return_ty: Ty,
    pub consts: Vec<TypedConst>,
    pub body: TypedBlock,
}

#[derive(Debug, Clone)]
pub struct TypedConst {
    pub name: String,
    pub ty: Ty,
    pub value: TypedExpr,
}

#[derive(Debug, Clone)]
pub struct TypedBlock {
    pub stmts: Vec<TypedStmt>,
    pub tail_expr: Option<Box<TypedExpr>>,
}

#[derive(Debug, Clone)]
pub enum TypedStmt {
    Let {
        name: String,
        ty: Ty,
        value: TypedExpr,
    },
    Assign {
        name: String,
        ty: Ty,
        op: AssignOp,
        value: TypedExpr,
    },
    If {
        cond: TypedExpr,
        then_block: TypedBlock,
        else_block: Option<TypedBlock>,
    },
    While {
        cond: TypedExpr,
        body: TypedBlock,
    },
    Repeat {
        count: usize,
        body: TypedBlock,
    },
    Break,
    Continue,
    Emit {
        ty: Ty,
        value: TypedExpr,
    },
    Return {
        value: TypedExpr,
    },
    Expr {
        expr: TypedExpr,
    },
}

#[derive(Debug, Clone)]
pub struct TypedExpr {
    pub ty: Ty,
    pub kind: TypedExprKind,
}

#[derive(Debug, Clone)]
pub enum TypedExprKind {
    IntLit(i32),
    FloatLit(f32),
    BoolLit(bool),
    VecLit(Vec<TypedExpr>),
    Var(String),
    Unary {
        op: UnaryOp,
        expr: Box<TypedExpr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<TypedExpr>,
        rhs: Box<TypedExpr>,
    },
    Swizzle {
        expr: Box<TypedExpr>,
        lanes: [u8; 4],
    },
    Builtin {
        name: String,
        args: Vec<TypedExpr>,
        shuffle_indices: Option<[u8; 4]>,
    },
    IfExpr {
        cond: Box<TypedExpr>,
        then_block: TypedBlock,
        else_block: TypedBlock,
    },
    InlineCall {
        params: Vec<(String, Ty, TypedExpr)>,
        body: TypedBlock,
        ret_ty: Ty,
    },
}

#[derive(Debug, Clone)]
struct VarInfo {
    ty: Ty,
    mutable: bool,
}

#[derive(Debug, Clone)]
struct FuncSig {
    params: Vec<(String, Ty)>,
    return_ty: Ty,
}

pub fn check_and_inline(program: &Program) -> Result<TypedProgram, CompileError> {
    let mut funcs: HashMap<String, &FuncDecl> = HashMap::new();
    let mut sigs: HashMap<String, FuncSig> = HashMap::new();
    let mut entry: Option<(&FuncDecl, EntryKind)> = None;

    for f in &program.functions {
        if funcs.contains_key(&f.name) {
            return Err(CompileError::new(
                format!("duplicate function '{}'", f.name),
                Some(f.span),
            ));
        }
        let mut params = Vec::new();
        for p in &f.params {
            params.push((p.name.clone(), Ty::parse(&p.ty, p.span)?));
        }
        let return_ty = Ty::parse(&f.return_ty, f.span)?;
        sigs.insert(f.name.clone(), FuncSig { params, return_ty });
        funcs.insert(f.name.clone(), f);

        if f.is_kernel {
            let kind = match f.name.as_str() {
                "field" => EntryKind::Field,
                "rgb4" => EntryKind::Rgb4,
                "shader" => EntryKind::Shader,
                "audio" => EntryKind::Audio,
                _ => {
                    return Err(CompileError::new(
                        format!(
                            "unknown kernel kind '{}' (supported kernels: field, rgb4, shader, audio)",
                            f.name
                        ),
                        Some(f.span),
                    ));
                }
            };
            if entry.is_some() {
                return Err(CompileError::new(
                    "program may declare at most one kernel entry point",
                    Some(f.span),
                ));
            }
            entry = Some((f, kind));
        }
    }

    let (entry_fn, entry_kind) = match entry {
        Some(pair) => pair,
        None => {
            let main_fn = funcs.get("main").copied().ok_or_else(|| {
                CompileError::new(
                    "no entry point found: define 'fn main() -> f32x4' or a 'kernel' (field, rgb4, shader, audio)",
                    None,
                )
            })?;
            (main_fn, EntryKind::Main)
        }
    };

    // Validate entry point signatures
    let entry_sig = &sigs[&entry_fn.name];
    match entry_kind {
        EntryKind::Main => {
            if !entry_sig.params.is_empty() {
                return Err(CompileError::new(
                    "fn main() must take 0 parameters",
                    Some(entry_fn.span),
                ));
            }
        }
        EntryKind::Field | EntryKind::Rgb4 => {
            if entry_sig.params.len() != 4
                || entry_sig.params.iter().any(|(_, t)| *t != Ty::F32x4)
                || entry_sig.return_ty != Ty::F32x4
            {
                return Err(CompileError::new(
                    format!(
                        "kernel {} must have signature (x: f32x4, y: f32x4, w: f32x4, h: f32x4) -> f32x4",
                        entry_fn.name
                    ),
                    Some(entry_fn.span),
                ));
            }
        }
        EntryKind::Shader => {
            if entry_sig.params.len() != 2
                || entry_sig.params.iter().any(|(_, t)| *t != Ty::F32x4)
                || entry_sig.return_ty != Ty::F32x4
            {
                return Err(CompileError::new(
                    "kernel shader must have signature (uv: f32x4, res: f32x4) -> f32x4",
                    Some(entry_fn.span),
                ));
            }
        }
        EntryKind::Audio => {
            if entry_sig.params.len() != 2
                || entry_sig.params.iter().any(|(_, t)| *t != Ty::F32x4)
                || entry_sig.return_ty != Ty::F32x4
            {
                return Err(CompileError::new(
                    "kernel audio must have signature (t: f32x4, sr: f32x4) -> f32x4",
                    Some(entry_fn.span),
                ));
            }
        }
    }

    let mut checker = Checker {
        funcs: &funcs,
        sigs: &sigs,
        consts: HashMap::new(),
        scopes: Vec::new(),
        call_stack: Vec::new(),
        expected_ret: entry_sig.return_ty,
        loop_depth: 0,
    };

    // Check top-level consts
    let mut typed_consts = Vec::new();
    for c in &program.consts {
        if checker.consts.contains_key(&c.name) {
            return Err(CompileError::new(
                format!("duplicate const '{}'", c.name),
                Some(c.span),
            ));
        }
        let val = checker.check_expr(&c.value)?;
        if let Some(ref ty_name) = c.ty {
            let expected = Ty::parse(ty_name, c.span)?;
            if val.ty != expected {
                return Err(CompileError::new(
                    format!(
                        "const '{}' declared as {} but initialized with {}",
                        c.name, expected, val.ty
                    ),
                    Some(c.span),
                ));
            }
        }
        checker.consts.insert(c.name.clone(), val.ty);
        typed_consts.push(TypedConst {
            name: c.name.clone(),
            ty: val.ty,
            value: val,
        });
    }

    // Type-check entry body (which also checks and inlines every reachable helper function)
    checker.call_stack.push(entry_fn.name.clone());
    checker.scopes.push(HashMap::new());
    for (pname, pty) in &entry_sig.params {
        checker.scopes.last_mut().unwrap().insert(
            pname.clone(),
            VarInfo {
                ty: *pty,
                mutable: false,
            },
        );
    }

    let body = checker.check_block(&entry_fn.body, Some(entry_sig.return_ty))?;
    checker.scopes.pop();
    checker.call_stack.pop();

    // Ensure entry returns a value (either tail expr or at least one return stmt)
    if body.tail_expr.is_none() && !block_has_return(&body) {
        return Err(CompileError::new(
            format!(
                "function '{}' must return a value of type {}",
                entry_fn.name, entry_sig.return_ty
            ),
            Some(entry_fn.span),
        ));
    }

    Ok(TypedProgram {
        entry_kind,
        entry_name: entry_fn.name.clone(),
        params: entry_sig.params.clone(),
        return_ty: entry_sig.return_ty,
        consts: typed_consts,
        body,
    })
}

fn block_has_return(b: &TypedBlock) -> bool {
    for s in &b.stmts {
        match s {
            TypedStmt::Return { .. } => return true,
            TypedStmt::If {
                then_block,
                else_block,
                ..
            } => {
                if block_has_return(then_block)
                    || else_block.as_ref().is_some_and(block_has_return)
                {
                    return true;
                }
            }
            TypedStmt::While { body, .. } | TypedStmt::Repeat { body, .. } => {
                if block_has_return(body) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

struct Checker<'a> {
    funcs: &'a HashMap<String, &'a FuncDecl>,
    sigs: &'a HashMap<String, FuncSig>,
    consts: HashMap<String, Ty>,
    scopes: Vec<HashMap<String, VarInfo>>,
    call_stack: Vec<String>,
    expected_ret: Ty,
    loop_depth: usize,
}

impl<'a> Checker<'a> {
    fn lookup_var(&self, name: &str) -> Option<VarInfo> {
        for scope in self.scopes.iter().rev() {
            if let Some(info) = scope.get(name) {
                return Some(info.clone());
            }
        }
        self.consts.get(name).map(|&ty| VarInfo {
            ty,
            mutable: false,
        })
    }

    fn check_block(
        &mut self,
        block: &Block,
        expected_tail: Option<Ty>,
    ) -> Result<TypedBlock, CompileError> {
        self.scopes.push(HashMap::new());
        let mut stmts = Vec::new();
        for s in &block.stmts {
            stmts.push(self.check_stmt(s)?);
        }
        let tail_expr = if let Some(ref tail) = block.tail_expr {
            let te = self.check_expr(tail)?;
            if let Some(exp) = expected_tail {
                if te.ty != exp {
                    return Err(CompileError::new(
                        format!("expected expression of type {}, found {}", exp, te.ty),
                        Some(tail.span),
                    ));
                }
            }
            Some(Box::new(te))
        } else {
            None
        };
        self.scopes.pop();
        Ok(TypedBlock { stmts, tail_expr })
    }

    fn check_stmt(&mut self, stmt: &Stmt) -> Result<TypedStmt, CompileError> {
        match stmt {
            Stmt::Let {
                name,
                mutable,
                ty,
                value,
                span,
            } => {
                let val = self.check_expr(value)?;
                if let Some(tname) = ty {
                    let expected = Ty::parse(tname, *span)?;
                    if val.ty != expected {
                        return Err(CompileError::new(
                            format!(
                                "variable '{}' annotated as {} but initialized with {}",
                                name, expected, val.ty
                            ),
                            Some(*span),
                        ));
                    }
                }
                self.scopes.last_mut().unwrap().insert(
                    name.clone(),
                    VarInfo {
                        ty: val.ty,
                        mutable: *mutable,
                    },
                );
                Ok(TypedStmt::Let {
                    name: name.clone(),
                    ty: val.ty,
                    value: val,
                })
            }
            Stmt::Assign {
                name,
                op,
                value,
                span,
            } => {
                let info = self.lookup_var(name).ok_or_else(|| {
                    CompileError::new(format!("undefined variable '{}'", name), Some(*span))
                })?;
                if !info.mutable {
                    return Err(CompileError::new(
                        format!(
                            "cannot assign to immutable variable '{}' (declare with 'let mut {}')",
                            name, name
                        ),
                        Some(*span),
                    ));
                }
                let val = self.check_expr(value)?;
                if val.ty != info.ty {
                    return Err(CompileError::new(
                        format!(
                            "cannot assign {} to variable '{}' of type {}",
                            val.ty, name, info.ty
                        ),
                        Some(*span),
                    ));
                }
                if *op != AssignOp::Set && info.ty == Ty::Mask4 {
                    return Err(CompileError::new(
                        "compound arithmetic assignment is not valid on mask4",
                        Some(*span),
                    ));
                }
                Ok(TypedStmt::Assign {
                    name: name.clone(),
                    ty: info.ty,
                    op: *op,
                    value: val,
                })
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                span,
            } => {
                let c = self.check_expr(cond)?;
                if c.ty != Ty::Mask4 {
                    return Err(CompileError::new(
                        format!("if condition must be mask4, found {}", c.ty),
                        Some(*span),
                    ));
                }
                let tb = self.check_block(then_block, None)?;
                let eb = match else_block {
                    Some(b) => Some(self.check_block(b, None)?),
                    None => None,
                };
                Ok(TypedStmt::If {
                    cond: c,
                    then_block: tb,
                    else_block: eb,
                })
            }
            Stmt::While { cond, body, span } => {
                let c = self.check_expr(cond)?;
                if c.ty != Ty::Mask4 {
                    return Err(CompileError::new(
                        format!("while condition must be mask4, found {}", c.ty),
                        Some(*span),
                    ));
                }
                self.loop_depth += 1;
                let b = self.check_block(body, None)?;
                self.loop_depth -= 1;
                Ok(TypedStmt::While { cond: c, body: b })
            }
            Stmt::Repeat { count, body, .. } => {
                let b = self.check_block(body, None)?;
                Ok(TypedStmt::Repeat {
                    count: *count,
                    body: b,
                })
            }
            Stmt::Break { span } => {
                if self.loop_depth == 0 {
                    return Err(CompileError::new(
                        "'break' can only be used inside a 'while' loop",
                        Some(*span),
                    ));
                }
                Ok(TypedStmt::Break)
            }
            Stmt::Continue { span } => {
                if self.loop_depth == 0 {
                    return Err(CompileError::new(
                        "'continue' can only be used inside a 'while' loop",
                        Some(*span),
                    ));
                }
                Ok(TypedStmt::Continue)
            }
            Stmt::Emit { value, .. } => {
                let v = self.check_expr(value)?;
                Ok(TypedStmt::Emit {
                    ty: v.ty,
                    value: v,
                })
            }
            Stmt::Return { value, span } => {
                let v = self.check_expr(value)?;
                if v.ty != self.expected_ret {
                    return Err(CompileError::new(
                        format!(
                            "return type mismatch: expected {}, found {}",
                            self.expected_ret, v.ty
                        ),
                        Some(*span),
                    ));
                }
                Ok(TypedStmt::Return { value: v })
            }
            Stmt::Expr { expr, .. } => {
                let e = self.check_expr(expr)?;
                Ok(TypedStmt::Expr { expr: e })
            }
        }
    }

    fn check_expr(&mut self, expr: &Expr) -> Result<TypedExpr, CompileError> {
        let span = expr.span;
        match &expr.kind {
            ExprKind::IntLit(v) => Ok(TypedExpr {
                ty: Ty::I32x4,
                kind: TypedExprKind::IntLit(*v),
            }),
            ExprKind::FloatLit(v) => Ok(TypedExpr {
                ty: Ty::F32x4,
                kind: TypedExprKind::FloatLit(*v),
            }),
            ExprKind::BoolLit(v) => Ok(TypedExpr {
                ty: Ty::Mask4,
                kind: TypedExprKind::BoolLit(*v),
            }),
            ExprKind::VecLit(elems) => {
                let mut typed = Vec::with_capacity(4);
                for e in elems {
                    typed.push(self.check_expr(e)?);
                }
                let ty = typed[0].ty;
                for (i, te) in typed.iter().enumerate() {
                    if te.ty != ty {
                        return Err(CompileError::new(
                            format!(
                                "vector literal lane {} has type {}, expected {} (matching lane 0)",
                                i, te.ty, ty
                            ),
                            Some(elems[i].span),
                        ));
                    }
                }
                Ok(TypedExpr {
                    ty,
                    kind: TypedExprKind::VecLit(typed),
                })
            }
            ExprKind::Var(name) => {
                let info = self.lookup_var(name).ok_or_else(|| {
                    CompileError::new(format!("undefined variable '{}'", name), Some(span))
                })?;
                Ok(TypedExpr {
                    ty: info.ty,
                    kind: TypedExprKind::Var(name.clone()),
                })
            }
            ExprKind::Unary { op, expr: inner } => {
                let ie = self.check_expr(inner)?;
                match (op, ie.ty) {
                    (UnaryOp::Neg, Ty::F32x4) | (UnaryOp::Neg, Ty::I32x4) => Ok(TypedExpr {
                        ty: ie.ty,
                        kind: TypedExprKind::Unary {
                            op: *op,
                            expr: Box::new(ie),
                        },
                    }),
                    (UnaryOp::Not, Ty::Mask4) => Ok(TypedExpr {
                        ty: Ty::Mask4,
                        kind: TypedExprKind::Unary {
                            op: *op,
                            expr: Box::new(ie),
                        },
                    }),
                    (UnaryOp::BitNot, Ty::I32x4) | (UnaryOp::BitNot, Ty::Mask4) => Ok(TypedExpr {
                        ty: ie.ty,
                        kind: TypedExprKind::Unary {
                            op: *op,
                            expr: Box::new(ie),
                        },
                    }),
                    _ => Err(CompileError::new(
                        format!("unary operator {:?} cannot be applied to {}", op, ie.ty),
                        Some(span),
                    )),
                }
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.check_expr(lhs)?;
                let r = self.check_expr(rhs)?;
                if l.ty != r.ty {
                    return Err(CompileError::new(
                        format!(
                            "type mismatch in binary {:?}: left is {}, right is {}",
                            op, l.ty, r.ty
                        ),
                        Some(span),
                    ));
                }
                let out_ty = match op {
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                        if l.ty == Ty::Mask4 {
                            return Err(CompileError::new(
                                format!("arithmetic {:?} not allowed on mask4", op),
                                Some(span),
                            ));
                        }
                        l.ty
                    }
                    BinOp::Shl | BinOp::Shr => {
                        if l.ty != Ty::I32x4 {
                            return Err(CompileError::new(
                                format!("shift {:?} requires i32x4, found {}", op, l.ty),
                                Some(span),
                            ));
                        }
                        Ty::I32x4
                    }
                    BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => {
                        if l.ty == Ty::F32x4 {
                            return Err(CompileError::new(
                                "bitwise ops require i32x4 or mask4 (use bitcast_int first for f32x4)",
                                Some(span),
                            ));
                        }
                        l.ty
                    }
                    BinOp::Eq | BinOp::Ne => Ty::Mask4,
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                        if l.ty == Ty::Mask4 {
                            return Err(CompileError::new(
                                "ordering comparisons require f32x4 or i32x4",
                                Some(span),
                            ));
                        }
                        Ty::Mask4
                    }
                    BinOp::And | BinOp::Or => {
                        if l.ty != Ty::Mask4 {
                            return Err(CompileError::new(
                                format!("logical {:?} requires mask4, found {}", op, l.ty),
                                Some(span),
                            ));
                        }
                        Ty::Mask4
                    }
                };
                Ok(TypedExpr {
                    ty: out_ty,
                    kind: TypedExprKind::Binary {
                        op: *op,
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    },
                })
            }
            ExprKind::Swizzle { expr: inner, lanes } => {
                let ie = self.check_expr(inner)?;
                Ok(TypedExpr {
                    ty: ie.ty,
                    kind: TypedExprKind::Swizzle {
                        expr: Box::new(ie),
                        lanes: *lanes,
                    },
                })
            }
            ExprKind::IfExpr {
                cond,
                then_block,
                else_block,
            } => {
                let c = self.check_expr(cond)?;
                if c.ty != Ty::Mask4 {
                    return Err(CompileError::new(
                        format!("if condition must be mask4, found {}", c.ty),
                        Some(span),
                    ));
                }
                let tb = self.check_block(then_block, None)?;
                let then_ty = tb
                    .tail_expr
                    .as_ref()
                    .ok_or_else(|| {
                        CompileError::new(
                            "if-expression 'then' branch must yield a value",
                            Some(span),
                        )
                    })?
                    .ty;
                let eb = self.check_block(else_block, Some(then_ty))?;
                if eb.tail_expr.is_none() {
                    return Err(CompileError::new(
                        "if-expression 'else' branch must yield a value",
                        Some(span),
                    ));
                }
                Ok(TypedExpr {
                    ty: then_ty,
                    kind: TypedExprKind::IfExpr {
                        cond: Box::new(c),
                        then_block: tb,
                        else_block: eb,
                    },
                })
            }
            ExprKind::Call { name, args } => self.check_call(name, args, span),
        }
    }

    fn check_call(
        &mut self,
        name: &str,
        args: &[Expr],
        span: Span,
    ) -> Result<TypedExpr, CompileError> {
        // Special-case shuffle(a, b, i0, i1, i2, i3)
        if name == "shuffle" {
            if args.len() != 6 {
                return Err(CompileError::new(
                    "shuffle(a, b, i0, i1, i2, i3) expects 6 arguments",
                    Some(span),
                ));
            }
            let a = self.check_expr(&args[0])?;
            let b = self.check_expr(&args[1])?;
            if a.ty != b.ty {
                return Err(CompileError::new(
                    format!("shuffle vectors must have same type ({} vs {})", a.ty, b.ty),
                    Some(span),
                ));
            }
            let mut idx = [0u8; 4];
            for k in 0..4 {
                match args[2 + k].kind {
                    ExprKind::IntLit(v) if (0..=7).contains(&v) => idx[k] = v as u8,
                    _ => {
                        return Err(CompileError::new(
                            "shuffle lane indices must be integer constants in 0..7",
                            Some(args[2 + k].span),
                        ));
                    }
                }
            }
            return Ok(TypedExpr {
                ty: a.ty,
                kind: TypedExprKind::Builtin {
                    name: "shuffle".to_string(),
                    args: vec![a, b],
                    shuffle_indices: Some(idx),
                },
            });
        }

        // Check if it's a user-defined function
        if let Some(&fdecl) = self.funcs.get(name) {
            if self.call_stack.contains(&fdecl.name) {
                return Err(CompileError::new(
                    format!(
                        "recursive call to '{}' is not supported in pure-SIMD mode (use a while loop instead)",
                        name
                    ),
                    Some(span),
                ));
            }
            let sig = self.sigs[name].clone();
            if args.len() != sig.params.len() {
                return Err(CompileError::new(
                    format!(
                        "function '{}' expects {} argument(s), found {}",
                        name,
                        sig.params.len(),
                        args.len()
                    ),
                    Some(span),
                ));
            }
            let mut bound_params = Vec::with_capacity(args.len());
            for (arg_expr, (pname, pty)) in args.iter().zip(sig.params.iter()) {
                let ta = self.check_expr(arg_expr)?;
                if ta.ty != *pty {
                    return Err(CompileError::new(
                        format!(
                            "argument '{}' to '{}' expects {}, found {}",
                            pname, name, pty, ta.ty
                        ),
                        Some(arg_expr.span),
                    ));
                }
                bound_params.push((pname.clone(), *pty, ta));
            }

            // Type-check body in an isolated scope with its parameters
            let saved_scopes = std::mem::take(&mut self.scopes);
            let saved_ret = self.expected_ret;
            let saved_loop = self.loop_depth;
            self.expected_ret = sig.return_ty;
            self.loop_depth = 0;
            self.call_stack.push(fdecl.name.clone());
            self.scopes.push(HashMap::new());
            for (pname, pty, _) in &bound_params {
                self.scopes.last_mut().unwrap().insert(
                    pname.clone(),
                    VarInfo {
                        ty: *pty,
                        mutable: false,
                    },
                );
            }
            let checked_body = self.check_block(&fdecl.body, Some(sig.return_ty))?;
            self.call_stack.pop();
            self.scopes = saved_scopes;
            self.expected_ret = saved_ret;
            self.loop_depth = saved_loop;

            if checked_body.tail_expr.is_none() && !block_has_return(&checked_body) {
                return Err(CompileError::new(
                    format!("function '{}' does not return a value", name),
                    Some(fdecl.span),
                ));
            }

            return Ok(TypedExpr {
                ty: sig.return_ty,
                kind: TypedExprKind::InlineCall {
                    params: bound_params,
                    body: checked_body,
                    ret_ty: sig.return_ty,
                },
            });
        }

        // Otherwise check built-in pure-SIMD intrinsics
        let mut targs = Vec::with_capacity(args.len());
        for a in args {
            targs.push(self.check_expr(a)?);
        }

        let expect_n = |n: usize| -> Result<(), CompileError> {
            if targs.len() != n {
                Err(CompileError::new(
                    format!("intrinsic '{}' expects {} argument(s), found {}", name, n, targs.len()),
                    Some(span),
                ))
            } else {
                Ok(())
            }
        };

        let ty = match name {
            // 0-arg intrinsics
            "lanes" => {
                expect_n(0)?;
                Ty::I32x4
            }
            "lanes_f" => {
                expect_n(0)?;
                Ty::F32x4
            }
            // 1-arg float intrinsics
            "sqrt" | "rsqrt" | "rcp" | "floor" | "ceil" | "round" | "fract" | "sin" | "cos"
            | "tan" | "exp2" | "exp" | "log2" | "log" | "length" | "length3" | "normalize"
            | "normalize3" => {
                expect_n(1)?;
                if targs[0].ty != Ty::F32x4 {
                    return Err(CompileError::new(
                        format!("'{}' requires f32x4, found {}", name, targs[0].ty),
                        Some(span),
                    ));
                }
                Ty::F32x4
            }
            // 1-arg float or int
            "abs" | "sum" | "min_lane" | "max_lane" => {
                expect_n(1)?;
                if targs[0].ty == Ty::Mask4 {
                    return Err(CompileError::new(
                        format!("'{}' requires f32x4 or i32x4, found mask4", name),
                        Some(span),
                    ));
                }
                targs[0].ty
            }
            // 1-arg any vector
            "rotl_lanes" | "rotr_lanes" | "rev_lanes" => {
                expect_n(1)?;
                targs[0].ty
            }
            // 1-arg int
            "popcount" | "clz" => {
                expect_n(1)?;
                if targs[0].ty != Ty::I32x4 {
                    return Err(CompileError::new(
                        format!("'{}' requires i32x4, found {}", name, targs[0].ty),
                        Some(span),
                    ));
                }
                Ty::I32x4
            }
            // 1-arg mask reductions
            "any" | "all" => {
                expect_n(1)?;
                if targs[0].ty != Ty::Mask4 {
                    return Err(CompileError::new(
                        format!("'{}' requires mask4, found {}", name, targs[0].ty),
                        Some(span),
                    ));
                }
                Ty::Mask4
            }
            // Conversions
            "to_float" => {
                expect_n(1)?;
                if targs[0].ty != Ty::I32x4 {
                    return Err(CompileError::new(
                        format!("'to_float' requires i32x4, found {}", targs[0].ty),
                        Some(span),
                    ));
                }
                Ty::F32x4
            }
            "to_int" => {
                expect_n(1)?;
                if targs[0].ty != Ty::F32x4 {
                    return Err(CompileError::new(
                        format!("'to_int' requires f32x4, found {}", targs[0].ty),
                        Some(span),
                    ));
                }
                Ty::I32x4
            }
            "bitcast_float" => {
                expect_n(1)?;
                Ty::F32x4
            }
            "bitcast_int" | "mask_to_int" => {
                expect_n(1)?;
                Ty::I32x4
            }
            "int_to_mask" => {
                expect_n(1)?;
                if targs[0].ty != Ty::I32x4 {
                    return Err(CompileError::new(
                        format!("'int_to_mask' requires i32x4, found {}", targs[0].ty),
                        Some(span),
                    ));
                }
                Ty::Mask4
            }
            // 2-arg float or int
            "min" | "max" => {
                expect_n(2)?;
                if targs[0].ty != targs[1].ty || targs[0].ty == Ty::Mask4 {
                    return Err(CompileError::new(
                        format!(
                            "'{}' requires two matching f32x4 or i32x4 arguments",
                            name
                        ),
                        Some(span),
                    ));
                }
                targs[0].ty
            }
            // 2-arg float
            "dot" | "dot3" | "cross" | "step" | "pow" | "mod" => {
                expect_n(2)?;
                if targs[0].ty != Ty::F32x4 || targs[1].ty != Ty::F32x4 {
                    return Err(CompileError::new(
                        format!("'{}' requires two f32x4 arguments", name),
                        Some(span),
                    ));
                }
                Ty::F32x4
            }
            // 3-arg float or int
            "clamp" => {
                expect_n(3)?;
                if targs[0].ty != targs[1].ty
                    || targs[0].ty != targs[2].ty
                    || targs[0].ty == Ty::Mask4
                {
                    return Err(CompileError::new(
                        "'clamp' requires three matching f32x4 or i32x4 arguments",
                        Some(span),
                    ));
                }
                targs[0].ty
            }
            // 3-arg float
            "fma" | "mix" | "lerp" | "smoothstep" => {
                expect_n(3)?;
                if targs.iter().any(|t| t.ty != Ty::F32x4) {
                    return Err(CompileError::new(
                        format!("'{}' requires three f32x4 arguments", name),
                        Some(span),
                    ));
                }
                Ty::F32x4
            }
            // select(mask, if_true, if_false)
            "select" => {
                expect_n(3)?;
                if targs[0].ty != Ty::Mask4 {
                    return Err(CompileError::new(
                        format!("'select' first argument must be mask4, found {}", targs[0].ty),
                        Some(span),
                    ));
                }
                if targs[1].ty != targs[2].ty {
                    return Err(CompileError::new(
                        format!(
                            "'select' branch types must match ({} vs {})",
                            targs[1].ty, targs[2].ty
                        ),
                        Some(span),
                    ));
                }
                targs[1].ty
            }
            _ => {
                return Err(CompileError::new(
                    format!("unknown function or intrinsic '{}'", name),
                    Some(span),
                ));
            }
        };

        Ok(TypedExpr {
            ty,
            kind: TypedExprKind::Builtin {
                name: name.to_string(),
                args: targs,
                shuffle_indices: None,
            },
        })
    }
}
