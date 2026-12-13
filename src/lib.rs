pub mod ast;
pub mod audit;
pub mod codegen;
pub mod ir;
pub mod lexer;
pub mod parser;
pub mod runtime;
pub mod token;
pub mod types;

use std::fmt;

#[derive(Debug, Clone)]
pub struct CompileError {
    pub message: String,
    pub span: Option<token::Span>,
}

impl CompileError {
    pub fn new(message: impl Into<String>, span: Option<token::Span>) -> Self {
        Self {
            message: message.into(),
            span,
        }
    }

    pub fn format_with_source(&self, filename: &str, source: &str) -> String {
        if let Some(span) = self.span {
            let line_str = source.lines().nth(span.line.saturating_sub(1)).unwrap_or("");
            let caret_pad = " ".repeat(span.col.saturating_sub(1));
            format!(
                "error: {}\n  --> {}:{}:{}\n   |\n{:>3} | {}\n   | {}^",
                self.message, filename, span.line, span.col, span.line, line_str, caret_pad
            )
        } else {
            format!("error: {}", self.message)
        }
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(span) = self.span {
            write!(f, "[{}:{}] {}", span.line, span.col, self.message)
        } else {
            write!(f, "{}", self.message)
        }
    }
}

impl std::error::Error for CompileError {}

pub struct CompiledProgram {
    pub asm: String,
    pub entry_kind: ast::EntryKind,
    pub entry_symbol: String,
    pub return_type: types::Ty,
    pub param_types: Vec<types::Ty>,
    pub emit_types: Vec<types::Ty>,
    pub has_dynamic_emit: bool,
    pub uses_simd_pc: bool,
    pub num_state_slots: usize,
    pub reg_state_slots: usize,
    pub mem_slots_used: usize,
    pub simd_pc_emits: Vec<ir::EmitSite>,
}

pub fn compile_source(source: &str) -> Result<CompiledProgram, CompileError> {
    let tokens = lexer::lex(source)?;
    let program = parser::parse(&tokens)?;
    let checked = types::check_and_inline(&program)?;
    let ir_func = ir::lower(&checked)?;
    let cg = codegen::emit_arm64_neon(&ir_func)?;
    Ok(CompiledProgram {
        asm: cg.asm,
        entry_kind: ir_func.entry_kind,
        entry_symbol: ir_func.symbol,
        return_type: ir_func.return_type,
        param_types: ir_func.param_types,
        emit_types: ir_func.emit_types,
        has_dynamic_emit: ir_func.has_dynamic_emit,
        uses_simd_pc: ir_func.uses_simd_pc,
        num_state_slots: ir_func.num_state_slots,
        reg_state_slots: cg.reg_state_slots,
        mem_slots_used: cg.mem_slots_used,
        simd_pc_emits: ir_func.simd_pc_emits,
    })
}
