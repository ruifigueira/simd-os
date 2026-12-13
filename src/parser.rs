use crate::CompileError;
use crate::ast::*;
use crate::token::{Span, Token, TokenKind};

pub fn parse(tokens: &[Token]) -> Result<Program, CompileError> {
    let mut p = Parser { tokens, pos: 0 };
    p.parse_program()
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_next(&self) -> &Token {
        &self.tokens[(self.pos + 1).min(self.tokens.len() - 1)]
    }

    fn advance(&mut self) -> &Token {
        let tok = &self.tokens[self.pos.min(self.tokens.len() - 1)];
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, kind: &TokenKind) -> bool {
        std::mem::discriminant(&self.peek().kind) == std::mem::discriminant(kind)
    }

    fn expect(&mut self, kind: &TokenKind, msg: &str) -> Result<Span, CompileError> {
        if self.check(kind) {
            Ok(self.advance().span)
        } else {
            Err(CompileError::new(
                format!("expected {}, found {:?}", msg, self.peek().kind),
                Some(self.peek().span),
            ))
        }
    }

    fn expect_ident(&mut self, msg: &str) -> Result<(String, Span), CompileError> {
        let tok = self.peek().clone();
        if let TokenKind::Ident(s) = tok.kind {
            self.advance();
            Ok((s, tok.span))
        } else {
            Err(CompileError::new(
                format!("expected {}, found {:?}", msg, tok.kind),
                Some(tok.span),
            ))
        }
    }

    fn parse_program(&mut self) -> Result<Program, CompileError> {
        let mut consts = Vec::new();
        let mut functions = Vec::new();
        while !self.check(&TokenKind::Eof) {
            match self.peek().kind {
                TokenKind::Const => consts.push(self.parse_const()?),
                TokenKind::Fn => functions.push(self.parse_func(false)?),
                TokenKind::Kernel => functions.push(self.parse_func(true)?),
                _ => {
                    return Err(CompileError::new(
                        format!(
                            "expected 'fn', 'kernel', or 'const' at top level, found {:?}",
                            self.peek().kind
                        ),
                        Some(self.peek().span),
                    ));
                }
            }
        }
        Ok(Program { consts, functions })
    }

    fn parse_const(&mut self) -> Result<ConstDecl, CompileError> {
        let span = self.advance().span; // const
        let (name, _) = self.expect_ident("constant name")?;
        let ty = if self.check(&TokenKind::Colon) {
            self.advance();
            Some(self.expect_ident("type name")?.0)
        } else {
            None
        };
        self.expect(&TokenKind::Eq, "'='")?;
        let value = self.parse_expr()?;
        self.expect(&TokenKind::Semi, "';'")?;
        Ok(ConstDecl {
            name,
            ty,
            value,
            span,
        })
    }

    fn parse_func(&mut self, is_kernel: bool) -> Result<FuncDecl, CompileError> {
        let span = self.advance().span; // fn or kernel
        let (name, _) = self.expect_ident("function name")?;
        self.expect(&TokenKind::LParen, "'('")?;
        let mut params = Vec::new();
        if !self.check(&TokenKind::RParen) {
            loop {
                let (pname, pspan) = self.expect_ident("parameter name")?;
                self.expect(&TokenKind::Colon, "':'")?;
                let (pty, _) = self.expect_ident("parameter type")?;
                params.push(Param {
                    name: pname,
                    ty: pty,
                    span: pspan,
                });
                if self.check(&TokenKind::Comma) {
                    self.advance();
                    if self.check(&TokenKind::RParen) {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen, "')'")?;
        let return_ty = if self.check(&TokenKind::Arrow) {
            self.advance();
            self.expect_ident("return type")?.0
        } else {
            "f32x4".to_string()
        };
        let body = self.parse_block()?;
        Ok(FuncDecl {
            is_kernel,
            name,
            params,
            return_ty,
            body,
            span,
        })
    }

    fn parse_block(&mut self) -> Result<Block, CompileError> {
        let span = self.expect(&TokenKind::LBrace, "'{'")?;
        let mut stmts = Vec::new();
        let mut tail_expr = None;
        while !self.check(&TokenKind::RBrace) && !self.check(&TokenKind::Eof) {
            match self.peek().kind {
                TokenKind::Let => stmts.push(self.parse_let()?),
                TokenKind::While => stmts.push(self.parse_while()?),
                TokenKind::Repeat => stmts.push(self.parse_repeat()?),
                TokenKind::Break => {
                    let span = self.advance().span;
                    self.expect(&TokenKind::Semi, "';'")?;
                    stmts.push(Stmt::Break { span });
                }
                TokenKind::Continue => {
                    let span = self.advance().span;
                    self.expect(&TokenKind::Semi, "';'")?;
                    stmts.push(Stmt::Continue { span });
                }
                TokenKind::Emit => stmts.push(self.parse_emit()?),
                TokenKind::Return => stmts.push(self.parse_return()?),
                TokenKind::If => {
                    // Could be an if statement OR an if-expression as tail_expr / part of expr!
                    let if_stmt_or_expr = self.parse_if_stmt_or_tail()?;
                    match if_stmt_or_expr {
                        IfParsed::Stmt(s) => stmts.push(s),
                        IfParsed::TailExpr(e) => {
                            tail_expr = Some(Box::new(e));
                            break;
                        }
                    }
                }
                TokenKind::Ident(_) if self.is_assign_ahead() => {
                    stmts.push(self.parse_assign()?);
                }
                _ => {
                    let expr = self.parse_expr()?;
                    if self.check(&TokenKind::Semi) {
                        let sspan = expr.span;
                        self.advance();
                        stmts.push(Stmt::Expr { expr, span: sspan });
                    } else if self.check(&TokenKind::RBrace) {
                        tail_expr = Some(Box::new(expr));
                        break;
                    } else {
                        return Err(CompileError::new(
                            format!("expected ';' or '}}', found {:?}", self.peek().kind),
                            Some(self.peek().span),
                        ));
                    }
                }
            }
        }
        self.expect(&TokenKind::RBrace, "'}'")?;
        Ok(Block {
            stmts,
            tail_expr,
            span,
        })
    }

    fn is_assign_ahead(&self) -> bool {
        matches!(
            self.peek_next().kind,
            TokenKind::Eq
                | TokenKind::PlusEq
                | TokenKind::MinusEq
                | TokenKind::StarEq
                | TokenKind::SlashEq
        )
    }

    fn parse_let(&mut self) -> Result<Stmt, CompileError> {
        let span = self.advance().span; // let
        let mutable = if self.check(&TokenKind::Mut) {
            self.advance();
            true
        } else {
            false
        };
        let (name, _) = self.expect_ident("variable name")?;
        let ty = if self.check(&TokenKind::Colon) {
            self.advance();
            Some(self.expect_ident("type name")?.0)
        } else {
            None
        };
        self.expect(&TokenKind::Eq, "'='")?;
        let value = self.parse_expr()?;
        self.expect(&TokenKind::Semi, "';'")?;
        Ok(Stmt::Let {
            name,
            mutable,
            ty,
            value,
            span,
        })
    }

    fn parse_assign(&mut self) -> Result<Stmt, CompileError> {
        let (name, span) = self.expect_ident("variable name")?;
        let op = match self.advance().kind {
            TokenKind::Eq => AssignOp::Set,
            TokenKind::PlusEq => AssignOp::Add,
            TokenKind::MinusEq => AssignOp::Sub,
            TokenKind::StarEq => AssignOp::Mul,
            TokenKind::SlashEq => AssignOp::Div,
            ref k => {
                return Err(CompileError::new(
                    format!("expected assignment operator, found {:?}", k),
                    Some(span),
                ));
            }
        };
        let value = self.parse_expr()?;
        self.expect(&TokenKind::Semi, "';'")?;
        Ok(Stmt::Assign {
            name,
            op,
            value,
            span,
        })
    }

    fn parse_if_stmt_or_tail(&mut self) -> Result<IfParsed, CompileError> {
        let span = self.advance().span; // if
        let cond = self.parse_cond_expr()?;
        let then_block = self.parse_block()?;
        let else_block = if self.check(&TokenKind::Else) {
            self.advance();
            if self.check(&TokenKind::If) {
                let nested = self.parse_if_stmt_or_tail()?;
                match nested {
                    IfParsed::Stmt(s) => Some(Block {
                        stmts: vec![s],
                        tail_expr: None,
                        span,
                    }),
                    IfParsed::TailExpr(e) => Some(Block {
                        stmts: vec![],
                        tail_expr: Some(Box::new(e)),
                        span,
                    }),
                }
            } else {
                Some(self.parse_block()?)
            }
        } else {
            None
        };

        // If both branches have tail expressions and we're at '}' (or optional ';'), treat as tail expr
        if let Some(ref eb) = else_block {
            if then_block.tail_expr.is_some()
                && eb.tail_expr.is_some()
                && self.check(&TokenKind::RBrace)
            {
                return Ok(IfParsed::TailExpr(Expr {
                    kind: ExprKind::IfExpr {
                        cond: Box::new(cond),
                        then_block,
                        else_block: else_block.unwrap(),
                    },
                    span,
                }));
            }
        }
        if self.check(&TokenKind::Semi) {
            self.advance();
        }
        Ok(IfParsed::Stmt(Stmt::If {
            cond,
            then_block,
            else_block,
            span,
        }))
    }

    fn parse_cond_expr(&mut self) -> Result<Expr, CompileError> {
        if self.check(&TokenKind::LParen) {
            self.advance();
            let e = self.parse_expr()?;
            self.expect(&TokenKind::RParen, "')'")?;
            Ok(e)
        } else {
            self.parse_expr()
        }
    }

    fn parse_while(&mut self) -> Result<Stmt, CompileError> {
        let span = self.advance().span; // while
        let cond = self.parse_cond_expr()?;
        let body = self.parse_block()?;
        Ok(Stmt::While { cond, body, span })
    }

    fn parse_repeat(&mut self) -> Result<Stmt, CompileError> {
        let span = self.advance().span; // repeat
        let tok = self.peek().clone();
        let count = match tok.kind {
            TokenKind::Int(n) if n >= 0 => {
                self.advance();
                n as usize
            }
            _ => {
                return Err(CompileError::new(
                    "repeat requires a non-negative integer constant count",
                    Some(tok.span),
                ));
            }
        };
        if count > 4096 {
            return Err(CompileError::new(
                "repeat unroll count exceeds maximum (4096); use a while loop instead",
                Some(span),
            ));
        }
        let body = self.parse_block()?;
        Ok(Stmt::Repeat { count, body, span })
    }

    fn parse_emit(&mut self) -> Result<Stmt, CompileError> {
        let span = self.advance().span; // emit
        let value = if self.check(&TokenKind::LParen) {
            self.advance();
            let v = self.parse_expr()?;
            self.expect(&TokenKind::RParen, "')'")?;
            v
        } else {
            self.parse_expr()?
        };
        self.expect(&TokenKind::Semi, "';'")?;
        Ok(Stmt::Emit { value, span })
    }

    fn parse_return(&mut self) -> Result<Stmt, CompileError> {
        let span = self.advance().span; // return
        let value = self.parse_expr()?;
        self.expect(&TokenKind::Semi, "';'")?;
        Ok(Stmt::Return { value, span })
    }

    // Precedence climbing
    fn parse_expr(&mut self) -> Result<Expr, CompileError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_and()?;
        while self.check(&TokenKind::PipePipe) {
            let span = self.advance().span;
            let rhs = self.parse_and()?;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::Or,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_bitor()?;
        while self.check(&TokenKind::AmpAmp) {
            let span = self.advance().span;
            let rhs = self.parse_bitor()?;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::And,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_bitxor()?;
        while self.check(&TokenKind::Pipe) {
            let span = self.advance().span;
            let rhs = self.parse_bitxor()?;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::BitOr,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_bitand()?;
        while self.check(&TokenKind::Caret) {
            let span = self.advance().span;
            let rhs = self.parse_bitand()?;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::BitXor,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_cmp()?;
        while self.check(&TokenKind::Amp) {
            let span = self.advance().span;
            let rhs = self.parse_cmp()?;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op: BinOp::BitAnd,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_shift()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::EqEq => BinOp::Eq,
                TokenKind::BangEq => BinOp::Ne,
                TokenKind::Lt => BinOp::Lt,
                TokenKind::LtEq => BinOp::Le,
                TokenKind::Gt => BinOp::Gt,
                TokenKind::GtEq => BinOp::Ge,
                _ => break,
            };
            let span = self.advance().span;
            let rhs = self.parse_shift()?;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Shl => BinOp::Shl,
                TokenKind::Shr => BinOp::Shr,
                _ => break,
            };
            let span = self.advance().span;
            let rhs = self.parse_add()?;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            let span = self.advance().span;
            let rhs = self.parse_mul()?;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                _ => break,
            };
            let span = self.advance().span;
            let rhs = self.parse_unary()?;
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, CompileError> {
        let span = self.peek().span;
        match self.peek().kind {
            TokenKind::Minus => {
                self.advance();
                let expr = self.parse_unary()?;
                // Fold negative numeric literal directly for convenience
                match expr.kind {
                    ExprKind::IntLit(v) => Ok(Expr {
                        kind: ExprKind::IntLit(v.wrapping_neg()),
                        span,
                    }),
                    ExprKind::FloatLit(v) => Ok(Expr {
                        kind: ExprKind::FloatLit(-v),
                        span,
                    }),
                    _ => Ok(Expr {
                        kind: ExprKind::Unary {
                            op: UnaryOp::Neg,
                            expr: Box::new(expr),
                        },
                        span,
                    }),
                }
            }
            TokenKind::Bang => {
                self.advance();
                let expr = self.parse_unary()?;
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(expr),
                    },
                    span,
                })
            }
            TokenKind::Tilde => {
                self.advance();
                let expr = self.parse_unary()?;
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: UnaryOp::BitNot,
                        expr: Box::new(expr),
                    },
                    span,
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, CompileError> {
        let mut expr = self.parse_primary()?;
        while self.check(&TokenKind::Dot) {
            let dot_span = self.advance().span;
            let (swiz, span) = self.expect_ident("swizzle mask (e.g. .x, .xyzw, .bgra)")?;
            let lanes = parse_swizzle(&swiz, span)?;
            expr = Expr {
                kind: ExprKind::Swizzle {
                    expr: Box::new(expr),
                    lanes,
                },
                span: dot_span,
            };
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, CompileError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Int(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::IntLit(v),
                    span: tok.span,
                })
            }
            TokenKind::Float(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::FloatLit(v),
                    span: tok.span,
                })
            }
            TokenKind::Bool(v) => {
                self.advance();
                Ok(Expr {
                    kind: ExprKind::BoolLit(v),
                    span: tok.span,
                })
            }
            TokenKind::LParen => {
                self.advance();
                let e = self.parse_expr()?;
                self.expect(&TokenKind::RParen, "')'")?;
                Ok(e)
            }
            TokenKind::LBracket => {
                self.advance();
                let mut elems = Vec::new();
                if !self.check(&TokenKind::RBracket) {
                    loop {
                        elems.push(self.parse_expr()?);
                        if self.check(&TokenKind::Comma) {
                            self.advance();
                            if self.check(&TokenKind::RBracket) {
                                break;
                            }
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&TokenKind::RBracket, "']'")?;
                if elems.len() != 4 {
                    return Err(CompileError::new(
                        format!(
                            "vector literal must have exactly 4 lanes, found {}",
                            elems.len()
                        ),
                        Some(tok.span),
                    ));
                }
                Ok(Expr {
                    kind: ExprKind::VecLit(elems),
                    span: tok.span,
                })
            }
            TokenKind::If => {
                self.advance();
                let cond = self.parse_cond_expr()?;
                let then_block = self.parse_block()?;
                self.expect(&TokenKind::Else, "'else' in if-expression")?;
                let else_block = if self.check(&TokenKind::If) {
                    let nested = self.parse_primary()?;
                    Block {
                        stmts: vec![],
                        tail_expr: Some(Box::new(nested)),
                        span: tok.span,
                    }
                } else {
                    self.parse_block()?
                };
                Ok(Expr {
                    kind: ExprKind::IfExpr {
                        cond: Box::new(cond),
                        then_block,
                        else_block,
                    },
                    span: tok.span,
                })
            }
            TokenKind::Ident(name) => {
                self.advance();
                if self.check(&TokenKind::LParen) {
                    self.advance();
                    let mut args = Vec::new();
                    if !self.check(&TokenKind::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if self.check(&TokenKind::Comma) {
                                self.advance();
                                if self.check(&TokenKind::RParen) {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect(&TokenKind::RParen, "')'")?;
                    Ok(Expr {
                        kind: ExprKind::Call { name, args },
                        span: tok.span,
                    })
                } else {
                    Ok(Expr {
                        kind: ExprKind::Var(name),
                        span: tok.span,
                    })
                }
            }
            _ => Err(CompileError::new(
                format!("unexpected token {:?} in expression", tok.kind),
                Some(tok.span),
            )),
        }
    }
}

enum IfParsed {
    Stmt(Stmt),
    TailExpr(Expr),
}

fn parse_swizzle(s: &str, span: Span) -> Result<[u8; 4], CompileError> {
    let lane_of = |c: char| -> Option<u8> {
        match c {
            'x' | 'r' => Some(0),
            'y' | 'g' => Some(1),
            'z' | 'b' => Some(2),
            'w' | 'a' => Some(3),
            _ => None,
        }
    };
    let chars: Vec<char> = s.chars().collect();
    match chars.len() {
        1 => {
            let l = lane_of(chars[0]).ok_or_else(|| {
                CompileError::new(
                    format!("invalid swizzle '.{}' (use x/y/z/w or r/g/b/a)", s),
                    Some(span),
                )
            })?;
            Ok([l, l, l, l])
        }
        4 => {
            let mut out = [0u8; 4];
            for (idx, &c) in chars.iter().enumerate() {
                out[idx] = lane_of(c).ok_or_else(|| {
                    CompileError::new(
                        format!("invalid swizzle '.{}' (use x/y/z/w or r/g/b/a)", s),
                        Some(span),
                    )
                })?;
            }
            Ok(out)
        }
        _ => Err(CompileError::new(
            format!(
                "swizzle '.{}' must have 1 lane (broadcast) or 4 lanes, found {}",
                s,
                chars.len()
            ),
            Some(span),
        )),
    }
}
