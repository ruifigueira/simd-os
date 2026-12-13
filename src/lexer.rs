use crate::CompileError;
use crate::token::{Span, Token, TokenKind};

pub fn lex(src: &str) -> Result<Vec<Token>, CompileError> {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut line = 1usize;
    let mut col = 1usize;
    let mut tokens = Vec::new();

    while i < len {
        let b = bytes[i];
        // Whitespace
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            col += 1;
            continue;
        }
        if b == b'\n' {
            i += 1;
            line += 1;
            col = 1;
            continue;
        }
        // Line comment //
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment /* ... */
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start_span = Span { line, col };
            i += 2;
            col += 2;
            let mut closed = false;
            while i + 1 < len {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    col += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    line += 1;
                    col = 1;
                } else {
                    col += 1;
                }
                i += 1;
            }
            if !closed {
                return Err(CompileError::new("unterminated block comment", Some(start_span)));
            }
            continue;
        }

        let span = Span { line, col };

        // Numbers (hex int, dec int, or float)
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && i + 1 < len && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
                i += 2;
                col += 2;
                let hex_start = i;
                while i < len && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
                if i == hex_start {
                    return Err(CompileError::new("expected hex digits after 0x", Some(span)));
                }
                let cleaned: String = src[hex_start..i].chars().filter(|&c| c != '_').collect();
                let val = u32::from_str_radix(&cleaned, 16).map_err(|_| {
                    CompileError::new(format!("invalid hex literal '{}'", &src[start..i]), Some(span))
                })? as i32;
                tokens.push(Token {
                    kind: TokenKind::Int(val),
                    span,
                });
                continue;
            }

            let mut is_float = false;
            while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
                col += 1;
            }
            if i < len && bytes[i] == b'.' && (i + 1 < len && bytes[i + 1].is_ascii_digit()) {
                is_float = true;
                i += 1;
                col += 1;
                while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                    col += 1;
                }
            }
            if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                is_float = true;
                i += 1;
                col += 1;
                if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                    col += 1;
                }
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                    col += 1;
                }
            }

            let cleaned: String = src[start..i].chars().filter(|&c| c != '_').collect();
            if is_float {
                let val: f32 = cleaned.parse().map_err(|_| {
                    CompileError::new(format!("invalid float literal '{}'", &src[start..i]), Some(span))
                })?;
                tokens.push(Token {
                    kind: TokenKind::Float(val),
                    span,
                });
            } else {
                let val: i64 = cleaned.parse().map_err(|_| {
                    CompileError::new(format!("invalid integer literal '{}'", &src[start..i]), Some(span))
                })?;
                if val < i32::MIN as i64 || val > u32::MAX as i64 {
                    return Err(CompileError::new(
                        format!("integer literal '{}' out of 32-bit range", &src[start..i]),
                        Some(span),
                    ));
                }
                tokens.push(Token {
                    kind: TokenKind::Int(val as i32),
                    span,
                });
            }
            continue;
        }

        // Identifiers & keywords
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
                col += 1;
            }
            let ident = &src[start..i];
            let kind = match ident {
                "fn" => TokenKind::Fn,
                "kernel" => TokenKind::Kernel,
                "let" => TokenKind::Let,
                "mut" => TokenKind::Mut,
                "if" => TokenKind::If,
                "else" => TokenKind::Else,
                "while" => TokenKind::While,
                "repeat" => TokenKind::Repeat,
                "break" => TokenKind::Break,
                "continue" => TokenKind::Continue,
                "return" => TokenKind::Return,
                "emit" => TokenKind::Emit,
                "const" => TokenKind::Const,
                "true" => TokenKind::Bool(true),
                "false" => TokenKind::Bool(false),
                _ => TokenKind::Ident(ident.to_string()),
            };
            tokens.push(Token { kind, span });
            continue;
        }

        // Two-character operators
        let next = if i + 1 < len { Some(bytes[i + 1]) } else { None };
        let two = match (b, next) {
            (b'-', Some(b'>')) => Some(TokenKind::Arrow),
            (b'+', Some(b'=')) => Some(TokenKind::PlusEq),
            (b'-', Some(b'=')) => Some(TokenKind::MinusEq),
            (b'*', Some(b'=')) => Some(TokenKind::StarEq),
            (b'/', Some(b'=')) => Some(TokenKind::SlashEq),
            (b'=', Some(b'=')) => Some(TokenKind::EqEq),
            (b'!', Some(b'=')) => Some(TokenKind::BangEq),
            (b'<', Some(b'=')) => Some(TokenKind::LtEq),
            (b'>', Some(b'=')) => Some(TokenKind::GtEq),
            (b'<', Some(b'<')) => Some(TokenKind::Shl),
            (b'>', Some(b'>')) => Some(TokenKind::Shr),
            (b'&', Some(b'&')) => Some(TokenKind::AmpAmp),
            (b'|', Some(b'|')) => Some(TokenKind::PipePipe),
            _ => None,
        };
        if let Some(kind) = two {
            tokens.push(Token { kind, span });
            i += 2;
            col += 2;
            continue;
        }

        // Single-character tokens
        let one = match b {
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b'[' => TokenKind::LBracket,
            b']' => TokenKind::RBracket,
            b',' => TokenKind::Comma,
            b':' => TokenKind::Colon,
            b';' => TokenKind::Semi,
            b'.' => TokenKind::Dot,
            b'+' => TokenKind::Plus,
            b'-' => TokenKind::Minus,
            b'*' => TokenKind::Star,
            b'/' => TokenKind::Slash,
            b'=' => TokenKind::Eq,
            b'<' => TokenKind::Lt,
            b'>' => TokenKind::Gt,
            b'&' => TokenKind::Amp,
            b'|' => TokenKind::Pipe,
            b'^' => TokenKind::Caret,
            b'!' => TokenKind::Bang,
            b'~' => TokenKind::Tilde,
            _ => {
                return Err(CompileError::new(
                    format!("unexpected character '{}'", b as char),
                    Some(span),
                ));
            }
        };
        tokens.push(Token { kind: one, span });
        i += 1;
        col += 1;
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span { line, col },
    });
    Ok(tokens)
}
