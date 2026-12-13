use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use simd_os::audit::audit_compiled;
use simd_os::compile_source;
use simd_os::runtime::{RunOptions, build_native_binary, run_program};

fn usage() {
    eprintln!(
        r#"simd-os (SIMD On Steroids) — a language that compiles to 100% pure ARM64 NEON SIMD

USAGE:
  simdos run <file.sos> [options]     Compile, audit, and run natively
  simdos audit <file.sos> [--disasm]  Verify 100% pure-SIMD machine code via objdump
  simdos asm <file.sos>               Print generated pure ARM64 NEON assembly
  simdos build <file.sos> -o <out>    Build a standalone native ARM64 binary

OPTIONS (for run):
  --width <N>        Render width for visual kernels (default: 80)
  --height <N>       Render height for visual kernels (default: 44)
  --palette <NAME>   Colormap for field kernels: turbo, inferno, plasma, cyber, gray
  --ppm <PATH>       Write high-res PPM image file
  --wav <PATH>       Write 16-bit PCM WAV file (for audio kernels)
  --duration <SEC>   Audio duration in seconds (default: 2.0)
  --bench <N>        Repeat execution N times for benchmarking
  --no-ansi          Skip ANSI terminal preview
  --audit            Print full Pure-SIMD audit report after running
"#
    );
}

fn load_and_compile(path: &str) -> simd_os::CompiledProgram {
    let source = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: could not read '{}': {}", path, e);
            process::exit(1);
        }
    };
    match compile_source(&source) {
        Ok(prog) => prog,
        Err(err) => {
            eprintln!("{}", err.format_with_source(path, &source));
            process::exit(1);
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "-h" | "--help" | "help" => {
            usage();
        }
        "asm" => {
            if args.len() < 3 {
                eprintln!("error: missing input .sos file");
                process::exit(1);
            }
            let prog = load_and_compile(&args[2]);
            print!("{}", prog.asm);
        }
        "audit" => {
            if args.len() < 3 {
                eprintln!("error: missing input .sos file");
                process::exit(1);
            }
            let show_disasm = args.iter().any(|a| a == "--disasm");
            let prog = load_and_compile(&args[2]);
            match audit_compiled(&prog) {
                Ok(report) => {
                    print!("{}", report.format_pretty());
                    if show_disasm {
                        println!("\n{}", report.disassembly);
                    }
                    if !report.is_pure() {
                        process::exit(2);
                    }
                }
                Err(e) => {
                    eprintln!("audit error: {}", e);
                    process::exit(1);
                }
            }
        }
        "build" => {
            if args.len() < 3 {
                eprintln!("error: missing input .sos file");
                process::exit(1);
            }
            let input = &args[2];
            let mut out_path: Option<PathBuf> = None;
            let mut i = 3;
            while i < args.len() {
                if args[i] == "-o" && i + 1 < args.len() {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                    i += 2;
                } else {
                    eprintln!("error: unknown option '{}'", args[i]);
                    process::exit(1);
                }
            }
            let out_path = out_path.unwrap_or_else(|| {
                PathBuf::from(input)
                    .file_stem()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("a.out"))
            });
            let prog = load_and_compile(input);
            // Always verify SIMD purity before emitting binary!
            match audit_compiled(&prog) {
                Ok(r) if r.is_pure() => {}
                Ok(r) => {
                    eprint!("{}", r.format_pretty());
                    process::exit(2);
                }
                Err(e) => {
                    eprintln!("audit error: {}", e);
                    process::exit(1);
                }
            }
            if let Err(e) = build_native_binary(&prog, &out_path) {
                eprintln!("build error: {}", e);
                process::exit(1);
            }
            println!(
                "built {} (100% pure ARM64 NEON SIMD)",
                out_path.display()
            );
        }
        "run" => {
            if args.len() < 3 {
                eprintln!("error: missing input .sos file");
                process::exit(1);
            }
            let input = &args[2];
            let mut opts = RunOptions::default();
            let mut show_audit = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--width" if i + 1 < args.len() => {
                        opts.width = args[i + 1].parse().unwrap_or(80);
                        i += 2;
                    }
                    "--height" if i + 1 < args.len() => {
                        opts.height = args[i + 1].parse().unwrap_or(44);
                        i += 2;
                    }
                    "--palette" if i + 1 < args.len() => {
                        opts.palette = args[i + 1].clone();
                        i += 2;
                    }
                    "--ppm" if i + 1 < args.len() => {
                        opts.ppm_out = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--wav" if i + 1 < args.len() => {
                        opts.wav_out = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--duration" if i + 1 < args.len() => {
                        opts.duration_secs = args[i + 1].parse().unwrap_or(2.0);
                        i += 2;
                    }
                    "--bench" if i + 1 < args.len() => {
                        opts.bench_iters = args[i + 1].parse().unwrap_or(1);
                        i += 2;
                    }
                    "--no-ansi" => {
                        opts.no_ansi = true;
                        i += 1;
                    }
                    "--audit" => {
                        show_audit = true;
                        i += 1;
                    }
                    other => {
                        eprintln!("error: unknown option '{}'", other);
                        process::exit(1);
                    }
                }
            }

            let prog = load_and_compile(input);
            let report = match audit_compiled(&prog) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("audit error: {}", e);
                    process::exit(1);
                }
            };
            if !report.is_pure() {
                eprint!("{}", report.format_pretty());
                process::exit(2);
            }

            match run_program(&prog, &opts) {
                Ok(stdout) => {
                    print!("{}", stdout);
                    if show_audit {
                        println!();
                        print!("{}", report.format_pretty());
                    }
                }
                Err(e) => {
                    eprintln!("{}", e);
                    process::exit(1);
                }
            }
        }
        other => {
            eprintln!("error: unknown subcommand '{}'", other);
            usage();
            process::exit(1);
        }
    }
}
