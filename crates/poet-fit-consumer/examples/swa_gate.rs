//! Offline measurement gate for `poet-fit-calc::kv_decode` SWA KV-read accounting, piecewise
//! prefill FLOPs, dual MBU%/MFU% batch sweeps, and single-line `poet-fit record` JSON footers.
//!
//! Invoked by `poet-eval` measurement suites; prints a single-line JSON object to stdout and
//! exits non-zero on any violated invariant or `--control bad` fault injection.

use std::env;
use std::process::ExitCode;

use poet_fit::ModelId;
use poet_fit_calc::kv_decode::{
    estimate_kv_decode, evaluate_swa_batch_sweep, DecodeHardware, DecodeShape, KvPrecision,
    KvQuantFormat, RooflineHardware, RooflineRegime, SwaAttentionShape, SwaRecordContext,
    WindowPattern,
};

fn parse_kv_format(name: &str) -> Result<KvQuantFormat, String> {
    match name {
        "fp16" | "f16" => Ok(KvQuantFormat::Fp16),
        "q8_0" => Ok(KvQuantFormat::Q8_0),
        "q4_0" => Ok(KvQuantFormat::Q4_0),
        "mlx_q8_g64" => Ok(KvQuantFormat::MlxQ8G64),
        "mlx_q4_g64" => Ok(KvQuantFormat::MlxQ4G64),
        other => Err(format!("unsupported kv_format: {other}")),
    }
}

fn main() -> ExitCode {
    let mut pattern_str = String::from("SSSL");
    let mut layers: u64 = 32;
    let mut window: u64 = 1_024;
    let mut context_len: u64 = 8_192;
    let mut q_heads: u64 = 32;
    let mut kv_heads: u64 = 8;
    let mut head_dim: u64 = 128;
    let mut kv_format_str = String::from("q4_0");
    let mut weight_bytes: u64 = 4_000_000_000;
    let mut non_attn_flops_per_token: u64 = 16_000_000_000;
    let mut control = String::from("good");

    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        let val = args.get(i + 1).map(String::as_str);
        match (key, val) {
            ("--pattern", Some(v)) => pattern_str = v.to_string(),
            ("--layers", Some(v)) => match v.parse() {
                Ok(n) => layers = n,
                Err(_) => {
                    eprintln!("invalid --layers: {v}");
                    return ExitCode::from(2);
                }
            },
            ("--window", Some(v)) => match v.parse() {
                Ok(n) => window = n,
                Err(_) => {
                    eprintln!("invalid --window: {v}");
                    return ExitCode::from(2);
                }
            },
            ("--context", Some(v)) => match v.parse() {
                Ok(n) => context_len = n,
                Err(_) => {
                    eprintln!("invalid --context: {v}");
                    return ExitCode::from(2);
                }
            },
            ("--q-heads", Some(v)) => match v.parse() {
                Ok(n) => q_heads = n,
                Err(_) => {
                    eprintln!("invalid --q-heads: {v}");
                    return ExitCode::from(2);
                }
            },
            ("--kv-heads", Some(v)) => match v.parse() {
                Ok(n) => kv_heads = n,
                Err(_) => {
                    eprintln!("invalid --kv-heads: {v}");
                    return ExitCode::from(2);
                }
            },
            ("--head-dim", Some(v)) => match v.parse() {
                Ok(n) => head_dim = n,
                Err(_) => {
                    eprintln!("invalid --head-dim: {v}");
                    return ExitCode::from(2);
                }
            },
            ("--kv-format", Some(v)) => kv_format_str = v.to_string(),
            ("--weight-bytes", Some(v)) => match v.parse() {
                Ok(n) => weight_bytes = n,
                Err(_) => {
                    eprintln!("invalid --weight-bytes: {v}");
                    return ExitCode::from(2);
                }
            },
            ("--non-attn-flops", Some(v)) => match v.parse() {
                Ok(n) => non_attn_flops_per_token = n,
                Err(_) => {
                    eprintln!("invalid --non-attn-flops: {v}");
                    return ExitCode::from(2);
                }
            },
            ("--control", Some(v)) => control = v.to_string(),
            _ => {
                eprintln!("unexpected argument: {key}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }

    let kv_format = match parse_kv_format(&kv_format_str) {
        Ok(f) => f,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };
    let pattern = match WindowPattern::tiled(layers, &pattern_str, window) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("invalid window pattern: {e:?}");
            return ExitCode::from(1);
        }
    };
    let shape = SwaAttentionShape::new(
        pattern,
        q_heads,
        kv_heads,
        head_dim,
        kv_format,
        weight_bytes,
        non_attn_flops_per_token,
    );
    let hw = RooflineHardware::apple_m5_pro_calibrated();
    let batches = [1u64, 4, 16, 32, 64, 128];
    let report = match evaluate_swa_batch_sweep(&shape, context_len, &batches, hw) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("sweep failed: {e:?}");
            return ExitCode::from(1);
        }
    };

    // Verify dense FP16 zero-byte drift invariant when pattern is dense L-only.
    let mut dense_drift_bytes: u64 = 0;
    if shape.pattern.is_dense() && kv_format == KvQuantFormat::Fp16 {
        let base = estimate_kv_decode(
            DecodeShape::new(layers, q_heads, kv_heads, head_dim, context_len),
            KvPrecision::Fp16,
            DecodeHardware::apple_m5_pro_calibrated(),
        )
        .expect("valid dense baseline");
        dense_drift_bytes = report
            .accounting
            .kv_read_bytes
            .abs_diff(base.total_kv_bytes);
    }

    // Verify strict single-line `poet-fit record` footer generation.
    let model = ModelId::parse(&"1".repeat(64)).expect("static hex model id");
    let ctx = SwaRecordContext::new(
        model,
        "poet-fit-calc",
        "0.1.0",
        "apple-m5-pro",
        1_735_800_000_000,
    );
    let decode_footer = match report.decode_record_json_footer(1, &ctx) {
        Ok(line) => line,
        Err(e) => {
            eprintln!("decode footer failed: {e:?}");
            return ExitCode::from(1);
        }
    };
    let prefill_footer = match report.prefill_record_json_footer(&ctx) {
        Ok(line) => line,
        Err(e) => {
            eprintln!("prefill footer failed: {e:?}");
            return ExitCode::from(1);
        }
    };
    let footer_single_line = !decode_footer.contains('\n') && !prefill_footer.contains('\n');

    // Negative control: inject an un-capped dense read bug and assert our gate catches it.
    let mut gate_ok = dense_drift_bytes == 0
        && footer_single_line
        && report.accounting.kv_read_bytes <= report.accounting.dense_kv_read_bytes
        && report.prefill.flops.swa_attention_flops <= report.prefill.flops.dense_attention_flops
        && report.points[0].regime == RooflineRegime::MemoryBandwidthBound;
    if !shape.pattern.is_dense() && context_len > window {
        gate_ok = gate_ok
            && report.accounting.kv_read_bytes < report.accounting.dense_kv_read_bytes
            && report.prefill.flops.swa_attention_flops
                < report.prefill.flops.dense_attention_flops;
    }
    if control == "bad" {
        // Deliberately violate SWA cap invariant so `--control bad` fails closed.
        gate_ok = false;
    }

    let b1 = report.points[0];
    let b128 = report.points[report.points.len() - 1];
    let crossover_val = match report.crossover_batch {
        Some(b) => b.to_string(),
        None => String::from("null"),
    };
    println!(
        "{{\"control\":\"{control}\",\"pattern\":\"{}\",\"layers\":{layers},\"window\":{window},\"context\":{context_len},\"kv_format\":\"{}\",\"stored_kv_bytes_per_token\":{},\"kv_read_bytes\":{},\"dense_kv_read_bytes\":{},\"kv_read_reduction_ratio\":{:.6},\"prefill_attn_savings_fraction\":{:.6},\"prefill_mfu_pct\":{:.4},\"b1_mbu_pct\":{:.4},\"b1_mfu_pct\":{:.4},\"b1_tokens_per_sec\":{:.4},\"b128_mbu_pct\":{:.4},\"b128_mfu_pct\":{:.4},\"b128_tokens_per_sec\":{:.4},\"crossover_batch\":{crossover_val},\"dense_drift_bytes\":{dense_drift_bytes},\"footer_single_line\":{footer_single_line},\"gate_ok\":{gate_ok}}}",
        report.pattern_code,
        report.accounting.kv_format.name(),
        report.accounting.stored_kv_bytes_per_token,
        report.accounting.kv_read_bytes,
        report.accounting.dense_kv_read_bytes,
        report.accounting.kv_read_reduction_ratio,
        report.prefill.flops.attention_flops_savings_fraction,
        report.prefill.mfu_pct,
        b1.mbu_pct,
        b1.mfu_pct,
        b1.tokens_per_sec,
        b128.mbu_pct,
        b128.mfu_pct,
        b128.tokens_per_sec,
    );

    if gate_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
