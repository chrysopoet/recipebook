//! End-to-end verification that the single-line JSON footer emitted by
//! `poet_fit_calc::kv_decode::SwaBatchSweepReport` conforms to `poet-fit`'s published `record`
//! JSON schema and is accepted verbatim by `poet-fit record --json`.

mod common;

use common::{assert_valid, json, Env};
use poet_fit::ModelId;
use poet_fit_calc::kv_decode::{
    evaluate_swa_batch_sweep, KvQuantFormat, RooflineHardware, SwaAttentionShape, SwaRecordContext,
    WindowPattern,
};

#[test]
fn swa_decode_and_prefill_json_footers_pass_schema_and_poet_fit_record_cli() {
    let env = Env::empty();
    let shape = SwaAttentionShape::new(
        WindowPattern::tiled(32, "SSSL", 1_024).expect("SSSL pattern"),
        32,
        8,
        128,
        KvQuantFormat::Q4_0,
        4_000_000_000,
        16_000_000_000,
    );
    let report = evaluate_swa_batch_sweep(
        &shape,
        8_192,
        &[1, 8, 32, 64],
        RooflineHardware::apple_m5_pro_calibrated(),
    )
    .expect("batch sweep");

    let model = ModelId::parse(&"c".repeat(64)).expect("model id");
    let ctx = SwaRecordContext::new(
        model,
        "poet-fit-calc",
        "0.1.0",
        "apple-m5-pro",
        1_735_800_000_000,
    );

    // 1. Rendered multi-line report's final line is a strict single-line `poet-fit record` footer.
    let rendered = report
        .render_with_record_footer(1, &ctx)
        .expect("render report");
    let decode_footer = rendered.lines().last().expect("final footer line");
    let decode_input_json = json(decode_footer.as_bytes());
    assert_eq!(decode_input_json["fact"], "generation_tokens_per_second");
    assert_eq!(decode_input_json["conditions"]["cache_type"], "q4_0");
    assert_eq!(decode_input_json["conditions"]["context"], "8192");

    let out = env.run_with_input(&["record", "--json"], decode_footer);
    assert_eq!(
        out.status.code(),
        Some(0),
        "poet-fit record rejected decode footer: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let recorded = json(&out.stdout);
    assert_valid("outputs", "record", &recorded);
    assert_eq!(recorded["record"]["fact"], "generation_tokens_per_second");
    assert_eq!(recorded["record"]["conditions"]["cache_type"], "q4_0");
    assert_eq!(recorded["record"]["conditions"]["context"], "8192");

    // 2. Prefill footer is also accepted verbatim by `poet-fit record`.
    let prefill_footer = report
        .prefill_record_json_footer(&ctx)
        .expect("prefill footer");
    let prefill_input_json = json(prefill_footer.as_bytes());
    assert_eq!(prefill_input_json["fact"], "prompt_tokens_per_second");

    let out = env.run_with_input(&["record", "--json"], &prefill_footer);
    assert_eq!(
        out.status.code(),
        Some(0),
        "poet-fit record rejected prefill footer: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let recorded_prefill = json(&out.stdout);
    assert_valid("outputs", "record", &recorded_prefill);
    assert_eq!(
        recorded_prefill["record"]["fact"],
        "prompt_tokens_per_second"
    );

    // 3. Summary JSON line parses cleanly as valid JSON with expected fields.
    let summary_val = json(report.summary_json_line().as_bytes());
    assert_eq!(summary_val["pattern"], "SSSL");
    assert_eq!(summary_val["window_size"], 1_024);
    assert_eq!(summary_val["context_len"], 8_192);
    assert_eq!(
        summary_val["sweep"].as_array().expect("sweep array").len(),
        4
    );
}
