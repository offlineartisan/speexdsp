use std::fs;
use std::path::PathBuf;

use speexdsp_gedk::dsp::{SpeexEchoState, SpeexPreprocessState, SpeexResamplerState};

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn read_f32_le(rel: &str) -> Vec<f32> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("read f32 fixture");
    assert_eq!(bytes.len() % 4, 0, "fixture {rel} length not multiple of 4");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i16_le(rel: &str) -> Vec<i16> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("read i16 fixture");
    assert_eq!(bytes.len() % 2, 0, "fixture {rel} length not multiple of 2");
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn check_f32_parity(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let mut max_ulp: u32 = 0;
    let mut max_abs: f32 = 0.0;
    let mut first_diff: Option<(usize, f32, f32, u32)> = None;
    let mut non_finite: usize = 0;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if !g.is_finite() {
            non_finite += 1;
        }
        let ulp = g.to_bits().abs_diff(w.to_bits());
        let diff = (g - w).abs();
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        if diff > max_abs {
            max_abs = diff;
        }
        if ulp != 0 && first_diff.is_none() {
            first_diff = Some((i, g, w, ulp));
        }
    }
    println!(
        "PARITY {name}: len={} max_ulp={max_ulp} max_abs={max_abs:.3e} non_finite={non_finite}",
        got.len()
    );
    assert_eq!(non_finite, 0, "{name}: non-finite output detected");
    assert_eq!(
        max_ulp, 0,
        "{name}: expected 0 ULP, got max_ulp={max_ulp} first={first_diff:?}"
    );
}

fn check_i16_parity(name: &str, got: &[i16], want: &[i16]) {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let mut max_lsb: i32 = 0;
    let mut exact_matches: usize = 0;
    let mut first_diff: Option<(usize, i16, i16)> = None;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let d = (g as i32 - w as i32).abs();
        if d == 0 {
            exact_matches += 1;
        } else if first_diff.is_none() {
            first_diff = Some((i, g, w));
        }
        if d > max_lsb {
            max_lsb = d;
        }
    }
    println!(
        "PARITY {name}: len={} exact={exact_matches}/{} max_lsb={max_lsb}",
        got.len(),
        got.len()
    );
    assert_eq!(
        max_lsb, 0,
        "{name}: expected 0 LSB, got max_lsb={max_lsb} first={first_diff:?}"
    );
}

#[test]
fn resamp_48k_to_44k1_q5_parity() {
    let fin = read_f32_le("inputs/resamp_in_8192.f32.bin");
    let golden = read_f32_le("golden/resamp_48k_to_44k1_q5.f32.bin");
    let mut st = SpeexResamplerState::new(1, 48_000, 44_100, 5).expect("init");
    let mut in_len = fin.len();
    let mut out_len = fin.len() * 2;
    let mut fout = vec![0.0_f32; out_len];
    let rc = st.process_float(0, Some(&fin), &mut in_len, &mut fout, &mut out_len);
    assert_eq!(rc, 0);
    check_f32_parity("resamp_48k_to_44k1_q5", &fout[..out_len], &golden);
}

#[test]
fn resamp_16k_to_48k_q4_parity() {
    let fin = read_f32_le("inputs/resamp_in_8192.f32.bin");
    let golden = read_f32_le("golden/resamp_16k_to_48k_q4.f32.bin");
    let mut st = SpeexResamplerState::new(1, 16_000, 48_000, 4).expect("init");
    let mut in_len = 2048usize;
    let mut out_len = 8192usize;
    let mut fout = vec![0.0_f32; out_len];
    let rc = st.process_float(0, Some(&fin[..2048]), &mut in_len, &mut fout, &mut out_len);
    assert_eq!(rc, 0);
    check_f32_parity("resamp_16k_to_48k_q4", &fout[..out_len], &golden);
}

#[test]
fn resamp_silence_parity() {
    let zeros = vec![0.0_f32; 1024];
    let golden = read_f32_le("golden/resamp_silence.f32.bin");
    let mut st = SpeexResamplerState::new(1, 48_000, 44_100, 5).expect("init");
    let mut in_len = zeros.len();
    let mut out_len = 2048usize;
    let mut fout = vec![0.0_f32; out_len];
    let rc = st.process_float(0, Some(&zeros), &mut in_len, &mut fout, &mut out_len);
    assert_eq!(rc, 0);
    check_f32_parity("resamp_silence", &fout[..out_len], &golden);
}

#[test]
fn mdf_aec_and_preprocess_16k_parity() {
    let far = read_i16_le("inputs/aec_far_16k.i16.bin");
    let mic = read_i16_le("inputs/aec_mic_16k.i16.bin");
    let golden_aec = read_i16_le("golden/aec_out_16k.i16.bin");
    let golden_den = read_i16_le("golden/preprocess_out_16k.i16.bin");

    let frame = 160usize;
    let tail = 1024usize;
    let nframes = 100usize;
    let sr = 16_000i32;

    let mut es = SpeexEchoState::new(frame, tail);
    es.set_sampling_rate(sr);
    let mut ps = SpeexPreprocessState::new(frame, sr);

    let mut aec_out = vec![0_i16; frame * nframes];
    let mut den_out = vec![0_i16; frame * nframes];

    for f in 0..nframes {
        let s = f * frame;
        let e = s + frame;
        es.cancellation(&mic[s..e], &far[s..e], &mut aec_out[s..e]);
        den_out[s..e].copy_from_slice(&aec_out[s..e]);
        ps.run(&mut den_out[s..e], Some(&mut es));
    }

    check_i16_parity("mdf_aec_16k", &aec_out, &golden_aec);
    check_i16_parity("preprocess_16k", &den_out, &golden_den);
}

#[test]
fn resamp_int_smoke_and_gedk_anchor() {
    let input: Vec<i16> = (0..1024)
        .map(|i| ((i as f32 * 0.08).sin() * 12000.0) as i16)
        .collect();
    let mut st = SpeexResamplerState::new(1, 48_000, 44_100, 5).expect("init");
    let mut in_len = input.len();
    let mut out_len = 2048usize;
    let mut out = vec![0_i16; out_len];
    let rc = st.process_int(0, Some(&input), &mut in_len, &mut out, &mut out_len);
    assert_eq!(rc, 0);
    assert_eq!(out_len, 941);
    assert!(out[..out_len].iter().any(|&v| v != 0));
    let sz = speexdsp_gedk::gedk_app_anchor();
    assert_eq!(sz.width.0, 0.0);
    assert_eq!(sz.height.0, 0.0);
}
