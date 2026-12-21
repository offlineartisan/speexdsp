use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

use speexdsp_gedk::dsp::{SpeexEchoState, SpeexPreprocessState, SpeexResamplerState};

const WARMUP: usize = 5;
const ROUNDS: usize = 35;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../oracle")
}

fn read_f32_le(rel: &str) -> Vec<f32> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("read f32 input");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i16_le(rel: &str) -> Vec<i16> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("read i16 input");
    bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn summarize(samples_ns: &mut [u64]) -> (f64, f64, f64) {
    samples_ns.sort_unstable();
    let n = samples_ns.len();
    let med = if n % 2 == 1 {
        samples_ns[n / 2] as f64
    } else {
        0.5 * (samples_ns[n / 2 - 1] as f64 + samples_ns[n / 2] as f64)
    };
    let p99_idx = ((n as f64 * 0.99).ceil() as usize).clamp(1, n) - 1;
    let p99 = samples_ns[p99_idx] as f64;
    let min = samples_ns[0] as f64;
    (med / 1_000.0, p99 / 1_000.0, min / 1_000.0)
}

fn print_row(name: &str, ns: &mut [u64], items: usize, unit: &str) {
    let (med_us, p99_us, min_us) = summarize(ns);
    let ms = med_us / 1_000.0;
    let rate = (items as f64) / (med_us / 1_000_000.0);
    println!(
        "{name:<24} med={med_us:9.2} us  p99={p99_us:9.2} us  min={min_us:9.2} us  throughput={rate:11.1} {unit}/s  ({ms:.4} ms)"
    );
}

fn main() {
    let fin = read_f32_le("inputs/resamp_in_8192.f32.bin");
    let far = read_i16_le("inputs/aec_far_16k.i16.bin");
    let mic = read_i16_le("inputs/aec_mic_16k.i16.bin");

    let mut res_down = SpeexResamplerState::new(1, 48_000, 44_100, 5).expect("init down");
    let mut res_up = SpeexResamplerState::new(1, 16_000, 48_000, 4).expect("init up");
    let mut es = SpeexEchoState::new(160, 1024);
    es.set_sampling_rate(16_000);
    let mut ps = SpeexPreprocessState::new(160, 16_000);

    let mut out_down = vec![0.0_f32; fin.len() * 2];
    let mut out_up = vec![0.0_f32; 8192];
    let mut aec_out = vec![0_i16; 160 * 100];
    let mut den_out = vec![0_i16; 160 * 100];

    let mut t_down = vec![0_u64; ROUNDS];
    let mut t_up = vec![0_u64; ROUNDS];
    let mut t_aec = vec![0_u64; ROUNDS];
    let mut t_pre = vec![0_u64; ROUNDS];
    let mut t_e2e = vec![0_u64; ROUNDS];

    let frame = 160usize;
    let nframes = 100usize;

    for r in 0..(WARMUP + ROUNDS) {
        // 1. Resampler 48k -> 44.1k q5 (8192 in -> 7527 out)
        res_down.reset_mem();
        let mut il = fin.len();
        let mut ol = out_down.len();
        let t0 = Instant::now();
        res_down.process_float(0, Some(&fin), &mut il, &mut out_down, &mut ol);
        let d_down = t0.elapsed().as_nanos() as u64;
        black_box((&out_down[..ol], ol));

        // 2. Resampler 16k -> 48k q4 (2048 in -> 6144 out)
        res_up.reset_mem();
        let mut il_u = 2048usize;
        let mut ol_u = out_up.len();
        let t1 = Instant::now();
        res_up.process_float(0, Some(&fin[..2048]), &mut il_u, &mut out_up, &mut ol_u);
        let d_up = t1.elapsed().as_nanos() as u64;
        black_box((&out_up[..ol_u], ol_u));

        // 3. MDF AEC alone (100 frames x 160 samples)
        es.reset();
        let t2 = Instant::now();
        for f in 0..nframes {
            let s = f * frame;
            let e = s + frame;
            es.cancellation(&mic[s..e], &far[s..e], &mut aec_out[s..e]);
        }
        let d_aec = t2.elapsed().as_nanos() as u64;
        black_box(&aec_out);

        // 4. Preprocessor coupled to AEC state (reset cleanly per round, no hot-loop allocs)
        es.reset();
        ps.reset();
        // Prime echo residual without including AEC time
        for f in 0..nframes {
            let s = f * frame;
            let e = s + frame;
            es.cancellation(&mic[s..e], &far[s..e], &mut aec_out[s..e]);
        }
        den_out.copy_from_slice(&aec_out);
        let t3 = Instant::now();
        for f in 0..nframes {
            let s = f * frame;
            let e = s + frame;
            ps.run(&mut den_out[s..e], Some(&mut es));
        }
        let d_pre = t3.elapsed().as_nanos() as u64;
        black_box(&den_out);

        // 5. End-to-end (resamp down + resamp up + coupled AEC+preprocess)
        res_down.reset_mem();
        res_up.reset_mem();
        es.reset();
        ps.reset();
        let mut il_e = fin.len();
        let mut ol_e = out_down.len();
        let mut il_eu = 2048usize;
        let mut ol_eu = out_up.len();
        let t4 = Instant::now();
        res_down.process_float(0, Some(&fin), &mut il_e, &mut out_down, &mut ol_e);
        res_up.process_float(0, Some(&fin[..2048]), &mut il_eu, &mut out_up, &mut ol_eu);
        for f in 0..nframes {
            let s = f * frame;
            let e = s + frame;
            es.cancellation(&mic[s..e], &far[s..e], &mut aec_out[s..e]);
            den_out[s..e].copy_from_slice(&aec_out[s..e]);
            ps.run(&mut den_out[s..e], Some(&mut es));
        }
        let d_e2e = t4.elapsed().as_nanos() as u64;
        black_box((&out_down[..ol_e], &out_up[..ol_eu], &den_out));

        if r >= WARMUP {
            let idx = r - WARMUP;
            t_down[idx] = d_down;
            t_up[idx] = d_up;
            t_aec[idx] = d_aec;
            t_pre[idx] = d_pre;
            t_e2e[idx] = d_e2e;
        }
    }

    println!("speexdsp_gedk pinned baseline benchmark (rounds={ROUNDS}, warmup={WARMUP})");
    print_row("resamp_48k_44k1_q5", &mut t_down, 8192, "in_samp");
    print_row("resamp_16k_48k_q4", &mut t_up, 2048, "in_samp");
    print_row("mdf_aec_16k", &mut t_aec, nframes, "frames");
    print_row("preprocess_16k", &mut t_pre, nframes, "frames");
    print_row("end_to_end", &mut t_e2e, nframes, "frames");
}
