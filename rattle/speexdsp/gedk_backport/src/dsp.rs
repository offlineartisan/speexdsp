//! Pure-Rust port of `xiph/speexdsp` (`-DFLOATING_POINT -DUSE_KISS_FFT`).
//!
//! Matches upstream C evaluation order and `f32`/`f64` promotion rules for
//! Regime B (`0 ULP` bit-exact) parity against the GCC `-O2 -fno-fast-math` oracle.

const M_PI: f64 = 3.14159265358979323846;
const KISS_PI: f64 = 3.14159265358979323846264338327;

pub const RESAMPLER_ERR_SUCCESS: i32 = 0;
pub const RESAMPLER_ERR_ALLOC_FAILED: i32 = 1;
pub const RESAMPLER_ERR_BAD_STATE: i32 = 2;
pub const RESAMPLER_ERR_INVALID_ARG: i32 = 3;
pub const RESAMPLER_ERR_PTR_OVERLAP: i32 = 4;
pub const RESAMPLER_ERR_OVERFLOW: i32 = 5;

const FIXED_STACK_ALLOC: usize = 1024;
const PLAYBACK_DELAY: usize = 2;
const NB_BANDS: usize = 24;
const NOISE_SUPPRESS_DEFAULT: i32 = -15;
const ECHO_SUPPRESS_DEFAULT: i32 = -40;
const ECHO_SUPPRESS_ACTIVE_DEFAULT: i32 = -15;
const SPEECH_PROB_START_DEFAULT: f32 = 0.35;
const SPEECH_PROB_CONTINUE_DEFAULT: f32 = 0.20;

const MIN_LEAK: f32 = 0.005;
const VAR1_SMOOTH: f32 = 0.36;
const VAR2_SMOOTH: f32 = 0.7225;
const VAR1_UPDATE: f32 = 0.5;
const VAR2_UPDATE: f32 = 0.25;
const VAR_BACKTRACK: f32 = 4.0;

#[inline]
pub fn word2int(x: f32) -> i16 {
    if x < -32767.5 {
        -32768
    } else if x > 32766.5 {
        32767
    } else {
        (0.5_f64 + x as f64).floor() as i16
    }
}

#[inline]
fn spx_cos_norm(x: f32) -> f64 {
    ((0.5_f32 as f64 * M_PI) * (x as f64)).cos()
}

// ============================================================================
// KissFFT (floating-point complex & packed half-complex real FFT)
// ============================================================================

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cpx32 {
    pub r: f32,
    pub i: f32,
}

#[inline]
fn kf_factor(mut n: usize) -> Vec<usize> {
    let mut facbuf = Vec::with_capacity(16);
    let mut p = 4usize;
    loop {
        while n % p != 0 {
            p = match p {
                4 => 2,
                2 => 3,
                _ => p + 2,
            };
            if p > 32000 || (p as i64) * (p as i64) > (n as i64) {
                p = n;
            }
        }
        n /= p;
        facbuf.push(p);
        facbuf.push(n);
        if n <= 1 {
            break;
        }
    }
    facbuf
}

#[derive(Clone, Debug)]
pub struct KissFftState {
    pub nfft: usize,
    pub inverse: bool,
    pub factors: Vec<usize>,
    pub twiddles: Vec<Cpx32>,
    perm: Vec<usize>,
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

fn build_kf_perm(
    perm: &mut [usize],
    mut fout_off: usize,
    mut fin_off: usize,
    fstride: usize,
    factors: &[usize],
    fac_idx: usize,
) {
    let p = factors[fac_idx];
    let m = factors[fac_idx + 1];
    if m == 1 {
        for j in 0..p {
            perm[fout_off + j] = fin_off;
            fin_off += fstride;
        }
    } else {
        for _ in 0..p {
            build_kf_perm(perm, fout_off, fin_off, fstride * p, factors, fac_idx + 2);
            fin_off += fstride;
            fout_off += m;
        }
    }
}

impl KissFftState {
    pub fn new(nfft: usize, inverse: bool) -> Self {
        let mut twiddles = Vec::with_capacity(nfft);
        let mut tw_re = Vec::with_capacity(nfft);
        let mut tw_im = Vec::with_capacity(nfft);
        for i in 0..nfft {
            let mut phase = (-2.0_f64 * KISS_PI / (nfft as f64)) * (i as f64);
            if inverse {
                phase *= -1.0_f64;
            }
            let r = phase.cos() as f32;
            let im = phase.sin() as f32;
            twiddles.push(Cpx32 { r, i: im });
            tw_re.push(r);
            tw_im.push(im);
        }
        let factors = kf_factor(nfft);
        let mut perm = vec![0usize; nfft];
        if nfft > 0 {
            build_kf_perm(&mut perm, 0, 0, 1, &factors, 0);
        }
        Self {
            nfft,
            inverse,
            factors,
            twiddles,
            perm,
            tw_re,
            tw_im,
        }
    }

    pub fn process(&self, fin: &[Cpx32], fout: &mut [Cpx32]) {
        self.process_stride(fin, fout, 1);
    }

    pub fn process_stride(&self, fin: &[Cpx32], fout: &mut [Cpx32], in_stride: usize) {
        debug_assert_eq!(fin.len(), self.nfft);
        debug_assert_eq!(fout.len(), self.nfft);
        kf_shuffle(fout, 0, fin, 0, 1, in_stride, &self.factors, 0);
        kf_work(
            fout,
            0,
            1,
            &self.factors,
            0,
            1,
            1,
            &self.twiddles,
            self.nfft,
            self.inverse,
        );
    }
}

fn kf_shuffle(
    fout: &mut [Cpx32],
    mut fout_off: usize,
    fin: &[Cpx32],
    mut fin_off: usize,
    fstride: usize,
    in_stride: usize,
    factors: &[usize],
    fac_idx: usize,
) {
    let p = factors[fac_idx];
    let m = factors[fac_idx + 1];
    let step = fstride * in_stride;
    if m == 1 {
        for j in 0..p {
            fout[fout_off + j] = fin[fin_off];
            fin_off += step;
        }
    } else {
        for _ in 0..p {
            kf_shuffle(
                fout,
                fout_off,
                fin,
                fin_off,
                fstride * p,
                in_stride,
                factors,
                fac_idx + 2,
            );
            fin_off += step;
            fout_off += m;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn kf_work(
    fout: &mut [Cpx32],
    fout_beg: usize,
    fstride: usize,
    factors: &[usize],
    fac_idx: usize,
    n_groups: usize,
    m2: usize,
    twiddles: &[Cpx32],
    nfft: usize,
    inverse: bool,
) {
    let p = factors[fac_idx];
    let m = factors[fac_idx + 1];
    if m != 1 {
        kf_work(
            fout,
            fout_beg,
            fstride * p,
            factors,
            fac_idx + 2,
            n_groups * p,
            m,
            twiddles,
            nfft,
            inverse,
        );
    }
    match p {
        2 => kf_bfly2(&mut fout[fout_beg..], fstride, twiddles, m, n_groups, m2),
        3 => {
            for i in 0..n_groups {
                kf_bfly3(&mut fout[fout_beg + i * m2..], fstride, twiddles, m);
            }
        }
        4 => kf_bfly4(
            &mut fout[fout_beg..],
            fstride,
            twiddles,
            m,
            n_groups,
            m2,
            inverse,
        ),
        5 => {
            for i in 0..n_groups {
                kf_bfly5(&mut fout[fout_beg + i * m2..], fstride, twiddles, m);
            }
        }
        _ => {
            for i in 0..n_groups {
                kf_bfly_generic(
                    &mut fout[fout_beg + i * m2..],
                    fstride,
                    twiddles,
                    nfft,
                    m,
                    p,
                );
            }
        }
    }
}

#[inline]
fn kf_bfly2(
    fout: &mut [Cpx32],
    fstride: usize,
    twiddles: &[Cpx32],
    m: usize,
    n_groups: usize,
    mm: usize,
) {
    for i in 0..n_groups {
        let base = i * mm;
        let mut tw_idx = 0usize;
        for j in 0..m {
            let a = fout[base + j];
            let b = fout[base + m + j];
            let tw = twiddles[tw_idx];
            tw_idx += fstride;
            let tr = b.r * tw.r - b.i * tw.i;
            let ti = b.r * tw.i + b.i * tw.r;
            fout[base + m + j] = Cpx32 {
                r: a.r - tr,
                i: a.i - ti,
            };
            fout[base + j] = Cpx32 {
                r: a.r + tr,
                i: a.i + ti,
            };
        }
    }
}

#[inline]
fn kf_bfly4(
    fout: &mut [Cpx32],
    fstride: usize,
    twiddles: &[Cpx32],
    m: usize,
    n_groups: usize,
    mm: usize,
    inverse: bool,
) {
    let m2 = 2 * m;
    let m3 = 3 * m;
    for i in 0..n_groups {
        let base = i * mm;
        let mut tw1 = 0usize;
        let mut tw2 = 0usize;
        let mut tw3 = 0usize;
        for j in 0..m {
            let f0 = fout[base + j];
            let f1 = fout[base + j + m];
            let f2 = fout[base + j + m2];
            let f3 = fout[base + j + m3];
            let t1 = twiddles[tw1];
            let t2 = twiddles[tw2];
            let t3 = twiddles[tw3];
            tw1 += fstride;
            tw2 += fstride * 2;
            tw3 += fstride * 3;

            let s0 = Cpx32 {
                r: f1.r * t1.r - f1.i * t1.i,
                i: f1.r * t1.i + f1.i * t1.r,
            };
            let s1 = Cpx32 {
                r: f2.r * t2.r - f2.i * t2.i,
                i: f2.r * t2.i + f2.i * t2.r,
            };
            let s2 = Cpx32 {
                r: f3.r * t3.r - f3.i * t3.i,
                i: f3.r * t3.i + f3.i * t3.r,
            };

            let s5 = Cpx32 {
                r: f0.r - s1.r,
                i: f0.i - s1.i,
            };
            let f0a = Cpx32 {
                r: f0.r + s1.r,
                i: f0.i + s1.i,
            };
            let s3 = Cpx32 {
                r: s0.r + s2.r,
                i: s0.i + s2.i,
            };
            let s4 = Cpx32 {
                r: s0.r - s2.r,
                i: s0.i - s2.i,
            };

            fout[base + j + m2] = Cpx32 {
                r: f0a.r - s3.r,
                i: f0a.i - s3.i,
            };
            fout[base + j] = Cpx32 {
                r: f0a.r + s3.r,
                i: f0a.i + s3.i,
            };

            if inverse {
                fout[base + j + m] = Cpx32 {
                    r: s5.r - s4.i,
                    i: s5.i + s4.r,
                };
                fout[base + j + m3] = Cpx32 {
                    r: s5.r + s4.i,
                    i: s5.i - s4.r,
                };
            } else {
                fout[base + j + m] = Cpx32 {
                    r: s5.r + s4.i,
                    i: s5.i - s4.r,
                };
                fout[base + j + m3] = Cpx32 {
                    r: s5.r - s4.i,
                    i: s5.i + s4.r,
                };
            }
        }
    }
}

#[inline]
fn kf_bfly3(fout: &mut [Cpx32], fstride: usize, twiddles: &[Cpx32], m: usize) {
    let m2 = 2 * m;
    let epi3 = twiddles[fstride * m];
    let mut tw1 = 0usize;
    let mut tw2 = 0usize;
    for j in 0..m {
        let f0 = fout[j];
        let f1 = fout[j + m];
        let f2 = fout[j + m2];
        let t1 = twiddles[tw1];
        let t2 = twiddles[tw2];
        tw1 += fstride;
        tw2 += fstride * 2;

        let s1 = Cpx32 {
            r: f1.r * t1.r - f1.i * t1.i,
            i: f1.r * t1.i + f1.i * t1.r,
        };
        let s2 = Cpx32 {
            r: f2.r * t2.r - f2.i * t2.i,
            i: f2.r * t2.i + f2.i * t2.r,
        };
        let s3 = Cpx32 {
            r: s1.r + s2.r,
            i: s1.i + s2.i,
        };
        let mut s0 = Cpx32 {
            r: s1.r - s2.r,
            i: s1.i - s2.i,
        };

        let fm_r = (f0.r as f64 - (s3.r as f64) * 0.5_f64) as f32;
        let fm_i = (f0.i as f64 - (s3.i as f64) * 0.5_f64) as f32;

        s0.r *= epi3.i;
        s0.i *= epi3.i;

        fout[j] = Cpx32 {
            r: f0.r + s3.r,
            i: f0.i + s3.i,
        };
        fout[j + m2] = Cpx32 {
            r: fm_r + s0.i,
            i: fm_i - s0.r,
        };
        fout[j + m] = Cpx32 {
            r: fm_r - s0.i,
            i: fm_i + s0.r,
        };
    }
}

#[inline]
fn kf_bfly5(fout: &mut [Cpx32], fstride: usize, twiddles: &[Cpx32], m: usize) {
    let ya = twiddles[fstride * m];
    let yb = twiddles[fstride * 2 * m];
    for u in 0..m {
        let s0 = fout[u];
        let f1 = fout[u + m];
        let f2 = fout[u + 2 * m];
        let f3 = fout[u + 3 * m];
        let f4 = fout[u + 4 * m];

        let t1 = twiddles[u * fstride];
        let t2 = twiddles[2 * u * fstride];
        let t3 = twiddles[3 * u * fstride];
        let t4 = twiddles[4 * u * fstride];

        let s1 = Cpx32 {
            r: f1.r * t1.r - f1.i * t1.i,
            i: f1.r * t1.i + f1.i * t1.r,
        };
        let s2 = Cpx32 {
            r: f2.r * t2.r - f2.i * t2.i,
            i: f2.r * t2.i + f2.i * t2.r,
        };
        let s3 = Cpx32 {
            r: f3.r * t3.r - f3.i * t3.i,
            i: f3.r * t3.i + f3.i * t3.r,
        };
        let s4 = Cpx32 {
            r: f4.r * t4.r - f4.i * t4.i,
            i: f4.r * t4.i + f4.i * t4.r,
        };

        let s7 = Cpx32 {
            r: s1.r + s4.r,
            i: s1.i + s4.i,
        };
        let s10 = Cpx32 {
            r: s1.r - s4.r,
            i: s1.i - s4.i,
        };
        let s8 = Cpx32 {
            r: s2.r + s3.r,
            i: s2.i + s3.i,
        };
        let s9 = Cpx32 {
            r: s2.r - s3.r,
            i: s2.i - s3.i,
        };

        fout[u] = Cpx32 {
            r: s0.r + (s7.r + s8.r),
            i: s0.i + (s7.i + s8.i),
        };

        let s5 = Cpx32 {
            r: s0.r + s7.r * ya.r + s8.r * yb.r,
            i: s0.i + s7.i * ya.r + s8.i * yb.r,
        };
        let s6 = Cpx32 {
            r: s10.i * ya.i + s9.i * yb.i,
            i: -(s10.r * ya.i) - s9.r * yb.i,
        };

        fout[u + m] = Cpx32 {
            r: s5.r - s6.r,
            i: s5.i - s6.i,
        };
        fout[u + 4 * m] = Cpx32 {
            r: s5.r + s6.r,
            i: s5.i + s6.i,
        };

        let s11 = Cpx32 {
            r: s0.r + s7.r * yb.r + s8.r * ya.r,
            i: s0.i + s7.i * yb.r + s8.i * ya.r,
        };
        let s12 = Cpx32 {
            r: -(s10.i * yb.i) + s9.i * ya.i,
            i: s10.r * yb.i - s9.r * ya.i,
        };

        fout[u + 2 * m] = Cpx32 {
            r: s11.r + s12.r,
            i: s11.i + s12.i,
        };
        fout[u + 3 * m] = Cpx32 {
            r: s11.r - s12.r,
            i: s11.i - s12.i,
        };
    }
}

fn kf_bfly_generic(
    fout: &mut [Cpx32],
    fstride: usize,
    twiddles: &[Cpx32],
    norig: usize,
    m: usize,
    p: usize,
) {
    assert!(p <= 17, "KissFFT: max radix supported is 17");
    let mut scratch = [Cpx32::default(); 17];
    for u in 0..m {
        let mut k = u;
        for q1 in 0..p {
            scratch[q1] = fout[k];
            k += m;
        }
        k = u;
        for _ in 0..p {
            let mut twidx = 0usize;
            let mut acc = scratch[0];
            for q in 1..p {
                twidx += fstride * k;
                if twidx >= norig {
                    twidx -= norig;
                }
                let tw = twiddles[twidx];
                let s = scratch[q];
                let tr = s.r * tw.r - s.i * tw.i;
                let ti = s.r * tw.i + s.i * tw.r;
                acc.r += tr;
                acc.i += ti;
            }
            fout[k] = acc;
            k += m;
        }
    }
}

#[derive(Clone, Debug)]
pub struct KissFftrState {
    pub substate: KissFftState,
    tmpbuf: Vec<Cpx32>,
    cpx_scratch: Vec<Cpx32>,
    pub super_twiddles: Vec<Cpx32>,
    stw_re: Vec<f32>,
    stw_im: Vec<f32>,
    tmp_re: Vec<f32>,
    tmp_im: Vec<f32>,
    scr_re: Vec<f32>,
    scr_im: Vec<f32>,
}

impl KissFftrState {
    pub fn new(nfft: usize, inverse: bool) -> Self {
        assert_eq!(nfft & 1, 0, "Real FFT size must be even");
        let ncfft = nfft >> 1;
        let substate = KissFftState::new(ncfft, inverse);
        let mut super_twiddles = Vec::with_capacity(ncfft);
        let mut stw_re = Vec::with_capacity(ncfft);
        let mut stw_im = Vec::with_capacity(ncfft);
        for i in 0..ncfft {
            let mut phase = KISS_PI * ((i as f64) / (ncfft as f64) + 0.5_f64);
            if !inverse {
                phase = -phase;
            }
            let r = phase.cos() as f32;
            let im = phase.sin() as f32;
            super_twiddles.push(Cpx32 { r, i: im });
            stw_re.push(r);
            stw_im.push(im);
        }
        Self {
            substate,
            tmpbuf: vec![Cpx32::default(); ncfft],
            cpx_scratch: vec![Cpx32::default(); ncfft],
            super_twiddles,
            stw_re,
            stw_im,
            tmp_re: vec![0.0_f32; ncfft],
            tmp_im: vec![0.0_f32; ncfft],
            scr_re: vec![0.0_f32; ncfft],
            scr_im: vec![0.0_f32; ncfft],
        }
    }

    pub fn fftr2(&mut self, timedata: &[f32], freqdata: &mut [f32]) {
        debug_assert!(!self.substate.inverse);
        let ncfft = self.substate.nfft;
        debug_assert_eq!(timedata.len(), 2 * ncfft);
        debug_assert_eq!(freqdata.len(), 2 * ncfft);

        for i in 0..ncfft {
            self.cpx_scratch[i] = Cpx32 {
                r: timedata[2 * i],
                i: timedata[2 * i + 1],
            };
        }
        self.substate.process(&self.cpx_scratch, &mut self.tmpbuf);

        let tdc = self.tmpbuf[0];
        freqdata[0] = tdc.r + tdc.i;
        freqdata[2 * ncfft - 1] = tdc.r - tdc.i;

        for k in 1..=(ncfft / 2) {
            let a = self.tmpbuf[k];
            let b = self.tmpbuf[ncfft - k];
            let f2k_r = a.r - b.r;
            let f2k_i = a.i + b.i;
            let f1kr = a.r + b.r;
            let f1ki = a.i - b.i;
            let stw = self.super_twiddles[k];
            let twr = f2k_r * stw.r - f2k_i * stw.i;
            let twi = f2k_i * stw.r + f2k_r * stw.i;

            freqdata[2 * k - 1] = 0.5_f32 * (f1kr + twr);
            freqdata[2 * k] = 0.5_f32 * (f1ki + twi);
            freqdata[2 * (ncfft - k) - 1] = 0.5_f32 * (f1kr - twr);
            freqdata[2 * (ncfft - k)] = 0.5_f32 * (twi - f1ki);
        }
    }

    pub fn fftri2(&mut self, freqdata: &[f32], timedata: &mut [f32]) {
        debug_assert!(self.substate.inverse);
        let ncfft = self.substate.nfft;
        debug_assert_eq!(freqdata.len(), 2 * ncfft);
        debug_assert_eq!(timedata.len(), 2 * ncfft);

        self.tmpbuf[0] = Cpx32 {
            r: freqdata[0] + freqdata[2 * ncfft - 1],
            i: freqdata[0] - freqdata[2 * ncfft - 1],
        };

        for k in 1..=(ncfft / 2) {
            let fk = Cpx32 {
                r: freqdata[2 * k - 1],
                i: freqdata[2 * k],
            };
            let fnkc = Cpx32 {
                r: freqdata[2 * (ncfft - k) - 1],
                i: -freqdata[2 * (ncfft - k)],
            };
            let fek = Cpx32 {
                r: fk.r + fnkc.r,
                i: fk.i + fnkc.i,
            };
            let tmp = Cpx32 {
                r: fk.r - fnkc.r,
                i: fk.i - fnkc.i,
            };
            let stw = self.super_twiddles[k];
            let fok = Cpx32 {
                r: tmp.r * stw.r - tmp.i * stw.i,
                i: tmp.r * stw.i + tmp.i * stw.r,
            };
            self.tmpbuf[k] = Cpx32 {
                r: fek.r + fok.r,
                i: fek.i + fok.i,
            };
            self.tmpbuf[ncfft - k] = Cpx32 {
                r: fek.r - fok.r,
                i: (fek.i - fok.i) * -1.0_f32,
            };
        }

        self.substate.process(&self.tmpbuf, &mut self.cpx_scratch);
        for i in 0..ncfft {
            timedata[2 * i] = self.cpx_scratch[i].r;
            timedata[2 * i + 1] = self.cpx_scratch[i].i;
        }
    }
}

#[derive(Clone, Debug)]
pub struct SpxFft {
    forward: KissFftrState,
    backward: KissFftrState,
    n: usize,
}

#[inline]
fn kf_bfly5_m1_32g_soa_rust(re: &mut [f32; 160], im: &mut [f32; 160], tw_re: &[f32; 160], tw_im: &[f32; 160]) {
    let t0r = tw_re[0];
    let t0i = tw_im[0];
    let yar = tw_re[32];
    let yai = tw_im[32];
    let ybr = tw_re[64];
    let ybi = tw_im[64];
    for g in 0..32 {
        let b = g * 5;
        let s0r = re[b];
        let s0i = im[b];
        let f1r = re[b + 1];
        let f1i = im[b + 1];
        let f2r = re[b + 2];
        let f2i = im[b + 2];
        let f3r = re[b + 3];
        let f3i = im[b + 3];
        let f4r = re[b + 4];
        let f4i = im[b + 4];

        let s1r = f1r * t0r - f1i * t0i;
        let s1i = f1r * t0i + f1i * t0r;
        let s2r = f2r * t0r - f2i * t0i;
        let s2i = f2r * t0i + f2i * t0r;
        let s3r = f3r * t0r - f3i * t0i;
        let s3i = f3r * t0i + f3i * t0r;
        let s4r = f4r * t0r - f4i * t0i;
        let s4i = f4r * t0i + f4i * t0r;

        let s7r = s1r + s4r;
        let s7i = s1i + s4i;
        let s10r = s1r - s4r;
        let s10i = s1i - s4i;
        let s8r = s2r + s3r;
        let s8i = s2i + s3i;
        let s9r = s2r - s3r;
        let s9i = s2i - s3i;

        re[b] = s0r + (s7r + s8r);
        im[b] = s0i + (s7i + s8i);

        let s5r = s0r + s7r * yar + s8r * ybr;
        let s5i = s0i + s7i * yar + s8i * ybr;
        let s6r = s10i * yai + s9i * ybi;
        let s6i = -(s10r * yai) - s9r * ybi;

        re[b + 1] = s5r - s6r;
        im[b + 1] = s5i - s6i;
        re[b + 4] = s5r + s6r;
        im[b + 4] = s5i + s6i;

        let s11r = s0r + s7r * ybr + s8r * yar;
        let s11i = s0i + s7i * ybr + s8i * yar;
        let s12r = -(s10i * ybi) + s9i * yai;
        let s12i = s10r * ybi - s9r * yai;

        re[b + 2] = s11r + s12r;
        im[b + 2] = s11i + s12i;
        re[b + 3] = s11r - s12r;
        im[b + 3] = s11i - s12i;
    }
}

#[inline]
fn kf_bfly2_m5_16g_soa_rust(re: &mut [f32; 160], im: &mut [f32; 160], tw_re: &[f32; 160], tw_im: &[f32; 160]) {
    let twr = [tw_re[0], tw_re[16], tw_re[32], tw_re[48], tw_re[64]];
    let twi = [tw_im[0], tw_im[16], tw_im[32], tw_im[48], tw_im[64]];
    for i in 0..16 {
        let base = i * 10;
        for j in 0..5 {
            let ar = re[base + j];
            let ai = im[base + j];
            let br = re[base + 5 + j];
            let bi = im[base + 5 + j];
            let tr = br * twr[j] - bi * twi[j];
            let ti = br * twi[j] + bi * twr[j];
            re[base + 5 + j] = ar - tr;
            im[base + 5 + j] = ai - ti;
            re[base + j] = ar + tr;
            im[base + j] = ai + ti;
        }
    }
}

#[inline]
fn kf_bfly4_soa_rust(
    re: &mut [f32; 160],
    im: &mut [f32; 160],
    tw_re: &[f32; 160],
    tw_im: &[f32; 160],
    fstride: usize,
    m: usize,
    n_groups: usize,
    inverse: bool,
) {
    let m2 = 2 * m;
    let m3 = 3 * m;
    let mm = 4 * m;
    for i in 0..n_groups {
        let base = i * mm;
        for j in 0..m {
            let i0 = base + j;
            let i1 = i0 + m;
            let i2 = i0 + m2;
            let i3 = i0 + m3;
            let tw1 = j * fstride;
            let tw2 = tw1 * 2;
            let tw3 = tw1 * 3;
            let f0r = re[i0]; let f0i = im[i0];
            let f1r = re[i1]; let f1i = im[i1];
            let f2r = re[i2]; let f2i = im[i2];
            let f3r = re[i3]; let f3i = im[i3];
            let t1r = tw_re[tw1]; let t1i = tw_im[tw1];
            let t2r = tw_re[tw2]; let t2i = tw_im[tw2];
            let t3r = tw_re[tw3]; let t3i = tw_im[tw3];

            let s0r = f1r * t1r - f1i * t1i;
            let s0i = f1r * t1i + f1i * t1r;
            let s1r = f2r * t2r - f2i * t2i;
            let s1i = f2r * t2i + f2i * t2r;
            let s2r = f3r * t3r - f3i * t3i;
            let s2i = f3r * t3i + f3i * t3r;

            let s5r = f0r - s1r; let s5i = f0i - s1i;
            let f0ar = f0r + s1r; let f0ai = f0i + s1i;
            let s3r = s0r + s2r; let s3i = s0i + s2i;
            let s4r = s0r - s2r; let s4i = s0i - s2i;

            re[i2] = f0ar - s3r; im[i2] = f0ai - s3i;
            re[i0] = f0ar + s3r; im[i0] = f0ai + s3i;
            if inverse {
                re[i1] = s5r - s4i; im[i1] = s5i + s4r;
                re[i3] = s5r + s4i; im[i3] = s5i - s4r;
            } else {
                re[i1] = s5r + s4i; im[i1] = s5i - s4r;
                re[i3] = s5r - s4i; im[i3] = s5i + s4r;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spx_fftr_n320_forward_rust(
    timedata: &[f32; 320],
    freqdata: &mut [f32; 320],
    perm: &[usize; 160],
    tw_re: &[f32; 160],
    tw_im: &[f32; 160],
    stw_re: &[f32; 160],
    stw_im: &[f32; 160],
    tmp_re: &mut [f32; 160],
    tmp_im: &mut [f32; 160],
    scale: f32,
) {
    for i in 0..160 {
        let p = perm[i];
        tmp_re[i] = timedata[2 * p];
        tmp_im[i] = timedata[2 * p + 1];
    }
    kf_bfly5_m1_32g_soa_rust(tmp_re, tmp_im, tw_re, tw_im);
    kf_bfly2_m5_16g_soa_rust(tmp_re, tmp_im, tw_re, tw_im);
    kf_bfly4_soa_rust(tmp_re, tmp_im, tw_re, tw_im, 4, 10, 4, false);
    kf_bfly4_soa_rust(tmp_re, tmp_im, tw_re, tw_im, 1, 40, 1, false);

    let tdcr = tmp_re[0];
    let tdci = tmp_im[0];
    freqdata[0] = (tdcr + tdci) * scale;
    freqdata[319] = (tdcr - tdci) * scale;
    for k in 1..=80 {
        let ar = tmp_re[k];
        let ai = tmp_im[k];
        let br = tmp_re[160 - k];
        let bi = tmp_im[160 - k];
        let f2k_r = ar - br;
        let f2k_i = ai + bi;
        let f1kr = ar + br;
        let f1ki = ai - bi;
        let stwr = stw_re[k];
        let stwi = stw_im[k];
        let twr = f2k_r * stwr - f2k_i * stwi;
        let twi = f2k_i * stwr + f2k_r * stwi;
        freqdata[2 * k - 1] = (0.5_f32 * (f1kr + twr)) * scale;
        freqdata[2 * k] = (0.5_f32 * (f1ki + twi)) * scale;
        freqdata[2 * (160 - k) - 1] = (0.5_f32 * (f1kr - twr)) * scale;
        freqdata[2 * (160 - k)] = (0.5_f32 * (twi - f1ki)) * scale;
    }
}

#[allow(clippy::too_many_arguments)]
fn spx_fftr_n320_inverse_rust(
    freqdata: &[f32; 320],
    timedata: &mut [f32; 320],
    perm: &[usize; 160],
    tw_re: &[f32; 160],
    tw_im: &[f32; 160],
    stw_re: &[f32; 160],
    stw_im: &[f32; 160],
    tmp_re: &mut [f32; 160],
    tmp_im: &mut [f32; 160],
    scr_re: &mut [f32; 160],
    scr_im: &mut [f32; 160],
) {
    tmp_re[0] = freqdata[0] + freqdata[319];
    tmp_im[0] = freqdata[0] - freqdata[319];
    for k in 1..=80 {
        let fkr = freqdata[2 * k - 1];
        let fki = freqdata[2 * k];
        let fnkcr = freqdata[2 * (160 - k) - 1];
        let fnkci = -freqdata[2 * (160 - k)];
        let fekr = fkr + fnkcr;
        let feki = fki + fnkci;
        let tmpr = fkr - fnkcr;
        let tmpi = fki - fnkci;
        let stwr = stw_re[k];
        let stwi = stw_im[k];
        let fokr = tmpr * stwr - tmpi * stwi;
        let foki = tmpr * stwi + tmpi * stwr;
        tmp_re[k] = fekr + fokr;
        tmp_im[k] = feki + foki;
        tmp_re[160 - k] = fekr - fokr;
        tmp_im[160 - k] = (feki - foki) * -1.0_f32;
    }
    for i in 0..160 {
        let p = perm[i];
        scr_re[i] = tmp_re[p];
        scr_im[i] = tmp_im[p];
    }
    kf_bfly5_m1_32g_soa_rust(scr_re, scr_im, tw_re, tw_im);
    kf_bfly2_m5_16g_soa_rust(scr_re, scr_im, tw_re, tw_im);
    kf_bfly4_soa_rust(scr_re, scr_im, tw_re, tw_im, 4, 10, 4, true);
    kf_bfly4_soa_rust(scr_re, scr_im, tw_re, tw_im, 1, 40, 1, true);
    for j in 0..160 {
        timedata[2 * j] = scr_re[j];
        timedata[2 * j + 1] = scr_im[j];
    }
}

impl SpxFft {
    pub fn new(size: usize) -> Self {
        Self {
            forward: KissFftrState::new(size, false),
            backward: KissFftrState::new(size, true),
            n: size,
        }
    }

    pub fn fft(&mut self, input: &[f32], output: &mut [f32]) {
        let scale = (1.0_f64 / (self.n as f64)) as f32;
        if self.n == 320 && input.len() >= 320 && output.len() >= 320 {
            #[cfg(feature = "rattle")]
            {
                let mode = crate::rattle_bridge::current_mode();
                if mode != crate::rattle_bridge::RattleMode::Rust {
                    crate::rattle_bridge::fftr_n320_forward(
                        mode,
                        input,
                        output,
                        &self.forward.substate.perm,
                        &self.forward.substate.tw_re,
                        &self.forward.substate.tw_im,
                        &self.forward.stw_re,
                        &self.forward.stw_im,
                        &mut self.forward.tmp_re,
                        &mut self.forward.tmp_im,
                        scale,
                    );
                    return;
                }
            }
            let inp: &[f32; 320] = input[..320].try_into().unwrap();
            let outp: &mut [f32; 320] = (&mut output[..320]).try_into().unwrap();
            let perm: &[usize; 160] = self.forward.substate.perm[..160].try_into().unwrap();
            let tw_re: &[f32; 160] = self.forward.substate.tw_re[..160].try_into().unwrap();
            let tw_im: &[f32; 160] = self.forward.substate.tw_im[..160].try_into().unwrap();
            let stw_re: &[f32; 160] = self.forward.stw_re[..160].try_into().unwrap();
            let stw_im: &[f32; 160] = self.forward.stw_im[..160].try_into().unwrap();
            let tmp_re: &mut [f32; 160] = (&mut self.forward.tmp_re[..160]).try_into().unwrap();
            let tmp_im: &mut [f32; 160] = (&mut self.forward.tmp_im[..160]).try_into().unwrap();
            spx_fftr_n320_forward_rust(
                inp, outp, perm, tw_re, tw_im, stw_re, stw_im, tmp_re, tmp_im, scale,
            );
            return;
        }
        self.forward.fftr2(input, output);
        for v in &mut output[..self.n] {
            *v *= scale;
        }
    }

    pub fn ifft(&mut self, input: &[f32], output: &mut [f32]) {
        if self.n == 320 && input.len() >= 320 && output.len() >= 320 {
            #[cfg(feature = "rattle")]
            {
                let mode = crate::rattle_bridge::current_mode();
                if mode != crate::rattle_bridge::RattleMode::Rust {
                    crate::rattle_bridge::fftr_n320_inverse(
                        mode,
                        input,
                        output,
                        &self.backward.substate.perm,
                        &self.backward.substate.tw_re,
                        &self.backward.substate.tw_im,
                        &self.backward.stw_re,
                        &self.backward.stw_im,
                        &mut self.backward.tmp_re,
                        &mut self.backward.tmp_im,
                        &mut self.backward.scr_re,
                        &mut self.backward.scr_im,
                    );
                    return;
                }
            }
            let inp: &[f32; 320] = input[..320].try_into().unwrap();
            let outp: &mut [f32; 320] = (&mut output[..320]).try_into().unwrap();
            let perm: &[usize; 160] = self.backward.substate.perm[..160].try_into().unwrap();
            let tw_re: &[f32; 160] = self.backward.substate.tw_re[..160].try_into().unwrap();
            let tw_im: &[f32; 160] = self.backward.substate.tw_im[..160].try_into().unwrap();
            let stw_re: &[f32; 160] = self.backward.stw_re[..160].try_into().unwrap();
            let stw_im: &[f32; 160] = self.backward.stw_im[..160].try_into().unwrap();
            let tmp_re: &mut [f32; 160] = (&mut self.backward.tmp_re[..160]).try_into().unwrap();
            let tmp_im: &mut [f32; 160] = (&mut self.backward.tmp_im[..160]).try_into().unwrap();
            let scr_re: &mut [f32; 160] = (&mut self.backward.scr_re[..160]).try_into().unwrap();
            let scr_im: &mut [f32; 160] = (&mut self.backward.scr_im[..160]).try_into().unwrap();
            spx_fftr_n320_inverse_rust(
                inp, outp, perm, tw_re, tw_im, stw_re, stw_im, tmp_re, tmp_im, scr_re, scr_im,
            );
            return;
        }
        self.backward.fftri2(input, output);
    }
}

// ============================================================================
// Resampler (`resample.c`)
// ============================================================================

const KAISER12_TABLE: [f64; 68] = [
    0.99859849,
    1.00000000,
    0.99859849,
    0.99440475,
    0.98745105,
    0.97779076,
    0.96549770,
    0.95066529,
    0.93340547,
    0.91384741,
    0.89213598,
    0.86843014,
    0.84290116,
    0.81573067,
    0.78710866,
    0.75723148,
    0.72629970,
    0.69451601,
    0.66208321,
    0.62920216,
    0.59606986,
    0.56287762,
    0.52980938,
    0.49704014,
    0.46473455,
    0.43304576,
    0.40211431,
    0.37206735,
    0.34301800,
    0.31506490,
    0.28829195,
    0.26276832,
    0.23854851,
    0.21567274,
    0.19416736,
    0.17404546,
    0.15530766,
    0.13794294,
    0.12192957,
    0.10723616,
    0.09382272,
    0.08164178,
    0.07063950,
    0.06075685,
    0.05193064,
    0.04409466,
    0.03718069,
    0.03111947,
    0.02584161,
    0.02127838,
    0.01736250,
    0.01402878,
    0.01121463,
    0.00886058,
    0.00691064,
    0.00531256,
    0.00401805,
    0.00298291,
    0.00216702,
    0.00153438,
    0.00105297,
    0.00069463,
    0.00043489,
    0.00025272,
    0.00013031,
    0.0000527734,
    0.00001000,
    0.00000000,
];

const KAISER10_TABLE: [f64; 36] = [
    0.99537781, 1.00000000, 0.99537781, 0.98162644, 0.95908712, 0.92831446, 0.89005583, 0.84522401,
    0.79486424, 0.74011713, 0.68217934, 0.62226347, 0.56155915, 0.50119680, 0.44221549, 0.38553619,
    0.33194107, 0.28205962, 0.23636152, 0.19515633, 0.15859932, 0.12670280, 0.09935205, 0.07632451,
    0.05731132, 0.04193980, 0.02979584, 0.02044510, 0.01345224, 0.00839739, 0.00488951, 0.00257636,
    0.00115101, 0.00035515, 0.00000000, 0.00000000,
];

const KAISER8_TABLE: [f64; 36] = [
    0.99635258, 1.00000000, 0.99635258, 0.98548012, 0.96759014, 0.94302200, 0.91223751, 0.87580811,
    0.83439927, 0.78875245, 0.73966538, 0.68797126, 0.63451750, 0.58014482, 0.52566725, 0.47185369,
    0.41941150, 0.36897272, 0.32108304, 0.27619388, 0.23465776, 0.19672670, 0.16255380, 0.13219758,
    0.10562887, 0.08273982, 0.06335451, 0.04724088, 0.03412321, 0.02369490, 0.01563093, 0.00959968,
    0.00527363, 0.00233883, 0.00050000, 0.00000000,
];

const KAISER6_TABLE: [f64; 36] = [
    0.99733006, 1.00000000, 0.99733006, 0.98935595, 0.97618418, 0.95799003, 0.93501423, 0.90755855,
    0.87598009, 0.84068475, 0.80211977, 0.76076565, 0.71712752, 0.67172623, 0.62508937, 0.57774224,
    0.53019925, 0.48295561, 0.43647969, 0.39120616, 0.34752997, 0.30580127, 0.26632152, 0.22934058,
    0.19505503, 0.16360756, 0.13508755, 0.10953262, 0.08693120, 0.06722600, 0.05031820, 0.03607231,
    0.02432151, 0.01487334, 0.00752000, 0.00000000,
];

#[derive(Clone, Copy)]
struct FuncDef {
    table: &'static [f64],
    oversample: i32,
}

const KAISER12: FuncDef = FuncDef {
    table: &KAISER12_TABLE,
    oversample: 64,
};
const KAISER10: FuncDef = FuncDef {
    table: &KAISER10_TABLE,
    oversample: 32,
};
const KAISER8: FuncDef = FuncDef {
    table: &KAISER8_TABLE,
    oversample: 32,
};
const KAISER6: FuncDef = FuncDef {
    table: &KAISER6_TABLE,
    oversample: 32,
};

#[derive(Clone, Copy)]
struct QualityMapping {
    base_length: u32,
    oversample: u32,
    downsample_bandwidth: f32,
    upsample_bandwidth: f32,
    window_func: FuncDef,
}

const QUALITY_MAP: [QualityMapping; 11] = [
    QualityMapping {
        base_length: 8,
        oversample: 4,
        downsample_bandwidth: 0.830,
        upsample_bandwidth: 0.860,
        window_func: KAISER6,
    },
    QualityMapping {
        base_length: 16,
        oversample: 4,
        downsample_bandwidth: 0.850,
        upsample_bandwidth: 0.880,
        window_func: KAISER6,
    },
    QualityMapping {
        base_length: 32,
        oversample: 4,
        downsample_bandwidth: 0.882,
        upsample_bandwidth: 0.910,
        window_func: KAISER6,
    },
    QualityMapping {
        base_length: 48,
        oversample: 8,
        downsample_bandwidth: 0.895,
        upsample_bandwidth: 0.917,
        window_func: KAISER8,
    },
    QualityMapping {
        base_length: 64,
        oversample: 8,
        downsample_bandwidth: 0.921,
        upsample_bandwidth: 0.940,
        window_func: KAISER8,
    },
    QualityMapping {
        base_length: 80,
        oversample: 16,
        downsample_bandwidth: 0.922,
        upsample_bandwidth: 0.940,
        window_func: KAISER10,
    },
    QualityMapping {
        base_length: 96,
        oversample: 16,
        downsample_bandwidth: 0.940,
        upsample_bandwidth: 0.945,
        window_func: KAISER10,
    },
    QualityMapping {
        base_length: 128,
        oversample: 16,
        downsample_bandwidth: 0.950,
        upsample_bandwidth: 0.950,
        window_func: KAISER10,
    },
    QualityMapping {
        base_length: 160,
        oversample: 16,
        downsample_bandwidth: 0.960,
        upsample_bandwidth: 0.960,
        window_func: KAISER10,
    },
    QualityMapping {
        base_length: 192,
        oversample: 32,
        downsample_bandwidth: 0.968,
        upsample_bandwidth: 0.968,
        window_func: KAISER12,
    },
    QualityMapping {
        base_length: 256,
        oversample: 32,
        downsample_bandwidth: 0.975,
        upsample_bandwidth: 0.975,
        window_func: KAISER12,
    },
];

#[inline]
fn compute_func(x: f32, func: FuncDef) -> f64 {
    let y = x * (func.oversample as f32);
    let ind = (y as f64).floor() as usize;
    let frac = y - (ind as f32);
    let f2 = (frac * frac) as f64;
    let f3 = (frac * frac * frac) as f64;
    let fd = frac as f64;
    let interp3 = -0.1666666667 * fd + 0.1666666667 * f3;
    let interp2 = fd + 0.5 * f2 - 0.5 * f3;
    let interp0 = -0.3333333333 * fd + 0.5 * f2 - 0.1666666667 * f3;
    let interp1 = 1.0 - interp3 - interp2 - interp0;
    interp0 * func.table[ind]
        + interp1 * func.table[ind + 1]
        + interp2 * func.table[ind + 2]
        + interp3 * func.table[ind + 3]
}

#[inline]
fn sinc(cutoff: f32, x: f32, n: u32, window_func: FuncDef) -> f32 {
    let xx = x * cutoff;
    let ax = (x as f64).abs();
    if ax < 1e-6 {
        return cutoff;
    } else if ax > 0.5 * (n as f64) {
        return 0.0;
    }
    let mpx = M_PI * (xx as f64);
    let win = compute_func((2.0 * (x as f64) / (n as f64)).abs() as f32, window_func);
    ((cutoff as f64) * mpx.sin() / mpx * win) as f32
}

#[inline]
fn cubic_coef(frac: f32) -> [f32; 4] {
    let i0 = -0.16667_f32 * frac + ((0.16667_f32 * frac) * frac) * frac;
    let i1 = frac + (0.5_f32 * frac) * frac - ((0.5_f32 * frac) * frac) * frac;
    let i3 = -0.33333_f32 * frac + (0.5_f32 * frac) * frac - ((0.16667_f32 * frac) * frac) * frac;
    let i2 = (1.0_f64 - i0 as f64 - i1 as f64 - i3 as f64) as f32;
    [i0, i1, i2, i3]
}

#[inline]
fn compute_gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let temp = a;
        a = b;
        b = temp % b;
    }
    a
}

#[inline]
fn multiply_frac(value: u32, num: u32, den: u32) -> Option<u32> {
    let major = value / den;
    let remain = value % den;
    if remain > u32::MAX / num || major > u32::MAX / num {
        return None;
    }
    let maj_prod = major * num;
    let rem_term = (remain * num) / den;
    if maj_prod > u32::MAX - rem_term {
        return None;
    }
    Some(rem_term + maj_prod)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResamplerKind {
    DirectSingle,
    DirectDouble,
    InterpolateSingle,
    InterpolateDouble,
    Zero,
}

#[allow(clippy::too_many_arguments)]
pub fn resampler_basic_direct_single_slice(
    filt_len: usize,
    sinc_table: &[f32],
    mem: &[f32],
    in_len: i32,
    out: &mut [f32],
    out_stride: usize,
    out_len: i32,
    int_advance: i32,
    frac_advance: i32,
    den_rate: u32,
    last_sample: &mut i32,
    samp_frac_num: &mut u32,
) -> usize {
    let mut out_sample = 0usize;
    let mut ls = *last_sample;
    let mut sfn = *samp_frac_num;
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust
            && filt_len >= 1
            && den_rate >= 1
            && out_stride >= 1
            && ls >= 0
            && in_len >= 0
            && out_len >= 0
            && int_advance >= 0
            && frac_advance >= 0
            && (frac_advance as u32) < den_rate
            && (int_advance as usize) < 1_000_000
            && (in_len as usize) < 100_000_000
            && (out_len as usize) < 100_000_000
            && den_rate < 100_000_000
            && (in_len as usize) + filt_len - 1 <= mem.len()
            && (den_rate as usize) * filt_len <= sinc_table.len()
            && (out_len as usize) * out_stride <= out.len()
        {
            let mut st = [ls as u32, sfn];
            let written = crate::rattle_bridge::resamp_direct_single(
                mode,
                filt_len,
                sinc_table,
                mem,
                in_len as usize,
                out,
                out_stride,
                out_len as usize,
                int_advance as usize,
                frac_advance as u32,
                den_rate,
                &mut st,
            );
            *last_sample = st[0] as i32;
            *samp_frac_num = st[1];
            return written;
        }
    }
    // Bucket A backport: 4-output-wide ILP transpose preserving exact j=0..filt_len order (0 ULP)
    let max_step4 = 4 * (int_advance + 1);
    while ls >= 0
        && ls + max_step4 <= in_len
        && (out_sample as i32) + 4 <= out_len
        && filt_len >= 4
    {
        let mut lss = [0usize; 4];
        let mut offs = [0usize; 4];
        let mut cur_ls = ls;
        let mut cur_sfn = sfn;
        for k in 0..4 {
            lss[k] = cur_ls as usize;
            offs[k] = (cur_sfn as usize) * filt_len;
            cur_ls += int_advance;
            cur_sfn += frac_advance as u32;
            if cur_sfn >= den_rate {
                cur_sfn -= den_rate;
                cur_ls += 1;
            }
        }
        let s0 = &sinc_table[offs[0]..offs[0] + filt_len];
        let s1 = &sinc_table[offs[1]..offs[1] + filt_len];
        let s2 = &sinc_table[offs[2]..offs[2] + filt_len];
        let s3 = &sinc_table[offs[3]..offs[3] + filt_len];
        let m0 = &mem[lss[0]..lss[0] + filt_len];
        let m1 = &mem[lss[1]..lss[1] + filt_len];
        let m2 = &mem[lss[2]..lss[2] + filt_len];
        let m3 = &mem[lss[3]..lss[3] + filt_len];
        let mut acc = [0.0_f32; 4];
        for j in 0..filt_len {
            acc[0] += s0[j] * m0[j];
            acc[1] += s1[j] * m1[j];
            acc[2] += s2[j] * m2[j];
            acc[3] += s3[j] * m3[j];
        }
        out[out_stride * out_sample] = acc[0];
        out[out_stride * (out_sample + 1)] = acc[1];
        out[out_stride * (out_sample + 2)] = acc[2];
        out[out_stride * (out_sample + 3)] = acc[3];
        out_sample += 4;
        ls = cur_ls;
        sfn = cur_sfn;
    }
    while !(ls >= in_len || (out_sample as i32) >= out_len) {
        let sinct = &sinc_table[(sfn as usize) * filt_len..];
        let iptr = &mem[ls as usize..];
        let mut sum = 0.0_f32;
        for j in 0..filt_len {
            sum += sinct[j] * iptr[j];
        }
        out[out_stride * out_sample] = sum;
        out_sample += 1;
        ls += int_advance;
        sfn += frac_advance as u32;
        if sfn >= den_rate {
            sfn -= den_rate;
            ls += 1;
        }
    }
    *last_sample = ls;
    *samp_frac_num = sfn;
    out_sample
}

#[allow(clippy::too_many_arguments)]
pub fn resampler_basic_direct_double_slice(
    filt_len: usize,
    sinc_table: &[f32],
    mem: &[f32],
    in_len: i32,
    out: &mut [f32],
    out_stride: usize,
    out_len: i32,
    int_advance: i32,
    frac_advance: i32,
    den_rate: u32,
    last_sample: &mut i32,
    samp_frac_num: &mut u32,
) -> usize {
    let mut out_sample = 0usize;
    let mut ls = *last_sample;
    let mut sfn = *samp_frac_num;
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust
            && filt_len >= 4
            && filt_len % 4 == 0
            && den_rate >= 1
            && out_stride >= 1
            && ls >= 0
            && in_len >= 0
            && out_len >= 0
            && int_advance >= 0
            && frac_advance >= 0
            && (frac_advance as u32) < den_rate
            && (int_advance as usize) < 1_000_000
            && (in_len as usize) < 100_000_000
            && (out_len as usize) < 100_000_000
            && den_rate < 100_000_000
            && (in_len as usize) + filt_len - 1 <= mem.len()
            && (den_rate as usize) * filt_len <= sinc_table.len()
            && (out_len as usize) * out_stride <= out.len()
        {
            let mut st = [ls as u32, sfn];
            let written = crate::rattle_bridge::resamp_direct_double(
                mode,
                filt_len,
                sinc_table,
                mem,
                in_len as usize,
                out,
                out_stride,
                out_len as usize,
                int_advance as usize,
                frac_advance as u32,
                den_rate,
                &mut st,
            );
            *last_sample = st[0] as i32;
            *samp_frac_num = st[1];
            return written;
        }
    }
    while !(ls >= in_len || (out_sample as i32) >= out_len) {
        let sinct = &sinc_table[(sfn as usize) * filt_len..];
        let iptr = &mem[ls as usize..];
        let mut accum = [0.0_f64; 4];
        let mut j = 0usize;
        while j < filt_len {
            accum[0] += (sinct[j] * iptr[j]) as f64;
            accum[1] += (sinct[j + 1] * iptr[j + 1]) as f64;
            accum[2] += (sinct[j + 2] * iptr[j + 2]) as f64;
            accum[3] += (sinct[j + 3] * iptr[j + 3]) as f64;
            j += 4;
        }
        let sum = accum[0] + accum[1] + accum[2] + accum[3];
        out[out_stride * out_sample] = sum as f32;
        out_sample += 1;
        ls += int_advance;
        sfn += frac_advance as u32;
        if sfn >= den_rate {
            sfn -= den_rate;
            ls += 1;
        }
    }
    *last_sample = ls;
    *samp_frac_num = sfn;
    out_sample
}

#[allow(clippy::too_many_arguments)]
pub fn resampler_basic_interpolate_single_slice(
    filt_len: usize,
    oversample: usize,
    sinc_table: &[f32],
    mem: &[f32],
    in_len: i32,
    out: &mut [f32],
    out_stride: usize,
    out_len: i32,
    int_advance: i32,
    frac_advance: i32,
    den_rate: u32,
    last_sample: &mut i32,
    samp_frac_num: &mut u32,
) -> usize {
    let mut out_sample = 0usize;
    let mut ls = *last_sample;
    let mut sfn = *samp_frac_num;
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust
            && filt_len >= 1
            && oversample >= 1
            && oversample <= 1024
            && den_rate >= 1
            && out_stride >= 1
            && ls >= 0
            && in_len >= 0
            && out_len >= 0
            && int_advance >= 0
            && frac_advance >= 0
            && (frac_advance as u32) < den_rate
            && (int_advance as usize) < 1_000_000
            && (in_len as usize) < 100_000_000
            && (out_len as usize) < 100_000_000
            && den_rate < 2_000_000
            && (in_len as usize) + filt_len - 1 <= mem.len()
            && filt_len * oversample + 8 <= sinc_table.len()
            && (out_len as usize) * out_stride <= out.len()
        {
            let mut st = [ls as u32, sfn];
            let written = crate::rattle_bridge::resamp_interp_single(
                mode,
                filt_len,
                oversample,
                sinc_table,
                mem,
                in_len as usize,
                out,
                out_stride,
                out_len as usize,
                int_advance as usize,
                frac_advance as u32,
                den_rate,
                &mut st,
            );
            *last_sample = st[0] as i32;
            *samp_frac_num = st[1];
            return written;
        }
    }
    let os_u32 = oversample as u32;
    let den_f = den_rate as f32;
    // Bucket A backport: 4-output ILP batching + strength-reduced base + auto-vectorizable [f32; 4]
    let max_step4 = 4 * (int_advance + 1);
    while ls >= 0 && ls + max_step4 <= in_len && (out_sample as i32) + 4 <= out_len {
        let mut lss = [0usize; 4];
        let mut bases = [0usize; 4];
        let mut fracs = [0.0_f32; 4];
        let mut cur_ls = ls;
        let mut cur_sfn = sfn;
        for k in 0..4 {
            let prod = cur_sfn * os_u32;
            let offset = (prod / den_rate) as usize;
            lss[k] = cur_ls as usize;
            bases[k] = 2 + oversample - offset;
            fracs[k] = ((prod % den_rate) as f32) / den_f;
            cur_ls += int_advance;
            cur_sfn += frac_advance as u32;
            if cur_sfn >= den_rate {
                cur_sfn -= den_rate;
                cur_ls += 1;
            }
        }
        let m0 = &mem[lss[0]..lss[0] + filt_len];
        let m1 = &mem[lss[1]..lss[1] + filt_len];
        let m2 = &mem[lss[2]..lss[2] + filt_len];
        let m3 = &mem[lss[3]..lss[3] + filt_len];
        let mut a0 = [0.0_f32; 4];
        let mut a1 = [0.0_f32; 4];
        let mut a2 = [0.0_f32; 4];
        let mut a3 = [0.0_f32; 4];
        let mut b0 = bases[0];
        let mut b1 = bases[1];
        let mut b2 = bases[2];
        let mut b3 = bases[3];
        for j in 0..filt_len {
            let c0 = m0[j];
            let s0 = &sinc_table[b0..b0 + 4];
            a0[0] += c0 * s0[0];
            a0[1] += c0 * s0[1];
            a0[2] += c0 * s0[2];
            a0[3] += c0 * s0[3];

            let c1 = m1[j];
            let s1 = &sinc_table[b1..b1 + 4];
            a1[0] += c1 * s1[0];
            a1[1] += c1 * s1[1];
            a1[2] += c1 * s1[2];
            a1[3] += c1 * s1[3];

            let c2 = m2[j];
            let s2 = &sinc_table[b2..b2 + 4];
            a2[0] += c2 * s2[0];
            a2[1] += c2 * s2[1];
            a2[2] += c2 * s2[2];
            a2[3] += c2 * s2[3];

            let c3 = m3[j];
            let s3 = &sinc_table[b3..b3 + 4];
            a3[0] += c3 * s3[0];
            a3[1] += c3 * s3[1];
            a3[2] += c3 * s3[2];
            a3[3] += c3 * s3[3];

            b0 += oversample;
            b1 += oversample;
            b2 += oversample;
            b3 += oversample;
        }
        let accs = [a0, a1, a2, a3];
        for k in 0..4 {
            let interp = cubic_coef(fracs[k]);
            let acc = accs[k];
            out[out_stride * (out_sample + k)] = interp[0] * acc[0]
                + interp[1] * acc[1]
                + interp[2] * acc[2]
                + interp[3] * acc[3];
        }
        out_sample += 4;
        ls = cur_ls;
        sfn = cur_sfn;
    }
    while !(ls >= in_len || (out_sample as i32) >= out_len) {
        let iptr = &mem[ls as usize..ls as usize + filt_len];
        let prod = sfn * os_u32;
        let offset = (prod / den_rate) as usize;
        let frac = ((prod % den_rate) as f32) / den_f;
        let mut accum = [0.0_f32; 4];
        let mut b = 2 + oversample - offset;
        for &curr_in in iptr {
            let s = &sinc_table[b..b + 4];
            accum[0] += curr_in * s[0];
            accum[1] += curr_in * s[1];
            accum[2] += curr_in * s[2];
            accum[3] += curr_in * s[3];
            b += oversample;
        }
        let interp = cubic_coef(frac);
        let sum = interp[0] * accum[0]
            + interp[1] * accum[1]
            + interp[2] * accum[2]
            + interp[3] * accum[3];
        out[out_stride * out_sample] = sum;
        out_sample += 1;
        ls += int_advance;
        sfn += frac_advance as u32;
        if sfn >= den_rate {
            sfn -= den_rate;
            ls += 1;
        }
    }
    *last_sample = ls;
    *samp_frac_num = sfn;
    out_sample
}

#[allow(clippy::too_many_arguments)]
pub fn resampler_basic_interpolate_double_slice(
    filt_len: usize,
    oversample: usize,
    sinc_table: &[f32],
    mem: &[f32],
    in_len: i32,
    out: &mut [f32],
    out_stride: usize,
    out_len: i32,
    int_advance: i32,
    frac_advance: i32,
    den_rate: u32,
    last_sample: &mut i32,
    samp_frac_num: &mut u32,
) -> usize {
    let mut out_sample = 0usize;
    let mut ls = *last_sample;
    let mut sfn = *samp_frac_num;
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust
            && filt_len >= 1
            && oversample >= 1
            && oversample <= 1024
            && den_rate >= 1
            && out_stride >= 1
            && ls >= 0
            && in_len >= 0
            && out_len >= 0
            && int_advance >= 0
            && frac_advance >= 0
            && (frac_advance as u32) < den_rate
            && (int_advance as usize) < 1_000_000
            && (in_len as usize) < 100_000_000
            && (out_len as usize) < 100_000_000
            && den_rate < 2_000_000
            && (in_len as usize) + filt_len - 1 <= mem.len()
            && filt_len * oversample + 8 <= sinc_table.len()
            && (out_len as usize) * out_stride <= out.len()
        {
            let mut st = [ls as u32, sfn];
            let written = crate::rattle_bridge::resamp_interp_double(
                mode,
                filt_len,
                oversample,
                sinc_table,
                mem,
                in_len as usize,
                out,
                out_stride,
                out_len as usize,
                int_advance as usize,
                frac_advance as u32,
                den_rate,
                &mut st,
            );
            *last_sample = st[0] as i32;
            *samp_frac_num = st[1];
            return written;
        }
    }
    let os_u32 = oversample as u32;
    while !(ls >= in_len || (out_sample as i32) >= out_len) {
        let iptr = &mem[ls as usize..];
        let prod = sfn * os_u32;
        let offset = (prod / den_rate) as usize;
        let frac = ((prod % den_rate) as f32) / (den_rate as f32);
        let mut accum = [0.0_f64; 4];
        for j in 0..filt_len {
            let curr_in = iptr[j] as f64;
            let base = 4 + (j + 1) * oversample - offset;
            accum[0] += curr_in * (sinc_table[base - 2] as f64);
            accum[1] += curr_in * (sinc_table[base - 1] as f64);
            accum[2] += curr_in * (sinc_table[base] as f64);
            accum[3] += curr_in * (sinc_table[base + 1] as f64);
        }
        let interp = cubic_coef(frac);
        let sum = ((interp[0] as f64) * accum[0]
            + (interp[1] as f64) * accum[1]
            + (interp[2] as f64) * accum[2]
            + (interp[3] as f64) * accum[3]) as f32;
        out[out_stride * out_sample] = sum;
        out_sample += 1;
        ls += int_advance;
        sfn += frac_advance as u32;
        if sfn >= den_rate {
            sfn -= den_rate;
            ls += 1;
        }
    }
    *last_sample = ls;
    *samp_frac_num = sfn;
    out_sample
}

#[derive(Clone, Debug)]
pub struct SpeexResamplerState {
    in_rate: u32,
    out_rate: u32,
    num_rate: u32,
    den_rate: u32,
    quality: i32,
    nb_channels: u32,
    filt_len: u32,
    mem_alloc_size: u32,
    buffer_size: u32,
    int_advance: i32,
    frac_advance: i32,
    cutoff: f32,
    oversample: u32,
    initialised: bool,
    started: bool,
    last_sample: Vec<i32>,
    samp_frac_num: Vec<u32>,
    magic_samples: Vec<u32>,
    mem: Vec<f32>,
    sinc_table: Vec<f32>,
    kind: ResamplerKind,
    pub in_stride: usize,
    pub out_stride: usize,
}

impl SpeexResamplerState {
    pub fn new(nb_channels: u32, in_rate: u32, out_rate: u32, quality: i32) -> Result<Self, i32> {
        Self::new_frac(nb_channels, in_rate, out_rate, in_rate, out_rate, quality)
    }

    pub fn new_frac(
        nb_channels: u32,
        ratio_num: u32,
        ratio_den: u32,
        in_rate: u32,
        out_rate: u32,
        quality: i32,
    ) -> Result<Self, i32> {
        if nb_channels == 0 || ratio_num == 0 || ratio_den == 0 || !(0..=10).contains(&quality) {
            return Err(RESAMPLER_ERR_INVALID_ARG);
        }
        let ch = nb_channels as usize;
        let mut st = Self {
            in_rate: 0,
            out_rate: 0,
            num_rate: 0,
            den_rate: 0,
            quality: -1,
            nb_channels,
            filt_len: 0,
            mem_alloc_size: 0,
            buffer_size: 160,
            int_advance: 0,
            frac_advance: 0,
            cutoff: 1.0,
            oversample: 0,
            initialised: false,
            started: false,
            last_sample: vec![0; ch],
            samp_frac_num: vec![0; ch],
            magic_samples: vec![0; ch],
            mem: Vec::new(),
            sinc_table: Vec::new(),
            kind: ResamplerKind::Zero,
            in_stride: 1,
            out_stride: 1,
        };
        st.set_quality(quality)?;
        st.set_rate_frac(ratio_num, ratio_den, in_rate, out_rate)?;
        st.update_filter()?;
        st.initialised = true;
        Ok(st)
    }

    pub fn set_quality(&mut self, quality: i32) -> Result<(), i32> {
        if !(0..=10).contains(&quality) {
            return Err(RESAMPLER_ERR_INVALID_ARG);
        }
        if self.quality == quality {
            return Ok(());
        }
        self.quality = quality;
        if self.initialised {
            self.update_filter()?;
        }
        Ok(())
    }

    pub fn set_rate(&mut self, in_rate: u32, out_rate: u32) -> Result<(), i32> {
        self.set_rate_frac(in_rate, out_rate, in_rate, out_rate)
    }

    pub fn set_rate_frac(
        &mut self,
        ratio_num: u32,
        ratio_den: u32,
        in_rate: u32,
        out_rate: u32,
    ) -> Result<(), i32> {
        if ratio_num == 0 || ratio_den == 0 {
            return Err(RESAMPLER_ERR_INVALID_ARG);
        }
        if self.in_rate == in_rate
            && self.out_rate == out_rate
            && self.num_rate == ratio_num
            && self.den_rate == ratio_den
        {
            return Ok(());
        }
        let old_den = self.den_rate;
        self.in_rate = in_rate;
        self.out_rate = out_rate;
        let fact = compute_gcd(ratio_num, ratio_den);
        self.num_rate = ratio_num / fact;
        self.den_rate = ratio_den / fact;
        if old_den > 0 {
            for i in 0..self.nb_channels as usize {
                self.samp_frac_num[i] =
                    multiply_frac(self.samp_frac_num[i], self.den_rate, old_den)
                        .ok_or(RESAMPLER_ERR_OVERFLOW)?;
                if self.samp_frac_num[i] >= self.den_rate {
                    self.samp_frac_num[i] = self.den_rate - 1;
                }
            }
        }
        if self.initialised {
            self.update_filter()?;
        }
        Ok(())
    }

    pub fn reset_mem(&mut self) {
        let ch = self.nb_channels as usize;
        for i in 0..ch {
            self.last_sample[i] = 0;
            self.magic_samples[i] = 0;
            self.samp_frac_num[i] = 0;
        }
        let n = ch * (self.filt_len as usize - 1);
        for v in &mut self.mem[..n] {
            *v = 0.0;
        }
    }

    pub fn skip_zeros(&mut self) {
        let half = (self.filt_len / 2) as i32;
        for ls in &mut self.last_sample {
            *ls = half;
        }
    }

    pub fn input_latency(&self) -> usize {
        (self.filt_len / 2) as usize
    }

    pub fn output_latency(&self) -> usize {
        (((self.filt_len / 2) * self.den_rate + (self.num_rate >> 1)) / self.num_rate) as usize
    }

    fn update_filter(&mut self) -> Result<(), i32> {
        let old_length = self.filt_len;
        let old_alloc_size = self.mem_alloc_size;
        let qm = QUALITY_MAP[self.quality as usize];

        self.int_advance = (self.num_rate / self.den_rate) as i32;
        self.frac_advance = (self.num_rate % self.den_rate) as i32;
        self.oversample = qm.oversample;
        self.filt_len = qm.base_length;

        if self.num_rate > self.den_rate {
            self.cutoff = qm.downsample_bandwidth * (self.den_rate as f32) / (self.num_rate as f32);
            self.filt_len = multiply_frac(self.filt_len, self.num_rate, self.den_rate)
                .ok_or(RESAMPLER_ERR_ALLOC_FAILED)?;
            self.filt_len = ((self.filt_len - 1) & !0x7) + 8;
            if 2 * self.den_rate < self.num_rate {
                self.oversample >>= 1;
            }
            if 4 * self.den_rate < self.num_rate {
                self.oversample >>= 1;
            }
            if 8 * self.den_rate < self.num_rate {
                self.oversample >>= 1;
            }
            if 16 * self.den_rate < self.num_rate {
                self.oversample >>= 1;
            }
            if self.oversample < 1 {
                self.oversample = 1;
            }
        } else {
            self.cutoff = qm.upsample_bandwidth;
        }

        let max_elems = (i32::MAX as usize) / core::mem::size_of::<f32>();
        let use_direct = (self.filt_len as u64) * (self.den_rate as u64)
            <= (self.filt_len as u64) * (self.oversample as u64) + 8
            && max_elems / (self.den_rate as usize) >= (self.filt_len as usize);

        let min_sinc_table_length = if use_direct {
            (self.filt_len as usize) * (self.den_rate as usize)
        } else {
            if (max_elems - 8) / (self.oversample as usize) < (self.filt_len as usize) {
                self.kind = ResamplerKind::Zero;
                self.filt_len = old_length;
                return Err(RESAMPLER_ERR_ALLOC_FAILED);
            }
            (self.filt_len as usize) * (self.oversample as usize) + 8
        };

        if self.sinc_table.len() < min_sinc_table_length {
            self.sinc_table.resize(min_sinc_table_length, 0.0);
        }

        if use_direct {
            for i in 0..self.den_rate {
                for j in 0..self.filt_len {
                    let x = ((j as i32 - (self.filt_len as i32) / 2 + 1) as f32)
                        - (i as f32) / (self.den_rate as f32);
                    self.sinc_table[(i as usize) * (self.filt_len as usize) + (j as usize)] =
                        sinc(self.cutoff, x, self.filt_len, qm.window_func);
                }
            }
            self.kind = if self.quality > 8 {
                ResamplerKind::DirectDouble
            } else {
                ResamplerKind::DirectSingle
            };
        } else {
            let end = (self.oversample * self.filt_len + 4) as i32;
            let mut i = -4i32;
            while i < end {
                let x = (i as f32) / (self.oversample as f32) - ((self.filt_len / 2) as f32);
                self.sinc_table[(i + 4) as usize] =
                    sinc(self.cutoff, x, self.filt_len, qm.window_func);
                i += 1;
            }
            self.kind = if self.quality > 8 {
                ResamplerKind::InterpolateDouble
            } else {
                ResamplerKind::InterpolateSingle
            };
        }

        let min_alloc_size = self.filt_len - 1 + self.buffer_size;
        if min_alloc_size > self.mem_alloc_size {
            self.mem
                .resize((self.nb_channels as usize) * (min_alloc_size as usize), 0.0);
            self.mem_alloc_size = min_alloc_size;
        }

        if !self.started {
            for v in &mut self.mem {
                *v = 0.0;
            }
        } else if self.filt_len > old_length {
            let mut i = self.nb_channels as usize;
            while i > 0 {
                i -= 1;
                let start = i * (self.mem_alloc_size as usize);
                let magic = self.magic_samples[i] as usize;
                let olen = old_length as usize + 2 * magic;
                let mut j = old_length as usize - 1 + magic;
                while j > 0 {
                    j -= 1;
                    self.mem[start + j + magic] = self.mem[i * (old_alloc_size as usize) + j];
                }
                for k in 0..magic {
                    self.mem[start + k] = 0.0;
                }
                self.magic_samples[i] = 0;
                if (self.filt_len as usize) > olen {
                    let mut k = 0usize;
                    while k < olen - 1 {
                        self.mem[start + (self.filt_len as usize - 2 - k)] =
                            self.mem[start + (olen - 2 - k)];
                        k += 1;
                    }
                    while k < self.filt_len as usize - 1 {
                        self.mem[start + (self.filt_len as usize - 2 - k)] = 0.0;
                        k += 1;
                    }
                    self.last_sample[i] += ((self.filt_len as usize - olen) / 2) as i32;
                } else {
                    let new_magic = (olen - self.filt_len as usize) / 2;
                    for k in 0..(self.filt_len as usize - 1 + new_magic) {
                        self.mem[start + k] = self.mem[start + k + new_magic];
                    }
                    self.magic_samples[i] = new_magic as u32;
                }
            }
        } else if self.filt_len < old_length {
            for i in 0..self.nb_channels as usize {
                let old_magic = self.magic_samples[i] as usize;
                let new_magic = ((old_length - self.filt_len) / 2) as usize;
                let base = i * (self.mem_alloc_size as usize);
                for j in 0..(self.filt_len as usize - 1 + new_magic + old_magic) {
                    self.mem[base + j] = self.mem[base + j + new_magic];
                }
                self.magic_samples[i] = (new_magic + old_magic) as u32;
            }
        }
        Ok(())
    }

    fn process_native(
        &mut self,
        channel_index: usize,
        in_len: &mut usize,
        out: &mut [f32],
        out_len: &mut usize,
    ) {
        self.started = true;
        let filt_len = self.filt_len as usize;
        let mem_base = channel_index * (self.mem_alloc_size as usize);
        let out_sample = match self.kind {
            ResamplerKind::DirectSingle => resampler_basic_direct_single_slice(
                filt_len,
                &self.sinc_table,
                &self.mem[mem_base..],
                *in_len as i32,
                out,
                self.out_stride,
                *out_len as i32,
                self.int_advance,
                self.frac_advance,
                self.den_rate,
                &mut self.last_sample[channel_index],
                &mut self.samp_frac_num[channel_index],
            ),
            ResamplerKind::DirectDouble => resampler_basic_direct_double_slice(
                filt_len,
                &self.sinc_table,
                &self.mem[mem_base..],
                *in_len as i32,
                out,
                self.out_stride,
                *out_len as i32,
                self.int_advance,
                self.frac_advance,
                self.den_rate,
                &mut self.last_sample[channel_index],
                &mut self.samp_frac_num[channel_index],
            ),
            ResamplerKind::InterpolateSingle => resampler_basic_interpolate_single_slice(
                filt_len,
                self.oversample as usize,
                &self.sinc_table,
                &self.mem[mem_base..],
                *in_len as i32,
                out,
                self.out_stride,
                *out_len as i32,
                self.int_advance,
                self.frac_advance,
                self.den_rate,
                &mut self.last_sample[channel_index],
                &mut self.samp_frac_num[channel_index],
            ),
            ResamplerKind::InterpolateDouble => resampler_basic_interpolate_double_slice(
                filt_len,
                self.oversample as usize,
                &self.sinc_table,
                &self.mem[mem_base..],
                *in_len as i32,
                out,
                self.out_stride,
                *out_len as i32,
                self.int_advance,
                self.frac_advance,
                self.den_rate,
                &mut self.last_sample[channel_index],
                &mut self.samp_frac_num[channel_index],
            ),
            ResamplerKind::Zero => {
                let mut os = 0usize;
                let mut ls = self.last_sample[channel_index];
                let mut sfn = self.samp_frac_num[channel_index];
                while !(ls >= *in_len as i32 || os >= *out_len) {
                    out[self.out_stride * os] = 0.0;
                    os += 1;
                    ls += self.int_advance;
                    sfn += self.frac_advance as u32;
                    if sfn >= self.den_rate {
                        sfn -= self.den_rate;
                        ls += 1;
                    }
                }
                self.last_sample[channel_index] = ls;
                self.samp_frac_num[channel_index] = sfn;
                os
            }
        };

        if self.last_sample[channel_index] < (*in_len as i32) {
            *in_len = self.last_sample[channel_index] as usize;
        }
        *out_len = out_sample;
        self.last_sample[channel_index] -= *in_len as i32;

        let ilen = *in_len;
        for j in 0..(filt_len - 1) {
            self.mem[mem_base + j] = self.mem[mem_base + j + ilen];
        }
    }

    fn process_magic(&mut self, channel_index: usize, out: &mut [f32], out_len: usize) -> usize {
        let mut tmp_in_len = self.magic_samples[channel_index] as usize;
        let mut tmp_out_len = out_len;
        self.process_native(channel_index, &mut tmp_in_len, out, &mut tmp_out_len);
        self.magic_samples[channel_index] -= tmp_in_len as u32;
        if self.magic_samples[channel_index] != 0 {
            let mem_base = channel_index * (self.mem_alloc_size as usize);
            let n = self.filt_len as usize;
            for i in 0..self.magic_samples[channel_index] as usize {
                self.mem[mem_base + n - 1 + i] = self.mem[mem_base + n - 1 + i + tmp_in_len];
            }
        }
        tmp_out_len
    }

    pub fn process_float(
        &mut self,
        channel_index: usize,
        input: Option<&[f32]>,
        in_len: &mut usize,
        out: &mut [f32],
        out_len: &mut usize,
    ) -> i32 {
        let mut ilen = *in_len;
        let mut olen = *out_len;
        let filt_offs = self.filt_len as usize - 1;
        let xlen = self.mem_alloc_size as usize - filt_offs;
        let mem_base = channel_index * (self.mem_alloc_size as usize);
        let istride = self.in_stride;
        let ostride = self.out_stride;
        let mut out_pos = 0usize;
        let mut in_pos = 0usize;

        if self.magic_samples[channel_index] != 0 {
            let consumed = self.process_magic(channel_index, &mut out[out_pos..], olen);
            olen -= consumed;
            out_pos += consumed * ostride;
        }
        if self.magic_samples[channel_index] == 0 {
            while ilen != 0 && olen != 0 {
                let mut ichunk = ilen.min(xlen);
                let mut ochunk = olen;
                if let Some(inp) = input {
                    for j in 0..ichunk {
                        self.mem[mem_base + j + filt_offs] = inp[in_pos + j * istride];
                    }
                } else {
                    for j in 0..ichunk {
                        self.mem[mem_base + j + filt_offs] = 0.0;
                    }
                }
                self.process_native(channel_index, &mut ichunk, &mut out[out_pos..], &mut ochunk);
                ilen -= ichunk;
                olen -= ochunk;
                out_pos += ochunk * ostride;
                if input.is_some() {
                    in_pos += ichunk * istride;
                }
            }
        }
        *in_len -= ilen;
        *out_len -= olen;
        if self.kind == ResamplerKind::Zero {
            RESAMPLER_ERR_ALLOC_FAILED
        } else {
            RESAMPLER_ERR_SUCCESS
        }
    }

    pub fn process_int(
        &mut self,
        channel_index: usize,
        input: Option<&[i16]>,
        in_len: &mut usize,
        out: &mut [i16],
        out_len: &mut usize,
    ) -> i32 {
        let istride_save = self.in_stride;
        let ostride_save = self.out_stride;
        let mut ilen = *in_len;
        let mut olen = *out_len;
        let filt_offs = self.filt_len as usize - 1;
        let xlen = self.mem_alloc_size as usize - filt_offs;
        let mem_base = channel_index * (self.mem_alloc_size as usize);
        let mut ystack = [0.0_f32; FIXED_STACK_ALLOC];
        let mut out_pos = 0usize;
        let mut in_pos = 0usize;

        self.out_stride = 1;
        while ilen != 0 && olen != 0 {
            let mut ichunk = ilen.min(xlen);
            let mut ochunk = olen.min(FIXED_STACK_ALLOC);
            let mut omagic = 0usize;

            if self.magic_samples[channel_index] != 0 {
                omagic = self.process_magic(channel_index, &mut ystack, ochunk);
                ochunk -= omagic;
                olen -= omagic;
            }
            if self.magic_samples[channel_index] == 0 {
                if let Some(inp) = input {
                    for j in 0..ichunk {
                        self.mem[mem_base + j + filt_offs] = inp[in_pos + j * istride_save] as f32;
                    }
                } else {
                    for j in 0..ichunk {
                        self.mem[mem_base + j + filt_offs] = 0.0;
                    }
                }
                self.process_native(
                    channel_index,
                    &mut ichunk,
                    &mut ystack[omagic..],
                    &mut ochunk,
                );
            } else {
                ichunk = 0;
                ochunk = 0;
            }

            let total_out = ochunk + omagic;
            for j in 0..total_out {
                out[out_pos + j * ostride_save] = word2int(ystack[j]);
            }
            ilen -= ichunk;
            olen -= ochunk;
            out_pos += total_out * ostride_save;
            if input.is_some() {
                in_pos += ichunk * istride_save;
            }
        }
        self.out_stride = ostride_save;
        *in_len -= ilen;
        *out_len -= olen;
        if self.kind == ResamplerKind::Zero {
            RESAMPLER_ERR_ALLOC_FAILED
        } else {
            RESAMPLER_ERR_SUCCESS
        }
    }
}

// ============================================================================
// Bark FilterBank (`filterbank.c`)
// ============================================================================

#[inline]
fn to_bark(n: f32) -> f32 {
    let a = ((0.00074_f32 * n) as f64).atan();
    let b = ((n * n * 1.85e-8_f32) as f64).atan();
    ((13.1_f32 as f64) * a + (2.24_f32 as f64) * b + ((1e-4_f32 * n) as f64)) as f32
}

#[derive(Clone, Debug)]
pub struct FilterBank {
    pub nb_banks: usize,
    pub len: usize,
    pub bank_left: Vec<usize>,
    pub bank_right: Vec<usize>,
    pub filter_left: Vec<f32>,
    pub filter_right: Vec<f32>,
    pub scaling: Vec<f32>,
}

impl FilterBank {
    pub fn new(banks: usize, sampling: i32, len: usize) -> Self {
        let df = (sampling as f32) / ((2 * len) as f32);
        let max_mel = to_bark((sampling / 2) as f32);
        let mel_interval = max_mel / ((banks - 1) as f32);

        let mut bank_left = vec![0usize; len];
        let mut bank_right = vec![0usize; len];
        let mut filter_left = vec![0.0_f32; len];
        let mut filter_right = vec![0.0_f32; len];
        let mut scaling = vec![0.0_f32; banks];

        for i in 0..len {
            let curr_freq = (i as f32) * df;
            let mel = to_bark(curr_freq);
            if mel > max_mel {
                break;
            }
            let mut id1 = ((mel / mel_interval) as f64).floor() as i32;
            let val = if id1 > (banks as i32) - 2 {
                id1 = (banks as i32) - 2;
                1.0_f32
            } else {
                (mel - (id1 as f32) * mel_interval) / mel_interval
            };
            let id1u = id1 as usize;
            let id2u = id1u + 1;
            bank_left[i] = id1u;
            filter_left[i] = 1.0_f32 - val;
            bank_right[i] = id2u;
            filter_right[i] = val;
        }

        for i in 0..len {
            scaling[bank_left[i]] += filter_left[i];
            scaling[bank_right[i]] += filter_right[i];
        }
        for s in &mut scaling {
            *s = 1.0_f32 / *s;
        }

        Self {
            nb_banks: banks,
            len,
            bank_left,
            bank_right,
            filter_left,
            filter_right,
            scaling,
        }
    }

    pub fn compute_bank32(&self, ps: &[f32], mel: &mut [f32]) {
        for v in &mut mel[..self.nb_banks] {
            *v = 0.0;
        }
        for i in 0..self.len {
            mel[self.bank_left[i]] += self.filter_left[i] * ps[i];
            mel[self.bank_right[i]] += self.filter_right[i] * ps[i];
        }
    }

    pub fn compute_psd16(&self, mel: &[f32], ps: &mut [f32]) {
        for i in 0..self.len {
            let tmp = mel[self.bank_left[i]] * self.filter_left[i]
                + mel[self.bank_right[i]] * self.filter_right[i];
            ps[i] = tmp;
        }
    }
}

// ============================================================================
// MDF Acoustic Echo Canceller (`mdf.c`)
// ============================================================================

#[inline]
pub fn filter_dc_notch16_slice(
    input: &[i16],
    radius: f32,
    out: &mut [f32],
    mem: &mut [f32; 2],
    stride: usize,
) {
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust
            && stride >= 1
            && out.len() * stride <= input.len()
        {
            crate::rattle_bridge::filter_dc_notch16(mode, input, radius, out, mem, stride);
            return;
        }
    }
    let den2 = (((radius * radius) as f64)
        + 0.7_f64 * ((1.0_f32 - radius) as f64) * ((1.0_f32 - radius) as f64))
        as f32;
    for (i, out_v) in out.iter_mut().enumerate() {
        let vin = input[i * stride] as f32;
        let vout = mem[0] + vin;
        mem[0] = mem[1] + 2.0_f32 * (-vin + radius * vout);
        mem[1] = vin - den2 * vout;
        *out_v = radius * vout;
    }
}

#[inline]
pub fn mdf_inner_prod_slice(x: &[f32], y: &[f32], len: usize) -> f32 {
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust && len <= x.len() && len <= y.len() {
            return crate::rattle_bridge::mdf_inner_prod(mode, x, y, len);
        }
    }
    let mut sum = 0.0_f32;
    let pairs = len >> 1;
    for i in 0..pairs {
        let mut part = 0.0_f32;
        part += x[2 * i] * y[2 * i];
        part += x[2 * i + 1] * y[2 * i + 1];
        sum += part;
    }
    sum
}

#[inline]
pub fn power_spectrum_slice(x: &[f32], ps: &mut [f32], n: usize) {
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust
            && n >= 2
            && n % 2 == 0
            && n <= x.len()
            && n / 2 + 1 <= ps.len()
        {
            crate::rattle_bridge::power_spectrum(mode, x, ps, n);
            return;
        }
    }
    ps[0] = x[0] * x[0];
    let mut i = 1usize;
    let mut j = 1usize;
    while i < n - 1 {
        ps[j] = x[i] * x[i] + x[i + 1] * x[i + 1];
        i += 2;
        j += 1;
    }
    ps[j] = x[i] * x[i];
}

#[inline]
pub fn power_spectrum_accum_slice(x: &[f32], ps: &mut [f32], n: usize) {
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust
            && n >= 2
            && n % 2 == 0
            && n <= x.len()
            && n / 2 + 1 <= ps.len()
        {
            crate::rattle_bridge::power_spectrum_accum(mode, x, ps, n);
            return;
        }
    }
    ps[0] += x[0] * x[0];
    let mut i = 1usize;
    let mut j = 1usize;
    while i < n - 1 {
        ps[j] += x[i] * x[i] + x[i + 1] * x[i + 1];
        i += 2;
        j += 1;
    }
    ps[j] += x[i] * x[i];
}

#[inline]
pub fn spectral_mul_accum_slice(x: &[f32], y: &[f32], acc: &mut [f32], n: usize, m: usize) {
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust
            && n >= 2
            && n % 2 == 0
            && m * n <= x.len()
            && m * n <= y.len()
            && n <= acc.len()
        {
            crate::rattle_bridge::spectral_mul_accum(mode, x, y, acc, n, m);
            return;
        }
    }
    // Bucket A backport: register-blocked 8-complex-bin pass across all m blocks (0 ULP)
    let mut dc = 0.0_f32;
    let mut nyq = 0.0_f32;
    for j in 0..m {
        let base = j * n;
        dc += x[base] * y[base];
        nyq += x[base + n - 1] * y[base + n - 1];
    }
    acc[0] = dc;
    acc[n - 1] = nyq;
    let mut i = 1usize;
    while i + 16 <= n {
        let mut ar = [0.0_f32; 8];
        let mut ai = [0.0_f32; 8];
        for j in 0..m {
            let xk = &x[j * n + i..j * n + i + 16];
            let yk = &y[j * n + i..j * n + i + 16];
            for l in 0..8 {
                let xr = xk[2 * l];
                let xi = xk[2 * l + 1];
                let yr = yk[2 * l];
                let yi = yk[2 * l + 1];
                ar[l] += xr * yr - xi * yi;
                ai[l] += xi * yr + xr * yi;
            }
        }
        let ak = &mut acc[i..i + 16];
        for l in 0..8 {
            ak[2 * l] = ar[l];
            ak[2 * l + 1] = ai[l];
        }
        i += 16;
    }
    while i < n - 1 {
        let mut sr = 0.0_f32;
        let mut si = 0.0_f32;
        for j in 0..m {
            let off = j * n + i;
            let xr = x[off];
            let xi = x[off + 1];
            let yr = y[off];
            let yi = y[off + 1];
            sr += xr * yr - xi * yi;
            si += xi * yr + xr * yi;
        }
        acc[i] = sr;
        acc[i + 1] = si;
        i += 2;
    }
}

#[inline]
pub fn weighted_spectral_mul_conj_slice(
    w: &[f32],
    p: f32,
    x: &[f32],
    y: &[f32],
    prod: &mut [f32],
    n: usize,
) {
    #[cfg(feature = "rattle")]
    {
        let mode = crate::rattle_bridge::current_mode();
        if mode != crate::rattle_bridge::RattleMode::Rust
            && n >= 2
            && n % 2 == 0
            && n / 2 + 1 <= w.len()
            && n <= x.len()
            && n <= y.len()
            && n <= prod.len()
        {
            crate::rattle_bridge::weighted_spectral_mul_conj(mode, w, p, x, y, prod, n);
            return;
        }
    }
    let mut weight = p * w[0];
    prod[0] = weight * (x[0] * y[0]);
    let mut i = 1usize;
    let mut j = 1usize;
    while i < n - 1 {
        weight = p * w[j];
        prod[i] = weight * (x[i] * y[i] + x[i + 1] * y[i + 1]);
        prod[i + 1] = weight * (-x[i + 1] * y[i] + x[i] * y[i + 1]);
        i += 2;
        j += 1;
    }
    weight = p * w[j];
    prod[i] = weight * (x[i] * y[i]);
}

#[inline]
pub fn mdf_adjust_prop_slice(w: &[f32], n: usize, m: usize, p_cnt: usize, prop: &mut [f32]) {
    let mut max_sum = 1.0_f32;
    let mut prop_sum = 1.0_f32;
    for i in 0..m {
        let mut tmp = 1.0_f32;
        for p in 0..p_cnt {
            let base = p * n * m + i * n;
            for j in 0..n {
                let wv = w[base + j];
                tmp += wv * wv;
            }
        }
        prop[i] = (tmp as f64).sqrt() as f32;
        if prop[i] > max_sum {
            max_sum = prop[i];
        }
    }
    for v in &mut prop[..m] {
        *v += 0.1_f32 * max_sum;
        prop_sum += *v;
    }
    for v in &mut prop[..m] {
        *v = (0.99_f32 * *v) / prop_sum;
    }
}

#[derive(Clone, Debug)]
pub struct SpeexEchoState {
    pub frame_size: usize,
    pub window_size: usize,
    pub m: usize,
    pub cancel_count: i32,
    pub adapted: i32,
    pub saturated: i32,
    pub screwed_up: i32,
    pub sampling_rate: i32,
    spec_average: f32,
    beta0: f32,
    beta_max: f32,
    sum_adapt: f32,
    pub leak_estimate: f32,

    e: Vec<f32>,
    x: Vec<f32>,
    x_freq: Vec<f32>,
    input: Vec<f32>,
    y: Vec<f32>,
    last_y: Vec<f32>,
    y_freq: Vec<f32>,
    e_freq: Vec<f32>,
    w: Vec<f32>,
    foreground: Vec<f32>,
    davg1: f32,
    davg2: f32,
    dvar1: f32,
    dvar2: f32,
    power: Vec<f32>,
    power_1: Vec<f32>,
    wtmp: Vec<f32>,
    rf: Vec<f32>,
    yf: Vec<f32>,
    xf: Vec<f32>,
    eh: Vec<f32>,
    yh: Vec<f32>,
    pey: f32,
    pyy: f32,
    window: Vec<f32>,
    prop: Vec<f32>,
    fft: SpxFft,
    mem_x: f32,
    mem_d: f32,
    mem_e: f32,
    preemph: f32,
    notch_radius: f32,
    notch_mem: [f32; 2],
    play_buf: Vec<i16>,
    play_buf_pos: usize,
    play_buf_started: bool,
}

impl SpeexEchoState {
    pub fn new(frame_size: usize, filter_length: usize) -> Self {
        let window_size = 2 * frame_size;
        let m = (filter_length + frame_size - 1) / frame_size;
        let sampling_rate = 8000i32;
        let mut window = vec![0.0_f32; window_size];
        for (i, wv) in window.iter_mut().enumerate() {
            *wv = (0.5_f64 - 0.5_f64 * (2.0_f64 * M_PI * (i as f64) / (window_size as f64)).cos())
                as f32;
        }
        let mut prop = vec![0.0_f32; m];
        let decay = ((-(2.4_f32 / (m as f32))) as f64).exp() as f32;
        prop[0] = 0.7_f32;
        let mut sum = prop[0];
        for i in 1..m {
            prop[i] = prop[i - 1] * decay;
            sum += prop[i];
        }
        for i in (0..m).rev() {
            prop[i] = (0.8_f32 * prop[i]) / sum;
        }

        let notch_radius = if sampling_rate < 12000 {
            0.9_f32
        } else if sampling_rate < 24000 {
            0.982_f32
        } else {
            0.992_f32
        };

        Self {
            frame_size,
            window_size,
            m,
            cancel_count: 0,
            adapted: 0,
            saturated: 0,
            screwed_up: 0,
            sampling_rate,
            spec_average: (frame_size as f32) / (sampling_rate as f32),
            beta0: (2.0_f32 * (frame_size as f32)) / (sampling_rate as f32),
            beta_max: (0.5_f32 * (frame_size as f32)) / (sampling_rate as f32),
            sum_adapt: 0.0,
            leak_estimate: 0.0,
            e: vec![0.0; window_size],
            x: vec![0.0; window_size],
            x_freq: vec![0.0; (m + 1) * window_size],
            input: vec![0.0; frame_size],
            y: vec![0.0; window_size],
            last_y: vec![0.0; window_size],
            y_freq: vec![0.0; window_size],
            e_freq: vec![0.0; window_size],
            w: vec![0.0; m * window_size],
            foreground: vec![0.0; m * window_size],
            davg1: 0.0,
            davg2: 0.0,
            dvar1: 0.0,
            dvar2: 0.0,
            power: vec![0.0; frame_size + 1],
            power_1: vec![1.0; frame_size + 1],
            wtmp: vec![0.0; window_size],
            rf: vec![0.0; frame_size + 1],
            yf: vec![0.0; frame_size + 1],
            xf: vec![0.0; frame_size + 1],
            eh: vec![0.0; frame_size + 1],
            yh: vec![0.0; frame_size + 1],
            pey: 1.0,
            pyy: 1.0,
            window,
            prop,
            fft: SpxFft::new(window_size),
            mem_x: 0.0,
            mem_d: 0.0,
            mem_e: 0.0,
            preemph: 0.9_f32,
            notch_radius,
            notch_mem: [0.0; 2],
            play_buf: vec![0; (PLAYBACK_DELAY + 1) * frame_size],
            play_buf_pos: PLAYBACK_DELAY * frame_size,
            play_buf_started: false,
        }
    }

    pub fn set_sampling_rate(&mut self, sr: i32) {
        self.sampling_rate = sr;
        self.spec_average = (self.frame_size as f32) / (sr as f32);
        self.beta0 = (2.0_f32 * (self.frame_size as f32)) / (sr as f32);
        self.beta_max = (0.5_f32 * (self.frame_size as f32)) / (sr as f32);
        self.notch_radius = if sr < 12000 {
            0.9_f32
        } else if sr < 24000 {
            0.982_f32
        } else {
            0.992_f32
        };
    }

    pub fn reset(&mut self) {
        self.cancel_count = 0;
        self.screwed_up = 0;
        self.w.fill(0.0);
        self.foreground.fill(0.0);
        self.x_freq.fill(0.0);
        self.power.fill(0.0);
        self.power_1.fill(1.0);
        self.eh.fill(0.0);
        self.yh.fill(0.0);
        for v in &mut self.last_y[..self.frame_size] {
            *v = 0.0;
        }
        self.e_freq.fill(0.0);
        self.x.fill(0.0);
        self.notch_mem = [0.0; 2];
        self.mem_d = 0.0;
        self.mem_e = 0.0;
        self.mem_x = 0.0;
        self.saturated = 0;
        self.adapted = 0;
        self.sum_adapt = 0.0;
        self.pey = 1.0;
        self.pyy = 1.0;
        self.davg1 = 0.0;
        self.davg2 = 0.0;
        self.dvar1 = 0.0;
        self.dvar2 = 0.0;
        self.play_buf.fill(0);
        self.play_buf_pos = PLAYBACK_DELAY * self.frame_size;
        self.play_buf_started = false;
    }

    pub fn cancellation(&mut self, mic: &[i16], far_end: &[i16], out: &mut [i16]) {
        let n = self.window_size;
        let m = self.m;
        let fs = self.frame_size;
        debug_assert_eq!(mic.len(), fs);
        debug_assert_eq!(far_end.len(), fs);
        debug_assert_eq!(out.len(), fs);

        self.cancel_count += 1;
        let ss = (0.35_f64 / (m as f64)) as f32;
        let ss_1 = 1.0_f32 - ss;

        // 1. DC notch + pre-emphasis on mic input
        filter_dc_notch16_slice(
            mic,
            self.notch_radius,
            &mut self.input,
            &mut self.notch_mem,
            1,
        );
        for v in &mut self.input[..fs] {
            let tmp32 = *v - self.preemph * self.mem_d;
            self.mem_d = *v;
            *v = tmp32;
        }

        // 2. Shift far-end buffer + pre-emphasis
        for i in 0..fs {
            self.x[i] = self.x[i + fs];
            let tmp32 = (far_end[i] as f32) - self.preemph * self.mem_x;
            self.x[i + fs] = tmp32;
            self.mem_x = far_end[i] as f32;
        }

        // 3. Shift frequency-domain far-end history and FFT current x
        for j in (0..m).rev() {
            let src = j * n;
            let dst = (j + 1) * n;
            for i in 0..n {
                self.x_freq[dst + i] = self.x_freq[src + i];
            }
        }
        self.fft.fft(&self.x, &mut self.x_freq[..n]);

        let mut sxx = mdf_inner_prod_slice(&self.x[fs..], &self.x[fs..], fs);
        power_spectrum_accum_slice(&self.x_freq[..n], &mut self.xf, n);

        // 4. Foreground filter (TWO_PATH)
        spectral_mul_accum_slice(&self.x_freq, &self.foreground, &mut self.y_freq, n, m);
        self.fft.ifft(&self.y_freq, &mut self.e);
        for i in 0..fs {
            self.e[i] = self.input[i] - self.e[i + fs];
        }
        let sff = mdf_inner_prod_slice(&self.e[..fs], &self.e[..fs], fs);

        // 5. Proportional adaptation rate
        if self.adapted != 0 {
            mdf_adjust_prop_slice(&self.w, n, m, 1, &mut self.prop);
        }

        // 6. Weight gradient update (Bucket A fused loop without intermediate phi write/read)
        if self.saturated == 0 {
            #[cfg(feature = "rattle")]
            let handled = {
                let mode = crate::rattle_bridge::current_mode();
                if mode != crate::rattle_bridge::RattleMode::Rust
                    && n >= 2
                    && n % 2 == 0
                    && n / 2 + 1 <= self.power_1.len()
                    && m <= self.prop.len()
                    && (m + 1) * n <= self.x_freq.len()
                    && n <= self.e_freq.len()
                    && m * n <= self.w.len()
                {
                    crate::rattle_bridge::weighted_spectral_mul_conj_accum_all(
                        mode,
                        &self.power_1,
                        &self.prop,
                        &self.x_freq,
                        &self.e_freq,
                        &mut self.w,
                        n,
                        m,
                    );
                    true
                } else {
                    false
                }
            };
            #[cfg(not(feature = "rattle"))]
            let handled = false;
            if !handled {
                let e_freq = &self.e_freq[..n];
                let p1 = &self.power_1[..=n / 2];
                for j in (0..m).rev() {
                    let p = self.prop[j];
                    let xj = &self.x_freq[(j + 1) * n..(j + 2) * n];
                    let wj = &mut self.w[j * n..(j + 1) * n];
                    wj[0] += (p * p1[0]) * (xj[0] * e_freq[0]);
                    let mut i = 1usize;
                    let mut k = 1usize;
                    while i < n - 1 {
                        let wt = p * p1[k];
                        let xr = xj[i];
                        let xi = xj[i + 1];
                        let yr = e_freq[i];
                        let yi = e_freq[i + 1];
                        wj[i] += wt * (xr * yr + xi * yi);
                        wj[i + 1] += wt * (-xi * yr + xr * yi);
                        i += 2;
                        k += 1;
                    }
                    wj[n - 1] += (p * p1[k]) * (xj[n - 1] * e_freq[n - 1]);
                }
            }
        } else {
            self.saturated -= 1;
        }

        // 7. AUMDF constraint (prevent circular convolution)
        let m_minus_1 = (m - 1) as i32;
        for j in 0..m {
            if j == 0 || self.cancel_count % m_minus_1 == (j as i32) - 1 {
                let base = j * n;
                self.fft.ifft(&self.w[base..base + n], &mut self.wtmp);
                for v in &mut self.wtmp[fs..n] {
                    *v = 0.0;
                }
                self.fft.fft(&self.wtmp, &mut self.w[base..base + n]);
            }
        }

        // 8. Clear spectral accumulators
        for i in 0..=fs {
            self.rf[i] = 0.0;
            self.yf[i] = 0.0;
            self.xf[i] = 0.0;
        }

        // 9. Background filter (TWO_PATH)
        spectral_mul_accum_slice(&self.x_freq, &self.w, &mut self.y_freq, n, m);
        self.fft.ifft(&self.y_freq, &mut self.y);
        for i in 0..fs {
            self.e[i] = self.e[i + fs] - self.y[i + fs];
        }
        let dbf = 10.0_f32 + mdf_inner_prod_slice(&self.e[..fs], &self.e[..fs], fs);
        for i in 0..fs {
            self.e[i] = self.input[i] - self.y[i + fs];
        }
        let mut see = mdf_inner_prod_slice(&self.e[..fs], &self.e[..fs], fs);

        // 10. Two-path foreground update / background backtrack logic
        let diff = sff - see;
        self.davg1 = 0.6_f32 * self.davg1 + 0.4_f32 * diff;
        self.davg2 = 0.85_f32 * self.davg2 + 0.15_f32 * diff;
        self.dvar1 = VAR1_SMOOTH * self.dvar1 + (0.4_f32 * sff) * (0.4_f32 * dbf);
        self.dvar2 = VAR2_SMOOTH * self.dvar2 + (0.15_f32 * sff) * (0.15_f32 * dbf);

        let update_foreground = diff * diff.abs() > sff * dbf
            || self.davg1 * self.davg1.abs() > VAR1_UPDATE * self.dvar1
            || self.davg2 * self.davg2.abs() > VAR2_UPDATE * self.dvar2;

        if update_foreground {
            self.davg1 = 0.0;
            self.davg2 = 0.0;
            self.dvar1 = 0.0;
            self.dvar2 = 0.0;
            self.foreground[..n * m].copy_from_slice(&self.w[..n * m]);
            for i in 0..fs {
                self.e[i + fs] =
                    self.window[i + fs] * self.e[i + fs] + self.window[i] * self.y[i + fs];
            }
        } else {
            let reset_background = (-diff) * diff.abs() > VAR_BACKTRACK * (sff * dbf)
                || (-self.davg1) * self.davg1.abs() > VAR_BACKTRACK * self.dvar1
                || (-self.davg2) * self.davg2.abs() > VAR_BACKTRACK * self.dvar2;
            if reset_background {
                self.w[..n * m].copy_from_slice(&self.foreground[..n * m]);
                for i in 0..fs {
                    self.y[i + fs] = self.e[i + fs];
                }
                for i in 0..fs {
                    self.e[i] = self.input[i] - self.y[i + fs];
                }
                see = sff;
                self.davg1 = 0.0;
                self.davg2 = 0.0;
                self.dvar1 = 0.0;
                self.dvar2 = 0.0;
            }
        }

        // 11. Output error with de-emphasis
        for i in 0..fs {
            let tmp_out = (self.input[i] - self.e[i + fs]) + self.preemph * self.mem_e;
            if (mic[i] <= -32000 || mic[i] >= 32000) && self.saturated == 0 {
                self.saturated = 1;
            }
            out[i] = word2int(tmp_out);
            self.mem_e = tmp_out;
        }

        // 12. Prepare error for filter update
        for i in 0..fs {
            self.e[i + fs] = self.e[i];
            self.e[i] = 0.0;
        }

        let sey = mdf_inner_prod_slice(&self.e[fs..], &self.y[fs..], fs);
        let syy = mdf_inner_prod_slice(&self.y[fs..], &self.y[fs..], fs);
        let sdd = mdf_inner_prod_slice(&self.input, &self.input, fs);

        self.fft.fft(&self.e, &mut self.e_freq);
        for v in &mut self.y[..fs] {
            *v = 0.0;
        }
        self.fft.fft(&self.y, &mut self.y_freq);

        power_spectrum_accum_slice(&self.e_freq, &mut self.rf, n);
        power_spectrum_accum_slice(&self.y_freq, &mut self.yf, n);

        // 13. Sanity check
        let limit = (n as f64) * 1e9_f64;
        if !(syy >= 0.0 && sxx >= 0.0 && see >= 0.0)
            || !((sff as f64) < limit && (syy as f64) < limit && (sxx as f64) < limit)
        {
            self.screwed_up += 50;
            out.fill(0);
        } else if sff > sdd + (n as f32) * 10000.0_f32 {
            self.screwed_up += 1;
        } else {
            self.screwed_up = 0;
        }
        if self.screwed_up >= 50 {
            self.reset();
            return;
        }

        // 14. Noise floor & upstream duplicate Xf/Sxx accumulation
        see = see.max((n as f32) * 100.0_f32);
        sxx += mdf_inner_prod_slice(&self.x[fs..], &self.x[fs..], fs);
        power_spectrum_accum_slice(&self.x_freq[..n], &mut self.xf, n);

        // 15. Smooth far-end energy
        for j in 0..=fs {
            self.power[j] = ss_1 * self.power[j] + 1.0_f32 + ss * self.xf[j];
        }

        // 16. Filtered spectra & correlations
        let mut pey = 1.0_f32;
        let mut pyy = 1.0_f32;
        for j in (0..=fs).rev() {
            let eh = self.rf[j] - self.eh[j];
            let yh = self.yf[j] - self.yh[j];
            pey += eh * yh;
            pyy += yh * yh;
            self.eh[j] =
                (1.0_f32 - self.spec_average) * self.eh[j] + self.spec_average * self.rf[j];
            self.yh[j] =
                (1.0_f32 - self.spec_average) * self.yh[j] + self.spec_average * self.yf[j];
        }

        pyy = (pyy as f64).sqrt() as f32;
        pey /= pyy;

        let mut tmp32 = self.beta0 * syy;
        let beta_cap = self.beta_max * see;
        if tmp32 > beta_cap {
            tmp32 = beta_cap;
        }
        let alpha = tmp32 / see;
        let alpha_1 = 1.0_f32 - alpha;
        self.pey = alpha_1 * self.pey + alpha * pey;
        self.pyy = alpha_1 * self.pyy + alpha * pyy;
        if self.pyy < 1.0_f32 {
            self.pyy = 1.0_f32;
        }
        let min_pey = MIN_LEAK * self.pyy;
        if self.pey < min_pey {
            self.pey = min_pey;
        }
        if self.pey > self.pyy {
            self.pey = self.pyy;
        }
        self.leak_estimate = self.pey / self.pyy;
        if self.leak_estimate > 16383.0_f32 {
            self.leak_estimate = 32767.0_f32;
        }

        // 17. Residual to Error Ratio (RER)
        let mut rer = ((0.0001_f64 * (sxx as f64) + 3.0_f64 * ((self.leak_estimate * syy) as f64))
            / (see as f64)) as f32;
        let rer_bound = (sey * sey) / (1.0_f32 + see * syy);
        if rer < rer_bound {
            rer = rer_bound;
        }
        if (rer as f64) > 0.5_f64 {
            rer = 0.5_f32;
        }

        if self.adapted == 0
            && self.sum_adapt > (m as f32)
            && self.leak_estimate * syy > 0.03_f32 * syy
        {
            self.adapted = 1;
        }

        if self.adapted != 0 {
            for i in 0..=fs {
                let mut r = self.leak_estimate * self.yf[i];
                let e = self.rf[i] + 1.0_f32;
                if (r as f64) > 0.5_f64 * (e as f64) {
                    r = (0.5_f64 * (e as f64)) as f32;
                }
                r = (0.7_f64 * (r as f64) + 0.3_f64 * ((rer * e) as f64)) as f32;
                self.power_1[i] = r / (e * (self.power[i] + 10.0_f32));
            }
        } else {
            let mut adapt_rate = 0.0_f32;
            if sxx > (n as f32) * 1000.0_f32 {
                let mut t = 0.25_f32 * sxx;
                if (t as f64) > 0.25_f64 * (see as f64) {
                    t = (0.25_f64 * (see as f64)) as f32;
                }
                adapt_rate = t / see;
            }
            for i in 0..=fs {
                self.power_1[i] = adapt_rate / (self.power[i] + 10.0_f32);
            }
            self.sum_adapt += adapt_rate;
        }

        for i in 0..fs {
            self.last_y[i] = self.last_y[fs + i];
        }
        if self.adapted != 0 {
            for i in 0..fs {
                self.last_y[fs + i] = ((mic[i] as i32) - (out[i] as i32)) as f32;
            }
        }
    }

    pub fn get_residual(&mut self, residual_echo: &mut [f32]) {
        let n = self.window_size;
        for i in 0..n {
            self.y[i] = self.window[i] * self.last_y[i];
        }
        self.fft.fft(&self.y, &mut self.y_freq);
        power_spectrum_slice(&self.y_freq, residual_echo, n);
        let leak2 = if (self.leak_estimate as f64) > 0.5_f64 {
            1.0_f32
        } else {
            2.0_f32 * self.leak_estimate
        };
        for v in &mut residual_echo[..=self.frame_size] {
            *v = ((leak2 * *v) as i32) as f32;
        }
    }
}

// ============================================================================
// Preprocessor (`preprocess.c`)
// ============================================================================

const HYPERGEOM_TABLE: [f32; 21] = [
    0.82157, 1.02017, 1.20461, 1.37534, 1.53363, 1.68092, 1.81865, 1.94811, 2.07038, 2.18638,
    2.29688, 2.40255, 2.50391, 2.60144, 2.69551, 2.78647, 2.87458, 2.96015, 3.04333, 3.12431,
    3.20326,
];

#[inline]
pub fn hypergeom_gain(xx: f32) -> f32 {
    let x = xx;
    let integer = ((2.0_f32 * x) as f64).floor() as f32;
    let ind = integer as i32;
    if ind < 0 {
        return 1.0_f32;
    }
    if ind > 19 {
        return (1.0_f64 + 0.1296_f64 / (x as f64)) as f32;
    }
    let frac = 2.0_f32 * x - integer;
    let iu = ind as usize;
    let num = (1.0_f32 - frac) * HYPERGEOM_TABLE[iu] + frac * HYPERGEOM_TABLE[iu + 1];
    ((num as f64) / ((x + 0.0001_f32) as f64).sqrt()) as f32
}

#[inline]
pub fn qcurve(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + 0.15_f32 / x)
}

#[inline]
pub fn compute_gain_floor_slice(
    noise_suppress: i32,
    effective_echo_suppress: i32,
    noise: &[f32],
    echo: &[f32],
    gain_floor: &mut [f32],
) {
    let noise_floor = ((0.2302585_f32 * (noise_suppress as f32)) as f64).exp() as f32;
    let echo_floor = ((0.2302585_f32 * (effective_echo_suppress as f32)) as f64).exp() as f32;
    for i in 0..gain_floor.len() {
        let num = ((noise_floor * noise[i] + echo_floor * echo[i]) as f64).sqrt();
        let den = ((1.0_f32 + noise[i] + echo[i]) as f64).sqrt();
        gain_floor[i] = (num / den) as f32;
    }
}

fn conj_window(w: &mut [f32], len: usize) {
    for (i, wv) in w[..len].iter_mut().enumerate() {
        let mut x = (4.0_f32 * (i as f32)) / (len as f32);
        let mut inv = false;
        if x < 1.0_f32 {
        } else if x < 2.0_f32 {
            x = 2.0_f32 - x;
            inv = true;
        } else if x < 3.0_f32 {
            x -= 2.0_f32;
            inv = true;
        } else {
            x = 2.0_f32 - x + 2.0_f32;
        }
        x *= 1.271903_f32;
        let c = spx_cos_norm(x);
        let s = 0.5_f32 as f64 - 0.5_f32 as f64 * c;
        let mut tmp = (s * s) as f32;
        if inv {
            tmp = 1.0_f32 - tmp;
        }
        *wv = (tmp as f64).sqrt() as f32;
    }
}

#[derive(Clone, Debug)]
pub struct SpeexPreprocessState {
    pub frame_size: usize,
    pub ps_size: usize,
    pub sampling_rate: i32,
    pub nbands: usize,
    bank: FilterBank,

    pub denoise_enabled: bool,
    pub vad_enabled: bool,
    speech_prob_start: f32,
    speech_prob_continue: f32,
    noise_suppress: i32,
    echo_suppress: i32,
    echo_suppress_active: i32,
    pub speech_prob: f32,

    frame: Vec<f32>,
    ft: Vec<f32>,
    ps: Vec<f32>,
    gain2: Vec<f32>,
    gain_floor: Vec<f32>,
    window: Vec<f32>,
    noise: Vec<f32>,
    reverb_estimate: Vec<f32>,
    old_ps: Vec<f32>,
    gain: Vec<f32>,
    prior: Vec<f32>,
    post: Vec<f32>,
    s: Vec<f32>,
    smin: Vec<f32>,
    stmp: Vec<f32>,
    update_prob: Vec<i32>,
    zeta: Vec<f32>,
    echo_noise: Vec<f32>,
    residual_echo: Vec<f32>,
    inbuf: Vec<f32>,
    outbuf: Vec<f32>,

    pub agc_enabled: bool,
    agc_level: f32,
    loudness_accum: f32,
    loudness_weight: Vec<f32>,
    loudness: f32,
    agc_gain: f32,
    max_gain: f32,
    max_increase_step: f32,
    max_decrease_step: f32,
    prev_loudness: f32,
    init_max: f32,

    nb_adapt: i32,
    was_speech: bool,
    min_count: i32,
    fft: SpxFft,
}

impl SpeexPreprocessState {
    pub fn new(frame_size: usize, sampling_rate: i32) -> Self {
        let ps_size = frame_size;
        let n = ps_size;
        let n3 = 2 * n - frame_size;
        let n4 = frame_size - n3;
        let m = NB_BANDS;
        let nm = n + m;

        let mut window = vec![0.0_f32; 2 * n];
        conj_window(&mut window, 2 * n3);
        for v in &mut window[2 * n3..2 * n] {
            *v = 1.0;
        }
        if n4 > 0 {
            for i in (0..n3).rev() {
                window[i + n3 + n4] = window[i + n3];
                window[i + n3] = 1.0;
            }
        }

        let mut loudness_weight = vec![0.0_f32; n];
        for (i, lw) in loudness_weight.iter_mut().enumerate() {
            let ff = ((i as f32) as f64 * 0.5_f64 * (sampling_rate as f64) / (n as f64)) as f32;
            let ex = (-0.5_f32 as f64 * ((ff - 3800.0_f32) as f64) * ((ff - 3800.0_f32) as f64)
                / (9e5_f32 as f64))
                .exp();
            let mut v = (0.35_f32 as f64 - ((0.35_f32 * ff / 16000.0_f32) as f64)
                + 0.73_f32 as f64 * ex) as f32;
            if v < 0.01_f32 {
                v = 0.01_f32;
            }
            *lw = v * v;
        }

        let max_increase_step = ((0.11513_f32 as f64) * 12.0_f64 * (frame_size as f64)
            / (sampling_rate as f64))
            .exp() as f32;
        let max_decrease_step = (-(0.11513_f32 as f64) * 40.0_f64 * (frame_size as f64)
            / (sampling_rate as f64))
            .exp() as f32;

        Self {
            frame_size,
            ps_size,
            sampling_rate,
            nbands: m,
            bank: FilterBank::new(m, sampling_rate, n),
            denoise_enabled: true,
            vad_enabled: false,
            speech_prob_start: SPEECH_PROB_START_DEFAULT,
            speech_prob_continue: SPEECH_PROB_CONTINUE_DEFAULT,
            noise_suppress: NOISE_SUPPRESS_DEFAULT,
            echo_suppress: ECHO_SUPPRESS_DEFAULT,
            echo_suppress_active: ECHO_SUPPRESS_ACTIVE_DEFAULT,
            speech_prob: 0.0,
            frame: vec![0.0; 2 * n],
            ft: vec![0.0; 2 * n],
            ps: vec![0.0; nm],
            gain2: vec![0.0; nm],
            gain_floor: vec![0.0; nm],
            window,
            noise: vec![1.0; nm],
            reverb_estimate: vec![0.0; nm],
            old_ps: vec![1.0; nm],
            gain: vec![1.0; nm],
            prior: vec![1.0; nm],
            post: vec![1.0; nm],
            s: vec![0.0; n],
            smin: vec![0.0; n],
            stmp: vec![0.0; n],
            update_prob: vec![1; n],
            zeta: vec![0.0; nm],
            echo_noise: vec![0.0; nm],
            residual_echo: vec![0.0; nm],
            inbuf: vec![0.0; n3],
            outbuf: vec![0.0; n3],
            agc_enabled: false,
            agc_level: 8000.0,
            loudness_accum: 0.0,
            loudness_weight,
            loudness: 1e-15,
            agc_gain: 1.0,
            max_gain: 30.0,
            max_increase_step,
            max_decrease_step,
            prev_loudness: 1.0,
            init_max: 1.0,
            nb_adapt: 0,
            was_speech: false,
            min_count: 0,
            fft: SpxFft::new(2 * n),
        }
    }

    pub fn reset(&mut self) {
        self.speech_prob = 0.0;
        self.frame.fill(0.0);
        self.ft.fill(0.0);
        self.ps.fill(0.0);
        self.gain2.fill(0.0);
        self.gain_floor.fill(0.0);
        self.noise.fill(1.0);
        self.reverb_estimate.fill(0.0);
        self.old_ps.fill(1.0);
        self.gain.fill(1.0);
        self.prior.fill(1.0);
        self.post.fill(1.0);
        self.s.fill(0.0);
        self.smin.fill(0.0);
        self.stmp.fill(0.0);
        self.update_prob.fill(1);
        self.zeta.fill(0.0);
        self.echo_noise.fill(0.0);
        self.residual_echo.fill(0.0);
        self.inbuf.fill(0.0);
        self.outbuf.fill(0.0);
        self.loudness_accum = 0.0;
        self.loudness = 1e-15;
        self.agc_gain = 1.0;
        self.prev_loudness = 1.0;
        self.init_max = 1.0;
        self.nb_adapt = 0;
        self.was_speech = false;
        self.min_count = 0;
    }

    fn analysis(&mut self, x: &[i16]) {
        let n = self.ps_size;
        let fs = self.frame_size;
        let n3 = 2 * n - fs;
        let n4 = fs - n3;

        for i in 0..n3 {
            self.frame[i] = self.inbuf[i];
        }
        for i in 0..fs {
            self.frame[n3 + i] = x[i] as f32;
        }
        for i in 0..n3 {
            self.inbuf[i] = x[n4 + i] as f32;
        }
        for i in 0..(2 * n) {
            self.frame[i] *= self.window[i];
        }
        self.fft.fft(&self.frame, &mut self.ft);

        self.ps[0] = self.ft[0] * self.ft[0];
        for i in 1..n {
            self.ps[i] = self.ft[2 * i - 1] * self.ft[2 * i - 1] + self.ft[2 * i] * self.ft[2 * i];
        }
        let (ps_low, ps_high) = self.ps.split_at_mut(n);
        self.bank.compute_bank32(ps_low, ps_high);
    }

    fn update_noise_prob(&mut self) {
        let n = self.ps_size;
        for i in 1..(n - 1) {
            self.s[i] = 0.8_f32 * self.s[i]
                + 0.05_f32 * self.ps[i - 1]
                + 0.1_f32 * self.ps[i]
                + 0.05_f32 * self.ps[i + 1];
        }
        self.s[0] = 0.8_f32 * self.s[0] + 0.2_f32 * self.ps[0];
        self.s[n - 1] = 0.8_f32 * self.s[n - 1] + 0.2_f32 * self.ps[n - 1];

        if self.nb_adapt == 1 {
            for i in 0..n {
                self.smin[i] = 0.0;
                self.stmp[i] = 0.0;
            }
        }
        let min_range = if self.nb_adapt < 100 {
            15
        } else if self.nb_adapt < 1000 {
            50
        } else if self.nb_adapt < 10000 {
            150
        } else {
            300
        };
        if self.min_count > min_range {
            self.min_count = 0;
            for i in 0..n {
                self.smin[i] = self.stmp[i].min(self.s[i]);
                self.stmp[i] = self.s[i];
            }
        } else {
            for i in 0..n {
                self.smin[i] = self.smin[i].min(self.s[i]);
                self.stmp[i] = self.stmp[i].min(self.s[i]);
            }
        }
        for i in 0..n {
            self.update_prob[i] = if 0.4_f32 * self.s[i] > self.smin[i] {
                1
            } else {
                0
            };
        }
    }

    fn compute_agc(&mut self, pframe: f32) {
        let n = self.ps_size;
        let mut loudness = 1.0_f32;
        for i in 2..n {
            loudness += 2.0_f32 * (n as f32) * self.ps[i] * self.loudness_weight[i];
        }
        loudness = (loudness as f64).sqrt() as f32;
        if pframe > 0.3_f32 {
            let rate = (0.03_f64 * (pframe as f64) * (pframe as f64)) as f32;
            self.loudness = ((1.0_f32 - rate) as f64 * self.loudness as f64
                + (rate as f64) * ((0.001_f32 * loudness) as f64).powf(5.0_f64))
                as f32;
            self.loudness_accum = (1.0_f32 - rate) * self.loudness_accum + rate;
            if self.init_max < self.max_gain && self.nb_adapt > 20 {
                self.init_max *= 1.0_f32 + 0.1_f32 * pframe * pframe;
            }
        }
        let target_gain = ((0.001_f32 * self.agc_level) as f64
            * (self.loudness as f64 / (1e-4_f64 + self.loudness_accum as f64)).powf(-0.2_f64))
            as f32;
        if (pframe > 0.5_f32 && self.nb_adapt > 20) || target_gain < self.agc_gain {
            let mut tg = target_gain;
            if tg > self.max_increase_step * self.agc_gain {
                tg = self.max_increase_step * self.agc_gain;
            }
            if tg < self.max_decrease_step * self.agc_gain
                && loudness < 10.0_f32 * self.prev_loudness
            {
                tg = self.max_decrease_step * self.agc_gain;
            }
            if tg > self.max_gain {
                tg = self.max_gain;
            }
            if tg > self.init_max {
                tg = self.init_max;
            }
            self.agc_gain = tg;
        }
        for v in &mut self.ft[..2 * n] {
            *v *= self.agc_gain;
        }
        self.prev_loudness = loudness;
    }

    pub fn run(&mut self, x: &mut [i16], echo_state: Option<&mut SpeexEchoState>) -> i32 {
        let m = self.nbands;
        let n = self.ps_size;
        let nm = n + m;
        let fs = self.frame_size;
        let n3 = 2 * n - fs;
        let n4 = fs - n3;
        debug_assert_eq!(x.len(), fs);

        self.nb_adapt += 1;
        if self.nb_adapt > 20000 {
            self.nb_adapt = 20000;
        }
        self.min_count += 1;

        let beta = (0.03_f64).max((1.0_f32 / (self.nb_adapt as f32)) as f64) as f32;
        let beta_1 = 1.0_f32 - beta;

        if let Some(es) = echo_state {
            es.get_residual(&mut self.residual_echo);
            if !(self.residual_echo[0] >= 0.0 && self.residual_echo[0] < (n as f32) * 1e9_f32) {
                for v in &mut self.residual_echo[..n] {
                    *v = 0.0;
                }
            }
            for i in 0..n {
                self.echo_noise[i] = (0.6_f32 * self.echo_noise[i]).max(self.residual_echo[i]);
            }
            let (en_low, en_high) = self.echo_noise.split_at_mut(n);
            self.bank.compute_bank32(en_low, en_high);
        } else {
            self.echo_noise[..nm].fill(0.0);
        }

        self.analysis(x);
        self.update_noise_prob();

        for i in 0..n {
            if self.update_prob[i] == 0 || self.ps[i] < self.noise[i] {
                self.noise[i] = (0.0_f32).max(beta_1 * self.noise[i] + beta * self.ps[i]);
            }
        }
        {
            let (ns_low, ns_high) = self.noise.split_at_mut(n);
            self.bank.compute_bank32(ns_low, ns_high);
        }

        if self.nb_adapt == 1 {
            self.old_ps[..nm].copy_from_slice(&self.ps[..nm]);
        }

        for i in 0..nm {
            let tot_noise =
                ((1.0_f32 + self.noise[i]) + self.echo_noise[i]) + self.reverb_estimate[i];
            let mut post_i = (self.ps[i] / tot_noise) - 1.0_f32;
            if post_i > 100.0_f32 {
                post_i = 100.0_f32;
            }
            self.post[i] = post_i;
            let gr = self.old_ps[i] / (self.old_ps[i] + tot_noise);
            let gamma = 0.1_f32 + 0.89_f32 * (gr * gr);
            let mut prior_i =
                gamma * post_i.max(0.0_f32) + (1.0_f32 - gamma) * (self.old_ps[i] / tot_noise);
            if prior_i > 100.0_f32 {
                prior_i = 100.0_f32;
            }
            self.prior[i] = prior_i;
        }

        self.zeta[0] = 0.7_f32 * self.zeta[0] + 0.3_f32 * self.prior[0];
        for i in 1..(n - 1) {
            self.zeta[i] = 0.7_f32 * self.zeta[i]
                + 0.15_f32 * self.prior[i]
                + 0.075_f32 * self.prior[i - 1]
                + 0.075_f32 * self.prior[i + 1];
        }
        for i in (n - 1)..nm {
            self.zeta[i] = 0.7_f32 * self.zeta[i] + 0.3_f32 * self.prior[i];
        }

        let mut zframe = 0.0_f32;
        for i in n..nm {
            zframe += self.zeta[i];
        }
        let pframe = 0.1_f32 + 0.899_f32 * qcurve(zframe / (m as f32));
        let effective_echo_suppress = ((1.0_f32 - pframe) * (self.echo_suppress as f32)
            + pframe * (self.echo_suppress_active as f32))
            as i32;

        compute_gain_floor_slice(
            self.noise_suppress,
            effective_echo_suppress,
            &self.noise[n..nm],
            &self.echo_noise[n..nm],
            &mut self.gain_floor[n..nm],
        );

        for i in n..nm {
            let prior_ratio = self.prior[i] / (self.prior[i] + 1.0_f32);
            let theta = prior_ratio * (1.0_f32 + self.post[i]);
            let mm = hypergeom_gain(theta);
            self.gain[i] = (1.0_f32).min(prior_ratio * mm);
            self.old_ps[i] =
                0.2_f32 * self.old_ps[i] + (0.8_f32 * (self.gain[i] * self.gain[i])) * self.ps[i];
            let p1 = 0.199_f32 + 0.8_f32 * qcurve(self.zeta[i]);
            let q = 1.0_f32 - pframe * p1;
            let coeff = (q / (1.0_f32 - q)) * (1.0_f32 + self.prior[i]);
            self.gain2[i] =
                (1.0_f64 / (1.0_f32 as f64 + (coeff as f64) * (-(theta as f64)).exp())) as f32;
        }

        {
            let (g2_low, g2_high) = self.gain2.split_at_mut(n);
            self.bank.compute_psd16(g2_high, g2_low);
        }
        {
            let (g_low, g_high) = self.gain.split_at_mut(n);
            self.bank.compute_psd16(g_high, g_low);
        }
        {
            let (gf_low, gf_high) = self.gain_floor.split_at_mut(n);
            self.bank.compute_psd16(gf_high, gf_low);
        }

        {
            #[cfg(feature = "rattle")]
            let handled = {
                let mode = crate::rattle_bridge::current_mode();
                if mode != crate::rattle_bridge::RattleMode::Rust {
                    crate::rattle_bridge::preprocess_gain_pass(
                        mode,
                        &self.prior,
                        &self.post,
                        &self.ps,
                        &self.gain_floor,
                        &mut self.gain,
                        &mut self.old_ps,
                        &mut self.gain2,
                        n,
                    );
                    true
                } else {
                    false
                }
            };
            #[cfg(not(feature = "rattle"))]
            let handled = false;
            if !handled {
                for i in 0..n {
                    let prior_ratio = self.prior[i] / (self.prior[i] + 1.0_f32);
                    let theta = prior_ratio * (1.0_f32 + self.post[i]);
                    let mm = hypergeom_gain(theta);
                    let mut g = (1.0_f32).min(prior_ratio * mm);
                    let p = self.gain2[i];
                    if 0.333_f32 * g > self.gain[i] {
                        g = 3.0_f32 * self.gain[i];
                    }
                    self.gain[i] = g;
                    self.old_ps[i] =
                        0.2_f32 * self.old_ps[i] + (0.8_f32 * (g * g)) * self.ps[i];
                    if self.gain[i] < self.gain_floor[i] {
                        self.gain[i] = self.gain_floor[i];
                    }
                    let tmp = ((p as f64) * (self.gain[i] as f64).sqrt()
                        + ((1.0_f32 - p) as f64) * (self.gain_floor[i] as f64).sqrt())
                        as f32;
                    self.gain2[i] = tmp * tmp;
                }
            }
        }

        if !self.denoise_enabled {
            self.gain2[..nm].fill(1.0);
        }

        for i in 1..n {
            self.ft[2 * i - 1] *= self.gain2[i];
            self.ft[2 * i] *= self.gain2[i];
        }
        self.ft[0] *= self.gain2[0];
        self.ft[2 * n - 1] *= self.gain2[n - 1];

        if self.agc_enabled {
            self.compute_agc(pframe);
        }

        self.fft.ifft(&self.ft, &mut self.frame);

        if self.agc_enabled {
            let mut max_sample = 0.0_f32;
            for &v in &self.frame[..2 * n] {
                let av = v.abs();
                if av > max_sample {
                    max_sample = av;
                }
            }
            if max_sample > 28000.0_f32 {
                let damp = 28000.0_f32 / max_sample;
                for v in &mut self.frame[..2 * n] {
                    *v *= damp;
                }
            }
        }

        for i in 0..(2 * n) {
            self.frame[i] *= self.window[i];
        }

        for i in 0..n3 {
            x[i] = word2int(self.outbuf[i] + self.frame[i]);
        }
        for i in 0..n4 {
            x[n3 + i] = self.frame[n3 + i] as i16;
        }
        for i in 0..n3 {
            self.outbuf[i] = self.frame[fs + i];
        }

        self.speech_prob = pframe;
        if self.vad_enabled {
            if self.speech_prob > self.speech_prob_start
                || (self.was_speech && self.speech_prob > self.speech_prob_continue)
            {
                self.was_speech = true;
                1
            } else {
                self.was_speech = false;
                0
            }
        } else {
            1
        }
    }
}
