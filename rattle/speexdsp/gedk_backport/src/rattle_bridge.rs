//! Optional FFI bridge to the proved Rattle `speexdsp` kernels.
//!
//! Runtime selection via `SPEEXDSP_RATTLE`:
//! - `rust` (default): pure-Rust Bucket A backport
//! - `base`: proved scalar Rattle kernels (`speexdsp_base`)
//! - `opt` | `all`: proved AVX2 SIMD Rattle kernels (`speexdsp_opt`)

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleMode {
    Rust,
    Base,
    Opt,
}

#[inline]
pub fn current_mode() -> RattleMode {
    static MODE: OnceLock<RattleMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("SPEEXDSP_RATTLE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("base") => RattleMode::Base,
            Some("opt") | Some("all") => RattleMode::Opt,
            _ => RattleMode::Rust,
        }
    })
}

unsafe extern "C" {
    fn speexdsp_rattle_resamp_direct_single_base(
        filt_len: usize,
        sinc_ptr: *const f32,
        sinc_len: usize,
        mem_ptr: *const f32,
        mem_len: usize,
        in_len: usize,
        out_ptr: *mut f32,
        out_slice_len: usize,
        out_stride: usize,
        out_len: usize,
        int_advance: usize,
        frac_advance: u32,
        den_rate: u32,
        state_ptr: *mut u32,
        state_len: usize,
    ) -> usize;

    fn speexdsp_rattle_resamp_direct_single_opt(
        filt_len: usize,
        sinc_ptr: *const f32,
        sinc_len: usize,
        mem_ptr: *const f32,
        mem_len: usize,
        in_len: usize,
        out_ptr: *mut f32,
        out_slice_len: usize,
        out_stride: usize,
        out_len: usize,
        int_advance: usize,
        frac_advance: u32,
        den_rate: u32,
        state_ptr: *mut u32,
        state_len: usize,
    ) -> usize;

    fn speexdsp_rattle_resamp_direct_double_base(
        filt_len: usize,
        sinc_ptr: *const f32,
        sinc_len: usize,
        mem_ptr: *const f32,
        mem_len: usize,
        in_len: usize,
        out_ptr: *mut f32,
        out_slice_len: usize,
        out_stride: usize,
        out_len: usize,
        int_advance: usize,
        frac_advance: u32,
        den_rate: u32,
        state_ptr: *mut u32,
        state_len: usize,
    ) -> usize;

    fn speexdsp_rattle_resamp_direct_double_opt(
        filt_len: usize,
        sinc_ptr: *const f32,
        sinc_len: usize,
        mem_ptr: *const f32,
        mem_len: usize,
        in_len: usize,
        out_ptr: *mut f32,
        out_slice_len: usize,
        out_stride: usize,
        out_len: usize,
        int_advance: usize,
        frac_advance: u32,
        den_rate: u32,
        state_ptr: *mut u32,
        state_len: usize,
    ) -> usize;

    fn speexdsp_rattle_resamp_interp_single_base(
        filt_len: usize,
        oversample: usize,
        sinc_ptr: *const f32,
        sinc_len: usize,
        mem_ptr: *const f32,
        mem_len: usize,
        in_len: usize,
        out_ptr: *mut f32,
        out_slice_len: usize,
        out_stride: usize,
        out_len: usize,
        int_advance: usize,
        frac_advance: u32,
        den_rate: u32,
        state_ptr: *mut u32,
        state_len: usize,
    ) -> usize;

    fn speexdsp_rattle_resamp_interp_single_opt(
        filt_len: usize,
        oversample: usize,
        sinc_ptr: *const f32,
        sinc_len: usize,
        mem_ptr: *const f32,
        mem_len: usize,
        in_len: usize,
        out_ptr: *mut f32,
        out_slice_len: usize,
        out_stride: usize,
        out_len: usize,
        int_advance: usize,
        frac_advance: u32,
        den_rate: u32,
        state_ptr: *mut u32,
        state_len: usize,
    ) -> usize;

    fn speexdsp_rattle_resamp_interp_double_base(
        filt_len: usize,
        oversample: usize,
        sinc_ptr: *const f32,
        sinc_len: usize,
        mem_ptr: *const f32,
        mem_len: usize,
        in_len: usize,
        out_ptr: *mut f32,
        out_slice_len: usize,
        out_stride: usize,
        out_len: usize,
        int_advance: usize,
        frac_advance: u32,
        den_rate: u32,
        state_ptr: *mut u32,
        state_len: usize,
    ) -> usize;

    fn speexdsp_rattle_resamp_interp_double_opt(
        filt_len: usize,
        oversample: usize,
        sinc_ptr: *const f32,
        sinc_len: usize,
        mem_ptr: *const f32,
        mem_len: usize,
        in_len: usize,
        out_ptr: *mut f32,
        out_slice_len: usize,
        out_stride: usize,
        out_len: usize,
        int_advance: usize,
        frac_advance: u32,
        den_rate: u32,
        state_ptr: *mut u32,
        state_len: usize,
    ) -> usize;

    fn speexdsp_rattle_spectral_mul_accum_base(
        x_ptr: *const f32,
        x_len: usize,
        y_ptr: *const f32,
        y_len: usize,
        acc_ptr: *mut f32,
        acc_len: usize,
        n: usize,
        m: usize,
    );

    fn speexdsp_rattle_spectral_mul_accum_opt(
        x_ptr: *const f32,
        x_len: usize,
        y_ptr: *const f32,
        y_len: usize,
        acc_ptr: *mut f32,
        acc_len: usize,
        n: usize,
        m: usize,
    );

    fn speexdsp_rattle_weighted_spectral_mul_conj_base(
        w_ptr: *const f32,
        w_len: usize,
        p: f32,
        x_ptr: *const f32,
        x_len: usize,
        y_ptr: *const f32,
        y_len: usize,
        prod_ptr: *mut f32,
        prod_len: usize,
        n: usize,
    );

    fn speexdsp_rattle_weighted_spectral_mul_conj_opt(
        w_ptr: *const f32,
        w_len: usize,
        p: f32,
        x_ptr: *const f32,
        x_len: usize,
        y_ptr: *const f32,
        y_len: usize,
        prod_ptr: *mut f32,
        prod_len: usize,
        n: usize,
    );

    fn speexdsp_rattle_weighted_spectral_mul_conj_accum_all_base(
        power_1_ptr: *const f32,
        power_1_len: usize,
        prop_ptr: *const f32,
        prop_len: usize,
        x_freq_ptr: *const f32,
        x_freq_len: usize,
        e_freq_ptr: *const f32,
        e_freq_len: usize,
        w_ptr: *mut f32,
        w_len: usize,
        n: usize,
        m: usize,
    );

    fn speexdsp_rattle_weighted_spectral_mul_conj_accum_all_opt(
        power_1_ptr: *const f32,
        power_1_len: usize,
        prop_ptr: *const f32,
        prop_len: usize,
        x_freq_ptr: *const f32,
        x_freq_len: usize,
        e_freq_ptr: *const f32,
        e_freq_len: usize,
        w_ptr: *mut f32,
        w_len: usize,
        n: usize,
        m: usize,
    );

    fn speexdsp_rattle_power_spectrum_base(
        x_ptr: *const f32,
        x_len: usize,
        ps_ptr: *mut f32,
        ps_len: usize,
        n: usize,
    );

    fn speexdsp_rattle_power_spectrum_opt(
        x_ptr: *const f32,
        x_len: usize,
        ps_ptr: *mut f32,
        ps_len: usize,
        n: usize,
    );

    fn speexdsp_rattle_power_spectrum_accum_base(
        x_ptr: *const f32,
        x_len: usize,
        ps_ptr: *mut f32,
        ps_len: usize,
        n: usize,
    );

    fn speexdsp_rattle_power_spectrum_accum_opt(
        x_ptr: *const f32,
        x_len: usize,
        ps_ptr: *mut f32,
        ps_len: usize,
        n: usize,
    );

    fn speexdsp_rattle_mdf_inner_prod_base(
        x_ptr: *const f32,
        x_len: usize,
        y_ptr: *const f32,
        y_len: usize,
        len: usize,
    ) -> f32;

    fn speexdsp_rattle_mdf_inner_prod_opt(
        x_ptr: *const f32,
        x_len: usize,
        y_ptr: *const f32,
        y_len: usize,
        len: usize,
    ) -> f32;

    fn speexdsp_rattle_filter_dc_notch16_base(
        input_ptr: *const i16,
        input_len: usize,
        radius: f32,
        out_ptr: *mut f32,
        out_len: usize,
        mem_ptr: *mut f32,
        mem_len: usize,
        stride: usize,
        len: usize,
    );

    fn speexdsp_rattle_filter_dc_notch16_opt(
        input_ptr: *const i16,
        input_len: usize,
        radius: f32,
        out_ptr: *mut f32,
        out_len: usize,
        mem_ptr: *mut f32,
        mem_len: usize,
        stride: usize,
        len: usize,
    );

    fn speexdsp_rattle_fftr_n320_forward_base(
        timedata_ptr: *const f32,
        timedata_len: usize,
        freqdata_ptr: *mut f32,
        freqdata_len: usize,
        perm_ptr: *const usize,
        perm_len: usize,
        tw_re_ptr: *const f32,
        tw_re_len: usize,
        tw_im_ptr: *const f32,
        tw_im_len: usize,
        stw_re_ptr: *const f32,
        stw_re_len: usize,
        stw_im_ptr: *const f32,
        stw_im_len: usize,
        tmp_re_ptr: *mut f32,
        tmp_re_len: usize,
        tmp_im_ptr: *mut f32,
        tmp_im_len: usize,
        scale: f32,
    );

    fn speexdsp_rattle_fftr_n320_forward_opt(
        timedata_ptr: *const f32,
        timedata_len: usize,
        freqdata_ptr: *mut f32,
        freqdata_len: usize,
        perm_ptr: *const usize,
        perm_len: usize,
        tw_re_ptr: *const f32,
        tw_re_len: usize,
        tw_im_ptr: *const f32,
        tw_im_len: usize,
        stw_re_ptr: *const f32,
        stw_re_len: usize,
        stw_im_ptr: *const f32,
        stw_im_len: usize,
        tmp_re_ptr: *mut f32,
        tmp_re_len: usize,
        tmp_im_ptr: *mut f32,
        tmp_im_len: usize,
        scale: f32,
    );

    fn speexdsp_rattle_fftr_n320_inverse_base(
        freqdata_ptr: *const f32,
        freqdata_len: usize,
        timedata_ptr: *mut f32,
        timedata_len: usize,
        perm_ptr: *const usize,
        perm_len: usize,
        tw_re_ptr: *const f32,
        tw_re_len: usize,
        tw_im_ptr: *const f32,
        tw_im_len: usize,
        stw_re_ptr: *const f32,
        stw_re_len: usize,
        stw_im_ptr: *const f32,
        stw_im_len: usize,
        tmp_re_ptr: *mut f32,
        tmp_re_len: usize,
        tmp_im_ptr: *mut f32,
        tmp_im_len: usize,
        scr_re_ptr: *mut f32,
        scr_re_len: usize,
        scr_im_ptr: *mut f32,
        scr_im_len: usize,
    );

    fn speexdsp_rattle_fftr_n320_inverse_opt(
        freqdata_ptr: *const f32,
        freqdata_len: usize,
        timedata_ptr: *mut f32,
        timedata_len: usize,
        perm_ptr: *const usize,
        perm_len: usize,
        tw_re_ptr: *const f32,
        tw_re_len: usize,
        tw_im_ptr: *const f32,
        tw_im_len: usize,
        stw_re_ptr: *const f32,
        stw_re_len: usize,
        stw_im_ptr: *const f32,
        stw_im_len: usize,
        tmp_re_ptr: *mut f32,
        tmp_re_len: usize,
        tmp_im_ptr: *mut f32,
        tmp_im_len: usize,
        scr_re_ptr: *mut f32,
        scr_re_len: usize,
        scr_im_ptr: *mut f32,
        scr_im_len: usize,
    );

    fn speexdsp_rattle_preprocess_gain_pass_base(
        prior_ptr: *const f32,
        prior_len: usize,
        post_ptr: *const f32,
        post_len: usize,
        ps_ptr: *const f32,
        ps_len: usize,
        gf_ptr: *const f32,
        gf_len: usize,
        gain_ptr: *mut f32,
        gain_len: usize,
        old_ps_ptr: *mut f32,
        old_ps_len: usize,
        gain2_ptr: *mut f32,
        gain2_len: usize,
        n: usize,
    );

    fn speexdsp_rattle_preprocess_gain_pass_opt(
        prior_ptr: *const f32,
        prior_len: usize,
        post_ptr: *const f32,
        post_len: usize,
        ps_ptr: *const f32,
        ps_len: usize,
        gf_ptr: *const f32,
        gf_len: usize,
        gain_ptr: *mut f32,
        gain_len: usize,
        old_ps_ptr: *mut f32,
        old_ps_len: usize,
        gain2_ptr: *mut f32,
        gain2_len: usize,
        n: usize,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn resamp_direct_single(
    mode: RattleMode,
    filt_len: usize,
    sinc_table: &[f32],
    mem: &[f32],
    in_len: usize,
    out: &mut [f32],
    out_stride: usize,
    out_len: usize,
    int_advance: usize,
    frac_advance: u32,
    den_rate: u32,
    state: &mut [u32; 2],
) -> usize {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_resamp_direct_single_base(
                filt_len,
                sinc_table.as_ptr(),
                sinc_table.len(),
                mem.as_ptr(),
                mem.len(),
                in_len,
                out.as_mut_ptr(),
                out.len(),
                out_stride,
                out_len,
                int_advance,
                frac_advance,
                den_rate,
                state.as_mut_ptr(),
                2,
            ),
            RattleMode::Opt => speexdsp_rattle_resamp_direct_single_opt(
                filt_len,
                sinc_table.as_ptr(),
                sinc_table.len(),
                mem.as_ptr(),
                mem.len(),
                in_len,
                out.as_mut_ptr(),
                out.len(),
                out_stride,
                out_len,
                int_advance,
                frac_advance,
                den_rate,
                state.as_mut_ptr(),
                2,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn resamp_direct_double(
    mode: RattleMode,
    filt_len: usize,
    sinc_table: &[f32],
    mem: &[f32],
    in_len: usize,
    out: &mut [f32],
    out_stride: usize,
    out_len: usize,
    int_advance: usize,
    frac_advance: u32,
    den_rate: u32,
    state: &mut [u32; 2],
) -> usize {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_resamp_direct_double_base(
                filt_len,
                sinc_table.as_ptr(),
                sinc_table.len(),
                mem.as_ptr(),
                mem.len(),
                in_len,
                out.as_mut_ptr(),
                out.len(),
                out_stride,
                out_len,
                int_advance,
                frac_advance,
                den_rate,
                state.as_mut_ptr(),
                2,
            ),
            RattleMode::Opt => speexdsp_rattle_resamp_direct_double_opt(
                filt_len,
                sinc_table.as_ptr(),
                sinc_table.len(),
                mem.as_ptr(),
                mem.len(),
                in_len,
                out.as_mut_ptr(),
                out.len(),
                out_stride,
                out_len,
                int_advance,
                frac_advance,
                den_rate,
                state.as_mut_ptr(),
                2,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn resamp_interp_single(
    mode: RattleMode,
    filt_len: usize,
    oversample: usize,
    sinc_table: &[f32],
    mem: &[f32],
    in_len: usize,
    out: &mut [f32],
    out_stride: usize,
    out_len: usize,
    int_advance: usize,
    frac_advance: u32,
    den_rate: u32,
    state: &mut [u32; 2],
) -> usize {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_resamp_interp_single_base(
                filt_len,
                oversample,
                sinc_table.as_ptr(),
                sinc_table.len(),
                mem.as_ptr(),
                mem.len(),
                in_len,
                out.as_mut_ptr(),
                out.len(),
                out_stride,
                out_len,
                int_advance,
                frac_advance,
                den_rate,
                state.as_mut_ptr(),
                2,
            ),
            RattleMode::Opt => speexdsp_rattle_resamp_interp_single_opt(
                filt_len,
                oversample,
                sinc_table.as_ptr(),
                sinc_table.len(),
                mem.as_ptr(),
                mem.len(),
                in_len,
                out.as_mut_ptr(),
                out.len(),
                out_stride,
                out_len,
                int_advance,
                frac_advance,
                den_rate,
                state.as_mut_ptr(),
                2,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn resamp_interp_double(
    mode: RattleMode,
    filt_len: usize,
    oversample: usize,
    sinc_table: &[f32],
    mem: &[f32],
    in_len: usize,
    out: &mut [f32],
    out_stride: usize,
    out_len: usize,
    int_advance: usize,
    frac_advance: u32,
    den_rate: u32,
    state: &mut [u32; 2],
) -> usize {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_resamp_interp_double_base(
                filt_len,
                oversample,
                sinc_table.as_ptr(),
                sinc_table.len(),
                mem.as_ptr(),
                mem.len(),
                in_len,
                out.as_mut_ptr(),
                out.len(),
                out_stride,
                out_len,
                int_advance,
                frac_advance,
                den_rate,
                state.as_mut_ptr(),
                2,
            ),
            RattleMode::Opt => speexdsp_rattle_resamp_interp_double_opt(
                filt_len,
                oversample,
                sinc_table.as_ptr(),
                sinc_table.len(),
                mem.as_ptr(),
                mem.len(),
                in_len,
                out.as_mut_ptr(),
                out.len(),
                out_stride,
                out_len,
                int_advance,
                frac_advance,
                den_rate,
                state.as_mut_ptr(),
                2,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn spectral_mul_accum(
    mode: RattleMode,
    x: &[f32],
    y: &[f32],
    acc: &mut [f32],
    n: usize,
    m: usize,
) {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_spectral_mul_accum_base(
                x.as_ptr(),
                x.len(),
                y.as_ptr(),
                y.len(),
                acc.as_mut_ptr(),
                acc.len(),
                n,
                m,
            ),
            RattleMode::Opt => speexdsp_rattle_spectral_mul_accum_opt(
                x.as_ptr(),
                x.len(),
                y.as_ptr(),
                y.len(),
                acc.as_mut_ptr(),
                acc.len(),
                n,
                m,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn weighted_spectral_mul_conj(
    mode: RattleMode,
    w: &[f32],
    p: f32,
    x: &[f32],
    y: &[f32],
    prod: &mut [f32],
    n: usize,
) {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_weighted_spectral_mul_conj_base(
                w.as_ptr(),
                w.len(),
                p,
                x.as_ptr(),
                x.len(),
                y.as_ptr(),
                y.len(),
                prod.as_mut_ptr(),
                prod.len(),
                n,
            ),
            RattleMode::Opt => speexdsp_rattle_weighted_spectral_mul_conj_opt(
                w.as_ptr(),
                w.len(),
                p,
                x.as_ptr(),
                x.len(),
                y.as_ptr(),
                y.len(),
                prod.as_mut_ptr(),
                prod.len(),
                n,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn weighted_spectral_mul_conj_accum_all(
    mode: RattleMode,
    power_1: &[f32],
    prop: &[f32],
    x_freq: &[f32],
    e_freq: &[f32],
    w_weights: &mut [f32],
    n: usize,
    m: usize,
) {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_weighted_spectral_mul_conj_accum_all_base(
                power_1.as_ptr(),
                power_1.len(),
                prop.as_ptr(),
                prop.len(),
                x_freq.as_ptr(),
                x_freq.len(),
                e_freq.as_ptr(),
                e_freq.len(),
                w_weights.as_mut_ptr(),
                w_weights.len(),
                n,
                m,
            ),
            RattleMode::Opt => speexdsp_rattle_weighted_spectral_mul_conj_accum_all_opt(
                power_1.as_ptr(),
                power_1.len(),
                prop.as_ptr(),
                prop.len(),
                x_freq.as_ptr(),
                x_freq.len(),
                e_freq.as_ptr(),
                e_freq.len(),
                w_weights.as_mut_ptr(),
                w_weights.len(),
                n,
                m,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn power_spectrum(mode: RattleMode, x: &[f32], ps: &mut [f32], n: usize) {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_power_spectrum_base(
                x.as_ptr(),
                x.len(),
                ps.as_mut_ptr(),
                ps.len(),
                n,
            ),
            RattleMode::Opt => speexdsp_rattle_power_spectrum_opt(
                x.as_ptr(),
                x.len(),
                ps.as_mut_ptr(),
                ps.len(),
                n,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn power_spectrum_accum(mode: RattleMode, x: &[f32], ps: &mut [f32], n: usize) {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_power_spectrum_accum_base(
                x.as_ptr(),
                x.len(),
                ps.as_mut_ptr(),
                ps.len(),
                n,
            ),
            RattleMode::Opt => speexdsp_rattle_power_spectrum_accum_opt(
                x.as_ptr(),
                x.len(),
                ps.as_mut_ptr(),
                ps.len(),
                n,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn mdf_inner_prod(mode: RattleMode, x: &[f32], y: &[f32], len: usize) -> f32 {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_mdf_inner_prod_base(
                x.as_ptr(),
                x.len(),
                y.as_ptr(),
                y.len(),
                len,
            ),
            RattleMode::Opt => {
                speexdsp_rattle_mdf_inner_prod_opt(x.as_ptr(), x.len(), y.as_ptr(), y.len(), len)
            }
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[inline]
pub fn filter_dc_notch16(
    mode: RattleMode,
    input: &[i16],
    radius: f32,
    out: &mut [f32],
    mem: &mut [f32; 2],
    stride: usize,
) {
    let len = out.len();
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_filter_dc_notch16_base(
                input.as_ptr(),
                input.len(),
                radius,
                out.as_mut_ptr(),
                len,
                mem.as_mut_ptr(),
                2,
                stride,
                len,
            ),
            RattleMode::Opt => speexdsp_rattle_filter_dc_notch16_opt(
                input.as_ptr(),
                input.len(),
                radius,
                out.as_mut_ptr(),
                len,
                mem.as_mut_ptr(),
                2,
                stride,
                len,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fftr_n320_forward(
    mode: RattleMode,
    timedata: &[f32],
    freqdata: &mut [f32],
    perm: &[usize],
    tw_re: &[f32],
    tw_im: &[f32],
    stw_re: &[f32],
    stw_im: &[f32],
    tmp_re: &mut [f32],
    tmp_im: &mut [f32],
    scale: f32,
) {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_fftr_n320_forward_base(
                timedata.as_ptr(),
                timedata.len(),
                freqdata.as_mut_ptr(),
                freqdata.len(),
                perm.as_ptr(),
                perm.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                stw_re.as_ptr(),
                stw_re.len(),
                stw_im.as_ptr(),
                stw_im.len(),
                tmp_re.as_mut_ptr(),
                tmp_re.len(),
                tmp_im.as_mut_ptr(),
                tmp_im.len(),
                scale,
            ),
            RattleMode::Opt => speexdsp_rattle_fftr_n320_forward_opt(
                timedata.as_ptr(),
                timedata.len(),
                freqdata.as_mut_ptr(),
                freqdata.len(),
                perm.as_ptr(),
                perm.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                stw_re.as_ptr(),
                stw_re.len(),
                stw_im.as_ptr(),
                stw_im.len(),
                tmp_re.as_mut_ptr(),
                tmp_re.len(),
                tmp_im.as_mut_ptr(),
                tmp_im.len(),
                scale,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn fftr_n320_inverse(
    mode: RattleMode,
    freqdata: &[f32],
    timedata: &mut [f32],
    perm: &[usize],
    tw_re: &[f32],
    tw_im: &[f32],
    stw_re: &[f32],
    stw_im: &[f32],
    tmp_re: &mut [f32],
    tmp_im: &mut [f32],
    scr_re: &mut [f32],
    scr_im: &mut [f32],
) {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_fftr_n320_inverse_base(
                freqdata.as_ptr(),
                freqdata.len(),
                timedata.as_mut_ptr(),
                timedata.len(),
                perm.as_ptr(),
                perm.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                stw_re.as_ptr(),
                stw_re.len(),
                stw_im.as_ptr(),
                stw_im.len(),
                tmp_re.as_mut_ptr(),
                tmp_re.len(),
                tmp_im.as_mut_ptr(),
                tmp_im.len(),
                scr_re.as_mut_ptr(),
                scr_re.len(),
                scr_im.as_mut_ptr(),
                scr_im.len(),
            ),
            RattleMode::Opt => speexdsp_rattle_fftr_n320_inverse_opt(
                freqdata.as_ptr(),
                freqdata.len(),
                timedata.as_mut_ptr(),
                timedata.len(),
                perm.as_ptr(),
                perm.len(),
                tw_re.as_ptr(),
                tw_re.len(),
                tw_im.as_ptr(),
                tw_im.len(),
                stw_re.as_ptr(),
                stw_re.len(),
                stw_im.as_ptr(),
                stw_im.len(),
                tmp_re.as_mut_ptr(),
                tmp_re.len(),
                tmp_im.as_mut_ptr(),
                tmp_im.len(),
                scr_re.as_mut_ptr(),
                scr_re.len(),
                scr_im.as_mut_ptr(),
                scr_im.len(),
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn preprocess_gain_pass(
    mode: RattleMode,
    prior: &[f32],
    post: &[f32],
    ps: &[f32],
    gain_floor: &[f32],
    gain: &mut [f32],
    old_ps: &mut [f32],
    gain2: &mut [f32],
    n: usize,
) {
    unsafe {
        match mode {
            RattleMode::Base => speexdsp_rattle_preprocess_gain_pass_base(
                prior.as_ptr(),
                prior.len(),
                post.as_ptr(),
                post.len(),
                ps.as_ptr(),
                ps.len(),
                gain_floor.as_ptr(),
                gain_floor.len(),
                gain.as_mut_ptr(),
                gain.len(),
                old_ps.as_mut_ptr(),
                old_ps.len(),
                gain2.as_mut_ptr(),
                gain2.len(),
                n,
            ),
            RattleMode::Opt => speexdsp_rattle_preprocess_gain_pass_opt(
                prior.as_ptr(),
                prior.len(),
                post.as_ptr(),
                post.len(),
                ps.as_ptr(),
                ps.len(),
                gain_floor.as_ptr(),
                gain_floor.len(),
                gain.as_mut_ptr(),
                gain.len(),
                old_ps.as_mut_ptr(),
                old_ps.len(),
                gain2.as_mut_ptr(),
                gain2.len(),
                n,
            ),
            RattleMode::Rust => unreachable!(),
        }
    }
}
