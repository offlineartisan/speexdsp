//! Pure-Rust GEDK port of `xiph/speexdsp` (commit `7a15878`, BSD-3-Clause).
//!
//! Covers the floating-point (`-DFLOATING_POINT -DUSE_KISS_FFT`) resampler
//! (`speex_resampler_process_float` / `speex_resampler_process_int`),
//! KissFFT real/complex backend, Bark filterbank, two-path AUMDF acoustic echo
//! canceller (`speex_echo_cancellation`), and Ephraim-Malah preprocessor
//! (`speex_preprocess_run`).

pub mod dsp;
#[cfg(feature = "rattle")]
pub mod rattle_bridge;
pub mod ui;

pub use dsp::{
    FilterBank, KissFftState, KissFftrState, SpeexEchoState, SpeexPreprocessState,
    SpeexResamplerState, SpxFft,
};
pub use ui::SpeexDspView;

/// Touch the pinned `gedk` dependency so headless builds verify linkage.
pub fn gedk_app_anchor() -> gedk::Size {
    gedk::Size::new(gedk::Pixels(0.0), gedk::Pixels(0.0))
}
