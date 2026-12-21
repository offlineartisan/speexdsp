use gedk::prelude::*;

/// Minimal headless-safe GEDK view reporting active `speexdsp` pipeline configuration.
pub struct SpeexDspView {
    pub backend: &'static str,
    pub resamp_in_rate: u32,
    pub resamp_out_rate: u32,
    pub resamp_quality: i32,
    pub aec_sample_rate: i32,
    pub aec_frame_size: usize,
    pub aec_filter_length: usize,
    pub denoise_enabled: bool,
}

impl Default for SpeexDspView {
    fn default() -> Self {
        Self {
            backend: "rust",
            resamp_in_rate: 48_000,
            resamp_out_rate: 44_100,
            resamp_quality: 5,
            aec_sample_rate: 16_000,
            aec_frame_size: 160,
            aec_filter_length: 1024,
            denoise_enabled: true,
        }
    }
}

impl Render for SpeexDspView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().child(format!(
            "speexdsp [{}] resamp={}->{}Hz q={} aec={}Hz frame={} tail={} denoise={}",
            self.backend,
            self.resamp_in_rate,
            self.resamp_out_rate,
            self.resamp_quality,
            self.aec_sample_rate,
            self.aec_frame_size,
            self.aec_filter_length,
            self.denoise_enabled,
        ))
    }
}
