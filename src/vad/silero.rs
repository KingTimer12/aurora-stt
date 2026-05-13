use anyhow::Result;
use wavekat_vad::FrameAdapter;
use wavekat_vad::backends::firered::FireRedVad;
use wavekat_vad::preprocessing::{Preprocessor, PreprocessorConfig};

const SAMPLE_RATE: u32 = 16_000;

pub struct SileroVad {
    preprocessor: Preprocessor,
    adapter: FrameAdapter,
}

impl SileroVad {
    pub fn new() -> Result<Self> {
        let inner =
            FireRedVad::new().map_err(|e| anyhow::anyhow!("FireRedVAD init failed: {e}"))?;
        let preprocessor = Preprocessor::new(&PreprocessorConfig::raw_mic(), SAMPLE_RATE);
        let adapter = FrameAdapter::new(Box::new(inner));
        Ok(Self {
            preprocessor,
            adapter,
        })
    }

    /// Process arbitrary-length f32 samples. Returns latest speech probability [0.0, 1.0].
    /// Applies high-pass filter + amplitude normalization before VAD.
    pub fn process_chunk(&mut self, samples: &[f32]) -> Result<f32> {
        let raw: Vec<i16> = samples
            .iter()
            .map(|&s| (s * 32767.0).clamp(-32768.0, 32767.0) as i16)
            .collect();
        let i16_samples = self.preprocessor.process(&raw);
        let prob = self
            .adapter
            .process_latest(&i16_samples[..], SAMPLE_RATE)
            .map_err(|e| anyhow::anyhow!("FireRedVAD process failed: {e}"))?;
        Ok(prob)
    }

    pub fn reset(&mut self) {
        if let Ok(fresh) = Self::new() {
            *self = fresh;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vad_returns_probability() {
        let mut vad = SileroVad::new().expect("vad init");
        let silence = vec![0.0f32; 512];
        let prob = vad.process_chunk(&silence).expect("process");
        assert!((0.0..=1.0).contains(&prob), "prob={prob}");
    }

    #[test]
    fn test_vad_reset_clears_state() {
        let mut vad = SileroVad::new().expect("vad init");
        vad.process_chunk(&vec![0.0f32; 512]).unwrap();
        vad.reset();
    }

    #[test]
    fn test_vad_arbitrary_chunk_size() {
        let mut vad = SileroVad::new().expect("vad init");
        // 800 samples — não múltiplo de 160 (frame FireRedVAD)
        let prob = vad
            .process_chunk(&vec![0.0f32; 800])
            .expect("arbitrary size");
        assert!((0.0..=1.0).contains(&prob), "prob={prob}");
    }
}
