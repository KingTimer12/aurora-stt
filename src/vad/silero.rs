use anyhow::Result;
use ndarray::Array3;
use ort::{inputs, session::Session, value::Tensor};

const SILERO_URL: &str =
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx";
const WINDOW_SIZE: usize = 512;
const SAMPLE_RATE: i64 = 16_000;

// Silero VAD v5 uses a single state tensor of shape [2, 1, 128]
const STATE_SHAPE: (usize, usize, usize) = (2, 1, 128);

pub struct SileroVad {
    session: Session,
    state: Array3<f32>, // [2, 1, 128]
}

impl SileroVad {
    pub fn new() -> Result<Self> {
        let model_path = cached_model_path()?;
        let session = Session::builder()?.commit_from_file(model_path)?;
        Ok(Self {
            session,
            state: Array3::zeros(STATE_SHAPE),
        })
    }

    /// Process exactly 512 samples. Returns speech probability [0.0, 1.0].
    pub fn process_chunk(&mut self, samples: &[f32]) -> Result<f32> {
        assert_eq!(samples.len(), WINDOW_SIZE);

        let input = Tensor::<f32>::from_array(([1usize, WINDOW_SIZE], samples.to_vec()))?;
        let sr = Tensor::<i64>::from_array(([1usize], vec![SAMPLE_RATE]))?;
        let state_flat = self.state.as_slice().unwrap().to_vec();
        let state_tensor = Tensor::<f32>::from_array(
            ([STATE_SHAPE.0, STATE_SHAPE.1, STATE_SHAPE.2], state_flat),
        )?;

        let outputs = self.session.run(inputs![
            "input" => input,
            "state" => state_tensor,
            "sr" => sr,
        ])?;

        // Extract speech probability: output shape [1, 1]
        let prob_arr = outputs["output"].try_extract_array::<f32>()?;
        let prob = prob_arr[[0, 0]];

        // Update state (output name is "stateN")
        let new_state = outputs["stateN"].try_extract_array::<f32>()?;
        self.state = Array3::from_shape_vec(
            STATE_SHAPE,
            new_state.as_slice().unwrap().to_vec(),
        )?;

        Ok(prob)
    }

    pub fn reset(&mut self) {
        self.state = Array3::zeros(STATE_SHAPE);
    }
}

fn cached_model_path() -> Result<std::path::PathBuf> {
    let cache = std::env::var("HOME")
        .map(|h| std::path::PathBuf::from(h).join(".cache"))
        .unwrap_or_else(|_| std::path::PathBuf::from("."))
        .join("aurora-stt")
        .join("silero_vad.onnx");

    if !cache.exists() {
        std::fs::create_dir_all(cache.parent().unwrap())?;
        eprintln!("Downloading Silero VAD model...");
        let bytes = reqwest::blocking::get(SILERO_URL)?.bytes()?;
        std::fs::write(&cache, &bytes)?;
    }
    Ok(cache)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vad_returns_probability() {
        let mut vad = SileroVad::new().expect("vad init");
        let silence = vec![0.0f32; 512];
        let prob = vad.process_chunk(&silence).expect("process");
        assert!((0.0..=1.0).contains(&prob), "prob={}", prob);
    }

    #[test]
    fn test_vad_reset_clears_state() {
        let mut vad = SileroVad::new().expect("vad init");
        let audio = vec![0.0f32; 512];
        vad.process_chunk(&audio).unwrap();
        vad.reset(); // should not panic
    }
}
