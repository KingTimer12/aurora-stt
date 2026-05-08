use rustfft::{FftPlanner, num_complex::Complex};
use std::sync::OnceLock;

const SAMPLE_RATE: usize = 16_000;
const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
const N_MELS: usize = 128;
const CHUNK_SAMPLES: usize = 480_000; // 30s
const N_FRAMES: usize = 3_000;

static MEL_FILTERS: OnceLock<Vec<Vec<f32>>> = OnceLock::new();

pub struct MelSpectrogram {
    filters: &'static Vec<Vec<f32>>,
}

impl MelSpectrogram {
    pub fn new() -> Self {
        let filters = MEL_FILTERS.get_or_init(build_mel_filters);
        Self { filters }
    }

    /// Returns flat vec [N_MELS * N_FRAMES] in row-major order (mel_bin, frame).
    pub fn compute(&self, audio: &[f32]) -> Vec<f32> {
        let padded = pad_or_trim(audio);
        let stft = stft_power(&padded);          // [N_FFT/2+1][N_FRAMES]
        let mel = apply_mel_filters(&stft, self.filters); // [N_MELS][N_FRAMES]
        log_normalize(mel)
    }
}

fn pad_or_trim(audio: &[f32]) -> Vec<f32> {
    let mut out = audio.to_vec();
    out.resize(CHUNK_SAMPLES, 0.0);
    out
}

fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()))
        .collect()
}

fn stft_power(audio: &[f32]) -> Vec<Vec<f32>> {
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    let window = hann_window(N_FFT);
    let n_freq = N_FFT / 2 + 1;

    let mut result = vec![vec![0.0f32; N_FRAMES]; n_freq];

    for (frame_idx, start) in (0..CHUNK_SAMPLES).step_by(HOP_LENGTH).enumerate() {
        if frame_idx >= N_FRAMES {
            break;
        }
        let end = (start + N_FFT).min(audio.len());
        let mut buf: Vec<Complex<f32>> = (0..N_FFT)
            .map(|i| {
                let s = if start + i < end { audio[start + i] } else { 0.0 };
                Complex::new(s * window[i], 0.0)
            })
            .collect();
        fft.process(&mut buf);
        for f in 0..n_freq {
            result[f][frame_idx] = buf[f].norm_sqr(); // power spectrum
        }
    }
    result
}

fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10f32.powf(mel / 2595.0) - 1.0)
}

fn build_mel_filters() -> Vec<Vec<f32>> {
    let n_freq = N_FFT / 2 + 1;
    let fmin = 0.0f32;
    let fmax = SAMPLE_RATE as f32 / 2.0;
    let mel_min = hz_to_mel(fmin);
    let mel_max = hz_to_mel(fmax);

    // N_MELS + 2 evenly spaced mel points
    let mel_points: Vec<f32> = (0..=(N_MELS + 1))
        .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (N_MELS + 1) as f32)
        .collect();
    let hz_points: Vec<f32> = mel_points.iter().map(|&m| mel_to_hz(m)).collect();
    let bin_points: Vec<f32> = hz_points
        .iter()
        .map(|&hz| (N_FFT as f32 + 1.0) * hz / SAMPLE_RATE as f32)
        .collect();

    (0..N_MELS)
        .map(|m| {
            (0..n_freq)
                .map(|f| {
                    let f = f as f32;
                    let lower = (f - bin_points[m]) / (bin_points[m + 1] - bin_points[m]);
                    let upper = (bin_points[m + 2] - f) / (bin_points[m + 2] - bin_points[m + 1]);
                    lower.min(upper).max(0.0)
                })
                .collect()
        })
        .collect()
}

fn apply_mel_filters(stft: &[Vec<f32>], filters: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let n_freq = stft.len();
    (0..N_MELS)
        .map(|m| {
            (0..N_FRAMES)
                .map(|t| {
                    (0..n_freq).map(|f| filters[m][f] * stft[f][t]).sum::<f32>()
                })
                .collect()
        })
        .collect()
}

fn log_normalize(mel: Vec<Vec<f32>>) -> Vec<f32> {
    // log10(max(mel, 1e-10))
    let log_mel: Vec<Vec<f32>> = mel
        .iter()
        .map(|row| row.iter().map(|&v| v.max(1e-10).log10()).collect())
        .collect();

    // max value across all mel
    let max_val = log_mel
        .iter()
        .flat_map(|row| row.iter())
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);

    // (mel_log - max) / 4.0 + 1.0, clamp to [-1, 1]
    let mut flat = Vec::with_capacity(N_MELS * N_FRAMES);
    for row in &log_mel {
        for &v in row {
            flat.push(((v - max_val) / 4.0 + 1.0).clamp(-1.0, 1.0));
        }
    }
    flat
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mel_shape() {
        let mel = MelSpectrogram::new();
        // 1 second of silence at 16kHz
        let audio = vec![0.0f32; 16_000];
        let result = mel.compute(&audio);
        // Output is always padded/trimmed to 30s → [128, 3000]
        assert_eq!(result.len(), 128 * 3000);
    }

    #[test]
    fn test_mel_normalized_range() {
        let mel = MelSpectrogram::new();
        let audio = vec![0.0f32; 16_000];
        let result = mel.compute(&audio);
        // After OpenAI normalization: values in [-1.0, 1.0]
        let max = result.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let min = result.iter().cloned().fold(f32::INFINITY, f32::min);
        assert!(max <= 1.0 + 1e-4, "max={}", max);
        assert!(min >= -1.0 - 1e-4, "min={}", min);
    }
}
