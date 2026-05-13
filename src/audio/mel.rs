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

    // Reflection padding: mirror N_FFT/2 samples on each side (center=True)
    let pad = N_FFT / 2;
    let mut padded = Vec::with_capacity(audio.len() + 2 * pad);
    // left: reverse of samples[1..pad+1]
    for i in (1..=pad).rev() {
        padded.push(audio[i]);
    }
    padded.extend_from_slice(audio);
    // right: reverse of samples[n-pad-1..n-1]
    let n = audio.len();
    for i in (n.saturating_sub(pad + 1)..n.saturating_sub(1)).rev() {
        padded.push(audio[i]);
    }

    for (frame_idx, start) in (0..padded.len()).step_by(HOP_LENGTH).enumerate() {
        if frame_idx >= N_FRAMES {
            break;
        }
        let mut buf: Vec<Complex<f32>> = (0..N_FFT)
            .map(|i| {
                let s = if start + i < padded.len() { padded[start + i] } else { 0.0 };
                Complex::new(s * window[i], 0.0)
            })
            .collect();
        fft.process(&mut buf);
        for f in 0..n_freq {
            result[f][frame_idx] = buf[f].norm_sqr();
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

    // N_MELS + 2 evenly spaced mel points → convert back to Hz
    let mel_points: Vec<f32> = (0..=(N_MELS + 1))
        .map(|i| mel_min + (mel_max - mel_min) * i as f32 / (N_MELS + 1) as f32)
        .collect();
    let hz_points: Vec<f32> = mel_points.iter().map(|&m| mel_to_hz(m)).collect();

    // FFT bin index for each Hz point (continuous, not rounded)
    let bin_points: Vec<f32> = hz_points
        .iter()
        .map(|&hz| hz * N_FFT as f32 / SAMPLE_RATE as f32)
        .collect();

    (0..N_MELS)
        .map(|m| {
            let norm = 2.0 / (hz_points[m + 2] - hz_points[m]); // Slaney normalization
            (0..n_freq)
                .map(|f| {
                    let f = f as f32;
                    let lower = (f - bin_points[m]) / (bin_points[m + 1] - bin_points[m]);
                    let upper = (bin_points[m + 2] - f) / (bin_points[m + 2] - bin_points[m + 1]);
                    lower.min(upper).max(0.0) * norm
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
    // log10, clamp floor to 1e-10
    let mut log_mel: Vec<f32> = mel
        .iter()
        .flat_map(|row| row.iter().map(|&v| v.max(1e-10_f32).log10()))
        .collect();

    // OpenAI normalization: clamp to max-8, then (v + 4) / 4
    let max_val = log_mel.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let floor = max_val - 8.0;
    for v in &mut log_mel {
        *v = (v.max(floor) + 4.0) / 4.0;
    }
    log_mel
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
        // OpenAI normalization: (log10(mel).clamp(max-8) + 4) / 4
        // max should be exactly 1.0 (loudest bin), min around -1.0
        let max = result.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let min = result.iter().cloned().fold(f32::INFINITY, f32::min);
        assert!(max <= 1.0 + 1e-4, "max={}", max);
        assert!(min >= -2.0, "min={}", min);
    }
}
