use anyhow::Result;
use burn::prelude::Backend;
use burn::tensor::Tensor;
use crate::model::{
    config::WhisperConfig,
    decoder::WhisperDecoder,
    encoder::WhisperEncoder,
    kv_cache::KvCache,
};
use crate::audio::mel::MelSpectrogram;
use crate::tokenizer::WhisperTokenizer;

/// KV-cached greedy decode. O(N) attention vs O(N²) for uncached.
pub fn greedy_decode_cached<B: Backend>(
    decoder: &WhisperDecoder<B>,
    enc_out: Tensor<B, 3>,
    init_tokens: Vec<i32>,
    eot_token: u32,
    max_new_tokens: usize,
    device: &B::Device,
) -> Vec<u32> {
    let prefill_len = init_tokens.len();
    // Prefill all but the last init token; decode_step processes the last one
    // to produce logits for the first generated token (matches uncached behavior).
    let (prefill_tokens, last_init) = init_tokens.split_at(prefill_len - 1);
    let mut cache: KvCache<B> = decoder.prefill(prefill_tokens, enc_out, device);
    let mut last_token = last_init[0];
    let mut generated: Vec<u32> = Vec::new();

    let mut repeat_count = 0u32;
    let mut last_seen = u32::MAX;

    for _ in 0..max_new_tokens.saturating_sub(prefill_len) {
        let logits = decoder.decode_step(last_token, &mut cache, device);
        let next_token = logits.argmax(1).into_data().to_vec::<i32>().unwrap()[0] as u32;
        generated.push(next_token);
        if next_token == eot_token {
            break;
        }
        // Stop on repetition (hallucination guard)
        if next_token == last_seen {
            repeat_count += 1;
            if repeat_count >= 4 {
                break;
            }
        } else {
            repeat_count = 0;
            last_seen = next_token;
        }
        last_token = next_token as i32;
    }

    generated
}

/// Simple O(N²) uncached greedy decode (for debugging).
pub fn greedy_decode_uncached<B: Backend>(
    decoder: &crate::model::decoder::WhisperDecoder<B>,
    enc_out: Tensor<B, 3>,
    init_tokens: Vec<i32>,
    eot_token: u32,
    max_new_tokens: usize,
    device: &B::Device,
) -> Vec<u32> {
    let max_total = max_new_tokens; // max_new_tokens = max_target_positions (448)
    let mut tokens = init_tokens;
    let mut generated = Vec::new();
    let mut repeat_count = 0u32;
    let mut last_seen = u32::MAX;

    for _ in 0..max_total {
        if tokens.len() >= max_total { break; }
        let logits = decoder.forward_uncached(&tokens, enc_out.clone(), device);
        let next_token = logits.argmax(1).into_data().to_vec::<i32>().unwrap()[0] as u32;
        generated.push(next_token);
        if next_token == eot_token { break; }

        // Single-token consecutive guard
        if next_token == last_seen {
            repeat_count += 1;
            if repeat_count >= 4 { break; }
        } else {
            repeat_count = 0;
            last_seen = next_token;
        }

        // N-gram repetition guard: detect period-1..4 loops (e.g. "blá, blá, blá")
        let n = generated.len();
        if n >= 8 {
            let mut looping = false;
            for period in 1usize..=4 {
                if n >= period * 4 {
                    let tail = &generated[n - period * 4..];
                    // Check if last 4 cycles of `period` tokens are all identical
                    let chunk = &tail[..period];
                    if tail.chunks(period).all(|c| c == chunk) {
                        looping = true;
                        break;
                    }
                }
            }
            if looping { break; }
        }

        tokens.push(next_token as i32);
    }
    generated
}

pub struct WhisperInference<B: Backend> {
    encoder: WhisperEncoder<B>,
    decoder: WhisperDecoder<B>,
    mel: MelSpectrogram,
    tokenizer: WhisperTokenizer,
    config: WhisperConfig,
    device: B::Device,
}

impl<B: Backend> WhisperInference<B> {
    pub fn new(
        encoder: WhisperEncoder<B>,
        decoder: WhisperDecoder<B>,
        tokenizer: WhisperTokenizer,
        config: WhisperConfig,
        device: B::Device,
    ) -> Self {
        Self {
            encoder,
            decoder,
            mel: MelSpectrogram::new(),
            tokenizer,
            config,
            device,
        }
    }

    /// Transcribe raw 16kHz f32 PCM → String.
    pub fn transcribe(&self, audio: &[f32]) -> Result<String> {
        // MEL spectrogram: flat [128*3000] → Tensor [1, 128, 3000]
        let mel_flat = self.mel.compute(audio);
        let mel = Tensor::<B, 1>::from_floats(mel_flat.as_slice(), &self.device)
            .reshape([1, 128, 3000]);

        // Encode
        let enc_out = self.encoder.forward(mel); // [1, 1500, 1280]

        let init_tokens = self.tokenizer.initial_tokens();
        let init_i32: Vec<i32> = init_tokens.iter().map(|&t| t as i32).collect();

        let tokens = greedy_decode_uncached::<B>(
            &self.decoder,
            enc_out,
            init_i32,
            self.config.eot_token,
            self.config.max_target_positions,
            &self.device,
        );

        // Filter special tokens (anything >= 50257) and decode
        let text_tokens: Vec<u32> = tokens
            .into_iter()
            .filter(|&t| t < 50257)
            .collect();

        self.tokenizer.decode(&text_tokens).map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::Metal;
    use crate::model::config::WhisperConfig;

    type B = Metal;

    #[test]
    fn test_greedy_decode_cached_terminates() {
        let mut cfg = WhisperConfig::large_v3_turbo();
        cfg.decoder_layers = 1;
        let device = Default::default();
        let decoder = crate::model::decoder::WhisperDecoder::<B>::new(&cfg, &device);
        let enc_out = burn::tensor::Tensor::<B, 3>::zeros([1, 10, 1280], &device);
        let init_tokens = vec![50258i32, 50359, 50363];
        let result = greedy_decode_cached::<B>(
            &decoder,
            enc_out,
            init_tokens,
            cfg.eot_token,
            10,
            &device,
        );
        assert!(result.len() <= 10, "len={}", result.len());
    }

}
