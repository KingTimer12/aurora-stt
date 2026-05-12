use anyhow::Result;
use burn::{
    prelude::Backend,
    tensor::{Tensor, Int},
};
use crate::model::{
    config::WhisperConfig,
    decoder::WhisperDecoder,
    encoder::WhisperEncoder,
    kv_cache::KvCache,
};
use crate::audio::mel::MelSpectrogram;
use crate::tokenizer::WhisperTokenizer;

/// Greedy decode: pick argmax token at each step until EOT or max_new_tokens.
/// Returns only the newly generated tokens (not including init_tokens).
pub fn greedy_decode<B: Backend>(
    decoder: &WhisperDecoder<B>,
    enc_out: Tensor<B, 3>,
    init_tokens: Vec<u32>,
    eot_token: u32,
    max_new_tokens: usize,
    device: &B::Device,
) -> Vec<u32> {
    let mut tokens = init_tokens.clone();
    let init_len = init_tokens.len();

    for _ in 0..max_new_tokens {
        let t = tokens.len();
        let token_ints: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
        let token_tensor = Tensor::<B, 1, Int>::from_ints(token_ints.as_slice(), device)
            .reshape([1, t]);

        let logits = decoder.forward(token_tensor, enc_out.clone()); // [1, t, vocab]
        let [_, _, vocab] = logits.dims();

        // Take last position: [1, vocab] — reshape from [1, 1, vocab]
        let last_logits = logits.slice([0..1, (t-1)..t, 0..vocab]).reshape([1, vocab]);

        // Argmax — returns Tensor<B, 1, Int>; extract via into_data
        let argmax_tensor = last_logits.argmax(1); // [1]
        let argmax_data = argmax_tensor.into_data().to_vec::<i64>().unwrap();
        let next_token = argmax_data[0] as u32;
        tokens.push(next_token);

        if next_token == eot_token {
            break;
        }
    }

    // Return only newly generated tokens
    tokens[init_len..].to_vec()
}

/// KV-cached greedy decode. O(N) attention vs O(N²) for uncached.
pub fn greedy_decode_cached<B: Backend>(
    decoder: &WhisperDecoder<B>,
    enc_out: Tensor<B, 3>,
    init_tokens: Vec<i32>,
    eot_token: u32,
    max_new_tokens: usize,
    device: &B::Device,
) -> Vec<u32> {
    let mut cache: KvCache<B> = decoder.prefill(&init_tokens, enc_out, device);
    let mut last_token = *init_tokens.last().unwrap();
    let mut generated: Vec<u32> = Vec::new();

    for _ in 0..max_new_tokens {
        let logits = decoder.decode_step(last_token, &mut cache, device);
        let next_token = logits.argmax(1).into_data().to_vec::<i64>().unwrap()[0] as u32;
        generated.push(next_token);
        if next_token == eot_token {
            break;
        }
        last_token = next_token as i32;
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
        let tokens = greedy_decode_cached::<B>(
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
    use burn::backend::NdArray;
    use crate::model::config::WhisperConfig;

    type B = NdArray;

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

    #[test]
    fn test_greedy_decode_terminates() {
        // Greedy decode with random init model stops at max_new_tokens.
        let mut cfg = WhisperConfig::large_v3_turbo();
        cfg.decoder_layers = 1;
        let device = Default::default();
        let decoder = crate::model::decoder::WhisperDecoder::<B>::new(&cfg, &device);
        let enc_out = burn::tensor::Tensor::<B, 3>::zeros([1, 10, 1280], &device);
        let init_tokens = vec![50258u32, 50359, 50363];
        let result = greedy_decode::<B>(
            &decoder,
            enc_out,
            init_tokens,
            cfg.eot_token,
            10, // max_new_tokens
            &device,
        );
        // With uninit model, won't produce EOT — terminates at max_len
        assert!(result.len() <= 10, "len={}", result.len());
    }
}
