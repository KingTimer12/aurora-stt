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

}
