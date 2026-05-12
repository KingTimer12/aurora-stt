use burn::{
    module::Module,
    nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig},
    prelude::Backend,
    tensor::{activation, Int, Tensor},
};
use crate::model::{attention::MultiHeadAttention, config::WhisperConfig, weights::WeightMap};

#[derive(Module, Debug)]
pub struct DecoderLayer<B: Backend> {
    self_attn: MultiHeadAttention<B>,
    self_attn_layer_norm: LayerNorm<B>,
    encoder_attn: MultiHeadAttention<B>,
    encoder_attn_layer_norm: LayerNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
    final_layer_norm: LayerNorm<B>,
}

impl<B: Backend> DecoderLayer<B> {
    pub fn load_from_weights(
        mut self,
        wm: &WeightMap,
        prefix: &str,
        device: &B::Device,
    ) -> anyhow::Result<Self> {
        self.self_attn = self.self_attn.load_from_weights(wm, &format!("{prefix}.self_attn"), device)?;
        self.self_attn_layer_norm = wm.load_layer_norm(&format!("{prefix}.self_attn_layer_norm"), self.self_attn_layer_norm, device)?;
        self.encoder_attn = self.encoder_attn.load_from_weights(wm, &format!("{prefix}.encoder_attn"), device)?;
        self.encoder_attn_layer_norm = wm.load_layer_norm(&format!("{prefix}.encoder_attn_layer_norm"), self.encoder_attn_layer_norm, device)?;
        self.fc1 = wm.load_linear(&format!("{prefix}.fc1"), self.fc1, device)?;
        self.fc2 = wm.load_linear(&format!("{prefix}.fc2"), self.fc2, device)?;
        self.final_layer_norm = wm.load_layer_norm(&format!("{prefix}.final_layer_norm"), self.final_layer_norm, device)?;
        Ok(self)
    }

    fn new(cfg: &WhisperConfig, device: &B::Device) -> Self {
        Self {
            self_attn: MultiHeadAttention::new(cfg.d_model, cfg.num_heads, device),
            self_attn_layer_norm: LayerNormConfig::new(cfg.d_model).init(device),
            encoder_attn: MultiHeadAttention::new(cfg.d_model, cfg.num_heads, device),
            encoder_attn_layer_norm: LayerNormConfig::new(cfg.d_model).init(device),
            fc1: LinearConfig::new(cfg.d_model, cfg.ffn_dim).with_bias(true).init(device),
            fc2: LinearConfig::new(cfg.ffn_dim, cfg.d_model).with_bias(true).init(device),
            final_layer_norm: LayerNormConfig::new(cfg.d_model).init(device),
        }
    }

    fn forward(&self, x: Tensor<B, 3>, enc_out: Tensor<B, 3>, causal_mask: Tensor<B, 3>) -> Tensor<B, 3> {
        // Masked self-attention (pre-norm)
        let residual = x.clone();
        let normed = self.self_attn_layer_norm.forward(x);
        let attn_out = self.self_attn.forward(normed.clone(), normed.clone(), normed, Some(causal_mask));
        let x = attn_out + residual;

        // Cross-attention: query from decoder, key/value from encoder (pre-norm)
        let residual = x.clone();
        let normed = self.encoder_attn_layer_norm.forward(x);
        let cross_out = self.encoder_attn.forward(normed, enc_out.clone(), enc_out, None);
        let x = cross_out + residual;

        // FFN (pre-norm)
        let residual = x.clone();
        let normed = self.final_layer_norm.forward(x);
        let ffn_out = self.fc2.forward(activation::gelu(self.fc1.forward(normed)));
        ffn_out + residual
    }
}

#[derive(Module, Debug)]
pub struct WhisperDecoder<B: Backend> {
    embed_tokens: Embedding<B>,
    layers: Vec<DecoderLayer<B>>,
    layer_norm: LayerNorm<B>,
    vocab_size: usize,
    d_model: usize,
}

impl<B: Backend> WhisperDecoder<B> {
    pub fn new(cfg: &WhisperConfig, device: &B::Device) -> Self {
        Self {
            embed_tokens: EmbeddingConfig::new(cfg.vocab_size, cfg.d_model).init(device),
            layers: (0..cfg.decoder_layers).map(|_| DecoderLayer::new(cfg, device)).collect(),
            layer_norm: LayerNormConfig::new(cfg.d_model).init(device),
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
        }
    }

    pub fn load_from_weights(mut self, wm: &WeightMap, device: &B::Device) -> anyhow::Result<Self> {
        // embed_tokens.weight [vocab_size, d_model]
        let embed_w = wm.tensor_2d::<B>("decoder.embed_tokens.weight", device)?;
        let embed_record = burn::nn::EmbeddingRecord {
            weight: burn::module::Param::from_tensor(embed_w),
        };
        self.embed_tokens = self.embed_tokens.load_record(embed_record);

        let layers: anyhow::Result<Vec<_>> = self.layers.into_iter().enumerate()
            .map(|(i, layer)| layer.load_from_weights(wm, &format!("decoder.layers.{i}"), device))
            .collect();
        self.layers = layers?;

        self.layer_norm = wm.load_layer_norm("decoder.layer_norm", self.layer_norm, device)?;
        Ok(self)
    }

    /// tokens: [B, T_dec] int, enc_out: [B, T_enc, D]
    /// Returns logits: [B, T_dec, vocab_size]
    pub fn forward(&self, tokens: Tensor<B, 2, Int>, enc_out: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch, t_dec] = tokens.dims();
        let device = tokens.device();

        // Token embeddings
        let mut x = self.embed_tokens.forward(tokens); // [B, T, D]

        // Causal mask [1, T, T]
        let causal_mask = make_causal_mask::<B>(t_dec, &device);

        for layer in &self.layers {
            x = layer.forward(x, enc_out.clone(), causal_mask.clone());
        }
        let x = self.layer_norm.forward(x); // [B, T, D]

        // lm_head: weight tying with embed_tokens — use embedding weight transposed
        // embed_tokens.weight: [vocab, D] → logits = x @ weight^T → [B, T, vocab]
        let weight = self.embed_tokens.weight.val(); // [vocab, D]
        // Expand for batch and matmul
        let weight_t = weight
            .unsqueeze::<3>()
            .expand([batch, self.vocab_size, self.d_model])
            .swap_dims(1, 2); // [B, D, vocab]
        x.matmul(weight_t) // [B, T, vocab]
    }
}

/// Causal mask: [1, T, T]. 0.0 for allowed positions, -1e9 for future positions.
fn make_causal_mask<B: Backend>(size: usize, device: &B::Device) -> Tensor<B, 3> {
    let mask: Vec<f32> = (0..size)
        .flat_map(|i| (0..size).map(move |j| if j <= i { 0.0f32 } else { -1e9 }))
        .collect();
    Tensor::<B, 1>::from_floats(mask.as_slice(), device)
        .reshape([1, size, size])
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;
    use crate::model::config::WhisperConfig;

    type B = NdArray;

    #[test]
    fn test_decoder_logits_shape() {
        let mut cfg = WhisperConfig::large_v3_turbo();
        cfg.decoder_layers = 1; // 1 layer for speed
        let device = Default::default();
        let dec = WhisperDecoder::<B>::new(&cfg, &device);

        // encoder output [1, 10, 1280] (short for speed)
        let enc_out = burn::tensor::Tensor::<B, 3>::zeros([1, 10, 1280], &device);
        // decoder input tokens [1, 5]
        let tokens = burn::tensor::Tensor::<B, 2, burn::tensor::Int>::zeros([1, 5], &device);
        let logits = dec.forward(tokens, enc_out);
        // logits: [1, 5, vocab_size]
        assert_eq!(logits.dims(), [1, 5, 51866]);
    }
}
