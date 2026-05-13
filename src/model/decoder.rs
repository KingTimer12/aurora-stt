use burn::{
    module::Module,
    nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig},
    prelude::Backend,
    tensor::{activation, Int, Tensor},
};
use crate::model::{attention::MultiHeadAttention, config::WhisperConfig, kv_cache::KvCache, weights::WeightMap};

#[derive(Module, Debug)]
pub struct DecoderLayer<B: Backend> {
    pub(crate) self_attn: MultiHeadAttention<B>,
    pub(crate) self_attn_layer_norm: LayerNorm<B>,
    pub(crate) encoder_attn: MultiHeadAttention<B>,
    pub(crate) encoder_attn_layer_norm: LayerNorm<B>,
    pub(crate) fc1: Linear<B>,
    pub(crate) fc2: Linear<B>,
    pub(crate) final_layer_norm: LayerNorm<B>,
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

}

#[derive(Module, Debug)]
pub struct WhisperDecoder<B: Backend> {
    embed_tokens: Embedding<B>,
    /// Positional embeddings: shape [max_target_positions, d_model].
    embed_positions: burn::module::Param<burn::tensor::Tensor<B, 2>>,
    layers: Vec<DecoderLayer<B>>,
    layer_norm: LayerNorm<B>,
    vocab_size: usize,
    d_model: usize,
}

impl<B: Backend> WhisperDecoder<B> {
    pub fn new(cfg: &WhisperConfig, device: &B::Device) -> Self {
        use burn::module::Param;
        use burn::tensor::Tensor;
        Self {
            embed_tokens: EmbeddingConfig::new(cfg.vocab_size, cfg.d_model).init(device),
            embed_positions: Param::from_tensor(Tensor::<B, 2>::zeros([cfg.max_target_positions, cfg.d_model], device)),
            layers: (0..cfg.decoder_layers).map(|_| DecoderLayer::new(cfg, device)).collect(),
            layer_norm: LayerNormConfig::new(cfg.d_model).init(device),
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
        }
    }

    pub fn load_from_weights(mut self, wm: &WeightMap, device: &B::Device) -> anyhow::Result<Self> {
        let embed_w = wm.tensor_2d::<B>("decoder.embed_tokens.weight", device)?;
        let embed_record = burn::nn::EmbeddingRecord {
            weight: burn::module::Param::from_tensor(embed_w),
        };
        self.embed_tokens = self.embed_tokens.load_record(embed_record);

        let pos_w = wm.tensor_2d::<B>("decoder.embed_positions.weight", device)?;
        self.embed_positions = burn::module::Param::from_tensor(pos_w);

        let layers: anyhow::Result<Vec<_>> = self.layers.into_iter().enumerate()
            .map(|(i, layer)| layer.load_from_weights(wm, &format!("decoder.layers.{i}"), device))
            .collect();
        self.layers = layers?;

        self.layer_norm = wm.load_layer_norm("decoder.layer_norm", self.layer_norm, device)?;
        Ok(self)
    }

    /// Simple uncached forward: process all `tokens` at once, return logits [1, vocab] for last position.
    /// Used for debugging — O(N²) attention.
    pub fn forward_uncached(
        &self,
        tokens: &[i32],
        enc_out: Tensor<B, 3>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let t = tokens.len();
        let token_tensor = Tensor::<B, 1, Int>::from_ints(tokens, device).reshape([1, t]);
        let tok_emb = self.embed_tokens.forward(token_tensor);            // [1, t, d]
        let pos_emb = self.embed_positions.val().slice([0..t]).unsqueeze::<3>(); // [1, t, d]
        let mut x = tok_emb + pos_emb;
        let causal_mask = make_causal_mask::<B>(t, device);

        for layer in &self.layers {
            // Self-attention (causal)
            let residual = x.clone();
            let normed = layer.self_attn_layer_norm.forward(x);
            let attn_out = layer.self_attn.forward(normed.clone(), normed.clone(), normed, Some(causal_mask.clone()));
            let x_sa = attn_out + residual;

            // Cross-attention
            let residual = x_sa.clone();
            let normed = layer.encoder_attn_layer_norm.forward(x_sa);
            let cross_out = layer.encoder_attn.forward(normed.clone(), enc_out.clone(), enc_out.clone(), None);
            let x_ca = cross_out + residual;

            // FFN
            let residual = x_ca.clone();
            let normed = layer.final_layer_norm.forward(x_ca);
            let ffn_out = layer.fc2.forward(activation::gelu(layer.fc1.forward(normed)));
            x = ffn_out + residual;
        }

        let x = self.layer_norm.forward(x);                       // [1, t, d]
        let last = x.slice([0..1, t-1..t]);                        // [1, 1, d]
        let weight = self.embed_tokens.weight.val();               // [V, d]
        let weight_t = weight.unsqueeze::<3>()
            .expand([1, self.vocab_size, self.d_model])
            .swap_dims(1, 2);                                      // [1, d, V]
        last.matmul(weight_t).reshape([1, self.vocab_size])        // [1, V]
    }

    /// Prefill: process initial prompt tokens, populate KvCache with self+cross KV per layer.
    pub fn prefill(
        &self,
        init_tokens: &[i32],
        enc_out: Tensor<B, 3>,
        device: &B::Device,
    ) -> KvCache<B> {
        let t = init_tokens.len();
        let token_tensor = Tensor::<B, 1, Int>::from_ints(init_tokens, device).reshape([1, t]);
        let tok_emb = self.embed_tokens.forward(token_tensor);
        let pos_emb = self.embed_positions.val().slice([0..t]).unsqueeze::<3>();
        let mut x = tok_emb + pos_emb;

        let n_layers = self.layers.len();
        let mut cache = KvCache::new(n_layers, 0, 0);
        let causal_mask = make_causal_mask::<B>(t, device);

        for (i, layer) in self.layers.iter().enumerate() {
            // Self-attention prefill
            let residual = x.clone();
            let normed = layer.self_attn_layer_norm.forward(x);
            let (self_k, self_v) = layer.self_attn.project_kv(normed.clone());
            cache.set_self(i, self_k, self_v);
            let attn_out = layer.self_attn.forward(normed.clone(), normed.clone(), normed, Some(causal_mask.clone()));
            let x_sa = attn_out + residual;

            // Cross-attention: compute and cache encoder K,V
            let residual = x_sa.clone();
            let normed = layer.encoder_attn_layer_norm.forward(x_sa);
            let (cross_k, cross_v) = layer.encoder_attn.project_kv(enc_out.clone());
            cache.set_cross(i, cross_k, cross_v);
            let cross_out = layer.encoder_attn.forward(normed.clone(), enc_out.clone(), enc_out.clone(), None);
            let x_ca = cross_out + residual;

            // FFN
            let residual = x_ca.clone();
            let normed = layer.final_layer_norm.forward(x_ca);
            let fc1_out = layer.fc1.forward(normed);
            let ffn_out = layer.fc2.forward(activation::gelu(fc1_out));
            x = ffn_out + residual;
        }

        cache
    }

    /// Decode one token using the KV cache. Updates cache in place. Returns logits [1, vocab].
    pub fn decode_step(
        &self,
        token: i32,
        cache: &mut KvCache<B>,
        device: &B::Device,
    ) -> Tensor<B, 2> {
        let token_tensor = Tensor::<B, 1, Int>::from_ints([token].as_slice(), device).reshape([1, 1]);
        let tok_emb = self.embed_tokens.forward(token_tensor);
        // Position = current cache length (tokens already seen).
        let max_pos = self.embed_positions.val().dims()[0];
        let pos = cache.self_k(0).map(|(k, _)| k.dims()[1]).unwrap_or(0).min(max_pos - 1);
        let pos_emb = self.embed_positions.val().slice([pos..pos + 1]).unsqueeze::<3>();
        let mut x = tok_emb + pos_emb;

        for (i, layer) in self.layers.iter().enumerate() {
            // Self-attention with cached K,V
            let residual = x.clone();
            let normed = layer.self_attn_layer_norm.forward(x);
            let (cached_k, cached_v) = cache.self_k(i)
                .map(|(k, v)| (k.clone(), v.clone()))
                .unwrap_or_else(|| {
                    (Tensor::zeros([1, 0, self.d_model], device),
                     Tensor::zeros([1, 0, self.d_model], device))
                });
            let (attn_out, new_k, new_v) = layer.self_attn.forward_cached(normed, cached_k, cached_v);
            cache.set_self(i, new_k, new_v);
            let x_sa = attn_out + residual;

            // Cross-attention with cached encoder K,V
            let residual = x_sa.clone();
            let normed = layer.encoder_attn_layer_norm.forward(x_sa);
            let cross_out = if let Some((cross_k, cross_v)) = cache.cross_k(i) {
                layer.encoder_attn.forward_cross_cached(normed, cross_k, cross_v)
            } else {
                normed
            };
            let x_ca = cross_out + residual;

            // FFN
            let residual = x_ca.clone();
            let normed = layer.final_layer_norm.forward(x_ca);
            let ffn_out = layer.fc2.forward(activation::gelu(layer.fc1.forward(normed)));
            x = ffn_out + residual;
        }

        let x = self.layer_norm.forward(x);
        let weight = self.embed_tokens.weight.val();
        let weight_t = weight.unsqueeze::<3>()
            .expand([1, self.vocab_size, self.d_model])
            .swap_dims(1, 2);
        x.matmul(weight_t).reshape([1, self.vocab_size])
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
    use burn::backend::Metal;
    use crate::model::config::WhisperConfig;

    type B = Metal;

    #[test]
    fn test_prefill_returns_cache() {
        let mut cfg = WhisperConfig::large_v3_turbo();
        cfg.decoder_layers = 1;
        let device = Default::default();
        let dec = WhisperDecoder::<B>::new(&cfg, &device);
        let enc_out = burn::tensor::Tensor::<B, 3>::zeros([1, 10, 1280], &device);
        let init_tokens = vec![50258i32, 50359, 50363];
        let cache = dec.prefill(&init_tokens, enc_out, &device);
        let (k, _) = cache.self_k(0).unwrap();
        assert_eq!(k.dims()[1], 3);
    }

    #[test]
    fn test_decode_step_logits_shape() {
        let mut cfg = WhisperConfig::large_v3_turbo();
        cfg.decoder_layers = 1;
        let device = Default::default();
        let dec = WhisperDecoder::<B>::new(&cfg, &device);
        let enc_out = burn::tensor::Tensor::<B, 3>::zeros([1, 10, 1280], &device);
        let init_tokens = vec![50258i32, 50359, 50363];
        let mut cache = dec.prefill(&init_tokens, enc_out, &device);
        let logits = dec.decode_step(50258i32, &mut cache, &device);
        assert_eq!(logits.dims(), [1, 51866]);
    }

}
