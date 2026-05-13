use burn::{
    module::{Module, Param},
    nn::{
        conv::{Conv1d, Conv1dConfig},
        LayerNorm, LayerNormConfig, Linear, LinearConfig,
        PaddingConfig1d,
    },
    prelude::Backend,
    tensor::{activation, Tensor},
};
use crate::model::{attention::MultiHeadAttention, config::WhisperConfig, weights::WeightMap};

#[derive(Module, Debug)]
pub struct EncoderLayer<B: Backend> {
    self_attn: MultiHeadAttention<B>,
    self_attn_layer_norm: LayerNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
    final_layer_norm: LayerNorm<B>,
}

impl<B: Backend> EncoderLayer<B> {
    pub fn load_from_weights(
        mut self,
        wm: &WeightMap,
        prefix: &str,
        device: &B::Device,
    ) -> anyhow::Result<Self> {
        self.self_attn = self.self_attn.load_from_weights(wm, &format!("{prefix}.self_attn"), device)?;
        self.self_attn_layer_norm = wm.load_layer_norm(&format!("{prefix}.self_attn_layer_norm"), self.self_attn_layer_norm, device)?;
        self.fc1 = wm.load_linear(&format!("{prefix}.fc1"), self.fc1, device)?;
        self.fc2 = wm.load_linear(&format!("{prefix}.fc2"), self.fc2, device)?;
        self.final_layer_norm = wm.load_layer_norm(&format!("{prefix}.final_layer_norm"), self.final_layer_norm, device)?;
        Ok(self)
    }

    fn new(cfg: &WhisperConfig, device: &B::Device) -> Self {
        Self {
            self_attn: MultiHeadAttention::new(cfg.d_model, cfg.num_heads, device),
            self_attn_layer_norm: LayerNormConfig::new(cfg.d_model).init(device),
            fc1: LinearConfig::new(cfg.d_model, cfg.ffn_dim).with_bias(true).init(device),
            fc2: LinearConfig::new(cfg.ffn_dim, cfg.d_model).with_bias(true).init(device),
            final_layer_norm: LayerNormConfig::new(cfg.d_model).init(device),
        }
    }

    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        // Pre-norm self-attention with residual
        let residual = x.clone();
        let normed = self.self_attn_layer_norm.forward(x);
        let attn_out = self.self_attn.forward(normed.clone(), normed.clone(), normed, None);
        let x = attn_out + residual;

        // Pre-norm FFN with residual
        let residual = x.clone();
        let normed = self.final_layer_norm.forward(x);
        let ffn_out = self.fc2.forward(activation::gelu(self.fc1.forward(normed)));
        ffn_out + residual
    }
}

#[derive(Module, Debug)]
pub struct WhisperEncoder<B: Backend> {
    conv1: Conv1d<B>,
    conv2: Conv1d<B>,
    /// Positional embeddings: shape [1500, 1280]. Broadcast across batch.
    embed_positions: Param<Tensor<B, 2>>,
    layers: Vec<EncoderLayer<B>>,
    layer_norm: LayerNorm<B>,
}

impl<B: Backend> WhisperEncoder<B> {
    pub fn new(cfg: &WhisperConfig, device: &B::Device) -> Self {
        // conv1: [n_mels → d_model, kernel=3, padding=(1,1), stride=1]
        let conv1 = Conv1dConfig::new(cfg.n_mels, cfg.d_model, 3)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .init(device);
        // conv2: [d_model → d_model, kernel=3, padding=(1,1), stride=2]
        let conv2 = Conv1dConfig::new(cfg.d_model, cfg.d_model, 3)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_stride(2)
            .init(device);
        let layers = (0..cfg.encoder_layers)
            .map(|_| EncoderLayer::new(cfg, device))
            .collect();
        let layer_norm = LayerNormConfig::new(cfg.d_model).init(device);
        // Initialize positional embeddings as zeros; replaced during weight loading.
        let embed_positions = Param::from_tensor(Tensor::<B, 2>::zeros([1500, cfg.d_model], device));
        Self { conv1, conv2, embed_positions, layers, layer_norm }
    }

    pub fn load_from_weights(mut self, wm: &WeightMap, device: &B::Device) -> anyhow::Result<Self> {
        use burn::module::{Module, Param};

        // Conv1d: use template pattern — get existing record (has all config fields),
        // replace weight/bias, reload into a fresh conv (same config).
        let conv1_w = wm.tensor_3d::<B>("encoder.conv1.weight", device)?;
        let conv1_b = wm.tensor_1d::<B>("encoder.conv1.bias", device)?;
        let mut conv1_record = self.conv1.into_record();
        conv1_record.weight = Param::from_tensor(conv1_w);
        conv1_record.bias = Some(Param::from_tensor(conv1_b));
        self.conv1 = Conv1dConfig::new(128, 1280, 3)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .init::<B>(device)
            .load_record(conv1_record);

        let conv2_w = wm.tensor_3d::<B>("encoder.conv2.weight", device)?;
        let conv2_b = wm.tensor_1d::<B>("encoder.conv2.bias", device)?;
        let mut conv2_record = self.conv2.into_record();
        conv2_record.weight = Param::from_tensor(conv2_w);
        conv2_record.bias = Some(Param::from_tensor(conv2_b));
        self.conv2 = Conv1dConfig::new(1280, 1280, 3)
            .with_padding(PaddingConfig1d::Explicit(1, 1))
            .with_stride(2)
            .init::<B>(device)
            .load_record(conv2_record);

        // Transformer layers
        let layers: anyhow::Result<Vec<_>> = self.layers.into_iter().enumerate()
            .map(|(i, layer)| layer.load_from_weights(wm, &format!("encoder.layers.{i}"), device))
            .collect();
        self.layers = layers?;

        // Load positional embeddings: weight key is "encoder.embed_positions.weight", shape [1500, 1280]
        let pos_w = wm.tensor_2d::<B>("encoder.embed_positions.weight", device)?;
        self.embed_positions = Param::from_tensor(pos_w);

        self.layer_norm = wm.load_layer_norm("encoder.layer_norm", self.layer_norm, device)?;
        Ok(self)
    }

    /// Input: [B, n_mels, n_frames] → Output: [B, n_frames/2, d_model]
    pub fn forward(&self, mel: Tensor<B, 3>) -> Tensor<B, 3> {
        // Conv feature extraction
        let x = activation::gelu(self.conv1.forward(mel));   // [B, 1280, 3000]
        let x = activation::gelu(self.conv2.forward(x));     // [B, 1280, 1500]

        // Transpose to [B, 1500, 1280] for transformer layers
        let x = x.swap_dims(1, 2);

        // Add positional embeddings: [1500, 1280] → unsqueeze → [1, 1500, 1280] → broadcast over batch
        let pos = self.embed_positions.val().unsqueeze::<3>();
        let mut x = x + pos;

        for layer in &self.layers {
            x = layer.forward(x);
        }
        self.layer_norm.forward(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::Metal;
    use crate::model::config::WhisperConfig;

    type B = Metal;

    #[test]
    fn test_encoder_output_shape() {
        let mut cfg = WhisperConfig::large_v3_turbo();
        cfg.encoder_layers = 1; // 1 layer for test speed
        let device = Default::default();
        let enc = WhisperEncoder::<B>::new(&cfg, &device);
        // mel input: [batch=1, n_mels=128, n_frames=3000]
        let mel = burn::tensor::Tensor::<B, 3>::zeros([1, 128, 3000], &device);
        let out = enc.forward(mel);
        // encoder output: [1, 1500, 1280]
        assert_eq!(out.dims(), [1, 1500, 1280]);
    }
}
