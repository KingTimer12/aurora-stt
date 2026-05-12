/// whisper-large-v3-turbo architecture constants.
pub struct WhisperConfig {
    pub d_model: usize,
    pub encoder_layers: usize,
    pub decoder_layers: usize,
    pub num_heads: usize,
    pub vocab_size: usize,
    pub n_mels: usize,
    pub max_source_positions: usize,
    pub max_target_positions: usize,
    pub ffn_dim: usize,
    pub eot_token: u32,
}

impl WhisperConfig {
    pub fn large_v3_turbo() -> Self {
        Self {
            d_model: 1280,
            encoder_layers: 32,
            decoder_layers: 4,
            num_heads: 20,
            vocab_size: 51866,
            n_mels: 128,
            max_source_positions: 1500,
            max_target_positions: 448,
            ffn_dim: 5120,
            eot_token: 50257,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.num_heads
    }
}
