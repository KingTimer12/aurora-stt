use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    prelude::Backend,
    tensor::{activation, Tensor},
};
use crate::model::weights::WeightMap;

#[derive(Module, Debug)]
pub struct MultiHeadAttention<B: Backend> {
    q_proj: Linear<B>,
    k_proj: Linear<B>,
    v_proj: Linear<B>,
    out_proj: Linear<B>,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl<B: Backend> MultiHeadAttention<B> {
    /// Load QKV + out_proj weights from WeightMap.
    /// prefix example: "encoder.layers.0.self_attn"
    pub fn load_from_weights(
        mut self,
        wm: &WeightMap,
        prefix: &str,
        device: &B::Device,
    ) -> anyhow::Result<Self> {
        self.q_proj = wm.load_linear(&format!("{prefix}.q_proj"), self.q_proj, device)?;
        self.k_proj = wm.load_linear_optional_bias(&format!("{prefix}.k_proj"), self.k_proj, device)?;
        self.v_proj = wm.load_linear(&format!("{prefix}.v_proj"), self.v_proj, device)?;
        self.out_proj = wm.load_linear(&format!("{prefix}.out_proj"), self.out_proj, device)?;
        Ok(self)
    }

    pub fn new(d_model: usize, num_heads: usize, device: &B::Device) -> Self {
        let head_dim = d_model / num_heads;
        let cfg = LinearConfig::new(d_model, d_model).with_bias(true);
        Self {
            q_proj: cfg.init(device),
            k_proj: cfg.init(device),
            v_proj: cfg.init(device),
            out_proj: cfg.init(device),
            num_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        }
    }

    /// q: [B, Tq, D], k: [B, Tk, D], v: [B, Tk, D]
    /// mask: optional [1, Tq, Tk] additive causal mask (0.0 allowed, -1e9 blocked)
    /// Project key and value from `kv_input` (used for cross-attention init).
    /// Returns raw projected tensors [B, T, D] — NOT reshaped into heads.
    pub fn project_kv(&self, kv_input: Tensor<B, 3>) -> (Tensor<B, 3>, Tensor<B, 3>) {
        let k = self.k_proj.forward(kv_input.clone());
        let v = self.v_proj.forward(kv_input);
        (k, v)
    }

    /// Single-token decode step using cached K,V.
    /// `q`: [B, 1, D], `cached_k`: [B, T_past, D], `cached_v`: [B, T_past, D].
    /// Returns: (output [B, 1, D], full_k [B, T_past+1, D], full_v [B, T_past+1, D])
    pub fn forward_cached(
        &self,
        q: Tensor<B, 3>,
        cached_k: Tensor<B, 3>,
        cached_v: Tensor<B, 3>,
    ) -> (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>) {
        let [batch, _, _] = q.dims();
        let h = self.num_heads;
        let hd = self.head_dim;

        let q_proj = self.q_proj.forward(q.clone())
            .reshape([batch, 1, h, hd])
            .swap_dims(1, 2); // [B, H, 1, hd]

        let k_new = self.k_proj.forward(q.clone());
        let v_new = self.v_proj.forward(q);

        let k_full = Tensor::cat(vec![cached_k, k_new], 1); // [B, T+1, D]
        let v_full = Tensor::cat(vec![cached_v, v_new], 1);

        let [_, tk, _] = k_full.dims();
        let k_heads = k_full.clone().reshape([batch, tk, h, hd]).swap_dims(1, 2);
        let v_heads = v_full.clone().reshape([batch, tk, h, hd]).swap_dims(1, 2);

        let scores = q_proj.matmul(k_heads.swap_dims(2, 3)) * self.scale;
        let attn = activation::softmax(scores, 3);
        let out = attn.matmul(v_heads)
            .swap_dims(1, 2)
            .reshape([batch, 1, h * hd]);

        let output = self.out_proj.forward(out);
        (output, k_full, v_full)
    }

    /// Cross-attention step using pre-computed K,V from encoder.
    /// `q`: [B, 1, D], K,V fixed (encoder output). Returns output [B, 1, D].
    pub fn forward_cross_cached(
        &self,
        q: Tensor<B, 3>,
        cross_k: &Tensor<B, 3>,
        cross_v: &Tensor<B, 3>,
    ) -> Tensor<B, 3> {
        let [batch, _, _] = q.dims();
        let [_, tk, _] = cross_k.dims();
        let h = self.num_heads;
        let hd = self.head_dim;

        let q_proj = self.q_proj.forward(q)
            .reshape([batch, 1, h, hd])
            .swap_dims(1, 2);

        let k_heads = cross_k.clone().reshape([batch, tk, h, hd]).swap_dims(1, 2);
        let v_heads = cross_v.clone().reshape([batch, tk, h, hd]).swap_dims(1, 2);

        let scores = q_proj.matmul(k_heads.swap_dims(2, 3)) * self.scale;
        let attn = activation::softmax(scores, 3);
        let out = attn.matmul(v_heads)
            .swap_dims(1, 2)
            .reshape([batch, 1, h * hd]);

        self.out_proj.forward(out)
    }

    pub fn forward(
        &self,
        q: Tensor<B, 3>,
        k: Tensor<B, 3>,
        v: Tensor<B, 3>,
        mask: Option<Tensor<B, 3>>,
    ) -> Tensor<B, 3> {
        let [batch, tq, _] = q.dims();
        let [_, tk, _] = k.dims();
        let h = self.num_heads;
        let hd = self.head_dim;

        let q = self
            .q_proj
            .forward(q)
            .reshape([batch, tq, h, hd])
            .swap_dims(1, 2); // [B, H, Tq, hd]
        let k = self
            .k_proj
            .forward(k)
            .reshape([batch, tk, h, hd])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(v)
            .reshape([batch, tk, h, hd])
            .swap_dims(1, 2);

        let mut scores = q.matmul(k.swap_dims(2, 3)) * self.scale; // [B, H, Tq, Tk]

        if let Some(m) = mask {
            // m is [1, Tq, Tk], expand to [1, 1, Tq, Tk] then broadcast
            let m = m.unsqueeze_dim(1);
            scores = scores + m;
        }

        let attn = activation::softmax(scores, 3);
        let out = attn
            .matmul(v) // [B, H, Tq, hd]
            .swap_dims(1, 2) // [B, Tq, H, hd]
            .reshape([batch, tq, h * hd]);

        self.out_proj.forward(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type B = NdArray;

    #[test]
    fn test_self_attn_output_shape() {
        let device = Default::default();
        let attn = MultiHeadAttention::<B>::new(1280, 20, &device);
        let x = burn::tensor::Tensor::<B, 3>::zeros([1, 10, 1280], &device);
        let out = attn.forward(x.clone(), x.clone(), x, None);
        assert_eq!(out.dims(), [1, 10, 1280]);
    }

    #[test]
    fn test_cross_attn_output_shape() {
        let device = Default::default();
        let attn = MultiHeadAttention::<B>::new(1280, 20, &device);
        let q = burn::tensor::Tensor::<B, 3>::zeros([1, 5, 1280], &device);
        let kv = burn::tensor::Tensor::<B, 3>::zeros([1, 10, 1280], &device);
        let out = attn.forward(q, kv.clone(), kv, None);
        assert_eq!(out.dims(), [1, 5, 1280]);
    }

    #[test]
    fn test_project_kv_shape() {
        let device = Default::default();
        let attn = MultiHeadAttention::<B>::new(1280, 20, &device);
        let enc = burn::tensor::Tensor::<B, 3>::zeros([1, 10, 1280], &device);
        let (k, v) = attn.project_kv(enc);
        assert_eq!(k.dims(), [1, 10, 1280]);
        assert_eq!(v.dims(), [1, 10, 1280]);
    }

    #[test]
    fn test_forward_cached_shape() {
        let device = Default::default();
        let attn = MultiHeadAttention::<B>::new(1280, 20, &device);
        let q = burn::tensor::Tensor::<B, 3>::zeros([1, 1, 1280], &device);
        let k = burn::tensor::Tensor::<B, 3>::zeros([1, 5, 1280], &device);
        let v = burn::tensor::Tensor::<B, 3>::zeros([1, 5, 1280], &device);
        let (out, k_new, v_new) = attn.forward_cached(q, k, v);
        assert_eq!(out.dims(), [1, 1, 1280]);
        assert_eq!(k_new.dims(), [1, 6, 1280]);
        assert_eq!(v_new.dims(), [1, 6, 1280]);
    }
}
