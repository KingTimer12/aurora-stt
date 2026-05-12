use burn::{
    module::Module,
    nn::{Linear, LinearConfig},
    prelude::Backend,
    tensor::{activation, Tensor},
};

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
}
