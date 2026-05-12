use burn::{prelude::Backend, tensor::Tensor};

/// KV cache for a single utterance decode session.
/// Stores projected Key and Value tensors per decoder layer.
/// Self-attention KV grows each step; cross-attention KV is fixed.
pub struct KvCache<B: Backend> {
    /// Per-layer self-attention KV: [B, T_cached, D]
    self_k: Vec<Option<Tensor<B, 3>>>,
    self_v: Vec<Option<Tensor<B, 3>>>,
    /// Per-layer cross-attention KV: [B, T_enc, D] — set once from encoder output
    cross_k: Vec<Option<Tensor<B, 3>>>,
    cross_v: Vec<Option<Tensor<B, 3>>>,
}

impl<B: Backend> KvCache<B> {
    /// Create empty cache for `n_layers` decoder layers.
    pub fn new(n_layers: usize, _num_heads: usize, _head_dim: usize) -> Self {
        Self {
            self_k: vec![None; n_layers],
            self_v: vec![None; n_layers],
            cross_k: vec![None; n_layers],
            cross_v: vec![None; n_layers],
        }
    }

    /// Get self-attention KV for layer `i`. Returns None until first prefill.
    pub fn self_k(&self, layer: usize) -> Option<(&Tensor<B, 3>, &Tensor<B, 3>)> {
        match (&self.self_k[layer], &self.self_v[layer]) {
            (Some(k), Some(v)) => Some((k, v)),
            _ => None,
        }
    }

    /// Get cross-attention KV for layer `i`. Returns None until encoder KV initialized.
    pub fn cross_k(&self, layer: usize) -> Option<(&Tensor<B, 3>, &Tensor<B, 3>)> {
        match (&self.cross_k[layer], &self.cross_v[layer]) {
            (Some(k), Some(v)) => Some((k, v)),
            _ => None,
        }
    }

    /// Set self-attention KV for layer `i` (called during prefill).
    pub fn set_self(&mut self, layer: usize, k: Tensor<B, 3>, v: Tensor<B, 3>) {
        self.self_k[layer] = Some(k);
        self.self_v[layer] = Some(v);
    }

    /// Append one step's K,V to the self-attention cache (called each decode step).
    pub fn append_self(&mut self, layer: usize, k_new: Tensor<B, 3>, v_new: Tensor<B, 3>) {
        let k = match self.self_k[layer].take() {
            Some(existing) => Tensor::cat(vec![existing, k_new], 1),
            None => k_new,
        };
        let v = match self.self_v[layer].take() {
            Some(existing) => Tensor::cat(vec![existing, v_new], 1),
            None => v_new,
        };
        self.self_k[layer] = Some(k);
        self.self_v[layer] = Some(v);
    }

    /// Set cross-attention KV for layer `i` (called once after encoding).
    pub fn set_cross(&mut self, layer: usize, k: Tensor<B, 3>, v: Tensor<B, 3>) {
        self.cross_k[layer] = Some(k);
        self.cross_v[layer] = Some(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    type B = NdArray;

    #[test]
    fn test_kv_cache_init_empty() {
        let cache = KvCache::<B>::new(4, 20, 64); // 4 layers, 20 heads, 64 head_dim
        assert!(cache.self_k(0).is_none());
        assert!(cache.cross_k(0).is_none());
    }

    #[test]
    fn test_kv_cache_append_self() {
        let device = Default::default();
        let mut cache = KvCache::<B>::new(1, 1, 4);

        // [B=1, T=3, H*hd=4]
        let k1 = burn::tensor::Tensor::<B, 3>::zeros([1, 3, 4], &device);
        let v1 = burn::tensor::Tensor::<B, 3>::zeros([1, 3, 4], &device);
        cache.set_self(0, k1, v1);

        let k2 = burn::tensor::Tensor::<B, 3>::ones([1, 1, 4], &device);
        let v2 = burn::tensor::Tensor::<B, 3>::ones([1, 1, 4], &device);
        cache.append_self(0, k2, v2);

        let (k, _) = cache.self_k(0).unwrap();
        assert_eq!(k.dims(), [1, 4, 4]); // 3+1 = 4 tokens
    }
}
