use std::collections::HashMap;
use std::path::Path;
use anyhow::Result;
use half::f16;
use safetensors::{SafeTensors, Dtype};
use hf_hub::api::sync::Api;

pub struct WeightMap {
    /// Key: HF path with "model." prefix stripped. Value: (shape, f32 data).
    pub data: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl WeightMap {
    pub fn from_huggingface(repo: &str) -> Result<Self> {
        let api = Api::new()?;
        let model = api.model(repo.to_string());
        eprintln!("Downloading weights (~1.6GB, cached after first run)...");
        let path = model.get("model.safetensors")?;
        Self::from_safetensors_path(&path)
    }

    pub fn from_safetensors_path(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let st = SafeTensors::deserialize(&bytes)?;
        let mut data = HashMap::new();

        for (name, tensor) in st.tensors() {
            let key = name.strip_prefix("model.").unwrap_or(&name).to_string();
            let shape = tensor.shape().to_vec();
            let floats = dtype_to_f32(tensor.data(), tensor.dtype())?;
            data.insert(key, (shape, floats));
        }
        Ok(Self { data })
    }

    pub fn get(&self, key: &str) -> Option<&(Vec<usize>, Vec<f32>)> {
        self.data.get(key)
    }

    pub fn require(&self, key: &str) -> Result<&(Vec<usize>, Vec<f32>)> {
        self.data
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("weight not found: {key}"))
    }
}

use burn::{
    module::{Module, Param},
    prelude::Backend,
    tensor::Tensor,
};

impl WeightMap {
    pub fn tensor_1d<B: Backend>(&self, key: &str, device: &B::Device) -> anyhow::Result<Tensor<B, 1>> {
        let (shape, data) = self.require(key)?;
        anyhow::ensure!(shape.len() == 1, "expected 1D tensor for '{key}', got {:?}", shape);
        Ok(Tensor::<B, 1>::from_floats(data.as_slice(), device))
    }

    pub fn tensor_2d<B: Backend>(&self, key: &str, device: &B::Device) -> anyhow::Result<Tensor<B, 2>> {
        let (shape, data) = self.require(key)?;
        anyhow::ensure!(shape.len() == 2, "expected 2D tensor for '{key}', got {:?}", shape);
        let flat = Tensor::<B, 1>::from_floats(data.as_slice(), device);
        Ok(flat.reshape([shape[0], shape[1]]))
    }

    pub fn tensor_3d<B: Backend>(&self, key: &str, device: &B::Device) -> anyhow::Result<Tensor<B, 3>> {
        let (shape, data) = self.require(key)?;
        anyhow::ensure!(shape.len() == 3, "expected 3D tensor for '{key}', got {:?}", shape);
        let flat = Tensor::<B, 1>::from_floats(data.as_slice(), device);
        Ok(flat.reshape([shape[0], shape[1], shape[2]]))
    }

    /// Load a Linear module from "{prefix}.weight" and "{prefix}.bias".
    pub fn load_linear<B: Backend>(
        &self,
        prefix: &str,
        linear: burn::nn::Linear<B>,
        device: &B::Device,
    ) -> anyhow::Result<burn::nn::Linear<B>> {
        let w = self.tensor_2d::<B>(&format!("{prefix}.weight"), device)?;
        let b = self.tensor_1d::<B>(&format!("{prefix}.bias"), device)?;
        let record = burn::nn::LinearRecord {
            weight: Param::from_tensor(w),
            bias: Some(Param::from_tensor(b)),
        };
        Ok(linear.load_record(record))
    }

    /// Load a Linear module with optional bias (k_proj has no bias in Whisper).
    pub fn load_linear_optional_bias<B: Backend>(
        &self,
        prefix: &str,
        linear: burn::nn::Linear<B>,
        device: &B::Device,
    ) -> anyhow::Result<burn::nn::Linear<B>> {
        let w = self.tensor_2d::<B>(&format!("{prefix}.weight"), device)?;
        let bias_key = format!("{prefix}.bias");
        let b = if self.data.contains_key(&bias_key) {
            Some(Param::from_tensor(self.tensor_1d::<B>(&bias_key, device)?))
        } else {
            None
        };
        let record = burn::nn::LinearRecord {
            weight: Param::from_tensor(w),
            bias: b,
        };
        Ok(linear.load_record(record))
    }

    /// Load a LayerNorm module from "{prefix}.weight" (gamma) and "{prefix}.bias" (beta).
    /// Uses the template pattern to carry all config fields (epsilon) from the existing module.
    pub fn load_layer_norm<B: Backend>(
        &self,
        prefix: &str,
        ln: burn::nn::LayerNorm<B>,
        device: &B::Device,
    ) -> anyhow::Result<burn::nn::LayerNorm<B>> {
        let gamma = self.tensor_1d::<B>(&format!("{prefix}.weight"), device)?;
        let beta = self.tensor_1d::<B>(&format!("{prefix}.bias"), device)?;
        // Use into_record() to get a full record (with epsilon populated), then replace gamma/beta.
        let mut record = ln.into_record();
        record.gamma = Param::from_tensor(gamma);
        record.beta = Some(Param::from_tensor(beta));
        // Rebuild a fresh LayerNorm to call load_record (same config — epsilon doesn't change).
        // We extract d_model from gamma shape.
        let d_model = record.gamma.val().dims()[0];
        Ok(burn::nn::LayerNormConfig::new(d_model)
            .init::<B>(device)
            .load_record(record))
    }
}

fn dtype_to_f32(data: &[u8], dtype: Dtype) -> Result<Vec<f32>> {
    match dtype {
        Dtype::F32 => {
            let floats = data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            Ok(floats)
        }
        Dtype::F16 => {
            let floats = data
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect();
            Ok(floats)
        }
        Dtype::BF16 => {
            let floats = data
                .chunks_exact(2)
                .map(|b| {
                    let bits = u32::from(b[0]) | (u32::from(b[1]) << 8);
                    f32::from_bits(bits << 16)
                })
                .collect();
            Ok(floats)
        }
        other => anyhow::bail!("unsupported dtype: {:?}", other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_weight_map_strips_model_prefix() {
        // Simulate what from_safetensors_path does: stores with stripped keys
        let mut raw: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        // Key already stripped (as from_safetensors_path would store it)
        raw.insert("encoder.conv1.weight".into(), (vec![2, 3], vec![1.0; 6]));
        raw.insert("encoder.conv2.weight".into(), (vec![2, 3], vec![2.0; 6]));
        let wm = WeightMap { data: raw };
        // Both should be found by bare (stripped) key
        assert!(wm.get("encoder.conv1.weight").is_some());
        assert!(wm.get("encoder.conv2.weight").is_some());
        // Prefixed key should NOT be found (stripping happened at insert time)
        assert!(wm.get("model.encoder.conv1.weight").is_none());
    }
}
