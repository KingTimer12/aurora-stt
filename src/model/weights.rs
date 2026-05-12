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
        // Try stripped key first, then fall back to "model."-prefixed key.
        self.data.get(key).or_else(|| {
            let prefixed = format!("model.{key}");
            self.data.get(prefixed.as_str())
        })
    }

    pub fn require(&self, key: &str) -> Result<&(Vec<usize>, Vec<f32>)> {
        self.data
            .get(key)
            .ok_or_else(|| anyhow::anyhow!("weight not found: {key}"))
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
        let mut raw: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        raw.insert("model.encoder.conv1.weight".into(), (vec![2, 3], vec![1.0; 6]));
        raw.insert("encoder.conv2.weight".into(), (vec![2, 3], vec![2.0; 6]));
        let wm = WeightMap { data: raw };
        assert!(wm.get("encoder.conv1.weight").is_some());
        assert!(wm.get("encoder.conv2.weight").is_some());
    }
}
