use anyhow::Result;
use hf_hub::api::sync::Api;
use tokenizers::Tokenizer;

pub struct WhisperTokenizer {
    inner: Tokenizer,
    sot: u32,
    eot: u32,
    transcribe: u32,
    no_timestamps: u32,
}

impl WhisperTokenizer {
    pub fn from_pretrained() -> Result<Self> {
        let api = Api::new()?;
        let model = api.model("openai/whisper-large-v3-turbo".to_string());
        let path = model.get("tokenizer.json")?;
        let inner = Tokenizer::from_file(&path)
            .map_err(|e| anyhow::anyhow!("tokenizer load: {e}"))?;

        // Whisper special token IDs (fallback to known constants if not in vocab)
        let sot = inner.token_to_id("<|startoftranscript|>").unwrap_or(50258);
        let eot = inner.token_to_id("<|endoftext|>").unwrap_or(50257);
        let transcribe = inner.token_to_id("<|transcribe|>").unwrap_or(50359);
        let no_timestamps = inner.token_to_id("<|notimestamps|>").unwrap_or(50363);

        Ok(Self { inner, sot, eot, transcribe, no_timestamps })
    }

    pub fn sot_token(&self) -> u32 { self.sot }
    pub fn eot_token(&self) -> u32 { self.eot }
    pub fn transcribe_token(&self) -> u32 { self.transcribe }
    pub fn no_timestamps_token(&self) -> u32 { self.no_timestamps }

    /// Initial prompt tokens: [<|startoftranscript|>, <|transcribe|>, <|notimestamps|>]
    pub fn initial_tokens(&self) -> Vec<u32> {
        vec![self.sot, self.transcribe, self.no_timestamps]
    }

    /// Decode token IDs to text. Skips special tokens.
    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        self.inner
            .decode(tokens, true) // skip_special_tokens=true
            .map_err(|e| anyhow::anyhow!("decode: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_special_tokens_exist() {
        let tok = WhisperTokenizer::from_pretrained().expect("tokenizer");
        assert!(tok.sot_token() > 0);
        assert!(tok.eot_token() > 0);
        assert!(tok.transcribe_token() > 0);
    }

    #[test]
    fn test_decode_empty() {
        let tok = WhisperTokenizer::from_pretrained().expect("tokenizer");
        let text = tok.decode(&[]).expect("decode");
        assert_eq!(text, "");
    }
}
