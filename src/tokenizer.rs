use anyhow::Result;
use hf_hub::api::sync::Api;
use tokenizers::Tokenizer;

pub struct WhisperTokenizer {
    inner: Tokenizer,
    sot: u32,
    lang_pt: u32,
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

        let sot = inner.token_to_id("<|startoftranscript|>").unwrap_or(50258);
        let lang_pt = inner.token_to_id("<|pt|>").unwrap_or(50267);
        let transcribe = inner.token_to_id("<|transcribe|>").unwrap_or(50359);
        let no_timestamps = inner.token_to_id("<|notimestamps|>").unwrap_or(50363);

        eprintln!("[TOK] sot={sot} lang_pt={lang_pt} transcribe={transcribe} notimestamps={no_timestamps}");

        Ok(Self { inner, sot, lang_pt, transcribe, no_timestamps })
    }

    /// Initial prompt: [<|startoftranscript|>, <|pt|>, <|transcribe|>, <|notimestamps|>]
    pub fn initial_tokens(&self) -> Vec<u32> {
        vec![self.sot, self.lang_pt, self.transcribe, self.no_timestamps]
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
    fn test_decode_empty() {
        let tok = WhisperTokenizer::from_pretrained().expect("tokenizer");
        let text = tok.decode(&[]).expect("decode");
        assert_eq!(text, "");
    }
}
