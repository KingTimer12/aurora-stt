use thiserror::Error;

#[derive(Debug, Error)]
pub enum SttError {
    #[error("audio device: {0}")]
    AudioDevice(String),
    #[error("vad: {0}")]
    Vad(#[from] ort::Error),
    #[error("weights download: {0}")]
    Weights(String),
    #[error("inference: {0}")]
    Inference(String),
    #[error("tokenizer: {0}")]
    Tokenizer(String),
}

pub use anyhow::{Context, Result, anyhow};
