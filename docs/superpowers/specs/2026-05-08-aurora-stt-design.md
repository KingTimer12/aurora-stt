# aurora-stt Design Spec
**Date:** 2026-05-08  
**Model:** whisper-large-v3-turbo  
**Framework:** Burn 0.21 (Metal backend, Apple Silicon)

---

## Overview

Real-time CLI speech-to-text. Captures microphone audio, uses Silero VAD to detect speech segments, runs whisper-large-v3-turbo inference via Burn 0.21 on Metal, prints transcribed text to stdout.

---

## Pipeline

```
Mic (cpal)
    │  raw PCM f32, 16kHz, mono
    ▼
VAD (Silero v5 via ort)
    │  512-sample windows → speech/silence probability
    │  accumulates until 640ms silence or 30s max
    ▼
MEL Spectrogram (CPU, rustfft)
    │  128 filters, n_fft=400, hop=160
    │  pad/trim to 30s → Tensor [1, 128, 3000]
    ▼
Whisper Encoder (Burn 0.21 Metal)
    │  Conv1d x2 → 32x TransformerEncoder blocks
    │  → [1, 1500, 1280]
    ▼
Whisper Decoder (Burn 0.21 Metal)
    │  4x MaskedAttn + CrossAttn + FFN
    │  greedy decode loop → token ids
    ▼
Tokenizer (tokenizers crate, BPE)
    ▼
stdout: transcribed text
```

**Thread model:**
- Thread 1 (cpal callback): PCM → crossbeam ring buffer, lock-free
- Thread 2 (VAD loop): consumes buffer, detects speech, sends chunks via channel
- Thread 3 (inference, dedicated): MEL → Burn → decode → print

Burn Metal is not thread-safe across threads — inference stays in one dedicated thread.

---

## Model Architecture: whisper-large-v3-turbo

| Parameter | Value |
|-----------|-------|
| d_model | 1280 |
| encoder_layers | 32 |
| decoder_layers | 4 (key diff vs large-v3) |
| num_heads | 20 |
| vocab_size | 51,866 |
| n_mels | 128 |
| max_source_positions | 1500 |
| max_target_positions | 448 |

The 4-layer decoder (vs 32 in large-v3) makes turbo ~2-3x faster at inference with minimal accuracy loss.

---

## Module Structure

```
src/
├── main.rs              # CLI entry, arg parse, thread orchestration
├── audio/
│   ├── capture.rs       # cpal stream → crossbeam ring buffer
│   └── mel.rs           # MEL spectrogram: pad, STFT, mel filters, log-norm
├── vad/
│   └── silero.rs        # ort session Silero v5, 512-sample windows
├── model/
│   ├── config.rs        # WhisperConfig struct (all dims as constants)
│   ├── encoder.rs       # Conv1d x2 + 32x TransformerEncoderBlock
│   ├── decoder.rs       # 4x TransformerDecoderBlock + greedy decode loop
│   ├── attention.rs     # MultiHeadAttention (shared by encoder + decoder)
│   └── weights.rs       # hf-hub download + safetensors → Burn record
└── tokenizer.rs         # tokenizers crate BPE wrapper
```

---

## Dependencies

| Crate | Version | Purpose |
|-------|---------|---------|
| `burn` | 0.21 | Tensors + Metal backend (CubeK) |
| `burn-import` | 0.21 | Safetensors → Burn record |
| `ort` | 2.x | Silero VAD ONNX runtime |
| `cpal` | 0.15 | Microphone capture |
| `tokenizers` | 0.19 | HuggingFace BPE tokenizer |
| `hf-hub` | 0.3 | Auto-download model weights |
| `crossbeam-channel` | 0.5 | Lock-free PCM→VAD→inference channel |
| `rustfft` | 6.x | STFT for MEL spectrogram |
| `rubato` | 0.15 | Resample input if not 16kHz |
| `thiserror` | 2.x | Typed error enum |
| `anyhow` | 1.x | Top-level error propagation |

---

## Weight Loading

On first run, `hf-hub` downloads from `openai/whisper-large-v3-turbo`:
- `model.safetensors` (~1.6GB) → cached at `~/.cache/huggingface/`
- `tokenizer.json`, `vocab.json`

HF weight names (e.g. `encoder.layers.0.self_attn.q_proj.weight`) map directly to Burn `#[derive(Module)]` struct fields via `SafetensorsFileRecorder`. No offline conversion needed.

Model loaded once via `OnceLock<WhisperModel<MetalBackend>>`.

---

## VAD Logic

Silero v5 ONNX model, 512-sample fixed windows (32ms at 16kHz):

```
State:
  speech_buffer: Vec<f32>   // accumulates active speech
  silence_frames: u32

Per window:
  prob = silero.run(512 samples)   // ~1ms via ort
  if prob > 0.5:
    speech_buffer.extend(window)
    silence_frames = 0
  else:
    silence_frames += 1
    if silence_frames > 20:        // 640ms silence = utterance end
      if speech_buffer.len() > 16000:  // minimum 1s of speech
        tx.send(speech_buffer)
      speech_buffer.clear()
      silence_frames = 0

Hard cap: if speech_buffer > 480_000 samples (30s), force send.
```

---

## MEL Spectrogram

Runs on CPU — small enough that GPU overhead would dominate.

```
Config:
  sample_rate: 16_000
  n_fft: 400        (25ms window)
  hop_length: 160   (10ms hop)
  n_mels: 128
  chunk_length: 30s → 3000 mel frames

Steps:
  1. Pad/trim PCM to 480_000 samples
  2. STFT with Hann window, FFT 400pt → power spectrum [201, 3000]
  3. Apply mel filterbank matrix 128×201 (pre-computed, OnceLock)
  4. Log mel: log10(max(mel, 1e-10))
  5. Normalize: (mel_log - mel_log.max()) / 4.0 + 1.0  ← exact OpenAI formula
  6. Move to Metal device as Tensor [1, 128, 3000]
```

STFT via `rustfft`. Mel filter matrix computed once at startup.

---

## Error Handling

```rust
#[derive(Debug, thiserror::Error)]
enum SttError {
    #[error("audio device: {0}")]  AudioDevice(#[from] cpal::DevicesError),
    #[error("vad: {0}")]           Vad(#[from] ort::Error),
    #[error("weights: {0}")]       Weights(#[from] hf_hub::api::sync::ApiError),
    #[error("inference: {0}")]     Inference(String),
}
```

- `main` returns `anyhow::Result<()>` — fatal errors print and exit
- VAD/inference errors: log to stderr + continue (audio capture unaffected)
- Weight download: progress message "Downloading model (~1.6GB)..." on first run

---

## Non-Goals

- Timestamps / word-level alignment
- Language detection UI (passes `<|transcribe|>` token, auto-detects)
- File transcription (streaming only)
- NVIDIA CUDA support (Metal only for now)
