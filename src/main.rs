mod audio;
mod error;
mod model;
mod tokenizer;
mod vad;

use std::sync::Arc;
use burn::backend::Metal;
use burn::backend::wgpu::WgpuDevice;
use crossbeam_channel::bounded;

use audio::capture::start_capture;
use model::{
    config::WhisperConfig,
    encoder::WhisperEncoder,
    decoder::WhisperDecoder,
    inference::WhisperInference,
    weights::WeightMap,
};
use tokenizer::WhisperTokenizer;
use vad::silero::SileroVad;

type B = Metal;

fn main() -> anyhow::Result<()> {
    eprintln!("aurora-stt | whisper-large-v3-turbo | Metal");

    let weights = WeightMap::from_huggingface("openai/whisper-large-v3-turbo")?;
    let tokenizer = WhisperTokenizer::from_pretrained()?;
    let cfg = WhisperConfig::large_v3_turbo();

    let device = WgpuDevice::default();

    eprintln!("Loading encoder weights...");
    let encoder = WhisperEncoder::<B>::new(&cfg, &device)
        .load_from_weights(&weights, &device)?;

    eprintln!("Loading decoder weights...");
    let decoder = WhisperDecoder::<B>::new(&cfg, &device)
        .load_from_weights(&weights, &device)?;

    let inference = Arc::new(WhisperInference::new(
        encoder, decoder, tokenizer, cfg, device,
    ));

    // ── Channel: VAD → inference ───────────────────────────────────────────
    let (chunk_tx, chunk_rx) = bounded::<Vec<f32>>(8);

    // ── Thread 1+2: capture + VAD ─────────────────────────────────────────
    {
        // mantém stream vivo
        let (capture_rx, stream) = start_capture()?;
        
        // impede warning de variável não usada
        let _keep_stream_alive = stream;
        
        std::thread::spawn(move || {
            let mut vad = match SileroVad::new() {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("VAD init failed: {e}");
                    return;
                }
            };
        
            let mut speech_buf: Vec<f32> = Vec::with_capacity(480_000);
            let mut silence_frames: u32 = 0;
            let mut pcm_hold: Vec<f32> = Vec::new();
        
            for samples in capture_rx {
                pcm_hold.extend_from_slice(&samples);
        
                while pcm_hold.len() >= 512 {
                    let window: Vec<f32> = pcm_hold.drain(..512).collect();
                    let prob = vad.process_chunk(&window).unwrap_or(0.0);
        
                    if prob > 0.5 {
                        speech_buf.extend_from_slice(&window);
                        silence_frames = 0;
                    } else {
                        silence_frames += 1;
        
                        if silence_frames > 20 {
                            if speech_buf.len() > 16_000 {
                                let _ = chunk_tx.send(std::mem::take(&mut speech_buf));
                            } else {
                                speech_buf.clear();
                            }
        
                            silence_frames = 0;
                            vad.reset();
                        }
                    }
        
                    if speech_buf.len() >= 480_000 {
                        let _ = chunk_tx.send(std::mem::take(&mut speech_buf));
                        vad.reset();
                        silence_frames = 0;
                    }
                }
            }
        });
    }

    // ── Thread 3: Inference (main thread) ─────────────────────────────────
    eprintln!("Listening... (Ctrl+C to stop)");
    for audio_chunk in chunk_rx {
        match inference.transcribe(&audio_chunk) {
            Ok(text) if !text.trim().is_empty() => println!("{}", text.trim()),
            Ok(_) => {}
            Err(e) => eprintln!("inference error: {e}"),
        }
    }

    Ok(())
}
