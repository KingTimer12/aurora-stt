mod audio;
mod model;
mod tokenizer;
mod vad;

use burn::backend::Metal;
use burn::backend::wgpu::WgpuDevice;
use crossbeam_channel::bounded;
use std::sync::Arc;

use audio::capture::start_capture;
use model::{
    config::WhisperConfig, decoder::WhisperDecoder, encoder::WhisperEncoder,
    inference::WhisperInference, weights::WeightMap,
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
    let encoder = WhisperEncoder::<B>::new(&cfg, &device).load_from_weights(&weights, &device)?;

    eprintln!("Loading decoder weights...");
    let decoder = WhisperDecoder::<B>::new(&cfg, &device).load_from_weights(&weights, &device)?;

    let inference = Arc::new(WhisperInference::new(
        encoder, decoder, tokenizer, cfg, device,
    ));

    // ── Channel: VAD → inference ───────────────────────────────────────────
    let (chunk_tx, chunk_rx) = bounded::<Vec<f32>>(8);

    // ── Thread 1+2: capture + VAD ─────────────────────────────────────────
    let (capture_rx, stream) = start_capture()?;
    {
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
            let mut frame_count: u64 = 0;
            let mut max_prob_seen: f32 = 0.0;
            let mut speech_frames: u32 = 0;

            eprintln!("[DEBUG] VAD thread started, waiting for audio...");

            for samples in capture_rx {
                frame_count += 1;
                if frame_count == 1 {
                    eprintln!(
                        "[DEBUG] First audio frame received! samples={}",
                        samples.len()
                    );
                }

                pcm_hold.extend_from_slice(&samples);

                let use_energy_vad = std::env::var("ENERGY_VAD").is_ok();

                while pcm_hold.len() >= 512 {
                    let window: Vec<f32> = pcm_hold.drain(..512).collect();
                    let prob = if use_energy_vad {
                        let rms = (window.iter().map(|s| s * s).sum::<f32>() / window.len() as f32)
                            .sqrt();
                        if rms > 0.02 { 1.0 } else { 0.0 }
                    } else {
                        match vad.process_chunk(&window) {
                            Ok(p) => p,
                            Err(e) => {
                                eprintln!("[DEBUG] VAD error: {e}");
                                0.0
                            }
                        }
                    };

                    if prob > max_prob_seen {
                        max_prob_seen = prob;
                    }

                    // Print VAD stats every 2 seconds
                    // if last_debug.elapsed().as_secs() >= 2 {
                    //     let rms = (window.iter().map(|s| s * s).sum::<f32>() / window.len() as f32).sqrt();
                    //     let peak = window.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
                    //     eprintln!(
                    //         "[DEBUG] frames={frame_count} | VAD prob={prob:.3} | max_prob={max_prob_seen:.3} | RMS={rms:.4} | peak={peak:.4} | speech_buf={}ms",
                    //         speech_buf.len() * 1000 / 16_000
                    //     );
                    //     last_debug = std::time::Instant::now();
                    // }

                    if prob > 0.5 {
                        if speech_frames == 0 {
                            eprintln!("[DEBUG] Speech START detected (prob={prob:.3})");
                        }
                        speech_frames += 1;
                        speech_buf.extend_from_slice(&window);
                        silence_frames = 0;
                    } else {
                        silence_frames += 1;
                        if silence_frames > 50 {
                            let calc_ms = speech_buf.len() * 1000 / 16_000;
                            if calc_ms > 3000 {
                                eprintln!("[DEBUG] Speech END — accumulated {}ms", calc_ms);
                                let rms = (speech_buf.iter().map(|s| s * s).sum::<f32>()
                                    / speech_buf.len() as f32)
                                    .sqrt();
                                if rms >= 0.008 {
                                    eprintln!(
                                        "[DEBUG] Sending chunk to inference: {}ms rms={rms:.4}",
                                        speech_buf.len() * 1000 / 16_000
                                    );
                                    let _ = chunk_tx.send(std::mem::take(&mut speech_buf));
                                } else {
                                    eprintln!("[DEBUG] Discarded low-energy chunk: rms={rms:.4}");
                                    speech_buf.clear();
                                }
                            } else {
                                if !speech_buf.is_empty() {
                                    eprintln!(
                                        "[DEBUG] Discarded short speech_buf: {}ms (< 1s)",
                                        speech_buf.len() * 1000 / 16_000
                                    );
                                }
                                speech_buf.clear();
                            }

                            speech_frames = 0;
                            silence_frames = 0;
                            vad.reset();
                        }
                    }

                    if speech_buf.len() >= 480_000 {
                        eprintln!("[DEBUG] Max buffer (30s) — forcing send");
                        let _ = chunk_tx.send(std::mem::take(&mut speech_buf));
                        vad.reset();
                        speech_frames = 0;
                        silence_frames = 0;
                    }
                }
            }

            eprintln!("[DEBUG] VAD thread exiting — capture_rx closed");
        });
    }

    let _stream = stream; // !Send — must live on main thread

    // ── Thread 3: Inference (main thread) ─────────────────────────────────
    eprintln!("Listening... (Ctrl+C to stop)");
    for audio_chunk in chunk_rx {
        eprintln!(
            "[DEBUG] Inference got chunk: {}ms ({} samples)",
            audio_chunk.len() * 1000 / 16_000,
            audio_chunk.len()
        );
        match inference.transcribe(&audio_chunk) {
            Ok(text) if !text.trim().is_empty() => println!("{}", text.trim()),
            Ok(text) => eprintln!("[DEBUG] Inference returned empty: {:?}", text),
            Err(e) => eprintln!("inference error: {e}"),
        }
    }

    Ok(())
}
