use anyhow::Result;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::Sample;
use crossbeam_channel::{bounded, Receiver, Sender};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};

const TARGET_RATE: u32 = 16_000;
const CHANNEL_CAPACITY: usize = 256;

pub fn start_capture() -> Result<(Receiver<Vec<f32>>, cpal::Stream)> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| anyhow::anyhow!("no input device"))?;
    eprintln!("[DEBUG] Input device: {}", device.name().unwrap_or_else(|_| "unknown".into()));
    let config = device.default_input_config()?;
    let sample_rate = config.sample_rate().0;
    let channels = config.channels() as usize;
    eprintln!("[DEBUG] Audio config: {}Hz | {} ch | {:?}", sample_rate, channels, config.sample_format());

    let (tx, rx) = bounded(CHANNEL_CAPACITY);

    let stream = match config.sample_format() {
        cpal::SampleFormat::F32 => {
            build_stream::<f32>(&device, &config.into(), tx, sample_rate, channels)?
        }
        cpal::SampleFormat::I16 => {
            build_stream::<i16>(&device, &config.into(), tx, sample_rate, channels)?
        }
        cpal::SampleFormat::U16 => {
            build_stream::<u16>(&device, &config.into(), tx, sample_rate, channels)?
        }
        _ => anyhow::bail!("unsupported sample format"),
    };
    stream.play()?;
    Ok((rx, stream))
}

fn build_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    tx: Sender<Vec<f32>>,
    native_rate: u32,
    channels: usize,
) -> Result<cpal::Stream>
where
    T: cpal::Sample + cpal::SizedSample,
    f32: cpal::FromSample<T>,
{
    let needs_resample = native_rate != TARGET_RATE;
    let mut resampler = if needs_resample {
        Some(build_resampler(native_rate)?)
    } else {
        None
    };

    // SincFixedIn requires exactly input_frames_next() samples per call.
    // Buffer here and drain in fixed-size chunks to avoid silent Err returns.
    let mut resample_buf: Vec<f32> = Vec::new();

    let stream = device.build_input_stream(
        config,
        move |data: &[T], _| {
            // Mix to mono, convert to f32
            let mono: Vec<f32> = data
                .chunks(channels)
                .map(|frame| {
                    frame
                        .iter()
                        .map(|s| f32::from_sample(*s))
                        .sum::<f32>()
                        / channels as f32
                })
                .collect();

            if let Some(ref mut r) = resampler {
                resample_buf.extend_from_slice(&mono);
                loop {
                    let needed = r.input_frames_next();
                    if resample_buf.len() < needed {
                        break;
                    }
                    let chunk: Vec<f32> = resample_buf.drain(..needed).collect();
                    match r.process(&[chunk], None) {
                        Ok(out) => {
                            let samples = out.into_iter().next().unwrap_or_default();
                            let _ = tx.try_send(samples);
                        }
                        Err(e) => eprintln!("[DEBUG] resample error: {e}"),
                    }
                }
            } else {
                let _ = tx.try_send(mono);
            }
        },
        |err| eprintln!("audio stream error: {err}"),
        None,
    )?;
    Ok(stream)
}

fn build_resampler(native_rate: u32) -> Result<SincFixedIn<f32>> {
    Ok(SincFixedIn::new(
        TARGET_RATE as f64 / native_rate as f64,
        2.0,
        SincInterpolationParameters {
            sinc_len: 256,
            f_cutoff: 0.95,
            interpolation: SincInterpolationType::Linear,
            oversampling_factor: 256,
            window: WindowFunction::BlackmanHarris2,
        },
        1024,
        1, // mono
    )?)
}
