//! Lock-free-friendly PCM 16-bit WAV writer for recording Rustaloid voice output.

use crate::config::app_data_root;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;

pub fn recordings_dir() -> PathBuf {
    let dir = app_data_root().join("recordings");
    let _ = fs::create_dir_all(&dir);
    dir
}

pub struct WavRecorder {
    writer: BufWriter<File>,
    pub path: PathBuf,
    pub sample_rate: u32,
    pub samples_written: u64,
}

impl WavRecorder {
    pub fn create(sample_rate: u32) -> Result<Self, String> {
        let dir = recordings_dir();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let path = dir.join(format!("rustaloid_{ts}.wav"));
        let file = File::create(&path).map_err(|e| format!("Failed to create WAV file: {e}"))?;
        let mut writer = BufWriter::with_capacity(64 * 1024, file);

        // Write placeholder 44-byte mono 16-bit PCM WAV header
        Self::write_header(&mut writer, sample_rate, 0)?;

        Ok(Self {
            writer,
            path,
            sample_rate,
            samples_written: 0,
        })
    }

    fn write_header<W: Write>(w: &mut W, sample_rate: u32, data_bytes: u32) -> Result<(), String> {
        let channels: u16 = 1;
        let bits_per_sample: u16 = 16;
        let byte_rate: u32 = sample_rate * (channels as u32) * (bits_per_sample as u32 / 8);
        let block_align: u16 = channels * (bits_per_sample / 8);
        let riff_size: u32 = 36u32.saturating_add(data_bytes);

        w.write_all(b"RIFF").map_err(|e| e.to_string())?;
        w.write_all(&riff_size.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"WAVEfmt ").map_err(|e| e.to_string())?;
        w.write_all(&16u32.to_le_bytes()).map_err(|e| e.to_string())?; // PCM fmt chunk size
        w.write_all(&1u16.to_le_bytes()).map_err(|e| e.to_string())?; // AudioFormat = 1 (PCM)
        w.write_all(&channels.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&sample_rate.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&byte_rate.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&block_align.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&bits_per_sample.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"data").map_err(|e| e.to_string())?;
        w.write_all(&data_bytes.to_le_bytes()).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn push_samples(&mut self, samples: &[f32]) {
        for &s in samples {
            let pcm = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            let _ = self.writer.write_all(&pcm.to_le_bytes());
        }
        self.samples_written += samples.len() as u64;
    }

    pub fn duration_secs(&self) -> f32 {
        self.samples_written as f32 / self.sample_rate.max(1) as f32
    }

    pub fn finalize(mut self) -> Result<String, String> {
        let data_bytes = (self.samples_written * 2).min(u32::MAX as u64) as u32;
        self.writer.flush().map_err(|e| e.to_string())?;
        self.writer
            .seek(SeekFrom::Start(0))
            .map_err(|e| e.to_string())?;
        Self::write_header(&mut self.writer, self.sample_rate, data_bytes)?;
        self.writer.flush().map_err(|e| e.to_string())?;
        Ok(self.path.to_string_lossy().to_string())
    }
}
