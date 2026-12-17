use crate::fla::parse_fla_file;
use anyhow::{bail, Result};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use serde::{Deserialize, Serialize};
use sevenz_rust::{SevenZArchiveEntry, SevenZWriter};
use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::process::Command;

pub const MAGIC: &[u8; 5] = b"TVEC\x07";

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TvecManifest {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub bg_rgba: [u8; 4],
    pub scenes: Vec<SceneEntry>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SceneEntry {
    pub id: String,
    pub start_frame: u64,
    pub frame_count: u64,
    pub byte_offset: u64,
    pub byte_length: u64,
    pub has_audio: bool,
    pub audio_offset_samples: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BitmapAsset {
    pub id: u32,
    pub width: u32,
    pub height: u32,
    pub rgba_bytes: Vec<u8>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TextAsset {
    pub id: u32,
    pub text: String,
    pub font_face: String,
    pub size: f32,
    pub rgba: [u8; 4],
    pub bold: bool,
    pub italic: bool,
    pub align: u8,
    pub width: f64,
    pub line_spacing: f32,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendOp {
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Add,
    Subtract,
    Invert,
    Alpha,
    Erase,
    Layer,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub enum FilterSpec {
    DropShadow {
        dx: f64,
        dy: f64,
        blur: f64,
        rgba: [u8; 4],
    },
    Glow {
        blur: f64,
        rgba: [u8; 4],
    },
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub enum RenderCmd {
    PushLayer {
        blend: BlendOp,
        alpha: f32,
        mask_shapes: Vec<(u32, [f64; 6])>,
    },
    PopLayer,
    DrawShape {
        symbol_id: u32,
        bitmap_id: Option<u32>,
        matrix: [f64; 6],
        alpha: f32,
        tint_rgba: Option<[u8; 4]>,
        tint_amount: f32,
    },
    DrawText {
        text_id: u32,
        matrix: [f64; 6],
        alpha: f32,
        tint_rgba: Option<[u8; 4]>,
        tint_amount: f32,
    },
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SceneData {
    pub symbols: Vec<VectorSymbol>,
    pub bitmaps: Vec<BitmapAsset>,
    pub texts: Vec<TextAsset>,
    pub frame_runs: Vec<RleFrameRun>,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct RleFrameRun {
    pub count: u64,
    pub cmds: Vec<RenderCmd>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct GradientStop {
    pub ratio: f32,
    pub rgba: [u8; 4],
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub enum Paint {
    Linear {
        stops: Vec<GradientStop>,
        matrix: [f64; 6],
    },
    Radial {
        stops: Vec<GradientStop>,
        matrix: [f64; 6],
        focal_ratio: f32,
    },
    Bitmap {
        matrix: [f64; 6],
    },
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct VectorSymbol {
    pub id: u32,
    pub svg_path: String,
    pub fill_rgba: [u8; 4],
    pub paint: Option<Paint>,
    pub stroke_width: Option<f64>,
    pub bitmap_id: Option<u32>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct FrameState {
    pub cmds: Vec<RenderCmd>,
}

pub struct AudioCue {
    pub start_frame: usize,
    pub max_frames: Option<usize>,
    pub in_seconds: f64,
    pub out_seconds: Option<f64>,
    pub envelope: Vec<(f64, f32, f32)>,
    pub raw_bytes: Vec<u8>,
}

pub struct ParsedScene {
    pub id: String,
    pub symbols: Vec<VectorSymbol>,
    pub bitmaps: Vec<BitmapAsset>,
    pub texts: Vec<TextAsset>,
    pub frames: Vec<FrameState>,
    pub audio_cues: Vec<AudioCue>,
}

pub fn rle_encode_frames(frames: &[FrameState]) -> Vec<RleFrameRun> {
    let mut runs: Vec<RleFrameRun> = Vec::new();
    for frame in frames {
        if let Some(last) = runs.last_mut() {
            if last.cmds == frame.cmds {
                last.count += 1;
                continue;
            }
        }
        runs.push(RleFrameRun {
            count: 1,
            cmds: frame.cmds.clone(),
        });
    }
    runs
}

pub fn lookup_rle_frame(runs: &[RleFrameRun], target_frame: u64) -> Option<&[RenderCmd]> {
    let mut acc: u64 = 0;
    for run in runs {
        let end = acc + run.count;
        if target_frame < end {
            return Some(&run.cmds);
        }
        acc = end;
    }
    None
}

pub fn trim_scene_audio_xor(samples: &[f32], channels: usize) -> (Vec<f32>, u64, bool) {
    let frame_stride = channels.max(1);
    let total_audio_frames = samples.len() / frame_stride;

    let first_non_zero = (0..total_audio_frames).find(|&f| {
        (0..frame_stride).any(|c| samples[f * frame_stride + c] != 0.0)
    });

    let last_non_zero = (0..total_audio_frames).rev().find(|&f| {
        (0..frame_stride).any(|c| samples[f * frame_stride + c] != 0.0)
    });

    match (first_non_zero, last_non_zero) {
        (None, None) => (Vec::new(), 0, false),
        (Some(first), Some(last)) => {
            let nothing_before = first > 0;
            let nothing_after = last + 1 < total_audio_frames;

            if nothing_before ^ nothing_after {
                let start = if nothing_before { first } else { 0 };
                let end = if nothing_after { last + 1 } else { total_audio_frames };
                let sliced = samples[start * frame_stride..end * frame_stride].to_vec();
                (sliced, start as u64, true)
            } else {
                (samples.to_vec(), 0, true)
            }
        }
        _ => unreachable!(),
    }
}

fn decode_audio_to_48k_stereo(raw_audio: &[u8]) -> Result<Vec<f32>> {
    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let tmp_in = tmp_dir.join(format!("tvec_cue_in_{}.bin", pid));
    let tmp_wav = tmp_dir.join(format!("tvec_cue_out_{}.wav", pid));

    fs::write(&tmp_in, raw_audio)?;

    let status = Command::new(find_ffmpeg())
        .args([
            "-y",
            "-loglevel",
            "error",
            "-i",
            tmp_in.to_str().unwrap(),
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            tmp_wav.to_str().unwrap(),
        ])
        .status()?;

    let _ = fs::remove_file(&tmp_in);

    if !status.success() {
        let _ = fs::remove_file(&tmp_wav);
        return Ok(Vec::new());
    }

    let mut reader = hound::WavReader::open(&tmp_wav)?;
    let samples: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / 32768.0))
        .collect::<Result<Vec<_>, _>>()?;

    let _ = fs::remove_file(&tmp_wav);
    Ok(samples)
}

fn envelope_gain(envelope: &[(f64, f32, f32)], t: f64) -> (f32, f32) {
    let Some(&first) = envelope.first() else {
        return (1.0, 1.0);
    };
    let mut prev = first;
    for &next in envelope {
        if t < next.0 {
            let span = next.0 - prev.0;
            let k = if span > 0.0 { ((t - prev.0) / span) as f32 } else { 0.0 };
            return (prev.1 + (next.1 - prev.1) * k, prev.2 + (next.2 - prev.2) * k);
        }
        prev = next;
    }
    (prev.1, prev.2)
}

fn mix_and_encode_scene_audio(
    cues: &[AudioCue],
    total_frames: usize,
    fps: u32,
) -> Result<(Option<Vec<u8>>, u64)> {
    if cues.is_empty() || total_frames == 0 || fps == 0 {
        return Ok((None, 0));
    }

    let channels = 2usize;
    let sample_rate = 48000usize;
    let total_samples = ((total_frames as f64 / fps as f64) * sample_rate as f64).ceil() as usize;
    let mut mix_buf = vec![0.0f32; total_samples * channels];

    for cue in cues {
        let cue_samples = decode_audio_to_48k_stereo(&cue.raw_bytes)?;
        if cue_samples.is_empty() {
            continue;
        }
        let start_sample =
            ((cue.start_frame as f64 / fps as f64) * sample_rate as f64).round() as usize;
        let to_sample = |s: f64| (s * sample_rate as f64).round() as usize;
        let len = cue_samples.len() / channels;
        let first = to_sample(cue.in_seconds).min(len);
        let mut last = cue.out_seconds.map_or(len, |s| to_sample(s).min(len)).max(first);
        if let Some(frames) = cue.max_frames {
            last = last.min(first + to_sample(frames as f64 / fps as f64));
        }
        for i in 0..last - first {
            let dst = (start_sample + i) * channels;
            if dst + 1 >= mix_buf.len() {
                break;
            }
            let gain = envelope_gain(&cue.envelope, i as f64 / sample_rate as f64);
            let src = (first + i) * channels;
            mix_buf[dst] = (mix_buf[dst] + cue_samples[src] * gain.0).clamp(-1.0, 1.0);
            mix_buf[dst + 1] = (mix_buf[dst + 1] + cue_samples[src + 1] * gain.1).clamp(-1.0, 1.0);
        }
    }

    let (trimmed, offset_samples, has_audio) = trim_scene_audio_xor(&mix_buf, channels);
    if !has_audio {
        return Ok((None, 0));
    }

    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let tmp_trim_wav = tmp_dir.join(format!("tvec_mix_{}.wav", pid));
    let tmp_opus = tmp_dir.join(format!("tvec_mix_{}.ogg", pid));

    let spec = hound::WavSpec {
        channels: channels as u16,
        sample_rate: sample_rate as u32,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    {
        let mut writer = hound::WavWriter::create(&tmp_trim_wav, spec)?;
        for s in trimmed {
            writer.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
        }
        writer.finalize()?;
    }

    let encode_status = Command::new(find_ffmpeg())
        .args([
            "-y",
            "-loglevel",
            "error",
            "-i",
            tmp_trim_wav.to_str().unwrap(),
            "-c:a",
            "libopus",
            "-b:a",
            "96k",
            tmp_opus.to_str().unwrap(),
        ])
        .status()?;

    let _ = fs::remove_file(&tmp_trim_wav);

    if !encode_status.success() {
        bail!("ffmpeg failed to encode Opus audio");
    }

    let opus_bytes = fs::read(&tmp_opus)?;
    let _ = fs::remove_file(&tmp_opus);

    Ok((Some(opus_bytes), offset_samples))
}

pub fn pack_fla_to_tvec(fla_path: &Path, output_path: &Path) -> Result<()> {
    let parsed = parse_fla_file(fla_path)?;

    let mut compressed_chunks: Vec<Vec<u8>> = Vec::with_capacity(parsed.scenes.len());
    let mut entries: Vec<SceneEntry> = Vec::with_capacity(parsed.scenes.len());
    let mut running_frame: u64 = 0;

    for scene in parsed.scenes {
        let frame_count = scene.frames.len() as u64;
        let scene_data = SceneData {
            symbols: scene.symbols,
            bitmaps: scene.bitmaps,
            texts: scene.texts,
            frame_runs: rle_encode_frames(&scene.frames),
        };
        let scene_bytes = postcard::to_allocvec(&scene_data)?;

        let (opus_data, audio_offset_samples) =
            mix_and_encode_scene_audio(&scene.audio_cues, frame_count as usize, parsed.fps)?;

        let mut chunk_buf = Cursor::new(Vec::new());
        {
            let mut sz = SevenZWriter::new(&mut chunk_buf)?;
            let mut scene_entry = SevenZArchiveEntry::default();
            scene_entry.name = "scene.bin".to_string();
            scene_entry.has_stream = true;
            sz.push_archive_entry(scene_entry, Some(Cursor::new(&scene_bytes)))?;

            if let Some(ref opus) = opus_data {
                let mut audio_entry = SevenZArchiveEntry::default();
                audio_entry.name = "audio.opus".to_string();
                audio_entry.has_stream = true;
                sz.push_archive_entry(audio_entry, Some(Cursor::new(opus)))?;
            }

            sz.finish()?;
        }

        let compressed = chunk_buf.into_inner();
        entries.push(SceneEntry {
            id: scene.id,
            start_frame: running_frame,
            frame_count,
            byte_offset: 0,
            byte_length: compressed.len() as u64,
            has_audio: opus_data.is_some(),
            audio_offset_samples,
        });

        compressed_chunks.push(compressed);
        running_frame += frame_count;
    }

    let mut manifest = TvecManifest {
        width: parsed.width,
        height: parsed.height,
        fps: parsed.fps,
        bg_rgba: parsed.bg_rgba,
        scenes: entries,
    };

    let mut manifest_len = postcard::to_allocvec(&manifest)?.len();
    let encoded_manifest = loop {
        let mut offset = MAGIC.len() as u64 + 4 + manifest_len as u64;
        for entry in &mut manifest.scenes {
            entry.byte_offset = offset;
            offset += entry.byte_length;
        }
        let bytes = postcard::to_allocvec(&manifest)?;
        if bytes.len() == manifest_len {
            break bytes;
        }
        manifest_len = bytes.len();
    };

    let mut out = File::create(output_path)?;
    out.write_all(MAGIC)?;
    out.write_u32::<LittleEndian>(encoded_manifest.len() as u32)?;
    out.write_all(&encoded_manifest)?;

    for chunk in compressed_chunks {
        out.write_all(&chunk)?;
    }

    Ok(())
}

pub fn read_tvec_manifest<R: Read + Seek>(reader: &mut R) -> Result<TvecManifest> {
    let mut magic = [0u8; 5];
    reader.read_exact(&mut magic)?;
    if &magic != MAGIC {
        bail!("Invalid .tvec file header");
    }

    let manifest_len = reader.read_u32::<LittleEndian>()? as usize;
    let mut manifest_bytes = vec![0u8; manifest_len];
    reader.read_exact(&mut manifest_bytes)?;

    let manifest: TvecManifest = postcard::from_bytes(&manifest_bytes)?;
    Ok(manifest)
}

pub fn load_scene_chunk<R: Read + Seek>(
    reader: &mut R,
    entry: &SceneEntry,
) -> Result<(SceneData, Option<Vec<u8>>)> {
    reader.seek(SeekFrom::Start(entry.byte_offset))?;
    let mut compressed = vec![0u8; entry.byte_length as usize];
    reader.read_exact(&mut compressed)?;

    let mut scene_bin: Option<Vec<u8>> = None;
    let mut opus_bytes: Option<Vec<u8>> = None;

    sevenz_rust::decompress_with_extract_fn(
        Cursor::new(compressed),
        ".",
        |archive_entry, archive_reader, _| {
            let mut buf = Vec::new();
            archive_reader.read_to_end(&mut buf)?;
            match archive_entry.name() {
                "scene.bin" => scene_bin = Some(buf),
                "audio.opus" => opus_bytes = Some(buf),
                _ => {}
            }
            Ok(true)
        },
    )?;

    let scene: SceneData = postcard::from_bytes(
        &scene_bin.ok_or_else(|| anyhow::anyhow!("Missing scene.bin in 7z chunk"))?,
    )?;

    Ok((scene, opus_bytes))
}

pub fn find_ffmpeg() -> String {
    for p in ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"] {
        if Path::new(p).exists() {
            return p.to_string();
        }
    }
    "ffmpeg".to_string()
}