#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod fla;
mod tvec;

use anyhow::Result;
use parley::fontique::Weight;
use parley::layout::{Alignment, PositionedLayoutItem};
use parley::style::{FontFamily, FontStack, FontStyle, StyleProperty};
use parley::{FontContext, LayoutContext};
use rfd::FileDialog;
use rodio::{Decoder, OutputStream, Sink, Source};
use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Cursor};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tvec::{
    load_scene_chunk, lookup_rle_frame, pack_fla_to_tvec, read_tvec_manifest, BlendOp, GradientStop,
    Paint, RenderCmd, SceneData, TextAsset, TvecManifest,
};
use vello::kurbo::{Affine, BezPath, Circle, Rect, RoundedRect, Stroke};
use vello::peniko::{
    BlendMode, Blob, Brush, Color, ColorStop, Compose, Fill, Font, Format, Gradient, Image, Mix,
};
use vello::util::{RenderContext, RenderSurface};
use vello::{wgpu, AaConfig, AaSupport, Glyph, RenderParams, Renderer, RendererOptions, Scene};
use winit::application::ApplicationHandler;
use winit::event::{ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

const BLIT_WGSL: &str = r#"
@vertex
fn vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    let x = f32((idx << 1u) & 2u) * 2.0 - 1.0;
    let y = 1.0 - f32(idx & 2u) * 2.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(src_tex, vec2<i32>(pos.xy), 0);
}
"#;

struct BlitPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
}

impl BlitPipeline {
    fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: "vs",
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: "fs",
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        Self {
            pipeline,
            bind_group_layout,
        }
    }

    fn copy(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_view: &wgpu::TextureView,
        dst_view: &wgpu::TextureView,
    ) {
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(src_view),
            }],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: dst_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn create_rgba_target(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn decode_opus_to_wav_bytes(opus_bytes: &[u8]) -> Option<Vec<u8>> {
    let tmp_dir = std::env::temp_dir();
    let pid = std::process::id();
    let tmp_in = tmp_dir.join(format!("tvec_play_{}.ogg", pid));
    let tmp_wav = tmp_dir.join(format!("tvec_play_{}.wav", pid));
    std::fs::write(&tmp_in, opus_bytes).ok()?;
    let ok = std::process::Command::new(crate::tvec::find_ffmpeg())
        .args([
            "-y",
            "-loglevel",
            "error",
            "-i",
            tmp_in.to_str()?,
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            tmp_wav.to_str()?,
        ])
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    let _ = std::fs::remove_file(&tmp_in);
    if !ok {
        let _ = std::fs::remove_file(&tmp_wav);
        return None;
    }
    let wav = std::fs::read(&tmp_wav).ok();
    let _ = std::fs::remove_file(&tmp_wav);
    wav
}

fn resolve_input_path(path: &Path) -> Result<PathBuf> {
    let is_fla = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("fla"))
        .unwrap_or(false);
    if is_fla {
        let sidecar = path.with_extension("tvec");
        if pack_fla_to_tvec(path, &sidecar).is_ok() {
            return Ok(sidecar);
        }
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("packed");
        let tmp_tvec = std::env::temp_dir().join(format!("{}.tvec", stem));
        pack_fla_to_tvec(path, &tmp_tvec)?;
        Ok(tmp_tvec)
    } else {
        Ok(path.to_path_buf())
    }
}

fn pick_file_dialog() -> Option<PathBuf> {
    FileDialog::new().pick_file()
}

fn to_vello_blend(op: BlendOp) -> BlendMode {
    match op {
        BlendOp::Normal => BlendMode::new(Mix::Normal, Compose::SrcOver),
        BlendOp::Multiply => BlendMode::new(Mix::Multiply, Compose::SrcOver),
        BlendOp::Screen => BlendMode::new(Mix::Screen, Compose::SrcOver),
        BlendOp::Overlay => BlendMode::new(Mix::Overlay, Compose::SrcOver),
        BlendOp::Darken => BlendMode::new(Mix::Darken, Compose::SrcOver),
        BlendOp::Lighten => BlendMode::new(Mix::Lighten, Compose::SrcOver),
        BlendOp::HardLight => BlendMode::new(Mix::HardLight, Compose::SrcOver),
        BlendOp::SoftLight => BlendMode::new(Mix::SoftLight, Compose::SrcOver),
        BlendOp::Difference => BlendMode::new(Mix::Difference, Compose::SrcOver),
        BlendOp::Exclusion => BlendMode::new(Mix::Exclusion, Compose::SrcOver),
        BlendOp::Add => BlendMode::new(Mix::Normal, Compose::Plus),
        BlendOp::Layer => BlendMode::new(Mix::Normal, Compose::SrcOver),
        BlendOp::Alpha => BlendMode::new(Mix::Normal, Compose::DestIn),
        BlendOp::Erase => BlendMode::new(Mix::Normal, Compose::DestOut),
        BlendOp::Subtract => BlendMode::new(Mix::Difference, Compose::SrcOver),
        BlendOp::Invert => BlendMode::new(Mix::Difference, Compose::SrcOver),
    }
}

fn apply_color_fx(base: [u8; 4], alpha_mul: f32, tint: Option<[u8; 4]>, tint_amt: f32) -> Color {
    let mut r = base[0] as f32;
    let mut g = base[1] as f32;
    let mut b = base[2] as f32;
    if let Some(t) = tint {
        let k = tint_amt.clamp(0.0, 1.0);
        r = r * (1.0 - k) + (t[0] as f32) * k;
        g = g * (1.0 - k) + (t[1] as f32) * k;
        b = b * (1.0 - k) + (t[2] as f32) * k;
    }
    let a = ((base[3] as f32) * alpha_mul.clamp(0.0, 1.0)).round() as u8;
    Color::rgba8(r.round() as u8, g.round() as u8, b.round() as u8, a)
}

const GRADIENT_HALF: f64 = 819.2;

fn gradient_brush(
    paint: &Paint,
    alpha: f32,
    tint: Option<[u8; 4]>,
    tint_amt: f32,
) -> Option<(Brush, Affine)> {
    let color_stops = |stops: &[GradientStop]| -> Vec<ColorStop> {
        stops
            .iter()
            .map(|s| ColorStop {
                offset: s.ratio,
                color: apply_color_fx(s.rgba, alpha, tint, tint_amt),
            })
            .collect()
    };
    match paint {
        Paint::Linear { stops, matrix } if !stops.is_empty() => {
            let gradient = Gradient::new_linear((-GRADIENT_HALF, 0.0), (GRADIENT_HALF, 0.0))
                .with_stops(color_stops(stops).as_slice());
            Some((Brush::Gradient(gradient), Affine::new(*matrix)))
        }
        Paint::Radial {
            stops,
            matrix,
            focal_ratio,
        } if !stops.is_empty() => {
            let focus = (*focal_ratio as f64 * GRADIENT_HALF, 0.0);
            let gradient = Gradient::new_two_point_radial(
                focus,
                0.0f32,
                (0.0, 0.0),
                GRADIENT_HALF as f32,
            )
            .with_stops(color_stops(stops).as_slice());
            Some((Brush::Gradient(gradient), Affine::new(*matrix)))
        }
        _ => None,
    }
}

struct CachedPath {
    path: BezPath,
    base_rgba: [u8; 4],
    paint: Option<Paint>,
    stroke_width: Option<f64>,
    bitmap_id: Option<u32>,
}

struct CachedTextRun {
    font: Font,
    font_size: f32,
    glyphs: Vec<Glyph>,
}

struct CachedText {
    base_rgba: [u8; 4],
    runs: Vec<CachedTextRun>,
}

fn normalize_font_key(name: &str) -> String {
    let mut base = name.split("-").next().unwrap_or(name).to_string();
    for suffix in ["BoldItalic", "BoldOblique", "Regular", "Medium", "Light", "Black", "Bold", "Italic", "Oblique", "MT", "PS"] {
        if base.len() > suffix.len() && base.ends_with(suffix) {
            base.truncate(base.len() - suffix.len());
        }
    }
    base.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

fn resolve_system_family(face: &str, font_cx: &mut FontContext) -> String {
    let target_key = normalize_font_key(face);
    let mut best: Option<String> = None;
    for fam in font_cx.collection.family_names() {
        let fam_key = normalize_font_key(&fam);
        if fam_key == target_key {
            return fam.to_string();
        }
        if best.is_none() && !target_key.is_empty() && (fam_key.starts_with(&target_key) || target_key.starts_with(&fam_key)) {
            best = Some(fam.to_string());
        }
    }
    best.unwrap_or_else(|| face.split("-").next().unwrap_or(face).to_string())
}

fn build_cached_text(
    asset: &TextAsset,
    font_cx: &mut FontContext,
    layout_cx: &mut LayoutContext<Color>,
) -> CachedText {
    let resolved_family = resolve_system_family(&asset.font_face, font_cx);
    let mut builder = layout_cx.ranged_builder(font_cx, &asset.text, 1.0);
    let families = [
        FontFamily::Named(Cow::Owned(resolved_family)),
        FontFamily::Named(Cow::Owned(asset.font_face.clone())),
        FontFamily::Named(Cow::Borrowed("Helvetica Neue")),
        FontFamily::Named(Cow::Borrowed("Arial")),
        FontFamily::Generic(parley::style::GenericFamily::SansSerif),
    ];
    builder.push_default(StyleProperty::FontStack(FontStack::List(Cow::Borrowed(&families))));
    builder.push_default(StyleProperty::FontSize(asset.size));
    builder.push_default(StyleProperty::LineHeight(
        (asset.size + asset.line_spacing) / asset.size.max(1.0),
    ));
    let lower_face = asset.font_face.to_lowercase();
    if asset.bold || lower_face.contains("bold") {
        builder.push_default(StyleProperty::FontWeight(Weight::BOLD));
    }
    if asset.italic || lower_face.contains("italic") || lower_face.contains("oblique") {
        builder.push_default(StyleProperty::FontStyle(FontStyle::Italic));
    }

    let mut layout = builder.build(&asset.text);
    let max_adv = if asset.width > 1.0 {
        Some(asset.width as f32)
    } else {
        None
    };
    layout.break_all_lines(max_adv);
    let align = match asset.align {
        1 => Alignment::Middle,
        2 => Alignment::End,
        _ => Alignment::Start,
    };
    layout.align(max_adv, align);

    let mut runs = Vec::new();
    for line in layout.lines() {
        for item in line.items() {
            if let PositionedLayoutItem::GlyphRun(glyph_run) = item {
                let run = glyph_run.run();
                let font_data = run.font();
                let blob = Blob::new(Arc::new(font_data.data.as_ref().to_vec()));
                let vello_font = Font::new(blob, font_data.index);
                let mut pen_x = glyph_run.offset();
                let baseline_y = glyph_run.baseline();
                let mut glyphs = Vec::new();
                for g in glyph_run.glyphs() {
                    glyphs.push(Glyph {
                        id: g.id as u32,
                        x: pen_x + g.x,
                        y: baseline_y - g.y,
                    });
                    pen_x += g.advance;
                }
                runs.push(CachedTextRun {
                    font: vello_font,
                    font_size: run.font_size(),
                    glyphs,
                });
            }
        }
    }

    CachedText {
        base_rgba: asset.rgba,
        runs,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum UiAction {
    OpenFile,
    PrevScene,
    PrevFrame,
    TogglePause,
    NextFrame,
    NextScene,
    Restart,
    JumpScene(usize),
}

struct UiHitBox {
    rect: Rect,
    action: UiAction,
}

struct HudLayout {
    panel_rect: Rect,
    scrubber_rect: Rect,
    buttons: Vec<UiHitBox>,
}

fn compute_hud_layout(width: f64, height: f64, scene_count: usize) -> HudLayout {
    let margin = 20.0;
    let panel_w = (width - margin * 2.0).max(360.0);
    let panel_h = 84.0;
    let panel_x = (width - panel_w) * 0.5;
    let panel_y = (height - panel_h - margin).max(0.0);
    let panel_rect = Rect::new(panel_x, panel_y, panel_x + panel_w, panel_y + panel_h);

    let scrubber_rect = Rect::new(
        panel_x + 18.0,
        panel_y + 14.0,
        panel_x + panel_w - 18.0,
        panel_y + 26.0,
    );

    let mut buttons = Vec::new();
    let btn_y0 = panel_y + 38.0;
    let btn_y1 = panel_y + 72.0;
    let btn_w = 40.0;
    let gap = 8.0;
    let mut bx = panel_x + 18.0;

    let transport = [
        UiAction::OpenFile,
        UiAction::PrevScene,
        UiAction::PrevFrame,
        UiAction::TogglePause,
        UiAction::NextFrame,
        UiAction::NextScene,
        UiAction::Restart,
    ];

    for action in transport {
        let w = if action == UiAction::TogglePause {
            52.0
        } else {
            btn_w
        };
        buttons.push(UiHitBox {
            rect: Rect::new(bx, btn_y0, bx + w, btn_y1),
            action,
        });
        bx += w + gap;
    }

    bx += 10.0;
    let max_pills = ((panel_x + panel_w - 18.0 - bx) / 36.0).floor().max(0.0) as usize;
    let shown_scenes = scene_count.min(max_pills);
    for idx in 0..shown_scenes {
        let pill_w = 30.0;
        buttons.push(UiHitBox {
            rect: Rect::new(bx, btn_y0 + 3.0, bx + pill_w, btn_y1 - 3.0),
            action: UiAction::JumpScene(idx),
        });
        bx += pill_w + 6.0;
    }

    HudLayout {
        panel_rect,
        scrubber_rect,
        buttons,
    }
}

struct TvecApp {
    file: Option<BufReader<File>>,
    manifest: Option<TvecManifest>,
    current_scene_idx: usize,
    cached_paths: HashMap<u32, CachedPath>,
    cached_bitmaps: HashMap<u32, Image>,
    cached_texts: HashMap<u32, CachedText>,
    font_cx: FontContext,
    layout_cx: LayoutContext<Color>,
    current_scene: Option<SceneData>,
    current_scene_total_frames: u64,
    scene_start_time: Instant,
    clock_needs_reset: bool,
    paused: bool,
    paused_elapsed: Duration,
    modifiers: ModifiersState,
    cursor_pos: (f64, f64),
    is_scrubbing: bool,
    was_paused_before_scrub: bool,
    hud_visible: bool,
    last_mouse_move: Instant,
    scene_audio_bytes: Option<Vec<u8>>,
    scene_audio_delay: Duration,
    audio_started: bool,
    _audio_stream: OutputStream,
    audio_sink: Sink,
    window: Option<Arc<Window>>,
    render_cx: RenderContext,
    surface: Option<RenderSurface<'static>>,
    target_view: Option<wgpu::TextureView>,
    blitter: Option<BlitPipeline>,
    renderer: Option<Renderer>,
}

impl TvecApp {
    fn new(initial_path: Option<PathBuf>) -> Self {
        let (_audio_stream, stream_handle) = OutputStream::try_default().unwrap();
        let audio_sink = Sink::try_new(&stream_handle).unwrap();

        let mut app = Self {
            file: None,
            manifest: None,
            current_scene_idx: 0,
            cached_paths: HashMap::new(),
            cached_bitmaps: HashMap::new(),
            cached_texts: HashMap::new(),
            font_cx: FontContext::new(),
            layout_cx: LayoutContext::new(),
            current_scene: None,
            current_scene_total_frames: 0,
            scene_start_time: Instant::now(),
            clock_needs_reset: true,
            paused: false,
            paused_elapsed: Duration::ZERO,
            modifiers: ModifiersState::empty(),
            cursor_pos: (0.0, 0.0),
            is_scrubbing: false,
            was_paused_before_scrub: false,
            hud_visible: true,
            last_mouse_move: Instant::now(),
            scene_audio_bytes: None,
            scene_audio_delay: Duration::ZERO,
            audio_started: false,
            _audio_stream,
            audio_sink,
            window: None,
            render_cx: RenderContext::new(),
            surface: None,
            target_view: None,
            blitter: None,
            renderer: None,
        };

        if let Some(p) = initial_path {
            if let Err(e) = app.open_path(&p) { eprintln!("Open error: {}", e); }
        }
        app
    }

    fn open_path(&mut self, raw_path: &Path) -> Result<()> {
        if let Some(win) = &self.window {
            win.set_title("TRAG Vector — Packing .fla...");
        }
        let tvec_path = resolve_input_path(raw_path)?;
        let mut file = BufReader::new(File::open(&tvec_path)?);
        let manifest = read_tvec_manifest(&mut file)?;
        self.file = Some(file);
        self.manifest = Some(manifest);
        self.stream_scene(0)?;
        Ok(())
    }

    fn fps(&self) -> u32 {
        self.manifest.as_ref().map(|m| m.fps.max(1)).unwrap_or(24)
    }

    fn scene_count(&self) -> usize {
        self.manifest.as_ref().map(|m| m.scenes.len()).unwrap_or(0)
    }

    fn current_elapsed(&self) -> Duration {
        if self.paused || self.clock_needs_reset {
            self.paused_elapsed
        } else {
            self.scene_start_time.elapsed()
        }
    }

    fn toggle_pause(&mut self) {
        if self.manifest.is_none() {
            return;
        }
        if self.paused {
            if self.current_scene_total_frames > 0 {
                let end_dur = Duration::from_secs_f64(
                    self.current_scene_total_frames.saturating_sub(1) as f64 / self.fps() as f64,
                );
                if self.paused_elapsed >= end_dur
                    && self.current_scene_idx + 1 >= self.scene_count()
                {
                    let _ = self.stream_scene(0);
                }
            }
            self.scene_start_time = Instant::now() - self.paused_elapsed;
            self.paused = false;
            if self.audio_started {
                self.audio_sink.play();
            }
        } else {
            self.paused_elapsed = self.current_elapsed();
            self.paused = true;
            self.audio_sink.pause();
        }
        self.update_window_title();
        if self.manifest.is_none() {
            if let Some(path) = pick_file_dialog() {
                if let Err(e) = self.open_path(&path) {
                    if let Some(w) = &self.window {
                        w.set_title(&format!("TRAG Vector — Error: {}", e));
                    }
                }
            }
        }
    }

    fn seek_within_scene(&mut self, target_frame: u64) {
        let clamped_frame = target_frame.min(self.current_scene_total_frames.saturating_sub(1));
        let target_dur = Duration::from_secs_f64(clamped_frame as f64 / self.fps() as f64);

        self.paused_elapsed = target_dur;
        self.scene_start_time = Instant::now() - target_dur;
        self.clock_needs_reset = false;

        self.audio_sink.stop();
        self.audio_started = false;

        if let Some(ref bytes) = self.scene_audio_bytes {
            if target_dur >= self.scene_audio_delay {
                let skip_dur = target_dur - self.scene_audio_delay;
                if let Ok(source) = Decoder::new(Cursor::new(bytes.clone())) {
                    self.audio_sink.append(source.skip_duration(skip_dur));
                    if self.paused {
                        self.audio_sink.pause();
                    } else {
                        self.audio_sink.play();
                    }
                    self.audio_started = true;
                }
            }
        }

        self.update_window_title();
    }

    fn scrub_to_x(&mut self, x: f64) {
        let Some(surface) = &self.surface else { return };
        let layout = compute_hud_layout(
            surface.config.width as f64,
            surface.config.height as f64,
            self.scene_count(),
        );
        let ratio = ((x - layout.scrubber_rect.x0) / layout.scrubber_rect.width()).clamp(0.0, 1.0);
        let max_frame = self.current_scene_total_frames.saturating_sub(1);
        let target = (ratio * max_frame as f64).round() as u64;
        self.seek_within_scene(target);
    }

    fn step_frames(&mut self, delta: i64) {
        let current_frame = (self.current_elapsed().as_secs_f64() * self.fps() as f64) as i64;
        let next_frame = current_frame + delta;

        if next_frame < 0 {
            if self.current_scene_idx > 0 {
                let prev_idx = self.current_scene_idx - 1;
                if self.stream_scene(prev_idx).is_ok() {
                    let end_frame = self.current_scene_total_frames.saturating_sub(1);
                    self.seek_within_scene(end_frame);
                }
            } else {
                self.seek_within_scene(0);
            }
        } else if next_frame >= self.current_scene_total_frames as i64 {
            let next_idx = self.current_scene_idx + 1;
            if next_idx < self.scene_count() {
                let _ = self.stream_scene(next_idx);
            }
        } else {
            self.seek_within_scene(next_frame as u64);
        }
    }

    fn execute_ui_action(&mut self, action: UiAction) {
        match action {
            UiAction::OpenFile => {
                self.audio_sink.pause();
                if let Some(p) = pick_file_dialog() {
                    if let Err(e) = self.open_path(&p) { if let Some(w) = &self.window { w.set_title(&format!("Error: {}", e)); } }
                } else if !self.paused && self.audio_started {
                    self.audio_sink.play();
                }
            }
            UiAction::PrevScene => {
                if self.current_scene_idx > 0 {
                    let _ = self.stream_scene(self.current_scene_idx - 1);
                } else {
                    self.seek_within_scene(0);
                }
            }
            UiAction::PrevFrame => self.step_frames(-1),
            UiAction::TogglePause => self.toggle_pause(),
            UiAction::NextFrame => self.step_frames(1),
            UiAction::NextScene => {
                if self.current_scene_idx + 1 < self.scene_count() {
                    let _ = self.stream_scene(self.current_scene_idx + 1);
                }
            }
            UiAction::Restart => {
                let _ = self.stream_scene(0);
            }
            UiAction::JumpScene(idx) => {
                if idx < self.scene_count() {
                    let _ = self.stream_scene(idx);
                }
            }
        }
    }

    fn update_window_title(&self) {
        let Some(win) = &self.window else { return };
        let Some(manifest) = &self.manifest else {
            win.set_title("TRAG Vector (.tvec) — Drag & Drop .fla/.tvec or Press O");
            return;
        };
        let frame = (self.current_elapsed().as_secs_f64() * manifest.fps as f64) as u64;
        let state = if self.paused { "PAUSED" } else { "PLAYING" };
        let scene_id = manifest
            .scenes
            .get(self.current_scene_idx)
            .map(|s| s.id.as_str())
            .unwrap_or("Scene");
        win.set_title(&format!(
            "TRAG Vector (.tvec) — {} [{}/{}] Frame {}/{}",
            state,
            scene_id,
            manifest.scenes.len(),
            frame.min(self.current_scene_total_frames),
            self.current_scene_total_frames
        ));
    }

    fn stream_scene(&mut self, index: usize) -> Result<()> {
        let (Some(manifest), Some(file)) = (&self.manifest, &mut self.file) else {
            return Ok(());
        };
        let entry = manifest.scenes[index].clone();
        let (scene_data, opus_audio) = load_scene_chunk(file, &entry)?;

        self.cached_paths.clear();
        for sym in &scene_data.symbols {
            let bez = BezPath::from_svg(&sym.svg_path).unwrap_or_default();
            self.cached_paths.insert(
                sym.id,
                CachedPath {
                    path: bez,
                    base_rgba: sym.fill_rgba,
                    paint: sym.paint.clone(),
                    stroke_width: sym.stroke_width,
                    bitmap_id: sym.bitmap_id,
                },
            );
        }

        self.cached_bitmaps.clear();
        for bmp in &scene_data.bitmaps {
            let blob = Blob::new(Arc::new(bmp.rgba_bytes.clone()));
            let img = Image::new(blob, Format::Rgba8, bmp.width, bmp.height);
            self.cached_bitmaps.insert(bmp.id, img);
        }

        self.cached_texts.clear();
        for txt in &scene_data.texts {
            let built = build_cached_text(txt, &mut self.font_cx, &mut self.layout_cx);
            self.cached_texts.insert(txt.id, built);
        }

        self.audio_sink.stop();
        self.audio_started = false;
        self.scene_audio_bytes = opus_audio.and_then(|b| decode_opus_to_wav_bytes(&b));
        self.scene_audio_delay =
            Duration::from_secs_f64(entry.audio_offset_samples as f64 / 48000.0);

        self.current_scene_idx = index;
        self.current_scene_total_frames = entry.frame_count;
        self.current_scene = Some(scene_data);
        self.paused = false;
        self.paused_elapsed = Duration::ZERO;
        self.scene_start_time = Instant::now();
        self.clock_needs_reset = true;
        self.update_window_title();
        Ok(())
    }

    fn draw_hud(&self, vello_scene: &mut Scene, surf_w: f64, surf_h: f64, current_frame: u64) {
        let show_hud = self.manifest.is_none()
            || (self.hud_visible
                && (self.paused
                    || self.is_scrubbing
                    || self.last_mouse_move.elapsed() < Duration::from_millis(2500)));

        if !show_hud {
            return;
        }

        let layout = compute_hud_layout(surf_w, surf_h, self.scene_count());

        let panel_shape = RoundedRect::from_rect(layout.panel_rect, 14.0);
        vello_scene.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::rgba8(18, 20, 26, 220),
            None,
            &panel_shape,
        );
        vello_scene.stroke(
            &Stroke::new(1.5),
            Affine::IDENTITY,
            Color::rgba8(255, 255, 255, 50),
            None,
            &panel_shape,
        );

        let track_shape = RoundedRect::from_rect(layout.scrubber_rect, 5.0);
        vello_scene.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::rgba8(255, 255, 255, 45),
            None,
            &track_shape,
        );

        let max_f = self.current_scene_total_frames.saturating_sub(1).max(1);
        let progress = (current_frame as f64 / max_f as f64).clamp(0.0, 1.0);
        let fill_w = layout.scrubber_rect.width() * progress;
        if fill_w > 1.0 {
            let fill_rect = Rect::new(
                layout.scrubber_rect.x0,
                layout.scrubber_rect.y0,
                layout.scrubber_rect.x0 + fill_w,
                layout.scrubber_rect.y1,
            );
            vello_scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::rgba8(56, 165, 255, 245),
                None,
                &RoundedRect::from_rect(fill_rect, 5.0),
            );
        }

        let knob_x = layout.scrubber_rect.x0 + fill_w;
        let knob_y = (layout.scrubber_rect.y0 + layout.scrubber_rect.y1) * 0.5;
        vello_scene.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::WHITE,
            None,
            &Circle::new((knob_x, knob_y), 7.5),
        );

        for btn in &layout.buttons {
            let hovered = btn.rect.contains(self.cursor_pos);
            let active_scene = match btn.action {
                UiAction::JumpScene(idx) => idx == self.current_scene_idx,
                _ => false,
            };

            let bg_color = if active_scene || btn.action == UiAction::OpenFile {
                Color::rgba8(56, 165, 255, if hovered { 255 } else { 210 })
            } else if hovered {
                Color::rgba8(255, 255, 255, 65)
            } else {
                Color::rgba8(255, 255, 255, 26)
            };

            vello_scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                bg_color,
                None,
                &RoundedRect::from_rect(btn.rect, 8.0),
            );

            let cx = (btn.rect.x0 + btn.rect.x1) * 0.5;
            let cy = (btn.rect.y0 + btn.rect.y1) * 0.5;
            let icon_color = Color::WHITE;

            match btn.action {
                UiAction::OpenFile => {
                    let folder = RoundedRect::new(cx - 7.0, cy - 5.0, cx + 7.0, cy + 5.0, 2.0);
                    vello_scene.stroke(
                        &Stroke::new(2.0),
                        Affine::IDENTITY,
                        icon_color,
                        None,
                        &folder,
                    );
                }
                UiAction::PrevScene => {
                    let mut p = BezPath::new();
                    p.move_to((cx + 5.0, cy - 6.0));
                    p.line_to((cx - 3.0, cy));
                    p.line_to((cx + 5.0, cy + 6.0));
                    p.close_path();
                    vello_scene.fill(Fill::NonZero, Affine::IDENTITY, icon_color, None, &p);
                    vello_scene.fill(
                        Fill::NonZero,
                        Affine::IDENTITY,
                        icon_color,
                        None,
                        &Rect::new(cx - 7.0, cy - 6.0, cx - 5.0, cy + 6.0),
                    );
                }
                UiAction::PrevFrame => {
                    let mut p = BezPath::new();
                    p.move_to((cx + 4.0, cy - 6.0));
                    p.line_to((cx - 5.0, cy));
                    p.line_to((cx + 4.0, cy + 6.0));
                    p.close_path();
                    vello_scene.fill(Fill::NonZero, Affine::IDENTITY, icon_color, None, &p);
                }
                UiAction::TogglePause => {
                    if self.paused {
                        let mut p = BezPath::new();
                        p.move_to((cx - 5.0, cy - 7.0));
                        p.line_to((cx + 7.0, cy));
                        p.line_to((cx - 5.0, cy + 7.0));
                        p.close_path();
                        vello_scene.fill(Fill::NonZero, Affine::IDENTITY, icon_color, None, &p);
                    } else {
                        vello_scene.fill(
                            Fill::NonZero,
                            Affine::IDENTITY,
                            icon_color,
                            None,
                            &Rect::new(cx - 6.0, cy - 7.0, cx - 2.0, cy + 7.0),
                        );
                        vello_scene.fill(
                            Fill::NonZero,
                            Affine::IDENTITY,
                            icon_color,
                            None,
                            &Rect::new(cx + 2.0, cy - 7.0, cx + 6.0, cy + 7.0),
                        );
                    }
                }
                UiAction::NextFrame => {
                    let mut p = BezPath::new();
                    p.move_to((cx - 4.0, cy - 6.0));
                    p.line_to((cx + 5.0, cy));
                    p.line_to((cx - 4.0, cy + 6.0));
                    p.close_path();
                    vello_scene.fill(Fill::NonZero, Affine::IDENTITY, icon_color, None, &p);
                }
                UiAction::NextScene => {
                    let mut p = BezPath::new();
                    p.move_to((cx - 5.0, cy - 6.0));
                    p.line_to((cx + 3.0, cy));
                    p.line_to((cx - 5.0, cy + 6.0));
                    p.close_path();
                    vello_scene.fill(Fill::NonZero, Affine::IDENTITY, icon_color, None, &p);
                    vello_scene.fill(
                        Fill::NonZero,
                        Affine::IDENTITY,
                        icon_color,
                        None,
                        &Rect::new(cx + 5.0, cy - 6.0, cx + 7.0, cy + 6.0),
                    );
                }
                UiAction::Restart => {
                    vello_scene.stroke(
                        &Stroke::new(2.2),
                        Affine::IDENTITY,
                        icon_color,
                        None,
                        &Circle::new((cx, cy), 6.0),
                    );
                }
                UiAction::JumpScene(idx) => {
                    let dots = (idx + 1).min(5);
                    let start_x = cx - ((dots - 1) as f64 * 2.5);
                    for d in 0..dots {
                        vello_scene.fill(
                            Fill::NonZero,
                            Affine::IDENTITY,
                            icon_color,
                            None,
                            &Circle::new((start_x + d as f64 * 5.0, cy), 1.8),
                        );
                    }
                }
            }
        }
    }

    fn render_gpu_frame(&mut self) {
        if self.clock_needs_reset && !self.paused {
            self.scene_start_time = Instant::now() - self.paused_elapsed;
            self.clock_needs_reset = false;
        }

        let elapsed_dur = self.current_elapsed();
        let fps = self.fps();
        let frame_idx = (elapsed_dur.as_secs_f64() * fps as f64) as u64;

        if self.manifest.is_some() && !self.paused && frame_idx >= self.current_scene_total_frames {
            let next = self.current_scene_idx + 1;
            if next < self.scene_count() {
                let _ = self.stream_scene(next);
            } else {
                self.paused = true;
                self.paused_elapsed = Duration::from_secs_f64(
                    self.current_scene_total_frames as f64 / fps as f64,
                );
                self.update_window_title();
            }
            return;
        }

        if !self.paused && !self.audio_started {
            if let Some(ref bytes) = self.scene_audio_bytes {
                if elapsed_dur >= self.scene_audio_delay {
                    if let Ok(source) = Decoder::new(Cursor::new(bytes.clone())) {
                        self.audio_sink.append(source);
                        self.audio_sink.play();
                    }
                    self.audio_started = true;
                }
            }
        }

        self.update_window_title();

        let Some(surface) = &self.surface else { return };
        let Some(target_view) = &self.target_view else { return };
        let Some(blitter) = &self.blitter else { return };

        if surface.config.width == 0 || surface.config.height == 0 {
            return;
        }

        let clamped_idx = frame_idx.min(self.current_scene_total_frames.saturating_sub(1));
        let mut vello_scene = Scene::new();

        let surf_w = surface.config.width as f64;
        let surf_h = surface.config.height as f64;
        let base_color = Color::rgba8(14, 15, 20, 255);

        if let (Some(manifest), Some(scene_data)) = (&self.manifest, &self.current_scene) {
            let doc_w = manifest.width as f64;
            let doc_h = manifest.height as f64;
            let viewport_scale = (surf_w / doc_w).min(surf_h / doc_h);
            let offset_x = (surf_w - doc_w * viewport_scale) * 0.5;
            let offset_y = (surf_h - doc_h * viewport_scale) * 0.5;
            let viewport_transform =
                Affine::translate((offset_x, offset_y)) * Affine::scale(viewport_scale);

            let stage_rect = Rect::new(0.0, 0.0, doc_w, doc_h);
            vello_scene.push_layer(
                BlendMode::new(Mix::Normal, Compose::SrcOver),
                1.0,
                viewport_transform,
                &stage_rect,
            );

            vello_scene.fill(
                Fill::NonZero,
                viewport_transform,
                Color::rgba8(
                    manifest.bg_rgba[0],
                    manifest.bg_rgba[1],
                    manifest.bg_rgba[2],
                    manifest.bg_rgba[3],
                ),
                None,
                &stage_rect,
            );

            if let Some(cmds) = lookup_rle_frame(&scene_data.frame_runs, clamped_idx) {
                for cmd in cmds {
                    match cmd {
                        RenderCmd::PushLayer {
                            blend,
                            alpha,
                            mask_shapes,
                        } => {
                            let vblend = to_vello_blend(*blend);
                            if !mask_shapes.is_empty() {
                                let mut combined_clip = BezPath::new();
                                for (mid, m_mat) in mask_shapes {
                                    if let Some(mask_sym) = self.cached_paths.get(mid) {
                                        let mut transformed = mask_sym.path.clone();
                                        transformed.apply_affine(Affine::new(*m_mat));
                                        combined_clip.extend(transformed);
                                    }
                                }
                                if !combined_clip.elements().is_empty() {
                                    vello_scene.push_layer(
                                        vblend,
                                        *alpha,
                                        viewport_transform,
                                        &combined_clip,
                                    );
                                } else {
                                    vello_scene.push_layer(
                                        vblend,
                                        *alpha,
                                        viewport_transform,
                                        &stage_rect,
                                    );
                                }
                            } else {
                                vello_scene.push_layer(
                                    vblend,
                                    *alpha,
                                    viewport_transform,
                                    &stage_rect,
                                );
                            }
                        }
                        RenderCmd::PopLayer => {
                            vello_scene.pop_layer();
                        }
                        RenderCmd::DrawShape {
                            symbol_id,
                            bitmap_id,
                            matrix,
                            alpha,
                            tint_rgba,
                            tint_amount,
                        } => {
                            let transform = viewport_transform * Affine::new(*matrix);
                            if let Some(bmp_id) = bitmap_id {
                                if let Some(img) = self.cached_bitmaps.get(bmp_id) {
                                    vello_scene.draw_image(img, transform);
                                }
                            } else if let Some(cached) = self.cached_paths.get(symbol_id) {
                                let color = apply_color_fx(
                                    cached.base_rgba,
                                    *alpha,
                                    *tint_rgba,
                                    *tint_amount,
                                );
                                if let Some(w) = cached.stroke_width {
                                    let style = Stroke::new(w)
                                        .with_caps(vello::kurbo::Cap::Round)
                                        .with_join(vello::kurbo::Join::Round);
                                    vello_scene.stroke(
                                        &style,
                                        transform,
                                        color,
                                        None,
                                        &cached.path,
                                    );
                                } else if let Some(bmp_id) = cached.bitmap_id {
                                    if let Some(img) = self.cached_bitmaps.get(&bmp_id) {
                                        let placement = match &cached.paint {
                                            Some(Paint::Bitmap { matrix }) => {
                                                Some(Affine::new(*matrix))
                                            }
                                            _ => None,
                                        };
                                        vello_scene.fill(
                                            Fill::EvenOdd,
                                            transform,
                                            img,
                                            placement,
                                            &cached.path,
                                        );
                                    }
                                } else if let Some((brush, placement)) =
                                    cached.paint.as_ref().and_then(|p| {
                                        gradient_brush(p, *alpha, *tint_rgba, *tint_amount)
                                    })
                                {
                                    vello_scene.fill(
                                        Fill::EvenOdd,
                                        transform,
                                        &brush,
                                        Some(placement),
                                        &cached.path,
                                    );
                                } else {
                                    vello_scene.fill(
                                        Fill::EvenOdd,
                                        transform,
                                        color,
                                        None,
                                        &cached.path,
                                    );
                                }
                            }
                        }
                        RenderCmd::DrawText {
                            text_id,
                            matrix,
                            alpha,
                            tint_rgba,
                            tint_amount,
                        } => {
                            if let Some(cached_txt) = self.cached_texts.get(text_id) {
                                let transform = viewport_transform * Affine::new(*matrix);
                                let color = apply_color_fx(
                                    cached_txt.base_rgba,
                                    *alpha,
                                    *tint_rgba,
                                    *tint_amount,
                                );
                                for run in &cached_txt.runs {
                                    vello_scene
                                        .draw_glyphs(&run.font)
                                        .font_size(run.font_size)
                                        .transform(transform)
                                        .brush(color)
                                        .draw(Fill::NonZero, run.glyphs.iter().copied());
                                }
                            }
                        }
                    }
                }
            }

            vello_scene.pop_layer();
        }

        self.draw_hud(&mut vello_scene, surf_w, surf_h, clamped_idx);

        let Some(renderer) = &mut self.renderer else { return };
        let device_handle = &self.render_cx.devices[surface.dev_id];
        if let Ok(frame) = surface.surface.get_current_texture() {
            let _ = renderer.render_to_texture(
                &device_handle.device,
                &device_handle.queue,
                &vello_scene,
                target_view,
                &RenderParams {
                    base_color,
                    width: surface.config.width,
                    height: surface.config.height,
                    antialiasing_method: AaConfig::Area,
                },
            );
            let mut encoder = device_handle
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let dst_view = frame
                .texture
                .create_view(&wgpu::TextureViewDescriptor::default());
            blitter.copy(&device_handle.device, &mut encoder, target_view, &dst_view);
            device_handle.queue.submit([encoder.finish()]);
            frame.present();
        }
    }
}

impl ApplicationHandler for TvecApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let win = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title("TRAG Vector (.tvec)"))
                .unwrap(),
        );
        let size = win.inner_size();
        let surface = pollster::block_on(self.render_cx.create_surface(
            win.clone(),
            size.width.max(1),
            size.height.max(1),
            wgpu::PresentMode::AutoVsync,
        ))
        .unwrap();

        let dev = &self.render_cx.devices[surface.dev_id];
        let target_view =
            create_rgba_target(&dev.device, surface.config.width, surface.config.height);
        let blitter = BlitPipeline::new(&dev.device, surface.format);
        let renderer = Renderer::new(
            &dev.device,
            RendererOptions {
                surface_format: Some(surface.format),
                use_cpu: false,
                antialiasing_support: AaSupport::all(),
                num_init_threads: NonZeroUsize::new(1),
            },
        )
        .unwrap();

        self.window = Some(win);
        self.surface = Some(surface);
        self.target_view = Some(target_view);
        self.blitter = Some(blitter);
        self.renderer = Some(renderer);
        self.update_window_title();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::DroppedFile(path) => {
                if let Err(e) = self.open_path(&path) { if let Some(w) = &self.window { w.set_title(&format!("Error: {}", e)); } }
            }
            WindowEvent::Resized(new_size) => {
                if let Some(surface) = &mut self.surface {
                    if new_size.width > 0 && new_size.height > 0 {
                        self.render_cx.resize_surface(
                            surface,
                            new_size.width,
                            new_size.height,
                        );
                        let dev = &self.render_cx.devices[surface.dev_id];
                        self.target_view = Some(create_rgba_target(
                            &dev.device,
                            new_size.width,
                            new_size.height,
                        ));
                    }
                }
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_pos = (position.x, position.y);
                self.last_mouse_move = Instant::now();
                if self.is_scrubbing {
                    self.scrub_to_x(position.x);
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                self.last_mouse_move = Instant::now();
                if let Some(surface) = &self.surface {
                    let layout = compute_hud_layout(
                        surface.config.width as f64,
                        surface.config.height as f64,
                        self.scene_count(),
                    );
                    let pt = self.cursor_pos;
                    let scrub_hit = layout.scrubber_rect.inflate(0.0, 8.0);
                    if scrub_hit.contains(pt) && self.manifest.is_some() {
                        self.is_scrubbing = true;
                        self.was_paused_before_scrub = self.paused;
                        if !self.paused {
                            self.toggle_pause();
                        }
                        self.scrub_to_x(self.cursor_pos.0);
                    } else if let Some(btn) = layout.buttons.iter().find(|b| b.rect.contains(pt)) {
                        let act = btn.action;
                        self.execute_ui_action(act);
                    }
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Released,
                button: MouseButton::Left,
                ..
            } => {
                if self.is_scrubbing {
                    self.is_scrubbing = false;
                    if !self.was_paused_before_scrub && self.paused {
                        self.toggle_pause();
                    }
                }
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    let step = if self.modifiers.shift_key() {
                        self.fps() as i64
                    } else {
                        1
                    };
                    match code {
                        KeyCode::KeyO => self.execute_ui_action(UiAction::OpenFile),
                        KeyCode::Space => self.toggle_pause(),
                        KeyCode::ArrowLeft => self.step_frames(-step),
                        KeyCode::ArrowRight => self.step_frames(step),
                        KeyCode::ArrowUp => self.execute_ui_action(UiAction::PrevScene),
                        KeyCode::ArrowDown => self.execute_ui_action(UiAction::NextScene),
                        KeyCode::KeyR => self.execute_ui_action(UiAction::Restart),
                        KeyCode::KeyH => {
                            self.hud_visible = !self.hud_visible;
                            self.last_mouse_move = Instant::now();
                        }
                        KeyCode::KeyF => {
                            if let Some(win) = &self.window {
                                if win.fullscreen().is_some() {
                                    win.set_fullscreen(None);
                                } else {
                                    win.set_fullscreen(Some(Fullscreen::Borderless(None)));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_gpu_frame();
                if let Some(w) = &self.window {
                    w.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with("-psn_")).collect();
    let initial = match args.first().map(|s| s.as_str()) {
        Some("pack") => {
            if let (Some(fla), Some(out)) = (args.get(1), args.get(2)) {
                pack_fla_to_tvec(Path::new(fla), Path::new(out))?;
                Some(PathBuf::from(out))
            } else {
                pick_file_dialog()
            }
        }
        Some("play") => args.get(1).map(PathBuf::from).or_else(pick_file_dialog),
        Some(path) => Some(PathBuf::from(path)),
        None => pick_file_dialog(),
    };

    let event_loop = EventLoop::new()?;
    let mut app = TvecApp::new(initial);
    event_loop.run_app(&mut app)?;
    Ok(())
}