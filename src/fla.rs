use crate::tvec::{
    AudioCue, BitmapAsset, BlendOp, FilterSpec, FrameState, GradientStop, Paint, ParsedScene,
    RenderCmd, TextAsset, VectorSymbol,
};
use anyhow::{anyhow, Result};
use roxmltree::{Document, Node};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{Cursor, Read};
use std::path::Path;
use zip::ZipArchive;

pub struct ParsedFla {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub bg_rgba: [u8; 4],
    pub scenes: Vec<ParsedScene>,
}

#[derive(Clone, Copy, Debug)]
struct Mat2D {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    tx: f64,
    ty: f64,
}

impl Mat2D {
    fn identity() -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx: 0.0,
            ty: 0.0,
        }
    }

    fn translate(tx: f64, ty: f64) -> Self {
        Self {
            a: 1.0,
            b: 0.0,
            c: 0.0,
            d: 1.0,
            tx,
            ty,
        }
    }

    fn scale(sx: f64, sy: f64) -> Self {
        Self {
            a: sx,
            b: 0.0,
            c: 0.0,
            d: sy,
            tx: 0.0,
            ty: 0.0,
        }
    }

    fn mul(&self, rhs: &Self) -> Self {
        Self {
            a: self.a * rhs.a + self.c * rhs.b,
            b: self.b * rhs.a + self.d * rhs.b,
            c: self.a * rhs.c + self.c * rhs.d,
            d: self.b * rhs.c + self.d * rhs.d,
            tx: self.a * rhs.tx + self.c * rhs.ty + self.tx,
            ty: self.b * rhs.tx + self.d * rhs.ty + self.ty,
        }
    }

    fn invert(&self) -> Self {
        let det = self.a * self.d - self.b * self.c;
        if det.abs() < 1e-10 {
            return Self::identity();
        }
        let inv = 1.0 / det;
        Self {
            a: self.d * inv,
            b: -self.b * inv,
            c: -self.c * inv,
            d: self.a * inv,
            tx: (self.c * self.ty - self.d * self.tx) * inv,
            ty: (self.b * self.tx - self.a * self.ty) * inv,
        }
    }

    fn lerp(&self, other: &Self, t: f64, spin: (i8, u32)) -> Self {
        use std::f64::consts::{PI, TAU};
        let parts = |m: &Self| {
            (
                m.a.hypot(m.b),
                m.c.hypot(m.d),
                (-m.c).atan2(m.d),
                m.b.atan2(m.a),
            )
        };
        let (sx0, sy0, kx0, ky0) = parts(self);
        let (sx1, sy1, kx1, ky1) = parts(other);
        let mix = |a: f64, b: f64| a + (b - a) * t;
        let turn = |a: f64, b: f64| {
            let delta = match spin.0 {
                1 => (b - a).rem_euclid(TAU) + TAU * spin.1 as f64,
                -1 => -(a - b).rem_euclid(TAU) - TAU * spin.1 as f64,
                _ => (b - a + PI).rem_euclid(TAU) - PI,
            };
            a + delta * t
        };
        let (sx, sy) = (mix(sx0, sx1), mix(sy0, sy1));
        let (kx, ky) = (turn(kx0, kx1), turn(ky0, ky1));
        Self {
            a: sx * ky.cos(),
            b: sx * ky.sin(),
            c: -sy * kx.sin(),
            d: sy * kx.cos(),
            tx: mix(self.tx, other.tx),
            ty: mix(self.ty, other.ty),
        }
    }

    fn apply(&self, p: (f64, f64)) -> (f64, f64) {
        (
            self.a * p.0 + self.c * p.1 + self.tx,
            self.b * p.0 + self.d * p.1 + self.ty,
        )
    }

    fn tween(&self, other: &Self, t: f64, spin: (i8, u32), pivot: (f64, f64)) -> Self {
        let mut m = self.lerp(other, t, spin);
        let (p0, p1) = (self.apply(pivot), other.apply(pivot));
        let now = m.apply(pivot);
        m.tx += p0.0 + (p1.0 - p0.0) * t - now.0;
        m.ty += p0.1 + (p1.1 - p0.1) * t - now.1;
        m
    }

    fn to_array(&self) -> [f64; 6] {
        [self.a, self.b, self.c, self.d, self.tx, self.ty]
    }
}

fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    (a as f32 + (b as f32 - a as f32) * t)
        .round()
        .clamp(0.0, 255.0) as u8
}

fn lerp_rgba(a: [u8; 4], b: [u8; 4], t: f32) -> [u8; 4] {
    [
        lerp_u8(a[0], b[0], t),
        lerp_u8(a[1], b[1], t),
        lerp_u8(a[2], b[2], t),
        lerp_u8(a[3], b[3], t),
    ]
}

#[derive(Clone, Copy, Debug)]
struct ColorEffect {
    red_mul: f32,
    green_mul: f32,
    blue_mul: f32,
    alpha_mul: f32,
    red_off: f32,
    green_off: f32,
    blue_off: f32,
    alpha_off: f32,
    tint_rgba: Option<[u8; 4]>,
    tint_amount: f32,
}

impl ColorEffect {
    fn identity() -> Self {
        Self {
            red_mul: 1.0,
            green_mul: 1.0,
            blue_mul: 1.0,
            alpha_mul: 1.0,
            red_off: 0.0,
            green_off: 0.0,
            blue_off: 0.0,
            alpha_off: 0.0,
            tint_rgba: None,
            tint_amount: 0.0,
        }
    }

    fn combine(&self, child: &Self) -> Self {
        let tint_rgba = match (self.tint_rgba, child.tint_rgba) {
            (Some(a), Some(b)) => Some(lerp_rgba(a, b, child.tint_amount)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let tint_amount = if child.tint_rgba.is_some() {
            child.tint_amount
        } else {
            self.tint_amount
        };

        Self {
            red_mul: (self.red_mul * child.red_mul).clamp(0.0, 4.0),
            green_mul: (self.green_mul * child.green_mul).clamp(0.0, 4.0),
            blue_mul: (self.blue_mul * child.blue_mul).clamp(0.0, 4.0),
            alpha_mul: (self.alpha_mul * child.alpha_mul).clamp(0.0, 1.0),
            red_off: (self.red_off + child.red_off * self.red_mul).clamp(-255.0, 255.0),
            green_off: (self.green_off + child.green_off * self.green_mul).clamp(-255.0, 255.0),
            blue_off: (self.blue_off + child.blue_off * self.blue_mul).clamp(-255.0, 255.0),
            alpha_off: (self.alpha_off + child.alpha_off * self.alpha_mul).clamp(-255.0, 255.0),
            tint_rgba,
            tint_amount,
        }
    }

    fn lerp(&self, other: &Self, t: f32) -> Self {
        let tint_rgba = match (self.tint_rgba, other.tint_rgba) {
            (Some(a), Some(b)) => Some(lerp_rgba(a, b, t)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        Self {
            red_mul: lerp_f32(self.red_mul, other.red_mul, t),
            green_mul: lerp_f32(self.green_mul, other.green_mul, t),
            blue_mul: lerp_f32(self.blue_mul, other.blue_mul, t),
            alpha_mul: lerp_f32(self.alpha_mul, other.alpha_mul, t).clamp(0.0, 1.0),
            red_off: lerp_f32(self.red_off, other.red_off, t),
            green_off: lerp_f32(self.green_off, other.green_off, t),
            blue_off: lerp_f32(self.blue_off, other.blue_off, t),
            alpha_off: lerp_f32(self.alpha_off, other.alpha_off, t),
            tint_rgba,
            tint_amount: lerp_f32(self.tint_amount, other.tint_amount, t).clamp(0.0, 1.0),
        }
    }

    fn effective_tint(&self) -> Option<[u8; 4]> {
        if let Some(t_rgba) = self.tint_rgba {
            let amt = self.tint_amount.clamp(0.0, 1.0);
            if amt > 0.001 {
                return Some([t_rgba[0], t_rgba[1], t_rgba[2], (amt * 255.0).round() as u8]);
            }
        }
        let has_channel_shift = (self.red_mul - 1.0).abs() > 0.01
            || (self.green_mul - 1.0).abs() > 0.01
            || (self.blue_mul - 1.0).abs() > 0.01
            || self.red_off.abs() > 0.5
            || self.green_off.abs() > 0.5
            || self.blue_off.abs() > 0.5;
        if has_channel_shift {
            let r = (128.0 * self.red_mul + self.red_off).clamp(0.0, 255.0) as u8;
            let g = (128.0 * self.green_mul + self.green_off).clamp(0.0, 255.0) as u8;
            let b = (128.0 * self.blue_mul + self.blue_off).clamp(0.0, 255.0) as u8;
            Some([r, g, b, 90])
        } else {
            None
        }
    }

    fn effective_tint_amount(&self) -> f32 {
        if self.tint_rgba.is_some() && self.tint_amount > 0.001 {
            self.tint_amount.clamp(0.0, 1.0)
        } else if self.effective_tint().is_some() {
            0.35
        } else {
            0.0
        }
    }

    fn effective_alpha(&self) -> f32 {
        (self.alpha_mul + self.alpha_off / 255.0).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Debug)]
enum EaseCurve {
    Linear,
    QuadAccel(f64),
    CustomPoints(Vec<(f64, f64)>),
}

fn is_bezier_chain(len: usize) -> bool {
    len >= 4 && (len - 1) % 3 == 0
}

fn cubic(p0: f64, p1: f64, p2: f64, p3: f64, u: f64) -> f64 {
    let omt = 1.0 - u;
    omt * omt * omt * p0 + 3.0 * omt * omt * u * p1 + 3.0 * omt * u * u * p2 + u * u * u * p3
}

impl EaseCurve {
    fn sample(&self, raw_t: f64) -> f64 {
        let t = raw_t.clamp(0.0, 1.0);
        match self {
            EaseCurve::Linear => t,
            EaseCurve::QuadAccel(accel) => {
                let s = (accel / 100.0).clamp(-1.0, 1.0);
                t + s * t * (1.0 - t)
            }
            EaseCurve::CustomPoints(pts) => {
                if pts.len() < 2 {
                    return t;
                }
                if is_bezier_chain(pts.len()) {
                    let mut start = 0;
                    while start + 4 < pts.len() && t > pts[start + 3].0 {
                        start += 3;
                    }
                    let (p0, p1, p2, p3) =
                        (pts[start], pts[start + 1], pts[start + 2], pts[start + 3]);
                    let (mut lo, mut hi) = (0.0f64, 1.0f64);
                    for _ in 0..30 {
                        let mid = (lo + hi) * 0.5;
                        if cubic(p0.0, p1.0, p2.0, p3.0, mid) < t {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    return cubic(p0.1, p1.1, p2.1, p3.1, (lo + hi) * 0.5);
                }
                for win in pts.windows(2) {
                    let (x0, y0) = win[0];
                    let (x1, y1) = win[1];
                    if t >= x0 && t <= x1 {
                        let span = (x1 - x0).max(1e-6);
                        let k = (t - x0) / span;
                        return y0 + (y1 - y0) * k;
                    }
                }
                pts.last().map(|p| p.1).unwrap_or(t)
            }
        }
    }
}

#[derive(Clone, Debug)]
enum FillPaint {
    Solid([u8; 4]),
    LinearGradient {
        stops: Vec<GradientStop>,
        matrix: Mat2D,
    },
    RadialGradient {
        stops: Vec<GradientStop>,
        matrix: Mat2D,
        focal_ratio: f32,
    },
    Bitmap {
        bitmap_id: u32,
        matrix: Option<Mat2D>,
    },
}

impl FillPaint {
    fn representative_rgba(&self) -> [u8; 4] {
        match self {
            FillPaint::Solid(c) => *c,
            FillPaint::LinearGradient { stops, .. } | FillPaint::RadialGradient { stops, .. } => {
                if stops.is_empty() {
                    [128, 128, 128, 255]
                } else if stops.len() == 1 {
                    stops[0].rgba
                } else {
                    let mid = stops.len() / 2;
                    lerp_rgba(stops[0].rgba, stops[mid].rgba, 0.5)
                }
            }
            FillPaint::Bitmap { .. } => [255, 255, 255, 255],
        }
    }

    fn paint(&self) -> Option<Paint> {
        match self {
            FillPaint::Solid(_) => None,
            FillPaint::LinearGradient { stops, matrix } => Some(Paint::Linear {
                stops: stops.clone(),
                matrix: matrix.to_array(),
            }),
            FillPaint::RadialGradient { stops, matrix, focal_ratio } => Some(Paint::Radial {
                stops: stops.clone(),
                matrix: matrix.to_array(),
                focal_ratio: *focal_ratio,
            }),
            FillPaint::Bitmap { matrix, .. } => matrix.map(|m| Paint::Bitmap {
                matrix: [m.a / 20.0, m.b / 20.0, m.c / 20.0, m.d / 20.0, m.tx, m.ty],
            }),
        }
    }

    fn bitmap_id(&self) -> Option<u32> {
        match self {
            FillPaint::Bitmap { bitmap_id, .. } => Some(*bitmap_id),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum SegOp {
    Line((f64, f64), (f64, f64)),
    Quad((f64, f64), (f64, f64), (f64, f64)),
}

#[derive(Clone, Debug)]
enum SymbolElement {
    Shape(u32, Mat2D),
    Bitmap(u32, Mat2D),
    Text(u32, Mat2D),
    Symbol {
        name: String,
        mat: Mat2D,
        is_graphic: bool,
        first_frame: usize,
        loop_mode: String,
        blend: BlendOp,
        color_fx: ColorEffect,
        filters: Vec<FilterSpec>,
        pivot: (f64, f64),
    },
}

#[derive(Clone, Debug)]
struct KeyframeRecord {
    start: usize,
    duration: usize,
    tween_type: String,
    curve: EaseCurve,
    spin: (i8, u32),
    sound_in: f64,
    sound_out: Option<f64>,
    envelope: Vec<(f64, f32, f32)>,
    elems: Vec<SymbolElement>,
    sound_name: Option<String>,
    sound_sync: String,
    sound_loop_count: usize,
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
struct ParsedLayer {
    index: usize,
    name: String,
    layer_type: String,
    parent_index: Option<usize>,
    is_camera: bool,
    keyframes: Vec<KeyframeRecord>,
    frames: Vec<Vec<SymbolElement>>,
}

#[derive(Clone, Debug)]
struct LibraryTemplate {
    layers: Vec<ParsedLayer>,
    total_frames: usize,
}

fn open_clean_fla_zip(fla_path: &Path) -> Result<ZipArchive<Cursor<Vec<u8>>>> {
    let mut raw = fs::read(fla_path)?;
    if let Some(eocd_pos) = raw.windows(4).rposition(|w| w == [0x50, 0x4b, 0x05, 0x06]) {
        if eocd_pos + 22 <= raw.len() {
            let comment_len =
                u16::from_le_bytes([raw[eocd_pos + 20], raw[eocd_pos + 21]]) as usize;
            let exact_end = (eocd_pos + 22 + comment_len).min(raw.len());
            raw.truncate(exact_end);
        }
    }
    Ok(ZipArchive::new(Cursor::new(raw))?)
}

fn read_zip_string(archive: &mut ZipArchive<Cursor<Vec<u8>>>, name: &str) -> Result<String> {
    let mut file = archive.by_name(name)?;
    let mut text = String::new();
    file.read_to_string(&mut text)?;
    Ok(text)
}

fn read_zip_bytes(archive: &mut ZipArchive<Cursor<Vec<u8>>>, name: &str) -> Result<Vec<u8>> {
    let mut file = archive.by_name(name)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

fn normalize_lib_path(p: &str) -> String {
    let clean = p.replace('\\', "/");
    clean.trim_start_matches("./").trim_start_matches('/').to_string()
}

fn parse_hex_color(hex: &str, alpha: f32) -> [u8; 4] {
    let clean = hex.trim_start_matches('#');
    let r = u8::from_str_radix(clean.get(0..2).unwrap_or("00"), 16).unwrap_or(0);
    let g = u8::from_str_radix(clean.get(2..4).unwrap_or("00"), 16).unwrap_or(0);
    let b = u8::from_str_radix(clean.get(4..6).unwrap_or("00"), 16).unwrap_or(0);
    let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
    [r, g, b, a]
}

fn parse_blend_mode(mode: Option<&str>) -> BlendOp {
    match mode.unwrap_or("normal") {
        "multiply" => BlendOp::Multiply,
        "screen" => BlendOp::Screen,
        "overlay" => BlendOp::Overlay,
        "darken" => BlendOp::Darken,
        "lighten" => BlendOp::Lighten,
        "hardlight" => BlendOp::HardLight,
        "softlight" => BlendOp::SoftLight,
        "difference" => BlendOp::Difference,
        "exclusion" => BlendOp::Exclusion,
        "add" => BlendOp::Add,
        "subtract" => BlendOp::Subtract,
        "invert" => BlendOp::Invert,
        "alpha" => BlendOp::Alpha,
        "erase" => BlendOp::Erase,
        "layer" => BlendOp::Layer,
        _ => BlendOp::Normal,
    }
}

fn parse_color_effect(node: Node) -> ColorEffect {
    let mut fx = ColorEffect::identity();
    if let Some(c) = node.descendants().find(|n| n.has_tag_name("Color")) {
        if let Some(rm) = c.attribute("redMultiplier").and_then(|v| v.parse::<f32>().ok()) {
            fx.red_mul = rm;
        }
        if let Some(gm) = c.attribute("greenMultiplier").and_then(|v| v.parse::<f32>().ok()) {
            fx.green_mul = gm;
        }
        if let Some(bm) = c.attribute("blueMultiplier").and_then(|v| v.parse::<f32>().ok()) {
            fx.blue_mul = bm;
        }
        if let Some(am) = c.attribute("alphaMultiplier").and_then(|v| v.parse::<f32>().ok()) {
            fx.alpha_mul = am.clamp(0.0, 1.0);
        }
        if let Some(ro) = c.attribute("redOffset").and_then(|v| v.parse::<f32>().ok()) {
            fx.red_off = ro;
        }
        if let Some(go) = c.attribute("greenOffset").and_then(|v| v.parse::<f32>().ok()) {
            fx.green_off = go;
        }
        if let Some(bo) = c.attribute("blueOffset").and_then(|v| v.parse::<f32>().ok()) {
            fx.blue_off = bo;
        }
        if let Some(ao) = c.attribute("alphaOffset").and_then(|v| v.parse::<f32>().ok()) {
            fx.alpha_off = ao;
        }
        if let Some(tm) = c.attribute("tintMultiplier").and_then(|v| v.parse::<f32>().ok()) {
            let color = c.attribute("tintColor").unwrap_or("#000000");
            fx.tint_rgba = Some(parse_hex_color(color, 1.0));
            fx.tint_amount = tm.clamp(0.0, 1.0);
        } else if let Some(bright) = c.attribute("brightness").and_then(|v| v.parse::<f32>().ok()) {
            let pct = if bright.abs() <= 1.0 {
                bright
            } else {
                bright / 100.0
            };
            if pct >= 0.0 {
                fx.tint_rgba = Some([255, 255, 255, 255]);
                fx.tint_amount = pct.clamp(0.0, 1.0);
            } else {
                fx.tint_rgba = Some([0, 0, 0, 255]);
                fx.tint_amount = (-pct).clamp(0.0, 1.0);
            }
        }
    }
    fx
}

fn parse_filters(node: Node) -> Vec<FilterSpec> {
    let mut out = Vec::new();
    for child in node.descendants() {
        if child.has_tag_name("DropShadowFilter") {
            let blur_x = child.attribute("blurX").and_then(|v| v.parse::<f64>().ok()).unwrap_or(5.0);
            let blur_y = child.attribute("blurY").and_then(|v| v.parse::<f64>().ok()).unwrap_or(5.0);
            let dist = child.attribute("distance").and_then(|v| v.parse::<f64>().ok()).unwrap_or(5.0);
            let angle_deg = child.attribute("angle").and_then(|v| v.parse::<f64>().ok()).unwrap_or(45.0);
            let strength = child.attribute("strength").and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
            let color = child.attribute("color").unwrap_or("#000000");
            let alpha = child.attribute("alpha").and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
            let rad = angle_deg.to_radians();
            out.push(FilterSpec::DropShadow {
                dx: dist * rad.cos(),
                dy: dist * rad.sin(),
                blur: (blur_x + blur_y) * 0.5,
                rgba: parse_hex_color(color, (alpha * strength).clamp(0.0, 1.0)),
            });
        } else if child.has_tag_name("GlowFilter") {
            let blur_x = child.attribute("blurX").and_then(|v| v.parse::<f64>().ok()).unwrap_or(6.0);
            let blur_y = child.attribute("blurY").and_then(|v| v.parse::<f64>().ok()).unwrap_or(6.0);
            let strength = child.attribute("strength").and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
            let color = child.attribute("color").unwrap_or("#FFFF00");
            let alpha = child.attribute("alpha").and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
            out.push(FilterSpec::Glow {
                blur: (blur_x + blur_y) * 0.5,
                rgba: parse_hex_color(color, (alpha * strength).clamp(0.0, 1.0)),
            });
        } else if child.has_tag_name("BlurFilter") {
            let blur_x = child.attribute("blurX").and_then(|v| v.parse::<f64>().ok()).unwrap_or(4.0);
            let blur_y = child.attribute("blurY").and_then(|v| v.parse::<f64>().ok()).unwrap_or(4.0);
            out.push(FilterSpec::Glow {
                blur: (blur_x + blur_y) * 0.5,
                rgba: [255, 255, 255, 64],
            });
        } else if child.has_tag_name("BevelFilter") {
            let blur_x = child.attribute("blurX").and_then(|v| v.parse::<f64>().ok()).unwrap_or(4.0);
            let blur_y = child.attribute("blurY").and_then(|v| v.parse::<f64>().ok()).unwrap_or(4.0);
            let dist = child.attribute("distance").and_then(|v| v.parse::<f64>().ok()).unwrap_or(4.0);
            let angle_deg = child.attribute("angle").and_then(|v| v.parse::<f64>().ok()).unwrap_or(45.0);
            let hi_col = child.attribute("highlightColor").unwrap_or("#FFFFFF");
            let hi_alpha = child.attribute("highlightAlpha").and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
            let sh_col = child.attribute("shadowColor").unwrap_or("#000000");
            let sh_alpha = child.attribute("shadowAlpha").and_then(|v| v.parse::<f32>().ok()).unwrap_or(1.0);
            let rad = angle_deg.to_radians();
            out.push(FilterSpec::DropShadow {
                dx: dist * rad.cos(),
                dy: dist * rad.sin(),
                blur: (blur_x + blur_y) * 0.5,
                rgba: parse_hex_color(sh_col, sh_alpha),
            });
            out.push(FilterSpec::Glow {
                blur: ((blur_x + blur_y) * 0.5).max(1.0),
                rgba: parse_hex_color(hi_col, hi_alpha * 0.5),
            });
        }
    }
    out
}

fn parse_ease_curve(frame: Node) -> EaseCurve {
    if let Some(custom) = frame.descendants().find(|n| n.has_tag_name("CustomEase")) {
        let mut pts: Vec<(f64, f64)> = custom
            .descendants()
            .filter(|n| n.has_tag_name("Point"))
            .map(|p| {
                let x = p.attribute("x").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
                let y = p.attribute("y").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
                (x, y)
            })
            .collect();
        if pts.len() >= 2 {
            if !is_bezier_chain(pts.len()) {
                pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            }
            return EaseCurve::CustomPoints(pts);
        }
    }

    if let Some(ease) = frame.descendants().find(|n| n.has_tag_name("Ease")) {
        if let Some(intensity) = ease.attribute("intensity").and_then(|v| v.parse::<f64>().ok()) {
            if intensity.abs() > 0.01 {
                return EaseCurve::QuadAccel(intensity);
            }
        }
        if let Some(method) = ease.attribute("method") {
            return match method {
                "quadIn" => EaseCurve::CustomPoints(vec![(0.0, 0.0), (0.55, 0.085), (0.68, 0.53), (1.0, 1.0)]),
                "quadOut" => EaseCurve::CustomPoints(vec![(0.0, 0.0), (0.25, 0.46), (0.45, 0.94), (1.0, 1.0)]),
                "quadInOut" => EaseCurve::CustomPoints(vec![(0.0, 0.0), (0.455, 0.03), (0.515, 0.955), (1.0, 1.0)]),
                "cubicIn" => EaseCurve::CustomPoints(vec![(0.0, 0.0), (0.55, 0.055), (0.675, 0.19), (1.0, 1.0)]),
                "cubicOut" => EaseCurve::CustomPoints(vec![(0.0, 0.0), (0.215, 0.61), (0.355, 1.0), (1.0, 1.0)]),
                "cubicInOut" => EaseCurve::CustomPoints(vec![(0.0, 0.0), (0.645, 0.045), (0.355, 1.0), (1.0, 1.0)]),
                "quartInOut" => EaseCurve::CustomPoints(vec![(0.0, 0.0), (0.77, 0.0), (0.175, 1.0), (1.0, 1.0)]),
                "quintInOut" => EaseCurve::CustomPoints(vec![(0.0, 0.0), (0.86, 0.0), (0.07, 1.0), (1.0, 1.0)]),
                "sineInOut" => EaseCurve::CustomPoints(vec![(0.0, 0.0), (0.445, 0.05), (0.55, 0.95), (1.0, 1.0)]),
                "expoInOut" => EaseCurve::CustomPoints(vec![(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]),
                "backInOut" => EaseCurve::CustomPoints(vec![(0.0, 0.0), (0.68, -0.55), (0.265, 1.55), (1.0, 1.0)]),
                _ => EaseCurve::Linear,
            };
        }
    }

    if let Some(accel) = frame.attribute("acceleration").and_then(|v| v.parse::<f64>().ok()) {
        if accel.abs() > 0.01 {
            return EaseCurve::QuadAccel(accel);
        }
    }

    EaseCurve::Linear
}

fn parse_twip_coord(tok: &str) -> f64 {
    let clean = match tok.find('S') {
        Some(idx) if idx > 0 => &tok[..idx],
        _ => tok,
    };
    let (neg, body) = if let Some(rest) = clean.strip_prefix('-') {
        (true, rest)
    } else {
        (false, clean)
    };
    let val = if let Some(hex) = body.strip_prefix('#') {
        let mut parts = hex.split('.');
        let int_str = parts.next().unwrap_or("0");
        let frac_str = parts.next().unwrap_or("");
        let raw_int = u32::from_str_radix(int_str, 16).unwrap_or(0);
        let signed_int = if !neg && int_str.len() <= 6 && (raw_int & 0x0080_0000) != 0 {
            (raw_int | 0xFF00_0000) as i32 as f64
        } else {
            raw_int as i32 as f64
        };
        let frac = if frac_str.is_empty() {
            0.0
        } else {
            let f_val = u32::from_str_radix(frac_str, 16).unwrap_or(0) as f64;
            let denom = 16f64.powi(frac_str.len() as i32);
            f_val / denom
        };
        let twips = signed_int + frac;
        twips / 20.0
    } else {
        body.parse::<f64>().unwrap_or(0.0) / 20.0
    };
    if neg { -val } else { val }
}

fn tokenize_xfl_edges(edges: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for ch in edges.chars() {
        match ch {
            '!' | '|' | '/' | '[' | ']' => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
                tokens.push(ch.to_string());
            }
            '-' if !cur.is_empty() => {
                tokens.push(std::mem::take(&mut cur));
                cur.push('-');
            }
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

fn parse_xfl_segments(edges: &str) -> Vec<SegOp> {
    let mut ops = Vec::new();
    let tokens = tokenize_xfl_edges(edges);
    let mut i = 0;
    let mut cur = (0.0, 0.0);

    while i < tokens.len() {
        match tokens[i].as_str() {
            "!" => {
                if i + 2 < tokens.len() {
                    cur = (
                        parse_twip_coord(&tokens[i + 1]),
                        parse_twip_coord(&tokens[i + 2]),
                    );
                    i += 3;
                } else {
                    break;
                }
            }
            "|" | "/" => {
                if i + 2 < tokens.len() {
                    let next = (
                        parse_twip_coord(&tokens[i + 1]),
                        parse_twip_coord(&tokens[i + 2]),
                    );
                    ops.push(SegOp::Line(cur, next));
                    cur = next;
                    i += 3;
                } else {
                    break;
                }
            }
            "[" | "]" => {
                if i + 4 < tokens.len() {
                    let ctrl = (
                        parse_twip_coord(&tokens[i + 1]),
                        parse_twip_coord(&tokens[i + 2]),
                    );
                    let next = (
                        parse_twip_coord(&tokens[i + 3]),
                        parse_twip_coord(&tokens[i + 4]),
                    );
                    ops.push(SegOp::Quad(cur, ctrl, next));
                    cur = next;
                    i += 5;
                } else {
                    break;
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    ops
}

fn measure_camera_bounds(sym_root: Node) -> (f64, f64) {
    let mut max_x = 0.0f64;
    let mut max_y = 0.0f64;
    for edge in sym_root.descendants().filter(|n| n.has_tag_name("Edge")) {
        if let Some(raw) = edge.attribute("edges") {
            for op in parse_xfl_segments(raw) {
                match op {
                    SegOp::Line(p0, p1) => {
                        max_x = max_x.max(p0.0.abs()).max(p1.0.abs());
                        max_y = max_y.max(p0.1.abs()).max(p1.1.abs());
                    }
                    SegOp::Quad(p0, c, p1) => {
                        max_x = max_x.max(p0.0.abs()).max(c.0.abs()).max(p1.0.abs());
                        max_y = max_y.max(p0.1.abs()).max(c.1.abs()).max(p1.1.abs());
                    }
                }
            }
        }
    }
    if max_x > 10.0 && max_y > 10.0 {
        (max_x * 2.0, max_y * 2.0)
    } else {
        (0.0, 0.0)
    }
}

fn approx_eq(a: (f64, f64), b: (f64, f64)) -> bool {
    (a.0 - b.0).abs() < 0.08 && (a.1 - b.1).abs() < 0.08
}

fn stitch_segments_to_svg(segs: Vec<SegOp>, close_loops: bool) -> String {
    if segs.is_empty() {
        return String::new();
    }

    let mut used = vec![false; segs.len()];
    let mut svg = String::new();

    for start_idx in 0..segs.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;

        let (start_pt, mut cur_pt) = match segs[start_idx] {
            SegOp::Line(p0, p1) => {
                svg.push_str(&format!(
                    "M{:.2} {:.2} L{:.2} {:.2} ",
                    p0.0, p0.1, p1.0, p1.1
                ));
                (p0, p1)
            }
            SegOp::Quad(p0, c, p1) => {
                svg.push_str(&format!(
                    "M{:.2} {:.2} Q{:.2} {:.2} {:.2} {:.2} ",
                    p0.0, p0.1, c.0, c.1, p1.0, p1.1
                ));
                (p0, p1)
            }
        };

        loop {
            if close_loops && approx_eq(cur_pt, start_pt) {
                svg.push_str("Z ");
                break;
            }

            let mut found = None;
            for j in 0..segs.len() {
                if used[j] {
                    continue;
                }
                match segs[j] {
                    SegOp::Line(p0, p1) if approx_eq(p0, cur_pt) => {
                        found = Some((j, false, p1));
                        break;
                    }
                    SegOp::Line(p0, p1) if approx_eq(p1, cur_pt) => {
                        found = Some((j, true, p0));
                        break;
                    }
                    SegOp::Quad(p0, _, p1) if approx_eq(p0, cur_pt) => {
                        found = Some((j, false, p1));
                        break;
                    }
                    SegOp::Quad(p0, _, p1) if approx_eq(p1, cur_pt) => {
                        found = Some((j, true, p0));
                        break;
                    }
                    _ => {}
                }
            }

            if let Some((j, reversed, next_pt)) = found {
                used[j] = true;
                match segs[j] {
                    SegOp::Line(p0, p1) => {
                        let dst = if reversed { p0 } else { p1 };
                        svg.push_str(&format!("L{:.2} {:.2} ", dst.0, dst.1));
                    }
                    SegOp::Quad(p0, c, p1) => {
                        let dst = if reversed { p0 } else { p1 };
                        svg.push_str(&format!(
                            "Q{:.2} {:.2} {:.2} {:.2} ",
                            c.0, c.1, dst.0, dst.1
                        ));
                    }
                }
                cur_pt = next_pt;
            } else {
                if close_loops {
                    svg.push_str("Z ");
                }
                break;
            }
        }
    }

    svg.trim().to_string()
}

fn parse_matrix_from_elem(mat: Node) -> Mat2D {
    Mat2D {
        a: mat.attribute("a").and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0),
        b: mat.attribute("b").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0),
        c: mat.attribute("c").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0),
        d: mat.attribute("d").and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0),
        tx: mat.attribute("tx").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0),
        ty: mat.attribute("ty").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0),
    }
}

fn parse_matrix(node: Node) -> Mat2D {
    if let Some(mat) = node
        .children()
        .find(|n| n.has_tag_name("matrix"))
        .and_then(|m| m.descendants().find(|n| n.has_tag_name("Matrix")))
    {
        parse_matrix_from_elem(mat)
    } else {
        Mat2D::identity()
    }
}

fn parse_gradient_stops(grad_node: Node) -> Vec<GradientStop> {
    let mut stops: Vec<GradientStop> = grad_node
        .descendants()
        .filter(|n| n.has_tag_name("GradientEntry"))
        .map(|entry| {
            let color = entry.attribute("color").unwrap_or("#000000");
            let alpha = entry
                .attribute("alpha")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(1.0);
            let ratio = entry
                .attribute("ratio")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            GradientStop {
                ratio,
                rgba: parse_hex_color(color, alpha),
            }
        })
        .collect();
    stops.sort_by(|a, b| a.ratio.partial_cmp(&b.ratio).unwrap_or(std::cmp::Ordering::Equal));
    stops
}

fn parse_fill_paint(
    fill_style: Node,
    bitmap_name_map: &HashMap<String, u32>,
) -> FillPaint {
    if let Some(solid) = fill_style.descendants().find(|n| n.has_tag_name("SolidColor")) {
        let color = solid.attribute("color").unwrap_or("#000000");
        let alpha = solid
            .attribute("alpha")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(1.0);
        return FillPaint::Solid(parse_hex_color(color, alpha));
    }

    if let Some(lin) = fill_style
        .descendants()
        .find(|n| n.has_tag_name("LinearGradient"))
    {
        let stops = parse_gradient_stops(lin);
        let matrix = parse_matrix(lin);
        return FillPaint::LinearGradient { stops, matrix };
    }

    if let Some(rad) = fill_style
        .descendants()
        .find(|n| n.has_tag_name("RadialGradient"))
    {
        let stops = parse_gradient_stops(rad);
        let matrix = parse_matrix(rad);
        let focal_ratio = rad
            .attribute("focalPointRatio")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0)
            .clamp(-0.99, 0.99);
        return FillPaint::RadialGradient {
            stops,
            matrix,
            focal_ratio,
        };
    }

    if let Some(bmp_fill) = fill_style.descendants().find(|n| n.has_tag_name("BitmapFill")) {
        if let Some(path) = bmp_fill.attribute("bitmapPath") {
            let norm = normalize_lib_path(path);
            if let Some(&id) = bitmap_name_map.get(&norm) {
                let matrix = bmp_fill
                    .descendants()
                    .find(|n| n.has_tag_name("Matrix"))
                    .map(parse_matrix_from_elem);
                return FillPaint::Bitmap {
                    bitmap_id: id,
                    matrix,
                };
            }
        }
    }

    FillPaint::Solid([0, 0, 0, 255])
}

fn extract_shapes_from_node(
    node: Node,
    next_id: &mut u32,
    out_symbols: &mut Vec<VectorSymbol>,
    bitmap_name_map: &HashMap<String, u32>,
) -> Vec<u32> {
    let mut created_ids = Vec::new();

    for shape in node.descendants().filter(|n| n.has_tag_name("DOMShape")) {
        let mut fills: HashMap<u32, FillPaint> = HashMap::new();
        let mut strokes: HashMap<u32, ([u8; 4], f64)> = HashMap::new();

        for fill_style in shape.descendants().filter(|n| n.has_tag_name("FillStyle")) {
            let idx = fill_style
                .attribute("index")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(1);
            fills.insert(idx, parse_fill_paint(fill_style, bitmap_name_map));
        }

        for stroke_style in shape.descendants().filter(|n| n.has_tag_name("StrokeStyle")) {
            let idx = stroke_style
                .attribute("index")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(1);
            let stroke_inner = stroke_style
                .descendants()
                .find(|n| {
                    n.has_tag_name("SolidStroke")
                        || n.has_tag_name("LinearGradientStroke")
                        || n.has_tag_name("RadialGradientStroke")
                        || n.has_tag_name("BitmapStroke")
                });
            let weight = stroke_inner
                .and_then(|s| s.attribute("weight"))
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(1.0);
            let scale_mode = stroke_inner
                .and_then(|s| s.attribute("scaleMode"))
                .unwrap_or("normal");
            let weight = match scale_mode {
                "none" => weight.min(2.0),
                _ => weight,
            };
            let rgba = if let Some(solid) = stroke_style
                .descendants()
                .find(|n| n.has_tag_name("SolidColor"))
            {
                let color = solid.attribute("color").unwrap_or("#000000");
                let alpha = solid
                    .attribute("alpha")
                    .and_then(|v| v.parse::<f32>().ok())
                    .unwrap_or(1.0);
                parse_hex_color(color, alpha)
            } else if let Some(entry) = stroke_style
                .descendants()
                .find(|n| n.has_tag_name("GradientEntry"))
            {
                let color = entry.attribute("color").unwrap_or("#000000");
                let alpha = entry
                    .attribute("alpha")
                    .and_then(|v| v.parse::<f32>().ok())
                    .unwrap_or(1.0);
                parse_hex_color(color, alpha)
            } else {
                [0, 0, 0, 255]
            };
            strokes.insert(idx, (rgba, weight));
        }

        let mut fill_segs: BTreeMap<u32, Vec<SegOp>> = BTreeMap::new();
        let mut stroke_segs: BTreeMap<u32, Vec<SegOp>> = BTreeMap::new();

        for edge in shape.descendants().filter(|n| n.has_tag_name("Edge")) {
            if let Some(raw_edges) = edge.attribute("edges") {
                if let Some(f1) = edge
                    .attribute("fillStyle1")
                    .and_then(|v| v.parse::<u32>().ok())
                    .filter(|&v| v > 0)
                {
                    fill_segs
                        .entry(f1)
                        .or_default()
                        .extend(parse_xfl_segments(raw_edges));
                }
                if let Some(f0) = edge
                    .attribute("fillStyle0")
                    .and_then(|v| v.parse::<u32>().ok())
                    .filter(|&v| v > 0)
                {
                    let reversed: Vec<SegOp> = parse_xfl_segments(raw_edges)
                        .into_iter()
                        .rev()
                        .map(|op| match op {
                            SegOp::Line(a, b) => SegOp::Line(b, a),
                            SegOp::Quad(a, c, b) => SegOp::Quad(b, c, a),
                        })
                        .collect();
                    fill_segs.entry(f0).or_default().extend(reversed);
                }
                if let Some(s) = edge
                    .attribute("strokeStyle")
                    .and_then(|v| v.parse::<u32>().ok())
                    .filter(|&v| v > 0)
                {
                    stroke_segs
                        .entry(s)
                        .or_default()
                        .extend(parse_xfl_segments(raw_edges));
                }
            }
        }

        for (fill_idx, segs) in fill_segs {
            let svg_path = stitch_segments_to_svg(segs, true);
            if svg_path.is_empty() {
                continue;
            }
            let (fill_rgba, bitmap_id) = match fills.get(&fill_idx) {
                Some(paint) => (paint.representative_rgba(), paint.bitmap_id()),
                None => ([0, 0, 0, 255], None),
            };
            let paint = fills.get(&fill_idx).and_then(FillPaint::paint);
            let id = *next_id;
            *next_id += 1;
            out_symbols.push(VectorSymbol {
                id,
                svg_path,
                fill_rgba,
                paint,
                stroke_width: None,
                bitmap_id,
            });
            created_ids.push(id);
        }

        for (stroke_idx, segs) in stroke_segs {
            let svg_path = stitch_segments_to_svg(segs, false);
            if svg_path.is_empty() {
                continue;
            }
            let (fill_rgba, weight) = *strokes.get(&stroke_idx).unwrap_or(&([0, 0, 0, 255], 1.0));
            let id = *next_id;
            *next_id += 1;
            out_symbols.push(VectorSymbol {
                id,
                svg_path,
                fill_rgba,
                paint: None,
                stroke_width: Some(weight.max(0.5)),
                bitmap_id: None,
            });
            created_ids.push(id);
        }
    }

    created_ids
}

fn parse_text_node(
    text_node: Node,
    next_text_id: &mut u32,
    out_texts: &mut Vec<TextAsset>,
) -> Option<u32> {
    let mut full_text = String::new();
    let mut font_face: Option<String> = None;
    let mut size: Option<f32> = None;
    let mut rgba: Option<[u8; 4]> = None;
    let mut bold = false;
    let mut italic = false;
    let mut align = 0u8;
    let mut line_spacing = 2.0f32;

    let runs: Vec<Node> = text_node
        .descendants()
        .filter(|n| n.has_tag_name("DOMTextRun"))
        .collect();

    for (r_idx, run) in runs.iter().enumerate() {
        let mut run_text = String::new();
        for chars_node in run.descendants().filter(|n| n.has_tag_name("characters")) {
            if let Some(t) = chars_node.text() {
                run_text.push_str(&t.replace('\r', "\n"));
            }
        }
        if r_idx > 0 && !full_text.ends_with('\n') && !run_text.starts_with('\n') && !run_text.is_empty() {
            if run.attribute("breakAfter") == Some("true")
                || runs
                    .get(r_idx - 1)
                    .and_then(|prev| prev.attribute("breakAfter"))
                    == Some("true")
            {
                full_text.push('\n');
            }
        }
        full_text.push_str(&run_text);

        if let Some(attrs) = run.descendants().find(|n| n.has_tag_name("DOMTextAttrs")) {
            if font_face.is_none() {
                if let Some(face) = attrs.attribute("face") {
                    font_face = Some(face.to_string());
                }
            }
            if size.is_none() {
                if let Some(sz) = attrs.attribute("size").and_then(|v| v.parse::<f32>().ok()) {
                    size = Some(sz);
                }
            }
            if rgba.is_none() {
                if let Some(col) = attrs.attribute("fillColor") {
                    let alpha = attrs
                        .attribute("alpha")
                        .and_then(|v| v.parse::<f32>().ok())
                        .unwrap_or(1.0);
                    rgba = Some(parse_hex_color(col, alpha));
                }
            }
            if attrs.attribute("bold") == Some("true") {
                bold = true;
            }
            if attrs.attribute("italic") == Some("true") {
                italic = true;
            }
            if let Some(al) = attrs.attribute("alignment") {
                align = match al {
                    "center" => 1,
                    "right" => 2,
                    _ => 0,
                };
            }
            if let Some(ls) = attrs.attribute("lineSpacing").and_then(|v| v.parse::<f32>().ok()) {
                line_spacing = ls;
            }
        }
    }

    if full_text.is_empty() {
        for txt in text_node.descendants().filter(|n| n.has_tag_name("text")) {
            if let Some(t) = txt.text() {
                full_text.push_str(&t.replace('\r', "\n"));
            }
        }
    }

    if full_text.trim_end_matches('\n').is_empty() {
        return None;
    }

    let box_width = text_node
        .attribute("width")
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0);

    let id = *next_text_id;
    *next_text_id += 1;
    out_texts.push(TextAsset {
        id,
        text: full_text,
        font_face: font_face.unwrap_or_else(|| "Arial".to_string()),
        size: size.unwrap_or(24.0),
        rgba: rgba.unwrap_or([0, 0, 0, 255]),
        bold,
        italic,
        align,
        width: box_width,
        line_spacing,
    });
    Some(id)
}

fn parse_element_node(
    elem: Node,
    parent_mat: Mat2D,
    next_id: &mut u32,
    next_text_id: &mut u32,
    out_symbols: &mut Vec<VectorSymbol>,
    out_texts: &mut Vec<TextAsset>,
    bitmap_name_map: &HashMap<String, u32>,
    out_elems: &mut Vec<SymbolElement>,
) {
    if elem.has_tag_name("DOMGroup") {
        let group_mat = parent_mat;
        if let Some(members) = elem.children().find(|n| n.has_tag_name("members")) {
            for child in members.children().filter(|n| n.is_element()) {
                parse_element_node(
                    child,
                    group_mat,
                    next_id,
                    next_text_id,
                    out_symbols,
                    out_texts,
                    bitmap_name_map,
                    out_elems,
                );
            }
        }
    } else if elem.has_tag_name("DOMSymbolInstance") {
        if let Some(lib_item) = elem.attribute("libraryItemName") {
            let is_graphic = elem.attribute("symbolType") == Some("graphic");
            let first_frame = elem
                .attribute("firstFrame")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            let loop_mode = elem.attribute("loop").unwrap_or("loop").to_string();
            let blend = parse_blend_mode(elem.attribute("blendMode"));
            let color_fx = parse_color_effect(elem);
            let filters = parse_filters(elem);
            out_elems.push(SymbolElement::Symbol {
                name: normalize_lib_path(lib_item),
                mat: parent_mat.mul(&parse_matrix(elem)),
                is_graphic,
                first_frame,
                loop_mode,
                blend,
                color_fx,
                filters,
                pivot: parse_pivot(elem),
            });
        }
    } else if elem.has_tag_name("DOMRectangleObject") || elem.has_tag_name("DOMOvalObject") {
        if let Some(path) = primitive_path(elem) {
            let mat = parent_mat.mul(&parse_matrix(elem));
            for sid in primitive_symbols(elem, path, next_id, out_symbols, bitmap_name_map) {
                out_elems.push(SymbolElement::Shape(sid, mat));
            }
        }
    } else if elem.has_tag_name("DOMBitmapInstance") {
        if let Some(lib_item) = elem.attribute("libraryItemName") {
            let norm = normalize_lib_path(lib_item);
            if let Some(&bmp_id) = bitmap_name_map.get(&norm) {
                out_elems.push(SymbolElement::Bitmap(
                    bmp_id,
                    parent_mat.mul(&parse_matrix(elem)),
                ));
            }
        }
    } else if elem.has_tag_name("DOMShape") {
        let shape_mat = parent_mat.mul(&parse_matrix(elem));
        let shape_ids = extract_shapes_from_node(elem, next_id, out_symbols, bitmap_name_map);
        for sid in shape_ids {
            out_elems.push(SymbolElement::Shape(sid, shape_mat));
        }
    } else if elem.has_tag_name("DOMStaticText")
        || elem.has_tag_name("DOMDynamicText")
        || elem.has_tag_name("DOMInputText")
        || elem.has_tag_name("DOMTLFText")
    {
        if let Some(tid) = parse_text_node(elem, next_text_id, out_texts) {
            let left = elem
                .attribute("left")
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0);
            let top = elem
                .attribute("top")
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0);
            let text_mat = parent_mat
                .mul(&parse_matrix(elem))
                .mul(&Mat2D::translate(left, top));
            out_elems.push(SymbolElement::Text(tid, text_mat));
        }
    }
}

fn parse_frame_elements(
    frame: Node,
    next_id: &mut u32,
    next_text_id: &mut u32,
    out_symbols: &mut Vec<VectorSymbol>,
    out_texts: &mut Vec<TextAsset>,
    bitmap_name_map: &HashMap<String, u32>,
) -> Vec<SymbolElement> {
    let mut elems = Vec::new();
    if let Some(elements_node) = frame.children().find(|n| n.has_tag_name("elements")) {
        for elem in elements_node.children().filter(|n| n.is_element()) {
            parse_element_node(
                elem,
                Mat2D::identity(),
                next_id,
                next_text_id,
                out_symbols,
                out_texts,
                bitmap_name_map,
                &mut elems,
            );
        }
    }
    elems
}

fn interpolate_elements(
    start_elems: &[SymbolElement],
    end_elems: &[SymbolElement],
    t: f64,
    spin: (i8, u32),
) -> Vec<SymbolElement> {
    let tf = t as f32;
    start_elems
        .iter()
        .enumerate()
        .map(|(i, el)| match (el, end_elems.get(i)) {
            (
                SymbolElement::Symbol {
                    name,
                    mat,
                    is_graphic,
                    first_frame,
                    loop_mode,
                    blend,
                    color_fx,
                    filters,
                    pivot,
                },
                Some(SymbolElement::Symbol {
                    mat: end_mat,
                    color_fx: end_fx,
                    ..
                }),
            ) => SymbolElement::Symbol {
                name: name.clone(),
                mat: mat.tween(end_mat, t, spin, *pivot),
                pivot: *pivot,
                is_graphic: *is_graphic,
                first_frame: *first_frame,
                loop_mode: loop_mode.clone(),
                blend: *blend,
                color_fx: color_fx.lerp(end_fx, tf),
                filters: filters.clone(),
            },
            (SymbolElement::Bitmap(bid, mat), Some(SymbolElement::Bitmap(_, end_mat))) => {
                SymbolElement::Bitmap(*bid, mat.lerp(end_mat, t, spin))
            }
            (SymbolElement::Shape(sid, mat), Some(SymbolElement::Shape(_, end_mat))) => {
                SymbolElement::Shape(*sid, mat.lerp(end_mat, t, spin))
            }
            (SymbolElement::Text(tid, mat), Some(SymbolElement::Text(_, end_mat))) => {
                SymbolElement::Text(*tid, mat.lerp(end_mat, t, spin))
            }
            _ => el.clone(),
        })
        .collect()
}

fn parse_pivot(elem: Node) -> (f64, f64) {
    elem.children()
        .find(|n| n.has_tag_name("transformationPoint"))
        .and_then(|n| n.children().find(|c| c.has_tag_name("Point")))
        .map_or((0.0, 0.0), |p| {
            let get = |k: &str| p.attribute(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
            (get("x"), get("y"))
        })
}

fn primitive_path(elem: Node) -> Option<String> {
    let get = |k: &str| elem.attribute(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    let (x, y, w, h) = (get("x"), get("y"), get("objectWidth"), get("objectHeight"));
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let (r, b) = (x + w, y + h);
    if elem.has_tag_name("DOMOvalObject") {
        let (cx, cy, rx, ry) = (x + w / 2.0, y + h / 2.0, w / 2.0, h / 2.0);
        let mut path = format!("M{:.2} {:.2} ", cx + rx, cy);
        let step = std::f64::consts::TAU / 8.0;
        let grow = 1.0 / (step / 2.0).cos();
        for i in 0..8 {
            let (mid, end) = (step * (i as f64 + 0.5), step * (i as f64 + 1.0));
            path.push_str(&format!(
                "Q{:.2} {:.2} {:.2} {:.2} ",
                cx + rx * grow * mid.cos(),
                cy + ry * grow * mid.sin(),
                cx + rx * end.cos(),
                cy + ry * end.sin()
            ));
        }
        return Some(path + "Z");
    }
    let k = get("topLeftRadius").clamp(0.0, w.min(h) / 2.0);
    Some(format!(
        "M{:.2} {y:.2} L{:.2} {y:.2} Q{r:.2} {y:.2} {r:.2} {:.2} L{r:.2} {:.2} \
         Q{r:.2} {b:.2} {:.2} {b:.2} L{:.2} {b:.2} Q{x:.2} {b:.2} {x:.2} {:.2} \
         L{x:.2} {:.2} Q{x:.2} {y:.2} {:.2} {y:.2} Z",
        x + k, r - k, y + k, b - k, r - k, x + k, b - k, y + k, x + k
    ))
}

fn primitive_symbols(
    elem: Node,
    path: String,
    next_id: &mut u32,
    out_symbols: &mut Vec<VectorSymbol>,
    bitmap_name_map: &HashMap<String, u32>,
) -> Vec<u32> {
    let mut ids = Vec::new();
    let mut push = |fill: FillPaint, stroke_width: Option<f64>| {
        let id = *next_id;
        *next_id += 1;
        out_symbols.push(VectorSymbol {
            id,
            svg_path: path.clone(),
            fill_rgba: fill.representative_rgba(),
            paint: fill.paint(),
            stroke_width,
            bitmap_id: fill.bitmap_id(),
        });
        ids.push(id);
    };
    if let Some(fill) = elem.children().find(|n| n.has_tag_name("fill")) {
        push(parse_fill_paint(fill, bitmap_name_map), None);
    }
    if let Some(stroke) = elem.children().find(|n| n.has_tag_name("stroke")) {
        let weight = stroke
            .descendants()
            .find_map(|n| n.attribute("weight"))
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(1.0);
        push(parse_fill_paint(stroke, bitmap_name_map), Some(weight));
    }
    ids
}

const MORPH_POINTS: usize = 96;
type Contour = (Vec<(f64, f64)>, bool);

fn flatten_path(path: &str) -> Vec<Contour> {
    let mut out: Vec<Contour> = Vec::new();
    let mut cmd = ' ';
    let mut nums: Vec<f64> = Vec::new();
    for token in path.split_whitespace() {
        let mut text = token;
        if let Some(first) = token.chars().next().filter(|c| c.is_ascii_alphabetic()) {
            cmd = first;
            text = &token[1..];
            nums.clear();
            if cmd == 'Z' {
                if let Some(c) = out.last_mut() {
                    c.1 = true;
                }
            }
        }
        let Ok(value) = text.parse::<f64>() else { continue };
        nums.push(value);
        match (cmd, nums.len()) {
            ('M', 2) => out.push((vec![(nums[0], nums[1])], false)),
            ('L', 2) => {
                if let Some(c) = out.last_mut() {
                    c.0.push((nums[0], nums[1]));
                }
            }
            ('Q', 4) => {
                if let Some(c) = out.last_mut() {
                    let p0 = c.0[c.0.len() - 1];
                    for i in 1..=8 {
                        let u = i as f64 / 8.0;
                        let v = 1.0 - u;
                        c.0.push((
                            v * v * p0.0 + 2.0 * v * u * nums[0] + u * u * nums[2],
                            v * v * p0.1 + 2.0 * v * u * nums[1] + u * u * nums[3],
                        ));
                    }
                }
            }
            _ => continue,
        }
        nums.clear();
    }
    out
}

fn resample(points: &[(f64, f64)]) -> Vec<(f64, f64)> {
    let dist = |a: (f64, f64), b: (f64, f64)| (b.0 - a.0).hypot(b.1 - a.1);
    let total: f64 = points.windows(2).map(|w| dist(w[0], w[1])).sum();
    let (mut seg, mut before) = (0, 0.0);
    (0..MORPH_POINTS)
        .map(|i| {
            if points.len() < 2 {
                return points[0];
            }
            let target = total * i as f64 / (MORPH_POINTS - 1) as f64;
            while seg + 2 < points.len() && before + dist(points[seg], points[seg + 1]) < target {
                before += dist(points[seg], points[seg + 1]);
                seg += 1;
            }
            let (a, b) = (points[seg], points[seg + 1]);
            let u = ((target - before) / dist(a, b).max(1e-9)).clamp(0.0, 1.0);
            (a.0 + (b.0 - a.0) * u, a.1 + (b.1 - a.1) * u)
        })
        .collect()
}

fn align_closed(from: &[(f64, f64)], to: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    let ring = &to[..to.len() - 1];
    let n = ring.len();
    let mut best = (f64::INFINITY, 0, false);
    for reverse in [false, true] {
        for shift in 0..n {
            let cost: f64 = (0..n)
                .map(|i| {
                    let j = if reverse { (shift + n - i) % n } else { (shift + i) % n };
                    (from[i].0 - ring[j].0).powi(2) + (from[i].1 - ring[j].1).powi(2)
                })
                .sum();
            if cost < best.0 {
                best = (cost, shift, reverse);
            }
        }
    }
    (0..=n)
        .map(|i| {
            let k = i % n;
            ring[if best.2 { (best.1 + n - k) % n } else { (best.1 + k) % n }]
        })
        .collect()
}

fn morph_path(a: &str, b: &str, t: f64) -> String {
    let (ca, cb) = (flatten_path(a), flatten_path(b));
    let collapse = |c: &Contour| {
        let n = c.0.len() as f64;
        let mid = (c.0.iter().map(|p| p.0).sum::<f64>() / n, c.0.iter().map(|p| p.1).sum::<f64>() / n);
        (vec![mid], c.1)
    };
    let mut out = String::new();
    for i in 0..ca.len().max(cb.len()) {
        let (Some(from), Some(to)) = (
            ca.get(i).cloned().or_else(|| cb.get(i).map(collapse)),
            cb.get(i).cloned().or_else(|| ca.get(i).map(collapse)),
        ) else {
            continue;
        };
        let closed = from.1 && to.1;
        let pa = resample(&from.0);
        let mut pb = resample(&to.0);
        if closed {
            pb = align_closed(&pa, pb);
        }
        for (j, (p, q)) in pa.iter().zip(&pb).enumerate() {
            out.push_str(&format!(
                "{}{:.2} {:.2} ",
                if j == 0 { 'M' } else { 'L' },
                p.0 + (q.0 - p.0) * t,
                p.1 + (q.1 - p.1) * t
            ));
        }
        if closed {
            out.push_str("Z ");
        }
    }
    out.trim().to_string()
}

fn morph_elements(
    start: &[SymbolElement],
    end: &[SymbolElement],
    t: f64,
    next_id: &mut u32,
    out_symbols: &mut Vec<VectorSymbol>,
) -> Vec<SymbolElement> {
    let find = |symbols: &[VectorSymbol], id: u32| symbols.iter().find(|s| s.id == id).cloned();
    let mut used = vec![false; end.len()];
    let mut out = Vec::new();
    for elem in start {
        let SymbolElement::Shape(sid, mat) = elem else {
            out.push(elem.clone());
            continue;
        };
        let Some(mut shape) = find(out_symbols, *sid) else { continue };
        let partner = end.iter().enumerate().find_map(|(i, e)| match e {
            SymbolElement::Shape(id, m) if !used[i] => find(out_symbols, *id)
                .filter(|s| s.stroke_width.is_some() == shape.stroke_width.is_some())
                .map(|s| (i, s, *m)),
            _ => None,
        });
        let Some((i, target, end_mat)) = partner else {
            out.push(elem.clone());
            continue;
        };
        used[i] = true;
        shape.svg_path = morph_path(&shape.svg_path, &target.svg_path, t);
        shape.fill_rgba = lerp_rgba(shape.fill_rgba, target.fill_rgba, t as f32);
        if let (Some(w0), Some(w1)) = (shape.stroke_width, target.stroke_width) {
            shape.stroke_width = Some(w0 + (w1 - w0) * t);
        }
        if let (
            Some(Paint::Linear { stops, .. } | Paint::Radial { stops, .. }),
            Some(Paint::Linear { stops: s1, .. } | Paint::Radial { stops: s1, .. }),
        ) = (&mut shape.paint, &target.paint)
        {
            for (a, b) in stops.iter_mut().zip(s1) {
                a.rgba = lerp_rgba(a.rgba, b.rgba, t as f32);
                a.ratio = lerp_f32(a.ratio, b.ratio, t as f32);
            }
        }
        shape.id = *next_id;
        *next_id += 1;
        out.push(SymbolElement::Shape(shape.id, mat.lerp(&end_mat, t, (0, 0))));
        out_symbols.push(shape);
    }
    out
}

fn collect_audio_cues(
    layers: &[ParsedLayer],
    offset: usize,
    limit: usize,
    templates: &HashMap<String, LibraryTemplate>,
    sounds: &HashMap<String, Vec<u8>>,
    out: &mut Vec<AudioCue>,
    depth: usize,
) {
    if depth > 16 {
        return;
    }
    let clips = |kf: &KeyframeRecord| -> Vec<String> {
        kf.elems
            .iter()
            .filter_map(|e| match e {
                SymbolElement::Symbol { name, is_graphic: false, .. } => Some(name.clone()),
                _ => None,
            })
            .collect()
    };
    for layer in layers.iter().filter(|l| l.layer_type != "guide") {
        for (k, kf) in layer.keyframes.iter().enumerate() {
            let start = offset + kf.start;
            if start >= limit {
                continue;
            }
            if let Some(bytes) = kf.sound_name.as_ref().and_then(|n| sounds.get(n)) {
                let stream = kf.sound_sync == "stream";
                let loops = if stream { 1 } else { kf.sound_loop_count };
                for l in 0..loops {
                    out.push(AudioCue {
                        start_frame: start + l * kf.duration.max(1),
                        max_frames: stream.then(|| kf.duration.min(limit - start)),
                        in_seconds: kf.sound_in,
                        out_seconds: kf.sound_out,
                        envelope: kf.envelope.clone(),
                        raw_bytes: bytes.clone(),
                    });
                }
            }
            for name in clips(kf) {
                if k > 0 && clips(&layer.keyframes[k - 1]).contains(&name) {
                    continue;
                }
                let end = layer.keyframes[k..]
                    .iter()
                    .take_while(|later| clips(later).contains(&name))
                    .last()
                    .map_or(start, |last| offset + last.start + last.duration);
                if let Some(tpl) = templates.get(&name) {
                    collect_audio_cues(&tpl.layers, start, end.min(limit), templates, sounds, out, depth + 1);
                }
            }
        }
    }
}

fn parse_timeline_layers(
    timeline_root: Node,
    next_id: &mut u32,
    next_text_id: &mut u32,
    out_symbols: &mut Vec<VectorSymbol>,
    out_texts: &mut Vec<TextAsset>,
    bitmap_name_map: &HashMap<String, u32>,
) -> (Vec<ParsedLayer>, usize) {
    let mut max_frames: usize = 1;
    let layer_nodes: Vec<Node> = timeline_root
        .descendants()
        .filter(|n| n.has_tag_name("DOMLayer"))
        .collect();

    for layer in &layer_nodes {
        for frame in layer.descendants().filter(|n| n.has_tag_name("DOMFrame")) {
            let start = frame
                .attribute("index")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            let dur = frame
                .attribute("duration")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(1);
            max_frames = max_frames.max(start + dur);
        }
    }

    let mut layers = Vec::with_capacity(layer_nodes.len());

    for (idx, layer) in layer_nodes.into_iter().enumerate() {
        let layer_type = layer.attribute("layerType").unwrap_or("").to_string();
        let parent_index = layer
            .attribute("parentLayerIndex")
            .and_then(|v| v.parse::<usize>().ok());
        let name = layer.attribute("name").unwrap_or("").to_string();
        let has_camera_sym = layer.descendants().any(|n| {
            n.has_tag_name("DOMSymbolInstance")
                && (n.attribute("libraryItemName") == Some("__Camera__")
                    || n.attribute("name") == Some("___camera___instance"))
        });
        let is_camera = layer.attribute("cameraLayer") == Some("true")
            || name.contains("___camera___")
            || layer_type == "camera"
            || has_camera_sym;

        let mut frames: Vec<Vec<SymbolElement>> = vec![Vec::new(); max_frames];
        let mut frame_nodes: Vec<Node> = layer
            .descendants()
            .filter(|n| n.has_tag_name("DOMFrame"))
            .collect();
        frame_nodes.sort_by_key(|f| {
            f.attribute("index")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0)
        });

        let mut keyframes: Vec<KeyframeRecord> = Vec::with_capacity(frame_nodes.len());
        for f in frame_nodes {
            let start = f
                .attribute("index")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            let dur = f
                .attribute("duration")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(1);
            let tween_type = f.attribute("tweenType").unwrap_or("").to_string();
            let curve = parse_ease_curve(f);
            let sound_name = f
                .attribute("soundName")
                .map(normalize_lib_path)
                .filter(|s| !s.is_empty());
            let sound_sync = f.attribute("soundSync").unwrap_or("event").to_string();
            let sound_loop_count = f
                .attribute("soundLoop")
                .or_else(|| f.attribute("loopCount"))
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(1)
                .max(1);

            let direction = match f.attribute("motionTweenRotate") {
                Some("clockwise") => 1,
                Some("counter-clockwise") => -1,
                _ => 0,
            };
            let turns = f
                .attribute("motionTweenRotateTimes")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(0);
            let seconds = |v: &str| v.parse::<f64>().ok().map(|n| n / 44100.0);
            let sound_in = f.attribute("inPoint44").and_then(seconds).unwrap_or(0.0);
            let sound_out = f.attribute("outPoint44").and_then(seconds);
            let envelope = f
                .descendants()
                .filter(|n| n.has_tag_name("SoundEnvelopePoint"))
                .map(|p| {
                    let level = |k: &str| {
                        p.attribute(k)
                            .and_then(|v| v.parse::<f32>().ok())
                            .map_or(1.0, |v| v / 32768.0)
                    };
                    let at = p.attribute("mark44").and_then(seconds).unwrap_or(0.0);
                    (at, level("level0"), level("level1"))
                })
                .collect();

            let elems = parse_frame_elements(
                f,
                next_id,
                next_text_id,
                out_symbols,
                out_texts,
                bitmap_name_map,
            );

            keyframes.push(KeyframeRecord {
                start,
                duration: dur,
                tween_type,
                curve,
                spin: (direction, turns),
                sound_in,
                sound_out,
                envelope,
                elems,
                sound_name,
                sound_sync,
                sound_loop_count,
            });
        }

        for (k_idx, kf) in keyframes.iter().enumerate() {
            let next_elems = keyframes.get(k_idx + 1).map(|n| &n.elems);
            let span = kf.duration.max(1);

            for offset in 0..span {
                let f_idx = kf.start + offset;
                if f_idx >= max_frames {
                    break;
                }
                if kf.tween_type == "motion" {
                    if let Some(end_el) = next_elems {
                        let raw_t = offset as f64 / span as f64;
                        let eased_t = kf.curve.sample(raw_t);
                        frames[f_idx] = interpolate_elements(&kf.elems, end_el, eased_t, kf.spin);
                        continue;
                    }
                }
                if kf.tween_type == "shape" && offset > 0 {
                    if let Some(end_el) = next_elems {
                        let t = kf.curve.sample(offset as f64 / span as f64);
                        frames[f_idx] = morph_elements(&kf.elems, end_el, t, next_id, out_symbols);
                        continue;
                    }
                }
                frames[f_idx] = kf.elems.clone();
            }
        }

        layers.push(ParsedLayer {
            index: idx,
            name,
            layer_type,
            parent_index,
            is_camera,
            keyframes,
            frames,
        });
    }

    (layers, max_frames)
}

fn layer_transform_at_frame(
    layer_idx: usize,
    frame_idx: usize,
    layers: &[ParsedLayer],
    depth: usize,
) -> Mat2D {
    if depth > 16 {
        return Mat2D::identity();
    }
    let Some(layer) = layers.get(layer_idx) else {
        return Mat2D::identity();
    };
    let parent_mat = if let Some(p_idx) = layer.parent_index {
        if let Some(p_layer) = layers.get(p_idx) {
            if p_layer.layer_type != "mask" && p_layer.layer_type != "folder" {
                layer_transform_at_frame(p_idx, frame_idx, layers, depth + 1)
            } else {
                Mat2D::identity()
            }
        } else {
            Mat2D::identity()
        }
    } else {
        Mat2D::identity()
    };

    let local_mat = layer
        .frames
        .get(frame_idx % layer.frames.len().max(1))
        .and_then(|elems| {
            elems.iter().find_map(|e| match e {
                SymbolElement::Symbol { mat, .. } => Some(*mat),
                SymbolElement::Bitmap(_, mat) => Some(*mat),
                SymbolElement::Text(_, mat) => Some(*mat),
                SymbolElement::Shape(_, mat) => Some(*mat),
            })
        })
        .unwrap_or_else(Mat2D::identity);

    parent_mat.mul(&local_mat)
}

fn elapsed_in_keyframe(layer: &ParsedLayer, frame_idx: usize) -> usize {
    layer
        .keyframes
        .iter()
        .rev()
        .find(|k| k.start <= frame_idx)
        .map_or(0, |k| frame_idx - k.start)
}

fn render_elements_to_cmds(
    elems: &[SymbolElement],
    frame_idx: usize,
    elapsed: usize,
    parent_mat: Mat2D,
    parent_blend: BlendOp,
    parent_fx: ColorEffect,
    templates: &HashMap<String, LibraryTemplate>,
    out_cmds: &mut Vec<RenderCmd>,
    depth: usize,
) {
    if depth > 16 {
        return;
    }

    for elem in elems {
        match elem {
            SymbolElement::Shape(sid, shape_mat) => {
                out_cmds.push(RenderCmd::DrawShape {
                    symbol_id: *sid,
                    bitmap_id: None,
                    matrix: parent_mat.mul(shape_mat).to_array(),
                    alpha: parent_fx.effective_alpha(),
                    tint_rgba: parent_fx.effective_tint(),
                    tint_amount: parent_fx.effective_tint_amount(),
                });
            }
            SymbolElement::Bitmap(bid, bmp_mat) => {
                out_cmds.push(RenderCmd::DrawShape {
                    symbol_id: 0,
                    bitmap_id: Some(*bid),
                    matrix: parent_mat.mul(bmp_mat).to_array(),
                    alpha: parent_fx.effective_alpha(),
                    tint_rgba: parent_fx.effective_tint(),
                    tint_amount: parent_fx.effective_tint_amount(),
                });
            }
            SymbolElement::Text(tid, text_mat) => {
                out_cmds.push(RenderCmd::DrawText {
                    text_id: *tid,
                    matrix: parent_mat.mul(text_mat).to_array(),
                    alpha: parent_fx.effective_alpha(),
                    tint_rgba: parent_fx.effective_tint(),
                    tint_amount: parent_fx.effective_tint_amount(),
                });
            }
            SymbolElement::Symbol {
                name,
                mat,
                is_graphic,
                first_frame,
                loop_mode,
                blend,
                color_fx,
                filters,
                ..
            } => {
                if name == "__Camera__" {
                    continue;
                }
                let effective_blend = if *blend != BlendOp::Normal {
                    *blend
                } else {
                    parent_blend
                };
                let effective_fx = parent_fx.combine(color_fx);
                let eff_alpha = effective_fx.effective_alpha();
                let combined_mat = parent_mat.mul(mat);

                let needs_layer =
                    effective_blend != BlendOp::Normal || eff_alpha < 0.999;
                if needs_layer {
                    out_cmds.push(RenderCmd::PushLayer {
                        blend: effective_blend,
                        alpha: eff_alpha,
                        mask_shapes: Vec::new(),
                    });
                }

                let inner_fx = if needs_layer {
                    ColorEffect {
                        alpha_mul: 1.0,
                        alpha_off: 0.0,
                        ..effective_fx
                    }
                } else {
                    effective_fx
                };

                if let Some(tpl) = templates.get(name) {
                    let total = tpl.total_frames.max(1);
                    let sym_frame = if !*is_graphic {
                        frame_idx % total
                    } else {
                        match loop_mode.as_str() {
                            "single frame" => *first_frame % total,
                            "play once" => (*first_frame + elapsed).min(total - 1),
                            _ => (*first_frame + elapsed) % total,
                        }
                    };

                    for f in filters {
                        let mut filter_cmds = Vec::new();
                        evaluate_layers_frame(
                            &tpl.layers,
                            sym_frame,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            combined_mat,
                            BlendOp::Normal,
                            inner_fx,
                            templates,
                            &mut filter_cmds,
                            depth + 1,
                        );
                        match f {
                            FilterSpec::DropShadow {
                                dx,
                                dy,
                                blur,
                                rgba,
                            } => {
                                let passes = ((*blur / 2.0).ceil() as usize).clamp(1, 4);
                                for p in 0..passes {
                                    let spread = (p as f64) * 1.2;
                                    let pass_alpha =
                                        (rgba[3] as f32 / 255.0) / passes as f32;
                                    for cmd in &filter_cmds {
                                        if let RenderCmd::DrawShape {
                                            symbol_id,
                                            bitmap_id: None,
                                            matrix,
                                            ..
                                        } = cmd
                                        {
                                            let mut m = *matrix;
                                            m[4] += dx + spread;
                                            m[5] += dy + spread;
                                            out_cmds.push(RenderCmd::DrawShape {
                                                symbol_id: *symbol_id,
                                                bitmap_id: None,
                                                matrix: m,
                                                alpha: pass_alpha,
                                                tint_rgba: Some(*rgba),
                                                tint_amount: 1.0,
                                            });
                                        }
                                    }
                                }
                            }
                            FilterSpec::Glow { blur, rgba } => {
                                let offsets = [
                                    (-*blur * 0.5, 0.0),
                                    (*blur * 0.5, 0.0),
                                    (0.0, -*blur * 0.5),
                                    (0.0, *blur * 0.5),
                                ];
                                let pass_alpha = (rgba[3] as f32 / 255.0) * 0.35;
                                for (ox, oy) in offsets {
                                    for cmd in &filter_cmds {
                                        if let RenderCmd::DrawShape {
                                            symbol_id,
                                            bitmap_id: None,
                                            matrix,
                                            ..
                                        } = cmd
                                        {
                                            let mut m = *matrix;
                                            m[4] += ox;
                                            m[5] += oy;
                                            out_cmds.push(RenderCmd::DrawShape {
                                                symbol_id: *symbol_id,
                                                bitmap_id: None,
                                                matrix: m,
                                                alpha: pass_alpha,
                                                tint_rgba: Some(*rgba),
                                                tint_amount: 1.0,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }

                    evaluate_layers_frame(
                        &tpl.layers,
                        sym_frame,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        combined_mat,
                        BlendOp::Normal,
                        inner_fx,
                        templates,
                        out_cmds,
                        depth + 1,
                    );
                }

                if needs_layer {
                    out_cmds.push(RenderCmd::PopLayer);
                }
            }
        }
    }
}

fn is_descendant_of_layer(layer_idx: usize, ancestor_idx: usize, layers: &[ParsedLayer]) -> bool {
    let mut cur = layers.get(layer_idx).and_then(|l| l.parent_index);
    let mut guard = 0;
    while let Some(p) = cur {
        if p == ancestor_idx {
            return true;
        }
        guard += 1;
        if guard > 16 {
            break;
        }
        cur = layers.get(p).and_then(|l| l.parent_index);
    }
    false
}

fn evaluate_layers_frame(
    layers: &[ParsedLayer],
    frame_idx: usize,
    stage_w: f64,
    stage_h: f64,
    cam_w: f64,
    cam_h: f64,
    root_mat: Mat2D,
    root_blend: BlendOp,
    root_fx: ColorEffect,
    templates: &HashMap<String, LibraryTemplate>,
    out_cmds: &mut Vec<RenderCmd>,
    depth: usize,
) {
    if depth > 16 || layers.is_empty() {
        return;
    }

    let mut camera_inv = Mat2D::identity();
    if stage_w > 0.0 && stage_h > 0.0 {
        for layer in layers {
            if layer.is_camera {
                let cam_mat = layer_transform_at_frame(layer.index, frame_idx, layers, 0);
                let cw = if cam_w > 0.0 { cam_w } else { stage_w };
                let ch = if cam_h > 0.0 { cam_h } else { stage_h };
                let sx = stage_w / cw;
                let sy = stage_h / ch;
                camera_inv = Mat2D::scale(sx, sy)
                    .mul(&Mat2D::translate(cw * 0.5, ch * 0.5))
                    .mul(&cam_mat.invert());
                break;
            }
        }
    }

    let stage_mat = root_mat.mul(&camera_inv);

    let mut mask_for_layer: Vec<Option<usize>> = vec![None; layers.len()];
    for m_layer in layers.iter().filter(|l| l.layer_type == "mask") {
        for child in layers {
            if child.index != m_layer.index
                && is_descendant_of_layer(child.index, m_layer.index, layers)
            {
                mask_for_layer[child.index] = Some(m_layer.index);
            }
        }
    }

    let mut current_mask_owner: Option<usize> = None;
    for layer in layers {
        if layer.layer_type == "mask" {
            current_mask_owner = Some(layer.index);
        } else if layer.layer_type == "masked" {
            if mask_for_layer[layer.index].is_none() {
                mask_for_layer[layer.index] = current_mask_owner;
            }
        } else if layer.layer_type != "folder" && layer.parent_index.is_none() {
            current_mask_owner = None;
        }
    }

    let mut active_mask: Option<usize> = None;
    for layer in layers.iter().rev() {
        if layer.layer_type == "guide"
            || layer.layer_type == "folder"
            || layer.layer_type == "mask"
            || layer.is_camera
        {
            continue;
        }

        let needed_mask = mask_for_layer[layer.index];
        if active_mask != needed_mask {
            if active_mask.is_some() {
                out_cmds.push(RenderCmd::PopLayer);
                active_mask = None;
            }
            if let Some(m_idx) = needed_mask {
                if let Some(m_layer) = layers.get(m_idx) {
                    let mf_idx = frame_idx % m_layer.frames.len().max(1);
                    let m_elems = &m_layer.frames[mf_idx];
                    let mut mask_cmds = Vec::new();
                    render_elements_to_cmds(
                        m_elems,
                        frame_idx,
                        elapsed_in_keyframe(m_layer, mf_idx),
                        stage_mat,
                        BlendOp::Normal,
                        ColorEffect::identity(),
                        templates,
                        &mut mask_cmds,
                        depth + 1,
                    );
                    let mask_shapes: Vec<(u32, [f64; 6])> = mask_cmds
                        .into_iter()
                        .filter_map(|c| match c {
                            RenderCmd::DrawShape {
                                symbol_id,
                                matrix,
                                ..
                            } if symbol_id > 0 => Some((symbol_id, matrix)),
                            _ => None,
                        })
                        .collect();
                    if !mask_shapes.is_empty() {
                        out_cmds.push(RenderCmd::PushLayer {
                            blend: BlendOp::Normal,
                            alpha: 1.0,
                            mask_shapes,
                        });
                        active_mask = Some(m_idx);
                    }
                }
            }
        }

        let f_idx = frame_idx % layer.frames.len().max(1);
        let elems = &layer.frames[f_idx];
        let layer_mat = if let Some(p_idx) = layer.parent_index {
            if let Some(p_layer) = layers.get(p_idx) {
                if p_layer.layer_type != "mask" && p_layer.layer_type != "folder" {
                    stage_mat.mul(&layer_transform_at_frame(p_idx, frame_idx, layers, 0))
                } else {
                    stage_mat
                }
            } else {
                stage_mat
            }
        } else {
            stage_mat
        };

        render_elements_to_cmds(
            elems,
            frame_idx,
            elapsed_in_keyframe(layer, f_idx),
            layer_mat,
            root_blend,
            root_fx,
            templates,
            out_cmds,
            depth + 1,
        );
    }

    if active_mask.is_some() {
        out_cmds.push(RenderCmd::PopLayer);
    }
}

fn wrap_raw_pcm_as_wav(pcm: &[u8], sample_rate: u32, channels: u16) -> Vec<u8> {
    let data_len = pcm.len() as u32;
    let byte_rate = sample_rate * channels as u32 * 2;
    let block_align = channels * 2;
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(pcm);
    wav
}

pub fn parse_fla_file(fla_path: &Path) -> Result<ParsedFla> {
    let mut archive = open_clean_fla_zip(fla_path)?;

    let mut zip_lookup: HashMap<String, String> = HashMap::new();
    for i in 0..archive.len() {
        if let Ok(f) = archive.by_index(i) {
            let actual = f.name().to_string();
            let normalized = normalize_lib_path(&actual);
            zip_lookup.insert(normalized, actual);
        }
    }

    let dom_key = zip_lookup
        .get("DOMDocument.xml")
        .cloned()
        .unwrap_or_else(|| "DOMDocument.xml".to_string());
    let dom_xml = read_zip_string(&mut archive, &dom_key)?;
    let dom_doc = Document::parse(&dom_xml)?;
    let root = dom_doc.root_element();

    let width = root
        .attribute("width")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1920);
    let height = root
        .attribute("height")
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(1080);
    let fps = root
        .attribute("frameRate")
        .and_then(|v| v.parse::<f32>().ok())
        .map(|f| f.round().max(1.0) as u32)
        .unwrap_or(24);
    let bg_rgba = root
        .attribute("backgroundColor")
        .map(|c| parse_hex_color(c, 1.0))
        .unwrap_or([255, 255, 255, 255]);

    let mut next_symbol_id: u32 = 1;
    let mut next_bitmap_id: u32 = 1;
    let mut next_text_id: u32 = 1;
    let mut library_symbols: Vec<VectorSymbol> = Vec::new();
    let mut library_bitmaps: Vec<BitmapAsset> = Vec::new();
    let mut library_texts: Vec<TextAsset> = Vec::new();
    let mut bitmap_name_map: HashMap<String, u32> = HashMap::new();
    let mut templates: HashMap<String, LibraryTemplate> = HashMap::new();
    let mut sound_data_map: HashMap<String, Vec<u8>> = HashMap::new();
    let mut cam_bounds = (0.0f64, 0.0f64);

    for bmp in root.descendants().filter(|n| n.has_tag_name("DOMBitmapItem")) {
        let norm_name = bmp.attribute("name").map(normalize_lib_path);
        let href_path = bmp
            .attribute("href")
            .or_else(|| bmp.attribute("bitmapDataHRef"))
            .map(normalize_lib_path);

        let mut loaded_bytes: Option<Vec<u8>> = None;
        if let Some(ref hp) = href_path {
            let candidates = [
                format!("LIBRARY/{}", hp),
                hp.clone(),
                format!("bin/{}", hp),
            ];
            for cand in candidates {
                if let Some(actual_zip) = zip_lookup.get(&normalize_lib_path(&cand)) {
                    if let Ok(bytes) = read_zip_bytes(&mut archive, actual_zip) {
                        loaded_bytes = Some(bytes);
                        break;
                    }
                }
            }
        }

        if let Some(bytes) = loaded_bytes {
            let decoded = if let Ok(dyn_img) = image::load_from_memory(&bytes) {
                let rgba = dyn_img.to_rgba8();
                let (w, h) = rgba.dimensions();
                Some((w, h, rgba.into_raw()))
            } else {
                decode_animate_bitmap_dat(&bytes)
            };
            if let Some((w, h, rgba_bytes)) = decoded {
                let id = next_bitmap_id;
                next_bitmap_id += 1;
                library_bitmaps.push(BitmapAsset {
                    id,
                    width: w,
                    height: h,
                    rgba_bytes,
                });
                if let Some(nn) = norm_name {
                    bitmap_name_map.insert(nn.clone(), id);
                    if let Some(stem) = nn.rsplit('.').nth(1) {
                        bitmap_name_map.entry(stem.to_string()).or_insert(id);
                    }
                }
                if let Some(hp) = href_path {
                    bitmap_name_map.entry(hp.clone()).or_insert(id);
                    if let Some(stem) = hp.rsplit('.').nth(1) {
                        bitmap_name_map.entry(stem.to_string()).or_insert(id);
                    }
                }
            }
        }
    }

    for sound in root.descendants().filter(|n| n.has_tag_name("DOMSoundItem")) {
        let mut resolved_audio: Option<Vec<u8>> = None;

        if let Some(href) = sound.attribute("href") {
            let norm_href = normalize_lib_path(&format!("LIBRARY/{}", href));
            if let Some(actual_zip) = zip_lookup.get(&norm_href) {
                if let Ok(bytes) = read_zip_bytes(&mut archive, actual_zip) {
                    resolved_audio = Some(bytes);
                }
            }
        }

        if resolved_audio.is_none() {
            if let Some(dat_href) = sound.attribute("soundDataHRef") {
                let norm_dat = normalize_lib_path(&format!("bin/{}", dat_href));
                if let Some(actual_dat) = zip_lookup.get(&norm_dat) {
                    if let Ok(pcm) = read_zip_bytes(&mut archive, actual_dat) {
                        let fmt = sound.attribute("format").unwrap_or("44kHz 16bit Stereo");
                        let rate = if fmt.contains("48kHz") {
                            48000
                        } else if fmt.contains("22kHz") {
                            22050
                        } else {
                            44100
                        };
                        let ch = if fmt.contains("Mono") { 1 } else { 2 };
                        resolved_audio = Some(wrap_raw_pcm_as_wav(&pcm, rate, ch));
                    }
                }
            }
        }

        if let Some(bytes) = resolved_audio {
            if let Some(name) = sound.attribute("name") {
                sound_data_map.insert(normalize_lib_path(name), bytes.clone());
            }
            if let Some(href) = sound.attribute("href") {
                sound_data_map.entry(normalize_lib_path(href)).or_insert(bytes);
            }
        }
    }

    let mut xml_entries: Vec<(String, String)> = zip_lookup
        .iter()
        .filter(|(norm, _)| norm.starts_with("LIBRARY/") && norm.ends_with(".xml"))
        .map(|(norm, actual)| (norm.clone(), actual.clone()))
        .collect();
    xml_entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (_, actual_name) in xml_entries {
        if let Ok(xml) = read_zip_string(&mut archive, &actual_name) {
            if let Ok(doc) = Document::parse(&xml) {
                let sym_root = doc.root_element();
                let sym_name = sym_root
                    .attribute("name")
                    .map(normalize_lib_path)
                    .or_else(|| {
                        actual_name
                            .strip_prefix("LIBRARY/")
                            .and_then(|s| s.strip_suffix(".xml"))
                            .map(normalize_lib_path)
                    });

                if let Some(norm_sym) = sym_name {
                    if norm_sym == "__Camera__" {
                        cam_bounds = measure_camera_bounds(sym_root);
                        continue;
                    }
                    let (layers, total_frames) = parse_timeline_layers(
                        sym_root,
                        &mut next_symbol_id,
                        &mut next_text_id,
                        &mut library_symbols,
                        &mut library_texts,
                        &bitmap_name_map,
                    );
                    templates.insert(
                        norm_sym,
                        LibraryTemplate {
                            layers,
                            total_frames,
                        },
                    );
                }
            }
        }
    }

    let mut scenes = Vec::new();

    if let Some(timelines_parent) = root.children().find(|n| n.has_tag_name("timelines")) {
        for (scene_idx, timeline) in timelines_parent
            .children()
            .filter(|n| n.has_tag_name("DOMTimeline"))
            .enumerate()
        {
            let scene_name = timeline
                .attribute("name")
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("scene_{}", scene_idx + 1));

            let mut scene_symbols = library_symbols.clone();
            let mut scene_texts = library_texts.clone();

            let (layers, total_frames) = parse_timeline_layers(
                timeline,
                &mut next_symbol_id,
                &mut next_text_id,
                &mut scene_symbols,
                &mut scene_texts,
                &bitmap_name_map,
            );

            let mut audio_cues = Vec::new();
            collect_audio_cues(
                &layers,
                0,
                total_frames,
                &templates,
                &sound_data_map,
                &mut audio_cues,
                0,
            );

            let mut sym_bounds: HashMap<u32, [f64; 4]> = HashMap::new();
            for sym in &scene_symbols {
                let mut min_x = f64::INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                let nums: Vec<f64> = sym
                    .svg_path
                    .split(|c: char| !c.is_ascii_digit() && c != '.' && c != '-')
                    .filter(|s| !s.is_empty())
                    .filter_map(|s| s.parse::<f64>().ok())
                    .collect();
                for pair in nums.chunks_exact(2) {
                    min_x = min_x.min(pair[0]);
                    max_x = max_x.max(pair[0]);
                    min_y = min_y.min(pair[1]);
                    max_y = max_y.max(pair[1]);
                }
                if min_x.is_finite() {
                    let pad = sym.stroke_width.map(|w| w * 0.5 + 1.0).unwrap_or(0.5);
                    sym_bounds.insert(sym.id, [min_x - pad, min_y - pad, max_x + pad, max_y + pad]);
                }
            }

            let bmp_bounds: HashMap<u32, [f64; 4]> = library_bitmaps
                .iter()
                .map(|b| (b.id, [0.0, 0.0, b.width as f64, b.height as f64]))
                .collect();

            let txt_bounds: HashMap<u32, [f64; 4]> = scene_texts
                .iter()
                .map(|t| {
                    let lines = t.text.lines().count().max(1) as f64;
                    let est_w = if t.width > 1.0 {
                        t.width
                    } else {
                        (t.text.chars().count() as f64) * (t.size as f64) * 0.8 + 16.0
                    };
                    let est_h = lines * ((t.size + t.line_spacing) as f64) * 1.35 + 16.0;
                    (t.id, [-8.0, -8.0, est_w, est_h])
                })
                .collect();

            let sw = width as f64;
            let sh = height as f64;
            let is_onscreen = |b: [f64; 4], m: [f64; 6]| -> bool {
                let corners = [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])];
                let mut wmin_x = f64::INFINITY;
                let mut wmin_y = f64::INFINITY;
                let mut wmax_x = f64::NEG_INFINITY;
                let mut wmax_y = f64::NEG_INFINITY;
                for (x, y) in corners {
                    let wx = m[0] * x + m[2] * y + m[4];
                    let wy = m[1] * x + m[3] * y + m[5];
                    wmin_x = wmin_x.min(wx);
                    wmax_x = wmax_x.max(wx);
                    wmin_y = wmin_y.min(wy);
                    wmax_y = wmax_y.max(wy);
                }
                wmax_x >= 0.0 && wmin_x <= sw && wmax_y >= 0.0 && wmin_y <= sh
            };

            let mut used_syms: HashSet<u32> = HashSet::new();
            let mut used_bmps: HashSet<u32> = HashSet::new();
            let mut used_txts: HashSet<u32> = HashSet::new();
            let mut culled_count: usize = 0;

            let mut resolved_frames = Vec::with_capacity(total_frames);
            for f_idx in 0..total_frames {
                let mut raw_cmds = Vec::new();
                evaluate_layers_frame(
                    &layers,
                    f_idx,
                    sw,
                    sh,
                    cam_bounds.0,
                    cam_bounds.1,
                    Mat2D::identity(),
                    BlendOp::Normal,
                    ColorEffect::identity(),
                    &templates,
                    &mut raw_cmds,
                    0,
                );

                let mut filtered: Vec<RenderCmd> = Vec::with_capacity(raw_cmds.len());
                for cmd in raw_cmds {
                    match &cmd {
                        RenderCmd::DrawShape {
                            symbol_id,
                            bitmap_id,
                            matrix,
                            ..
                        } => {
                            let visible = if let Some(bid) = bitmap_id {
                                bmp_bounds
                                    .get(bid)
                                    .map(|b| is_onscreen(*b, *matrix))
                                    .unwrap_or(true)
                            } else {
                                sym_bounds
                                    .get(symbol_id)
                                    .map(|b| is_onscreen(*b, *matrix))
                                    .unwrap_or(true)
                            };
                            if visible {
                                if let Some(bid) = bitmap_id {
                                    used_bmps.insert(*bid);
                                }
                                if *symbol_id > 0 {
                                    used_syms.insert(*symbol_id);
                                }
                                if let Some(cached) =
                                    scene_symbols.iter().find(|s| s.id == *symbol_id)
                                {
                                    if let Some(fbid) = cached.bitmap_id {
                                        used_bmps.insert(fbid);
                                    }
                                }
                                filtered.push(cmd);
                            } else {
                                culled_count += 1;
                            }
                        }
                        RenderCmd::DrawText {
                            text_id,
                            matrix,
                            ..
                        } => {
                            let visible = txt_bounds
                                .get(text_id)
                                .map(|b| is_onscreen(*b, *matrix))
                                .unwrap_or(true);
                            if visible {
                                used_txts.insert(*text_id);
                                filtered.push(cmd);
                            } else {
                                culled_count += 1;
                            }
                        }
                        RenderCmd::PopLayer => {
                            if matches!(filtered.last(), Some(RenderCmd::PushLayer { .. })) {
                                filtered.pop();
                            } else {
                                filtered.push(cmd);
                            }
                        }
                        RenderCmd::PushLayer { mask_shapes, .. } => {
                            if mask_shapes.is_empty() {
                                filtered.push(cmd);
                            } else {
                                filtered.push(cmd);
                            }
                        }
                    }
                }

                let mut compacted: Vec<RenderCmd> = Vec::with_capacity(filtered.len());
                for cmd in filtered {
                    if matches!(cmd, RenderCmd::PopLayer) {
                        if let Some(pos) = compacted
                            .iter()
                            .rposition(|c| matches!(c, RenderCmd::PushLayer { .. }))
                        {
                            let has_inner_draw = compacted[pos + 1..].iter().any(|c| {
                                matches!(
                                    c,
                                    RenderCmd::DrawShape { .. } | RenderCmd::DrawText { .. }
                                )
                            });
                            if !has_inner_draw {
                                compacted.truncate(pos);
                                continue;
                            }
                        }
                    }
                    compacted.push(cmd);
                }

                for cmd in &compacted {
                    if let RenderCmd::PushLayer { mask_shapes, .. } = cmd {
                        for (mid, _) in mask_shapes {
                            used_syms.insert(*mid);
                        }
                    }
                }

                resolved_frames.push(FrameState { cmds: compacted });
            }

            scene_symbols.retain(|s| used_syms.contains(&s.id));
            let scene_bitmaps: Vec<BitmapAsset> = library_bitmaps
                .iter()
                .filter(|b| used_bmps.contains(&b.id))
                .cloned()
                .collect();
            scene_texts.retain(|t| used_txts.contains(&t.id));

            println!(
                "Culled {} offscreen draw calls in scene '{}'",
                culled_count, scene_name
            );
            println!(
                "Scene '{}': {} frames, {} shapes, {} bitmaps, {} texts, {} audio cues",
                scene_name,
                resolved_frames.len(),
                scene_symbols.len(),
                scene_bitmaps.len(),
                scene_texts.len(),
                audio_cues.len()
            );

            scenes.push(ParsedScene {
                id: scene_name,
                symbols: scene_symbols,
                bitmaps: scene_bitmaps,
                texts: scene_texts,
                frames: resolved_frames,
                audio_cues,
            });
        }
    }

    if scenes.is_empty() {
        return Err(anyhow!("No timelines found inside .fla archive"));
    }

    Ok(ParsedFla {
        width,
        height,
        fps,
        bg_rgba,
        scenes,
    })
}

fn decode_animate_bitmap_dat(raw: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    if raw.len() < 28 || raw[0] != 0x03 {
        return None;
    }
    let fmt = raw[1];
    let stride = u16::from_le_bytes([raw[2], raw[3]]) as usize;
    let width = u16::from_le_bytes([raw[4], raw[5]]) as u32;
    let height = u16::from_le_bytes([raw[6], raw[7]]) as u32;
    if width == 0 || height == 0 {
        return None;
    }
    let zlib_start = (24..raw.len().saturating_sub(2)).find(|&i| raw[i] == 0x78 && matches!(raw[i + 1], 0x01 | 0x5E | 0x9C | 0xDA))?;
    let mut dec = flate2::read::ZlibDecoder::new(&raw[zlib_start..]);
    let mut unpacked = Vec::new();
    std::io::Read::read_to_end(&mut dec, &mut unpacked).ok()?;
    let w = width as usize;
    let h = height as usize;
    let mut rgba = vec![0u8; w * h * 4];
    if fmt == 0x05 {
        for y in 0..h {
            let row_off = y * stride.max(w * 4);
            for x in 0..w {
                let src = row_off + x * 4;
                if src + 3 >= unpacked.len() { break; }
                let a = unpacked[src];
                let r = unpacked[src + 1];
                let g = unpacked[src + 2];
                let b = unpacked[src + 3];
                let dst = (y * w + x) * 4;
                if a > 0 && a < 255 {
                    let af = a as f32 / 255.0;
                    rgba[dst] = ((r as f32 / af).min(255.0)) as u8;
                    rgba[dst + 1] = ((g as f32 / af).min(255.0)) as u8;
                    rgba[dst + 2] = ((b as f32 / af).min(255.0)) as u8;
                } else {
                    rgba[dst] = r;
                    rgba[dst + 1] = g;
                    rgba[dst + 2] = b;
                }
                rgba[dst + 3] = a;
            }
        }
        Some((width, height, rgba))
    } else {
        None
    }
}