//! The draw shaders: a fixed WGSL core (transform, per-vertex lighting, texture coordinate
//! generation, fog, four combiner stages, alpha test) plus a vertex entry point generated per
//! vertex layout. All behaviour switches are uniforms, so pipelines only differ in fixed-function
//! state and vertex layout.
//!
//! New code for retro-wgpu (the equations are the textbook fixed-function ones: Gouraud
//! directional lighting, GL sphere-map texgen, linear/exp/exp2 fog, D3D-style stage ops).

use crate::layout::{AttrFormat, Semantic, VertexLayout};
use crate::state::*;

/// Byte size of the per-draw uniform block (`DrawU` in CORE): what a draw block binds.
pub(crate) const DRAW_BLOCK: usize = 848;
/// Bytes of it that draws with at most 4 lights use (lights 5-8 sit after them), so those keep a compact stride.
pub(crate) const DRAW_BLOCK_4: usize = 720;
/// Byte size of the per-view uniform block.
pub(crate) const VIEW_BLOCK: usize = 288;
pub const MAX_BONES: usize = 64;
pub(crate) const BONES_BLOCK: usize = MAX_BONES * 64;

const CORE: &str = r#"
struct ViewU {
    view: mat4x4<f32>, proj: mat4x4<f32>, screen: vec4<f32>,
    // height haze (state::Haze): inverse camera rows, eye + x scale, (top, thick, near, far), (strength, background
    // strength, 0, 0), (sin a0, sin a1, focal, 0), colour + on, viewport
    hz_ci0: vec4<f32>, hz_ci1: vec4<f32>, hz_ci2: vec4<f32>, hz_eye: vec4<f32>, hz_a: vec4<f32>, hz_b: vec4<f32>,
    hz_c: vec4<f32>, hz_col: vec4<f32>, hz_vp: vec4<f32>,
};
struct DrawU {
    world: mat4x4<f32>,
    tex_matrix: array<mat4x4<f32>, 4>,
    mat_diffuse: vec4<f32>,
    mat_ambient: vec4<f32>,
    mat_emissive: vec4<f32>,
    ambient: vec4<f32>,
    light_dir: array<vec4<f32>, 4>,
    light_color: array<vec4<f32>, 4>,
    fog_color: vec4<f32>,
    fog: vec4<f32>,
    stage_const: array<vec4<f32>, 4>,
    // x: 1 lighting, 2 normalise, 4/8/16 diffuse/ambient/emissive from the vertex colour, 32 flat shading;
    // y: light count; z: alpha compare (0 never .. 7 always); w: active stages.
    flags: vec4<u32>,
    alpha_ref: vec4<f32>,
    stage_ops: array<vec4<u32>, 4>,
    stage_coords: vec4<u32>,
    // Lights 5-8, after the compact 4-light block (offset 720).
    light_dir_hi: array<vec4<f32>, 4>,
    light_color_hi: array<vec4<f32>, 4>,
};
@group(0) @binding(0) var<uniform> v: ViewU;
@group(1) @binding(0) var<uniform> d: DrawU;
@group(2) @binding(0) var t0: texture_2d<f32>;
@group(2) @binding(1) var s0: sampler;
@group(2) @binding(2) var t1: texture_2d<f32>;
@group(2) @binding(3) var s1: sampler;
@group(2) @binding(4) var t2: texture_2d<f32>;
@group(2) @binding(5) var s2: sampler;
@group(2) @binding(6) var t3: texture_2d<f32>;
@group(2) @binding(7) var s3: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) @interpolate(perspective, centroid) uv01: vec4<f32>,   // centroid: MSAA edge pixels sample inside the triangle (no texels from the opposite edge with wrap)
    @location(2) @interpolate(perspective, centroid) uv23: vec4<f32>,
    @location(3) fog: f32,
    @location(4) @interpolate(flat) fcolor: vec4<f32>,
    @location(5) hw: vec2<f32>,   // haze: world height, view depth
};

fn light(n: vec3<f32>, vcol: vec4<f32>) -> vec4<f32> {
    let f = d.flags.x;
    let diff = select(d.mat_diffuse, vcol, (f & 4u) != 0u && HAS_COLOR);
    if ((f & 1u) == 0u) {
        return diff;
    }
    let amb = select(d.mat_ambient, vcol, (f & 8u) != 0u && HAS_COLOR);
    let emi = select(d.mat_emissive, vcol, (f & 16u) != 0u && HAS_COLOR);
    var c = emi.rgb + d.ambient.rgb * amb.rgb;
    for (var k = 0u; k < min(d.flags.y, 8u); k++) {
        var ld: vec4<f32>;
        var lc: vec4<f32>;
        if (k < 4u) {
            ld = d.light_dir[k];
            lc = d.light_color[k];
        } else {
            ld = d.light_dir_hi[k - 4u];
            lc = d.light_color_hi[k - 4u];
        }
        c += max(dot(n, -ld.xyz), 0.0) * lc.rgb * diff.rgb;
    }
    return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), diff.a);
}

fn fog_factor(z: f32) -> f32 {
    let mode = u32(d.fog.w);
    if (mode == 1u || mode == 4u || mode == 5u || mode == 6u) {
        return clamp((d.fog.y - z) / (d.fog.y - d.fog.x), 0.0, 1.0);
    }
    if (mode == 2u) {
        return clamp(exp(-d.fog.z * z), 0.0, 1.0);
    }
    if (mode == 3u) {
        let e = d.fog.z * z;
        return clamp(exp(-e * e), 0.0, 1.0);
    }
    return 1.0;
}

fn gen_coords(s: u32, vp: vec3<f32>, vn: vec3<f32>, uv: array<vec2<f32>, 4>) -> vec2<f32> {
    var uvs = uv;
    let src = d.stage_coords[s];
    var c = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (src < 4u) {
        c = vec4<f32>(uvs[src], 0.0, 1.0);
    } else {
        let e = select(vec3<f32>(0.0, 0.0, -1.0), normalize(vp), dot(vp, vp) > 0.0);
        let r = reflect(e, vn);
        if (src == 4u) {
            let m = 2.0 * sqrt(r.x * r.x + r.y * r.y + (r.z + 1.0) * (r.z + 1.0));
            c = vec4<f32>(r.x / max(m, 1e-6) + 0.5, r.y / max(m, 1e-6) + 0.5, 0.0, 1.0);
        } else if (src == 5u) {
            c = vec4<f32>(r, 1.0);
        } else if (src == 6u) {
            c = vec4<f32>(vn, 1.0);
        } else {
            c = vec4<f32>(vp, 1.0);
        }
    }
    return (d.tex_matrix[s] * c).xy;
}

fn finish(p: vec4<f32>, n: vec3<f32>, vcol: vec4<f32>, uv: array<vec2<f32>, 4>) -> VOut {
    var o: VOut;
    let wp = d.world * p;
    let vp = v.view * wp;
    o.pos = v.proj * vp;
    var wn = (d.world * vec4<f32>(n, 0.0)).xyz;
    if ((d.flags.x & 2u) != 0u && dot(wn, wn) > 0.0) {
        wn = normalize(wn);
    }
    let vn3 = (v.view * vec4<f32>(wn, 0.0)).xyz;
    let vn = select(vn3, normalize(vn3), dot(vn3, vn3) > 0.0);
    o.color = light(wn, vcol);
    o.fcolor = o.color;
    o.uv01 = vec4<f32>(gen_coords(0u, vp.xyz, vn, uv), gen_coords(1u, vp.xyz, vn, uv));
    o.uv23 = vec4<f32>(gen_coords(2u, vp.xyz, vn, uv), gen_coords(3u, vp.xyz, vn, uv));
    o.fog = fog_factor(abs(vp.z));
    o.hw = vec2<f32>(0.0, abs(vp.z));
    if (v.hz_col.w > 0.0) {
        // the vertex's world height from its screen x, y and view depth (state::Haze)
        let z = vp.z;
        let dv = select(-z, z + 1.0, z >= 0.0) / v.hz_c.z;
        let q = vec3<f32>(vp.x / v.hz_eye.w * dv, vp.y * dv, z);
        o.hw.x = -(dot(v.hz_ci1.xyz, q) + v.hz_eye.y);
    }
    return o;
}

// Screen-space vertices (x, y pixels, z 0..1, rhw): perspective-correct through w = 1/rhw.
fn finish_t(p: vec4<f32>, vcol: vec4<f32>, uv: array<vec2<f32>, 4>) -> VOut {
    var o: VOut;
    let w = select(1.0 / p.w, 1.0, p.w == 0.0);
    let ndc = vec2<f32>((p.x + v.screen.z) / v.screen.x * 2.0 - 1.0, 1.0 - (p.y + v.screen.z) / v.screen.y * 2.0);
    o.pos = vec4<f32>(ndc * w, p.z * w, w);
    o.color = select(d.mat_diffuse, vcol, (d.flags.x & 4u) != 0u && HAS_COLOR);
    o.fcolor = o.color;
    let z = vec3<f32>(0.0);
    o.uv01 = vec4<f32>(gen_coords(0u, z, z, uv), gen_coords(1u, z, z, uv));
    o.uv23 = vec4<f32>(gen_coords(2u, z, z, uv), gen_coords(3u, z, z, uv));
    o.fog = fog_factor(w);
    o.hw = vec2<f32>(0.0, w);
    return o;
}

fn arg(code: u32, cur: vec4<f32>, diff: vec4<f32>, tex: vec4<f32>, k: vec4<f32>) -> vec4<f32> {
    var x = cur;
    let s = code & 15u;
    if (s == 1u) {
        x = diff;
    } else if (s == 2u) {
        x = tex;
    } else if (s == 3u) {
        x = k;
    }
    if ((code & 32u) != 0u) {
        x = vec4<f32>(x.a);
    }
    if ((code & 16u) != 0u) {
        x = vec4<f32>(1.0) - x;
    }
    return x;
}

fn combine(o: u32, a1: vec4<f32>, a2: vec4<f32>, cur: vec4<f32>, diff: vec4<f32>, tex: vec4<f32>, k: vec4<f32>) -> vec4<f32> {
    let one = vec4<f32>(1.0);
    let zero = vec4<f32>(0.0);
    switch o {
        case 1u: { return a1; }
        case 2u: { return a2; }
        case 3u: { return a1 * a2; }
        case 4u: { return clamp(a1 * a2 * 2.0, zero, one); }
        case 5u: { return clamp(a1 * a2 * 4.0, zero, one); }
        case 6u: { return clamp(a1 + a2, zero, one); }
        case 7u: { return clamp(a1 + a2 - vec4<f32>(0.5), zero, one); }
        case 8u: { return clamp(a1 - a2, zero, one); }
        case 9u: { return mix(a2, a1, tex.a); }
        case 10u: { return mix(a2, a1, diff.a); }
        case 11u: { return mix(a2, a1, k.a); }
        case 12u: { return mix(a2, a1, cur.a); }
        case 13u: { return clamp(a1 * a2 + cur, zero, one); }
        default: { return cur; }
    }
}

fn stage(s: u32, cur: vec4<f32>, diff: vec4<f32>, tex: vec4<f32>) -> vec4<f32> {
    let o = d.stage_ops[s];
    let k = d.stage_const[s];
    let c = combine(o.x, arg(o.y & 255u, cur, diff, tex, k), arg(o.y >> 8u, cur, diff, tex, k), cur, diff, tex, k);
    let a = combine(o.z, arg(o.w & 255u, cur, diff, tex, k), arg(o.w >> 8u, cur, diff, tex, k), cur, diff, tex, k);
    // fixed-function stages saturate their result to 0..1 (D3D / GL texture environments): a vertex colour scaled above
    // 1 must not carry past the stage into a blend factor (e.g. a constant 0.25)
    return clamp(vec4<f32>(c.rgb, a.a), vec4<f32>(0.0), vec4<f32>(1.0));
}

fn alpha_pass(a: f32) -> bool {
    // 8-bit comparison, as the hardware these games ran on did it.
    let x = round(clamp(a, 0.0, 1.0) * 255.0);
    let r = d.alpha_ref.x;
    switch d.flags.z {
        case 0u: { return false; }
        case 1u: { return x < r; }
        case 2u: { return x == r; }
        case 3u: { return x <= r; }
        case 4u: { return x > r; }
        case 5u: { return x != r; }
        case 6u: { return x >= r; }
        default: { return true; }
    }
}

@fragment
fn fs(i: VOut) -> @location(0) vec4<f32> {
    // RenderState::dither_hide: a 4x4 Bayer rank k (0..15) is drawn when k < 16 - hidden
    if (d.alpha_ref.y > 0.0) {
        var bm = array<u32, 16>(0u, 8u, 2u, 10u, 12u, 4u, 14u, 6u, 3u, 11u, 1u, 9u, 15u, 7u, 13u, 5u);
        let q = vec2<u32>(i.pos.xy) & vec2<u32>(3u);
        if (f32(bm[q.x + 4u * q.y]) >= 16.0 - d.alpha_ref.y) { discard; }
    }
    let x0 = textureSample(t0, s0, i.uv01.xy);
    let x1 = textureSample(t1, s1, i.uv01.zw);
    let x2 = textureSample(t2, s2, i.uv23.xy);
    let x3 = textureSample(t3, s3, i.uv23.zw);
    let diff = select(i.color, i.fcolor, (d.flags.x & 32u) != 0u);
    var cur = diff;
    let n = d.flags.w;
    if (n > 0u) { cur = stage(0u, cur, diff, x0); }
    if (n > 1u) { cur = stage(1u, cur, diff, x1); }
    if (n > 2u) { cur = stage(2u, cur, diff, x2); }
    if (n > 3u) { cur = stage(3u, cur, diff, x3); }
    if (!alpha_pass(cur.a)) {
        discard;
    }
    // FogMode::LinearScreen: the fog colour is stage 3's texture at this fragment's pixel (e.g. a copy of the backdrop
    // drawn so far), so distant geometry fades into whatever lies behind it on screen
    var fc = d.fog_color.rgb;
    let fm = u32(d.fog.w);
    let dim = vec2<i32>(textureDimensions(t3));
    let px = clamp(vec2<i32>(i.pos.xy), vec2<i32>(0), dim - vec2<i32>(1));
    if (fm == 7u) {
        // FogMode::HazeBackground: the pixel's ray (inverse projection -> screen x, y at focal length -> world)
        var bg = textureLoad(t3, px, 0).rgb;
        if (v.hz_col.w > 0.0) {
            let n = (i.pos.xy - v.hz_vp.xy) / v.hz_vp.zw * 2.0 - 1.0;
            let ndc = vec2<f32>(n.x, -n.y);
            let ex = (ndc.x - v.proj[3][0]) / v.proj[0][0];
            let ey = (ndc.y - v.proj[3][1]) / v.proj[1][1];
            let r = vec3<f32>(ex / v.hz_eye.w / v.hz_c.z, ey / v.hz_c.z, -1.0);
            let dir = normalize(vec3<f32>(dot(v.hz_ci0.xyz, r), dot(v.hz_ci1.xyz, r), dot(v.hz_ci2.xyz, r)));
            bg = mix(bg, v.hz_col.rgb, smoothstep(v.hz_c.x, v.hz_c.y, dir.y) * v.hz_b.y);
        }
        return vec4<f32>(bg, 1.0);
    }
    var rgb = cur.rgb;
    var oa = cur.a;
    // linear fog per fragment from the interpolated view depth (not a per-vertex factor interpolated across a large
    // polygon); exp / exp2 keep the vertex factor
    var vis = i.fog;
    if (fm == 1u || fm == 4u || fm == 5u || fm == 6u) { vis = clamp((d.fog.y - i.hw.y) / (d.fog.y - d.fog.x), 0.0, 1.0); }
    // RenderState::ps1_mode (colour x vertex alpha; mode 2 darkens by the shape alpha of dark texels)
    let pm = u32(d.alpha_ref.z);
    if (pm == 1u || pm == 3u) { rgb = rgb * i.color.a; }
    if (pm == 2u) {
        let dark = max(max(x0.r, x0.g), x0.b) < 0.25 * x0.a;
        if (dark) { rgb = vec3<f32>(0.0); oa = x0.a * i.color.a; } else { rgb = rgb * i.color.a; oa = 0.0; }
    }
    if ((fm == 5u || fm == 6u) && v.hz_col.w > 0.0) {
        let fh = clamp((v.hz_a.x - i.hw.x) / v.hz_a.y, 0.0, 1.0);
        let fd = clamp((i.hw.y - v.hz_a.z) / (v.hz_a.w - v.hz_a.z), 0.0, 1.0);
        let hf = fh * fd * v.hz_b.x;
        if (hf > 0.0) { rgb = select(mix(rgb, v.hz_col.rgb, hf), rgb * (1.0 - hf), fm == 6u); if (pm == 2u) { oa = oa * (1.0 - hf); } }
    }
    if (fm == 4u || fm == 5u) {
        fc = textureLoad(t3, px, 0).rgb;
    }
    // a subtractive draw fades whole with the fog, its darkening alpha too
    if (pm == 2u) { oa = oa * vis; }
    return clamp(vec4<f32>(mix(fc, rgb, vis), oa), vec4<f32>(0.0), vec4<f32>(1.0));
}
"#;

const BONES: &str = r#"
struct Bones { m: array<mat4x4<f32>, 64> };
@group(3) @binding(0) var<uniform> bones: Bones;
"#;

fn wgsl_type(f: AttrFormat) -> &'static str {
    match f.components() {
        _ if f.is_int() => "vec4<u32>",
        2 => "vec2<f32>",
        3 => "vec3<f32>",
        _ => "vec4<f32>",
    }
}

/// `x` (an input of format `f`) as a vec4 with w = `w`.
fn as_vec4(x: &str, f: AttrFormat, w: &str) -> String {
    match f.components() {
        2 => format!("vec4<f32>({x}, 0.0, {w})"),
        3 => format!("vec4<f32>({x}, {w})"),
        _ => x.to_string(),
    }
}

/// The full WGSL for a layout (core + generated vertex entry point).
pub(crate) fn source(layout: &VertexLayout) -> String {
    let mut s = String::new();
    s += &format!("const HAS_COLOR: bool = {};\n", layout.has(Semantic::Color));
    s += CORE;
    if layout.skinned() {
        s += BONES;
    }
    s += "struct VIn {\n";
    for a in &layout.attributes {
        let name = match a.semantic {
            Semantic::Position | Semantic::PositionT => "pos".to_string(),
            Semantic::Normal => "normal".into(),
            Semantic::Color => "color".into(),
            Semantic::TexCoord(n) => format!("uv{n}"),
            Semantic::BlendWeights => "weights".into(),
            Semantic::BlendIndices => "indices".into(),
        };
        s += &format!("    @location({}) {name}: {},\n", VertexLayout::location(a.semantic), wgsl_type(a.format));
    }
    s += "};\n@vertex\nfn vs(i: VIn) -> VOut {\n";
    let uv = |n: u8| match layout.get(Semantic::TexCoord(n)) {
        Some(_) => format!("i.uv{n}.xy"),
        None => "vec2<f32>(0.0)".into(),
    };
    s += &format!("    let uv = array<vec2<f32>, 4>({}, {}, {}, {});\n", uv(0), uv(1), uv(2), uv(3));
    s += &match layout.get(Semantic::Color) {
        Some(a) if a.format == AttrFormat::Unorm8x4Bgra => "    let col = i.color.zyxw;\n".to_string(),
        Some(a) => format!("    let col = {};\n", as_vec4("i.color", a.format, "1.0")),
        None => "    let col = vec4<f32>(1.0);\n".into(),
    };
    if let Some(a) = layout.get(Semantic::PositionT) {
        let _ = a;
        s += "    return finish_t(i.pos, col, uv);\n}\n";
        return s;
    }
    let p = layout.get(Semantic::Position).unwrap();
    s += &format!("    var p = {};\n", if p.format.components() == 4 { "vec4<f32>(i.pos.xyz, 1.0)".to_string() } else { as_vec4("i.pos", p.format, "1.0") });
    s += &match layout.get(Semantic::Normal) {
        Some(a) => format!("    var n = {}.xyz;\n", as_vec4("i.normal", a.format, "0.0")),
        None => "    var n = vec3<f32>(0.0);\n".into(),
    };
    if layout.skinned() {
        let w = layout.get(Semantic::BlendWeights).unwrap();
        s += &format!("    let w = {};\n", as_vec4("i.weights", w.format, "0.0"));
        s += "    var sp = vec4<f32>(0.0);\n    var sn = vec3<f32>(0.0);\n";
        s += "    for (var k = 0u; k < 4u; k++) {\n        let m = bones.m[min(i.indices[k], 63u)];\n        sp += (m * p) * w[k];\n        sn += (m * vec4<f32>(n, 0.0)).xyz * w[k];\n    }\n";
        s += "    p = sp;\n    n = sn;\n";
    }
    s += "    return finish(p, n, col, uv);\n}\n";
    s
}

fn compare_code(c: CompareFunction) -> u32 {
    match c {
        CompareFunction::Never => 0,
        CompareFunction::Less => 1,
        CompareFunction::Equal => 2,
        CompareFunction::LessEqual => 3,
        CompareFunction::Greater => 4,
        CompareFunction::NotEqual => 5,
        CompareFunction::GreaterEqual => 6,
        CompareFunction::Always => 7,
    }
}

fn op_code(o: Op) -> u32 {
    match o {
        Op::Disable => 0,
        Op::Arg1 => 1,
        Op::Arg2 => 2,
        Op::Modulate => 3,
        Op::Modulate2x => 4,
        Op::Modulate4x => 5,
        Op::Add => 6,
        Op::AddSigned => 7,
        Op::Subtract => 8,
        Op::BlendTextureAlpha => 9,
        Op::BlendDiffuseAlpha => 10,
        Op::BlendConstantAlpha => 11,
        Op::BlendCurrentAlpha => 12,
        Op::MultiplyAdd => 13,
    }
}

fn arg_code(a: Arg) -> u32 {
    (match a.source {
        Source::Current => 0,
        Source::Diffuse => 1,
        Source::Texture => 2,
        Source::Constant => 3,
    }) | if a.invert { 16 } else { 0 }
        | if a.alpha { 32 } else { 0 }
}

/// The per-draw uniform block, as 32-bit words, and how many bytes of it the draw uses.
pub(crate) type DrawBlock = [u32; DRAW_BLOCK / 4];

pub(crate) fn draw_block(state: &RenderState, p: &DrawParams) -> (DrawBlock, usize) {
    let mut b = [0u32; DRAW_BLOCK / 4];
    let mut put = |at: usize, v: &[f32]| {
        for (i, x) in v.iter().enumerate() {
            b[at / 4 + i] = x.to_bits();
        }
    };
    put(0, &p.world);
    for (s, st) in state.stages.iter().enumerate() {
        put(64 + s * 64, &st.matrix);
        put(544 + s * 16, &st.constant);
    }
    let m = &p.material;
    put(320, &m.diffuse);
    put(336, &m.ambient);
    put(352, &m.emissive);
    let l = &p.lighting;
    put(368, &[l.ambient[0], l.ambient[1], l.ambient[2], 0.0]);
    let count = l.count.min(MAX_LIGHTS);
    for (k, light) in l.lights.iter().take(count).enumerate() {
        let d = light.direction;
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        let d = if len > 0.0 { [d[0] / len, d[1] / len, d[2] / len] } else { d };
        if k < 4 {
            put(384 + k * 16, &[d[0], d[1], d[2], 0.0]);
            put(448 + k * 16, &[light.color[0], light.color[1], light.color[2], 0.0]);
        } else {
            let hi = k - 4;
            put(720 + hi * 16, &[d[0], d[1], d[2], 0.0]);
            put(784 + hi * 16, &[light.color[0], light.color[1], light.color[2], 0.0]);
        }
    }
    put(512, &state.fog.color);
    let fog = match state.fog.mode {
        FogMode::Off => [0.0, 1.0, 0.0, 0.0],
        FogMode::Linear { start, end } => [start, if end == start { start + 1e-6 } else { end }, 0.0, 1.0],
        FogMode::Exp { density } => [0.0, 1.0, density, 2.0],
        FogMode::Exp2 { density } => [0.0, 1.0, density, 3.0],
        FogMode::LinearScreen { start, end } => [start, if end == start { start + 1e-6 } else { end }, 0.0, 4.0],
        FogMode::LinearScreenHaze { start, end } => [start, if end == start { start + 1e-6 } else { end }, 0.0, 5.0],
        FogMode::LinearHaze { start, end } => [start, if end == start { start + 1e-6 } else { end }, 0.0, 6.0],
        FogMode::HazeBackground => [0.0, 1.0, 0.0, 7.0],
    };
    put(528, &fog);
    put(624, &[(state.alpha_test.reference.clamp(0.0, 1.0) * 255.0).round(), (state.dither_hide.clamp(0.0, 1.0) * 16.0).round(), state.ps1_mode as f32, 0.0]);
    let active = state.stages.iter().position(|s| s.color_op == Op::Disable).unwrap_or(STAGES) as u32;
    let flags = (l.enabled as u32) | (l.normalize as u32) << 1 | (m.diffuse_from_vertex as u32) << 2 | (m.ambient_from_vertex as u32) << 3 | (m.emissive_from_vertex as u32) << 4 | (state.flat_shading as u32) << 5;
    b[608 / 4] = flags;
    b[612 / 4] = count as u32;
    b[616 / 4] = compare_code(state.alpha_test.compare);
    b[620 / 4] = active;
    for (s, st) in state.stages.iter().enumerate() {
        let at = (640 + s * 16) / 4;
        b[at] = op_code(st.color_op);
        b[at + 1] = arg_code(st.color_args[0]) | arg_code(st.color_args[1]) << 8;
        b[at + 2] = op_code(st.alpha_op);
        b[at + 3] = arg_code(st.alpha_args[0]) | arg_code(st.alpha_args[1]) << 8;
        b[704 / 4 + s] = match st.coords {
            TexCoordSource::Uv(n) => n.min(3) as u32,
            TexCoordSource::SphereMap => 4,
            TexCoordSource::Reflection => 5,
            TexCoordSource::Normal => 6,
            TexCoordSource::Position => 7,
        };
    }
    let used = if count <= 4 { DRAW_BLOCK_4 } else { DRAW_BLOCK };
    (b, used)
}

pub(crate) fn view_block(v: &View) -> [u32; VIEW_BLOCK / 4] {
    let mut b = [0u32; VIEW_BLOCK / 4];
    for (i, x) in v.view.iter().chain(v.proj.iter()).chain([v.screen[0], v.screen[1], v.pixel_offset, 0.0].iter()).enumerate() {
        b[i] = x.to_bits();
    }
    if let Some(h) = &v.haze {
        let c = &h.inv_cam;
        let hz = [c[0][0], c[0][1], c[0][2], 0.0, c[1][0], c[1][1], c[1][2], 0.0, c[2][0], c[2][1], c[2][2], 0.0,
            h.eye[0], h.eye[1], h.eye[2], if h.xscale != 0.0 { h.xscale } else { 1.0 },
            h.top, if h.thick > 0.0 { h.thick } else { 1.0 }, h.near, if h.far > h.near { h.far } else { h.near + 1.0 },
            h.strength, h.bg_strength, 0.0, 0.0,
            h.sin_a0, if h.sin_a1 > h.sin_a0 { h.sin_a1 } else { h.sin_a0 + 1e-3 }, if h.focal > 0.0 { h.focal } else { 400.0 }, 0.0,
            h.color[0], h.color[1], h.color[2], 1.0,
            h.viewport[0], h.viewport[1], h.viewport[2].max(1.0), h.viewport[3].max(1.0)];
        for (k, x) in hz.iter().enumerate() { b[36 + k] = x.to_bits(); }
    }
    b
}
