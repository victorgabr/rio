// Cursor blaze overlay — ported from ghostty shaders/WIP.glsl via
// ~/.config/kitty/shaders/cursor-blaze-tapered.slang. A quad is stretched
// between the current cursor rectangle and the previous cursor centre; its
// far end collapses onto that centre so the blaze tapers to a point away
// from the cursor. Amber fill with a red accent border, plus accent/amber
// glow rings hugging the cursor rectangle, receding back into the cursor
// with the ghostty pow(1 - t, 3) ease.
//
// Coordinate spaces
// -----------------
// The CPU hands us the cursor rect and previous centre in rio surface space:
// physical pixels, top-left origin, y DOWN. The fragment shader reconstructs
// kitty's pixel space (physical pixels, bottom-left origin, y UP) from the
// fullscreen-triangle UV and flips both the rect and the centre into it, so
// the SDF math below is a verbatim port of the slang source.
//
// Compositing deviation from kitty
// --------------------------------
// Kitty lerps its paint chain in place against the live framebuffer colour.
// A wgpu render pass cannot sample the attachment it is drawing into, so the
// chain here accumulates the paint layers on a zero base instead: the
// accumulated alpha is the total coverage and the accumulated rgb is
// premultiplied by it. The pipeline therefore uses a PREMULTIPLIED blend
// (One / OneMinusSrcAlpha) and outputs `painted * coverage` — exact for the
// layer painting everywhere (fully painted, unpainted, and feathered edges
// alike), with no double-application of coverage. The one residual difference
// from kitty is that the accumulated layer colour does not depend on the
// frame colour underneath, so at partial-coverage feather pixels the result
// keeps slightly more frame colour than kitty's in-place lerp would.
//
// Feather widths arrive pre-multiplied to physical pixels (see
// `WgpuRenderer::draw_cursor_blaze`): ghostty measures them in a space where
// the viewport height spans 2.0, so `px = 0.5 * n * viewport_height`.

struct BlazeUniforms {
    // Cursor rect, physical pixels, y DOWN (top-left origin):
    // x = left, y = top, z = right, w = bottom.
    cur_rect: vec4<f32>,
    // Previous cursor centre, physical pixels, y DOWN.
    prev_centre: vec2<f32>,
    // Raw animation progress, age / duration, clamped to 0..1 by the CPU.
    progress: f32,
    // Overall opacity multiplier (visibility ramp * configured opacity).
    opacity: f32,
    // Fill + inner glow colour (amber), sRGB-encoded.
    trail_color: vec4<f32>,
    // Accent border + outer glow colour (red), sRGB-encoded.
    accent_color: vec4<f32>,
    // Feather widths in physical pixels: x = trail border offset,
    // y = amber fill feather, z = cursor glow inner offset,
    // w = cursor glow feather.
    feather_px: vec4<f32>,
    // Viewport size in physical pixels.
    viewport: vec2<f32>,
    // Trailing pad so the struct is exactly 96 bytes (16-aligned), matching
    // the Rust `BlazeUniforms` layout byte for byte.
    _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: BlazeUniforms;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// Oversized triangle covering the whole clip space; no vertex buffer needed.
const FULLSCREEN_TRIANGLE: array<vec2<f32>, 3> = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOut {
    let ndc = FULLSCREEN_TRIANGLE[vertex_index];
    var out: VertexOut;
    out.position = vec4<f32>(ndc, 0.0, 1.0);
    // (0,0) at NDC bottom-left, (1,1) at NDC top-right.
    out.uv = (ndc + vec2<f32>(1.0, 1.0)) * 0.5;
    return out;
}

// pow(1 - x, 3), branchless.
fn blaze_ease(x: f32) -> f32 {
    let y = 1.0 - x;
    return y * y * y;
}

// SDF of an axis-aligned box: p = query point, center = centre,
// hext = half-extents.
fn blaze_sd_box(p: vec2<f32>, center: vec2<f32>, hext: vec2<f32>) -> f32 {
    let q = abs(p - center) - hext;
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0);
}

// One edge of the quadrilateral SDF: nearest squared distance plus the
// winding sign it contributes. `denom` is guarded against a degenerate
// (zero-length) edge: the slang source relies on 0/0 = NaN being dropped by
// min(), which is not guaranteed for WGSL NaN handling.
fn blaze_seg(
    p: vec2<f32>,
    a: vec2<f32>,
    b: vec2<f32>,
    s_in: f32,
    d_in: f32,
) -> vec2<f32> {
    let e = b - a;
    let w = p - a;
    let denom = max(dot(e, e), 1e-12);
    let proj = a + e * clamp(dot(w, e) / denom, 0.0, 1.0);
    let diff = p - proj;
    let d = min(d_in, dot(diff, diff));

    let c0 = step(0.0, p.y - a.y);
    let c1 = 1.0 - step(0.0, p.y - b.y);
    let c2 = 1.0 - step(0.0, e.x * w.y - e.y * w.x);
    let all_cond = c0 * c1 * c2;
    let none_cond = (1.0 - c0) * (1.0 - c1) * (1.0 - c2);
    let s = s_in * mix(1.0, -1.0, step(0.5, all_cond + none_cond));
    return vec2<f32>(d, s);
}

// Signed distance to the trail quadrilateral (three corners of the current
// rectangle plus the previous centre), with the winding sign from the edges.
fn blaze_sd_quad(
    p: vec2<f32>,
    v0: vec2<f32>,
    v1: vec2<f32>,
    v2: vec2<f32>,
    v3: vec2<f32>,
) -> f32 {
    var s = 1.0;
    var d = dot(p - v0, p - v0);
    let r0 = blaze_seg(p, v0, v3, s, d);
    d = r0.x;
    s = r0.y;
    let r1 = blaze_seg(p, v1, v0, s, d);
    d = r1.x;
    s = r1.y;
    let r2 = blaze_seg(p, v2, v1, s, d);
    d = r2.x;
    s = r2.y;
    let r3 = blaze_seg(p, v3, v2, s, d);
    d = r3.x;
    s = r3.y;
    return s * sqrt(d);
}

// 0 for up-left / down-right moves, 1 otherwise: picks which vertical edge of
// the current rectangle the trail starts from, keeping the quad untwisted in
// every movement direction.
fn blaze_vertex_factor(cur: vec2<f32>, prev: vec2<f32>) -> f32 {
    let c1 = step(prev.x, cur.x) * step(cur.y, prev.y);
    let c2 = step(cur.x, prev.x) * step(prev.y, cur.y);
    return 1.0 - max(c1, c2);
}

// ghostty's coverage ramp smoothstep(0.0, sdf + edge, w): full coverage on and
// inside the outline, feathered away over about `w` pixels beyond it.
fn blaze_ramp(sdf: f32, edge: f32, w: f32) -> f32 {
    let t = clamp(w / max(sdf + edge, 1e-5), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// How much blaze is still visible `sdf` pixels away from the cursor
// rectangle: ghostty's smoothstep(0.0, sdf, reach). Zero inside the
// rectangle, so the real cursor stays crisp; `reach` shrinks to nothing as
// the animation runs, pulling the blaze back into the cursor.
fn blaze_reveal(sdf: f32, reach: f32) -> f32 {
    let outside = step(0.0, sdf);
    let t = clamp(reach / max(sdf, 1e-5), 0.0, 1.0) * outside;
    return t * t * (3.0 - 2.0 * t);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let progress = clamp(u.progress, 0.0, 1.0);
    let eased = blaze_ease(progress);
    if (u.opacity <= 0.0 || eased <= 0.0) {
        return vec4<f32>(0.0);
    }

    // Pixel space, origin bottom-left, y up: aspect-correct distances.
    let px = in.uv * u.viewport;

    // Flip the y-down cursor rect into y-up. `cur_rect` is (left, top, right,
    // bottom) with top < bottom in y-down space; after the flip top > bottom.
    let cur_left = u.cur_rect.x;
    let cur_right = u.cur_rect.z;
    let cur_top = u.viewport.y - u.cur_rect.y;
    let cur_bottom = u.viewport.y - u.cur_rect.w;
    let cur_center = vec2<f32>((cur_left + cur_right) * 0.5, (cur_top + cur_bottom) * 0.5);
    // Flip the y-down previous centre into y-up.
    let prev_center = vec2<f32>(u.prev_centre.x, u.viewport.y - u.prev_centre.y);

    // The blaze reaches at most as far as the previous cursor.
    let line_length = length(cur_center - prev_center);
    if (line_length <= 0.0) {
        return vec4<f32>(0.0);
    }

    // Trail quad: three corners of the current rectangle, one point at the
    // previous centre.
    let vf = blaze_vertex_factor(cur_center, prev_center);
    let x_factor = 1.0 - step(cur_center.x, prev_center.x);
    let y_factor = 1.0 - step(prev_center.y, cur_center.y);
    let v0 = vec2<f32>(mix(cur_left, cur_right, vf), cur_bottom);
    let v1 = vec2<f32>(
        mix(cur_left, cur_right, x_factor),
        mix(cur_top, cur_bottom, y_factor),
    );
    let v2 = vec2<f32>(mix(cur_left, cur_right, 1.0 - vf), cur_top);
    let v3 = prev_center;

    let sdf_cursor = blaze_sd_box(
        px,
        cur_center,
        vec2<f32>(cur_right - cur_left, cur_top - cur_bottom) * 0.5,
    );
    let sdf_trail = blaze_sd_quad(px, v0, v1, v2, v3);

    // Paint chain on a zero base: red accent along the trail outline, amber
    // fill taking over toward the inside, then the accent/amber glow rings
    // hugging the cursor rectangle.
    var painted = vec4<f32>(0.0);
    painted = painted * (1.0 - blaze_ramp(sdf_trail, u.feather_px.x, u.feather_px.x))
        + u.accent_color * blaze_ramp(sdf_trail, u.feather_px.x, u.feather_px.x);
    painted = painted * (1.0 - blaze_ramp(sdf_trail, u.feather_px.x, u.feather_px.y))
        + u.trail_color * blaze_ramp(sdf_trail, u.feather_px.x, u.feather_px.y);
    painted = painted * (1.0 - blaze_ramp(sdf_cursor, u.feather_px.z, u.feather_px.w))
        + u.accent_color * blaze_ramp(sdf_cursor, u.feather_px.z, u.feather_px.w);
    painted = painted * (1.0 - blaze_ramp(sdf_cursor, u.feather_px.z, u.feather_px.w))
        + u.trail_color * blaze_ramp(sdf_cursor, u.feather_px.z, u.feather_px.w);

    let reveal = blaze_reveal(sdf_cursor, eased * line_length);
    let coverage = reveal * u.opacity;
    // `painted` is premultiplied by `painted.a`; scaling rgb by the same
    // coverage keeps it premultiplied for the One/OneMinusSrcAlpha blend.
    return vec4<f32>(painted.rgb * coverage, painted.a * coverage);
}