#include <metal_stdlib>
using namespace metal;

// Cursor blaze overlay — MSL translation of `blaze.wgsl` (which ports
// ghostty's `shaders/WIP.glsl` via
// `~/.config/kitty/shaders/cursor-blaze-tapered.slang`). A quad is
// stretched between the current cursor rectangle and the previous cursor
// centre; its far end collapses onto that centre so the blaze tapers to a
// point away from the cursor. Amber fill with a red accent border, plus
// accent/amber glow rings hugging the cursor rectangle, receding back into
// the cursor with the ghostty pow(1 - t, 3) ease.
//
// Coordinate spaces
// -----------------
// The CPU hands us the cursor rect and previous centre in rio surface
// space: physical pixels, top-left origin, y DOWN. The fragment shader
// reconstructs kitty's pixel space (physical pixels, bottom-left origin,
// y UP) from the fullscreen-triangle UV and flips both the rect and the
// centre into it, so the SDF math below is a verbatim port of the WGSL
// (and, through it, the slang source).
//
// Compositing deviation from kitty
// --------------------------------
// Kitty lerps its paint chain in place against the live framebuffer
// colour. A Metal render pass cannot sample the attachment it is drawing
// into, so the chain here accumulates the paint layers on a zero base
// instead: the accumulated alpha is the total coverage and the
// accumulated rgb is premultiplied by it. The pipeline therefore uses a
// PREMULTIPLIED blend (One / OneMinusSrcAlpha) and outputs
// `painted * coverage` — exact for the layer painting everywhere (fully
// painted, unpainted, and feathered edges alike), with no
// double-application of coverage. The one residual difference from kitty
// is that the accumulated layer colour does not depend on the frame
// colour underneath, so at partial-coverage feather pixels the result
// keeps slightly more frame colour than kitty's in-place lerp would.
//
// Feather widths arrive pre-multiplied to physical pixels (see
// `Renderer::draw_cursor_blaze_metal`): ghostty measures them in a space
// where the viewport height spans 2.0, so
// `px = 0.5 * n * viewport_height`.
//
// Colour space decision (Metal surface)
// ------------------------------------
// The CAMetalLayer is plain `BGRA8Unorm` — gamma space, DisplayP3-tagged
// — deliberately NOT `BGRA8UnormSrgb` (see `context/metal.rs`): there is
// no hardware transfer curve on write, so every pass emits *already
// gamma-encoded* values and alpha-blends in gamma space (the repo-wide
// convention, matching ghostty `alpha-blending = native`). The trail and
// accent uniforms arrive sRGB-encoded — the same bytes the wgpu path
// writes verbatim to its gamma-space `Bgra8Unorm` surface. Writing them
// verbatim here would be wrong in one specific way: the DisplayP3 tag
// means stored values are interpreted with P3 primaries, so sRGB-encoded
// amber would display oversaturated (the round-1 "brighter amber" risk).
// The fix is the same one every other Metal pass applies: route the
// painted rgb through `prepare_output_rgb` (linearize → DisplayP3 gamut
// matrix per `input_colorspace` → re-encode) before premultiplying by
// coverage, so the blaze sits in the same gamut as the grid and text
// colours. Alpha is linear by convention — never routed through the
// transfer functions.
//
// `input_colorspace` rides buffer(1) inside the same `Globals` struct the
// other Metal pipelines bind there (`renderer.metal`, `image.metal`); the
// blaze ignores the transform (it synthesises its own fullscreen
// triangle). MSL forbids scalar buffer parameters, hence the struct. The
// 96-byte uniform block at buffer(0) is field-for-field identical to the
// WGSL `BlazeUniforms` so both backends share one Rust struct.

struct BlazeUniforms {
    // Cursor rect, physical pixels, y DOWN (top-left origin):
    // x = left, y = top, z = right, w = bottom.
    float4 cur_rect;
    // Previous cursor centre, physical pixels, y DOWN.
    float2 prev_centre;
    // Raw animation progress, age / duration, clamped to 0..1 by the CPU.
    float progress;
    // Overall opacity multiplier (visibility ramp * configured opacity).
    float opacity;
    // Fill + inner glow colour (amber), sRGB-encoded.
    float4 trail_color;
    // Accent border + outer glow colour (red), sRGB-encoded.
    float4 accent_color;
    // Feather widths in physical pixels: x = trail border offset,
    // y = amber fill feather, z = cursor glow inner offset,
    // w = cursor glow feather.
    float4 feather_px;
    // Viewport size in physical pixels.
    float2 viewport;
    // Trailing pad so the struct is exactly 96 bytes (16-aligned),
    // matching the Rust `BlazeUniforms` layout byte for byte.
    float2 _pad;
};

struct BlazeVertexOut {
    float4 position [[position]];
    float2 uv;
};

// Mirrors the Rust `Globals` in `renderer/mod.rs` — duplicated from
// `renderer.metal` so this library stays self-contained. The transform is
// unused here (the vertex shader synthesises the fullscreen triangle);
// only `input_colorspace` is read, by `prepare_output_rgb` below.
struct Globals {
    float4x4 transform;
    uchar input_colorspace;
};

// Oversized triangle covering the whole clip space; no vertex buffer
// needed (the vertex shader synthesises it from `vertex_id`).
constant float2 FULLSCREEN_TRIANGLE[3] = {
    float2(-1.0, -1.0),
    float2(3.0, -1.0),
    float2(-1.0, 3.0),
};

vertex BlazeVertexOut blaze_vs(uint vertex_id [[vertex_id]]) {
    float2 ndc = FULLSCREEN_TRIANGLE[vertex_id];
    BlazeVertexOut out;
    out.position = float4(ndc, 0.0, 1.0);
    // (0,0) at NDC bottom-left, (1,1) at NDC top-right.
    out.uv = (ndc + float2(1.0)) * 0.5;
    return out;
}

// pow(1 - x, 3), branchless.
float blaze_ease(float x) {
    float y = 1.0 - x;
    return y * y * y;
}

// SDF of an axis-aligned box: p = query point, center = centre,
// hext = half-extents.
float blaze_sd_box(float2 p, float2 center, float2 hext) {
    float2 q = abs(p - center) - hext;
    return length(max(q, float2(0.0))) + min(max(q.x, q.y), 0.0);
}

// One edge of the quadrilateral SDF: nearest squared distance plus the
// winding sign it contributes. `denom` is guarded against a degenerate
// (zero-length) edge: the slang source relies on 0/0 = NaN being dropped
// by min(), which is not guaranteed for MSL NaN handling either.
float2 blaze_seg(
    float2 p,
    float2 a,
    float2 b,
    float s_in,
    float d_in
) {
    float2 e = b - a;
    float2 w = p - a;
    float denom = max(dot(e, e), 1e-12);
    float2 proj = a + e * clamp(dot(w, e) / denom, 0.0, 1.0);
    float2 diff = p - proj;
    float d = min(d_in, dot(diff, diff));

    float c0 = step(0.0, p.y - a.y);
    float c1 = 1.0 - step(0.0, p.y - b.y);
    float c2 = 1.0 - step(0.0, e.x * w.y - e.y * w.x);
    float all_cond = c0 * c1 * c2;
    float none_cond = (1.0 - c0) * (1.0 - c1) * (1.0 - c2);
    float s = s_in * mix(1.0, -1.0, step(0.5, all_cond + none_cond));
    return float2(d, s);
}

// Signed distance to the trail quadrilateral (three corners of the
// current rectangle plus the previous centre), with the winding sign from
// the edges.
float blaze_sd_quad(
    float2 p,
    float2 v0,
    float2 v1,
    float2 v2,
    float2 v3
) {
    float s = 1.0;
    float d = dot(p - v0, p - v0);
    float2 r0 = blaze_seg(p, v0, v3, s, d);
    d = r0.x;
    s = r0.y;
    float2 r1 = blaze_seg(p, v1, v0, s, d);
    d = r1.x;
    s = r1.y;
    float2 r2 = blaze_seg(p, v2, v1, s, d);
    d = r2.x;
    s = r2.y;
    float2 r3 = blaze_seg(p, v3, v2, s, d);
    d = r3.x;
    s = r3.y;
    return s * sqrt(d);
}

// 0 for up-left / down-right moves, 1 otherwise: picks which vertical edge
// of the current rectangle the trail starts from, keeping the quad
// untwisted in every movement direction.
float blaze_vertex_factor(float2 cur, float2 prev) {
    float c1 = step(prev.x, cur.x) * step(cur.y, prev.y);
    float c2 = step(cur.x, prev.x) * step(prev.y, cur.y);
    return 1.0 - max(c1, c2);
}

// ghostty's coverage ramp smoothstep(0.0, sdf + edge, w): full coverage on
// and inside the outline, feathered away over about `w` pixels beyond it.
float blaze_ramp(float sdf, float edge, float w) {
    float t = clamp(w / max(sdf + edge, 1e-5), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// How much blaze is still visible `sdf` pixels away from the cursor
// rectangle: ghostty's smoothstep(0.0, sdf, reach). Zero inside the
// rectangle, so the real cursor stays crisp; `reach` shrinks to nothing as
// the animation runs, pulling the blaze back into the cursor.
float blaze_reveal(float sdf, float reach) {
    float outside = step(0.0, sdf);
    float t = clamp(reach / max(sdf, 1e-5), 0.0, 1.0) * outside;
    return t * t * (3.0 - 2.0 * t);
}

// sRGB transfer curve (IEC 61966-2-1) + DisplayP3 gamut matrices —
// duplicated verbatim from `renderer.metal` so this shader library stays
// self-contained (Metal libraries cannot include each other). Pipeline:
// sRGB-encoded CPU input → linearize → gamut conversion matrix →
// unlinearize → write to the plain `BGRA8Unorm` / DisplayP3-tagged
// drawable. Alpha is linear by convention — never routed through these.
float3 srgb_to_linear(float3 c) {
    float3 lo = c / 12.92;
    float3 hi = pow((c + 0.055) / 1.055, 2.4);
    return select(lo, hi, c > 0.04045);
}

float3 linear_to_srgb(float3 c) {
    float3 lo = c * 12.92;
    float3 hi = pow(c, 1.0 / 2.4) * 1.055 - 0.055;
    return select(lo, hi, c > 0.0031308);
}

// Bradford-adapted sRGB D65 primaries → DisplayP3 D65 primaries, in
// linear light (see `renderer.metal`).
float3 srgb_to_p3(float3 linear_srgb) {
    return float3(
        dot(linear_srgb, float3(0.82246197, 0.17753803, 0.0)),
        dot(linear_srgb, float3(0.03319420, 0.96680580, 0.0)),
        dot(linear_srgb, float3(0.01708263, 0.07239744, 0.91051993))
    );
}

// Bradford-adapted Rec.2020 D65 primaries → DisplayP3 D65 primaries, in
// linear light (see `renderer.metal`).
float3 rec2020_to_p3(float3 linear_r2020) {
    return float3(
        dot(linear_r2020, float3( 1.34357825, -0.28217967, -0.06139858)),
        dot(linear_r2020, float3(-0.06529745,  1.08782226, -0.02252481)),
        dot(linear_r2020, float3( 0.00282179, -0.02598807,  1.02316628))
    );
}

// One-shot: sRGB-encoded → linear → primaries to DisplayP3 (by
// `input_colorspace`) → sRGB-encode again. Same chain every other Metal
// pass runs, so the blaze amber/red sit in the same gamut as the grid and
// text colours on the P3-tagged surface.
// 0 = sRGB → sRGB → P3 matrix
// 1 = DisplayP3 → identity (already P3)
// 2 = Rec.2020 → Rec.2020 → P3 matrix
float3 prepare_output_rgb(float3 srgb, uint input_colorspace) {
    float3 lin = srgb_to_linear(srgb);
    if (input_colorspace == 0u) {
        lin = srgb_to_p3(lin);
    } else if (input_colorspace == 2u) {
        lin = rec2020_to_p3(lin);
    }
    return linear_to_srgb(lin);
}

fragment float4 blaze_fs(
    BlazeVertexOut in [[stage_in]],
    constant BlazeUniforms& u [[buffer(0)]],
    constant Globals& globals [[buffer(1)]]
) {
    float progress = clamp(u.progress, 0.0, 1.0);
    float eased = blaze_ease(progress);
    if (u.opacity <= 0.0 || eased <= 0.0) {
        return float4(0.0);
    }

    // Pixel space, origin bottom-left, y up: aspect-correct distances.
    float2 px = in.uv * u.viewport;

    // Flip the y-down cursor rect into y-up. `cur_rect` is (left, top,
    // right, bottom) with top < bottom in y-down space; after the flip
    // top > bottom.
    float cur_left = u.cur_rect.x;
    float cur_right = u.cur_rect.z;
    float cur_top = u.viewport.y - u.cur_rect.y;
    float cur_bottom = u.viewport.y - u.cur_rect.w;
    float2 cur_center = float2(
        (cur_left + cur_right) * 0.5,
        (cur_top + cur_bottom) * 0.5
    );
    // Flip the y-down previous centre into y-up.
    float2 prev_center = float2(u.prev_centre.x, u.viewport.y - u.prev_centre.y);

    // The blaze reaches at most as far as the previous cursor.
    float line_length = length(cur_center - prev_center);
    if (line_length <= 0.0) {
        return float4(0.0);
    }

    // Trail quad: three corners of the current rectangle, one point at the
    // previous centre.
    float vf = blaze_vertex_factor(cur_center, prev_center);
    float x_factor = 1.0 - step(cur_center.x, prev_center.x);
    float y_factor = 1.0 - step(prev_center.y, cur_center.y);
    float2 v0 = float2(mix(cur_left, cur_right, vf), cur_bottom);
    float2 v1 = float2(
        mix(cur_left, cur_right, x_factor),
        mix(cur_top, cur_bottom, y_factor)
    );
    float2 v2 = float2(mix(cur_left, cur_right, 1.0 - vf), cur_top);
    float2 v3 = prev_center;

    float sdf_cursor = blaze_sd_box(
        px,
        cur_center,
        float2(cur_right - cur_left, cur_top - cur_bottom) * 0.5
    );
    float sdf_trail = blaze_sd_quad(px, v0, v1, v2, v3);

    // Paint chain on a zero base: red accent along the trail outline,
    // amber fill taking over toward the inside, then the accent/amber glow
    // rings hugging the cursor rectangle.
    float4 painted = float4(0.0);
    painted = painted * (1.0 - blaze_ramp(sdf_trail, u.feather_px.x, u.feather_px.x))
        + u.accent_color * blaze_ramp(sdf_trail, u.feather_px.x, u.feather_px.x);
    painted = painted * (1.0 - blaze_ramp(sdf_trail, u.feather_px.x, u.feather_px.y))
        + u.trail_color * blaze_ramp(sdf_trail, u.feather_px.x, u.feather_px.y);
    painted = painted * (1.0 - blaze_ramp(sdf_cursor, u.feather_px.z, u.feather_px.w))
        + u.accent_color * blaze_ramp(sdf_cursor, u.feather_px.z, u.feather_px.w);
    painted = painted * (1.0 - blaze_ramp(sdf_cursor, u.feather_px.z, u.feather_px.w))
        + u.trail_color * blaze_ramp(sdf_cursor, u.feather_px.z, u.feather_px.w);

    float reveal = blaze_reveal(sdf_cursor, eased * line_length);
    float coverage = reveal * u.opacity;
    // Colour space: the painted rgb is sRGB-encoded straight layer colour
    // (premultiplied by the chain's accumulated alpha, which is 1.0 for
    // the frontend's opaque trail colours). Route it through the same
    // encode chain as every other Metal pass so it lands in the
    // DisplayP3-tagged gamma-space framebuffer correctly — see the
    // "Colour space decision" note at the top of this file.
    float3 out_rgb = prepare_output_rgb(painted.rgb, uint(globals.input_colorspace));
    // `painted` is premultiplied by `painted.a`; scaling rgb by the same
    // coverage keeps it premultiplied for the One/OneMinusSrcAlpha blend.
    return float4(out_rgb * coverage, painted.a * coverage);
}