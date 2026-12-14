//! Headless GPU-execution harness for the wgpu cursor blaze shader
//! (`sugarloaf/src/renderer/blaze.wgsl`).
//!
//! `blaze.wgsl` is compiled by naga at runtime inside
//! `WgpuRenderer::new`, so compile/logic errors would only surface on the
//! GPU path. This example exercises the exact shader source through a real
//! wgpu render pipeline: it renders one mid-flight frame into an offscreen
//! texture, reads the framebuffer back, prints pixel statistics, and writes
//! a PNG.
//!
//! `WgpuRenderer::new` cannot be constructed headlessly (it takes a
//! `WgpuContext`, whose `wgpu::Surface` requires a window and whose
//! `surface_caps` field is crate-private), so the blaze pipeline creation
//! below is copied verbatim from `WgpuRenderer::new` (shader source via
//! `include_str!`, bind group layout, pipeline layout, uniform buffer,
//! premultiplied blend state), and the uniform packing is copied verbatim
//! from `WgpuRenderer::draw_cursor_blaze`. The public `CursorBlazeParams`
//! type carries the frame state.
//!
//! The offscreen target format is `Bgra8UnormSrgb`, matching the format the
//! real wgpu path configures on macOS for the Srgb colorspace
//! (`WgpuContext::get_macos_texture_format`). The framebuffer is read back
//! as stored sRGB-encoded premultiplied bytes; the PNG un-premultiplies in
//! linear space so viewers show the shader's intended straight colors.
//!
//! Run:
//!   cargo run -p sugarloaf --example blaze_offscreen --features wgpu [out.png]
//! Default output: /tmp/rio-blaze-offscreen.png

#[cfg(feature = "wgpu")]
use sugarloaf::CursorBlazeParams;

/// Harness-only constants and helpers; everything here is used by `run`,
/// which is compiled only with the `wgpu` feature.
#[cfg(feature = "wgpu")]
mod harness {
    /// Shipped trail colours, verbatim from
    /// `frontends/rioterm/src/renderer/trail_cursor.rs`.
    pub const TRAIL_COLOR: [f32; 4] = [1.0, 0.725, 0.161, 1.0]; // amber #FFB929
    pub const ACCENT_COLOR: [f32; 4] = [1.0, 0.0, 0.0, 1.0]; // red #FF0000

    /// Feather widths, verbatim from the `BLAZE_*` constants in
    /// `sugarloaf/src/renderer/mod.rs`. ghostty measures them in a space where
    /// the viewport height spans 2.0; physical px = 0.5 * n * height (see
    /// `WgpuRenderer::draw_cursor_blaze`).
    pub const BLAZE_TRAIL_MOD: f32 = 0.007;
    pub const BLAZE_TRAIL_FILL: f32 = 0.006;
    pub const BLAZE_GLOW_OFFSET: f32 = 0.002;
    pub const BLAZE_GLOW_WIDTH: f32 = 0.004;

    /// Mirror of the crate-private `BlazeUniforms` in
    /// `sugarloaf/src/renderer/mod.rs`: `#[repr(C)]`, 96 bytes, 16-aligned,
    /// byte-for-byte identical to the WGSL struct in `blaze.wgsl`.
    #[repr(C)]
    #[derive(Debug, Clone, Copy, bytemuck::Zeroable, bytemuck::Pod)]
    pub struct BlazeUniforms {
        pub cur_rect: [f32; 4],
        pub prev_centre: [f32; 2],
        pub progress: f32,
        pub opacity: f32,
        pub trail_color: [f32; 4],
        pub accent_color: [f32; 4],
        pub feather_px: [f32; 4],
        pub viewport: [f32; 2],
        pub _pad: [f32; 2],
    }

    pub const WIDTH: u32 = 512;
    pub const HEIGHT: u32 = 512;

    pub fn srgb_to_linear(c: f32) -> f32 {
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }

    pub fn linear_to_srgb(c: f32) -> f32 {
        if c <= 0.0031308 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        }
    }
}

#[cfg(feature = "wgpu")]
fn main() {
    run();
}

#[cfg(not(feature = "wgpu"))]
fn main() {
    eprintln!(
        "blaze_offscreen: requires the wgpu feature \
         (cargo run -p sugarloaf --example blaze_offscreen --features wgpu)"
    );
    std::process::exit(1);
}

#[cfg(feature = "wgpu")]
fn run() {
    use harness::*;

    let out_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/tmp/rio-blaze-offscreen.png".to_string());

    // --- Headless device (no surface) --------------------------------------
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = futures::executor::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("request adapter");
    let (device, queue) = futures::executor::block_on(
        adapter.request_device(&wgpu::DeviceDescriptor::default()),
    )
    .expect("request device");
    let info = adapter.get_info();
    println!("adapter: {:?} backend={:?}", info.name, info.backend);

    // --- Pipeline: verbatim copy of the blaze section of WgpuRenderer::new --
    // naga parses + validates blaze.wgsl here; a compile error panics with
    // the naga diagnostic (that is the failure evidence this harness hunts).
    let blaze_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cursor blaze shader (harness)"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
            "../src/renderer/blaze.wgsl"
        ))),
    });
    let blaze_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("cursor blaze bind group layout (harness)"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(
                    std::mem::size_of::<BlazeUniforms>() as wgpu::BufferAddress,
                ),
            },
            count: None,
        }],
    });
    let blaze_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("cursor blaze pipeline layout (harness)"),
        bind_group_layouts: &[Some(&blaze_bind_group_layout)],
        ..Default::default()
    });
    let blaze_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("cursor blaze uniforms (harness)"),
        size: std::mem::size_of::<BlazeUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let blaze_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cursor blaze bind group (harness)"),
        layout: &blaze_bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &blaze_uniform_buffer,
                offset: 0,
                size: None,
            }),
        }],
    });
    let blaze_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        cache: None,
        label: Some("cursor blaze pipeline (harness)"),
        layout: Some(&blaze_pipeline_layout),
        vertex: wgpu::VertexState {
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            module: &blaze_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            module: &blaze_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Bgra8UnormSrgb,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::One,
                        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
    });
    println!("blaze.wgsl: naga-compiled and pipeline created ({} bytes shader source)",
        include_str!("../src/renderer/blaze.wgsl").len());

    // --- Frame state: mid-flight --------------------------------------------
    // A 24x48 px cursor cell (y-down TL TR BR BL) and a previous centre
    // 96 px diagonally up-left from the cursor centre (212, 256); progress
    // 0.5, opacity 1.0, shipped amber/red colours.
    let params = CursorBlazeParams {
        rect: [
            [200.0, 232.0],
            [224.0, 232.0],
            [224.0, 280.0],
            [200.0, 280.0],
        ],
        prev_centre: [116.0, 160.0],
        progress: 0.5,
        trail_color: TRAIL_COLOR,
        accent_color: ACCENT_COLOR,
        opacity: 1.0,
    };

    // Uniform packing verbatim from `WgpuRenderer::draw_cursor_blaze`.
    let h = HEIGHT as f32;
    let uniforms = BlazeUniforms {
        cur_rect: [
            params.rect[0][0],
            params.rect[0][1],
            params.rect[2][0],
            params.rect[2][1],
        ],
        prev_centre: params.prev_centre,
        progress: params.progress,
        opacity: params.opacity,
        trail_color: params.trail_color,
        accent_color: params.accent_color,
        feather_px: [
            0.5 * BLAZE_TRAIL_MOD * h,
            0.5 * BLAZE_TRAIL_FILL * h,
            0.5 * BLAZE_GLOW_OFFSET * h,
            0.5 * BLAZE_GLOW_WIDTH * h,
        ],
        viewport: [WIDTH as f32, HEIGHT as f32],
        _pad: [0.0; 2],
    };
    let centre = [
        (params.rect[0][0] + params.rect[2][0]) * 0.5,
        (params.rect[0][1] + params.rect[2][1]) * 0.5,
    ];
    let line_length = ((centre[0] - params.prev_centre[0]).powi(2)
        + (centre[1] - params.prev_centre[1]).powi(2))
        .sqrt();
    let eased = (1.0 - params.progress).powi(3);
    println!(
        "frame: cursor rect {}..{} x {}..{} (centre {:?}), prev_centre {:?}, \
         line_length={line_length:.1}px, progress={} -> eased={eased:.4}, \
         reach={:.1}px, opacity={}",
        params.rect[0][0], params.rect[2][0], params.rect[0][1], params.rect[2][1],
        centre, params.prev_centre, params.progress, eased * line_length, params.opacity,
    );
    println!(
        "uniforms: feather_px={:?} viewport={:?}",
        uniforms.feather_px, uniforms.viewport
    );
    queue.write_buffer(&blaze_uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

    // --- Offscreen framebuffer ----------------------------------------------
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("blaze offscreen framebuffer"),
        size: wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Bgra8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    // --- Render one frame -----------------------------------------------------
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("blaze harness encoder"),
    });
    {
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            timestamp_writes: None,
            occlusion_query_set: None,
            label: Some("blaze harness pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(&blaze_pipeline);
        rpass.set_bind_group(0, &blaze_bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }

    // --- Readback -------------------------------------------------------------
    // wgpu rejects submitting a command buffer that uses a mapped buffer, so
    // the destination buffer is mapped only after the copy submission
    // completes (`map_async` + poll).
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("blaze readback"),
        size: (WIDTH as u64) * (HEIGHT as u64) * 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(WIDTH * 4),
                rows_per_image: Some(HEIGHT),
            },
        },
        wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
    );
    let index = queue.submit([encoder.finish()]);
    let (sender, receiver) = std::sync::mpsc::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    loop {
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: Some(index.clone()),
            timeout: None,
        });
        if let Ok(result) = receiver.try_recv() {
            result.expect("readback mapping failed");
            break;
        }
    }

    // --- Pixel statistics (stored BGRA order, sRGB-encoded premultiplied) -----
    let mapped = readback.get_mapped_range(..).expect("readback buffer mapping");
    let mut transparent = 0u64;
    let mut hist: std::collections::BTreeMap<[u8; 4], u64> = std::collections::BTreeMap::new();
    // Histogram of well-visible pixels (a >= 128): the faint outer halo is a
    // broad gradient of near-unique dark colours, so the overall mode is not
    // informative about the blaze itself.
    let mut hist_visible: std::collections::BTreeMap<[u8; 4], u64> =
        std::collections::BTreeMap::new();
    let mut red_dominant = 0u64;
    let mut red_tinted = 0u64;
    let mut amber_dominant = 0u64;
    let mut max_alpha = 0u8;
    let mut alpha_full = 0u64;
    let mut max_r_pixel = [0u8; 4];
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    for (i, px) in mapped.chunks_exact(4).enumerate() {
        // Bgra8UnormSrgb storage order: B, G, R, A.
        let (b, g, r, a) = (px[0] as u32, px[1] as u32, px[2] as u32, px[3] as u32);
        if a == 0 {
            transparent += 1;
            continue;
        }
        let x = (i as u32) % WIDTH;
        let y = (i as u32) / WIDTH;
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
        let color = [r as u8, g as u8, b as u8, a as u8];
        *hist.entry(color).or_default() += 1;
        if a >= 128 {
            *hist_visible.entry(color).or_default() += 1;
        }
        if a as u8 > max_alpha {
            max_alpha = a as u8;
        }
        if a >= 250 {
            alpha_full += 1;
        }
        if r > max_r_pixel[0] as u32 {
            max_r_pixel = color;
        }
        // Red-dominant (accent): red channel strongly above green and blue.
        if r >= 100 && r > 2 * g && r > 2 * b {
            red_dominant += 1;
        }
        // Accent mix: redder than the pure amber fill (amber stores at
        // r/g ~= 1.16; the red accent band pushes r/g above ~1.6), with the
        // faint halo excluded by the r >= 100 floor.
        if r >= 100 && 10 * r > 14 * g && g > b {
            red_tinted += 1;
        }
        // Amber-dominant (trail fill): red > green > blue, red bright.
        if r >= 120 && g >= 60 && b <= 150 && r > g && g > b {
            amber_dominant += 1;
        }
    }
    let non_transparent = WIDTH as u64 * HEIGHT as u64 - transparent;

    println!("pixel stats ({}x{}, stored sRGB premultiplied):", WIDTH, HEIGHT);
    println!("  fully transparent (a==0): {transparent}");
    println!("  non-transparent:          {non_transparent}");
    println!("  red-dominant (accent):    {red_dominant}");
    println!("  accent mix (r>1.4g):      {red_tinted}");
    println!("  amber-dominant (trail):   {amber_dominant}");
    println!("  max alpha: {max_alpha} (a>=250: {alpha_full})");
    println!(
        "  max-R pixel: #{:02X}{:02X}{:02X}{:02X}",
        max_r_pixel[0], max_r_pixel[1], max_r_pixel[2], max_r_pixel[3]
    );
    if non_transparent > 0 {
        println!("  non-transparent bbox:     ({min_x},{min_y})-({max_x},{max_y})");
        let mut ranked: Vec<(&[u8; 4], &u64)> = hist.iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(a.1));
        println!("  top colours overall (#RRGGBBAA: count):");
        for (color, count) in ranked.iter().take(3) {
            println!(
                "    #{:02X}{:02X}{:02X}{:02X}: {count}",
                color[0], color[1], color[2], color[3]
            );
        }
        let mut ranked_visible: Vec<(&[u8; 4], &u64)> = hist_visible.iter().collect();
        ranked_visible.sort_by(|a, b| b.1.cmp(a.1));
        println!("  top colours with a>=128 (dominant visible colour):");
        for (color, count) in ranked_visible.iter().take(5) {
            println!(
                "    #{:02X}{:02X}{:02X}{:02X}: {count}",
                color[0], color[1], color[2], color[3]
            );
        }
    }

    // --- PNG: un-premultiply in linear space so viewers show straight colours --
    let mut rgba = vec![0u8; (WIDTH * HEIGHT * 4) as usize];
    for (i, px) in mapped.chunks_exact(4).enumerate() {
        let (b, g, r, a) = (px[0], px[1], px[2], px[3]);
        let o = i * 4;
        rgba[o + 3] = a;
        if a == 0 {
            continue;
        }
        let af = a as f32 / 255.0;
        for (channel, stored) in [(0, r), (1, g), (2, b)] {
            let straight = linear_to_srgb(srgb_to_linear(stored as f32 / 255.0) / af);
            rgba[o + channel] = (straight * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    drop(mapped);
    readback.unmap();

    let file = std::fs::File::create(&out_path).expect("create png output");
    let mut writer = std::io::BufWriter::new(file);
    {
        let mut png_encoder = png::Encoder::new(&mut writer, WIDTH, HEIGHT);
        png_encoder.set_color(png::ColorType::Rgba);
        png_encoder.set_depth(png::BitDepth::Eight);
        let mut png_writer = png_encoder.write_header().expect("png header");
        png_writer.write_image_data(&rgba).expect("png image data");
    }
    drop(writer);
    let size = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    println!("wrote {out_path} ({size} bytes)");

    // The shipped feathers mix the red accent into the amber fill, so strict
    // red channel dominance never occurs; accent presence = the accent mix.
    let ok = non_transparent > 0 && amber_dominant > 0 && (red_dominant > 0 || red_tinted > 0);
    if ok {
        println!(
            "RESULT: blaze.wgsl compiled + GPU-executed via wgpu ({:?}): \
             amber/red pixels present, transparent field intact.",
            info.backend
        );
    } else {
        println!(
            "RESULT: blaze.wgsl executed but produced unexpected pixels \
             (non_transparent={non_transparent}, red={red_dominant}, amber={amber_dominant})."
        );
        std::process::exit(1);
    }
}