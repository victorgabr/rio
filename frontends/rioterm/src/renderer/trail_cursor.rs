// Cursor trail: a tapered blaze stretched between the cursor's current cell
// and the cell it last occupied. The blaze-capable backends (wgpu / Metal —
// `sugarloaf`'s `supports_blaze`) render it as a dedicated fragment-SDF
// shader overlay (`sugarloaf`'s `draw_cursor_blaze`); every other backend
// keeps a native tapered quad. Both share this state model:
// the trail tapers toward the previous cursor centre and the whole thing
// recedes into the cursor over `decay_fast` with a cubic ease-out.
//
// The model is event-driven and dt-explicit: `age` integrates real frame
// deltas while in flight, so an event-driven renderer with irregular
// in-flight frame timing animates the same path a fixed-cadence one would,
// no sub-stepping required. The one gap that is NOT animation time is idle:
// no frames are scheduled while the trail rests, so the first tick of a new
// flight integrates a nominal frame instead of the whole pause (frame_dt).

use rio_backend::ansi::CursorShape;
use rio_backend::sugarloaf::{CursorBlazeParams, Sugarloaf};
use std::time::Instant;

const DEPTH: f32 = 0.0;

/// Nominal frame integrated when a flight starts from idle: the gap since
/// the last rendered frame is not travel time.
const IDLE_FRAME_DT: f32 = 1.0 / 60.0;

/// Per-step cap while in flight, so a stalled compositor cannot complete
/// the whole animation in one step.
const MAX_FRAME_DT: f32 = 0.1;

/// Trail colours, sRGB-encoded to match rio's gamma-space framebuffer
/// (plain `Bgra8Unorm`, alpha-blended in gamma space like every other
/// sugarloaf pass). Amber `#FFB929` fill + inner glow, red accent border +
/// outer glow — the ghostty `WIP.glsl` palette. The slang source's linear
/// RGB values are kitty-framebuffer-specific; rio blends in gamma space, so
/// the sRGB encoding is what displays as `#FFB929`.
const TRAIL_COLOR: [f32; 4] = [1.0, 0.725, 0.161, 1.0];
const ACCENT_COLOR: [f32; 4] = [1.0, 0.0, 0.0, 1.0];

/// A cursor centre counts as moved when it changes by more than this many
/// cells on either axis (guards float noise on identical positions).
const MOVE_EPSILON: f32 = 1e-6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrailSettings {
    /// Overrides the cursor color when set.
    pub color: Option<[f32; 4]>,
    /// Peak opacity multiplier, 0.0 to 1.0.
    pub opacity: f32,
    /// Blaze lifetime in seconds: the trail recedes into the cursor over
    /// this long with a cubic ease-out. Wired from `trail-cursor-decay[0]`.
    pub decay_fast: f32,
    /// Fade time when the cursor hides, seconds. Also the visibility ramp
    /// rate. Wired from `trail-cursor-decay[1]`.
    pub decay_slow: f32,
    /// Jumps at or under this many cells (both axes) from rest snap instead
    /// of starting a trail.
    pub start_threshold: f32,
}

impl Default for TrailSettings {
    fn default() -> Self {
        Self {
            color: None,
            opacity: 1.0,
            decay_fast: 0.1,
            decay_slow: 0.4,
            start_threshold: 2.0,
        }
    }
}

impl TrailSettings {
    pub fn sanitized(mut self) -> Self {
        // NaN passes through clamp; a non-finite knob takes its default
        // rather than poisoning every frame's arithmetic.
        let defaults = TrailSettings::default();
        if !self.opacity.is_finite() {
            self.opacity = defaults.opacity;
        }
        if !self.decay_fast.is_finite() {
            self.decay_fast = defaults.decay_fast;
        }
        if !self.decay_slow.is_finite() {
            self.decay_slow = defaults.decay_slow;
        }
        if !self.start_threshold.is_finite() {
            self.start_threshold = defaults.start_threshold;
        }
        self.opacity = self.opacity.clamp(0.0, 1.0);
        self.decay_fast = self.decay_fast.clamp(0.001, 10.0);
        // The hide fade can never be shorter than the blaze lifetime.
        self.decay_slow = self.decay_slow.clamp(self.decay_fast, 10.0);
        self.start_threshold = self.start_threshold.max(0.0);
        self
    }
}

pub struct TrailCursor {
    /// Previous cursor centre in cell space (`col + 0.5`, `row + 0.5`), or
    /// `None` when at rest. The trail tapers toward this point.
    prev_centre: Option<[f32; 2]>,
    /// Current cursor centre in cell space (`col + 0.5`, `row + 0.5`).
    last_centre: [f32; 2],
    /// Where the trail is headed: the cursor rect for the current shape,
    /// physical pixels. Kept across a hide so the fade-out happens in place.
    target: [[f32; 2]; 4],
    /// Animation age in seconds; equals `decay_fast` (the blaze duration)
    /// when at rest, so the eased reveal is fully receded.
    age: f32,
    /// Visibility ramp, 0.0 to 1.0. Rises and falls over `decay_slow` so a
    /// hiding cursor fades its trail out instead of cutting it.
    opacity: f32,
    last_tick: Instant,
    /// Trail in flight this frame.
    moving: bool,
    /// One extra frame after settling so the final state paints.
    was_moving: bool,
    /// Frames are still needed (movement or an in-flight fade).
    active: bool,
    /// The previous tick painted the trail (nonzero alpha): one more frame
    /// is owed after it stops, so the scene repaints without it.
    painted: bool,
    route_id: Option<usize>,
    first_frame: bool,
    settings: TrailSettings,
}

/// The cursor rect a shape occupies, as quad corners TL TR BR BL.
/// `None` for a hidden cursor: the trail keeps its previous target and fades
/// where it stands.
///
/// Beam and underline reuse the grid's own sprite geometry
/// (`cursor_thickness`, the bar's boundary straddle, the underline gap) so
/// the trail converges exactly onto the cursor the grid draws, not onto an
/// approximation a few pixels off it.
fn target_rect(
    x: f32,
    y: f32,
    cell_width: f32,
    cell_height: f32,
    shape: CursorShape,
) -> Option<[[f32; 2]; 4]> {
    let t = rio_grid::cursor_thickness(cell_height.max(1.0) as u32);
    let thickness = t as f32;
    let (x0, y0, w, h) = match shape {
        CursorShape::Block => (x, y, cell_width, cell_height),
        // The bar is centered on the LEFT edge of the cursor cell (sprite
        // bearing `-((t + 1) / 2)`), straddling the boundary.
        CursorShape::Beam => (x - t.div_ceil(2) as f32, y, thickness, cell_height),
        // The underline sits at the SGR-underline baseline: `gap` empty
        // rows below it.
        CursorShape::Underline => {
            let gap = rio_grid::underline_gap_below(cell_height.max(1.0) as u32);
            (
                x,
                y + cell_height - thickness - gap as f32,
                cell_width,
                thickness,
            )
        }
        CursorShape::Hidden => return None,
    };
    Some([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]])
}

impl TrailCursor {
    pub fn new(settings: TrailSettings) -> Self {
        let settings = settings.sanitized();
        Self {
            prev_centre: None,
            last_centre: [0.0; 2],
            target: [[0.0; 2]; 4],
            // At rest the blaze is fully receded: age == duration.
            age: settings.decay_fast,
            opacity: 0.0,
            last_tick: Instant::now(),
            moving: false,
            was_moving: false,
            active: false,
            painted: false,
            route_id: None,
            first_frame: true,
            settings,
        }
    }

    /// The animation dt for a frame that arrives `raw` seconds after the
    /// previous one. While idle no frames are scheduled, so the gap since
    /// the last render is not travel time: the first tick of a new flight
    /// integrates one nominal frame instead of completing the whole flight
    /// in a single step. Mid-flight, frames arrive at vsync cadence and the
    /// real dt is what keeps the easing exact, capped so a compositor stall
    /// cannot swallow the animation either.
    #[inline]
    fn frame_dt(&self, raw: f32) -> f32 {
        if self.active {
            raw.min(MAX_FRAME_DT)
        } else {
            IDLE_FRAME_DT
        }
    }

    /// Cubic ease-out of the recede: 1 when the flight just started, 0 when
    /// it has fully receded into the cursor.
    #[inline]
    fn eased(&self) -> f32 {
        let t = (self.age / self.settings.decay_fast).clamp(0.0, 1.0);
        let y = 1.0 - t;
        y * y * y
    }

    /// Advance the trail toward the cursor at (`cursor_x`, `cursor_y`)
    /// physical pixels, currently in cell (`col`, `row`). Returns whether
    /// another frame is needed; while it returns `true` the caller must keep
    /// frames coming or the animation freezes mid-flight.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        cursor_x: f32,
        cursor_y: f32,
        col: f32,
        row: f32,
        cell_width: f32,
        cell_height: f32,
        shape: CursorShape,
        visible: bool,
        route_id: usize,
    ) -> bool {
        let now = Instant::now();
        let dt = self.frame_dt(now.duration_since(self.last_tick).as_secs_f32());
        self.last_tick = now;
        let visible = visible && shape != CursorShape::Hidden;

        let rect = target_rect(cursor_x, cursor_y, cell_width, cell_height, shape);
        if let Some(rect) = rect {
            self.target = rect;
        }

        self.tick(dt, visible, rect.is_some(), route_id, col, row)
    }

    /// The dt-explicit core of [`update`], separated so tests control time.
    /// `col` / `row` are the cursor's cell coordinates; the trail logic works
    /// entirely in cell space (the threshold and the centre tracking are
    /// cell-denominated), so no pixel dimensions are needed here.
    fn tick(
        &mut self,
        dt: f32,
        visible: bool,
        fresh_target: bool,
        route_id: usize,
        col: f32,
        row: f32,
    ) -> bool {
        let duration = self.settings.decay_fast;

        // A panel or tab switch is not cursor travel, and neither is a layout
        // reflow (`snap` arms this same branch): teleport. A hidden cursor
        // keeps the previous panel's rect, and parking on it would smear from
        // foreign coordinates once the cursor shows, so the teleport waits
        // until a real target exists.
        if self.first_frame || self.route_id != Some(route_id) {
            self.route_id = Some(route_id);
            self.first_frame = !fresh_target;
            self.last_centre = [col + 0.5, row + 0.5];
            self.prev_centre = None;
            self.age = duration;
            self.opacity = if visible { 1.0 } else { 0.0 };
            self.moving = false;
            self.was_moving = false;
            self.active = false;
            self.painted = false;
            return false;
        }

        // Cursor travel. From rest, a jump within the threshold snaps:
        // typing-scale movement stays trail-free. Once in flight, every
        // retarget is followed so the trail bends with the cursor: the cell
        // the cursor just left becomes the new taper target.
        let centre = [col + 0.5, row + 0.5];
        let dx = (centre[0] - self.last_centre[0]).abs();
        let dy = (centre[1] - self.last_centre[1]).abs();
        if dx > MOVE_EPSILON || dy > MOVE_EPSILON {
            let at_rest = self.prev_centre.is_none();
            if at_rest
                && dx <= self.settings.start_threshold
                && dy <= self.settings.start_threshold
            {
                // Snap: adopt the new cell without a trail.
                self.last_centre = centre;
            } else {
                self.prev_centre = Some(self.last_centre);
                self.last_centre = centre;
                self.age = 0.0;
            }
        }

        // Flight advance: the blaze recedes over `duration`. A giant dt (an
        // idle terminal waking up) completes the flight within the tick
        // instead of freezing it partway.
        if self.prev_centre.is_some() {
            self.age += dt;
            if self.age >= duration {
                self.prev_centre = None;
                self.age = duration;
            }
        }
        let moving = self.prev_centre.is_some();

        // Visibility ramp. A cursor hidden mid-flight (DECTCEM, as file
        // managers and TUI dashboards do on every refresh) fades its smear
        // out over `decay_slow` instead of letting it animate forever or
        // vanish in one frame. Hidden with the trail parked there is no
        // smear to fade, and a trail lingering over freshly drawn content
        // reads as a phantom cursor, so the opacity drops outright.
        let ramp = dt / self.settings.decay_slow;
        self.opacity = if visible {
            if moving || self.was_moving {
                (self.opacity + ramp).min(1.0)
            } else {
                // Parked and visible nothing is drawn, so restore in one
                // step: a cursor that hides and shows per refresh (TUIs,
                // scrollback) must not dim its next flight by ramping up from
                // the last chop.
                1.0
            }
        } else if moving || self.was_moving {
            (self.opacity - ramp).max(0.0)
        } else {
            0.0
        };
        if !visible && self.opacity <= 0.0 {
            // Fully faded: park so reappearing starts clean. When the previous
            // frame painted the trail, one more frame is owed so the scene
            // repaints without it.
            self.prev_centre = None;
            let extra_frame = moving || self.was_moving || self.painted;
            self.moving = false;
            self.was_moving = false;
            self.painted = false;
            self.active = extra_frame;
            return extra_frame;
        }

        let fading = !visible && self.opacity > 0.0;
        let result = moving || self.was_moving || fading;
        self.was_moving = moving;
        self.moving = moving;
        self.active = result;
        self.painted = result && self.opacity * self.settings.opacity > 0.0;
        result
    }

    /// Draw the trail as a native tapered quad (Vulkan / CPU): three
    /// corners of the target rect plus a vertex at the previous centre, flat
    /// color, alpha scaled by the visibility ramp, the configured opacity, and
    /// the cubic recede ease. The blaze-capable backends (wgpu / Metal) do
    /// not use this — they render the blaze shader overlay instead.
    ///
    /// `cursor_color` applies when no color override is configured. The
    /// previous centre is stored in cell space, so it is converted to physical
    /// pixels here from the panel origin and cell dimensions.
    pub fn draw(
        &self,
        sugarloaf: &mut Sugarloaf,
        scale_factor: f32,
        origin_x: f32,
        origin_y: f32,
        cell_width: f32,
        cell_height: f32,
        cursor_color: [f32; 4],
    ) {
        if !self.active {
            return;
        }
        // At rest there is no smear to draw; the settled state is pure
        // overdraw and the extra post-settle frame presents without it.
        let Some(prev) = self.prev_centre else {
            return;
        };
        let alpha = self.opacity * self.settings.opacity * self.eased();
        if alpha <= 0.0 {
            return;
        }

        // Previous centre in physical pixels (y down).
        let prev_px = [
            origin_x + prev[0] * cell_width,
            origin_y + prev[1] * cell_height,
        ];

        // Target rect edges (y down): TL TR BR BL.
        let left = self.target[0][0];
        let top = self.target[0][1];
        let right = self.target[2][0];
        let bottom = self.target[2][1];
        let cur_x = (left + right) * 0.5;
        let cur_y = (top + bottom) * 0.5;
        let prev_x = prev_px[0];
        let prev_y = prev_px[1];

        // Tapered-quad vertex factors — the y-down adaptation of the shader's
        // math (the y comparisons flip between the two orientations; the
        // mirror image lands on the same physical corners).
        let c1 =
            (cur_x >= prev_x) as u8 as f32 * (cur_y >= prev_y) as u8 as f32;
        let c2 =
            (prev_x >= cur_x) as u8 as f32 * (prev_y >= cur_y) as u8 as f32;
        let vf = 1.0 - c1.max(c2);
        let x_factor = 1.0 - (prev_x >= cur_x) as u8 as f32;
        let y_factor = 1.0 - (prev_y >= cur_y) as u8 as f32;

        let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
        // Three rect corners + the previous centre: the far end collapses
        // onto the centre so the trail tapers to a point away from the cursor.
        let v0 = [lerp(left, right, vf), bottom];
        let v1 = [lerp(left, right, x_factor), lerp(top, bottom, y_factor)];
        let v2 = [lerp(left, right, 1.0 - vf), top];
        let v3 = prev_px;

        let base = self.settings.color.unwrap_or(cursor_color);
        let color = [base[0], base[1], base[2], base[3] * alpha];

        // Logical pixels: sugarloaf.triangle scales internally. Fan from v0.
        let inv = 1.0 / scale_factor;
        sugarloaf.triangle(
            v0[0] * inv, v0[1] * inv, v1[0] * inv, v1[1] * inv, v2[0] * inv,
            v2[1] * inv, DEPTH, color,
        );
        sugarloaf.triangle(
            v0[0] * inv, v0[1] * inv, v2[0] * inv, v2[1] * inv, v3[0] * inv,
            v3[1] * inv, DEPTH, color,
        );
    }

    /// Queue the cursor blaze overlay for the next render. A no-op when
    /// the trail is at rest or fully transparent; the blaze-capable backends
    /// (wgpu / Metal) render the ghostty blaze shader from these params,
    /// every other backend keeps the native [`draw`](Self::draw) quad.
    pub fn draw_blaze(
        &self,
        sugarloaf: &mut Sugarloaf,
        origin_x: f32,
        origin_y: f32,
        cell_width: f32,
        cell_height: f32,
    ) {
        if !self.active {
            return;
        }
        let Some(prev) = self.prev_centre else {
            return;
        };
        let opacity = self.opacity * self.settings.opacity;
        if opacity <= 0.0 {
            return;
        }

        // Previous centre in physical pixels (y down), matching the rect's
        // space so the shader flips both into its y-up pixel space.
        let prev_px = [
            origin_x + prev[0] * cell_width,
            origin_y + prev[1] * cell_height,
        ];

        sugarloaf.draw_cursor_blaze(CursorBlazeParams {
            rect: self.target,
            prev_centre: prev_px,
            progress: (self.age / self.settings.decay_fast).clamp(0.0, 1.0),
            trail_color: self.settings.color.unwrap_or(TRAIL_COLOR),
            accent_color: ACCENT_COLOR,
            opacity,
        });
    }

    /// `true` while another frame is needed to advance the animation.
    #[inline]
    pub fn is_animating(&self) -> bool {
        self.active
    }

    /// Adopt the next real target without travel. Layout changes (window
    /// resize, font-size change) displace the cursor without the cursor having
    /// moved; animating that displacement smears across the reflow.
    #[inline]
    pub fn snap(&mut self) {
        self.first_frame = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CELL_W: f32 = 10.0;
    const CELL_H: f32 = 20.0;

    /// A trail at rest on the origin cell (col 0, row 0). The first tick
    /// teleports onto it.
    fn trail(threshold: f32) -> TrailCursor {
        let mut t = TrailCursor::new(TrailSettings {
            start_threshold: threshold,
            ..TrailSettings::default()
        });
        t.tick(0.016, true, true, 1, 0.0, 0.0);
        t
    }

    /// The exponential form must land on (nearly) the same path regardless of
    /// how the wall-clock time is sliced into frames. This is the property the
    /// previous spring integration lacked, and it is why event-driven
    /// rendering froze or snapped the old trail. The recede is driven by the
    /// accumulated `age`, which is exactly slicing-invariant (`age = Σ dt`),
    /// so the two slicings land on the same animation state.
    #[test]
    fn frame_slicing_does_not_change_the_path() {
        let mut coarse = trail(0.0);
        let mut fine = trail(0.0);

        // One coarse frame vs eight fine frames, same total dt (0.08, under
        // the 0.1s duration so both stay in flight).
        coarse.tick(0.08, true, true, 1, 10.0, 5.0);
        for _ in 0..8 {
            fine.tick(0.01, true, true, 1, 10.0, 5.0);
        }

        assert_eq!(coarse.prev_centre, fine.prev_centre);
        assert!(
            (coarse.age - fine.age).abs() < 1e-5,
            "coarse {} vs fine {}",
            coarse.age,
            fine.age
        );
        assert!(coarse.prev_centre.is_some(), "must still be in flight");
    }

    /// Long frame gaps (an idle terminal waking up) must complete the
    /// animation, not freeze it partway.
    #[test]
    fn giant_dt_settles_instead_of_freezing() {
        let mut t = trail(0.0);
        // A giant dt exhausts the flight within the tick: settled, no trail.
        assert!(!t.tick(5.0, true, true, 1, 30.0, 0.0));
        assert!(t.prev_centre.is_none());
        assert_eq!(t.age, t.settings.decay_fast);
        // Quiet after.
        assert!(!t.tick(0.016, true, true, 1, 30.0, 0.0));
    }

    /// The trail recedes over `duration` and then stops requesting frames:
    /// a bounded number of vsync frames, independent of travel distance.
    #[test]
    fn settles_within_decay_budget() {
        let mut t = trail(0.0);
        let duration = t.settings.decay_fast;
        let mut frames = 0;
        while t.tick(0.016, true, true, 1, 40.0, 0.0) {
            frames += 1;
            assert!(frames < 100, "did not settle");
        }
        assert!(t.prev_centre.is_none());
        // The flight is `duration` long; at 0.016s/frame it ends within
        // duration/0.016 frames, plus the clearing frame the settle owes.
        assert!((frames as f32) <= duration / 0.016 + 3.0);
    }

    /// Typing-scale movement from rest snaps without a trail; jumps beyond
    /// the threshold animate.
    #[test]
    fn start_threshold_gates_from_rest() {
        let mut t = trail(2.0);
        // One cell from rest: within the threshold, snaps (no trail).
        assert!(!t.tick(0.016, true, true, 1, 1.0, 0.0));
        assert!(t.prev_centre.is_none());

        // Far jump: starts a trail.
        assert!(t.tick(0.016, true, true, 1, 20.0, 0.0));
        assert!(t.prev_centre.is_some());
    }

    /// Once in flight, retargets inside the threshold are still followed: the
    /// trail bends with the cursor instead of snapping mid-animation. The cell
    /// the cursor just left becomes the taper target.
    #[test]
    fn mid_flight_retarget_is_followed() {
        let mut t = trail(2.0);
        assert!(t.tick(0.016, true, true, 1, 20.0, 0.0));

        // Retarget one cell over while in flight: followed, and the trail now
        // tapers toward the cell just left (20, 0).
        assert!(t.tick(0.016, true, true, 1, 21.0, 0.0));
        assert_eq!(t.prev_centre, Some([20.5, 0.5]));
        assert!(t.prev_centre.is_some(), "must still be in flight");
    }

    /// The trail tapers toward the cell the cursor just left: the previous
    /// centre is the old cell, the current target is the new one.
    #[test]
    fn trail_anchors_at_previous_cell() {
        let mut t = trail(0.0);
        // Move one cell right from the origin.
        assert!(t.tick(0.016, true, true, 1, 1.0, 0.0));
        assert_eq!(t.prev_centre, Some([0.5, 0.5]));
        assert_eq!(t.last_centre, [1.5, 0.5]);
        assert!(t.prev_centre.is_some(), "trail must be in flight");
    }

    /// A hidden cursor fades the trail out and stops the animation; it must
    /// not keep animating during TUI refreshes (yazi, lazygit) and must not
    /// stick at full opacity.
    #[test]
    fn hidden_cursor_fades_out_and_stops() {
        let mut t = trail(0.0);
        assert!(t.tick(0.016, true, true, 1, 20.0, 0.0));

        // Hide: fade frames are still requested while opacity drains.
        assert!(t.tick(0.016, false, true, 1, 20.0, 0.0));
        assert!(t.opacity < 1.0);

        // Drain past the fade time: parked, quiet.
        t.tick(1.0, false, true, 1, 20.0, 0.0);
        t.tick(0.016, false, true, 1, 20.0, 0.0);
        assert_eq!(t.opacity, 0.0);
        assert!(!t.tick(0.016, false, true, 1, 20.0, 0.0));
        assert!(t.prev_centre.is_none());
    }

    /// Switching panels or tabs teleports: a route change is not cursor travel
    /// and must not smear across the screen.
    #[test]
    fn route_change_teleports() {
        let mut t = trail(0.0);
        assert!(!t.tick(0.016, true, true, 2, 50.0, 30.0));
        assert!(t.prev_centre.is_none());
        assert_eq!(t.last_centre, [50.5, 30.5]);
    }

    /// The gap since the last rendered frame is idle time, not travel time: a
    /// jump after a pause must animate from one nominal frame, not complete
    /// instantly because dt spanned the pause.
    #[test]
    fn idle_gap_is_not_travel_time() {
        let t = trail(0.0);
        assert!(!t.is_animating());
        assert_eq!(t.frame_dt(2.0), IDLE_FRAME_DT);

        let mut t = trail(0.0);
        assert!(t.tick(0.016, true, true, 1, 20.0, 0.0));
        // In flight, real dt applies, capped against stalls.
        assert_eq!(t.frame_dt(0.032), 0.032);
        assert_eq!(t.frame_dt(2.0), MAX_FRAME_DT);
    }

    /// Hiding a cursor whose trail is at rest must not paint a fading phantom
    /// trail over whatever the program draws next.
    #[test]
    fn hide_from_rest_shows_no_phantom() {
        let mut t = trail(0.0);
        // Parked and quiet.
        assert!(!t.tick(0.016, true, true, 1, 0.0, 0.0));
        assert!(!t.tick(0.016, false, true, 1, 0.0, 0.0));
        assert_eq!(t.opacity, 0.0);
    }

    /// When a mid-flight fade drains out, one final frame is granted so the
    /// scene repaints without the trail; the frame after that stays quiet (no
    /// infinite frame requests).
    #[test]
    fn fade_end_grants_exactly_one_clearing_frame() {
        let mut t = trail(0.0);
        assert!(t.tick(0.016, true, true, 1, 20.0, 0.0));

        // Hide and drain the whole fade in one step: the clearing frame is
        // owed because the previous frame painted.
        assert!(t.tick(1.0, false, true, 1, 20.0, 0.0));
        assert_eq!(t.opacity, 0.0);
        assert!(!t.tick(0.016, false, true, 1, 20.0, 0.0));
    }

    /// A hide/show storm at rest (TUIs redrawing with DECTCEM, or scrolling
    /// back and returning) must leave the trail at full strength for its next
    /// flight, not dimmed by the last chop.
    #[test]
    fn reappearing_at_rest_restores_full_opacity() {
        let mut t = trail(0.0);
        for _ in 0..5 {
            t.tick(0.016, false, true, 1, 0.0, 0.0);
            t.tick(0.016, true, true, 1, 0.0, 0.0);
        }
        assert_eq!(t.opacity, 1.0);
    }

    /// The trail can settle while a hide-fade still has opacity left: the
    /// drain tick then owes one clearing frame even though both motion flags
    /// already dropped (the motion-flag logic alone stranded the last painted
    /// trail here).
    #[test]
    fn settle_during_fade_still_clears_the_last_quad() {
        let mut t = trail(0.0);
        assert!(t.tick(0.016, true, true, 1, 20.0, 0.0));

        // Hide mid-flight with a dt that settles the flight while the fade is
        // still in flight.
        assert!(t.tick(0.36, false, true, 1, 20.0, 0.0));
        assert!(!t.moving, "the flight must have settled");
        assert!(t.opacity > 0.0, "the fade must still be in flight");

        // The drain tick paints nothing, but the previous frame did: one
        // clearing frame, then quiet.
        assert!(t.tick(0.05, false, true, 1, 20.0, 0.0));
        assert!(!t.tick(0.016, false, true, 1, 20.0, 0.0));
    }

    /// A route switch while the cursor is hidden keeps a stale target from the
    /// old panel; the teleport must wait for a real target so the first
    /// visible cursor on the new panel doesn't inherit foreign coordinates.
    #[test]
    fn route_change_while_hidden_defers_teleport() {
        let mut t = trail(0.0);
        // Travel on route 1 (in flight toward (50, 30)).
        assert!(t.tick(0.016, true, true, 1, 50.0, 30.0));

        // Switch to route 2 with a hidden cursor: no fresh target, so the
        // teleport is deferred (first_frame stays armed).
        assert!(!t.tick(0.016, false, false, 2, 0.0, 0.0));
        assert!(t.first_frame, "the teleport must be deferred");

        // The cursor appears on the new panel: teleport, no smear from the old
        // panel's coordinates.
        assert!(!t.tick(0.016, true, true, 2, 0.0, 0.0));
        assert!(t.prev_centre.is_none());
        assert_eq!(t.last_centre, [0.5, 0.5]);
    }

    /// After a layout change (`snap`: resize, font-size change), the next cell
    /// is adopted without travel even at jump distance.
    #[test]
    fn snap_adopts_next_target_without_travel() {
        let mut t = trail(0.0);
        t.snap();
        assert!(!t.tick(0.016, true, true, 1, 40.0, 20.0));
        assert!(t.prev_centre.is_none());
        assert_eq!(t.last_centre, [40.5, 20.5]);
    }

    /// Thin shapes must converge onto the cursor the grid actually draws: same
    /// thickness source, the bar's boundary straddle, the underline's baseline
    /// gap.
    #[test]
    fn thin_shapes_match_drawn_cursor_geometry() {
        let t = rio_grid::cursor_thickness(CELL_H as u32) as f32;
        let gap = rio_grid::underline_gap_below(CELL_H as u32) as f32;

        let beam = target_rect(50.0, 40.0, CELL_W, CELL_H, CursorShape::Beam).unwrap();
        assert_eq!(beam[0][0], 50.0 - (t as u32).div_ceil(2) as f32);
        assert_eq!(beam[1][0] - beam[0][0], t);
        assert_eq!(beam[3][1] - beam[0][1], CELL_H);

        let under =
            target_rect(50.0, 40.0, CELL_W, CELL_H, CursorShape::Underline).unwrap();
        assert_eq!(under[0][1], 40.0 + CELL_H - t - gap);
        assert_eq!(under[3][1] - under[0][1], t);
        assert_eq!(under[1][0] - under[0][0], CELL_W);
    }

    #[test]
    fn settings_sanitize_clamps() {
        let s = TrailSettings {
            color: None,
            opacity: 3.0,
            decay_fast: 0.5,
            decay_slow: 0.1,
            start_threshold: -1.0,
        }
        .sanitized();
        assert_eq!(s.opacity, 1.0);
        assert!(s.decay_slow >= s.decay_fast);
        assert_eq!(s.start_threshold, 0.0);
    }
}