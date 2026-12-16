# Fork notes: the cursor blaze trail

This fork of rio adds a cursor trail that reproduces the ghostty shader WIP.glsl.
The trail is amber. It tapers toward the position of the previous cursor.
A red accent band shows on the trail edge. The effect runs on the wgpu and Metal
backends. Other backends keep the native trail.

## Config

The config file is `~/.config/rio/config.toml`. On Windows, the config file is in
`%USERPROFILE%\AppData\Local\rio`. Set `RIO_CONFIG_HOME` to read the config from
another directory.

The trail keys live in the `[effects]` table, not at the top level. A top-level
`trail-cursor = true` is an unknown key, so rio drops it and runs with defaults.
Rio logs `failure to parse config file, falling back to default` when the TOML is
broken, and starts anyway.

| Key (inside `[effects]`) | Effect |
|---|---|
| `trail-cursor` | `true` shows the trail |
| `trail-cursor-color` | hex color of the trail; unset follows the cursor color |
| `trail-cursor-decay` | two values in ms; the first is the fast corner, the second the slow one |
| `trail-cursor-opacity` | opacity from 0.0 to 1.0, default 1.0 |
| `trail-cursor-start-threshold` | jumps at or under this many cells start no trail; `0` animates every move, default 2 |

Example:

```toml
[effects]
trail-cursor = true
trail-cursor-color = "#F07178"
trail-cursor-opacity = 0.4
trail-cursor-decay = [100, 250]
trail-cursor-start-threshold = 0
```

Set the first decay value to `100` for the same duration as ghostty.

Rio re-reads the config directory while it runs. A watcher on `~/.config/rio`
does not see an edit to a file that a symlink points at, such as a file managed
by GNU stow. Restart rio after editing a stowed config.

## Build the CLI binary

1. Install Rust from rustup.rs.
2. Run `cargo build --release` in the repository root. The binary is at `target/release/rio`.

## Install the CLI binary as the main terminal

1. Run `cargo install --path frontends/rioterm --locked`. The binary lands in
   `~/.cargo/bin/rio`.
2. Run `rio --version`. It prints `rioterm 0.6.0`.
3. If `which rio` finds nothing, add `export PATH="$HOME/.cargo/bin:$PATH"` to
   `~/.zshenv` and open a new terminal.
4. If `which rio` shows `/opt/homebrew/bin/rio`, run `brew unlink rio`. That path
   comes before `~/.cargo/bin` in PATH.

The CLI install and the app install are separate. The CLI build compiles the
workspace again outside `target/release`, so it takes a few minutes.

## Install the Mac app

The app adds Spotlight launch and the Rio icon.

Run `make install-app`. One command builds the release binary, copies the
`misc/osx/Rio.app` template to `target/release/osx/Rio.app`, puts the binary in
`Contents/MacOS`, fills in the version fields, signs the bundle with an ad-hoc
signature, and replaces `/Applications/Rio.app`.

CAUTION: `make install-app` removes `/Applications/Rio.app` without asking.
Close any open Rio window first.

Then type `rio` in Spotlight and press Return. `open -a Rio` works too.

To build the bundle without installing it, run `make app-native`. The bundle stays
in `target/release/osx/Rio.app`.

Do not use `make release-macos` or `make install-macos` for a local install. Both
build a universal binary, so they need the x86_64 and aarch64 rustup targets and
`lipo`. They also leave the `{{.Version}}` placeholders in the plist.

## Update the app after code changes

Run `make install-app` again. It rebuilds, re-signs, and replaces the app.

## Update the fork from upstream

1. Run `git fetch origin`.
2. Run `git rebase origin/main`.
3. If a conflict stops the rebase, fix the conflict. Then run `git rebase --continue`.
4. Run `make install-app`. Then run the CLI install steps above.

## Tests

- Run `cargo test -p rioterm`. All tests must pass.
- Run `cargo run -p sugarloaf --example blaze_offscreen --features wgpu`. The command
  renders the trail to `/tmp/rio-blaze-offscreen.png` and prints pixel statistics.

## Code map

| File | Role |
|---|---|
| `sugarloaf/src/renderer/blaze.wgsl` | wgpu trail shader |
| `sugarloaf/src/renderer/blaze.metal` | Metal trail shader |
| `frontends/rioterm/src/renderer/trail_cursor.rs` | trail state and timing |
| `sugarloaf/src/sugarloaf.rs` | pass wiring and dispatch |

Keep the two shaders in sync. A change to one shader needs the same change in
the other shader.

## Windows

Rio uses the wgpu backend on Windows. The backend selects DX12. Build with
`cargo build --release --features wgpu`. The trail runs through the wgpu path.