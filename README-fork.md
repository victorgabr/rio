# Fork notes: the cursor blaze trail

This fork of rio adds a cursor trail that reproduces the ghostty shader WIP.glsl.
The trail is amber. It tapers toward the position of the previous cursor.
A red accent band shows on the trail edge. The effect runs on the wgpu and Metal
backends. Other backends keep the native trail.

## Config

The config file is `~/.config/rio/config.toml`. On Windows, the config file is in
`%USERPROFILE%\AppData\Local\rio`. These keys control the trail:

| Key | Effect |
|---|---|
| `trail-cursor` | `true` shows the trail |
| `trail-cursor-color` | hex color of the amber trail |
| `trail-cursor-decay` | the first value sets the duration in ms |
| `trail-cursor-opacity` | opacity from 0.0 to 1.0 |
| `trail-cursor-start-threshold` | `0` shows the trail on every cursor move |

Set the first decay value to `100` for the same duration as ghostty.

## Build the CLI binary

1. Install Rust from rustup.rs.
2. Run `cargo build --release` in the repository root. The binary is at `target/release/rio`.

## Install the CLI binary as the main terminal

1. Run `cargo install --path frontends/rioterm --locked`.
2. Make sure that `~/.cargo/bin` comes before `/opt/homebrew/bin` in PATH.
3. If `which rio` shows `/opt/homebrew/bin/rio`, run `brew unlink rio`.

The CLI install and the app install are separate. Update both after each change.

## Install the Mac app

The app adds Spotlight launch and the Rio icon.

CAUTION: Step 7 removes the folder `/Applications/Rio.app`. The command does not
ask for confirmation.

1. Run `cargo build --release`.
2. Create the output folder: `mkdir -p target/release/osx`
3. Copy the bundle template: `cp -fRp misc/osx/Rio.app target/release/osx/`
4. Copy the binary into the bundle: `cp -fp target/release/rio target/release/osx/Rio.app/Contents/MacOS/rio`
5. Set the version fields in the plist (use the current version): `sed -i '' 's/{{\.Version}}/0.6.0/g; s/{{\.Now\.Format "20060102150405"}}/20261214140000/' target/release/osx/Rio.app/Contents/Info.plist`
6. Sign the bundle: `codesign --force --deep --sign - target/release/osx/Rio.app`
7. Remove the old app: `rm -rf /Applications/Rio.app`
8. Install the app: `cp -Rp target/release/osx/Rio.app /Applications/`

Type `rio` in Spotlight. Then press Return. The app opens a rio window.

## Update the app after code changes

1. Run `cargo build --release`.
2. Copy the new binary: `cp -fp target/release/rio /Applications/Rio.app/Contents/MacOS/rio`
3. Sign the app again: `codesign --force --deep --sign - /Applications/Rio.app`

## Update the fork from upstream

1. Run `git fetch origin`.
2. Run `git rebase origin/main`.
3. If a conflict stops the rebase, fix the conflict. Then run `git rebase --continue`.
4. Rebuild the CLI binary and the app with the steps above.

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