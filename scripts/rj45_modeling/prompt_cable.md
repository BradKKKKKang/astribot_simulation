You are the Blender 4.2.10 Python modeling engineer assigned **Work Order 2: Blue Short RJ45 Patch Cable (Matching `/home/zihengkang/Desktop/cable.png`, Scheme-A Articulated Ready)**.

Read `scripts/rj45_modeling/SPEC.md` and inspect the attached reference image (`/home/zihengkang/Desktop/cable.png`) carefully BEFORE writing code.

### Your Exact Responsibilities & Deliverables
Write a clean, self-contained Blender Python build script at:
- `scripts/rj45_modeling/build_cable.py`

When executed with:
`/tmp/blender-4.2.10-linux-x64/blender -b --python scripts/rj45_modeling/build_cable.py`
it MUST build, validate, export, and render ALL of the following:

1. **Exact Mating Coordinate Convention (Plug Origin Frame `P`, Blender `+Z up`, meters)**:
   - Strictly obey `scripts/rj45_modeling/SPEC.md` Section 1 & Section 2.2 so that placing Plug Frame `P` at Socket Mouth Frame `S + (0, +14.5 mm, 0)` with identity rotation seats the plug cleanly inside the chassis RJ45 socket with **latch on `+X` (RIGHT)**!
   - Plug front nose face is at `Y = 0.000 m`, pointing along `+Y`; the plug housing, blue snagless boot, short blue cable, and tail plug extend toward `-Y`.
   - 8P8C width axis (`11.68 mm`) runs along `Z` (`[-5.84, +5.84] mm`).
   - 8P8C tongue thickness (`6.60 mm`) runs along `X` (`[-3.30, +3.30] mm`), with 8 gold contacts on the `-X` (LEFT) face and the **locking latch + snagless boot hood on the `+X` (RIGHT) side**!

2. **High-Fidelity Parts Matching `/home/zihengkang/Desktop/cable.png`**:
   - **Part A — Insertion RJ45 Plug Body + Blue Snagless Boot (`rj45_plug_body`)**:
     - Front 8P8C crystal polycarbonate tongue (`Y in [-14.0, 0.0] mm`, `Z in [-5.84, +5.84] mm`, `X in [-3.30, +3.30] mm`) with `0.45 mm` front nose chamfer on all 4 edges (`Y in [-0.45, 0.0] mm`).
     - Visual details: clear translucent polycarbonate material (IOR 1.58, subtle transmission/roughness so it renders crystal-clear like `/home/zihengkang/Desktop/cable.png`), 8 recessed gold-plated contact pins (`1.02 mm` pitch) on the `-X` side, internal colored twisted-pair wire glimpse inside the clear housing, and rear polycarbonate collar (`Y in [-21.5, -14.0] mm`, `Z in [-5.84, +5.84] mm`, `X in [-3.30, +4.00] mm`).
     - **Blue Snagless Strain-Relief Boot** (`Y in [-39.5, -20.5] mm`, rich royal blue PVC matching `/home/zihengkang/Desktop/cable.png`, e.g. sRGB ~`(0.04, 0.24, 0.65)`):
       - Molded rectangular collar wrapping the rear of the plug (`Z ~ 12.2 mm`, `X ~ 8.2 mm`).
       - Signature curved **snagless protective hood/arch** extending forward on the `+X` side (`Y in [-23.0, -16.5] mm`, arching out to `X ≈ +7.4 mm`) shielding the rear tip of the locking clip (just like the right end of `/home/zihengkang/Desktop/cable.png`!).
       - Tapered **ribbed flex strain relief** (`Y in [-39.5, -26.5] mm`) with 3–4 crisp transverse flex ribs/slots tapering down to `Ø 5.8 mm` where the blue cable exits!
     - Export BOTH:
       - `rj45_plug_body_visual.glb`: high-detail multi-material visual mesh (clear polycarbonate + gold pins + blue snagless boot).
       - `rj45_plug_body_collider.glb`: single watertight, closed, 2-manifold solid collider mesh matching the exact mating tongue (`11.68 × 6.60 mm` with `0.45 mm` nose chamfer) + boot outer envelope (ZERO self-intersections, ZERO open/non-manifold edges, ZERO degenerate triangles, positive signed volume, ~400–2500 triangles ideal for Newton SDF!).
   - **Part B — Separate Locking Latch Clip (`rj45_plug_latch`)**:
     - Transparent polycarbonate clip on the `+X` side, hinged at pivot `(X = +3.30 mm, Y = -2.20 mm, Z = 0.00 mm)` with hinge axis `(0, 0, 1)`.
     - Extends rearward from `Y = -2.20 mm` to `Y = -18.50 mm` (tip nestled neatly under the blue snagless boot hood!).
     - Width along `Z`: `4.50 mm` (`±2.25 mm`) near nose, stepped locking shoulders at `Y = -7.8..-8.6 mm` (`Z in [-2.95, +2.95] mm`, outer X peaking at `+6.40 mm` in relaxed pose), tapering to `3.60 mm` (`±1.80 mm`) release tab at rear.
     - Verify geometrically that rotating the latch inward by `~-10°` to `-14°` around hinge `(X=+3.30, Y=-2.20, Z=0)` brings its entire profile inside `X <= +5.00 mm` so it slides cleanly through the socket's front throat (`X <= +5.20 mm` lower / `+6.80 mm` upper) without clipping the plug body (`X = +3.30 mm`)!
     - Export BOTH `rj45_plug_latch_visual.glb` and watertight manifold `rj45_plug_latch_collider.glb` (authored in **plug origin frame `P`** AND record exact hinge pivot coordinates in metadata!).
   - **Part C — Short Blue Cat6 Cable Segments (Scheme A, `L = 150.0 mm`, `Ø = 5.5 mm`, `r = 2.75 mm`, 8 segments × `18.75 mm`)**:
     - Export `rj45_cable_segment_visual.glb`: a single canonical blue Cat6 cable segment centered at origin `(0, 0, 0)`, aligned along `Y` (`length = 18.75 mm`, `radius = 2.75 mm`, slight spherical end caps so articulated joints show zero visual gaps when bent!).
   - **Part D — Tail Blue Boot + Clear Corrugated-Sleeved Rear Plug (`rj45_tail_plug`)**:
     - Matches the **left side of `/home/zihengkang/Desktop/cable.png`**: blue ribbed strain-relief boot (`19.0 mm`, tapering from `Ø 5.8 mm` at cable join `Y = 0` to rear plug collar) + transparent RJ45 plug wrapped inside a **translucent corrugated/ribbed clear plastic protective sleeve cap** (`~23.5 mm` long, `~14.0 × 10.5 mm` rounded-rect outer profile with visible fine transverse ribs, matching the photo!).
     - Author in its own **Tail Origin Frame `T`** where `Y = 0` is the cable attachment point (facing `+Y` toward the cable) and the boot + sleeved plug extend toward `-Y` (`Y in [-42.5, 0.0] mm`).
     - Export BOTH `rj45_tail_plug_visual.glb` and watertight manifold `rj45_tail_plug_collider.glb`!
   - **Part E — Full Assembled Showcase GLB (`rj45_short_cable_full_visual.glb`)**:
     - Complete visual assembly of insertion plug + latch + boot + gently curved/straight 150 mm blue Cat6 cable + tail boot & clear ribbed sleeve cap (for easy inspection & reference rendering matching `/home/zihengkang/Desktop/cable.png`).

3. **Metadata Report** (`config/assets/meshes/rj45_insertion/rj45_cable_metadata.json`):
   - Exact plug tongue dimensions (`width_z_mm`, `thickness_x_mm`, `tongue_length_y_mm`, `nose_chamfer_mm`), latch hinge pivot `m` & axis & inward deflection clearance check, cable segment parameters (`num_segments=8`, `segment_length_m=0.01875`, `radius_m=0.00275`, `cable_start_y_m=-0.0395`), tail origin offset (`tail_attach_y_m=-0.1895`), recommended Scheme-A masses/inertias & joint stiffness/damping, and automated bmesh watertight/manifold audit results for EVERY collider GLB!

4. **High-Resolution Audit Renders** (under `outputs/rj45_modeling_audit/cable/`, >= `1024x768`, clean light-gray studio tabletop matching `/home/zihengkang/Desktop/cable.png` lighting so direct visual comparison is effortless):
   - `01_cable_full_reference_angle.png`: Full blue short cable rendered from a camera angle & lighting matching `/home/zihengkang/Desktop/cable.png`!
   - `02_plug_macro_iso.png`: Macro 3/4 view of the insertion RJ45 plug + transparent latch + gold pins + blue snagless ribbed boot & hood
   - `03_plug_macro_side_latch.png`: Macro side profile showing the latch angle, hinge point, blue hood clearance, and ribbed strain relief
   - `04_plug_macro_front_pins.png`: Macro front view looking at the nose (`+Y` face), gold contacts on `-X`, latch on `+X`
   - `05_tail_cap_macro.png`: Macro view of the tail blue boot + transparent ribbed protective sleeve cap

### Verification Before Finishing
- You MUST actually run `/tmp/blender-4.2.10-linux-x64/blender -b --python scripts/rj45_modeling/build_cable.py` and verify exit code 0, all topology gates PASS on every collider mesh, all GLBs non-empty, and all 5 PNG renders generated cleanly.
- Do NOT modify any git-tracked repo files outside `scripts/rj45_modeling/`, `config/assets/meshes/rj45_insertion/`, and `outputs/rj45_modeling_audit/cable/`.
- Report a concise summary of exact dimensions, latch deflection clearance check, validation metrics, and file paths when done.
