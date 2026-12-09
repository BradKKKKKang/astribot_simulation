You are the Blender 4.2.10 Python modeling engineer assigned **Work Order 1: True-Scale ATX Chassis + Precision Right-Latch RJ45 Port**.

Read `scripts/rj45_modeling/SPEC.md` and `/home/zihengkang/Desktop/solution/scene.py` (read-only reference) carefully BEFORE writing code.

### Your Exact Responsibilities & Deliverables
Write a clean, self-contained Blender Python build script at:
- `scripts/rj45_modeling/build_chassis.py`

When executed with:
`/tmp/blender-4.2.10-linux-x64/blender -b --python scripts/rj45_modeling/build_chassis.py`
it MUST build, validate, export, and render ALL of the following:

1. **True-Scale ATX Compact Tower (`W=0.190 m, D=0.440 m, H=0.380 m`, rubber feet bottom resting at `Z = 0.000 m`)**:
   - Port all visual details from `/home/zihengkang/Desktop/solution/scene.py` (outer charcoal panels, rubber feet, PSU honeycomb & round vents, IEC inlet, galvanized rear sheet, rear fan + blades, warning triangle, motherboard IO shield with PS/2, Serial, VGA, 4x USB, 3x audio jacks, 4 expansion slots, retention bar, paint wear, packed procedural patina textures).
   - Scale all dimensions, bevel widths, sheet thicknesses, wear offsets, and radii cleanly to real physical meters (`scale_z = 0.380`, `scale_x = 0.190 / 0.56`, `scale_y = 0.440 / 1.17`, or uniform/calibrated panel thicknesses so zero degenerate triangles and zero bevel collapses occur). Shift everything in `+Z` so the lowest vertex of the rubber feet sits cleanly at `Z = 0.000 m`.
   - **DO NOT** modify `/home/zihengkang/Desktop/solution/scene.py` or any file outside your assigned deliverables!

2. **Cut Open IO Shield & Build Precision True-Size Right-Latch RJ45 Female Jack**:
   - At the Ethernet port location on the IO shield (centered around `px = 405.0, pz = 841.5` in the original pixel layout — adjust slightly by <= 2 mm if needed so it never clips neighboring USB or Audio jacks!), **replace** the solid `IO shield silver face` and `IO shield recessed gasket` with clean non-overlapping tiled panels that leave a **true unobstructed through-aperture** matching the RJ45 port mouth.
   - **Delete** the decorative shallow Ethernet meshes from `/home/zihengkang/Desktop/solution/scene.py` lines 421–427.
   - Build a **precision IEC 60603-7 / ANSI TIA-1096-A right-latch RJ45 female socket** strictly obeying `scripts/rj45_modeling/SPEC.md` Section 1 & Section 2.1:
     - Insertion direction: `+Y` (front mouth plane faces `-Y`, cavity extends `+15.50 mm` inward toward `+Y`, housing outer back at `+18.00 mm`).
     - **Latch notch on `+X` (RIGHT) side** when looking at the rear connector face along `+Y`!
     - Main rectangular tongue cavity: `Z in [-6.05, +6.05] mm` (`12.10 mm` tall), `X in [-3.50, +3.50] mm` (`7.00 mm` wide).
     - Right-side (`+X`) stepped T-shaped latch keyway:
       - Lower neck: `Z in [-3.25, +3.25] mm`, `X in [+3.50, +5.20] mm`
       - Upper release-tab slot (for `Y in [0.0, +6.2] mm`): `Z in [-2.20, +2.20] mm`, `X in [+5.20, +6.80] mm`
       - Internal snap pocket (for `Y in [+6.2, +11.5] mm`, behind the retaining ledge at `Y = +6.2 mm`): `Z in [-3.25, +3.25] mm`, `X in [+3.50, +7.60] mm`
     - Front entry 45° lead-in chamfer (`0.70 mm` flare at `Y = 0..+0.70 mm`) on all cavity mouth walls so SDF gradients guide insertion smoothly!
     - Solid backstop wall at `Y = +15.50 mm`.
     - **Important**: Construct the socket housing via exact vertex-shared bmesh extrusion / slice-stitching (NO messy boolean cuts!) so the resulting `RJ45SocketCollider` mesh is a **single watertight, closed, 2-manifold solid** with zero boundary edges, zero non-manifold edges, zero wire edges, zero degenerate triangles, consistent outward normals (`signed volume > 0`), and ZERO self-intersections!
     - Add visual-only metallic EMI shield bezel, dark interior polymer material, and 8 angled gold spring contact pins on the `-X` (LEFT) inner cavity wall inside the visual scene (kept completely separate from the collider mesh).

3. **Exported GLB Assets & Metadata** (under `config/assets/meshes/rj45_insertion/`):
   - `atx_chassis_visual.glb`: Full visual ATX chassis with embedded right-latch RJ45 socket & gold contacts (standard glTF 2.0 `export_yup=True`, packed procedural textures preserved).
   - `atx_chassis_body_collider.glb`: Clean watertight box/panel simplified chassis body collider (NO perforations, NO scratches/wear, NO decorative connectors) with a **clean through-cutout** around the RJ45 socket outer bounding box so it NEVER overlaps or blocks the RJ45 socket!
   - `atx_chassis_rj45_socket_collider.glb`: ONLY the isolated ~`15.0 × 18.0 × 16.4 mm` watertight RJ45 female socket collider positioned in the exact same chassis coordinate frame (ready for `NewtonSDFCollisionAPI` at `0.2 mm` voxel resolution!).
   - `atx_chassis_metadata.json`: JSON report containing:
     - `chassis_bbox_min_m`, `chassis_bbox_max_m`, `chassis_size_m` (in Blender `+Z up` meters)
     - `socket_mouth_center_m`: exact `[x, y, z]` of Socket Mouth Frame `S` origin `(0,0,0)` in chassis `+Z up` meters
     - `socket_axes`: `{"insertion": [0, 1, 0], "latch": [1, 0, 0], "pin_width": [0, 0, 1]}`
     - `socket_cavity_mm`: all verified inner cavity coordinates & spans
     - `socket_collider_bbox_min_m`, `socket_collider_bbox_max_m`, `socket_collider_size_mm`
     - `validation`: automated bmesh topology audit results (`boundary_edges`, `non_manifold_edges`, `wire_edges`, `degenerate_tris`, `triangle_count`, `signed_volume_m3`, `all_passed`) for EVERY collider mesh!

4. **High-Resolution Audit Renders** (under `outputs/rj45_modeling_audit/chassis/`, using Cycles CPU or EEVEE, at least `1024x1024` or `1024x768`, well-lit with clean studio lighting so every detail is clearly visible):
   - `01_chassis_iso_rear.png`: 3/4 rear isometric view of full ATX chassis
   - `02_chassis_rear_ortho.png`: Straight-on rear connector face view (showing whole IO shield, PSU, fan, 4 slots)
   - `03_rj45_port_macro_front.png`: Macro close-up directly facing the RJ45 port (clearly showing the **right-side `+X` T-shaped latch notch**, left-side 8 gold pins, and metal bezel on the IO shield!)
   - `04_rj45_port_macro_oblique.png`: Macro 3/4 oblique close-up looking into the dark cavity, showing the 0.7 mm entry chamfer and deep unobstructed socket throat
   - `05_rj45_socket_collider_section_xy.png`: Horizontal cross-section render (cut at `Z = socket_mouth_z`) of the isolated `RJ45SocketCollider` showing the left wall, right-side latch lip at `Y=+6.2 mm`, internal snap pocket (`Y=+6.2..+11.5 mm`), chamfer, and backstop at `Y=+15.5 mm`!

### Verification Before Finishing
- You MUST actually run `/tmp/blender-4.2.10-linux-x64/blender -b --python scripts/rj45_modeling/build_chassis.py` and verify exit code 0, all topology gates PASS, all GLBs non-empty, and all 5 PNG renders generated cleanly.
- Visually/programmatically check that `atx_chassis_body_collider.glb` has NO geometry inside the RJ45 socket cavity corridor (`Y` from `-inf` to `socket_mouth_y + 0.018` within the socket mouth X/Z footprint).
- Do NOT modify any git-tracked repo files outside `scripts/rj45_modeling/`, `config/assets/meshes/rj45_insertion/`, and `outputs/rj45_modeling_audit/chassis/`.
- Report a concise summary of exact dimensions, validation metrics, and file paths when done.
