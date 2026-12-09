# RJ45 Insertion Asset Engineering Specification (Canonical Contract)

All dimensions are in **real physical meters (1 Blender unit = 1.0 m)** unless explicitly annotated in mm.
Blender executable on this machine: `/tmp/blender-4.2.10-linux-x64/blender` (Blender 4.2.10 LTS).

## 1. Global Coordinate Convention (Right-Handed, +Z Up)

- `+Z`: Up
- `+Y`: Insertion direction (pushing the RJ45 plug INTO the chassis socket moves along `+Y`)
- `-Y`: Rear connector face normal of the ATX chassis (facing outward toward the robot/cable)
- `+X`: Right when standing in front of the rear connector face looking along `+Y` (`+X x +Y = +Z`)
- **RJ45 Port Orientation ("卡扣朝右" / Latch on Right)**:
  - Looking straight at the rear connector face (looking along `+Y`), the RJ45 8P8C port is rotated 90° clockwise from latch-up:
    - The 8-pin long axis (`11.68 mm` nominal) runs **vertically along `Z`**.
    - The main tongue thickness (`6.60 mm` nominal) runs **horizontally along `X`** (contacts on `-X` left wall).
    - The **stepped T-shaped latch keyway / locking clip** is on the **`+X` (RIGHT) side**!

## 2. Shared Mating Interface Contract (IEC 60603-7 / ANSI TIA-1096-A)

Define a local **Socket Mouth Frame `S`** whose origin `(0, 0, 0)` is at:
- `X = 0`: center of the main rectangular plug-tongue thickness (`6.60 mm` plug / `7.00 mm` socket cavity)
- `Y = 0`: front entry plane of the RJ45 socket metal/plastic mouth (cavity extends into `+Y` from `0` to `+15.5 mm`; front bezel chamfer at `Y = 0..+0.7 mm`)
- `Z = 0`: vertical center of the `11.68 mm` plug / `12.10 mm` socket cavity

### 2.1 Socket Internal Cavity (in Socket Mouth Frame `S`, mm)

| Feature | Axis | Range in `S` (mm) | Span (mm) | Notes |
|---|---|---|---|---|
| Main tongue cavity (8P8C body) | `Z` | `[-6.05, +6.05]` | `12.10` | `0.21 mm` clearance per side around `11.68 mm` plug |
| Main tongue cavity thickness | `X` | `[-3.50, +3.50]` | `7.00` | `0.20 mm` clearance per side around `6.60 mm` plug |
| Latch channel — lower neck (latch base) | `Z` | `[-3.25, +3.25]` | `6.50` | `X in [+3.50, +5.20]` (`1.70 mm` deep) |
| Latch channel — upper slot (release tab) | `Z` | `[-2.20, +2.20]` | `4.40` | `X in [+5.20, +6.80]` (`1.60 mm` deep, `Y in [0, +6.2]`) |
| Latch internal snap pocket (retaining ledge at `Y = +6.2 mm`) | `Z` | `[-3.25, +3.25]` | `6.50` | For `Y in [+6.2, +11.5]`, `X` expands to `[+3.50, +7.60]` |
| Internal cavity depth (backstop plane) | `Y` | `[0.0, +15.50]` | `15.50` | Solid back wall at `Y = +15.50 mm` |
| Front entry lead-in chamfer | `Y` | `[0.0, +0.70]` | `0.70` | 45° outward flare (`+0.70 mm` wider around mouth at `Y = 0`) |
| Outer socket housing envelope (SDF collider bbox) | `X,Y,Z` | `X: [-5.6, +9.4]`, `Y: [0.0, +18.0]`, `Z: [-8.2, +8.2]` | `15.0 × 18.0 × 16.4` | Tight `~18 mm` bbox for `0.15–0.20 mm` SDF voxel accuracy |

### 2.2 Plug Mating Geometry (in Plug Origin Frame `P`, mm)

Origin `P = (0, 0, 0)` is at the **plug front nose center** aligned so that when `P` is placed at `S + (0, +14.5 mm, 0)` with identity rotation, the plug is **fully seated** inside the socket (nose `1.0 mm` shy of the `+15.5 mm` backstop, or seated cleanly at `+15.0 mm`!).
Thus in Plug local frame `P`:
- Nose front face is at `Y = 0.0 mm`, and the plug body + boot extend toward **`-Y`**!

| Feature | Axis | Range in `P` (mm) | Span (mm) | Notes |
|---|---|---|---|---|
| Polycarbonate 8P8C front tongue (`Y in [-14.0, 0.0]`) | `Z` | `[-5.84, +5.84]` | `11.68` | Exact IEC 60603-7 nominal width |
| Polycarbonate 8P8C front tongue thickness | `X` | `[-3.30, +3.30]` | `6.60` | Exact IEC 60603-7 nominal height |
| Front nose chamfer (`Y in [-0.5, 0.0]`) | `X,Z` | `0.45 mm` bevel | — | Smooth SDF lead-in on all 4 nose edges |
| Rear polycarbonate body (`Y in [-21.5, -14.0]`) | `Z` | `[-5.84, +5.84]` | `11.68` | Slightly stepped shoulder (`X in [-3.30, +4.00]`) |
| Locking Latch clip (`rj45_plug_latch`, separate mesh/body) | `Z` | `[-2.25, +2.25]` (tapers to `±1.80` at rear) | `4.50 -> 3.60` | Hinged at `(X = +3.30, Y = -2.2, Z = 0.0)` with hinge axis `(0, 0, 1)`; extends rearward from `Y = -2.2` to `Y = -18.5`; locking shoulders at `Y = -7.8..-8.5` (`Z in [-2.95, +2.95]`, protruding to `X = +6.5` relaxed, deflects cleanly to `X <= +5.0` during insertion!) |
| Blue Snagless Strain-Relief Boot (`Y in [-39.5, -20.5]`) | `X,Z` | Collar `12.2 (Z) × 8.2 (X)` + `+X` snagless hood over latch tip (`Y in [-23.0, -17.5]`, `X` up to `+7.5`) + ribbed taper tail down to `Ø 5.8 mm` at `Y = -39.5` | `19.0` long | Royal blue PVC matching `cable.png` |
| Short Blue Cat6 Cable (`Y in [-189.5, -39.5]`) | `Y` | `L = 150.0 mm`, `Ø = 5.5 mm` (`r = 2.75 mm`) | `8` segments × `18.75 mm` | Scheme A: rigid capsule chain with spherical/D6 joints |
| Tail Boot + Clear-Sleeved Rear Plug (`Y in [-232.0, -189.5]`) | `Y` | Rear blue ribbed boot (`19 mm`) + transparent plug wrapped in clear corrugated protective sleeve (`23.5 mm`, `14.0 × 10.5 mm` rounded-rect) | `42.5` long | Matches left side of `cable.png` |

## 3. ATX Chassis Real-World Metric Calibration

Base reference: `/home/zihengkang/Desktop/solution/scene.py` (do NOT edit the Desktop file; build clean new script in `scripts/rj45_modeling/build_chassis.py`).
- Real metric ATX compact 4-slot tower dimensions:
  - Width `W = 0.190 m` (`190 mm`, along `X`)
  - Depth `D = 0.440 m` (`440 mm`, along `Y`)
  - Height `H = 0.380 m` (`380 mm`, along `Z`, chassis box body; plus rubber feet below so **lowest vertex of rubber feet rests exactly at `Z = 0.000 m`**!)
- Preserve all visual details of `scene.py` (charcoal powder coat, galvanized steel rear panel, PSU honeycomb & round vents, IEC inlet, rear fan + blades, warning triangle, motherboard IO shield with PS/2, Serial, VGA, 4× USB, Audio jacks, 4 expansion slots, retention bar, paint wear, procedural patina textures).
- **Critical IO Shield & RJ45 Port Upgrade**:
  - Replace the solid `IO shield silver face` and `IO shield recessed gasket` around the Ethernet port with a clean 4-panel manifold frame that leaves an **unobstructed true through-hole** for the RJ45 jack!
  - Replace the decorative lines 421–427 with the **true-size IEC 60603-7 right-latch RJ45 female socket** defined in Section 2.1, positioned at the Ethernet port's location on the IO shield (around `px ≈ 405, pz ≈ 841.5`), with `Y = 0` of Socket Mouth Frame `S` flush with the outer metal shield mouth facing `-Y` and extending `+18 mm` into the chassis!
- **Mandatory Collision Split**:
  1. `atx_chassis_visual.glb`: Full visual model (all details + visual gold pins inside RJ45 socket).
  2. `atx_chassis_body_collider.glb`: Simplified watertight box-based chassis collider (no vents/scratches/wear; clean rectangular cutout around the RJ45 socket outer box so it NEVER overlaps or blocks the RJ45 socket cavity!).
  3. `atx_chassis_rj45_socket_collider.glb`: Isolated watertight closed manifold mesh of ONLY the RJ45 female socket housing (with exact Section 2.1 cavity, right-side latch channel, 0.7 mm entry chamfer, internal latch pocket, and backstop; ZERO open edges, ZERO non-manifold edges, ZERO degenerate triangles, ZERO self-intersections!).

## 4. Mandatory Quality Gates (Checked Automatically in Scripts)

Every exported collider mesh MUST pass:
1. Closed manifold topology (`boundary_edges == 0`, `non_manifold_edges == 0`, `wire_edges == 0`)
2. Consistent outward normals (`volume > 0`, signed volume positive)
3. Zero degenerate triangles (`min_area > 1e-12 m^2`), all finite coordinates
4. Exact GLB export convention verified (note Blender glTF exporter converts Blender `+Z up` to glTF `+Y up` by default — document clearly and verify in `trimesh` / USD import!)
5. High-resolution audit renders saved to `outputs/rj45_modeling_audit/` for visual review.
