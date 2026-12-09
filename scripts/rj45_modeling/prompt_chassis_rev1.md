You are the Blender 4.2.10 modeling engineer receiving **Revision Order 1A (Manager Physics Audit Reject & Fix)** for `scripts/rj45_modeling/build_chassis.py`.

### Audit Finding (Confirmed by Live Newton 1.6.1 GPU Insertion Simulation & Ray Probe)
During live Newton 1.6.1 + MJWarp SDF insertion testing, `PlugBody/Collider` collided with `ATXBodyCollider` **8.97 mm IN FRONT OF** the RJ45 socket mouth (`y_rel_mouth = -8.97 mm`, i.e., `Y = -0.22000 m`), because:
- `socket_mouth_center_m[1]` is `-0.21103 m` (the motherboard IO shield is recessed behind the outer case frame).
- However, `ATXBodyCollider` was built as a flat solid box extending all the way forward to `Y = -0.22000 m` across the rear face, with only a narrow `15.6 × 17.0 mm` cutout tunnel — creating an **8.97 mm phantom protruding wall** in front of the recessed IO shield where the visual chassis is actually empty air!
- When the RJ45 plug's rear collar, blue snagless boot/hood, or a slightly misaligned plug approaches the socket mouth, it slams into this phantom wall at `Y = -0.220 m`!

### Required Fix (Minimal, Targeted Revision)
Update `scripts/rj45_modeling/build_chassis.py` so that:
1. **Fix `ATXBodyCollider` rear IO recess & approach corridor**:
   - In `ATXBodyCollider`, keep the outer chassis shell dimensions accurate, **EXCEPT** recess the rear connector wall / IO shield bay face back to `Y = socket_mouth_y` (`-0.21103 m`) across the entire IO shield / rear panel bay (or recess the full rear bay inside the thin outer charcoal border frame back to `Y = socket_mouth_y`), so **ZERO triangles of `ATXBodyCollider` protrude into `Y < socket_mouth_y`** anywhere within at least `±25 mm` in X and Z around `socket_mouth_center_m`!
   - Keep the clean through-cutout in `ATXBodyCollider` around the `RJ45SocketCollider` bounding box (`>= 0.50 mm` clearance per side in X and Z, covering `Y` through the full socket depth `socket_mouth_y + 0.0185 m`!).
   - Keep `ATXBodyCollider` a single watertight closed 2-manifold solid (`boundary_edges == 0`, `non_manifold_edges == 0`, `wire_edges == 0`, `degenerate_tris == 0`, `self_intersections == 0`, positive signed volume).
2. **Add an automated ray-probe gate inside `build_chassis.py`**:
   - Cast a dense grid of `+Y` rays from `Y = -0.30 m`:
     - Across the **approach corridor** (`|x - mouth.x| <= 22 mm`, `|z - mouth.z| <= 22 mm`): assert **ZERO hits** with `y < socket_mouth_y - 0.0001 m`!
     - Across the **socket footprint** (`x in [mouth.x - 5.9 mm, mouth.x + 9.7 mm]`, `z in [mouth.z - 8.5 mm, mouth.z + 8.5 mm]`): assert **ZERO hits** with `y < socket_mouth_y + 18.2 mm`!
   - Record `"approach_corridor_hits_before_mouth": 0` and `"socket_footprint_hits": 0` in `atx_chassis_metadata.json` under `validation.ATXBodyCollider`.
3. **Do NOT alter `RJ45SocketCollider` cavity dimensions or `atx_chassis_visual.glb` look** (they already passed visual & dry-fit audit!).
4. Re-run `/tmp/blender-4.2.10-linux-x64/blender -b --python scripts/rj45_modeling/build_chassis.py` to regenerate `atx_chassis_body_collider.glb` and `atx_chassis_metadata.json` (and verify exit code 0 + all gates pass). Note: you may skip re-rendering unchanged visual PNGs only if you add an option, OR simply run the full script so everything is guaranteed fresh and consistent.

Report exact ray-probe verification results and updated `ATXBodyCollider` metrics when finished.
