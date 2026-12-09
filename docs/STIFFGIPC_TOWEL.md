# Dry towel contact and strain study

The dry navy towel asset has 0.50 m² of material, 320 g/m² areal density and
2 mm thickness. Its mass is 160 g. The dedicated StiffGIPC profile in
[the asset](../config/assets/navy_towel.json) controls the wheel's membrane and
bending moduli, strain parameter, barrier, time step, contact coefficients,
stopping tolerances (`newton_tol`, `newton_velocity_tol`, `pcg_tol`,
`energy_rel_tol`), semi-implicit early-exit settings (`semi_implicit_enabled`,
`semi_implicit_min_iter`, `semi_implicit_beta_tol`), unanchored friction
(`friction_anchor`) and friction smoothing velocity (`absolute_epsv`). Runtime
initialization also defaults `STIFF_MAS_FUSE=1` and `STIFF_PCG_CHECK_K=16`
unless explicitly overridden in the environment, and excludes jaw–tabletop
rigid pairs while keeping the full 496-vertex jaw collision meshes intact. The
three friction values describe contact pairs. The native per-body coefficient of
the opposing surface is the squared pair coefficient divided by the cloth self
coefficient.

## Reproduce the GPU study

Use the StiffGIPC/Isaac Python environment and native library setup in the
[README](../README.md#stiffgipc-and-newton-vbd-on-the-dry-navy-towel).
Prepare the navy towel inputs and recorded trajectory there first. A compressed
[boundary recording](../scripts/white_cloth_shake/stiffgipc_boundary.npz)
contains the original rest topology, initial shell state, measured finger poses
and endpoint driver transforms for 1,191 commands. Its mesh and trajectory
digests are checked before simulation. Replays use fresh native engines.
The registered study uses one 10 ms native step per recorded endpoint.
For a different trajectory, supply a matching recording with `--boundary`.

From the repository root, the following runs the ten draws of the nominal
asset contact group. Set `inputs` to the directory containing `trajectory.npz`,
`mesh.npz` and `asset.json`. Use a fresh output directory for each campaign.

```bash
inputs=outputs/navy_towel_stiffgipc
out=outputs/navy_towel_candidate_check
python -m scripts.white_cloth_shake.stiffgipc_study --out "$out" --group p0.6_c0.3_t0.3
CUDA_VISIBLE_DEVICES=0 python -m scripts.white_cloth_shake.stiffgipc_study --inputs "$inputs" --out "$out" --worker
python -m scripts.white_cloth_shake.stiffgipc_regression "$out" --group p0.6_c0.3_t0.3
ASTRIBOT_STIFFGIPC_RESULTS="$out" python -m pytest -o addopts= -q tests/integration/test_stiffgipc_towel.py -k candidate_campaign
```

The integration test automatically uses `outputs/navy_towel_robustness` when its
manifest is present. `ASTRIBOT_STIFFGIPC_RESULTS` selects another directory.
A stored profile or mass that differs from the current asset fails the check.

Omit `--group` when creating a manifest to schedule all 18 groups. Workers on
separate GPUs can claim trials in the same directory. Each trial writes its
inputs, completion status, iteration counts, geometric measurements and signed
table-edge margins. Nominal draw 00 also saves vertices every 100 ms.
Each group uses two nominal replays and eight matched 5 mm grasp offsets,
128 or 192 g dry masses and PCG tolerances of 1e-5 or 1e-4.
Some factors are coupled within these eight stress draws. Comparisons between
materials can be paired by draw ID.

## Interpret the regression

Shaking requires pickup, continuous material-patch retention, at least 10 mm
whole-cloth clearance, and final release. The quality gate adds median sharp
interior edges below 2% (dihedral angle over 45°), and 10–50 Hz RMS of the
four-corner mean height below 0.1 mm. The meshes are sampled at 20 Hz for edge
and strain statistics and corner heights at 100 Hz. The strain-30 gate also
requires a median area-weighted 99th-percentile principal extension of 3–5%
and principal stretch below 1.2 across every triangle at every native step. Any step reaching the
Newton cap fails its group. The required joint pass fraction is at least 95%.

A failed pickup or a witnessed violation of an all-frame shaking requirement
counts against the full planned denominator. One nominal run per group always
continues to the end. Missing or errored runs prevent acceptance. The 3 Hz,
drag and fold variants replay constructed jaw motion. Drag uses gripped-patch
and cloth displacement plus tabletop proximity. The fold test uses opposing
material-point distances and the overhead convex-hull area after release.
The latter two are task-specific screening criteria. For independent identically
distributed random trials, ten passes give a one-sided 95% lower bound of
74.1%. The current matched perturbations form a deterministic stress design.

For a physical calibration, record dry mass and dimensions, cantilever overhang
in both weave directions and slip angles for the three actual contact pairs.
Measure both sides and repeat each orientation. At incipient sliding the
Coulomb estimate is tan(tilt angle). Fit bending against a simulated strip
of the same dimensions, mesh and thickness. Keep phase and final silhouette
as additional end-to-end comparisons. [ASTM D1388](https://store.astm.org/standards/d1388)
and [Li et al., Fig. 8](https://www.cs.columbia.edu/~yli/papers/YLI_IROS2015_Final.pdf).

## Measured results for the supplied trajectory

All 180 trials completed 11.91 s (214,380 native steps). Each of the 12 friction
combinations retained and released the towel in all ten 1.5 Hz replays. All 120
met the edge and vibration limits. Thirty replays reached the 1,000-iteration
cap at least once. Across the full campaign, 45 of 46 capped steps occurred
during jaw opening and one during closing.

| Effective pad / cloth / table friction | Strain rate | Task | Task, appearance and zero caps | Meets both strain targets |
| --- | ---: | ---: | ---: | ---: |
| 0.6 / 0.3 / 0.3 (original baseline) | 10 | 10/10 | 8/10 | 0/10 at the sampled shake frames |
| 0.6 / 0.3 / 0.3 (deployed `m8_jaw496`) | 10 | 10/10 | 9/10 | 0/10 at the sampled shake frames |
| 0.3 / 0.3 / 0.3 (original baseline) | 10 | 10/10 | 10/10 | 0/10 at the sampled shake frames |
| 0.6 / 0.3 / 0.3 (original baseline) | 30 | 10/10 | 10/10 | 1/10 across native steps |

With the deployed `m8_jaw496` profile, full 10-draw `p0.6_c0.3_t0.3` replay
wall time on an RTX 4090 dropped from 480–662 s (mean 585.0 s) to 80.6–126.6 s
(mean 94.1 s, 6.22× faster), with 10/10 task pass, 0.019–0.435 mm shake slip,
0.66–1.26% sharp edges, 0.025–0.044 mm corner HF RMS, and 1.66–4.07° phase lag.
All six draws at the asset's `pcg_tol=1e-5` (including both 192 g `+5 mm` draws
04 and 08) finished with zero Newton cap hits; only draw 05 (`192 g`, `-5 mm`,
looser `pcg_tol=1e-4`) hit the 1,000-iteration cap once (step 387). In the
integrated Isaac Lab `stiffgipc shake` benchmark (1,191 steps, `metrics_interval=1`,
`--capture`, RTX 4090), combining `m8_jaw496` with per-entry CUDA graph capture
on the 4-substep MJWarp robot entry reduced `control_loop_wall_s` from 553.1 s
to 99.5 s (5.56× faster), native solve time from 502.6 s to 90.7 s, and
non-native overhead from 50.5 s to 8.8 s, while matching the reference robot
fingertip trajectory to `0.000 mm` max error.

For the earlier unaccelerated baseline, at 192 g the asset reached the cap twice, on separate +5 mm draws
at 8.84 s and 8.85 s during release. Its shake-phase lag was 2.34–3.73° versus
17.63° for the archived VBD trajectory. Its full replay wall time ranged from
480 to 662 s on the RTX 4090 workers. The 3 Hz variant retained the towel
10/10 but exceeded the vibration limit 10/10 (0.290–1.520 mm). Dragging passed
10/10. Folding passed 0/10, with a median mirrored-point mismatch of 110–147 mm
across replays. The current asset remains a comparison baseline.

The local [full report](../outputs/navy_towel_robustness/report.html),
[trial CSV](../outputs/navy_towel_robustness/trials.csv) and
[counter audit](../outputs/navy_towel_robustness/audit.json) contain the
per-trial data, thresholds, sources and geometry diagnostics.
