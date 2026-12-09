"""Trial-only gripper drives, signed travel stops and MJWarp joint equalities."""
import os


def drives(kp, kd, effort, speed):
    return {f"gripper_{side}_control": dict(stiffness=kp, damping=kd, effort_limit=effort,
                                            velocity_limit_sim=speed, parallel_linkage={"enabled": False})
            for side in ("left", "right")}


PROFILES = {
    "a1_only": drives(400., 8., 25., 14.),
    "b_stops": drives(400., 8., 25., 14.),
    "coupled_a1": drives(400., 8., 25., 14.),
    "coupled_g0": drives(90., 1.5, 4., 10.),
    "coupled_150": drives(400., 8., 25., 14.),
    "coupled_300": drives(400., 8., 25., 14.),
    "coupled_600": drives(400., 8., 25., 14.),
    "coupled_pad": drives(400., 8., 25., 14.),
    "coupled_compliant_pad": drives(400., 8., 25., 14.),
    "coupled_pad_e025": drives(400., 8., .25, 14.),
    "coupled_pad_e08": drives(400., 8., .8, 14.),
    "coupled_substeps4": drives(400., 8., 25., 14.),
}


def author_mimic(follower, leader, coefficient, frequency=None):
    from pxr import Sdf
    follower.AddAppliedSchema("MjcEqualityJointAPI")
    follower.CreateRelationship("newton:mimicJoint").SetTargets([leader.GetPath()])
    follower.CreateAttribute("newton:mimicCoef1", Sdf.ValueTypeNames.Float).Set(coefficient)
    if frequency is not None:
        # Direct solref uses negative stiffness and damping. Critical damping is 2 * omega.
        ref = follower.CreateAttribute("mjc:solref", Sdf.ValueTypeNames.DoubleArray,
                                       variability=Sdf.VariabilityUniform)
        ref.Set([-frequency**2, -2 * frequency])


def apply_trial_layer(profile, robot, output, root):
    if profile != "b_stops" and not profile.startswith("coupled_"):
        return
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    output.mkdir(parents=True, exist_ok=True)
    layer = output / "gripper_test.usda"
    stage = Usd.Stage.CreateNew(str(layer))
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(root / robot["model_path"], output)]
    robot_root = stage.GetPrimAtPath(robot["root_path"])
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    joints = robot_root.GetChild("joints")
    frequency = int(profile.split("_")[-1]) if profile in ("coupled_150", "coupled_300", "coupled_600") else None
    for grip in robot["grippers"].values():
        for name, sign in grip["model_joints"].items():
            joint = UsdPhysics.RevoluteJoint(joints.GetChild(name))
            lo, hi = (-62, 0) if sign < 0 else (0, 62)
            joint.CreateLowerLimitAttr(lo)
            joint.CreateUpperLimitAttr(hi)
            if profile.startswith("coupled_") and name.endswith("11"):
                author_mimic(joint.GetPrim(), joints.GetChild(name[:-1]), -1., frequency)

    if profile in ("coupled_pad", "coupled_compliant_pad", "coupled_pad_e025", "coupled_pad_e08"):
        material = UsdShade.Material.Define(stage, robot_root.GetPath().AppendChild("TrialFingerPad"))
        prim = material.GetPrim()
        physics = UsdPhysics.MaterialAPI.Apply(prim)
        physics.CreateStaticFrictionAttr(1.2)
        physics.CreateDynamicFrictionAttr(1.0)
        physics.CreateRestitutionAttr(0.)
        if profile == "coupled_compliant_pad":
            prim.AddAppliedSchema("NewtonMaterialAPI")
            prim.CreateAttribute("newton:contactStiffness", Sdf.ValueTypeNames.Float).Set(5000.)
            prim.CreateAttribute("newton:contactDamping", Sdf.ValueTypeNames.Float).Set(12.)
        pads = Usd.CollectionAPI.Apply(robot_root, "trialPads")
        pads.CreateIncludesRel().SetTargets([
            robot_root.GetPath().AppendPath(f"astribot_gripper_{side}_Link_{finger}/NewtonCollision")
            for side in ("left", "right") for finger in ("L11", "R11")])
        # The published collider overlay supplies a direct material on each pad at spawn.
        UsdShade.MaterialBindingAPI.Apply(robot_root).Bind(
            pads, material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
    stage.GetRootLayer().Save()
    robot["model_path"] = os.path.relpath(layer.resolve(), root)
