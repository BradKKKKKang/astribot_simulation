"""Trial-only gripper drives, signed travel stops and PhysX orientation coupling."""
import os
from pathlib import Path


def drives(kp, kd, effort, speed):
    return {f"gripper_{side}_control": dict(stiffness=kp, damping=kd, effort_limit=effort,
                                            velocity_limit_sim=speed) for side in ("left", "right")}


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


def apply_trial_layer(profile, robot, output, root):
    if profile != "b_stops" and not profile.startswith("coupled_"):
        return
    output.mkdir(parents=True, exist_ok=True)
    layer = output / "gripper_test.usda"
    original = root / robot["model_path"]
    parent = "/World/astribot_whole_body/joints"
    lines = ['#usda 1.0', '(', '    defaultPrim = "World"', '    metersPerUnit = 1',
             '    upAxis = "Z"', f'    subLayers = [@{os.path.relpath(original, output)}@]',
             ')', 'over "World" {', '    over "astribot_whole_body" {', '        over "joints" {']
    for grip in robot["grippers"].values():
        for name, sign in grip["model_joints"].items():
            coupled = profile.startswith("coupled") and name.endswith("11")
            lines.append(f'            over "{name}"' + (' (' if coupled else ''))
            if coupled:
                lines.extend(['                prepend apiSchemas = ["PhysxMimicJointAPI:rotY"]',
                              '            )'])
            lo, hi = (-62, 0) if sign < 0 else (0, 62)
            lines.extend(['            {', f'                float physics:lowerLimit = {lo}',
                          f'                float physics:upperLimit = {hi}'])
            if coupled:
                # Both USD axes are +Y. PhysX imposes q_distal + gearing*q_proximal + offset = 0.
                attr = 'physxMimicJoint:rotY:'
                lines.extend([f'                rel {attr}referenceJoint = <{parent}/{name[:-1]}>',
                              f'                uniform token {attr}referenceJointAxis = "rotY"',
                              f'                float {attr}gearing = 1',
                              f'                float {attr}offset = 0'])
                if profile in ("coupled_150", "coupled_300", "coupled_600"):
                    frequency = int(profile.split("_")[-1])
                    lines.extend([f'                float {attr}naturalFrequency = {frequency}',
                                  f'                float {attr}dampingRatio = 1'])
            lines.append('            }')
    lines.append('        }')
    if profile in ("coupled_pad", "coupled_compliant_pad", "coupled_pad_e025", "coupled_pad_e08"):
        material = "/World/astribot_whole_body/TrialFingerPad"
        lines.extend(['        def Material "TrialFingerPad" (',
                      '            prepend apiSchemas = ["PhysicsMaterialAPI", "PhysxMaterialAPI"]',
                      '        ) {', '            float physics:staticFriction = 1.2',
                      '            float physics:dynamicFriction = 1.0',
                      '            float physics:restitution = 0',
                      '            token physxMaterial:frictionCombineMode = "average"'])
        if profile == "coupled_compliant_pad":
            lines.extend(['            float physxMaterial:compliantContactStiffness = 5000',
                          '            float physxMaterial:compliantContactDamping = 12',
                          '            bool physxMaterial:compliantContactAccelerationSpring = 0'])
        lines.append('        }')
        for side in ("left", "right"):
            for finger in ("L11", "R11"):
                lines.extend([f'        over "astribot_gripper_{side}_Link_{finger}" {{',
                              '            over "collisions" (',
                              '                prepend apiSchemas = ["MaterialBindingAPI"]',
                              '            ) {', f'                rel material:binding:physics = <{material}>',
                              '            }', '        }'])
    layer.write_text('\n'.join(lines + ['    }', '}', '']))
    robot["model_path"] = os.path.relpath(layer.resolve(), root)
