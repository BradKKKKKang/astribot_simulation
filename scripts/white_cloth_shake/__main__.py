"""Surface-cloth contact-grasp tests for Astribot S1 in Isaac Lab 3."""
import argparse
import os
import json
from pathlib import Path
import subprocess
import sys

from .prepare import DEMO_BACKENDS

BACKENDS = (*DEMO_BACKENDS, "stiffgipc")
SOURCE = Path("/home/zihengkang/assets/white_cloth.usdc")


def prepare_asset(args):
    manifest = args.out / "asset.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("asset_name", "white_cloth") != args.asset:
        raise ValueError("Choose an output directory for this asset")
    if args.asset == "navy_towel":
        from .towel import SOURCE as towel_source, prepare_towel
        return prepare_towel(args.out, args.source or towel_source)
    from .prepare import prepare
    return prepare(args.source or SOURCE, args.out)


def plan(out):
    if json.loads((out / "asset.json").read_text()).get("asset_name") == "navy_towel":
        from .towel_motion import plan_towel
        return plan_towel(out)
    from .trajectory import plan_trajectory
    return plan_trajectory(out)


def demo(args):
    # Kit owns process-global resources. Give each simulation a fresh interpreter.
    from .report import compare

    out = args.out.resolve()
    prepare_asset(args)
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.pop("DISPLAY", None)

    def simulate(backend, mode):
        command = [sys.executable, "-m", "scripts.white_cloth_shake", "run", backend, mode,
                   "--device", args.device, "--out", str(out)]
        if backend == "vbd":
            command += ["--vbd-contact", args.vbd_contact]
        if mode == "shake":
            command.append("--video")
        log = logs / f"{backend}-{mode}.log"
        print(f"{backend} {mode}  {log}", flush=True)
        with log.open("w") as stream:
            subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        status = json.loads((out / backend / mode / "status.json").read_text())
        if status["status"] != "completed":
            raise RuntimeError(f"{backend}/{mode} ended at {status}; see {log}")

    for backend in DEMO_BACKENDS:
        simulate(backend, "settle")
    plan(out)
    for backend in DEMO_BACKENDS:
        for mode in ("empty", "trial", "shake"):
            simulate(backend, mode)
    return compare(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate-towel", help="generate the flat 50 x 100 cm navy towel GLB")
    generate.add_argument("--output", type=Path, default=Path("outputs/navy_towel_shake/navy_towel.glb"))
    experiment = sub.add_parser("demo", help="prepare, plan, run VBD and AGIPC and compare videos")
    prep = sub.add_parser("prepare", help="prepare cloth geometry and the static scene")
    planner = sub.add_parser("plan", help="create one joint trajectory from the reference cloth pose")
    run = sub.add_parser("run", help="run one native physics test")
    report = sub.add_parser("compare", help="validate results and pair recorded videos")
    for name in ("export-render-robot", "compare-blender"):
        command = sub.add_parser(name)
        command.add_argument("--out", type=Path, required=True)
        if name == "compare-blender":
            command.add_argument("--stiffgipc", action="store_true", help="pair StiffGIPC with Newton VBD")
    for cmd in (experiment, prep):
        cmd.add_argument("--source", type=Path)
    run.add_argument("backend", choices=BACKENDS)
    run.add_argument("mode", choices=["settle", "empty", "trial", "shake"])
    for cmd in (run, experiment):
        cmd.add_argument("--device", default="cuda:0")
        cmd.add_argument("--vbd-contact", choices=("full", "pads"), default="full",
                         help="navy towel VBD contacts: original full surface, or full surface only on the pads")
    run.add_argument("--video", action="store_true")
    run.add_argument("--metrics-interval", type=int, default=1, metavar="STEPS",
                     help="sample metrics every N control steps and at phase boundaries (default: every step)")
    run.add_argument("--capture", action="store_true", help="save measured cloth vertices and robot link poses for Blender")
    for cmd in (experiment, prep, planner, run, report):
        cmd.add_argument("--out", type=Path)
        cmd.add_argument("--asset", choices=("white_cloth", "navy_towel"), default="white_cloth")
    args = parser.parse_args()
    if args.command in ("export-render-robot", "compare-blender"):
        from .blender_compare import compose, export_robot
        print(compose(args.out, stiffgipc=args.stiffgipc) if args.command == "compare-blender" else export_robot(args.out))
        return
    if args.command == "generate-towel":
        from .towel import generate_glb
        args.output.parent.mkdir(parents=True, exist_ok=True)
        generate_glb(args.output)
        return
    if args.out is None:
        args.out = Path("outputs") / f"{args.asset}_shake"
    if args.command == "prepare":
        prepare_asset(args)
    elif args.command == "plan":
        plan(args.out)
    elif args.command == "run":
        if args.metrics_interval < 1:
            parser.error("--metrics-interval must be positive")
        if args.capture and args.mode != "shake":
            parser.error("--capture requires a shake run with cloth and robot")
        from .simulate import simulate
        simulate(args)
    else:
        from .report import compare
        result = demo(args) if args.command == "demo" else compare(args.out)
        for backend, value in result["backends"].items():
            shake = value["shake"]
            print(f"{backend}: passed={value['passed']}, held={shake['shake_retained']}, "
                  f"released={shake['released_after_lower']}")
            if "shake_min_whole_clearance_m" in shake:
                print(f"  Minimum whole-towel clearance: {shake['shake_min_whole_clearance_m']:.3f} m")
        if not all(v["passed"] for v in result["backends"].values()):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
