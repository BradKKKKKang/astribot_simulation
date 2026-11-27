"""Evaluate an on-disk campaign, including failed or missing scheduled draws."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from scipy.stats import beta

from .stiffgipc_material import dry_profile, native_material
from .stiffgipc_study import cases


def evaluate(scheduled, records):
    """Return group counts and gates. A counted success must complete its task."""
    if len({s["id"] for s in scheduled}) != len(scheduled):
        raise ValueError("duplicate scheduled id")
    groups = defaultdict(list)
    for spec in scheduled:
        groups[spec["group"]].append(spec)
    output = {}
    for group, specs in groups.items():
        rows = []
        for spec in specs:
            row = records.get(spec["id"])
            if row is not None and row.get("spec") != spec:
                raise ValueError(f"mismatched trial parameters for {spec['id']}")
            rows.append(row or {})
        complete = [r for r in rows if r.get("status") == "completed"]
        held = [r for r in complete if r.get("full") and r.get("task_pass")]

        def quality(r):
            if r.get("cap_hits") != 0:
                return False
            if r["spec"]["motion"] in ("shake", "shake3"):
                if not (
                    0 <= r.get("sharp_pct", math.inf) < 2
                    and 0 <= r.get("corner_hf_mm", math.inf) < 0.1
                ):
                    return False
            return True

        qualified = [r for r in held if quality(r)]
        strain_ok = sum(
            3 <= r.get("strain_p99_pct", math.inf) <= 5
            and 1 <= r.get("max_stretch", math.inf) < 1.2
            and (specs[0]["rate"] != 30 or 1 <= r.get("max_stretch_all_steps", math.inf) < 1.2)
            for r in qualified
        )
        n, k = len(specs), len(held)
        ready = len(complete) == n and n >= 10
        cap_hits = sum(r["cap_hits"] for r in complete)
        meeting_all = strain_ok if specs[0]["rate"] == 30 else len(qualified)
        can_still_pass = cap_hits == 0 and (meeting_all + n - len(complete)) / n >= .95
        passed = ready and can_still_pass
        lower95 = None
        if ready:
            lower95 = float(beta.ppf(0.05, k, n - k + 1)) if k else 0.0
        output[group] = dict(
            n=n,
            complete=len(complete),
            task=k,
            quality=len(qualified),
            strain_goal=strain_ok,
            cap_hits=cap_hits,
            task_rate_observed=k / len(complete) if complete else None,
            task_fraction_of_schedule=k / n,
            task_iid_lower95=lower95,
            can_still_pass=can_still_pass,
            passed=passed,
        )
    return output


def read_campaign(out):
    """Validate the scheduled draws and material against the reusable study protocol."""
    scheduled = json.loads((out / "manifest.json").read_text())
    groups = {s["group"] for s in scheduled}
    expected = [s for s in cases() if s["group"] in groups]
    if not expected or scheduled != expected:
        raise ValueError("campaign does not contain the full registered draws for its groups")
    material, profile = dry_profile()
    records = {}
    for spec in scheduled:
        status = out / spec["id"] / "status.json"
        if status.is_file():
            row = json.loads(status.read_text())
            trial_profile = {
                **profile,
                "cloth_pad_mu": spec["pad"],
                "cloth_cloth_mu": spec["cloth"],
                "cloth_table_mu": spec["table"],
                "strain_rate": spec["rate"],
                "pcg_tol": spec["pcg"],
            }
            parameters = native_material(trial_profile, material)
            parameters["cloth_density"] *= spec["density_factor"]
            if row.get("profile") != trial_profile or any(
                row.get("parameters", {}).get(k) != v for k, v in parameters.items()
            ):
                raise ValueError(f"stored material differs from current asset for {spec['id']}")
            records[spec["id"]] = row
    return scheduled, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--group", action="append", help="gate only the specified group(s)")
    args = parser.parse_args()
    groups = evaluate(*read_campaign(args.out))
    selected = groups if not args.group else {g: groups[g] for g in args.group}
    print(json.dumps(selected, indent=2))
    raise SystemExit(0 if selected and all(v["passed"] for v in selected.values()) else 1)


if __name__ == "__main__":
    main()
