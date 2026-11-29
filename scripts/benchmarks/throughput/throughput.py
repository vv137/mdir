#!/usr/bin/env python3
"""The standing throughput benchmark of MDIR: a fixed set of systems, NVT
and NPT at 2 fs in mixed precision, under the AUTO choice and under TOWERS
where `mdir check` accepts it, for one or more builds, in one job that has
a GPU to itself.

    throughput.py --work DIR --mdir LABEL=PATH [--mdir LABEL=PATH ...]
                  [--systems NAME ...] [--ensembles NVT NPT]
                  [--configs AUTO TOWERS] [--repeats 3] [--steps-scale 1]

Each system and ensemble runs every arm (a build and a configuration) once
untimed, to fill the arm's compile cache and to take its trials, and then
`--repeats` timed passes; each pass runs every arm once, and every second
pass runs them in the reverse order, so that a drift of the device over the
job falls on all arms alike. The rate of a run is the 10%-trimmed mean of
the intervals between the rows of its second half (the intervals that
`MDIR_CHECKPOINT_TIMES=1` prints), and `stationary` says whether the third
and fourth quarters of the run agree within 2%. A sampler of nvidia-smi
records the SM clock, the temperature, and the power of the device during
every run.

The conditions of every row come from what the run resolved, as its
manifest records it (`[output] manifest`): the neighbor structure, the PME
kernel, grid, order and beta, and the build's commit; the cutoff, the
constraints, and the coupling intervals are those of the control file,
which this script writes. `pme_tolerance` is $\\mathrm{erfc}(\\beta r_c)$
of the resolved beta.

Outputs in DIR: `runs.jsonl` (one line a run, timed or not), and
`throughput.csv` and `throughput.json` (one row an arm: the mean, the
lowest, and the highest of its passes). See README.md for the inputs."""

import argparse
import csv
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

# Inputs: the Amber suite under MDIR_BENCH_DIR (scripts/benchmarks/amber),
# the others under MDIR_THROUGHPUT_INPUTS, as NAME/system.prmtop and
# NAME/start.rst7 (README.md). STMV has only the input with repartitioned
# masses in the suite; it runs here at 2 fs with those masses. NVT of the
# suite's systems starts from the NVE input, NPT from the NPT input, as in
# the gap table of the TOWERS work.
SUITE = "Amber24_Benchmark_Suite/PME"
# The thermostat and barostat of every system: V-rescale and isotropic
# C-rescale, both every `interval` steps (NVT `nvt_interval`).
AMBER_ENERGY = {"cutoff": 8.0, "electrostatics": '"PME"'}
SYSTEMS = {
    "jac": dict(particles=23558, suite=("JAC_production_NVE",
                                        "JAC_production_NPT"),
                energy=AMBER_ENERGY, steps=100000),
    "factorix": dict(particles=90906, suite=("FactorIX_production_NVE",
                                             "FactorIX_production_NPT"),
                     energy=AMBER_ENERGY, steps=50000),
    "cellulose": dict(particles=408609, suite=("Cellulose_production_NVE",
                                               "Cellulose_production_NPT"),
                      energy=AMBER_ENERGY, steps=10000),
    "stmv": dict(particles=1067095, suite=("STMV_production_NPT_4fs",
                                           "STMV_production_NPT_4fs"),
                 energy=AMBER_ENERGY, steps=5000),
    # 3,222 TIP3P waters and KCl in a cubic box of 46.7 Å.
    "tip3p_10k": dict(particles=9989, local="tip3p_10k",
                      energy={"cutoff": 9.0, "electrostatics": '"PME"'},
                      steps=100000),
    # Trp-cage TC5b in a rhombic dodecahedron, the conditions of its
    # original inputs: 12 Å, potential shifts, PME tolerance 1e-6.
    "trpcage_ff19sb_opc": dict(
        particles=8602, local="trpcage_ff19sb_opc", steps=100000,
        energy={"cutoff": 12.0, "lennard_jones_modifier": '"POTENTIAL_SHIFT"',
                "dispersion_correction": '"ENERGY_PRESSURE"',
                "electrostatics": '"PME"',
                "coulomb_modifier": '"POTENTIAL_SHIFT"'},
        pme={"tolerance": 1.0e-6}, tau_t=0.5, tau_p=1.0, nvt_interval=10,
        npt_interval=10),
    "trpcage_ff14sb_tip3p": dict(
        particles=6545, local="trpcage_ff14sb_tip3p", steps=100000,
        energy={"cutoff": 12.0,
                "lennard_jones_modifier": '"SQUARED_DISTANCE_SWITCH"',
                "switch_distance": 10.0,
                "coulomb_modifier": '"POTENTIAL_SHIFT"',
                "dispersion_correction": '"NONE"',
                "electrostatics": '"PME"'},
        pme={"tolerance": 1.0e-6}, tau_t=0.5, tau_p=1.0, nvt_interval=10,
        npt_interval=10),
}
ROWS = 100           # rows of the log a timed run
# The steps between two rows are a multiple of 50, and so of every
# coupling interval here (10, 25), as `mdir` requires.
ROW_STEP = 50
WARM_ROWS = 4        # rows of the untimed run of an arm
PRESSURE_ATM = 0.986923


def inputs_of(name, system, ensemble, args):
    if "suite" in system:
        directory = os.path.join(args.bench_dir, SUITE,
                                 system["suite"][ensemble == "NPT"])
        return os.path.join(directory, "prmtop"), os.path.join(directory,
                                                               "inpcrd")
    directory = os.path.join(args.inputs, system["local"])
    return (os.path.join(directory, "system.prmtop"),
            os.path.join(directory, "start.rst7"))


def interval_of(system, ensemble):
    return system.get(f"{ensemble.lower()}_interval",
                      10 if ensemble == "NVT" else 25)


def control(name, system, ensemble, config, steps, rows, args):
    topology, coordinates = inputs_of(name, system, ensemble, args)
    energy = "\n".join(f"{k} = {v}" for k, v in system["energy"].items())
    pme = ("\n[pme]\n" + "\n".join(f"{k} = {v!r}" for k, v in
                                   system["pme"].items()) + "\n"
           if "pme" in system else "")
    interval = interval_of(system, ensemble)
    npt = ensemble == "NPT"
    barostat = (f"\npressure = {PRESSURE_ATM}\n\n[barostat]\n"
                f"method = \"C-RESCALE\"\n"
                f"time_constant = {system.get('tau_p', 2.0)}\n"
                if npt else "\n")
    structure = ('neighbor_structure = "TOWERS"\n'
                 if config == "TOWERS" else "")
    return f"""# throughput.py: {name} {ensemble} {config}
[input]
format = "AMBER"
topology = "{topology}"
coordinates = "{coordinates}"

[output]
energy_interval = {steps // rows}
manifest = "run.manifest.jsonl"

[energy]
{energy}
{pme}
[dynamics]
integrator = "VELOCITY_VERLET"
time_step = 0.002
steps = {steps}
seed = 12345

[ensemble]
ensemble = "{ensemble}"
temperature = 300.0{barostat}
[thermostat]
method = "V-RESCALE"
time_constant = {system.get('tau_t', 1.0)}
interval = {interval}

[constraints]
hydrogen_bonds = true
rigid_water = true

[boundary]
type = "PERIODIC"

[execution]
target = "GPU"
precision = "MIXED"
{structure}"""


def gpu_index():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return visible if re.fullmatch(r"\d+", visible) else None


class Sampler:
    """nvidia-smi sampling every 500 ms into a CSV, for one run."""

    def __init__(self, path):
        command = ["nvidia-smi", "--query-gpu=utilization.gpu,clocks.sm,"
                   "temperature.gpu,power.draw", "--format=csv,noheader,"
                   "nounits", "-lms", "500"]
        if gpu_index() is not None:
            command[1:1] = ["-i", gpu_index()]
        self.file = open(path, "w")
        try:
            self.process = subprocess.Popen(command, stdout=self.file,
                                            stderr=subprocess.DEVNULL)
        except OSError:
            self.process = None

    def stop(self):
        if self.process:
            self.process.terminate()
            self.process.wait()
        self.file.close()


def clocks(path):
    loaded = []
    for line in open(path):
        fields = [f.strip() for f in line.split(",")]
        try:
            util, sm, temp = (float(f) for f in fields[:3])
        except ValueError:
            continue
        power = float(fields[3]) if len(fields) > 3 and re.fullmatch(
            r"[0-9.]+", fields[3]) else None
        if util > 0:
            loaded.append((sm, temp, power))
    if not loaded:
        return {}
    sm = [s for s, _, _ in loaded]
    powers = [p for _, _, p in loaded if p is not None]
    return dict(sm_clock_median_mhz=statistics.median(sm),
                sm_clock_min_mhz=min(sm), sm_clock_max_mhz=max(sm),
                temperature_max_c=max(t for _, t, _ in loaded),
                power_median_w=statistics.median(powers) if powers else None)


def trimmed(values):
    cut = len(values) // 10
    return statistics.mean(sorted(values)[cut:len(values) - cut])


ROW = re.compile(r"times of the row at step (\d+): ([0-9.]+) ms since the "
                 r"row at step (\d+)")


def rate(stderr, steps):
    """ms a step over the second half, and whether its quarters agree."""
    intervals = [(int(n), float(ms) / (int(n) - int(p)))
                 for n, ms, p in ROW.findall(stderr) if int(n) > int(p)]
    half = [ms for n, ms in intervals if n > steps // 2]
    if len(half) < 8:
        return None, None, len(half)
    third = [ms for n, ms in intervals if steps // 2 < n <= 3 * steps // 4]
    fourth = [ms for n, ms in intervals if n > 3 * steps // 4]
    stationary = abs(trimmed(third) / trimmed(fourth) - 1) < 0.02
    return trimmed(half), stationary, len(half)


def conditions(directory, system, ensemble, config):
    """What the run resolved, from its manifest, and the settings of its
    control file."""
    out = dict(cutoff_angstrom=system["energy"]["cutoff"],
               constraints="hydrogen bonds, rigid water",
               thermostat_interval=interval_of(system, ensemble),
               barostat_interval=(interval_of(system, ensemble)
                                  if ensemble == "NPT" else None),
               pme_tolerance_requested=system.get("pme", {}).get(
                   "tolerance", "default"))
    path = os.path.join(directory, "run.manifest.jsonl")
    if not os.path.exists(path):
        return out
    start = json.loads(open(path).readline())
    effective = start.get("effective", {})
    pme = effective.get("pme") or {}
    beta = pme.get("beta_inverse_angstrom")
    build = start.get("build", {})
    choices = start.get("resolved_choices", {})
    out.update(
        commit=build.get("git_commit"), dirty=build.get("dirty"),
        version=build.get("version"),
        device=start.get("device", {}).get("name"),
        neighbor_structure=effective.get("neighbor_structure"),
        neighbor_structure_reason=effective.get("neighbor_structure_reason"),
        pairlist_distance_angstrom=effective.get("pairlist_distance_angstrom"),
        pme_kernel=pme.get("kernel"),
        pme_grid="x".join(str(g) for g in pme.get("grid", [])) or None,
        pme_order=pme.get("order"), pme_beta_inverse_angstrom=beta,
        pme_tolerance=(math.erfc(beta * out["cutoff_angstrom"])
                       if beta else None),
        step_graph=(choices.get("step_graph") or {}).get("value"),
        term_streams=(choices.get("term_streams") or {}).get("value"),
        compile_seconds=start.get("compile_seconds"))
    return out


def run_one(arm, name, ensemble, steps, rows, tag, args):
    label, mdir, config = arm
    system = SYSTEMS[name]
    directory = os.path.join(args.work, "runs", f"{name}-{ensemble}",
                             f"{label}-{config}-{tag}")
    if os.path.isdir(directory):
        shutil.rmtree(directory)
    os.makedirs(directory)
    with open(os.path.join(directory, "control.toml"), "w") as f:
        f.write(control(name, system, ensemble, config, steps, rows, args))
    caches = os.path.join(args.work, "cache", f"{label}-{config}")
    env = dict(os.environ, MDIR_CHECKPOINT_TIMES="1",
               MDIR_COMPILE_CACHE_DIR=os.path.join(caches, "compile"),
               MDIR_SKIN_CACHE_DIR=os.path.join(caches, "skin"))
    for variable in ("MDRT_PROFILE", "MDRT_TRACE", "MDRT_WAIT", "MDRT_SPANS",
                     "MDIR_PIPELINE"):
        env.pop(variable, None)
    sampler = Sampler(os.path.join(directory, "clocks.csv"))
    start = time.monotonic()
    done = subprocess.run([mdir, "run", "control.toml"], cwd=directory,
                          env=env, capture_output=True, text=True)
    wall = time.monotonic() - start
    sampler.stop()
    with open(os.path.join(directory, "mdir.log"), "w") as f:
        f.write(done.stdout)
    with open(os.path.join(directory, "stderr.log"), "w") as f:
        f.write(done.stderr)
    for leftover in os.listdir(directory):
        if leftover.endswith((".h5", ".h5.prev", ".dcd")):
            os.remove(os.path.join(directory, leftover))
    ms, stationary, count = rate(done.stderr, steps)
    record = dict(build=label, system=name, particles=system["particles"],
                  ensemble=ensemble, config=config, pass_=tag, steps=steps,
                  status=done.returncode, wall_seconds=round(wall, 3),
                  intervals=count, stationary=stationary,
                  us_per_step=ms * 1000 if ms else None,
                  ns_per_day=2 * 86.4 / ms if ms else None,
                  **conditions(directory, system, ensemble, config),
                  **clocks(os.path.join(directory, "clocks.csv")))
    if done.returncode:
        record["error"] = (done.stdout + done.stderr)[-600:]
    with open(os.path.join(args.work, "runs.jsonl"), "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"{name} {ensemble} {label} {config} {tag}: rc {done.returncode}, "
          + (f"{record['ns_per_day']:.1f} ns/day"
             if record["ns_per_day"] else "no rate")
          + f", {record.get('neighbor_structure')}", flush=True)
    return record


def eligible(label, mdir, name, ensemble, args):
    """Whether `mdir check` accepts TOWERS on this input, and why not."""
    directory = os.path.join(args.work, "check", f"{name}-{ensemble}-{label}")
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "control.toml"), "w") as f:
        f.write(control(name, SYSTEMS[name], ensemble, "TOWERS",
                        10 * ROW_STEP, 10, args))
    done = subprocess.run([mdir, "check", "control.toml"], cwd=directory,
                          capture_output=True, text=True)
    return done.returncode == 0, (done.stdout + done.stderr)[-400:]


SUMMARY = ["build", "commit", "dirty", "device", "system", "particles",
           "ensemble", "config", "passes", "ns_per_day", "ns_per_day_min",
           "ns_per_day_max", "us_per_step", "stationary", "neighbor_structure",
           "pairlist_distance_angstrom", "cutoff_angstrom",
           "pme_tolerance_requested", "pme_tolerance", "pme_kernel",
           "pme_grid", "pme_order", "pme_beta_inverse_angstrom", "step_graph",
           "term_streams", "constraints", "thermostat_interval",
           "barostat_interval", "sm_clock_median_mhz", "sm_clock_min_mhz",
           "sm_clock_max_mhz", "temperature_max_c", "note"]


def summarize(records, skipped, work):
    rows = []
    keys = []
    for r in records:
        key = (r["system"], r["ensemble"], r["config"], r["build"])
        if key not in keys:
            keys.append(key)
    for key in keys:
        runs = [r for r in records if (r["system"], r["ensemble"], r["config"],
                                       r["build"]) == key]
        good = [r for r in runs if r["ns_per_day"]]
        first = (good or runs)[0]
        rates = [r["ns_per_day"] for r in good]
        row = {k: first.get(k) for k in SUMMARY}
        row.update(passes=len(good),
                   ns_per_day=round(statistics.mean(rates), 1) if rates
                   else None,
                   ns_per_day_min=round(min(rates), 1) if rates else None,
                   ns_per_day_max=round(max(rates), 1) if rates else None,
                   us_per_step=round(2 * 86.4e3 / statistics.mean(rates), 2)
                   if rates else None,
                   stationary=all(r["stationary"] for r in good) if good
                   else None,
                   sm_clock_median_mhz=statistics.median(
                       r["sm_clock_median_mhz"] for r in good
                       if r.get("sm_clock_median_mhz")) if any(
                       r.get("sm_clock_median_mhz") for r in good) else None,
                   sm_clock_min_mhz=min((r["sm_clock_min_mhz"] for r in good
                                         if r.get("sm_clock_min_mhz")),
                                        default=None),
                   sm_clock_max_mhz=max((r["sm_clock_max_mhz"] for r in good
                                         if r.get("sm_clock_max_mhz")),
                                        default=None),
                   temperature_max_c=max((r["temperature_max_c"] for r in good
                                          if r.get("temperature_max_c")),
                                         default=None),
                   note="" if len(good) == len(runs) else
                   f"{len(runs) - len(good)} of {len(runs)} passes failed")
        rows.append(row)
    for name, ensemble, label, why in skipped:
        rows.append(dict(build=label, system=name,
                         particles=SYSTEMS[name]["particles"],
                         ensemble=ensemble, config="TOWERS", passes=0,
                         note=why))
    with open(os.path.join(work, "throughput.json"), "w") as f:
        json.dump(rows, f, indent=1)
    with open(os.path.join(work, "throughput.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, SUMMARY, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work", required=True,
                        help="where the runs and the tables go")
    parser.add_argument("--mdir", action="append", required=True,
                        metavar="LABEL=PATH",
                        help="a build to time, by a label and its mdir; "
                             "given more than once, the builds interleave")
    parser.add_argument("--bench-dir", default=os.environ.get(
        "MDIR_BENCH_DIR"), help="the prepared Amber suite (MDIR_BENCH_DIR)")
    parser.add_argument("--inputs", default=os.environ.get(
        "MDIR_THROUGHPUT_INPUTS"),
                        help="the inputs that are not in the Amber suite "
                             "(MDIR_THROUGHPUT_INPUTS), NAME/system.prmtop "
                             "and NAME/start.rst7")
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS),
                        choices=list(SYSTEMS))
    parser.add_argument("--ensembles", nargs="+", default=["NVT", "NPT"],
                        choices=["NVT", "NPT"])
    parser.add_argument("--configs", nargs="+", default=["AUTO", "TOWERS"],
                        choices=["AUTO", "TOWERS"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps-scale", type=float, default=1.0,
                        help="a factor on the steps of every run, for a "
                             "short trial of the job")
    args = parser.parse_args()
    builds = []
    for item in args.mdir:
        label, _, path = item.partition("=")
        if not path or not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
            parser.error(f"--mdir takes LABEL=PATH, not {item!r}")
        builds.append((label, os.path.abspath(path)))
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    for name in args.systems:
        if "suite" in SYSTEMS[name] and not args.bench_dir:
            parser.error(f"{name} needs MDIR_BENCH_DIR or --bench-dir")
        if "local" in SYSTEMS[name] and not args.inputs:
            parser.error(f"{name} needs MDIR_THROUGHPUT_INPUTS or --inputs")
        for ensemble in args.ensembles:
            for path in inputs_of(name, SYSTEMS[name], ensemble, args):
                if not os.path.exists(path):
                    parser.error(f"{name}: no input {path}")
    os.makedirs(args.work, exist_ok=True)
    open(os.path.join(args.work, "runs.jsonl"), "w").close()
    records, skipped = [], []
    for name in args.systems:
        unit = ROWS * ROW_STEP
        steps = max(unit, int(SYSTEMS[name]["steps"] * args.steps_scale)
                    // unit * unit)
        for ensemble in args.ensembles:
            arms = []
            for label, mdir in builds:
                for config in args.configs:
                    if config == "TOWERS":
                        ok, why = eligible(label, mdir, name, ensemble, args)
                        if not ok:
                            skipped.append((name, ensemble, label,
                                            "TOWERS refused by mdir check: "
                                            + " ".join(why.split())[-300:]))
                            continue
                    arms.append((label, mdir, config))
            for arm in arms:
                run_one(arm, name, ensemble, steps // ROWS * WARM_ROWS,
                        WARM_ROWS, "warm", args)
            for repeat in range(1, args.repeats + 1):
                order = arms if repeat % 2 else arms[::-1]
                for arm in order:
                    records.append(run_one(arm, name, ensemble, steps, ROWS,
                                           str(repeat), args))
            summarize(records, skipped, args.work)
    rows = summarize(records, skipped, args.work)
    failed = [r for r in records if r["status"]]
    print(f"{len(rows)} rows, {len(records)} timed runs, {len(failed)} failed;"
          f" {os.path.join(args.work, 'throughput.csv')}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
