"""Two independent Programs share a host object and use their own seeds."""

import os
from pathlib import Path
import sys

import numpy as np

inputs, cache = map(Path, sys.argv[1:])
for key in ("MDIR_COMPILE_CACHE", "MDIR_COMPILE_CACHE_MAX_MB",
            "MDIR_COMPILE_CACHE_SALT_OVERRIDE"):
    os.environ.pop(key, None)
os.environ["MDIR_COMPILE_CACHE_DIR"] = str(cache)

import mdir


def main():
    loaded = mdir.load_amber(str(inputs / "dipeptide.prmtop"),
                            str(inputs / "dipeptide.inpcrd"))
    system = loaded.make_system()
    system.cutoff, system.pairlist_distance = 0.9, 1.0
    system.electrostatics = mdir.Electrostatics.Cutoff
    system.rigid_water = True
    start = loaded.make_state().draw_velocities(system, 300.0, 271828)
    integrator, execution = mdir.Integrator(), mdir.Execution()
    integrator.timestep = 0.0005
    execution.target = mdir.Target.CPU
    execution.precision = mdir.Precision.Double
    execution.deterministic = True

    def compile_program(seed):
        ensemble = mdir.Ensemble()
        ensemble.kind = mdir.EnsembleKind.NVT
        ensemble.thermostat = mdir.ThermostatMethod.VRescale
        ensemble.temperature = 300.0
        ensemble.tau_t = 0.5
        ensemble.coupling_period = 2
        ensemble.seed = seed
        return mdir.compile(system, start, integrator, ensemble, execution,
                            mdir.Schedule())

    def run(program):
        simulation = mdir.Simulation(program)
        simulation.run(8, energy=True)
        state = simulation.state()
        return ((np.asarray(state.positions).tobytes(),
                 np.asarray(state.velocities).tobytes()), simulation.compile_stats)

    seed = 2**60 + 123
    first, second = compile_program(seed), compile_program(seed + 1)
    assert first.ir == second.ir
    before, cold = run(first)
    after, warm = run(second)
    assert (cold["host_compiled"], cold["cache_hits"]) == (1, 0), cold
    assert (warm["host_compiled"], warm["cache_hits"], warm["program_reused"]) == (0, 1, 0), warm
    assert all(a != b for a, b in zip(before, after))
    repeated, _ = run(first)
    assert before == repeated
    print("same IR, host object read, different seed changed state, repeated seed reproduced state")


if __name__ == "__main__":
    main()
