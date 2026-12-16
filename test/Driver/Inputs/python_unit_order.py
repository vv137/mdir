"""The order of the units from Python (D[unit-order]).

Usage: python_unit_order.py ROOT

ROOT holds water.top and dodecahedron.gro of Inputs/triclinic: rigid
waters, so the system has units. A program with `unit_order = "ON"` and
`reorder = False` (`spatial_order = false`) runs, and its plan gives the
choice. The simulation of frames of that program (the one a frame
evaluator builds), which keeps the order of the input (D251), refuses it;
with `AUTO` it resolves to `OFF` without an error."""
import sys

import mdir

root = sys.argv[1]


def compile(unit_order):
    loaded = mdir.load_gromacs(root + "/water.top", root + "/dodecahedron.gro")
    system, state = loaded.make_system(), loaded.make_state()
    system.cutoff, system.pairlist_distance = 0.8, 0.9
    system.truncation = mdir.Truncation.None_
    system.electrostatics = mdir.Electrostatics.PME
    system.pme_grid = [28] * 3
    system.periodic = True
    system.rigid_water = True
    integrator, ensemble, execution = mdir.Integrator(), mdir.Ensemble(), mdir.Execution()
    integrator.method = mdir.IntegratorMethod.VelocityVerlet
    integrator.timestep = 0.002
    ensemble.kind = mdir.EnsembleKind.NVE
    execution.target = mdir.Target.CPU
    execution.reorder = False
    execution.unit_order = unit_order
    return mdir.compile(system, state, integrator, ensemble, execution, mdir.Schedule())


def attempt(what, call):
    try:
        call()
        print(what, "returned")
    except Exception as error:  # the type is printed
        print(what, "raised", type(error).__name__ + ":", str(error).strip().splitlines()[-1])


program = compile("ON")
print("unit_order", program.plan["unit_order"], "requested", program.plan["unit_order_requested"])
sim = mdir.Simulation(program)
attempt("a run of 10 steps", lambda: sim.run(10))
# The simulation of frames that `mdir.FrameEvaluator` builds (D251).
attempt("a simulation of frames with ON", lambda: mdir._core.Simulation(program, _frames=True))
attempt("a simulation of frames with AUTO", lambda: mdir._core.Simulation(compile("AUTO"), _frames=True))
