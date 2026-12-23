// The control file of a run.
//
// See docs/driver.md, Section 1.

#ifndef MDIR_DRIVER_CONTROL_H
#define MDIR_DRIVER_CONTROL_H

#include "mdir/Driver/Expression.h"
#include "mdir/Driver/Topology.h"
#include "mdir/Driver/Trajectory.h"
#include "mdir/Support/PhysicalConstants.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"

#include <array>
#include <cstdint>
#include <numeric>
#include <numeric>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace mdir {
namespace model { struct TunableSet; }
namespace driver {

/// A type of particle: its mass and its parameters, in the units of the
/// control file.
struct ParticleType {
  std::string name;
  double mass = 0.0;
  /// The parameters, in the order of the control file.
  std::vector<std::pair<std::string, double>> parameters;
};

/// How the parameter of a pair follows from those of its two particles:
/// their mean, the square root of their product, or their product.
enum class Mixing { Arithmetic, Geometric, Product };

/// What the correction for the dispersion beyond the cutoff corrects: none,
/// or the energy and the pressure.
enum class DispersionCorrection { None, EnergyPressure };
/// The kernel of the splitting and the spreading of particle mesh Ewald:
/// the Gaussian with B-splines, or the prolate spheroidal wave function
/// (D266).
enum class PMEKernel { Gaussian, Prolate };
/// The influence function of particle mesh Ewald with the Gaussian
/// (docs/pme.md, Section 1.1): that of Essmann et al., the separable
/// one that the aliasing of the B-splines sets (as sander), or the one
/// optimal for the forces of analytic differentiation, eq. 2.28 of
/// Ballenegger et al. (2012) (D304).
enum class PMEInfluence { SPME, Optimal, P3M };

/// A term of the potential energy over pairs, given by an expression in the
/// distance `r`.
struct PairTerm {
  std::string name;
  std::string expression;
  /// For the parameters of the types that the expression uses.
  llvm::StringMap<Mixing> mixing;
  /// Numbers that the expression uses under a name.
  std::vector<std::pair<std::string, double>> constants;
  /// The correction for what the term leaves out beyond the cutoff. It
  /// suits a term that decays faster than 1/r³, such as dispersion.
  DispersionCorrection dispersion = DispersionCorrection::None;
  /// Whether the term gives `dispersion_correction`: with a topology,
  /// `"NONE"` leaves it out of the correction of [energy], which it
  /// otherwise follows (D209).
  bool dispersionGiven = false;
  /// With a topology, two masks: the term then acts only on the pairs of
  /// a particle of one and a particle of the other (D137), as the
  /// interaction groups of the custom nonbonded force of OpenMM
  /// [Eastman2017].
  std::vector<std::string> groups;
  /// In the Python model, `observe` of the term (D189,
  /// D232): whether the term is observed, and the constants
  /// whose derivatives are; the control file gives Control::observables.
  bool observed = false;
  std::vector<std::string> observe;
};

/// A term of the potential energy over the triplets centered on each
/// particle (D160), given by an expression in the legs `r12` and `r13`
/// from the center, particle 1, to the ends 2 and 3, the far leg `r23`,
/// and the angle `theta` at the center: the three-body term of Stillinger
/// and Weber [StillingerWeber1985] and of mW water [Molinero2009], and the
/// mode `UniqueCentralParticle` of the custom many-particle force of OpenMM
/// [Eastman2017], whose names of the variables it takes.
struct TripletTerm {
  std::string name;
  std::string expression;
  /// The cutoff of each leg from the center, in Å; the far leg is not cut.
  double cutoff = 0.0;
  /// Numbers that the expression uses under a name.
  std::vector<std::pair<std::string, double>> constants;
};

/// A parameter of each particle of a topology (D165), as the per-particle
/// parameters of the custom forces of OpenMM [Eastman2017]: a term takes it
/// by the suffix of a place, `w1` and `w2` in a pair term, `w1` to `wN` in
/// a term over tuples, and `w` itself in a term of the positions. Entries
/// of one name apply in the order of the file, each to its particles.
struct ParticleParameter {
  std::string name;
  /// A value for the particles of `selection`, a mask of Amber, or of
  /// `particles`, their numbers from 0, or for every particle if neither is
  /// given.
  double value = 0.0;
  std::string selection;
  std::vector<unsigned> particles;
  /// Or a value for each particle of the system, in its order.
  std::vector<double> values;
};

/// Parameters of a pair of types that a pair term takes in place of those
/// that its mixing rules give (NBFIX).
struct PairOverride {
  /// The name of the pair term.
  std::string term;
  /// The two types.
  std::string first, second;
  /// The parameters, in the order of the control file.
  std::vector<std::pair<std::string, double>> parameters;
};

/// How the Lennard-Jones term is truncated at the cutoff: not at all, shifted
/// to 0, switched, or with its force switched, as a cubic polynomial added to
/// the force (`force_switch` of the IR) or with the force of each inverse
/// power switched on its own [Steinbach1994] (`PowerForceSwitch`, for the
/// Lennard-Jones of a topology only).
/// SquaredDistanceSwitch multiplies the topology Lennard-Jones potential
/// by a cubic in squared distance [Brooks1983]. PotentialSwitch multiplies
/// it by the quintic in distance of `potential-switch` [GromacsManual2025],
/// D478.
enum class Truncation {
  None, Shift, Switch, ForceSwitch, PowerForceSwitch, SquaredDistanceSwitch,
  PotentialSwitch
};
/// Brownian dynamics (D163b) moves the positions only, overdamped.
enum class Integrator { VelocityVerlet, Leapfrog, Brownian };
enum class Target { CPU, GPU };
enum class Precision { Single, Mixed, Double };
/// `AUTO` is resolved to one of the other two before a program is built
/// (`resolveNeighborStructure`, D261).
enum class NeighborStructure { Matrix, Groups, Auto, Towers };
/// "matrix", "groups", "towers", or "auto", as a manifest names them.
inline const char *getNeighborStructureName(NeighborStructure structure) {
  return structure == NeighborStructure::Towers ? "towers"
         : structure == NeighborStructure::Groups ? "groups"
         : structure == NeighborStructure::Auto ? "auto"
                                                : "matrix";
}
/// `[performance] rigid_units` (D424; D417, Section 9,
/// ruling 7): whether the pairs of the rigid kinds of D403 are evaluated by
/// units, over segmented lists. `Auto` is resolved before a program is
/// built (`resolveRigidUnits`).
enum class RigidUnits { Auto, On, Off };
/// "AUTO", "ON", or "OFF", as the control file names them.
inline const char *getRigidUnitsName(RigidUnits choice) {
  return choice == RigidUnits::On    ? "ON"
         : choice == RigidUnits::Off ? "OFF"
                                     : "AUTO";
}
/// The route of the rigid units that `resolveRigidUnits` chose, and why:
/// what the build takes, and the words of `mdir check`, the log, and the
/// manifest. Lengths are in nm.
struct RigidUnitsRoute {
  /// Whether the resolution ran.
  bool resolved = false;
  /// Whether the pair term is built over the segments of `kinds` taken.
  bool units = false;
  std::string reason;
  /// A rigid kind of D403, numbered from 1 as `mdir check` numbers them.
  struct Kind {
    unsigned number = 0;
    size_t molecules = 0;
    unsigned places = 0, frame = 0, sites = 0;
    bool taken = false;
    /// Why it is not taken; empty for a taken kind.
    std::string reason;
    /// The covering radius of the constrained frame plus the margin, and
    /// the radius that the run takes: the larger of that and the largest
    /// distance of a place from its anchor at the input plus the margin.
    double constrained = 0.0, radius = 0.0;
    /// The largest distance of a place from its anchor at the input.
    double measured = 0.0;
    /// At the input, for a taken kind whose sites the topology places by a
    /// definition that is not linear in the frame (Amber's extra point):
    /// the copies whose constrained distances are off by more than the
    /// tolerance of the constraints, the largest |r^2 / d^2 - 1|, and the
    /// largest distance of such a site from the place of its weights.
    bool nonlinearSites = false;
    size_t offConstraints = 0;
    double largestViolation = 0.0, siteOffset = 0.0;
    /// The molecules not of consecutive particles in the input (D403's
    /// count); a kind with any is not taken, and its particles run in the
    /// rest (D446).
    size_t scattered = 0;
  };
  /// Every rigid kind, in the order of their numbers.
  std::vector<Kind> kinds;
  /// The particles of no taken kind; those of them in a unit of their
  /// anchor (#799); the radius of the rest as for a kind, 0 without
  /// anchored members.
  size_t restParticles = 0, anchored = 0;
  double restConstrained = 0.0, restRadius = 0.0, restMeasured = 0.0;
  /// Diagnoses of the input: (code, message) pairs for `mdir check`'s and the
  /// run's warnings.
  std::vector<std::pair<std::string, std::string>> warnings;
  /// The largest covering reach, the pair list distance plus twice the
  /// largest radius, and half the least face width of the input cell; 0
  /// for an open cell.
  double reach = 0.0, halfWidth = 0.0;
};
/// The closing steps of a period of C-rescale and the count of the work of
/// its scaling (D92, D469); `Auto` until
/// `resolveBarostatWork` takes `Trotter` or `Exact` by the gain of the
/// bonds that are not constrained.
enum class BarostatWork { Trotter, TrotterFirstOrder, Exact, FirstOrder, Auto };
/// "TROTTER", "TROTTER_FIRST_ORDER", "EXACT", "FIRST_ORDER", or "AUTO", as
/// the control file names them.
inline const char *getBarostatWorkName(BarostatWork work) {
  return work == BarostatWork::Trotter             ? "TROTTER"
         : work == BarostatWork::TrotterFirstOrder ? "TROTTER_FIRST_ORDER"
         : work == BarostatWork::Exact             ? "EXACT"
         : work == BarostatWork::FirstOrder        ? "FIRST_ORDER"
                                                   : "AUTO";
}
/// The estimate of the gain of one scaling on the bond part of the
/// pressure (D469), and the choice of `work = "AUTO"` that
/// it decides: words and numbers for `mdir check`, the log, and the
/// manifest.
struct BarostatWorkChoice {
  /// Whether `resolveBarostatWork` ran.
  bool resolved = false;
  std::string reason;
  /// The largest eigenvalue of the gain matrix of the coupled channels,
  /// that of each channel alone (the diagonal of the matrix), and the
  /// limits of the Trotter and the exact closing steps.
  double gain = 0.0;
  std::vector<double> channelGains;
  double trotterLimit = 0.0, exactLimit = 0.0;
  /// The harmonic bonds and terms of Urey and Bradley that are not
  /// constrained, the sum of k r0^2 over them (kJ/mol), the volume of the
  /// input cell (nm^3), and N_P dt / tau_P.
  size_t bonds = 0;
  double stiffness = 0.0, volume = 0.0, rate = 0.0;
  /// (code, message) pairs for `mdir check`'s and the run's warnings.
  std::vector<std::pair<std::string, std::string>> warnings;
};
/// How the reference positions of restraints follow a barostat (D124): their
/// center scales with the cell and the offsets from it stay, or each
/// reference scales with the cell as the positions do.
enum class ReferenceScaling { Center, All };
/// How the thermostat couples the velocities to the bath: stochastic
/// velocity rescaling at the end of a period, Langevin dynamics in the
/// middle of the drift of every step (D135), or a Nose-Hoover chain at the
/// end of a period (D163a).
enum class ThermostatMethod { VRescale, Langevin, NoseHoover };

/// A zero integer or an empty cell height leaves that field to setup.
struct TowersShape {
  int64_t threads = 0, blocksPerSM = 0, stripe = 0, panel = 0, records = 0,
          split = 0;
  std::string cellHeight;
  std::string pack;
  std::string screen = "AUTO";
  /// Whether the screen drops the pairs whose particles share no role of the
  /// pair region: "AUTO", "ON", or "OFF" (D480).
  std::string pairRoles = "AUTO";
};

/// The pins of an inline table, with strings in their original spelling.
/// A monostate represents an input of the wrong type for a pin.
using TowersShapeTable =
    std::vector<std::pair<std::string,
                          std::variant<std::monostate, int64_t, std::string>>>;
llvm::Expected<TowersShape> parseTowersShape(const TowersShapeTable &table);
/// The control-file diagnostic for an incompatible execution, or empty.
llvm::StringRef towersExecutionRefusal(Target, Precision, bool deterministic);

/// Resolved once on the device, before compiling the simulation.
struct TowersSetup {
  TowersShape launch;
  std::array<int, 3> bins{};
  int capacity = 0;
  bool adaptiveGrid = false;
};

/// What a control file says. Lengths are in Å, energies in kcal/mol, times
/// in ps, masses in amu, and temperatures in K.
struct Control {
  // [input]
  std::string pdbFile;
  /// A topology and the coordinates of Amber, in place of `pdbFile` and the
  /// types of [energy].
  std::string prmtopFile;
  std::string amberCoordinateFile;
  /// A topology and the coordinates of GROMACS, the directories that its
  /// includes are looked for in, and the macros defined before it is read.
  std::string gromacsTopologyFile;
  std::string gromacsCoordinateFile;
  std::vector<std::string> gromacsIncludes;
  std::vector<std::string> gromacsDefines;
  /// A protein structure file of CHARMM, its coordinates, and the files of
  /// topology, parameters, and streams that give its parameters, in order.
  std::string charmmStructureFile;
  std::string charmmCoordinateFile;
  std::vector<std::string> charmmParameterFiles;

  /// An owned topology supplied by an embedding front end. No file is reopened.
  bool inMemoryTopology = false;
  bool inMemoryCharmm = false;
  /// Set by an embedding front end, not by a key (D213):
  /// whether the model declares tunable parameters, whose values the
  /// program must take at run time rather than as constants; and the
  /// constants of pair terms that are tunable, by the index of the term and
  /// the name of the constant, in the order of the columns of the table
  /// `tunable_constants` that the program reads them from.
  bool tunables = false;
  std::vector<std::pair<unsigned, std::string>> tunableConstants;
  /// The observed constants that a tunable takes, by the name of the term
  /// and of the constant (D232): the program takes their
  /// values as values of its entry (Program::startValues), not as
  /// constants of its text, so that an update does not change it.
  std::vector<std::pair<std::string, std::string>> observedTunables;
  bool isObservedTunable(llvm::StringRef term, llvm::StringRef constant) const {
    for (const auto &[t, c] : observedTunables)
      if (t == term && c == constant)
        return true;
    return false;
  }
  /// Whether the program carries the derivative of the energy in the
  /// tunables (D230, docs/python-gradient.md), and the
  /// declarations that it differentiates, in the order of the tunables.
  bool tunableGradient = false;
  /// Whether the program has only the terms that a tunable enters
  /// (D243, docs/python-frames.md): the program of a
  /// frame evaluator of the dependent terms, which takes no steps of a
  /// trajectory. No key of the control file sets it.
  bool dependentTerms = false;
  /// Internal form of the frames entry (#138 PR 1). No control-file key
  /// sets it; the batch caller selects DeviceBatch when its entry exists.
  enum class FrameMode { Host, DeviceBatch };
  FrameMode frameMode = FrameMode::Host;
  /// Immutable resolved metadata for the internal device batch entry.
  /// Theta itself is a device boundary input, never stored here.
  std::shared_ptr<const model::TunableSet> frameBatchTunables;
  /// Whether the entry of the program of segments is a loop over frames
  /// (D251, docs/python-frames.md): the program of a frame
  /// evaluator, which takes the cell and the positions of a frame at each
  /// boundary and evaluates what the start of a run evaluates, with the
  /// particles in the order of the input whatever `reorder` says. It takes
  /// no steps. No key of the control file sets it.
  bool frames = false;
  /// Select the separate frame product program (#726). Internal only;
  /// no control-file key sets it. Its entry is supplied by the product path.
  bool frameProduct = false;
  /// With frameProduct, the product program also gives the derivative of
  /// the product in the positions, the Hessian-vector product (#771,
  /// D383). Internal only; no control-file key sets it.
  bool frameProductPositions = false;
  /// With frameProduct, the product program gives forward mode in the
  /// tunables instead: the derivative of the energy along directions of
  /// its values and its gradient in the positions (#726,
  /// D389). Internal only; no control-file key sets it.
  bool frameProductDirection = false;
  enum class TunableKind {
    Charge,
    Sigma,
    Epsilon,
    SigmaPair,
    EpsilonPair,
    PairConstant,
    TupleParameter,
    DihedralK
  };
  struct TunableDeclaration {
    std::string name;
    TunableKind kind = TunableKind::Charge;
    /// The index of the term among the pair terms or the tuple terms.
    unsigned termIndex = 0;
    std::string parameter;
  };
  std::vector<TunableDeclaration> tunableDeclarations;
  /// The seeds through which the derivatives in the tables of σ and ε
  /// leave a program as fields of the particles (D230).
  /// The kernel of the Lennard-Jones of `@tunable` takes, for the pair of
  /// the particles i and j of the types a and b, the value of the table
  /// plus d_i w[a, b] + d_j w[b, a], with d a field of zeros and w the
  /// weights of the seed (System::tunableSeedWeights): the derivative of
  /// the energy in d, added over the particles of the type a, is
  /// Σ_b w[a, b] ∂U/∂(table)_ab, the pairs of two particles of one type
  /// counted twice. A seed of a per-type tunable has the derivatives of
  /// the combining rule as its weights, w[a, b] = ∂(table)_ab/∂θ_a, and
  /// its row a gives the site a; a seed of a tunable of the table by pairs
  /// has the weight 1 for one pair of types in each row, and its row gives
  /// that pair, times `scales` (1/2 for a pair of one type), so that as
  /// many seeds are needed as pairs share a type. `sites` holds the site of
  /// each row, or -1.
  struct TunableTableSeed {
    bool sigma = true;
    unsigned tunable = 0;
    std::vector<int64_t> sites;
    std::vector<double> scales;
    /// For a seed of a table by pairs, the type of the other member of the
    /// pair of each row.
    std::vector<int64_t> columns;
  };
  std::vector<TunableTableSeed> tunableTableSeeds;

  bool hasTopology() const {
    return inMemoryTopology || !prmtopFile.empty() || !gromacsTopologyFile.empty() ||
           !charmmStructureFile.empty();
  }
  std::string restartInput;
  /// Set by the driver, not by a key: the run takes the positions,
  /// velocities, and cell of `restartInput`, but evaluates the forces of its
  /// first step, since the checkpoint was written by a run of other physics
  /// or coupling (D172).
  bool restartRecomputes = false;
  /// Set by an embedding front end, not by a key (D196): the
  /// entry takes the counts of its loops as arguments, so that one program
  /// runs any number of steps from any step of the coupling period, and
  /// whether the call begins the run or continues the state that the last
  /// segment left, as a run from `restartInput` continues a checkpoint
  /// (D211).
  bool segments = false;

  // [output] (D149)
  std::string trajectoryFile;
  /// The log in a file, besides the standard output, and the rows of the
  /// log as columns; empty for none.
  std::string logFile;
  /// Optional execution history in JSON Lines (D168).
  std::string manifestFile;
  /// The profile map of the compiled program, in JSON (D398);
  /// empty for none.
  std::string profileMapFile;
  std::string energyFile;
  /// The terms over centers of groups at every energy of the log (D145).
  std::string pullFile;
  /// dH/dλ and the differences of the energy to the other states of
  /// [free_energy] at every energy of the log (D161).
  std::string freeEnergyFile;
  /// The energies of terms given by expressions and their derivatives in
  /// constants of theirs, at every energy of the log (D189): the file and
  /// the columns, from `observe` of each term, the energy of the term and
  /// then its constants, the terms in the order of the file.
  std::string observablesFile;
  struct Observable {
    std::string term;
    /// Empty for the energy of the term.
    std::string constant;
    /// The line of the term in the control file, which orders the columns.
    int64_t line = 0;
  };
  std::vector<Observable> observables;
  /// The columns of the file of `observables`, after the step: the energy
  /// of each term and its derivatives, in kcal/mol and per unit of the
  /// constant.
  std::vector<std::pair<std::string, std::string>> getObservableColumns() const {
    std::vector<std::pair<std::string, std::string>> columns;
    for (const Observable &observable : observables)
      if (observable.constant.empty())
        columns.push_back({observable.term + ".energy", "kcal/mol"});
      else
        columns.push_back({observable.term + ".d_" + observable.constant,
                           "kcal/mol/" + observable.constant});
    return columns;
  }
  /// The format of the trajectory, DCD or XTC (D141).
  TrajectoryFormat trajectoryFormat = TrajectoryFormat::DCD;
  /// `trajectory_precision = "SINGLE"`: a trajectory in H5MD holds its
  /// positions in f32 rather than f64 (D239).
  bool trajectorySingle = false;
  /// `trajectory_strings = "VARIABLE"`: its `unit` attributes are
  /// variable-length strings rather than fixed-length ones.
  bool trajectoryVariableStrings = false;
  std::string restartOutput;

  // [energy]
  double switchDistance = 10.0;
  double cutoffDistance = 12.0;
  /// `coulomb_cutoff`: the real-space cutoff of the Coulomb direct sum of
  /// particle mesh Ewald with the Gaussian kernel, in Å, or 0 for
  /// `cutoff` (D[coulomb-cutoff]). Below `cutoff` the Lennard-Jones keeps
  /// `cutoff`, and β is found at this distance.
  double coulombCutoffDistance = 0.0;
  /// The cutoff of the Coulomb direct sum, in Å.
  double getCoulombCutoff() const {
    return coulombCutoffDistance > 0.0 ? coulombCutoffDistance
                                       : cutoffDistance;
  }
  /// Whether the Coulomb direct sum stops before `cutoff`. A
  /// `coulomb_cutoff` equal to `cutoff` is the run without it, to the bit.
  bool splitsCoulombCutoff() const {
    return coulombCutoffDistance > 0.0 &&
           coulombCutoffDistance < cutoffDistance;
  }
  double pairlistDistance = 13.5;
  /// The reach of the inner list of a dual list (D114), between the cutoff
  /// and `pairlistDistance`; 0 keeps one list.
  double prunedDistance = 0.0;
  /// The interval of the rebuilds of the neighbor structures, in steps, or
  /// 0 for a rebuild when the test of validity at every step fails (the
  /// default). NOT A DEFAULT: at an interval, the structures are not
  /// tested between builds and may miss pairs within the cutoff (D88).
  int64_t rebuildPeriod = 0;
  /// `[execution] step_graph`: LAUNCH, SPANS, GRAPH or AUTO (D439,
  /// D448). The default is SPANS.
  std::string stepGraph = "SPANS";
  /// Whether the control file gave `step_graph`.
  bool stepGraphGiven = false;
  /// Empty when ordinary steps can use graph replay.
  llvm::StringRef stepGraphRefusal(size_t constraints) const;
  /// Empty when the work between host boundaries can be recorded and
  /// replayed as CUDA graphs (SPANS, and GRAPH outside the TOWERS chunks).
  llvm::StringRef spansRefusal() const;
  /// `[execution] term_streams` (D449): `SINGLE`, every
  /// force term on one stream; `RECIPROCAL`, the reciprocal sums of PME on
  /// a second stream beside the direct sum (D87, D429); `TERMS`, the loops
  /// over tuples (bonded terms, exclusion corrections) there as well, with
  /// a force destination of their own.
  std::string termStreams = "SINGLE";
  /// Whether `term_streams` was given (D[choice-planner-record]).
  bool termStreamsGiven = false;
  /// The schedule that the compiler gives the force terms, and why it
  /// differs from `termStreams` where it does (empty otherwise): one
  /// stream on the CPU; `TERMS` keeps the tuples with the pairs in the
  /// deterministic mode, whose sums of forces stay those of one stream.
  std::pair<llvm::StringRef, llvm::StringRef> resolveTermStreams() const;
  /// The record of the choice for the log and the manifest (#952): the
  /// request, the value, the category (a rule), the reason, its inputs,
  /// and whether it changes the rounding of the sum of the forces.
  llvm::json::Object termStreamsRecord() const;
  /// `[execution] coupling_step` (D452): `DEVICE`, the
  /// default, computes the arithmetic of the coupling step on the global
  /// sums of the step on the device, so that a step that writes no output
  /// reads nothing on the host; `HOST`, on the host, after a copy of the
  /// sums, as before.
  std::string couplingStep = "DEVICE";
  bool couplingStepGiven = false;
  /// A simulation of the Python interface, which keeps the coupling step on
  /// the host: its activations and reporters read the bath between them.
  bool pythonSimulation = false;
  /// Where the coupling step runs, and why it runs on the host where the
  /// request was `DEVICE` (empty otherwise).
  std::pair<llvm::StringRef, llvm::StringRef> resolveCouplingStep() const;
  /// The record of the choice for the log and the manifest (#952).
  llvm::json::Object couplingStepRecord() const;
  TowersShape towersShape;
  TowersSetup towersSetup;
  bool towersShapeGiven = false, towersShapeTable = false;
  /// The neighbor structure of the loops over pairs on a device: a row a
  /// particle, or groups of 16 that share a list, each pair once, where the
  /// loops allow it (D89). `Auto` until `resolveNeighborStructure` chooses
  /// one of the two by the target, the mode, and the size of the system
  /// (D261); every program is built from a resolved one.
  NeighborStructure neighborStructure = NeighborStructure::Auto;
  /// What the control file or the model asked for, `neighborStructure`
  /// before it was resolved, and why it was resolved so: words for the
  /// log, the manifest, and `mdir check`.
  NeighborStructure neighborStructureRequested = NeighborStructure::Auto;
  std::string neighborStructureReason;
  /// `[performance] rigid_units`, whether it was given, and its route
  /// once resolved (`resolveRigidUnits`).
  RigidUnits rigidUnits = RigidUnits::Auto;
  bool rigidUnitsGiven = false;
  RigidUnitsRoute rigidUnitsRoute;
  /// Whether `pairlist_distance` and `pruned_distance` were given: under
  /// `AUTO` the groups take their own defaults for those that were not.
  bool pairlistDistanceGiven = false;
  bool prunedDistanceGiven = false;
  /// Whether the run chooses the reaches (D281): "AUTO", or a key
  /// not given where `omittedSkinIsAuto`. The reaches then begin at the
  /// defaults above (D261), and a run long enough on a device measures
  /// candidates and keeps the fastest (`chooseSkins`).
  bool pairlistDistanceAuto = false;
  bool prunedDistanceAuto = false;
  /// Whether a key of a reach that is not given means "AUTO" (asked of the
  /// maintainer on the pull request of D281).
  static constexpr bool omittedSkinIsAuto = true;
  /// Whether a key of a reach was given as "AUTO" (not only left out).
  bool skinsRequested = false;
  /// Where the reaches of the run came from, for the log, the manifest,
  /// and `mdir check`: "given", "default", "rule" (the outer reach of a
  /// short run, D467), "cached", or "measured", and why
  /// (D281).
  std::string skinSource = "given";
  std::string skinReason;
  bool isSkinAuto() const {
    return pairlistDistanceAuto || prunedDistanceAuto;
  }
  /// Where the reach of `pairlist_distance` (`outer`) or of
  /// `pruned_distance` came from: `skinSource` if it is "AUTO", else
  /// "given" or "default".
  std::string getSkinSource(bool outer) const {
    // The rule of short runs sets the outer reach alone.
    if (!outer && prunedDistanceAuto && skinSource == "rule")
      return "default";
    if (outer ? pairlistDistanceAuto : prunedDistanceAuto)
      return skinSource;
    return (outer ? pairlistDistanceGiven : prunedDistanceGiven) ? "given"
                                                                 : "default";
  }
  Truncation truncation = Truncation::Switch;
  std::vector<PairTerm> pairs;
  /// Terms over the triplets centered on each particle (D160):
  /// [[energy.triplet]].
  std::vector<TripletTerm> triplets;
  /// Terms over tuples of the topology given by expressions (D136):
  /// [[energy.bond]], [[energy.angle]], and [[energy.dihedral]].
  std::vector<TupleTerm> tupleTerms;
  /// What the control file asks that its author may not intend, by a code
  /// and a message (D158); the system adds them to its own warnings.
  std::vector<std::pair<std::string, std::string>> warnings;
  /// The values of the file that name a choice, which the reader reads
  /// without regard to case, by the line and the column where each begins,
  /// and the spelling that the reader documents for it: upper case, but
  /// the rules of `mixing`, which are in lower case. The fingerprint
  /// records that spelling, so that a value written in another case is the
  /// same entry (#702); the strings that the reader keeps as written
  /// (names, paths, expressions, selections) are not here.
  std::map<std::pair<uint32_t, uint32_t>, std::string> choiceSpellings;
  /// Terms of the absolute positions of single particles given by
  /// expressions (D148): [[energy.external]].
  std::vector<ExternalTerm> externalTerms;
  /// A learned potential evaluated by an external framework through the
  /// optional plugin of D270 (docs/metatomic-ml1.md):
  /// [[energy.model]]. Its energy, forces, and virial are the model's own
  /// derivatives; MDIR does not differentiate the term.
  struct ModelTerm {
    std::string name;
    /// The loader: "METATOMIC", a TorchScript artifact of metatomic, or
    /// "AOTI", an AOTInductor package of the `nequip` package
    /// (D273).
    std::string backend = "METATOMIC";
    /// The artifact, relative to the control file where read from one.
    std::string path;
    /// The centers per call of the model, 0 for the whole system in one
    /// call; honored only for a model that declares that it is local.
    int64_t centersPerCall = 0;
    /// "DOUBLE" opts staged models into f64 feature and adjoint field
    /// storage in mixed precision (D329); empty is default.
    std::string stageFieldPrecision;
  };
  std::vector<ModelTerm> models;
  /// The models of [[energy.model]] with `backend = "STAGES"`
  /// (D294, docs/ml4-ir.md, Section 8): an MLIR module of
  /// `md.stage` declarations, their batched bodies, and an `md.potential`
  /// of the positions, the cell, and the atomic numbers, which the program
  /// adds to its energy and differentiates.
  std::vector<ModelTerm> stagedModels;
  /// Whether an expression of a term of the topology takes the time `t`
  /// in ps (D145).
  bool usesTime = false;

  // [free_energy] (D161)
  /// Alchemical states: the particles that `couple` selects (a mask, or
  /// none) are decoupled from the rest as `lambda_coulomb` and `lambda_vdw`
  /// go from 0, the system of the topology, to 1, while the interactions
  /// within the selection stay; every component `name` is a parameter
  /// `lambda_name` of the expressions as well. The run samples the state
  /// `state`, from 0.
  struct FreeEnergy {
    std::string couple;
    int64_t state = 0;
    /// The soft-core of the Lennard-Jones of the decoupled pairs,
    /// r_A^6 = alpha sigma^6 lambda^power + r^6 [Beutler1994].
    double softCoreAlpha = 0.5;
    int64_t softCorePower = 1;
    /// The components, `coulomb` and `vdw` first, then the others by name,
    /// each with a value for every state.
    std::vector<std::pair<std::string, std::vector<double>>> lambdas;

    size_t getNumStates() const {
      return lambdas.empty() ? 0 : lambdas.front().second.size();
    }
    /// The selection, the soft-core, and every component at every state,
    /// in one line, which a checkpoint records (D161).
    std::string describe() const {
      std::string text = "couple = \"" + couple + "\"; soft_core = " +
                         std::to_string(softCoreAlpha) + ", " +
                         std::to_string(softCorePower);
      for (const auto &[name, values] : lambdas) {
        text += "; " + name + " =";
        for (double value : values)
          text += " " + std::to_string(value);
      }
      return text;
    }
    /// The value of the component `name` at the state `k`; 0 for a
    /// component that the file does not give.
    double get(llvm::StringRef name, size_t k) const {
      for (const auto &[component, values] : lambdas)
        if (component == name)
          return values[k];
      return 0.0;
    }
  };
  bool hasFreeEnergy = false;
  FreeEnergy freeEnergy;
  /// Whether `name` is the parameter `lambda_<component>` of a component of
  /// [free_energy].
  bool isLambda(llvm::StringRef name) const {
    if (!hasFreeEnergy || !name.starts_with("lambda_"))
      return false;
    for (const auto &[component, values] : freeEnergy.lambdas)
      if (name.drop_front(7) == component)
        return true;
    return false;
  }
  /// Functions of one argument by their values, which every expression may
  /// call (D138): [[energy.function]].
  std::vector<TabulatedFunction> functions;
  /// The parameters of each particle (D165).
  std::vector<ParticleParameter> particleParameters;
  std::vector<ParticleType> types;
  std::vector<PairOverride> overrides;
  /// The correction for the dispersion of a run from a topology.
  /// Particle mesh Ewald for the Coulomb terms of a topology
  /// (docs/pme.md): β in Å⁻¹, or 0 to take it from the tolerance; the
  /// numbers of points of the grid, or 0 to take them from the largest
  /// spacing, in Å; the order of the B-splines; and whether the direct sum
  /// is shifted to 0 at the cutoff.
  bool pme = false;
  double pmeAlpha = 0.0;
  double pmeAlphaTolerance = 1.0e-5;
  int64_t pmeGrid[3] = {0, 0, 0};
  double pmeMaxSpacing = 1.2;
  int64_t pmeOrder = 4;
  /// Whether `max_spacing` and `order` of [pme] were given, for the record
  /// of the automatic choices (D[choice-planner-record]).
  bool pmeSpacingGiven = false, pmeOrderGiven = false;
  int64_t pmeContinuity = 0, pmeBasisTerms = 0;
  std::string pmeWindow;
  bool pmeShift = false;
  /// `[energy] coulomb_constant` (D472): the Coulomb
  /// constant f of every electrostatic term, in kcal Å mol⁻¹ e⁻² as the
  /// control file writes it (`coulombControl`) and in kJ nm mol⁻¹ e⁻² as the
  /// builder takes it (`coulombInternal`). Without the key, or with
  /// "MDIR", both are those of the header (CODATA 2022), bit for bit;
  /// `coulombSource` is "MDIR", "CHARMM", "AMBER", or "NUMBER", and
  /// `coulombGiven` says whether the key was given.
  double coulombControl = physical::coulombControl;
  double coulombInternal = physical::coulomb;
  std::string coulombSource = "MDIR";
  bool coulombGiven = false;
  /// The influence function: that of Essmann et al. times a factor for
  /// each edge that the aliasing of the B-splines sets, as sander has it,
  /// or that of Essmann et al. alone, as GROMACS has it
  /// (docs/pme.md, Section 1.1); or the one optimal for the forces
  /// (D304).
  PMEInfluence pmeInfluence = PMEInfluence::SPME;
  /// The kernel of the splitting and the spreading (D266): the
  /// Gaussian with B-splines, or the prolate spheroidal wave function of
  /// order zero for both, "Ewald summation with prolates" [Liang2026]. For
  /// the prolate kernel `pmeAlphaTolerance` is ε with ψ₀ᶜ(1) = ε; the
  /// bandwidths c of the splitting and c₁ of the window, or 0 to take them
  /// from ε (c₁ from ε/2); `pmeOrder` is the number P of points of the
  /// window along an edge (5 to 8, 6 by default); and `pmeMaxSpacing` 0
  /// takes the spacing of eq. 15 of [Liang2026], π r_c / c.
  PMEKernel pmeKernel = PMEKernel::Gaussian;
  double pmeBandwidth = 0.0;
  double pmeWindowBandwidth = 0.0;
  /// Particle mesh Ewald for the dispersion of the Lennard-Jones of a
  /// topology (D162): the grid sums −c_i c_j / r⁶ with the coefficients
  /// c_i = 2 √ε_i σ_i³ of the types, and the direct terms add c_i c_j
  /// (1 − g(β r)) / r⁶ within the cutoff [Essmann1995, Wennberg2013]. β in
  /// Å⁻¹, or 0 to take it from the tolerance g(β r_c), with g(x) =
  /// exp(−x²) (1 + x² + x⁴/2); the grid, or 0 to take it from the largest
  /// spacing in Å; and the order of the B-splines.
  bool ljpme = false;
  double ljpmeAlpha = 0.0;
  double ljpmeTolerance = 1.0e-3;
  int64_t ljpmeGrid[3] = {0, 0, 0};
  double ljpmeMaxSpacing = 1.2;
  int64_t ljpmeOrder = 4;
  /// The reaction field beyond the cutoff in place of particle mesh Ewald
  /// (D140), with the relative permittivity of the medium beyond it; 0
  /// for a conductor.
  bool reactionField = false;
  double reactionFieldDielectric = 0.0;
  /// Generalized Born (D144, D152): none, the model of Hawkins, Cramer,
  /// and Truhlar, or OBC I or II of Onufriev, Bashford, and Case, with the
  /// relative permittivities of the solvent and the solute, and the energy
  /// per area of the nonpolar term in kcal/mol/Å², 0 for none.
  enum class ImplicitSolvent { None, HCT, OBC1, OBC2 };
  ImplicitSolvent implicitSolvent = ImplicitSolvent::None;
  double solventDielectric = 78.5;
  double soluteDielectric = 1.0;
  double surfaceAreaEnergy = 0.0;
  /// The concentration of a 1:1 salt in mol/L, which screens the solvent
  /// with the Debye length at `temperature`; 0 for none.
  double saltConcentration = 0.0;
  /// The distance in Å beyond which the radii take no descreening, the
  /// integral cut there; 0 for none, all pairs within the cutoff.
  double bornRadiusCutoff = 0.0;
  /// Where the intrinsic radii and the screening factors come from: the
  /// topology (the sections RADII and SCREEN of Amber), or the rules of
  /// mbondi2 by element.
  enum class BornRadii { Topology, MBondi2 };
  BornRadii bornRadii = BornRadii::Topology;

  DispersionCorrection topologyDispersion =
      DispersionCorrection::EnergyPressure;
  /// Whether the control file gives `dispersion_correction`.
  bool topologyDispersionGiven = false;

  // [constraints]
  /// Whether the bonds of hydrogen are constrained (SHAKE, later in M1),
  /// and whether rigid waters are, by SETTLE. `statesFlexible` tells that
  /// the control file says `rigid_water = false`, which a topology of
  /// GROMACS with SETTLE needs to run flexible.
  bool rigidBonds = false;
  /// Use a checked quadratic solution for isolated one-bond groups.
  bool analyticBonds = false;
  bool fastWater = false;
  bool statesFlexible = false;
  /// The residues of an Amber or CHARMM topology that SETTLE constrains
  /// (D63); empty, those of the format: WAT for Amber, TIP3 for CHARMM.
  std::vector<std::string> settleResidues;

  // [minimize], in place of [dynamics]: steepest descent over `numSteps`
  // steps, the first of which moves no particle farther than
  // `minimizeStep`, in Å. The energies are written every `energyPeriod`
  // steps, a frame every `framePeriod`, and a checkpoint at the end.
  // With `minimizeTolerance` > 0, in kcal/mol/Å, it ends at the first row
  // of the energies whose largest force (without its parts along the
  // constraints) is below it (D219).
  bool minimize = false;
  double minimizeStep = 0.1;
  double minimizeTolerance = 0.0;
  /// The longest step of steepest descent, in Å (D260).
  static constexpr double minimizeStepCap = 0.1;
  /// The shortest, in Å: a step that has shrunk below it, at a row of the
  /// energies, ends the minimization (D274): 10⁻⁶ of the
  /// cap below double precision, 10⁻⁷ Å, under the spacing of f32 at 1 Å
  /// (1.2 × 10⁻⁷ Å) in which the terms take the positions, and 10⁻¹⁰ in
  /// double, 10⁻¹¹ Å, below the shortest step of a trial still taken on
  /// the dipeptide of D65 with a plain cutoff, 1.8 × 10⁻¹⁰ Å (the
  /// measurements are in decisions.md).
  double getMinimizeStepFloor() const {
    return minimizeStepCap * (precision == Precision::Double ? 1e-10 : 1e-6);
  }

  // [dynamics]
  Integrator integrator = Integrator::VelocityVerlet;
  double timestep = 0.001;
  int64_t numSteps = 100;
  int64_t energyPeriod = 10;
  int64_t framePeriod = 0;
  int64_t checkpointPeriod = 0;
  /// The interval of the removal of the motion of the center of mass, and
  /// of the thermostat, in steps; 0 for none.
  int64_t comPeriod = 0;
  int64_t thermostatPeriod = 0;
  uint64_t seed = 314159;

  // [ensemble]
  double temperature = 298.15;
  /// Stochastic velocity rescaling (Bussi, Donadio, and Parrinello 2007) at
  /// `temperature` with the time constant `tauT`, in ps; or Langevin
  /// dynamics with the friction `friction`, in 1/ps, by the middle scheme
  /// (Zhang et al. 2019; D135).
  bool thermostat = false;
  ThermostatMethod thermostatMethod = ThermostatMethod::VRescale;
  double tauT = 1.0;
  double friction = 0.0;
  bool isLangevin() const {
    return thermostat && thermostatMethod == ThermostatMethod::Langevin;
  }
  /// Brownian dynamics (D163b), with the friction `friction` of [dynamics]
  /// in 1/ps and no [thermostat].
  bool isBrownian() const { return integrator == Integrator::Brownian; }
  /// A Nose-Hoover chain of `chainLength` thermostats (Martyna, Klein, and
  /// Tuckerman 1992; D163a) with the period `tauT`, in ps.
  int64_t chainLength = 3;
  bool isNoseHoover() const {
    return thermostat && thermostatMethod == ThermostatMethod::NoseHoover;
  }
  /// Stochastic cell rescaling (Bernetti and Bussi 2020), isotropic, at
  /// `pressure` in atm with the time constant `tauP` in ps and the
  /// isothermal compressibility `compressibility` in 1/atm.
  bool barostat = false;
  double pressure = 1.0;
  double tauP = 5.0;
  double compressibility = 4.5e-5 * 1.01325;
  /// Semi-isotropic coupling (D119): x and y scale together, by the strain
  /// of the area from the mean of their pressures, and z by its own, eqs.
  /// (9a) and (9b) of [Bernetti2020] with independent noises. The
  /// compressibility of z `compressibilityZ` in 1/atm (0 keeps the height),
  /// and the tension `surfaceTension` in dyn/cm of each of `surfaces`
  /// surfaces normal to z.
  bool semiIsotropic = false;
  /// Anisotropic coupling (D163c): each axis scales by its own strain, from
  /// its own pressure and noise, with the compressibility of the axis in
  /// `compressibilities`, 1/atm (0 keeps the axis).
  bool anisotropic = false;
  double compressibilities[3] = {4.5e-5 * 1.01325, 4.5e-5 * 1.01325,
                                 4.5e-5 * 1.01325};
  double compressibilityZ = 4.5e-5 * 1.01325;
  double surfaceTension = 0.0;
  int64_t surfaces = 2;
  /// How the barostat integrates a scaling (D77, D92): within the drift of
  /// the last step of a period, the integrator of Trotter type of
  /// [Bernetti2020], with the energy of the scaling from the virials before
  /// and after it; exactly, at the end of the period, from the potential
  /// energy of the scaled positions, whose forces the next step then takes;
  /// or to first order in the strain from the virial, keeping the forces of
  /// the positions before the scaling, as GROMACS does. The Trotter type may
  /// count its energy from the virial before the scaling only, to first
  /// order, and skip the virial of the step that scales. `Auto`, the
  /// default, takes the Trotter type where the gain of the bonds that are
  /// not constrained is below its limit, and the exact one above it
  /// (D469).
  BarostatWork barostatWork = BarostatWork::Auto;
  /// What the control file or the model asked for, and the estimate that
  /// resolved `Auto` (D469).
  BarostatWork barostatWorkRequested = BarostatWork::Auto;
  BarostatWorkChoice barostatWorkChoice;
  /// The record of the choice for the log and the manifest (#952).
  llvm::json::Object barostatWorkRecord() const;
  int64_t barostatPeriod = 0;

  /// The period of the schedule's closing steps, N_g: the greatest common
  /// divisor of the intervals of the thermostat, the barostat, and the
  /// removal of the motion of the center of mass that are not 0, or 0 if
  /// none acts. Where the three are equal it is their interval
  /// (D479).
  int64_t getCouplingPeriod() const {
    int64_t period = 0;
    for (int64_t interval : {thermostatPeriod, barostatPeriod, comPeriod})
      if (interval > 0)
        period = std::gcd(period, interval);
    return period;
  }
  /// The least common multiple of the intervals that are not 0, N_L: the
  /// steps after which the pattern of the couplings repeats.
  int64_t getCouplingCycle() const {
    int64_t cycle = 0;
    for (int64_t interval : {thermostatPeriod, barostatPeriod, comPeriod})
      if (interval > 0)
        cycle = cycle ? std::lcm(cycle, interval) : interval;
    return cycle;
  }
  /// Whether two of the intervals that are not 0 differ, so that a closing
  /// step may take only some of the couplings.
  bool couplingIntervalsDiffer() const {
    int64_t period = getCouplingPeriod();
    for (int64_t interval : {thermostatPeriod, barostatPeriod, comPeriod})
      if (interval > 0 && interval != period)
        return true;
    return false;
  }
  /// The steps between the energies that the run computes: those of the
  /// log, or those of the frames if they are more frequent, of which the
  /// log then shows every energyPeriod / framePeriod-th.
  int64_t getEnergyLoopPeriod() const {
    if (framePeriod > 0 && energyPeriod > 0 && framePeriod < energyPeriod)
      return framePeriod;
    return energyPeriod;
  }

  // [[restraints]]
  /// A harmonic restraint of the particles that `selection` selects (a mask
  /// of Amber, selectParticles) to their positions in the file of
  /// coordinates: `k |x − x_ref|²` each, with k in kJ/mol/nm². The control
  /// file gives k in kcal/mol/Å²; it is converted where the file is read.
  struct Restraint {
    std::string selection;
    double forceConstant = 0.0;
    ReferenceScaling scaling = ReferenceScaling::Center;
  };
  std::vector<Restraint> restraints;

  // [boundary]
  /// Whether the cell is periodic. Without one (`type = "NONE"`, D142) the
  /// run takes a cell around the particles that no image reaches.
  bool periodic = true;
  /// The edges of the cell, and for a run from CHARMM's files its angles
  /// α, β, γ in degrees, 90 for a rectangular cell.
  double box[3] = {0.0, 0.0, 0.0};
  double angles[3] = {90.0, 90.0, 90.0};

  // [execution]
  Target target = Target::CPU;
  int64_t threads = 1;
  Precision precision = Precision::Double;
  /// The number of neighbors that a neighbor structure holds per particle
  /// at first, or 0 for an estimate from the density; builds make room for
  /// more.
  int64_t neighborWidth = 0;
  /// Whether kernels are rewritten in ways that change rounding.
  bool fastMath = true;
  /// Whether the particles are put in the order of their positions.
  bool reorder = true;
  /// `[execution] unit_order` (D483): `AUTO`, `ON`, or `OFF`.
  /// With `ON` the members of each unit follow one another in the state
  /// (UnitOrder.h); `AUTO` takes it unless `spatial_order = false`.
  std::string unitOrder = "AUTO";
  /// Whether every sum is added in an order that the threads do not decide,
  /// so that a run gives the same bits on the same binary and hardware
  /// (D84).
  bool deterministic = false;

  // [distribute] (D447): the CPU velocity Verlet loop over
  // spatial domains. Empty without the table, which selects the ordinary
  // driver.
  struct Distribution {
    /// The divisions of the cell along x, y, and z, given or chosen.
    std::array<int64_t, 3> grid{1, 1, 1};
    /// Which keys the file gives, for the sources the log reports.
    bool gridGiven = false, transportGiven = false, traversalGiven = false;
    /// A count of domains whose factor grid the cell chooses, or 0.
    int64_t domains = 0;
    std::string traversal = "directed";
    std::string transport = "local";
  };
  std::optional<Distribution> distribution;
};

/// Reads the control file `path`. Paths of files in it are relative to the
/// directory of the control file.
llvm::Expected<Control> readControl(llvm::StringRef path);
/// As readControl(path); where [distribute] itself refuses the run, also
/// stores in `refusedDistribution` what was read before the refusal (the
/// paths of the log and the manifest that record it). An error elsewhere in
/// the file leaves it untouched.
llvm::Expected<Control> readControl(llvm::StringRef path,
                                    Control *refusedDistribution);

/// Validate and resolve cross-field options without parsing a file.
llvm::Error validateControl(Control &control, llvm::StringRef context);

/// β of the Gaussian kernel of particle mesh Ewald, in nm⁻¹: `beta` of
/// [pme], or the β with erfc(β r_c) = `tolerance` at the Coulomb cutoff
/// r_c, by bisection in nm (docs/pme.md, Section 4). `cutoff` (Å), if not
/// 0, stands for the Coulomb cutoff.
double getEwaldBeta(const Control &control, double cutoff = 0.0);
/// `[energy] coulomb_constant` (D472): sets the constant of
/// `control` to the preset `name` ("MDIR", "CHARMM", or "AMBER", without
/// regard to case), and returns false for another name.
bool setCoulombPreset(Control &control, llvm::StringRef name);
/// Sets the constant of `control` to a number, in kcal Å mol⁻¹ e⁻²
/// (`kcalAngstrom`) or in kJ nm mol⁻¹ e⁻² (`!kcalAngstrom`), positive and
/// finite.
void setCoulombNumber(Control &control, double value, bool kcalAngstrom);
llvm::Error resolveControlCoupling(Control &control, llvm::StringRef context);

/// A control file with every keyword of M0 and its default.
std::string getControlTemplate();

/// A control file for a run from an Amber topology, with every keyword that
/// such a run takes: particle mesh Ewald, constraints, the ensembles, a
/// minimization, and restraints.
std::string getAmberControlTemplate();

/// A stage of the standard pipeline from examples/ala3, with placeholder
/// input paths: minimize, nvt, npt, or production. Empty for an unknown kind.
std::string getPipelineControlTemplate(llvm::StringRef kind);

} // namespace driver
} // namespace mdir

#endif // MDIR_DRIVER_CONTROL_H
