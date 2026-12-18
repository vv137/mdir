// Native object model shared by the Python and control-file front ends.
#ifndef MDIR_DRIVER_MODEL_H
#define MDIR_DRIVER_MODEL_H
#include "mdir/Driver/Builder.h"
#include "mdir/Driver/Cell.h"
#include "mdir/Driver/Checkpoint.h"
#include <optional>
#include <set>
namespace mdir {
namespace model {

/// Bindings map these categories to Python InputError and UnsupportedError.
class ModelError : public llvm::ErrorInfo<ModelError> {
public:
  static char ID;
  enum Kind { Input, Unsupported };
  ModelError(Kind kind, std::string message) : kind(kind), message(std::move(message)) {}
  void log(llvm::raw_ostream &os) const override { os << message; }
  std::error_code convertToErrorCode() const override {
    return llvm::inconvertibleErrorCode();
  }
  Kind kind;
  std::string message;
};
enum class Format { Amber, Gromacs, Charmm };
enum class Electrostatics { Cutoff, PME };
/// The `[energy] coulomb_modifier` of the control file: whether the
/// real-space Coulomb term of PME is shifted to zero at the cutoff
/// (Control::pmeShift; D205).
enum class CoulombModifier { None, PotentialShift };
enum class EnsembleKind { NVE, NVT, NPT };
/// The `[pme] influence` of the control file: the influence function of
/// smooth PME, the one that is optimal for the splines of the grid
/// (D134), or the one optimal for the forces (D304).
enum class PMEInfluence { SPME, Optimal, P3M };
/// The `[barostat] coupling` of the control file: one strain for the three
/// axes; x and y together and z by its own (D119); or each axis by its own
/// (D163c).
enum class BarostatCoupling { Isotropic, SemiIsotropic, Anisotropic };

/// A tunable parameter (D213, docs/python-tunable.md): a
/// vector θ of M entries and a map from the sites of `parameter` to them.
/// `parameter` is "charge" (sites: the particles), "sigma" or "epsilon"
/// (the Lennard-Jones types, with the combining rule), "sigma_pair" or
/// "epsilon_pair" (the unordered pairs of types, the flat upper triangle:
/// (a, b) with a <= b is the site a T - a (a - 1) / 2 + b - a), or, with
/// `term`, a constant of that pair term (one site) or a parameter of that
/// tuple term (its tuples). `map` has an entry for each site, the entry of θ it takes
/// or -1 to keep its value; empty, each site is an entry of its own.
/// `values` are the initial θ; empty, those of the model.
/// `dihedral_k` selects the full periodic-dihedral rows, with improper rows
/// fixed; an omitted map assigns dense entries to proper rows only.
struct Tunable {
  std::string name, parameter, term;
  std::vector<int64_t> map;
  std::vector<double> values;
  /// Distinguish explicit empty arrays from omitted maps/values at the boundary.
  bool mapProvided = false, valuesProvided = false;
  /// The rule of σ of a pair of types: Arithmetic (Lorentz) or Geometric.
  driver::Mixing mixing = driver::Mixing::Arithmetic;
};
/// The tunables of a prepared model, resolved against it.
struct TunableSet {
  struct Entry {
    enum Kind {
      Charge,
      Sigma,
      Epsilon,
      SigmaPair,
      EpsilonPair,
      PairConstant,
      TupleParameter,
      DihedralK
    };
    std::string name, parameter, term;
    Kind kind = Charge;
    /// The index of the term among the pair terms of the control or the
    /// tuple terms of the topology.
    unsigned termIndex = 0;
    /// One entry per site, -1 for a site that keeps its value.
    std::vector<int64_t> map;
    size_t entries = 0;
    driver::Mixing mixing = driver::Mixing::Arithmetic;
    /// The unit of the values, for messages and the plan.
    std::string unit;
  };
  std::vector<Entry> tunables;
  /// The values of each tunable, in MD units.
  std::vector<std::vector<double>> values;
  /// σ and ε of each type as the model gives them, which a type that a map
  /// leaves out keeps.
  std::vector<double> typeSigma, typeEpsilon;
  /// For each pair of types (`a * T + b`), whether its σ and ε are an
  /// override of the combining rule in the model (an NBFIX), which keeps
  /// its values when per-type σ or ε are tunable, unless a tunable of the
  /// table by pairs takes it.
  std::vector<bool> fixedPairs;
  /// Whether each pair term's tail is in the correction for the
  /// dispersion at the values of the compile (D209), which an update keeps.
  std::vector<bool> pairTails;
  bool empty() const { return tunables.empty(); }
  /// The place of the tunable `name`, or -1.
  int find(llvm::StringRef name) const {
    for (size_t k = 0; k != tunables.size(); ++k)
      if (tunables[k].name == name)
        return static_cast<int>(k);
    return -1;
  }
};

/// Input order, nm and nm/ps. Empty velocities stay absent until execution.
struct InitialState {
  std::vector<double> positions, velocities;
  driver::Cell cell;
};
/// Physics only; topology coordinate/cell fields must remain empty/zero.
/// These are value objects. A prepared run takes a deep copy.
struct System {
  driver::Topology topology;
  Format format = Format::Amber;
  bool periodic = true;
  double cutoff = 1.2;
  /// The reach of the neighbor structures and where a switch begins, nm.
  /// Not given, they are what the control file takes without their keys
  /// (D248): 0.15 nm beyond the cutoff, and the cutoff.
  std::optional<double> pairlistDistance, switchDistance;
  double getPairlistDistance() const {
    return pairlistDistance.value_or((cutoff / driver::units::length + 1.5) * driver::units::length);
  }
  double getSwitchDistance() const { return switchDistance.value_or(cutoff); }
  /// The cutoff of the Coulomb direct sum of PME, `[energy]
  /// coulomb_cutoff` (D[coulomb-cutoff]), in nm; not given, the cutoff.
  std::optional<double> coulombCutoff;
  double getCoulombCutoff() const { return coulombCutoff.value_or(cutoff); }
  /// The reach of the inner list of a dual list, `[energy] pruned_distance`
  /// (D114), in nm, between the cutoff and the pairlist distance; 0, the
  /// default, keeps one list. It needs the groups
  /// (Execution::neighborStructure), as in the control file
  /// (D245). Under `NeighborStructure.Auto`, 0 is a key not given: groups
  /// that are chosen take their own reaches for this and an absent
  /// `pairlistDistance` (D261).
  double prunedDistance = 0.0;
  /// `mdir.Auto` for `pairlistDistance` or `prunedDistance`, as "AUTO" of
  /// the control file (D281): the defaults above, or the reaches
  /// that an earlier run of the same key chose and cached.
  bool pairlistDistanceAuto = false, prunedDistanceAuto = false;
  /// A plain cutoff, as the control file without `lennard_jones_modifier`
  /// (D248).
  driver::Truncation truncation = driver::Truncation::None;
  Electrostatics electrostatics = Electrostatics::Cutoff;
  /// For PME only; as the control file, none by default.
  CoulombModifier coulombModifier = CoulombModifier::None;
  /// `[energy] coulomb_constant` (D472): a preset,
  /// "MDIR" (the default), "CHARMM", or "AMBER", or, where
  /// `coulombPreset` is empty, the number `coulombConstant` in
  /// kJ nm mol⁻¹ e⁻².
  std::string coulombPreset = "MDIR";
  double coulombConstant = 0.0;
  /// The correction for the dispersion beyond the cutoff, as
  /// `[energy] dispersion_correction` (D209). `dispersionGiven` says
  /// whether it was set, as whether the control file gives the key
  /// (D222): a pair term whose tail diverges is refused
  /// when it was, and left out with the warning `pair_tail_left_out` when
  /// not; without a periodic cell the default is off.
  driver::DispersionCorrection dispersion = driver::DispersionCorrection::EnergyPressure;
  bool dispersionGiven = false;
  double pmeAlpha = 0, pmeTolerance = 1.e-5, pmeSpacing = 0.12;
  std::array<int64_t, 3> pmeGrid = {0,0,0};
  /// The order of the B-splines: 4, 6, or 8, as `[pme] order`.
  int64_t pmeOrder = 4;
  int64_t pmeContinuity = 0, pmeBasisTerms = 0;
  std::string pmeWindow;
  /// `[pme] influence` (D134; D246).
  PMEInfluence pmeInfluence = PMEInfluence::SPME;
  /// `[pme] kernel`, `bandwidth`, and `window_bandwidth` (D266):
  /// the Gaussian or the prolate kernel, and c and c₁ of the prolate one,
  /// 0 to take them from the tolerance. `pmeOrderGiven` and
  /// `pmeSpacingGiven` say whether `pme_order` and `pme_spacing` were
  /// set: the prolate kernel takes 6 points and the spacing of its
  /// bandwidth where they were not, as the control file does.
  driver::PMEKernel pmeKernel = driver::PMEKernel::Gaussian;
  double pmeBandwidth = 0, pmeWindowBandwidth = 0;
  bool pmeOrderGiven = false, pmeSpacingGiven = false;
  /// `[constraints] analytic_bonds`: a group of SHAKE of one bond is
  /// projected in closed form (D246).
  bool analyticBonds = false;
  bool rigidHydrogenBonds = false, rigidWater = false;
  /// Explicitly permit flexible water when importing GROMACS SETTLE.
  bool flexibleWater = false;
  std::vector<std::string> waterResidues;
  /// Expressions yield kJ/mol, r is nm, theta radians. Pair terms in this
  /// subset accept constants only; tuple parameters have one value/tuple.
  /// A pair term's `dispersion`, when `dispersionGiven`, is that of its
  /// `dispersion_correction`: None leaves it out of the correction, and
  /// EnergyPressure asks for its tail (D209, D222).
  std::vector<driver::PairTerm> pairTerms;
  std::vector<driver::TupleTerm> tupleTerms;
  /// Terms of the absolute positions, `[[energy.external]]` of the control
  /// file (D148, D233): expressions in x, y, z (nm) and the
  /// charge q, in kJ/mol, over the particles of a mask or given by their
  /// indices, with constants only; under a barostat each says how it
  /// follows the cell (D154).
  std::vector<driver::ExternalTerm> externalTerms;
  /// Learned potentials, `[[energy.model]]` of the control file
  /// (D270): evaluated by the external framework through
  /// the optional plugin, on a GPU; the path is taken as given, relative
  /// to the working directory.
  std::vector<driver::Control::ModelTerm> models;
  /// One `[[restraints]]` table (D74, D124), with its constant in
  /// kJ/mol/nm^2 (D198).
  struct Restraint {
    std::string selection;
    double forceConstant = 0;
    driver::ReferenceScaling scaling = driver::ReferenceScaling::Center;
  };
  std::vector<Restraint> restraints;
  /// The reference of the restraints, (N, 3) nm in input order, the
  /// coordinates file of the control file; empty: the positions of the
  /// initial state that is prepared.
  std::vector<double> restraintReference;
  /// The tunable parameters (D213).
  std::vector<Tunable> tunables;
  /// Whether the program carries the derivative of the energy in the
  /// tunables (D230).
  bool tunableGradient = false;
  /// The entry of the files of the topology in the fingerprint, as
  /// `mdir run` makes it from their contents (D172); empty for a topology
  /// that no file gave.
  std::string topologyFilesHash;
};
struct LoadedData {
  driver::Topology topology;
  Format format;
  /// Files actually read, including active includes, and their owned bytes.
  std::vector<std::pair<std::string, std::string>> sources;
  /// See System::topologyFilesHash.
  std::string topologyFilesHash;
  System makeSystem() const;
  InitialState makeState() const;
};
llvm::Expected<LoadedData> loadAmber(llvm::StringRef topology, llvm::StringRef coordinates);
llvm::Expected<LoadedData> loadGromacs(llvm::StringRef topology, llvm::StringRef coordinates,
                                     llvm::ArrayRef<std::string> includes = {},
                                     llvm::ArrayRef<std::string> defines = {});
/// CHARMM CRD has no cell. Supply a reduced cell in nm for periodic input;
/// positions are rotated from the symmetric frame exactly as in the CLI.
/// A zero cell means nonperiodic input, with no rotation.
llvm::Expected<LoadedData> loadCharmm(llvm::StringRef structure,
                                    llvm::StringRef coordinates,
                                    llvm::ArrayRef<std::string> parameters,
                                    const driver::Cell &cell = {});
struct Integrator {
  /// `[dynamics] integrator`; Brownian dynamics (D163b;
  /// D249) takes `friction` and `EnsembleKind::NVT`,
  /// whose temperature is that of the bath, and no thermostat.
  driver::Integrator method = driver::Integrator::VelocityVerlet;
  /// `[dynamics] friction`, in 1/ps: of Brownian dynamics, which needs it,
  /// and of no other integrator (the friction of Langevin dynamics is
  /// Ensemble::friction, as that of `[thermostat]`).
  std::optional<double> friction;
  double timestep = 0.001;
  bool minimize = false;
  double minimizeStep = 0.01;
};
struct Ensemble {
  EnsembleKind kind = EnsembleKind::NVE;
  double temperature = 298.15, tauT = 1.0;
  /// `[thermostat] method` of the control file, for NVT and NPT: stochastic
  /// velocity rescaling, Langevin dynamics by the middle scheme (D135), or
  /// a Nose-Hoover chain (D163a; D249). The control file
  /// has no default; the model keeps the velocity rescaling that
  /// `EnsembleKind` implied before the field.
  driver::ThermostatMethod thermostat = driver::ThermostatMethod::VRescale;
  /// `[thermostat] friction`, in 1/ps: of Langevin dynamics, which needs
  /// it, and of no other thermostat.
  std::optional<double> friction;
  /// `[thermostat] chain_length`: the thermostats of a Nose-Hoover chain,
  /// at least 1; of no other thermostat.
  int64_t chainLength = 3;
  double pressure = 1.01325, tauP = 5.0, compressibility = 4.5e-5;
  /// `[barostat] coupling` and `work` of the control file, with its
  /// defaults (D77, D92, D119, D163c; D247).
  BarostatCoupling barostatCoupling = BarostatCoupling::Isotropic;
  driver::BarostatWork barostatWork = driver::BarostatWork::Auto;
  /// The compressibility of each axis, 1/bar, for the anisotropic coupling
  /// (0 keeps the axis); empty: `compressibility` for every axis. The
  /// three numbers of `[barostat] compressibility`.
  std::vector<double> compressibilities;
  /// The keys of the semi-isotropic coupling (D119): the compressibility
  /// of z in 1/bar (0 keeps the height; not given: `compressibility`),
  /// the tension of each surface normal to z in bar nm, and the number of
  /// such surfaces.
  std::optional<double> compressibilityZ;
  double surfaceTension = 0.0;
  int64_t surfaces = 2;
  /// `[thermostat] interval`, in steps. Not given, it is what the control
  /// file takes without the key (D249): `comPeriod` where
  /// that is given and not 0, else 10; under Langevin dynamics, which acts
  /// in every step, 10 with a barostat and 0, no period, without one.
  std::optional<int64_t> couplingPeriod;
  /// The steps between removals of the motion of the center of mass. Not
  /// given, it is what the control file takes without
  /// `center_of_mass_interval` (D248): with a thermostat its
  /// interval, without one never.
  std::optional<int64_t> comPeriod;
  uint64_t seed = 314159;
};
struct Execution {
  driver::Target target = driver::Target::CPU;
  driver::Precision precision = driver::Precision::Double;
  /// Logical device under CUDA_VISIBLE_DEVICES, resolved by the next service.
  int64_t device = 0;
  int64_t threads = 1;
  bool deterministic = false, reorder = true, fastMath = true;
  /// The neighbors that a neighbor structure holds per particle at first,
  /// `[execution] neighbor_capacity`; 0 estimates it from the start
  /// (D227).
  int64_t neighborCapacity = 0;
  /// `[execution] neighbor_structure`: the neighbor matrix, or groups of 16
  /// that share a list, each pair once, for the loops that allow them
  /// (D89); on a device, and not in the deterministic mode
  /// (D245). `Auto`, the default, chooses by the target, the mode, and the
  /// size of the system as the control file does (D261).
  std::string stepGraph = "LAUNCH";
  /// `[execution] term_streams` (D449): SINGLE, RECIPROCAL
  /// or TERMS, as the control file's.
  std::string termStreams = "SINGLE";
  /// `[execution] unit_order` (D483): AUTO, ON or OFF, as the
  /// control file's.
  std::string unitOrder = "AUTO";
  driver::NeighborStructure neighborStructure = driver::NeighborStructure::Auto;
  /// `[execution] towers_shape`: AUTO, or an inline table of pins.
  std::optional<driver::TowersShapeTable> towersShape;
  /// `[performance] rigid_units` (D424): the pairs of the
  /// rigid kinds of D403 by units, resolved as the control file's.
  driver::RigidUnits rigidUnits = driver::RigidUnits::Auto;
};
/// A temporary fixed schedule for shared-builder parity. No runtime ownership,
/// JIT, output writers or public Python simulation is implemented here.
struct Schedule { int64_t steps = 100, energyPeriod = 10; };
struct PreparedModel {
  Execution execution;
  driver::Control control;
  driver::System system;
  /// The tunables, whose values `control` and `system` hold.
  TunableSet tunables;
  /// What defined the model, which its checkpoints record
  /// (D223); empty if the front end gave none.
  driver::Fingerprint fingerprint;
  llvm::Expected<driver::Program> build() const;
};
/// Resolves the tunables of `model` against its prepared `control` and
/// `system`, and puts their initial values into them (D213).
llvm::Expected<TunableSet> resolveTunables(const System &model,
                                           driver::Control &control,
                                           driver::System &system);
/// Puts the values `values` of the tunables `set` into `control` and
/// `system` (a copy of the topology), and collects the tails of the pair
/// terms anew; an InputError if a value is not allowed or a pair term's
/// tail enters or leaves the correction for the dispersion
/// (D213).
llvm::Error applyTunables(const TunableSet &set,
                          const std::vector<std::vector<double>> &values,
                          driver::Control &control, driver::System &system);
/// The same into a topology that `system` alone holds, without a copy of
/// it (D254). The sites that it writes are those of the
/// declarations, whatever the values: every site of every tunable, the
/// table of the pairs of types that the combining rule or a tunable of the
/// table gives, the weights of the seeds, and the tails. So the values that
/// `control` and `system` held in those sites before do not matter, and what
/// they hold after is what `applyTunables` gives from the model of the
/// compile.
llvm::Error applyTunablesInPlace(const TunableSet &set,
                                 const std::vector<std::vector<double>> &values,
                                 driver::Control &control,
                                 driver::System &system);
/// Writes a number that is not one into every site that `applyTunablesInPlace`
/// writes, by the same code, and leaves the tails as they are: the model
/// then holds no value of a tunable, and what a build makes from it without
/// such a number does not depend on any (driver::keepArraysOf,
/// D256).
void poisonTunables(const TunableSet &set, driver::Control &control,
                    driver::System &system);
/// Checks new values of the tunables `set`: one array of the right shape
/// for each, finite, σ and ε not negative.
llvm::Error checkTunableValues(const TunableSet &set,
                               const std::vector<std::vector<double>> &values);
/// The settings of a model that its front end gave explicitly, by the
/// names of their Python attributes (D223).
struct GivenSettings {
  std::set<std::string> system, integrator, ensemble, execution;
};
/// The fingerprint of a prepared model (D172, D223,
/// docs/python-checkpoints.md): the entries that the control file of the
/// same model writes, with their names, units, and text, for the settings
/// given explicitly and those whose value differs from what the control
/// file takes when it leaves the key out; the hashes of the files of the
/// topology, of the masses, and of the reference of the restraints; and
/// entries of their own for what has no key (custom terms, tunables).
driver::Fingerprint getFingerprint(const System &system,
                                   const Integrator &integrator,
                                   const Ensemble &ensemble,
                                   const Execution &execution,
                                   const GivenSettings &given,
                                   const PreparedModel &prepared);
/// The text of the declarations of the tunables of a model, which a
/// checkpoint records and a continuation compares.
std::string describeTunables(const TunableSet &set);
llvm::Expected<PreparedModel> prepare(const System &, const InitialState &,
                                     const Integrator &, const Ensemble &,
                                     const Execution &, const Schedule &);
/// A copy of `state` with the velocities that `mdir run` draws for the same
/// system, temperature (K), and seed: `system` is prepared as `prepare`
/// prepares it (NVE at `temperature`), then driver::assignVelocities draws.
llvm::Expected<InitialState> drawVelocities(const System &system,
                                            const InitialState &state,
                                            double temperature, uint64_t seed);
} // namespace model
} // namespace mdir
#endif
