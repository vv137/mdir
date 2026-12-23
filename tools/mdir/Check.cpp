// `mdir check`: reads the input of a run and prints what it describes,
// without compiling anything.

#include "Commands.h"
#include "mdir/Compiler/CompileCache.h"
#include "mdir/Compiler/Skins.h"
#include "mdir/Compiler/TowersShape.h"
#include "Manifest.h"

#include "mdir/Driver/Cell.h"
#include "mdir/Driver/Checkpoint.h"
#include "mdir/Driver/Control.h"
#include "mdir/Driver/Influence.h"
#include "mdir/Driver/Output.h"
#include "mdir/Driver/RigidGroups.h"
#include "mdir/Driver/RigidUnits.h"
#include "mdir/Driver/System.h"
#include "mdir/Driver/UnitOrder.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <vector>

using namespace mdir::driver;

static void printJSON(llvm::json::Object report) {
  llvm::outs() << llvm::formatv("{0:2}", llvm::json::Value(std::move(report)))
               << "\n";
}

static int fail(llvm::Error error, bool json) {
  std::string message = llvm::toString(std::move(error));
  if (json)
    printJSON(llvm::json::Object{{"schema_version", 1}, {"ok", false},
                                {"errors", llvm::json::Array{message}},
                                {"warnings", llvm::json::Array{}},
                                {"notes", llvm::json::Array{}}});
  else
    llvm::errs() << "mdir: " << message << "\n";
  return 1;
}

static const char *getName(Integrator integrator) {
  return integrator == Integrator::Leapfrog   ? "LEAPFROG"
         : integrator == Integrator::Brownian ? "BROWNIAN"
                                              : "VELOCITY_VERLET";
}

static const char *getName(Precision precision) {
  switch (precision) {
  case Precision::Single:
    return "single";
  case Precision::Mixed:
    return "mixed";
  case Precision::Double:
    return "double";
  }
  return "";
}

/// The rigid groups of the topology and their kinds, and the molecules
/// that are none, by reason (D403, docs/constraints.md,
/// Section 3). A diagnosis: no run reads it.
static void describeRigidGroups(const Topology &topology) {
  RigidGroups groups = findRigidGroups(topology);
  size_t rigid = 0;
  for (const RigidKind &kind : groups.kinds)
    rigid += kind.getCount();
  std::printf("rigid groups:       %zu of %zu molecules, %zu kind%s\n", rigid,
              groups.molecules, groups.kinds.size(),
              groups.kinds.size() == 1 ? "" : "s");
  auto plural = [](size_t count) { return count == 1 ? "" : "s"; };
  // The text names the most populous kinds; the JSON report has them all.
  const size_t listed = 8;
  for (auto [index, kind] : llvm::enumerate(groups.kinds)) {
    if (index == listed) {
      size_t rest = 0;
      for (size_t k = listed; k != groups.kinds.size(); ++k)
        rest += groups.kinds[k].getCount();
      std::printf("  and %zu more kind%s of %zu molecule%s\n",
                  groups.kinds.size() - listed,
                  plural(groups.kinds.size() - listed), rest, plural(rest));
      break;
    }
    std::printf("  kind %zu: %zu molecule%s of %u particle%s, %zu in the "
                "frame, %zu site%s\n",
                index + 1, kind.getCount(), plural(kind.getCount()), kind.size,
                plural(kind.size), kind.frame.size(), kind.sites.size(),
                plural(kind.sites.size()));
    std::printf("    types:    ");
    for (unsigned type : kind.types)
      std::printf(" %s", topology.typeNames[type].c_str());
    std::printf("\n    charges:  ");
    for (double charge : kind.charges)
      std::printf(" %.6g", charge);
    std::printf(" e\n");
    if (!kind.distances.empty()) {
      std::printf("    frame:    ");
      for (double distance : kind.distances)
        std::printf(" %.6g", distance / units::length);
      std::printf(" Ang\n");
    }
    for (const RigidKind::Site &site : kind.sites) {
      std::printf("    site %u:   ", site.place + 1);
      for (double weight : site.weights)
        std::printf(" %.6g", weight);
      std::printf(" of the frame\n");
    }
    if (kind.scattered)
      std::printf("    %zu not of consecutive particles\n", kind.scattered);
    if (kind.incompleteExclusions)
      std::printf("    %zu with a pair of their own that is not excluded\n",
                  kind.incompleteExclusions);
    if (kind.outsideExclusions)
      std::printf("    %zu with an excluded pair outside the molecule\n",
                  kind.outsideExclusions);
  }
  for (unsigned reason = 0; reason != NumRigidReasons; ++reason)
    if (size_t count = groups.leftOut[reason])
      std::printf("  left out: %zu molecule%s with %s\n", count, plural(count),
                  getRigidReasonText(static_cast<RigidReason>(reason)));
}

/// The same as an object of the JSON report.
static llvm::json::Object makeRigidGroupsJSON(const Topology &topology) {
  using llvm::json::Array;
  using llvm::json::Object;
  RigidGroups groups = findRigidGroups(topology);
  Array kinds;
  for (const RigidKind &kind : groups.kinds) {
    Array frame, types, charges, distances, sites;
    for (unsigned place : kind.frame)
      frame.push_back(place);
    for (unsigned type : kind.types)
      types.push_back(topology.typeNames[type]);
    for (double charge : kind.charges)
      charges.push_back(charge);
    for (double distance : kind.distances)
      distances.push_back(distance / units::length);
    for (const RigidKind::Site &site : kind.sites)
      sites.push_back(Object{{"place", site.place},
                             {"weights", Array(site.weights)}});
    kinds.push_back(Object{
        {"molecules", kind.getCount()},
        {"particles", kind.size},
        {"frame", std::move(frame)},
        {"types", std::move(types)},
        {"charges_e", std::move(charges)},
        {"frame_distances_angstrom", std::move(distances)},
        {"sites", std::move(sites)},
        {"first_particle", kind.members.front()},
        {"scattered", kind.scattered},
        {"incomplete_exclusions", kind.incompleteExclusions},
        {"outside_exclusions", kind.outsideExclusions}});
  }
  Object leftOut;
  for (unsigned reason = 0; reason != NumRigidReasons; ++reason)
    leftOut[getRigidReasonKey(static_cast<RigidReason>(reason))] =
        groups.leftOut[reason];
  return Object{{"molecules", groups.molecules},
                {"kinds", std::move(kinds)},
                {"left_out", std::move(leftOut)}};
}

/// What a topology describes.
static void describeTopology(const Control &control, const System &system) {
  const Topology &topology = *system.topology;
  size_t count = topology.getNumParticles();
  double totalMass = 0.0, totalCharge = 0.0;
  for (size_t i = 0; i != count; ++i) {
    totalMass += topology.masses[i];
    totalCharge += topology.charges[i];
  }
  size_t impropers = 0;
  for (const Topology::Dihedral &dihedral : topology.dihedrals)
    impropers += dihedral.improper;
  size_t hydrogenBonds = 0;
  for (const Topology::Bond &bond : topology.bonds)
    hydrogenBonds += bond.hydrogen;
  double volume = topology.box[0] * topology.box[1] * topology.box[2];

  const std::string &file = !control.prmtopFile.empty()
                               ? control.prmtopFile
                           : !control.charmmStructureFile.empty()
                               ? control.charmmStructureFile
                               : control.gromacsTopologyFile;
  std::printf("topology:           %s\n", file.c_str());
  std::printf("particles:          %zu\n", count);
  std::printf("residues:           %zu\n", topology.residueNames.size());
  std::printf("types:              %zu\n", topology.getNumTypes());
  std::printf("bonds:              %zu, %zu with hydrogen\n",
              topology.bonds.size(), hydrogenBonds);
  std::printf("angles:             %zu\n", topology.angles.size());
  if (!topology.ureyBradleys.empty())
    std::printf("Urey-Bradley terms: %zu\n", topology.ureyBradleys.size());
  std::printf("dihedrals:          %zu, %zu improper\n",
              topology.dihedrals.size(), impropers);
  if (!topology.harmonicImpropers.empty())
    std::printf("harmonic impropers: %zu\n",
                topology.harmonicImpropers.size());
  std::printf("pairs 1-4:          %zu\n", topology.pairs.size());
  std::printf("excluded pairs:     %zu\n", topology.exclusions.size());
  if (!topology.cmaps.empty())
    std::printf("CMAP terms:         %zu, %zu maps\n", topology.cmaps.size(),
                topology.cmapGrids.size());
  if (!topology.virtualSites.empty())
    std::printf("virtual sites:      %zu\n", topology.virtualSites.size());
  std::printf("total charge:       %.6f e\n", totalCharge);
  std::printf("total mass:         %g amu\n", totalMass);
  if (control.periodic) {
    Cell cell;
    for (int k = 0; k != 3; ++k) {
      cell.diagonal[k] = topology.box[k] / units::length;
      cell.tilt[k] = topology.tilt[k] / units::length;
    }
    if (cell.isOrthorhombic()) {
      std::printf("box:                %g %g %g Ang\n", cell.diagonal[0],
                  cell.diagonal[1], cell.diagonal[2]);
    } else {
      std::array<double, 6> shape = cell.getLengthsAndAngles();
      std::printf("box:                %g %g %g Ang, angles %g %g %g\n",
                  shape[0], shape[1], shape[2], shape[3], shape[4], shape[5]);
      std::printf("cell vectors:       a (%g, 0, 0), b (%g, %g, 0), "
                  "c (%g, %g, %g) Ang\n",
                  cell.diagonal[0], cell.tilt[0], cell.diagonal[1],
                  cell.tilt[1], cell.tilt[2], cell.diagonal[2]);
    }
    std::printf("density:            %g g/cm^3\n",
                totalMass / volume * mdir::physical::densityGramsPerCubicCentimeter);
  } else {
    std::printf("boundary:           NONE (no periodic cell)\n");
  }
  std::printf("velocities:         %s\n",
              topology.velocities.empty() ? "no" : "yes");
  std::printf("degrees of freedom: %g\n", system.getDegreesOfFreedom());
  if (!system.restraintConstants.empty()) {
    size_t restrained = 0;
    for (double k : system.restraintConstants)
      restrained += k > 0.0;
    std::printf("restrained:         %zu particles\n", restrained);
  }
  describeRigidGroups(topology);
  // The route of the rigid units, and for each kind whether it is taken
  // and why (D424).
  std::printf("rigid units:        %s\n",
              describeRigidUnitsRoute(control).c_str());
  for (const std::string &line : describeRigidUnitsKinds(control))
    std::printf("  %s\n", line.c_str());
}

static void describeParticles(const Control &control, const System &system) {
  size_t count = system.getNumParticles();
  std::vector<size_t> perType(control.types.size(), 0);
  double totalMass = 0.0;
  for (size_t i = 0; i != count; ++i) {
    ++perType[system.types[i]];
    totalMass += system.masses[i];
  }
  // The box is held in nm; the control file is in Å.
  double volume = system.box[0] * system.box[1] * system.box[2];

  std::printf("particles:          %zu\n", count);
  for (size_t t = 0, e = control.types.size(); t != e; ++t)
    std::printf("  of type %-10s %zu\n", control.types[t].name.c_str(),
                perType[t]);
  std::printf("total mass:         %g amu\n", totalMass);
  if (control.periodic) {
    std::printf("box:                %g %g %g Ang\n",
                system.box[0] / units::length, system.box[1] / units::length,
                system.box[2] / units::length);
    // Convert amu/nm³ to g/cm³ with the native mass-density coefficient.
    std::printf("density:            %g g/cm^3\n",
                totalMass / volume * mdir::physical::densityGramsPerCubicCentimeter);
  } else {
    std::printf("boundary:           NONE (no periodic cell)\n");
  }
  std::printf("degrees of freedom: %g\n", system.getDegreesOfFreedom());
  std::printf("pair terms:         %zu\n", control.pairs.size());
}

namespace {
/// An output of the run (D149): the log goes to the standard output and,
/// with a path, to that file as well.
struct OutputFile {
  const char *kind;
  std::string path;
  const char *format;
  int64_t interval;
  bool enabled;
  bool atEnd = false;
  bool exists = false;
  /// How many rows, frames, or checkpoints the whole run writes, or -1
  /// where it depends on the run (a minimization ends where it
  /// converges).
  int64_t count = -1;
  const char *countOf = "";
  /// Where `mdir run` keeps the file that exists before it writes its own
  /// (D149), or empty.
  std::string backup = "";
};

struct Warning {
  std::string code;
  std::string message;
};

struct Preflight {
  std::vector<OutputFile> outputs;
  std::vector<Warning> warnings;
  /// What the run will do that needs no change: the backups of outputs
  /// that exist (D149).
  std::vector<Warning> notes;
};
} // namespace

static const char *getEnsemble(const Control &control) {
  return control.minimize ? "MINIMIZATION"
         : control.barostat ? "NPT"
         : control.thermostat ? "NVT" : "NVE";
}

static const char *getElectrostatics(const Control &control) {
  return control.pme ? "PME"
         : control.reactionField ? "REACTION_FIELD" : "CUTOFF";
}

/// Inspect configured outputs without opening or creating any of them:
/// the files of D149, in the order of its table.
static Preflight inspect(const Control &control) {
  Preflight report;
  // The rows of a run of dynamics begin at its first step; frames and
  // checkpoints come at the end of each interval.
  auto count = [&](int64_t period, bool first) -> int64_t {
    if (control.minimize || period <= 0)
      return -1;
    return control.numSteps / period + (first ? 1 : 0);
  };
  int64_t rows = count(control.energyPeriod, true);
  report.outputs = {
      {"log", control.logFile, "text", control.energyPeriod, true, false,
       false, rows, "rows"},
      {"energy", control.energyFile, "columns", control.energyPeriod,
       !control.energyFile.empty(), false, false, rows, "rows"},
      {"pull", control.pullFile, "columns", control.energyPeriod,
       !control.pullFile.empty(), false, false, rows, "rows"},
      {"free_energy", control.freeEnergyFile, "columns", control.energyPeriod,
       !control.freeEnergyFile.empty(), false, false, rows, "rows"},
      {"observables", control.observablesFile, "columns",
       control.energyPeriod, !control.observablesFile.empty(), false, false,
       rows, "rows"},
      {"trajectory", control.trajectoryFile,
       getTrajectoryFormatName(control.trajectoryFormat),
       control.framePeriod, control.framePeriod > 0, false, false,
       count(control.framePeriod, false), "frames"},
      {"checkpoint", control.restartOutput, "H5MD", control.checkpointPeriod,
       control.checkpointPeriod > 0, control.minimize, false,
       control.minimize ? 1 : count(control.checkpointPeriod, false),
       "checkpoints"},
      {"manifest", control.manifestFile, "JSON Lines", 0,
       !control.manifestFile.empty(), false, false, -1, "events"},
      // Written once, when the program is compiled (D398).
      {"profile_map", control.profileMapFile, "JSON", 0,
       !control.profileMapFile.empty(), false, false,
       1, "files"}};
  // `mdir run` keeps an output of an earlier run as `#<name>.<n>#` before
  // it writes its own; under --continue the files are the run's own
  // (D149). The checkpoint before the last, `.prev`, is kept as well.
  auto backUp = [&](const char *kind, const std::string &path) {
    std::string backup = getBackupPath(path);
    if (backup.empty()) {
      report.warnings.push_back(
          {"backup_limit",
           std::string(kind) + " output '" + path + "' exists with " +
               std::to_string(MaxBackups) +
               " backups already; mdir run stops before it writes. Remove "
               "some of them, or continue the run with --continue"});
      return backup;
    }
    report.notes.push_back(
        {"output_backup",
         std::string(kind) + " output '" + path +
             "' exists; mdir run keeps it as '" + backup +
             "' before it writes its own, and mdir run --continue continues "
             "the run of its checkpoint instead"});
    return backup;
  };
  for (OutputFile &output : report.outputs) {
    output.exists = !output.path.empty() && llvm::sys::fs::exists(output.path);
    if (output.enabled && output.exists)
      output.backup = backUp(output.kind, output.path);
  }
  if (control.checkpointPeriod > 0) {
    std::string previous = getPreviousCheckpointPath(control.restartOutput);
    if (llvm::sys::fs::exists(previous))
      backUp("checkpoint", previous);
  }
  // TOWERS rebuilds and certifies its grid at each direct evaluation and
  // takes no interval (D460).
  if (control.rebuildPeriod > 0 &&
      control.neighborStructure == NeighborStructure::Towers)
    report.warnings.push_back(
        {"rebuild_interval_unused",
         "'rebuild_interval = " + std::to_string(control.rebuildPeriod) +
             "' has no effect: TOWERS rebuilds its grid at each force "
             "evaluation; remove the key"});
  else if (control.rebuildPeriod > 0)
    report.warnings.push_back(
        {"fixed_rebuild_interval",
         "'rebuild_interval = " + std::to_string(control.rebuildPeriod) +
             "' skips validity tests between rebuilds and may miss pairs "
             "within the cutoff; set it to 0 to test every step"});
  if (!control.minimize && control.numSteps > 0) {
    if (control.checkpointPeriod == 0)
      report.warnings.push_back(
          {"no_checkpoint", "the run writes no checkpoint and cannot be "
                            "continued with --continue; set [output].checkpoint "
                            "and checkpoint_interval to enable continuation"});
    if (control.energyPeriod == 0)
      report.warnings.push_back(
          {"no_energies", "'energy_interval = 0' disables energy reports; set "
                          "a positive interval to monitor the run"});
  }
  if (!control.restartInput.empty() &&
      !llvm::sys::fs::exists(control.restartInput))
    report.warnings.push_back(
        {"missing_input_checkpoint",
         "input checkpoint '" + control.restartInput +
             "' does not exist yet; complete the preceding stage or correct "
             "[input].checkpoint before running"});
  if ((!control.restartInput.empty() || control.checkpointPeriod > 0) &&
      !hasCheckpointSupport())
    report.warnings.push_back(
        {"hdf5_unavailable", "this build has no HDF5 support; use a build "
                              "with HDF5 to read or write checkpoints"});
  if (control.target == Target::GPU && !MDIR_HAS_CUDA)
    report.warnings.push_back(
        {"gpu_unavailable", "this build has no CUDA target; use a CUDA build "
                            "or select target = \"CPU\""});
  return report;
}

/// The largest |q_i q_j| (e²) over the pairs of particles that the topology
/// does not exclude, exactly: the particles are grouped by their charge,
/// the products of two charges are taken in decreasing magnitude, and the
/// first that some pair not excluded carries is the largest. 0 without
/// such a pair.
static double getLargestChargeProduct(const Topology &topology) {
  const std::vector<double> &charges = topology.charges;
  std::vector<double> values;
  for (double q : charges)
    if (q != 0.0)
      values.push_back(q);
  std::sort(values.begin(), values.end());
  // Each distinct charge with its count.
  std::vector<std::pair<double, double>> groups;
  for (double q : values) {
    if (groups.empty() || groups.back().first != q)
      groups.push_back({q, 0.0});
    groups.back().second += 1.0;
  }
  struct Candidate {
    double product;
    size_t a, b;
  };
  std::vector<Candidate> candidates;
  for (size_t a = 0; a != groups.size(); ++a)
    for (size_t b = a; b != groups.size(); ++b)
      candidates.push_back(
          {std::abs(groups[a].first * groups[b].first), a, b});
  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate &x, const Candidate &y) {
              return x.product > y.product;
            });
  auto groupOf = [&](double q) -> size_t {
    auto it = std::lower_bound(
        groups.begin(), groups.end(), q,
        [](const std::pair<double, double> &g, double v) {
          return g.first < v;
        });
    return static_cast<size_t>(it - groups.begin());
  };
  for (const Candidate &candidate : candidates) {
    double na = groups[candidate.a].second, nb = groups[candidate.b].second;
    double pairs = candidate.a == candidate.b ? na * (na - 1.0) / 2.0
                                              : na * nb;
    if (pairs <= 0.0)
      continue;
    double excluded = 0.0;
    for (const auto &[i, j] : topology.exclusions) {
      if (charges[i] == 0.0 || charges[j] == 0.0)
        continue;
      size_t gi = groupOf(charges[i]), gj = groupOf(charges[j]);
      if ((gi == candidate.a && gj == candidate.b) ||
          (gi == candidate.b && gj == candidate.a))
        excluded += 1.0;
    }
    if (pairs > excluded)
      return candidate.product;
  }
  return 0.0;
}

/// A hard cutoff of the direct sum of particle mesh Ewald with the
/// Gaussian kernel cuts a force that is not small where erfc(β r_c) is not:
/// a pair of charges whose distance crosses r_c changes its force by
///   f |q_i q_j| [erfc(β r_c)/r_c² + 2β exp(−β² r_c²)/(√π r_c)],
/// the derivative of f q_i q_j erfc(β r)/r at r_c (docs/pme.md). Mixed and
/// double precision decide differently for the pairs within a thin shell
/// at r_c, and every such pair changes a force by up to the jump; the jump
/// also spoils the conservation of energy in either precision. Warns when
/// the largest jump over the pairs of the topology exceeds 1 kJ/mol/nm, the
/// maintainer's ruling on #793, D395.
static void checkCutoffJump(const Control &control, const System &system,
                            std::vector<Warning> &warnings) {
  if (!control.pme || control.pmeKernel != PMEKernel::Gaussian ||
      !system.topology)
    return;
  // In nm, nm⁻¹, and kJ/mol, as the forces of MDIR.
  // The cutoff of the Coulomb direct sum (D[coulomb-cutoff]).
  double rc = control.getCoulombCutoff() * units::length;
  if (!(rc > 0.0))
    return;
  // As the driver finds it from the tolerance (docs/pme.md).
  double beta = getEwaldBeta(control);
  double product = getLargestChargeProduct(*system.topology);
  double tail = std::erfc(beta * rc);
  double slope = tail / (rc * rc) + 2.0 * beta *
                                        std::exp(-beta * beta * rc * rc) /
                                        (std::sqrt(M_PI) * rc);
  double jump = control.coulombInternal * product * slope;
  constexpr double limit = 1.0; // kJ/mol/nm
  if (!(jump > limit))
    return;
  // The shell where f32 and f64 may decide differently: the f32 cutoff of
  // the pair kernels is pulled in by about four units in the last place
  // (D159; as createCutoff2 of lib/Conversion/MDExecKernels finds it), and
  // the f32 positions of a cell of edge L are rounded by up to a unit in
  // the last place of L. The pairs within it a frame, for charged
  // particles spread at their mean density n = N_q / V:
  // N_q (N_q − 1) / (2V) · 4π r_c² δ.
  float limit32 = static_cast<float>(rc);
  for (int k = 0; k != 4; ++k)
    limit32 = std::nextafter(limit32, 0.0f);
  double square = rc * rc;
  float narrow = static_cast<float>(square);
  while (static_cast<double>(narrow) > square ||
         std::sqrt(std::nextafter(narrow, 0.0f)) > limit32)
    narrow = std::nextafter(narrow, 0.0f);
  double pullIn = rc - std::sqrt(static_cast<double>(narrow));
  // The cell is in nm.
  double edge = std::max({system.box[0], system.box[1], system.box[2]});
  float edge32 = static_cast<float>(edge);
  double rounding = static_cast<double>(
      std::nextafter(edge32, std::numeric_limits<float>::infinity()) -
      edge32);
  double shell = pullIn + rounding;
  double volume = system.box[0] * system.box[1] * system.box[2];
  double charged = 0.0;
  for (double q : system.topology->charges)
    charged += q != 0.0;
  double expected = volume > 0.0 ? charged * (charged - 1.0) /
                                       (2.0 * volume) * 4.0 * M_PI * rc *
                                       rc * shell
                                 : 0.0;
  std::string advice =
      control.pmeAlpha > 0.0
          ? "remove 'beta' of [pme], so that 'tolerance' (10^-5 by "
            "default) sets erfc(beta r_c)"
          : "set 'tolerance' of [pme] to 10^-5 (the default) or less";
  warnings.push_back(
      {"pme_cutoff_jump",
       llvm::formatv(
           "PME with beta = {0:F5} Ang^-1 at the cutoff of {1} Ang has "
           "erfc(beta r_c) = {2:E2}: the force of a pair of charges with "
           "|q_i q_j| = {3:F4} e^2 jumps by {4:F2} kJ/mol/nm where it "
           "crosses the cutoff, more than 1 kJ/mol/nm. About {5:F2} pairs "
           "of charged particles a frame lie within {6:E1} nm of the "
           "cutoff (from their mean density), where mixed precision may "
           "decide them differently from double, each changing the forces "
           "by up to the jump; the jump also degrades the conservation of "
           "energy in either precision. To derive beta from the cutoff, "
           "{7}",
           beta * units::length, control.getCoulombCutoff(), tail, product,
           jump, expected, shell, advice)
           .str()});
}

namespace {
/// The predicted rms force error of the Coulomb sum of particle mesh Ewald
/// (D[coulomb-cutoff]), in kJ/mol/nm: the real-space part of Kolafa and
/// Perram [KolafaPerram1992], 2 S exp(−β² r_c²)/√(N r_c V),
/// and the mesh part of Deserno and Holm [DesernoHolm1998], S √(Q/(N V)),
/// with S = Σ q² and Q of mdir::influence::getGaussianMeshError, for N charges at
/// uncorrelated places, times the Coulomb constant.
struct ErrorEstimate {
  double real = 0.0, mesh = 0.0;
  int64_t grid[3] = {0, 0, 0};
  double beta = 0.0; // Å⁻¹
  double total() const { return std::hypot(real, mesh); }
};
} // namespace

/// The estimate at the Coulomb cutoff `cutoff` (Å) on the grid of the run,
/// or, with `spaced`, on the grid of `max_spacing` alone; none for a
/// triclinic cell or the prolate kernel.
static std::optional<ErrorEstimate>
estimateCoulombError(const Control &control, const System &system,
                     double cutoff, bool spaced) {
  if (!control.pme || control.pmeKernel != PMEKernel::Gaussian ||
      !system.topology || system.tilt[0] != 0.0 || system.tilt[1] != 0.0 ||
      system.tilt[2] != 0.0)
    return std::nullopt;
  ErrorEstimate estimate;
  double edges[3];
  for (int k = 0; k != 3; ++k) {
    edges[k] = system.box[k];
    // As NonbondedWork::collectMesh sizes the grid.
    double edge = system.inputBox[k] > 0.0 ? system.inputBox[k] : system.box[k];
    estimate.grid[k] =
        !spaced && control.pmeGrid[k] > 0
            ? control.pmeGrid[k]
            : mdir::influence::getSmoothSize(static_cast<int64_t>(std::ceil(
                  edge / (control.pmeMaxSpacing * units::length) - 1e-9)));
  }
  if (!(edges[0] > 0.0 && edges[1] > 0.0 && edges[2] > 0.0))
    return std::nullopt;
  double beta = getEwaldBeta(control, cutoff), rc = cutoff * units::length;
  estimate.beta = beta * units::length;
  double squares = 0.0;
  for (double q : system.topology->charges)
    squares += q * q;
  double count = static_cast<double>(system.topology->charges.size());
  double volume = edges[0] * edges[1] * edges[2];
  mdir::influence::GaussianInfluence kind =
      control.pmeInfluence == PMEInfluence::P3M ? mdir::influence::GaussianInfluence::P3M
      : control.pmeInfluence == PMEInfluence::Optimal
          ? mdir::influence::GaussianInfluence::Optimal
          : mdir::influence::GaussianInfluence::SPME;
  double q = mdir::influence::getGaussianMeshError(control.pmeOrder, edges,
                                             estimate.grid, beta, kind);
  double f = control.coulombInternal;
  estimate.real = f * 2.0 * squares * std::exp(-beta * beta * rc * rc) /
                  std::sqrt(count * rc * volume);
  estimate.mesh = f * squares * std::sqrt(q / (count * volume));
  return estimate;
}

/// With `coulomb_cutoff` below `cutoff`, warns when the predicted error
/// exceeds that of the run without it: β at `cutoff` and the grid of
/// `max_spacing` (D[coulomb-cutoff]).
static void checkCoulombCutoffError(const Control &control,
                                    const System &system,
                                    std::vector<Warning> &warnings) {
  if (!control.splitsCoulombCutoff())
    return;
  auto split = estimateCoulombError(control, system, control.getCoulombCutoff(),
                                    /*spaced=*/false);
  auto whole = estimateCoulombError(control, system, control.cutoffDistance,
                                    /*spaced=*/true);
  if (!split || !whole || !(split->total() > whole->total()))
    return;
  warnings.push_back(
      {"coulomb_cutoff_error",
       llvm::formatv(
           "the predicted rms Coulomb force error at coulomb_cutoff = {0} Ang "
           "on the grid {1}x{2}x{3} is {4:E2} kJ/mol/nm, {5:F2} times the "
           "{6:E2} kJ/mol/nm of the run without coulomb_cutoff (cutoff {7} "
           "Ang, grid {8}x{9}x{10}); a finer 'grid' or a smaller "
           "'max_spacing' of [pme] lowers it",
           control.getCoulombCutoff(), split->grid[0], split->grid[1],
           split->grid[2], split->total(), split->total() / whole->total(),
           whole->total(), control.cutoffDistance, whole->grid[0],
           whole->grid[1], whole->grid[2])
           .str()});
}

static void describeRun(const Control &control, const System &system,
                        const Preflight &report) {
  std::printf("ensemble:           %s\n", getEnsemble(control));
  if (control.minimize) {
    std::printf("minimizer:          STEEPEST_DESCENT, %lld steps\n",
                static_cast<long long>(control.numSteps));
  } else {
    std::printf("integrator:         %s, %lld steps of %g ps\n",
                getName(control.integrator),
                static_cast<long long>(control.numSteps), control.timestep);
    std::printf("run length:         %g ns\n",
                control.numSteps * control.timestep / 1000.0);
    std::printf("temperature:        %g K (%s)\n", control.temperature,
                control.thermostat ? "bath" : "initial velocities if drawn");
    if (control.thermostat)
      std::printf("thermostat:         %s\n",
                  control.isLangevin()     ? "LANGEVIN"
                  : control.isNoseHoover() ? "NOSE-HOOVER"
                                           : "V-RESCALE");
    if (control.barostat)
      std::printf("barostat:           C-RESCALE, %s, %g atm\n",
                  control.semiIsotropic ? "SEMI_ISOTROPIC"
                  : control.anisotropic ? "ANISOTROPIC"
                                        : "ISOTROPIC",
                  control.pressure);
  }
  std::printf("cutoff:             %g Ang\n", control.cutoffDistance);
  // A Coulomb cutoff of its own (D[coulomb-cutoff]); without it the
  // output is that of before.
  if (control.splitsCoulombCutoff()) {
    std::printf("coulomb cutoff:     %g Ang\n", control.getCoulombCutoff());
    // The predicted rms Coulomb force error, and that of the run without
    // the key (D[coulomb-cutoff]).
    auto split = estimateCoulombError(control, system,
                                      control.getCoulombCutoff(), false);
    auto whole = estimateCoulombError(control, system, control.cutoffDistance,
                                      true);
    if (split && whole)
      std::printf("coulomb error:      predicted rms %.3e kJ/mol/nm (real "
                  "space %.3e, mesh %.3e, beta %.6f Ang^-1, grid %lldx%lldx%lld); "
                  "without coulomb_cutoff %.3e (beta %.6f, grid %lldx%lldx%lld)\n",
                  split->total(), split->real, split->mesh, split->beta,
                  static_cast<long long>(split->grid[0]),
                  static_cast<long long>(split->grid[1]),
                  static_cast<long long>(split->grid[2]), whole->total(),
                  whole->beta, static_cast<long long>(whole->grid[0]),
                  static_cast<long long>(whole->grid[1]),
                  static_cast<long long>(whole->grid[2]));
    else
      std::printf("coulomb error:      not predicted (a triclinic cell)\n");
  }
  std::printf("electrostatics:     %s\n", getElectrostatics(control));
  // A given Coulomb constant (D472); without the key the
  // output is that of before.
  if (control.coulombGiven)
    std::printf("coulomb constant:   %.12g kcal Ang/mol/e^2 (%s)\n",
                control.coulombControl, control.coulombSource.c_str());
  // The learned potentials (D270), which the plugin loads
  // when the run starts.
  for (const Control::ModelTerm &term : control.models) {
    std::printf("model:              %s, %s, '%s'", term.name.c_str(),
                term.backend.c_str(), term.path.c_str());
    if (term.centersPerCall > 0)
      std::printf(", %lld centers per call",
                  static_cast<long long>(term.centersPerCall));
    std::printf("\n");
  }
  if (control.pme) {
    if (control.pmeGrid[0] > 0)
      std::printf("PME grid:           %lld %lld %lld, order %lld\n",
                  static_cast<long long>(control.pmeGrid[0]),
                  static_cast<long long>(control.pmeGrid[1]),
                  static_cast<long long>(control.pmeGrid[2]),
                  static_cast<long long>(control.pmeOrder));
    else if (control.pmeMaxSpacing == 0.0)
      std::printf("PME grid:           automatic, from the bandwidth and the "
                  "aliasing, %lld points of the window\n",
                  static_cast<long long>(control.pmeOrder));
    else
      std::printf("PME grid:           automatic, max spacing %g Ang, "
                  "order %lld\n",
                  control.pmeMaxSpacing,
                  static_cast<long long>(control.pmeOrder));
    if (control.pmeKernel == PMEKernel::Prolate)
      std::printf("PME kernel:         PROLATE, tolerance %g\n",
                  control.pmeAlphaTolerance);
    else if (control.pmeAlpha > 0)
      std::printf("PME beta:           %g Ang^-1\n", control.pmeAlpha);
    else
      std::printf("PME beta:           automatic, tolerance %g\n",
                  control.pmeAlphaTolerance);
  }
  std::printf("constraints:        %zu distances; hydrogen bonds %s, "
              "rigid water %s\n",
              system.numConstraints, control.rigidBonds ? "yes" : "no",
              control.fastWater ? "yes" : "no");
  std::printf("target:             %s, %s precision\n",
              control.target == Target::GPU ? "gpu" : "cpu",
              getName(control.precision));
  if (control.target == Target::CPU)
    std::printf("threads:            %lld\n",
                static_cast<long long>(control.threads));
  // The structure that the run builds, as `AUTO` resolves it for this
  // system, and why (D261).
  std::printf("neighbors:          %s, reach %g Ang",
              control.neighborStructure == NeighborStructure::Groups
                  ? "groups of 16"
                  : control.neighborStructure == NeighborStructure::Towers ? "towers"
                  : "matrix",
              control.pairlistDistance);
  if (control.prunedDistance != 0.0)
    std::printf(", pruned to %g Ang", control.prunedDistance);
  if (control.neighborStructureRequested == NeighborStructure::Auto)
    std::printf(" (AUTO: %s)", control.neighborStructureReason.c_str());
  std::printf("\n");
  // The reaches that are "AUTO" (D281): check measures nothing; it
  // names the defaults or the cache, and whether `mdir run` would search.
  if (control.isSkinAuto())
    std::printf("skins:              %s (%s)\n", control.skinSource.c_str(),
                control.skinReason.c_str());
  if (!control.restartInput.empty())
    std::printf("input checkpoint:   %s (not loaded by check)\n",
                control.restartInput.c_str());
  std::printf("outputs:\n");
  for (const OutputFile &output : report.outputs) {
    bool log = llvm::StringRef(output.kind) == "log";
    std::string path = output.path.empty() ? "not configured" : output.path;
    if (log)
      path = output.path.empty() ? "stdout" : "stdout and " + output.path;
    std::printf("  %s: %s (%s)", output.kind, path.c_str(), output.format);
    if (!output.enabled)
      std::printf(", disabled");
    else if (llvm::StringRef(output.kind) == "manifest")
      std::printf(", at execution start and end");
    else if (llvm::StringRef(output.kind) == "profile_map")
      std::printf(", once, when the program is compiled");
    else if (output.atEnd)
      std::printf(", at the end");
    else if (output.interval == 0)
      std::printf(", no rows");
    else
      std::printf(", every %lld steps", static_cast<long long>(output.interval));
    if (output.enabled && output.count >= 0 && !output.atEnd &&
        llvm::StringRef(output.kind) != "profile_map")
      std::printf(", %lld %s", static_cast<long long>(output.count),
                  output.countOf);
    if (output.exists)
      std::printf(", exists");
    std::printf("\n");
  }
  for (const Warning &note : report.notes)
    llvm::errs() << "mdir: note: " << note.message << "\n";
  for (const Warning &warning : report.warnings)
    llvm::errs() << "mdir: warning: " << warning.message << "\n";
}

static llvm::json::Object makeJSON(const Control &control, const System &system,
                                  const Preflight &report) {
  std::string skinKeyReason;
  std::optional<std::string> skinKey;
  if (mdir::compiler::canSearchSkins(control, skinKeyReason))
    skinKey = mdir::compiler::getSkinCacheKey(control, system);
  using llvm::json::Array;
  using llvm::json::Object;
  using llvm::json::Value;
  Object particles{
      {"particles", system.getNumParticles()},
      {"types", system.topology ? system.topology->getNumTypes()
                                : control.types.size()},
      {"degrees_of_freedom", system.getDegreesOfFreedom()},
      {"total_mass_amu", std::accumulate(system.masses.begin(),
                                         system.masses.end(), 0.0)},
      {"given_velocities", system.givenVelocities},
      {"restrained_particles", std::count_if(
          system.restraintConstants.begin(), system.restraintConstants.end(),
          [](double k) { return k > 0.0; })},
      {"periodic", control.periodic}, {"cell_angstrom", nullptr}};
  if (control.periodic) {
    Array diagonal, tilt;
    for (int k = 0; k != 3; ++k) {
      diagonal.push_back(system.box[k] / units::length);
      tilt.push_back(system.tilt[k] / units::length);
    }
    particles["cell_angstrom"] = Object{{"diagonal", std::move(diagonal)},
                                         {"tilt", std::move(tilt)}};
  }
  if (system.topology) {
    const Topology &topology = *system.topology;
    particles["topology"] = Object{
        {"path", !control.prmtopFile.empty() ? control.prmtopFile
                     : !control.charmmStructureFile.empty()
                           ? control.charmmStructureFile
                           : control.gromacsTopologyFile},
        {"residues", topology.residueNames.size()},
        {"bonds", topology.bonds.size()}, {"angles", topology.angles.size()},
        {"hydrogen_bonds", std::count_if(
            topology.bonds.begin(), topology.bonds.end(),
            [](const Topology::Bond &bond) { return bond.hydrogen; })},
        {"dihedrals", topology.dihedrals.size()},
        {"improper_dihedrals", std::count_if(
            topology.dihedrals.begin(), topology.dihedrals.end(),
            [](const Topology::Dihedral &dihedral) { return dihedral.improper; })},
        {"urey_bradley_terms", topology.ureyBradleys.size()},
        {"harmonic_impropers", topology.harmonicImpropers.size()},
        {"pairs_1_4", topology.pairs.size()},
        {"excluded_pairs", topology.exclusions.size()},
        {"cmap_terms", topology.cmaps.size()},
        {"cmap_maps", topology.cmapGrids.size()},
        {"total_charge_e", std::accumulate(topology.charges.begin(),
                                           topology.charges.end(), 0.0)},
        {"virtual_sites", topology.virtualSites.size()},
        {"rigid_waters", topology.settles.size()},
        {"rigid_groups", makeRigidGroupsJSON(topology)}};
  } else {
    particles["pair_terms"] = control.pairs.size();
  }
  Object run{
      {"kind", control.minimize ? "minimization" : "dynamics"},
      {"ensemble", getEnsemble(control)}, {"steps", control.numSteps},
      {"integrator", control.minimize ? "STEEPEST_DESCENT"
                                      : getName(control.integrator)},
      {"time_step_ps", control.minimize ? Value(nullptr) : Value(control.timestep)},
      {"duration_ns", control.minimize ? Value(nullptr)
                         : Value(control.numSteps * control.timestep / 1000.0)},
      {"temperature_kelvin", control.minimize ? Value(nullptr)
                                               : Value(control.temperature)},
      {"pressure_atm", control.barostat ? Value(control.pressure) : Value(nullptr)},
      {"thermostat", !control.thermostat ? "NONE"
                         : control.isLangevin() ? "LANGEVIN"
                         : control.isNoseHoover() ? "NOSE-HOOVER" : "V-RESCALE"},
      {"barostat_coupling", !control.barostat ? "NONE"
                          : control.semiIsotropic ? "SEMI_ISOTROPIC"
                          : control.anisotropic ? "ANISOTROPIC" : "ISOTROPIC"},
      {"cutoff_angstrom", control.cutoffDistance},
      {"electrostatics", getElectrostatics(control)},
      {"coulomb_constant", control.coulombControl},
      {"coulomb_constant_source", control.coulombSource},
      {"pme", nullptr},
      {"constraints", Object{{"distances", system.numConstraints},
                              {"hydrogen_bonds", control.rigidBonds},
                              {"rigid_water", control.fastWater},
                              {"analytic_bonds", control.analyticBonds}}},
      {"target", control.target == Target::GPU ? "gpu" : "cpu"},
      {"precision", getName(control.precision)},
      {"threads", control.threads},
      {"rigid_units", getRigidUnitsJSON(control)},
      {"neighbors",
       Object{{"requested",
               getNeighborStructureName(control.neighborStructureRequested)},
              {"structure", getNeighborStructureName(control.neighborStructure)},
              {"reason", control.neighborStructureReason},
              {"pairlist_distance_angstrom", control.pairlistDistance},
              {"pruned_distance_angstrom",
               control.prunedDistance != 0.0 ? Value(control.prunedDistance)
                                             : Value(nullptr)}}},
      {"skins",
       Object{{"pairlist_distance_source",
               control.getSkinSource(/*outer=*/true)},
              {"pruned_distance_source",
               control.getSkinSource(/*outer=*/false)},
              {"reason", control.skinReason},
              // The key of the cache of the skins where a run reads that
              // cache, else null and why: the key names the device, which
              // only such a run asks the driver for (D401).
              {"cache_key", skinKey ? Value(*skinKey) : Value(nullptr)},
              {"cache_key_reason",
               skinKey ? Value(nullptr) : Value(skinKeyReason)},
              // The name of its entry in `choices/` of the compile cache
              // (D[choice-planner-record]).
              {"cache_entry_name",
               skinKey ? Value(mdir::compiler::getCacheEntryName(*skinKey,
                                                                 ".json"))
                       : Value(nullptr)}}},
      {"input_checkpoint", control.restartInput.empty() ? Value(nullptr)
                                                       : Value(control.restartInput)}};
  if (control.pme) {
    Array grid;
    for (int k = 0; k != 3; ++k)
      grid.push_back(control.pmeGrid[k] ? Value(control.pmeGrid[k]) : Value(nullptr));
    run["pme"] = Object{
        {"grid_points", std::move(grid)}, {"order", control.pmeOrder},
        {"max_spacing_angstrom", control.pmeMaxSpacing},
        {"beta_inverse_angstrom", control.pmeAlpha > 0 ? Value(control.pmeAlpha)
                                                       : Value(nullptr)},
        {"tolerance", control.pmeAlphaTolerance}};
    // D[coulomb-cutoff]: only with the key below the cutoff.
    if (control.splitsCoulombCutoff()) {
      auto record = [](const std::optional<ErrorEstimate> &e) -> Value {
        if (!e)
          return nullptr;
        return Object{{"rms_kj_mol_nm", e->total()},
                      {"real_space_kj_mol_nm", e->real},
                      {"mesh_kj_mol_nm", e->mesh},
                      {"beta_inverse_angstrom", e->beta},
                      {"grid_points", Array{e->grid[0], e->grid[1], e->grid[2]}}};
      };
      (*run.getObject("pme"))["coulomb_cutoff_angstrom"] = control.getCoulombCutoff();
      (*run.getObject("pme"))["predicted_error"] = record(
          estimateCoulombError(control, system, control.getCoulombCutoff(), false));
      (*run.getObject("pme"))["predicted_error_without_coulomb_cutoff"] = record(
          estimateCoulombError(control, system, control.cutoffDistance, true));
    }
  }
  Array outputs, warnings, notes;
  for (const OutputFile &output : report.outputs)
    outputs.push_back(Object{{"kind", output.kind},
                             {"path", output.path.empty() ? Value(nullptr)
                                                          : Value(output.path)},
                             {"format", output.format},
                             {"interval_steps", output.interval},
                             {"count", output.count >= 0 ? Value(output.count)
                                                         : Value(nullptr)},
                             {"count_of", output.countOf},
                             {"enabled", output.enabled},
                             {"at_end", output.atEnd},
                             {"exists", output.exists},
                             {"backup", output.backup.empty()
                                            ? Value(nullptr)
                                            : Value(output.backup)}});
  for (const Warning &warning : report.warnings)
    warnings.push_back(Object{{"code", warning.code}, {"message", warning.message}});
  for (const Warning &note : report.notes)
    notes.push_back(Object{{"code", note.code}, {"message", note.message}});
  return Object{{"schema_version", 1}, {"ok", true},
          {"system", std::move(particles)}, {"run", std::move(run)},
          {"outputs", std::move(outputs)}, {"warnings", std::move(warnings)},
          {"notes", std::move(notes)}, {"errors", Array{}}};
}

int mdir::tool::checkControl(llvm::StringRef controlFile, bool json) {
  auto control = readControl(controlFile);
  if (!control)
    return fail(control.takeError(), json);
  auto system = readSystem(*control);
  if (!system)
    return fail(system.takeError(), json);
  // As `mdir run` resolves it (D261).
  resolveNeighborStructure(*control, *system);
  // As `mdir run` resolves it (D469).
  resolveBarostatWork(*control, *system);
  auto refusal = control->stepGraphRefusal(system->numConstraints);
  if (control->stepGraph == "GRAPH" && !refusal.empty())
    return fail(llvm::createStringError("step_graph: %s", refusal.str().c_str()), json);
  if (control->stepGraph == "SPANS" && control->stepGraphGiven &&
      !control->spansRefusal().empty())
    return fail(llvm::createStringError("step_graph: %s",
                                        control->spansRefusal().str().c_str()),
                json);
  using llvm::StringRef;
  auto graphChoice = compiler::initialStepGraphChoice(control->stepGraph, refusal,
                                            system->getNumParticles(),
                                            control->stepGraphGiven,
                                            control->spansRefusal());
  compiler::addSpansChoice(graphChoice, control->target == Target::GPU, false);
  std::optional<llvm::json::Object> towers;
  if (control->towersShapeGiven || control->neighborStructure == NeighborStructure::Towers) {
    auto shape = compiler::checkTowersShape(*control, *system, /*setup=*/false);
    if (!shape)
      return fail(shape.takeError(), json);
    towers = std::move(*shape);
  }
  // A CUDA runtime that cannot be loaded refuses the setup of a TOWERS run;
  // a host without a visible device only defers the check to the run
  // (#1157).
  std::optional<std::string> towersRuntimeRefusal;
  if (towers && control->neighborStructure == NeighborStructure::Towers)
    if (auto *unavailable = towers->getObject("device_unavailable");
        unavailable &&
        unavailable->getString("cuda_runtime") == llvm::StringRef("unavailable"))
      towersRuntimeRefusal = unavailable->getString("reason")->str();
  // As `mdir run` resolves it, at the input's positions
  // (D424); a refusal of `ON` is an error of the file.
  if (llvm::Error error = resolveRigidUnits(*control, *system))
    return fail(std::move(error), json);
  compiler::SkinChoice skins =
      compiler::chooseSkins(*control, *system, /*search=*/false);
  if (llvm::Error error = checkManifestPath(control->manifestFile,
          getManifestInputs(controlFile, *control, *system),
          {control->logFile, control->energyFile, control->pullFile,
           control->observablesFile, control->trajectoryFile,
           control->restartOutput,
           control->restartOutput.empty() ? "" :
               getPreviousCheckpointPath(control->restartOutput)}))
    return fail(std::move(error), json);
  Preflight report = inspect(*control);
  // An entry of the cache of the skins that is refused is replaced by the
  // next search of its key (D401).
  if (!skins.refused.empty())
    report.notes.push_back(
        {"skin_cache_refused",
         "the entry '" + skins.refusedPath + "' of the cache of the skins is "
             "refused: " + skins.refused + "; mdir run takes the reaches as "
             "if there were none, and a search replaces it"});
  for (const auto &[code, message] : system->warnings)
    report.warnings.push_back({code, message});
  if (towersRuntimeRefusal)
    report.warnings.push_back(
        {"towers_cuda_runtime",
         "mdir run refuses the setup of TOWERS here: launch resources need "
         "a CUDA device: " + *towersRuntimeRefusal});
  checkCutoffJump(*control, *system, report.warnings);
  checkCoulombCutoffError(*control, *system, report.warnings);
  for (const auto &[code, message] : control->rigidUnitsRoute.warnings)
    report.warnings.push_back({code, message});
  for (const auto &[code, message] : control->barostatWorkChoice.warnings)
    report.warnings.push_back({code, message});
  if (json) {
    auto object = makeJSON(*control, *system, report);
    (*object.getObject("run"))["step_graph"] = std::move(graphChoice);
    (*object.getObject("run"))["term_streams"] = control->termStreamsRecord();
    (*object.getObject("run"))["coupling_step"] = control->couplingStepRecord();
    (*object.getObject("run"))["unit_order"] =
        getUnitOrderRecord(*control, system->topology.get());
    if (control->barostat)
      (*object.getObject("run"))["barostat_work"] =
          control->barostatWorkRecord();
    if (towers)
      (*object.getObject("run")->getObject("neighbors"))["towers_shape"] =
          std::move(*towers);
    printJSON(std::move(object));
  } else {
    if (control->stepGraph == "AUTO")
      llvm::outs() << "step_graph " << *graphChoice.getString("value") << " ("
                   << *graphChoice.getString("reason") << ")\n";
    if (control->termStreams != "SINGLE") {
      auto streams = control->termStreamsRecord();
      llvm::outs() << "term_streams " << *streams.getString("value") << " ("
                   << *streams.getString("reason") << ")\n";
    }
    if (control->couplingStepGiven) {
      auto coupling = control->couplingStepRecord();
      llvm::outs() << "coupling_step " << *coupling.getString("value") << " ("
                   << *coupling.getString("reason") << ")\n";
    }
    // The order of the units (D483), with the units wider than a
    // warp, which the order cannot keep in one, as a count.
    if (system->topology) {
      auto units = getUnitOrderRecord(*control, system->topology.get());
      llvm::outs() << "unit_order " << *units.getString("value") << " ("
                   << *units.getString("reason") << "), order "
                   << *units.getString("order") << "; units "
                   << *units.getInteger("units") << ", widest "
                   << *units.getInteger("widest") << ", wider than a warp "
                   << *units.getInteger("wider_than_warp");
      if (auto *across = units.getObject("across"))
        llvm::outs() << ", groups across warps "
                     << *across->getInteger("warp");
      llvm::outs() << "\n";
    }
    if (control->barostat)
      llvm::outs() << "barostat_work "
                   << getBarostatWorkName(control->barostatWork) << " ("
                   << control->barostatWorkChoice.reason << ")\n";
    if (towers)
      llvm::outs() << "TOWERS launch shape "
                   << llvm::formatv("{0}", llvm::json::Value(std::move(*towers))) << "\n";
    if (system->topology)
      describeTopology(*control, *system);
    else
      describeParticles(*control, *system);
    describeRun(*control, *system, report);
  }
  return 0;
}
