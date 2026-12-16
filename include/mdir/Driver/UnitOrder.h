// The order of the units in the state (D[unit-order], #1149).
//
// A unit is a set of particles that kernels compute together: a group of
// SHAKE (a heavy atom and its hydrogens), a rigid water, a virtual site with
// the atom that places it. The order of the units keeps the members of each
// unit next to one another in the state, so that a partition of the
// particles at a fixed width, such as the warps of the fused integration
// kernel (D110, D111), cuts few or none of them. It is a function of the
// topology alone: entry `k` is the particle at place `k`, the order of the
// input except that each member follows the anchor of its unit.
// `[execution] unit_order` chooses it (AUTO, ON, OFF); the choice is
// recorded with the counts below, for `mdir check`, the log, and the
// manifest.
#ifndef MDIR_DRIVER_UNITORDER_H
#define MDIR_DRIVER_UNITORDER_H

#include "mdir/Driver/Control.h"
#include "mdir/Driver/Topology.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mdir {
namespace driver {

/// The name of the field of the particles that holds the place of each in
/// the order of the units.
constexpr const char *unitRankField = "unit_rank";

/// The anchor of each particle: the oxygen of its rigid water, the heavy
/// atom of its group of SHAKE, that of the first atom that places a virtual
/// site, or itself.
std::vector<int32_t> getUnitAnchors(const Topology &topology);

/// Whether a particle of `topology` has an anchor other than itself.
bool hasUnits(const Topology &topology);

/// Whether the run orders its particles by cells (D44): `program.reorders`.
/// A minimization, a program of frames (D251), and TOWERS keep the order of
/// the input or a fixed one.
bool takesCellOrder(const Control &control);

/// The fixed order of the units that a run without an order by cells takes
/// at its start (D[unit-order]), entry `k` the particle at place `k`; empty
/// where the run keeps the order of the input (the choice is off, the run
/// orders by cells, or the order of the units is the identity).
std::vector<int32_t> getFixedUnitOrder(const Control &control,
                                       const Topology *topology);

/// The order of the units: the particles sorted by (the smallest number of
/// their unit, their number), where a unit is the set of particles with the
/// same root anchor. Entry `k` is the particle at place `k`; the order is
/// the identity where every unit is contiguous.
std::vector<int32_t> getUnitOrder(llvm::ArrayRef<int32_t> anchors);

/// Whether `order` leaves every particle at its place.
bool isIdentity(llvm::ArrayRef<int32_t> order);

/// What the order of a run is, and why.
struct UnitOrderChoice {
  /// "ON" or "OFF".
  std::string value;
  std::string reason;
  /// The order of the state: "INPUT" (the order of the input), "CELLS"
  /// (by cells, within a cell by number, D44), "CELLS_BY_UNITS" (by cells,
  /// within a cell by the rank in the order of the units), or "UNITS"
  /// (the order of the units, fixed).
  std::string order;
  bool isOn() const { return value == "ON"; }
};

/// The order that `control` takes for `topology` (null: no topology).
UnitOrderChoice resolveUnitOrder(const Control &control,
                                 const Topology *topology);

/// Why `unit_order = "ON"` cannot apply to `control`; empty if it can.
llvm::StringRef unitOrderRefusal(const Control &control);

/// The counts of the units in an order.
struct UnitCounts {
  /// The units of two members or more, and the most members of one.
  size_t units = 0, widest = 0;
  /// The units of more members than a warp has lanes.
  size_t widerThanWarp = 0;
  /// The particles that the order moves from their place in the input.
  size_t moved = 0;
  /// The units whose members do not follow one another.
  size_t scattered = 0;
  /// The groups of the constraints (rigid waters and groups of SHAKE) that
  /// the warps of the first kernel of an integration run leave to the
  /// second (D110, D111): warp w takes the places from b(S w) to
  /// b(S (w + 1)), S being 32 less the widest group less one, and b(n)
  /// being n moved past a group whose members follow one another and that
  /// n is inside.
  size_t acrossWarps = 0;
  /// The units that lie across a boundary of each of `widths`, the places
  /// cut at multiples of the width.
  std::vector<std::pair<int64_t, size_t>> across;
};

/// The counts of `topology`'s units in `order` (entry `k` the particle at
/// place `k`).
UnitCounts countUnits(const Topology &topology, llvm::ArrayRef<int32_t> order);

/// The record of the choice for `mdir check`, the log, and the manifest
/// (#952): the request, the value, the category (a rule), the reason, its
/// inputs, whether it changes the rounding, the order, and, for an order
/// that does not depend on the positions, the counts of its units.
llvm::json::Object getUnitOrderRecord(const Control &control,
                                      const Topology *topology);

} // namespace driver
} // namespace mdir

#endif // MDIR_DRIVER_UNITORDER_H
