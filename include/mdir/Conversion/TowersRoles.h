// The roles of the particles of a TOWERS pair region: the interactions that
// a pair contributes only when both of its particles take part in them
// (D480).
#pragma once

#include "mdir/Dialect/MDExec/MDExecOps.h"
#include "llvm/ADT/SmallVector.h"
#include <cstdint>
#include <string>

namespace mdir::kernels {
/// A role of a particle: a scalar f32 input of the pair region that is not
/// zero (`table` null), or a type input whose row or column of `table`, a
/// table that the region indexes by the types of both particles, has an
/// entry that is not zero.
struct TowersRoleClass {
  int parameter = -1;
  mlir::Value table;
  /// The rows and the columns of `table`.
  int64_t types = 0;
};

/// The roles of a pair region whose every yield is exactly zero at a pair
/// whose particles share none of them. Empty, with the reason, when the
/// analysis does not prove it.
struct TowersPairRoles {
  llvm::SmallVector<TowersRoleClass, 4> classes;
  std::string reason;
  /// A squared distance `r2` of the region's units below which a part of
  /// the region stops, a select on `r2 < nearRadius2` that yields zero
  /// beyond (D[coulomb-cutoff]), or 0 without one.
  double nearRadius2 = 0;
  /// Bit k for class k: the roles that a pair at `r2 >= nearRadius2` must
  /// share for the region to be other than zero there. Every class without
  /// a near radius.
  unsigned farRoles = 0;
  explicit operator bool() const { return !classes.empty(); }
};

/// The largest number of roles, and of the types of a table role, that the
/// screen takes.
inline constexpr int towersMaxRoles = 4;
inline constexpr int64_t towersMaxRoleTypes = 32;

/// Prove from the IR of `term` which roles make a pair contribute: every
/// yield is a sum of parts, each of which is zero when one particle of the
/// pair lacks its role. `typeCount` gives the extent of a table whose shape
/// is dynamic (0: unknown).
TowersPairRoles analyzeTowersPairRoles(md_exec::PairForOp term,
                                       int64_t typeCount);
} // namespace mdir::kernels
