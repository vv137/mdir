// The record of the automatic choices of a run (#952, D[choice-planner-record]).
//
// Every automatic choice of a run goes into the manifest's
// `resolved_choices` with its value, its source, and its reason (docs/driver.md,
// "The record of the automatic choices"). The functions here make the records
// of the choices that the driver resolves; the choices made inside the passes
// are read back from the module (tools/mdir/Run.cpp).
#ifndef MDIR_DRIVER_CHOICES_H
#define MDIR_DRIVER_CHOICES_H

#include "mdir/Driver/Control.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"

namespace mdir {
namespace driver {

struct Program;

/// Where the value of a choice came from (#1146): the control file or the
/// environment gave it; a rule of the inputs and the device took it (a
/// default that is not `"AUTO"` is the rule that takes it always); a model of
/// the cost ranked it; an entry of the choice cache gave it; or a timed trial
/// of this run measured it.
enum class ChoiceSource { Given, Rule, Model, Cached, Measured };

llvm::StringRef getChoiceSourceName(ChoiceSource source);

/// A record: `requested`, `value`, `source`, and `reason`.
llvm::json::Object makeChoiceRecord(llvm::json::Value requested,
                                    llvm::json::Value value,
                                    ChoiceSource source,
                                    llvm::StringRef reason);

/// Sets the `source` of an existing record of a rule (`category` "rule"):
/// `given` where the key was given and the value is the one requested, else
/// `rule`.
void addRuleSource(llvm::json::Object &record, bool given);

/// The source of the step graph from its record (`category`, `reason`): a
/// given mode that no rule changed is `given`, a rule `rule`, the paired
/// trial `measured`.
void addStepGraphSource(llvm::json::Object &record);

/// The source of the TOWERS launch shape from the report of
/// checkTowersShape (its `selection` and the provenance of its fields),
/// and `cache`, the record of the choice cache that checkTowersShape gave
/// apart from the report (none where it is empty).
void addTowersShapeSource(llvm::json::Object &record,
                          const llvm::json::Object &report,
                          llvm::json::Object cache = {});

/// `neighbor_structure`: the request, the structure, and the rule of
/// resolveNeighborStructure (D261).
llvm::json::Object getNeighborStructureRecord(const Control &control,
                                              size_t particles);

/// `pairlist_distance` (`outer`) or `pruned_distance`: the request, the
/// reach in Å (null for no inner list), and where it came from (D281, D467).
/// `cache`, if not null, is the record of the cache that the choice
/// consulted.
llvm::json::Object getReachRecord(const Control &control, bool outer,
                                  llvm::json::Value cache = nullptr);

/// `rigid_units`: the request, the route, and its reason (D424).
llvm::json::Object getRigidUnitsRecord(const Control &control);

/// `pme_parameters`: β, the mesh, and the order of the Coulomb PME, each
/// with its source and reason: given, or by the rule of the tolerance, the
/// spacing, or the default (D266, D444).
llvm::json::Object getPMEParametersRecord(const Control &control,
                                          const Program &program);

} // namespace driver
} // namespace mdir

#endif
