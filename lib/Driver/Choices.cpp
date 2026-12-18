//===- Choices.cpp - The record of the automatic choices -------------------===//
//
// The records of `resolved_choices` that the driver makes (#952,
// D[choice-planner-record]). They read what the resolution left in the
// control and the program; they decide nothing.
//
//===----------------------------------------------------------------------===//

#include "mdir/Driver/Choices.h"
#include "mdir/Driver/Builder.h"
#include "mdir/Driver/System.h"
#include "llvm/Support/FormatVariadic.h"

using namespace mdir;
using namespace mdir::driver;
using llvm::StringRef;
using llvm::json::Array;
using llvm::json::Object;
using llvm::json::Value;

StringRef mdir::driver::getChoiceSourceName(ChoiceSource source) {
  switch (source) {
  case ChoiceSource::Given:
    return "given";
  case ChoiceSource::Rule:
    return "rule";
  case ChoiceSource::Model:
    return "model";
  case ChoiceSource::Cached:
    return "cached";
  case ChoiceSource::Measured:
    return "measured";
  }
  return "rule";
}

Object mdir::driver::makeChoiceRecord(Value requested, Value value,
                                      ChoiceSource source, StringRef reason) {
  return Object{{"requested", std::move(requested)},
                {"value", std::move(value)},
                {"source", getChoiceSourceName(source)},
                {"reason", reason.str()}};
}

void mdir::driver::addRuleSource(Object &record, bool given) {
  const Value *requested = record.get("requested");
  const Value *value = record.get("value");
  bool same = requested && value && *requested == *value;
  record["source"] = getChoiceSourceName(given && same ? ChoiceSource::Given
                                                       : ChoiceSource::Rule);
}

void mdir::driver::addStepGraphSource(Object &record) {
  StringRef category = record.getString("category").value_or("rule");
  StringRef reason = record.getString("reason").value_or("");
  ChoiceSource source = ChoiceSource::Rule;
  if (category == "setup trial")
    source = reason == "fixed choice" ? ChoiceSource::Given
                                      : ChoiceSource::Measured;
  record["source"] = getChoiceSourceName(source);
}

void mdir::driver::addTowersShapeSource(Object &record, const Object &report) {
  StringRef selection = report.getString("selection").value_or("");
  // A shape whose launch fields all came from the control file is given,
  // whatever the report says of the trial that had one candidate.
  bool allGiven = false;
  if (const Object *provenance = report.getObject("source")) {
    allGiven = true;
    for (const char *key :
         {"threads", "blocks_per_sm", "stripe", "panel", "records", "split"})
      allGiven &= provenance->getString(key) == "control";
  }
  ChoiceSource source = ChoiceSource::Rule;
  if (allGiven)
    source = ChoiceSource::Given;
  else if (selection == "setup trial")
    source = ChoiceSource::Measured;
  else if (selection == "grid cache")
    source = ChoiceSource::Cached;
  record["source"] = getChoiceSourceName(source);
  record["reason"] = selection.empty() ? std::string("the rules of the shape")
                                       : selection.str();
  // The status of the choice cache, as for the reaches.
  auto entry = report.getString("cache_entry");
  if (auto refused = report.getString("cache_refused")) {
    Object cache{{"status", "refused"}, {"refused", *refused}};
    if (entry)
      cache["entry"] = *entry;
    record["cache"] = std::move(cache);
  } else if (selection == "grid cache" && entry) {
    record["cache"] = Object{{"status", "hit"}, {"entry", *entry}};
  } else if (auto off = report.getString("cache_off")) {
    record["cache"] = Object{{"status", "off"}, {"reason", *off}};
  } else if (entry) {
    record["cache"] = Object{{"status", "stored"}, {"entry", *entry}};
  } else if (auto error = report.getString("cache_error")) {
    record["cache"] = Object{{"status", "miss"}, {"reason", *error}};
  }
}

Object mdir::driver::getNeighborStructureRecord(const Control &control,
                                                size_t particles) {
  bool given = control.neighborStructureRequested != NeighborStructure::Auto;
  // In the spelling of the key, as for the other records.
  Object record = makeChoiceRecord(
      StringRef(getNeighborStructureName(control.neighborStructureRequested))
          .upper(),
      StringRef(getNeighborStructureName(control.neighborStructure)).upper(),
      given ? ChoiceSource::Given : ChoiceSource::Rule,
      control.neighborStructureReason);
  record["inputs"] = Object{
      {"particles", static_cast<int64_t>(particles)},
      {"groups_from_particles", static_cast<int64_t>(autoGroupsParticles)},
      {"target", control.target == Target::GPU ? "GPU" : "CPU"},
      {"deterministic", control.deterministic}};
  return record;
}

Object mdir::driver::getReachRecord(const Control &control, bool outer,
                                    Value cache) {
  bool automatic =
      outer ? control.pairlistDistanceAuto : control.prunedDistanceAuto;
  double reach = outer ? control.pairlistDistance : control.prunedDistance;
  Value value = !outer && reach == 0.0 ? Value(nullptr) : Value(reach);
  Value requested = automatic ? Value("AUTO") : Value(value);
  std::string source = control.getSkinSource(outer);
  ChoiceSource kind = source == "given"      ? ChoiceSource::Given
                      : source == "cached"   ? ChoiceSource::Cached
                      : source == "measured" ? ChoiceSource::Measured
                                             : ChoiceSource::Rule;
  std::string reason;
  if (source == "given")
    reason = "given";
  else if (source == "default")
    reason = automatic && !control.skinReason.empty() &&
                     control.skinSource == "default"
                 ? "the default of the structure (D261); not searched: " +
                       control.skinReason
                 : std::string("the default of the structure (D261)");
  else
    reason = control.skinReason;
  // TOWERS rebuilds at each direct evaluation and takes its grid from the
  // cutoff: no reach is used, whatever was given (#952).
  if (control.neighborStructure == NeighborStructure::Towers) {
    value = nullptr;
    reason = "not used: TOWERS rebuilds at each direct evaluation and sets "
             "its grid from the cutoff";
  }
  Object record = makeChoiceRecord(std::move(requested), std::move(value),
                                   kind, reason);
  record["unit"] = "angstrom";
  if (cache.kind() != Value::Null)
    record["cache"] = std::move(cache);
  return record;
}

Object mdir::driver::getRigidUnitsRecord(const Control &control) {
  const RigidUnitsRoute &route = control.rigidUnitsRoute;
  StringRef requested = getRigidUnitsName(control.rigidUnits);
  StringRef value = route.units ? "units" : "general";
  return makeChoiceRecord(
      requested, value,
      control.rigidUnitsGiven && control.rigidUnits != RigidUnits::Auto
          ? ChoiceSource::Given
          : ChoiceSource::Rule,
      route.reason);
}

Object mdir::driver::getPMEParametersRecord(const Control &control,
                                            const Program &program) {
  auto format = [](double x) { return llvm::formatv("{0}", x).str(); };
  bool prolate = program.pmeProlate;
  Object parts;
  // β of the Gaussian: given, or erfc(β r_c) at the tolerance; the prolate
  // kernel has none and takes its bandwidth instead.
  if (!prolate) {
    bool given = control.pmeAlpha > 0.0;
    parts["beta"] = makeChoiceRecord(
        given ? Value(control.pmeAlpha) : Value("AUTO"),
        program.pmeBeta * units::length,
        given ? ChoiceSource::Given : ChoiceSource::Rule,
        given ? "given"
              : "erfc(beta r_c) = tolerance " +
                    format(control.pmeAlphaTolerance));
    parts["beta"].getAsObject()->insert({"unit", "1/angstrom"});
  } else {
    bool given = control.pmeBandwidth > 0.0;
    parts["bandwidth"] = makeChoiceRecord(
        given ? Value(control.pmeBandwidth) : Value("AUTO"),
        program.pmeBandwidth, given ? ChoiceSource::Given : ChoiceSource::Rule,
        given ? "given"
              : "the bandwidth of the tolerance " +
                    format(control.pmeAlphaTolerance));
  }
  // The mesh: given; from the largest spacing (given or its default); or,
  // for the prolate kernel, from its bandwidth and estimate (D266, D444).
  Array grid{program.pmeGrid[0], program.pmeGrid[1], program.pmeGrid[2]};
  bool gridGiven = control.pmeGrid[0] != 0;
  std::string gridReason;
  if (gridGiven)
    gridReason = "given";
  else if (control.pmeMaxSpacing > 0.0)
    gridReason = "the smooth sizes at a spacing of at most " +
                 format(control.pmeMaxSpacing) + " Ang" +
                 (control.pmeSpacingGiven ? " (given)" : " (the default)");
  else
    gridReason = "the automatic mesh of the prolate kernel";
  Value gridRequested =
      gridGiven ? Value(Array{control.pmeGrid[0], control.pmeGrid[1],
                              control.pmeGrid[2]})
                : Value("AUTO");
  parts["grid"] = makeChoiceRecord(
      std::move(gridRequested), std::move(grid),
      gridGiven ? ChoiceSource::Given : ChoiceSource::Rule, gridReason);
  // The order: given, or the default of the kernel and its window.
  int64_t order = prolate ? control.pmeOrder : program.pmeOrder;
  parts["order"] = makeChoiceRecord(
      control.pmeOrderGiven ? Value(control.pmeOrder) : Value("AUTO"), order,
      control.pmeOrderGiven ? ChoiceSource::Given : ChoiceSource::Rule,
      control.pmeOrderGiven ? "given" : "the default of the kernel");
  bool allGiven = true;
  for (const auto &part : parts)
    allGiven &= part.second.getAsObject()->getString("source") == "given";
  Object value{{"kernel", prolate ? "PROLATE" : "GAUSSIAN"},
               {"grid", Array{program.pmeGrid[0], program.pmeGrid[1],
                              program.pmeGrid[2]}},
               {"order", order}};
  if (!prolate)
    value["beta_inverse_angstrom"] = program.pmeBeta * units::length;
  else
    value["bandwidth"] = program.pmeBandwidth;
  Object record = makeChoiceRecord(
      "AUTO", std::move(value),
      allGiven ? ChoiceSource::Given : ChoiceSource::Rule,
      allGiven ? "given" : "the parameters not given follow from [pme]");
  record["inputs"] =
      Object{{"tolerance", control.pmeAlphaTolerance},
             {"cutoff_angstrom", control.cutoffDistance}};
  record["parts"] = std::move(parts);
  return record;
}
