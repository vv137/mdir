// The order of the units in the state (D[unit-order], #1149).
#include "mdir/Driver/UnitOrder.h"

#include <algorithm>
#include <numeric>
#include <set>

using namespace mdir::driver;

std::vector<int32_t>
mdir::driver::getUnitAnchors(const Topology &topology) {
  size_t count = topology.getNumParticles();
  std::vector<int32_t> anchors(count);
  std::iota(anchors.begin(), anchors.end(), 0);
  for (const Topology::Settle &settle : topology.settles)
    for (unsigned k = 0; k != 3; ++k)
      anchors[settle.oxygen + k] = settle.oxygen;
  for (const Topology::Shake &shake : topology.shakes)
    for (unsigned hydrogen : shake.hydrogens)
      anchors[hydrogen] = shake.center;
  for (const Topology::VirtualSite &site : topology.virtualSites)
    anchors[site.site] = anchors[site.i];
  return anchors;
}

bool mdir::driver::hasUnits(const Topology &topology) {
  return !topology.settles.empty() || !topology.shakes.empty() ||
         !topology.virtualSites.empty();
}

/// The anchor at the end of the chain of anchors of `p`: an atom that
/// places a virtual site may be a member of a unit itself.
static int32_t getRoot(llvm::ArrayRef<int32_t> anchors, int32_t p) {
  for (size_t k = 0; k != anchors.size() && anchors[p] != p; ++k)
    p = anchors[p];
  return p;
}

std::vector<int32_t>
mdir::driver::getUnitOrder(llvm::ArrayRef<int32_t> anchors) {
  // The key of a particle is the smallest number of its unit (the
  // particles with the same root anchor). A unit takes the place of its
  // first member and keeps the order of its members; a particle in no unit
  // keeps its place relative to the others. An input whose units are
  // contiguous is left as it is.
  std::vector<int32_t> first(anchors.size());
  std::iota(first.begin(), first.end(), 0);
  for (size_t p = 0; p != anchors.size(); ++p) {
    int32_t root = getRoot(anchors, p);
    first[root] = std::min(first[root], static_cast<int32_t>(p));
  }
  std::vector<int32_t> key(anchors.size());
  for (size_t p = 0; p != anchors.size(); ++p)
    key[p] = first[getRoot(anchors, p)];
  std::vector<int32_t> order(anchors.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    return std::make_pair(key[a], a) < std::make_pair(key[b], b);
  });
  return order;
}

llvm::StringRef mdir::driver::unitOrderRefusal(const Control &control) {
  if (control.minimize)
    return "a minimization keeps the particles in the order of the input";
  if (control.frames)
    return "a program of frames keeps the particles in the order of the "
           "input (D251)";
  if (control.distribution)
    return "a distributed run does not take the order of the units yet";
  return {};
}

UnitOrderChoice mdir::driver::resolveUnitOrder(const Control &control,
                                               const Topology *topology) {
  bool cells = takesCellOrder(control);
  UnitOrderChoice choice;
  auto off = [&](llvm::StringRef why) {
    choice.value = "OFF";
    choice.reason = why.str();
    choice.order = cells ? "CELLS" : "INPUT";
    return choice;
  };
  if (control.unitOrder == "OFF")
    return off("as requested");
  if (llvm::StringRef why = unitOrderRefusal(control); !why.empty())
    return off(why);
  if (!topology || !hasUnits(*topology))
    return off("the system has no units");
  if (control.unitOrder == "AUTO" && !control.reorder)
    return off("'spatial_order = false' keeps the particles in the order of "
               "the input");
  choice.value = "ON";
  choice.reason = control.unitOrder == "ON" ? "as requested"
                  : cells ? "the cells order their particles by unit"
                          : "the units are put together once";
  choice.order = cells ? "CELLS_BY_UNITS" : "UNITS";
  return choice;
}

bool mdir::driver::takesCellOrder(const Control &control) {
  return control.reorder && !control.minimize && !control.frames &&
         control.neighborStructure != NeighborStructure::Towers;
}

std::vector<int32_t> mdir::driver::getFixedUnitOrder(const Control &control,
                                                     const Topology *topology) {
  if (takesCellOrder(control) || !resolveUnitOrder(control, topology).isOn())
    return {};
  std::vector<int32_t> order = getUnitOrder(getUnitAnchors(*topology));
  if (isIdentity(order))
    order.clear();
  return order;
}

bool mdir::driver::isIdentity(llvm::ArrayRef<int32_t> order) {
  for (size_t k = 0; k != order.size(); ++k)
    if (order[k] != int32_t(k))
      return false;
  return true;
}

UnitCounts mdir::driver::countUnits(const Topology &topology,
                                    llvm::ArrayRef<int32_t> order) {
  size_t n = order.size();
  std::vector<int64_t> place(n);
  for (size_t k = 0; k != n; ++k)
    place[order[k]] = k;
  UnitCounts counts;
  for (size_t k = 0; k != n; ++k)
    counts.moved += order[k] != int32_t(k);

  // The units by their anchors, in places.
  std::vector<int32_t> anchors = getUnitAnchors(topology);
  std::vector<std::vector<int64_t>> units(n);
  for (size_t p = 0; p != n; ++p)
    units[getRoot(anchors, p)].push_back(place[p]);
  auto follows = [](const std::vector<int64_t> &members) {
    auto [low, high] = std::minmax_element(members.begin(), members.end());
    return size_t(*high - *low + 1) == members.size();
  };
  const std::vector<int64_t> widths{32, 128, 1024};
  std::vector<size_t> across(widths.size());
  for (const std::vector<int64_t> &members : units) {
    if (members.size() < 2)
      continue;
    ++counts.units;
    counts.widest = std::max(counts.widest, members.size());
    counts.widerThanWarp += members.size() > 32;
    counts.scattered += !follows(members);
    auto [low, high] = std::minmax_element(members.begin(), members.end());
    for (size_t w = 0; w != widths.size(); ++w)
      across[w] += *low / widths[w] != *high / widths[w];
  }
  for (size_t w = 0; w != widths.size(); ++w)
    counts.across.push_back({widths[w], across[w]});

  // The groups of the integration runs, and the warps of the first kernel
  // (emitIntegrationThread).
  std::vector<std::vector<int64_t>> groups;
  for (const Topology::Settle &settle : topology.settles)
    groups.push_back({place[settle.oxygen], place[settle.oxygen + 1],
                      place[settle.oxygen + 2]});
  for (const Topology::Shake &shake : topology.shakes) {
    std::vector<int64_t> members{place[shake.center]};
    for (unsigned hydrogen : shake.hydrogens)
      members.push_back(place[hydrogen]);
    groups.push_back(std::move(members));
  }
  if (groups.empty())
    return counts;
  size_t arity = 0;
  std::vector<int64_t> owner(n, -1);
  for (size_t g = 0; g != groups.size(); ++g) {
    arity = std::max(arity, groups[g].size());
    for (int64_t member : groups[g])
      owner[member] = g;
  }
  int64_t stride = 32 - (int64_t(arity) - 1);
  auto boundary = [&](int64_t k) -> int64_t {
    if (k >= int64_t(n))
      return n;
    if (int64_t g = owner[k]; g >= 0) {
      const std::vector<int64_t> &members = groups[g];
      auto [low, high] = std::minmax_element(members.begin(), members.end());
      if (follows(members) && *low < k)
        return *high + 1;
    }
    return k;
  };
  int64_t warps = (int64_t(n) + stride - 1) / stride;
  std::vector<int64_t> bounds;
  for (int64_t w = 0; w <= warps; ++w)
    bounds.push_back(boundary(w * stride));
  auto warpOf = [&](int64_t k) {
    return std::upper_bound(bounds.begin(), bounds.end(), k) - bounds.begin() -
           1;
  };
  for (const std::vector<int64_t> &members : groups) {
    std::set<int64_t> taken;
    for (int64_t member : members)
      taken.insert(warpOf(member));
    counts.acrossWarps += taken.size() > 1;
  }
  return counts;
}

llvm::json::Object mdir::driver::getUnitOrderRecord(const Control &control,
                                                    const Topology *topology) {
  UnitOrderChoice choice = resolveUnitOrder(control, topology);
  const char *structure =
      control.neighborStructure == NeighborStructure::Towers   ? "TOWERS"
      : control.neighborStructure == NeighborStructure::Groups ? "GROUPS"
      : control.neighborStructure == NeighborStructure::Matrix ? "MATRIX"
                                                                : "AUTO";
  llvm::json::Object record{
      {"requested", control.unitOrder},
      {"value", choice.value},
      {"category", "rule"},
      {"reason", choice.reason},
      {"inputs",
       llvm::json::Object{{"neighbor_structure", structure},
                          {"spatial_order", control.reorder},
                          {"units", topology && hasUnits(*topology)}}},
      {"order", choice.order}};
  bool rounding = choice.isOn();
  if (topology) {
    // The counts of the units in the order of the state where it does not
    // depend on the positions. Those of an order by cells and units follow
    // one another by its construction; the counts of an order by cells
    // and numbers would hold at the start only.
    bool fixed = choice.order == "INPUT" || choice.order == "UNITS";
    std::vector<int32_t> order;
    if (choice.order == "UNITS") {
      order = getUnitOrder(getUnitAnchors(*topology));
    } else {
      order.resize(topology->getNumParticles());
      std::iota(order.begin(), order.end(), 0);
    }
    UnitCounts counts = countUnits(*topology, order);
    // An order of the units that moves nothing leaves the program as it is
    // (Builder::build).
    if (choice.order == "CELLS_BY_UNITS")
      rounding = !isIdentity(getUnitOrder(getUnitAnchors(*topology)));
    record["units"] = int64_t(counts.units);
    record["widest"] = int64_t(counts.widest);
    record["wider_than_warp"] = int64_t(counts.widerThanWarp);
    if (fixed) {
      rounding = counts.moved != 0;
      llvm::json::Object across{{"warp", int64_t(counts.acrossWarps)}};
      for (auto [width, count] : counts.across)
        across[std::to_string(width)] = int64_t(count);
      record["moved"] = int64_t(counts.moved);
      record["scattered"] = int64_t(counts.scattered);
      record["across"] = std::move(across);
    }
  }
  record["changes_rounding"] = rounding;
  return record;
}
