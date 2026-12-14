// The roles of a TOWERS pair region (D[towers-pair-roles]).
//
// For every value v of the region the analysis keeps a set Z(v) of clauses.
// A clause is a conjunction of atoms "particle e of the pair lacks role c",
// e the target or the source; v is +0 or -0 whenever every atom of one of
// its clauses holds. Products take the clauses of either factor, sums only
// those that hold for both terms, and a select whose condition is "x == 0"
// takes the clauses of x for its zero branch. A product takes the clauses
// of one factor only when the other factor cannot be infinite, so that
// 0 * inf = NaN never counts as zero: the inverse powers of r, which
// overflow at small r, reach the result only through such a select.
#include "mdir/Conversion/TowersRoles.h"
#include "mdir/Dialect/MD/MDOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/bit.h"
#include <algorithm>
#include <cmath>

using namespace mlir;
using namespace mdir;
using namespace mdir::kernels;

namespace {
using Clause = uint32_t;
using Clauses = llvm::SmallVector<Clause, 8>;

// Keep the minimal clauses: a clause that contains another adds nothing.
// Dropping clauses only weakens Z(v), so a bound on their number is safe.
Clauses minimize(Clauses c) {
  std::sort(c.begin(), c.end(), [](Clause a, Clause b) {
    int pa = llvm::popcount(a), pb = llvm::popcount(b);
    return pa != pb ? pa < pb : a < b;
  });
  Clauses kept;
  for (Clause x : c)
    if (llvm::none_of(kept, [&](Clause k) { return (k & x) == k; }))
      kept.push_back(x);
  if (kept.size() > 64)
    kept.resize(64);
  return kept;
}
Clauses unite(const Clauses &a, const Clauses &b) {
  Clauses c(a);
  c.append(b.begin(), b.end());
  return minimize(c);
}
Clauses product(const Clauses &a, const Clauses &b) {
  Clauses c;
  for (Clause x : a)
    for (Clause y : b)
      c.push_back(x | y);
  return minimize(c);
}
const Clauses always{0u};

struct Analysis {
  md_exec::PairForOp term;
  Block &body;
  int64_t typeCount;
  TowersPairRoles roles;
  llvm::DenseMap<Value, Clauses> zero;
  llvm::DenseSet<Value> unbounded;

  Analysis(md_exec::PairForOp term, int64_t typeCount)
      : term(term), body(term.getKernel().front()), typeCount(typeCount) {}

  // The class of a role, added on first use; -1 beyond the bound.
  int role(int parameter, Value table, int64_t types) {
    for (auto [i, c] : llvm::enumerate(roles.classes))
      if (c.parameter == parameter && c.table == table)
        return i;
    if (int(roles.classes.size()) == towersMaxRoles)
      return -1;
    roles.classes.push_back({parameter, table, types});
    return roles.classes.size() - 1;
  }
  static Clause atom(int role, int endpoint) {
    return Clause(1) << (2 * role + endpoint);
  }

  // The particle input (parameter, endpoint) of a block argument.
  std::optional<std::pair<int, int>> input(Value v) {
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg || arg.getOwner() != &body || arg.getArgNumber() < 2)
      return std::nullopt;
    int n = arg.getArgNumber() - 2;
    return std::pair{n / 2, n % 2};
  }

  bool isZeroConstant(Value v) {
    return matchPattern(v, m_AnyZeroFloat()) || matchPattern(v, m_Zero());
  }

  const Clauses &get(Value v) {
    auto it = zero.find(v);
    if (it != zero.end())
      return it->second;
    Clauses c;
    if (isZeroConstant(v))
      c = always;
    else if (auto in = input(v);
             in && getElementTypeOrSelf(v.getType()).isF32() &&
             !isa<VectorType>(v.getType())) {
      int r = role(in->first, Value(), 0);
      if (r >= 0)
        c = {atom(r, in->second)};
    }
    return zero[v] = c;
  }

  bool isUnbounded(Value v) {
    if (unbounded.contains(v))
      return true;
    Attribute value;
    if (matchPattern(v, m_Constant(&value))) {
      auto finite = [](const APFloat &x) { return x.isFinite(); };
      if (auto f = dyn_cast<FloatAttr>(value))
        return !finite(f.getValue());
      if (auto d = dyn_cast<DenseFPElementsAttr>(value))
        return !llvm::all_of(d.getValues<APFloat>(), finite);
    }
    return false;
  }

  // The table role of a load, or -1.
  int tableRole(Value table, ValueRange indices) {
    if (indices.size() != 2)
      return -1;
    std::optional<std::pair<int, int>> ends[2];
    for (int k = 0; k < 2; ++k) {
      Value index = indices[k];
      if (auto cast = index.getDefiningOp<arith::IndexCastOp>())
        index = cast.getIn();
      else if (auto cast = index.getDefiningOp<arith::IndexCastUIOp>())
        index = cast.getIn();
      ends[k] = input(index);
      if (!ends[k] || !index.getType().isSignlessInteger())
        return -1;
    }
    if (ends[0]->first != ends[1]->first ||
        ends[0]->second == ends[1]->second)
      return -1;
    auto type = dyn_cast<MemRefType>(table.getType());
    if (!type || type.getRank() != 2 ||
        !getElementTypeOrSelf(type.getElementType()).isF32())
      return -1;
    int64_t types = 0;
    for (int64_t d : type.getShape()) {
      int64_t extent = ShapedType::isDynamic(d) ? typeCount : d;
      if (extent < 1 || extent > towersMaxRoleTypes)
        return -1;
      types = std::max(types, extent);
    }
    // A table inside the region could depend on the pair.
    if (table.getParentRegion() == &term.getKernel() ||
        term.getKernel().isAncestor(table.getParentRegion()))
      return -1;
    return role(ends[0]->first, table, types);
  }

  void visit(Operation &op) {
    if (op.getNumResults() != 1 || op.getNumRegions()) {
      for (Value r : op.getResults()) {
        zero[r] = {};
        unbounded.insert(r);
      }
      return;
    }
    Value result = op.getResult(0);
    auto z = [&](Value v) -> const Clauses & { return get(v); };
    auto inf = [&](Value v) { return isUnbounded(v); };
    Clauses c;
    bool unbound = llvm::any_of(op.getOperands(), inf);
    if (isa<arith::ConstantOp>(op)) {
      c = isZeroConstant(result) ? always : Clauses{};
      unbound = isUnbounded(result);
    } else if (auto mul = dyn_cast<arith::MulFOp>(op)) {
      if (!inf(mul.getRhs()))
        c = z(mul.getLhs());
      if (!inf(mul.getLhs()))
        c = unite(c, z(mul.getRhs()));
    } else if (auto fma = dyn_cast<math::FmaOp>(op)) {
      Clauses m;
      if (!inf(fma.getB()))
        m = z(fma.getA());
      if (!inf(fma.getA()))
        m = unite(m, z(fma.getB()));
      c = product(m, z(fma.getC()));
    } else if (auto div = dyn_cast<arith::DivFOp>(op)) {
      // 0 / y is zero for a finite nonzero constant y. Any other divisor may
      // be zero, and x / 0 is not finite.
      APFloat divisor(0.0f);
      bool constant = matchPattern(div.getRhs(), m_ConstantFloat(&divisor)) &&
                      divisor.isFiniteNonZero();
      if (constant)
        c = z(div.getLhs());
      else
        unbound = true;
    } else if (auto power = dyn_cast<math::FPowIOp>(op)) {
      APInt exponent;
      bool positive =
          matchPattern(power.getRhs(), m_ConstantInt(&exponent)) &&
          exponent.sgt(0);
      if (positive)
        c = z(power.getLhs());
      else
        unbound = true;
    } else if (isa<arith::NegFOp, arith::ExtFOp, arith::TruncFOp,
                   vector::BroadcastOp, vector::ExtractOp,
                   vector::ShapeCastOp>(op)) {
      c = z(op.getOperand(0));
    } else if (isa<arith::AddFOp, arith::SubFOp, arith::MaximumFOp,
                   arith::MinimumFOp, arith::MaxNumFOp, arith::MinNumFOp>(
                   op)) {
      c = product(z(op.getOperand(0)), z(op.getOperand(1)));
    } else if (auto elements = dyn_cast<vector::FromElementsOp>(op)) {
      c = always;
      for (Value v : elements.getElements())
        c = product(c, z(v));
    } else if (auto insert = dyn_cast<vector::InsertOp>(op)) {
      c = product(z(insert.getValueToStore()), z(insert.getDest()));
    } else if (auto select = dyn_cast<arith::SelectOp>(op)) {
      Value a = select.getTrueValue(), b = select.getFalseValue();
      c = product(z(a), z(b));
      if (auto cmp = select.getCondition().getDefiningOp<arith::CmpFOp>()) {
        Value x = isZeroConstant(cmp.getRhs())   ? cmp.getLhs()
                  : isZeroConstant(cmp.getLhs()) ? cmp.getRhs()
                                                 : Value();
        auto p = cmp.getPredicate();
        if (x && (p == arith::CmpFPredicate::OEQ ||
                  p == arith::CmpFPredicate::UEQ))
          c = unite(c, product(z(x), z(a)));
        else if (x && (p == arith::CmpFPredicate::ONE ||
                       p == arith::CmpFPredicate::UNE))
          c = unite(c, product(z(x), z(b)));
      }
    } else if (auto load = dyn_cast<memref::LoadOp>(op)) {
      int r = tableRole(load.getMemRef(), load.getIndices());
      if (r >= 0)
        c = {atom(r, 0), atom(r, 1)};
      unbound = false;
    } else if (auto lookup = dyn_cast<md::LookupOp>(op)) {
      int r = tableRole(lookup.getTable(), lookup.getIndices());
      if (r >= 0)
        c = {atom(r, 0), atom(r, 1)};
      unbound = false;
    } else if (isa<vector::LoadOp, memref::GetGlobalOp>(op) ||
               isa<MemRefType>(result.getType())) {
      // A table and the data loaded from it are taken as finite, like the
      // role tables above: a table entry that is infinite (an infinite C12
      // with a zero charge, say) gives NaN on the full pair list and zero
      // under the screen. The tables of the force field are finite.
      unbound = false;
    } else if (isa<arith::BitcastOp, arith::SIToFPOp, arith::UIToFPOp,
                   arith::CmpFOp, arith::CmpIOp>(op) ||
               isa<IntegerType, IndexType>(
                   getElementTypeOrSelf(result.getType()))) {
      // Data and integer arithmetic: finite, and not known to be zero.
    } else if (isa<math::SqrtOp, math::ErfOp, math::ErfcOp, math::TanhOp,
                   math::SinOp, math::CosOp, math::AbsFOp, arith::RemFOp>(
                   op)) {
      // Finite for finite operands, and not known to be zero. sqrt of a
      // negative operand and remf by zero give NaN; the regions take sqrt
      // of r^2 >= 0 and remf by a nonzero period only, so these are taken
      // as finite rather than marked unbounded, which would drop the
      // charge role of every Ewald and reaction-field region.
    } else {
      unbound = true;
    }
    zero[result] = std::move(c);
    if (unbound)
      unbounded.insert(result);
  }

  TowersPairRoles run() {
    for (Operation &op : body.without_terminator())
      visit(op);
    Clauses all = always;
    for (Value v : body.getTerminator()->getOperands())
      all = product(all, get(v));
    // The roles that the clauses name. A pair whose particles share none of
    // them is zero only if every choice of a lacking particle per role
    // contains a clause.
    Clause named = 0;
    for (Clause x : all)
      named |= x;
    llvm::SmallVector<TowersRoleClass, 4> used;
    llvm::SmallVector<int, 4> index;
    for (auto [i, c] : llvm::enumerate(roles.classes))
      if (named & (atom(i, 0) | atom(i, 1))) {
        index.push_back(i);
        used.push_back(c);
      }
    TowersPairRoles result;
    if (all.empty() || used.empty()) {
      result.reason = "no part of the pair region is zero by the roles of "
                      "its particles";
      return result;
    }
    if (llvm::is_contained(all, Clause(0))) {
      result.reason = "the pair region is zero for every pair";
      return result;
    }
    for (unsigned choice = 0; choice < (1u << index.size()); ++choice) {
      Clause lacking = 0;
      for (auto [k, i] : llvm::enumerate(index))
        lacking |= atom(i, (choice >> k) & 1);
      if (llvm::none_of(all, [&](Clause x) { return (x & lacking) == x; })) {
        result.reason = "a pair that shares none of the roles of its region "
                        "is not zero by the analysis";
        return result;
      }
    }
    result.classes = std::move(used);
    return result;
  }
};
} // namespace

TowersPairRoles mdir::kernels::analyzeTowersPairRoles(md_exec::PairForOp term,
                                                      int64_t typeCount) {
  return Analysis(term, typeCount).run();
}
