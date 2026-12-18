// Conversion of md_exec loops in the storage form to GPU kernels.
//
// Every op of md_exec becomes ops of the upstream gpu dialect, where the op
// is. See docs/ops.md, Section 10.8.

#include "DevicePME.h"
#include "TowersDispatch.h"
#include "DeviceCoupling.h"
#include "mdir/Conversion/AxisFFTEmitter.h"
#include "mdir/Conversion/BondedUnits.h"
#include "mdir/Conversion/Passes.h"
#include "mdir/Runtime/GroupsABI.h"
#include "mdir/Support/ForceWords.h"

#include "mdir/Conversion/MDExecKernels.h"
#include "mdir/Conversion/CompactionEmitter.h"
#include "mdir/Conversion/GroupsBuild.h"
#include "mdir/Conversion/MatrixBuild.h"
#include "mdir/Conversion/MDAlgLowering.h"
#include "mdir/Conversion/RaggedRows.h"
#include "mdir/Conversion/ReductionEmitter.h"
#include "mdir/Conversion/ScatterEmitter.h"
#include "mdir/Conversion/TraversePairs.h"
#include "mdir/Dialect/MD/MDDialect.h"
#include "mdir/Dialect/MD/MDOps.h"
#include "mdir/Dialect/MDAlg/MDAlgDialect.h"
#include "mdir/Dialect/MDAlg/MDAlgOps.h"
#include "mdir/Dialect/MDExec/NeighborCoverage.h"
#include "mdir/Dialect/MDRT/SegmentRegions.h"
#include "mdir/Dialect/MDExec/Algebra.h"
#include "mdir/Dialect/MDExec/DevicePolicy.h"
#include "mdir/Dialect/MDExec/Independence.h"
#include "mdir/Dialect/MDExec/MDExecDialect.h"
#include "mdir/Dialect/MDExec/MDExecOps.h"
#include "mdir/Dialect/MDExec/StorageSet.h"
#include "mdir/Dialect/MDExec/Transfers.h"
#include "mdir/Dialect/MDExec/Scatter.h"
#include "mdir/Dialect/MDRT/MDRTDialect.h"
#include "mdir/Dialect/MDRT/MDRTOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Utils/GPUUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/xxhash.h"

using namespace mlir;
using namespace mdir;
using namespace mdir::kernels;

#include <functional>
#include <limits>

static const char *const spatialOrderName = "mdrt_gpu_spatial_order";
static const char *const cellWidthName = "mdrt_gpu_cell_width";
static const char *const buildNeighborsName =
    "mdrt_gpu_build_neighbors_matrix";
static const char *const countBuildName = "mdrtCountBuild";
static const char *const flagStartName = "mdrtFlagStart";
static const char *const flagFinishName = "mdrtFlagFinish";
static const char *const flagTakeName = "mdrtFlagTake";
static const char *const flagMemoryName = "mdrtFlagMemory";
/// The renumbered members, the incidence structures, and the copies of the
/// members on the device that the runtime keeps (mdrt_cuda.c,
/// D253).
static const char *const tuplesRenumberName = "mdrtDeviceTuplesRenumber";
static const char *const tuplesIncidenceName = "mdrtDeviceTuplesIncidence";
static const char *const tuplesMembersName = "mdrtDeviceTuplesMembers";
static const char *const tuplesReleaseName = "mdrtDeviceTuplesRelease";
/// The release of an incidence structure, a buffer of ragged rows.
static const char *const tuplesReleaseRowsName =
    "mdrtDeviceTuplesReleaseRows";
/// Counts a build at an interval that found the structure no longer valid
/// (D88).
static const char *const countLateBuildName = "mdrtCountLateBuild";
static const char *const noteGroupsName = "mdrtNoteGroups";
static const char *const createGroupsName = "mdrtGroupsCreate";
static const char *const createMatrixName = "mdrtMatrixCreate";
static const char *const matrixEntriesName = "mdrtMatrixEntries";
static const char *const growMatrixName = "mdrtMatrixGrow";
static const char *const groupsBufferName = "mdrtGroupsBuffer";
static const char *const growGroupsName = "mdrtGroupsGrow";
static const char *const builtGroupsName = "mdrtGroupsBuilt";
static const char *const reserveBlockOfName = "mdrtGroupsReserveBlockOf";
static const char *const placedGroupsName = "mdrtGroupsPlaced";
static const char *const checkPrunedName = "mdrtCheckPruned";
/// The candidates and the slots of the pairs of images of a learned
/// potential (D277).
static const char *const createEdgesName = "mdrtEdgesCreate";
static const char *const reserveEdgesName = "mdrtEdgesReserve";
static const char *const edgesBufferName = "mdrtEdgesBuffer";

/// The threads that share the row of one particle in a loop over pairs or
/// tuples. A particle has hundreds of neighbors, and a thread for each
/// particle leaves most of a device idle for a system of thousands; the
/// tuples of a few particles, such as the dihedrals of a protein, would
/// make those threads the longest.

/// The slots of the buffers of the results of global sums, for each type.
static const int64_t resultCapacity = 1024;

namespace {

/// The storage of a neighbor matrix. The buffers are on the device, the
/// state of the structure is on the host.
struct Neighbors {
  /// The number of particles.
  Value size;
  /// The number of neighbors of each place in the order of the cells of
  /// the last build; the particle at each place (D86). The runtime holds
  /// the rows of the places of the neighbors, by `handle`, and makes them
  /// wider when a build finds them too narrow (getMatrixEntries).
  Value counts;
  Value order;
  /// The number of neighbors that a row holds at first.
  Value width;
  /// The configuration and the cell that the structure was built at.
  Value reference;
  Value box;
  /// Whether the structure has been built, and how often; the refreshes
  /// since the last build (the policy `interval`).
  Value valid;
  Value builds;
  Value age;
  /// The incidence structure of the pairs that the structure leaves out,
  /// or null.
  Value excluded;
  /// What the runtime holds the buffers of the structure by.
  Value handle;
  /// A structure of groups of 16 (D89): the runtime holds its buffers,
  /// which grow when a build finds them too small, by `handle`, and gives
  /// them where they are used (getGroupsBuffers). `placeOf` is the place
  /// of each particle. `sizes`, on the host, holds the places, the longest
  /// list and the blocks of the last build.
  bool groups = false;
  Value placeOf;
  Value sizes;
  /// A dual list (D114): the loops over pairs take the inner list, which
  /// was pruned at the configuration `prunedReference` in the cell
  /// `prunedBox`. A structure of groups has both, whether it is dual or
  /// not; `dual` is set where a refresh keeps it dual.
  bool dual = false;
  Value prunedReference;
  Value prunedBox;
  /// Whether the last refresh of a dual list pruned it, on the host: the
  /// frames of the positions that the pruning left (mdrtGroupsPlaced) are
  /// then those of a loop over pairs that follows it at the same positions
  /// (D268).
  Value prunedNow;
  /// The pairs of images that `md_exec.build_edges` takes from a matrix
  /// (D277): each build counts the candidates of each
  /// particle, gives it the slots at its offset, and writes the candidates
  /// there, which the runtime holds by `edgesHandle` with the slots; the
  /// counts (of candidates at a build, of pairs within the cutoff after a
  /// step) and the offsets are on the device, and their copies to make the
  /// offsets on the host.
  bool edges = false;
  Value edgesHandle;
  Value edgeCounts, edgeOffsets;
  Value hostEdgeCounts, hostEdgeOffsets;
  /// The number that the runtime gave the last build of the slots, on the
  /// host: no two builds in a process have the same.
  Value edgeSerial;
  /// A list of units (D417, D419): a structure of
  /// groups over units (SegmentedState), held apart so that the structure
  /// stays small.
  std::shared_ptr<struct SegmentedState> segmented;
};

/// The units of a list of units: `units` units of `kinds` taken kinds and
/// the rest, over the structure's `size` particles. Each unit's reference
/// particle, the value of the traversal's `order` at its place, and the
/// unit of each particle of the rest (-1 for another) are on the device,
/// with the members of the units of the taken kinds; the end of the units
/// of each rank (the rest rank 0, kind f rank K - f) and the covering
/// radius of each rank are on the host. `moved` and `farthest` take the
/// test of a refresh.
struct SegmentedState {
  unsigned kinds = 0;
  Value units;
  SmallVector<Value> rankEnd;
  SmallVector<double> extents;
  Value unitRef, unitValue, unitOfParticle;
  /// The place where each rank begins, and the end of the places (K + 2),
  /// on the device: the build writes it, and the traversal takes the kind
  /// of a place from it.
  Value rankPlaces;
  Value moved, farthest, movedInner, farthestInner;
  double cutoff = 0.0;
  /// The type of the list, with its kinds' shapes and extents.
  mdrt::SegmentedPairsType type;
};

using kernels::GroupBuffers;
using kernels::InnerLists;
using kernels::PruneBuffers;
using kernels::PruneContext;

/// Where the global sums and maxima of a loop arrive: numbers on the
/// device, and the buffer of the host that they are copied to.
struct Cell {
  Value device;
  Value host;
  int64_t capacity = 0;
};

/// A flag that the threads of a kernel set: one value in memory of the host
/// that the runtime maps for the device (mdrtFlagMemory, D118), which the
/// runtime reads after an event and clears (mdrtFlagStart and
/// mdrtFlagFinish, D113).
struct Flag {
  Value device;
};

/// The traversal of a list of units that prunes for the refresh `refresh`
/// in its loop (D421, as D284 for the groups): the first
/// op that takes the refresh's result, in its block, at its positions and
/// in its cell, reading the inner records; or null.
static md_alg::TraversePairsOp
getSegmentsFusedLoop(md_exec::RefreshSegmentedPairsOp refresh) {
  Value result = refresh.getResult();
  for (Operation *op = refresh->getNextNode(); op; op = op->getNextNode()) {
    bool uses = false;
    op->walk([&](Operation *inner) {
      uses |= llvm::is_contained(inner->getOperands(), result);
    });
    if (!uses)
      continue;
    auto loop = dyn_cast<md_alg::TraversePairsOp>(op);
    if (!loop || !loop.isSegmented() || loop.isBufferForm() ||
        !loop.getInner() || loop.getPositions() != refresh.getPositions() ||
        loop.getCell() != refresh.getCellMutable().get())
      return {};
    return loop;
  }
  return {};
}

/// The loop over pairs over groups that prunes for the refresh `refresh`
/// (D284), as convert-md-exec-to-md-alg marked it, or null.
static md_alg::TraversePairsOp
getFusedPruning(md_exec::RefreshNeighborsOp refresh) {
  for (Operation *user : refresh.getResult().getUsers())
    if (auto loop = dyn_cast<md_alg::TraversePairsOp>(user))
      if (loop.getPruneGroups())
        return loop;
  return {};
}

/// Whether `op`, or an op within it, may write `buffer`: by its memory
/// effects, or, for an op that does not state them, by taking it.
static bool writesBuffer(Operation *op, Value buffer) {
  bool writes = false;
  op->walk<WalkOrder::PreOrder>([&](Operation *inner) {
    if (writes)
      return WalkResult::interrupt();
    if (auto effects = dyn_cast<MemoryEffectOpInterface>(inner)) {
      SmallVector<MemoryEffects::EffectInstance> list;
      effects.getEffects(list);
      for (const MemoryEffects::EffectInstance &effect : list)
        if (isa<MemoryEffects::Write>(effect.getEffect()) &&
            (effect.getValue()
                 ? effect.getValue() == buffer
                 : llvm::is_contained(inner->getOperands(), buffer)))
          writes = true;
      // The effects of an op with regions of its own kernel are its own.
      return inner->hasTrait<OpTrait::HasRecursiveMemoryEffects>()
                 ? WalkResult::advance()
                 : WalkResult::skip();
    }
    if (inner->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
      return WalkResult::advance();
    if (llvm::is_contained(inner->getOperands(), buffer))
      writes = true;
    return WalkResult::advance();
  });
  return writes;
}

class Lowering {
public:
  Lowering(ModuleOp module, int64_t blockSize, int64_t rowLanes,
           bool fuseRows, bool fuseIntegration, bool deterministic,
           bool tuplesOnce, bool fuseCenters)
      : module(module), context(module.getContext()), blockSize(blockSize),
        rowLanes(rowLanes), fuseRows(fuseRows),
        fuseIntegration(fuseIntegration), deterministic(deterministic),
        tuplesOnce(tuplesOnce), fuseCenters(fuseCenters) {
    // A module with a triclinic cell lowers every cell to the vector of six,
    // a_x, b_y, c_z, b_x, c_x, c_y; one without, to the three edges.
    module.walk([&](md::TriclinicCellOp) { triclinic = true; });
  }

  LogicalResult run();
  /// Returns true if `op`, an op inside it, or a function that it calls
  /// may allocate or free memory of the device. A function of the runtime without a body
  /// may, unless it was audited not to.
  bool allocates(Operation *op);
  LogicalResult lowerOnSide(Operation *at,
                            llvm::function_ref<LogicalResult()> lower);

  /// Whether the renumbered members of the tuples, their incidence
  /// structures, and the copies of the members on the device are taken from
  /// the runtime, which may keep them from one activation of an embedding
  /// program to the next (`kept-tuples`, D253).
  bool keptTuples = false;
  /// With `keptTuples`: whether the structures are built on the device, by
  /// kernels of the module (`device-tuples`, D257).
  bool deviceTuples = false;
  /// Whether each refresh of a dual list counts the pairs within the cutoff
  /// in its outer and inner lists and hands the counts to the runtime,
  /// which stops the run if they differ (`check-pruning`,
  /// D268).
  bool checkPruning = false;
  bool dumpSegments = false;
  /// How a loop over pairs over groups (md_alg.traverse_pairs) is lowered:
  /// by its SIMT schedule, or, for the contract test of D415,
  /// by its serial definition on the host over copies of its buffers, in
  /// order, in reverse, or with the magnitudes of the terms.
  std::string traverseOracle = "simt";
  /// Whether the first loop over pairs after a refresh of a dual list, at
  /// the same positions and in the same cell, prunes the inner list in its
  /// own kernel, a warp a group, where the refresh prunes, from
  /// `fusePruningGroups` groups (`fuse-pruning`, D284).
  bool fusePruning = false;
  /// Whether an integration run takes further stages (D482).
  bool chainIntegration = true;
  int64_t fusePruningGroups = 0;
  /// The entry of the launch policy for the target's architecture
  /// (DevicePolicy.h, D420): the block memory of the
  /// strategies and the lanes of PME's gathering.
  md_exec::policy::LaunchPolicy launch = md_exec::policy::kDefaultLaunch;
  /// The entry of the schedule of lists of units (D421).
  md_exec::policy::SegmentsPolicy segmentsPolicy =
      md_exec::policy::kDefaultSegments;
  /// The units of a column of the build over units: the policy's, or the
  /// option's (`segments-column-units`).
  double segmentsColumnUnits = md_exec::policy::kDefaultSegments.columnUnits;
  /// The particles of a column of the groups' build: the policy's, or the
  /// option's (`groups-column-particles`).
  double groupsColumnParticles =
      md_exec::policy::kDefaultGroups.columnParticles;
  /// An opt-in compiler strategy for the integer scans of the groups build.
  bool singlePassGroupScan = false;
  /// Whether the arithmetic of the coupling step on the global sums runs on
  /// the device (`device-coupling`, D452).
  bool deviceCoupling = false;
  /// Whether the loops over tuples of the module may add to their members
  /// in the order of the threads: no loop over tuples states `fixed_order` for
  /// a value it reduces. The members of the tuples go to the device for such
  /// loops, which evaluate each tuple once; this is the module-wide form of
  /// `evaluatesOnce`, which the mode decided before D301.
  bool tuplesMayReorder = true;
  int bondedUnits = 0;

private:
  struct BondedPlan {
    Value handle, place, members, words;
    Operation *setup;
  };
  DenseMap<Value, BondedPlan> bondedPlans;
  DenseMap<Operation *, SmallVector<Operation *>> towerConsumers;
  struct TowerPublication {
    Value words;
    bool last, overwrite;
  };
  DenseMap<Operation *, TowerPublication> bondedTowerWords;
  DenseMap<std::pair<Block *, Value>, std::pair<Value, Value>> bondedStorage;
  bool usesBondedUnits(md_exec::TupleForOp op) {
    if (!bondedUnits || !deviceTuples || op.getArity() > 5 ||
        op.getOuts().size() != 1)
      return false;
    if (!op->hasAttr("mdir.bonded_force"))
      return false;
    auto out = cast<MemRefType>(op.getOuts()[0].getType());
    Type slot = op.getKernel().front().getArgument(0).getType();
    return getElementTypeOrSelf(slot).isF32() && out.getRank() == 2 &&
           out.getDimSize(1) == 3 && llvm::none_of(op.getReduce(), [](Value v) {
             return v.getType().isInteger(1);
           });
  }
  void clearBondedWords(OpBuilder &builder, Location loc, Value particles,
                        Value words) {
    launchOver(builder, loc, particles, [&](OpBuilder &body, Value atom) {
      for (int c = 0; c < 3; ++c)
        memref::StoreOp::create(body, loc,
                                createZero(body, loc, body.getI64Type()), words,
                                ValueRange{atom, createIndex(body, loc, c)});
    });
  }
  LogicalResult launchOnceTuple(OpBuilder &builder, md_exec::TupleForOp op,
                                Value members, Value count, Value box,
                                Value inverse);
  LogicalResult lowerBondedUnits(ArrayRef<md_exec::TupleForOp> loops,
                                 md_exec::TupleForOp correction = {});
  LogicalResult checkBondedUnits(ArrayRef<md_exec::TupleForOp> loops,
                                 OpBuilder &at, OpBuilder &setup, Value box,
                                 Value inverse, Value size);

  /// An entry of the runtime's store for a tuple set built on the device:
  /// its handle, whether the code builds it, and its buffers on the device.
  struct DeviceTuples {
    Value handle, build, file, renumbered, ids, particles;
    int64_t arity = 0;
  };
  /// The entries taken where the members are renumbered, by the result of
  /// the renumbering.
  DenseMap<Value, DeviceTuples> deviceTuplesOf;
  /// The identities compared with the store's order, in a block.
  llvm::DenseSet<std::pair<Value, Block *>> comparedOrders;
  Value callRuntime(OpBuilder &builder, Location loc, StringRef name,
                    ValueRange arguments, Type result, bool memrefs);
  void compareOrder(Operation *op, Value ids);
  DeviceTuples takeOnDevice(Operation *op, Value members, Value ids,
                            Value particles);
  void buildOnDevice(md_exec::BuildIncidenceOp op, const DeviceTuples &tuples);
  /// A call of the runtime function `name` with `members`, a buffer of the
  /// host, as a buffer of any arity, and `other` if it is given, which gives
  /// a buffer of the type `type`; the runtime takes the buffer back before
  /// the end of the block of `op`.
  Value takeFromRuntime(Operation *op, StringRef name, Value members,
                        Value other, MemRefType type);
  /// The members that the runtime has renumbered.
  llvm::DenseSet<Value> runtimeMembers;

  LogicalResult lowerFunction(func::FuncOp function);
  void releaseStack(func::FuncOp function);
  LogicalResult lowerOp(Operation *op);

  void lowerEmptyNeighbors(md_exec::EmptyNeighborsOp op);
  /// The state of a list of units, its unit tables formed once from the
  /// relations of its kinds and anchors (D419).
  LogicalResult lowerEmptySegmentedPairs(md_exec::EmptySegmentedPairsOp op);
  LogicalResult lowerRefreshSegmentedPairs(md_exec::RefreshSegmentedPairsOp op);
  LogicalResult lowerBuildSegmentedPairs(md_exec::BuildSegmentedPairsOp op);
  /// The writer of a list of units (D422): one kernel,
  /// a thread a unit, that packs the frames, tests the reference points, and
  /// checks the extents; its results are flags read where the refresh
  /// takes them.
  LogicalResult lowerWriteUnitFrames(md_exec::WriteUnitFramesOp op);
  /// The frames of a list of units, as the runtime holds them: the anchors,
  /// the offsets of the members, and the fields of `sources`, `maxMembers`
  /// rows a place.
  struct UnitFrameBuffers {
    Value anchors, offsets;
    SmallVector<Value> fields, sources;
    unsigned maxMembers = 1;
  };
  /// The cell of a writer: its box and inverse in f64 and in f32, and the
  /// shifts of the places.
  struct UnitCell {
    Value box, inverse, box32, inverse32, shifts;
  };
  /// What a frame was formed from: the particles of the members, the
  /// anchor's position, and the members' offsets in f64 and f32.
  struct UnitFrameValues {
    SmallVector<Value> particles;
    Value x0;
    SmallVector<Value> h64, h32;
  };
  /// The frames that the refresh of a list left, by the refresh's result:
  /// at which positions and cell, with which fields.
  struct UnitFramesAt {
    Value positions, cell;
    SmallVector<Value> fields;
  };
  llvm::DenseMap<Value, UnitFramesAt> unitFrames;
  /// The loops over lists of units that read their writer's frames, and the
  /// check of the rule of the writer before any op is lowered: after the
  /// last writer of the positions, before the first reader of the frames.
  llvm::DenseSet<Operation *> framedLoops;
  LogicalResult checkUnitFrames(func::FuncOp function);
  SmallVector<Value> getFramedFields(md_exec::RefreshSegmentedPairsOp refresh);
  Value getUnitFrame(OpBuilder &builder, Location loc, Value handle,
                     int64_t which, int64_t rows);
  Value getUnitFrameField(OpBuilder &builder, Location loc, Value handle,
                          int64_t which, int64_t rows, Type element);
  UnitFrameBuffers getUnitFrameBuffers(OpBuilder &builder, Location loc,
                                       const Neighbors &structure,
                                       ArrayRef<Value> fields);
  UnitCell getUnitCell(OpBuilder &builder, Location loc,
                       const Neighbors &structure, Value box);
  /// Writes the frame of the unit `held` of kind `kind` at `place`.
  UnitFrameValues emitUnitFrame(OpBuilder &at, Location loc,
                                const Neighbors &structure,
                                const UnitFrameBuffers &frames,
                                const UnitCell &cell, unsigned kind,
                                Value held, Value place, Value positions);
  /// Packs the frames of every place of the list, an empty place as zeros.
  void emitPackUnitFrames(OpBuilder &builder, Location loc,
                          const Neighbors &structure, Value positions,
                          Value box, ArrayRef<Value> fields);
  /// The build of a list of units at `positions` (emitSegmentsBuild of
  /// GroupsBuild.h), with its reach checked against the cell.
  LogicalResult emitSegmentsBuild(OpBuilder &builder, Location loc,
                                  const Neighbors &structure, Value positions,
                                  Value box, double reach);
  /// Prunes the records of a dual list of units into its inner records,
  /// each segment with its inner reach (D114).
  void emitSegmentsPrune(OpBuilder &builder, Location loc,
                         const Neighbors &structure, Value positions,
                         Value box, double innerReach);
  /// What the pruning of a record of a list of units takes, made on the
  /// host where the frames of the pruning are: the buffers, the frames, and
  /// the square of each segment's widened inner reach.
  struct SegmentsPrune {
    PruneContext ctx;
    SmallVector<Value> reach2;
    Value entries, masks, groups, counts, offsets;
    unsigned segments = 0;
  };
  SegmentsPrune getSegmentsPrune(OpBuilder &builder, Location loc,
                                 const Neighbors &structure, Value box,
                                 double innerReach);
  /// The warp's pruning of record `w` (index) in its lanes (`lane`, i32):
  /// the entries that keep a pair within the reach of their segment are
  /// numbered from `cursor` (i32), in the order of the record, and entry n
  /// is written to the inner records at `base` + n (index); with `low` and
  /// `high` (i32), only those with n in [low, high), at `base` + n - low.
  /// Returns their number, in every lane.
  Value emitSegmentsPruneRecord(OpBuilder &b, Location loc,
                                const SegmentsPrune &prune, Value w,
                                Value lane, Value base, Value cursor,
                                Value low = Value(), Value high = Value());
  /// Counts record `w` as active where `kept` (i32) is not zero, for the
  /// active units (D268).
  void emitSegmentsRecordActive(OpBuilder &b, Location loc,
                                const SegmentsPrune &prune, Value w,
                                Value kept);
  /// The traversal that prunes for each refresh of a dual list of units in
  /// its loop (D421), and the inner reach.
  DenseMap<Operation *, double> fusedSegmentsPruning;
  LogicalResult lowerSpatialOrder(md_exec::SpatialOrderOp op);
  void lowerPermute(md_exec::PermuteOp op);
  void lowerNonzero(md_exec::NonzeroOp op);
  LogicalResult lowerRefreshNeighbors(md_exec::RefreshNeighborsOp op);
  LogicalResult lowerParticleFor(md_exec::ParticleForOp op);
  /// Lowers a scatter-accumulate (D291): a thread a value, with
  /// an atomic of the device or the table of a block.
  LogicalResult lowerScatterAdd(md_exec::ScatterAddOp op);
  LogicalResult lowerPairFor(md_exec::PairForOp op);
  /// Lowers a loop over pairs over groups (D415) where it
  /// stands: its SIMT schedule through the host of TraversePairs.h, or its
  /// serial definition with `traverseOracle`.
  LogicalResult lowerTraversePairs(md_alg::TraversePairsOp op);
  LogicalResult lowerTraversePairsSerial(md_alg::TraversePairsOp op,
                                         const Neighbors &structure);
  friend class GroupsHost;
  /// Sets the execution choices of each md_alg.traverse_pairs of
  /// `function` that need md_exec's view of the program, after the moves
  /// of the reciprocal sums (D113): `frames`, where the loop follows its
  /// refresh at the same positions and in the same cell with nothing
  /// between that may write the positions (D268); and with `fusePruning`,
  /// `prune(G, R)` on the first such loop that takes the refresh's result
  /// (D284).
  void findSharedFrames(func::FuncOp function, md_exec::BufferAliases &aliases);
  /// The buffers of the structure of groups `handle`, as they are where
  /// `builder` is.
  GroupBuffers getGroupsBuffers(OpBuilder &builder, Location loc,
                                Value handle);
  /// The inner list of the dual list of groups `handle` (D114).
  InnerLists getInnerLists(OpBuilder &builder, Location loc, Value handle);
  /// The buffer `which` of the shared group-buffer ABI.
  Value getGroupsBuffer(OpBuilder &builder, Location loc, Value handle,
                        MdrtGroupsSlot which);
  /// The buffers of the pruning of the dual list `handle` besides the inner
  /// list (D268).
  PruneBuffers getPruneBuffers(OpBuilder &builder, Location loc,
                               Value handle);
  /// The positions of the places of `handle` in the frames of their groups
  /// at its last pruning, in f32.
  Value getGroupsPlaced(OpBuilder &builder, Location loc, Value handle);
  /// The groups of the last build of `structure`, and the blocks of its
  /// longest list (at least one).
  std::pair<Value, Value> getGroupsShape(OpBuilder &builder, Location loc,
                                         const Neighbors &structure);
  /// Makes the block of each group's list by its number in the list, after
  /// a build of the structure of groups `structure`, for the prunings of a
  /// dual list (D268).
  void emitGroupsBlockIndex(OpBuilder &builder, Location loc,
                            const Neighbors &structure);
  /// Writes the positions `positions` of the `places` places of `buffers`
  /// in the frames of their groups in the cell `box` to `placed`, in f32,
  /// as the loop over pairs takes them; with `reference`, the positions of
  /// the `particles` particles as they are stored there; and zero to the
  /// first `length` elements of each buffer of `cleared`.
  void emitFramePositions(OpBuilder &builder, Location loc,
                          const GroupBuffers &buffers, Value places,
                          Value positions, Value box, Value placed,
                          Value reference, Value particles,
                          ArrayRef<std::pair<Value, Value>> cleared);
  /// Counts the pairs within `cutoff` in the outer list of the dual list
  /// `structure` and in its inner list through its active units, at the
  /// positions `positions`, and hands them to the runtime, which stops the
  /// run if they differ (`check-pruning`, D268).
  void emitPruneCheck(OpBuilder &builder, Location loc,
                      const Neighbors &structure, Value positions, Value box,
                      double cutoff);
  /// Prunes the inner list of the dual list `structure` from its outer one
  /// at the positions `positions` in the cell `box`, with the reach
  /// `reach`, and remembers the configuration and the cell (D114).
  void emitGroupsPrune(OpBuilder &builder, Location loc,
                       const Neighbors &structure, Value positions,
                       Value box, double reach);
  /// The first part of a pruning: remembers the cell, counts the pruning,
  /// moves the positions into the frames of their groups and copies the
  /// configuration (emitFramePositions), and clears the counts of the
  /// active units (D268). The loop over pairs that prunes
  /// (D284) takes the rest.
  void emitPruneFrames(OpBuilder &builder, Location loc,
                       const Neighbors &structure, Value positions,
                       Value box);
  /// What the kernels of a pruning with the reach `reach` in the cell `box`
  /// take, made on the host where `builder` is.
  PruneContext getPruneContext(OpBuilder &builder, Location loc,
                               const Neighbors &structure, Value box,
                               double reach);
  /// What the warp of group `group` (an index) does in a pruning, `lane`
  /// (an i32) its lane: it writes the entries of the outer list of the
  /// group with a pair within the reach to the front of the blocks of the
  /// group, the number each block holds, and the counts of the active
  /// units. Returns the number of entries it kept (an i32).
  Value emitPruneGroup(OpBuilder &b, Location loc, const PruneContext &ctx,
                       Value group, Value lane);
  /// Lists the active units after the warps of the groups (D268).
  void emitActiveUnits(OpBuilder &builder, Location loc,
                       const PruneContext &ctx);
  /// Whether a loop over pairs prunes for its refresh, on the host: from
  /// `groups` groups of the last build of `structure` (D284). The
  /// refresh and the loop decide by this one test.
  Value takesFusedPruning(OpBuilder &builder, Location loc,
                          const Neighbors &structure, int64_t groups);
  /// The rows of the neighbor matrix `handle`, as they are where `builder`
  /// is.
  Value getMatrixEntries(OpBuilder &builder, Location loc, Value handle);
  /// The candidates (`which` 0) or the slots (1) of the pairs of images of
  /// `handle`, as the last build left them (D277).
  Value getEdgesBuffer(OpBuilder &builder, Location loc, Value handle,
                       int64_t which);
  /// After a build of the matrix `structure` at `positions` in the cell
  /// `box`: the candidates of the pairs of images of each particle within
  /// `reach`, their offsets, and the candidates in their slots.
  void emitEdgeSlots(OpBuilder &builder, Location loc,
                     const Neighbors &structure, Value positions, Value box,
                     double reach);
  LogicalResult lowerBuildEdges(md_exec::BuildEdgesOp op);
  /// Writes the slots of the pairs of images of `structure` within `cutoff`
  /// at `positions` (D277), as `md_exec.build_edges` does.
  void emitEdgesWithin(OpBuilder &builder, Location loc,
                     const Neighbors &structure, Value positions, Value box,
                     double cutoff);

  /// A loop whose kernel applies batched stages runs in tiles of rows
  /// (D293, docs/ml4-ir.md, Section 8.3): for each level
  /// of the stages, a kernel packs the operands of the tile's rows and the
  /// bodies are called on them; a last kernel unpacks the results and runs
  /// the rest of the kernel. Over pairs, the rows are the slots of the pairs
  /// of images, and a center adds up its rows in one thread.
  LogicalResult lowerStagedPairFor(md_exec::PairForOp op);
  LogicalResult lowerStagedParticleFor(md_exec::ParticleForOp op);
  LogicalResult lowerTupleFor(md_exec::TupleForOp op);
  void lowerBuildIncidence(md_exec::BuildIncidenceOp op);
  void lowerRenumber(md_exec::RenumberOp op);
  /// Frees `buffer`, a buffer of the device, where the block of `op` ends.
  void freeDeviceAtEndOfBlock(Operation *op, Value buffer);

  /// The storage of the neighbor structure `structure`.
  LogicalResult getNeighbors(Operation *op, Value structure,
                             Neighbors &storage);

  /// Builds `structure` at the configuration `positions`: the lists of a
  /// structure of groups (emitGroupsBuild) or the rows of a matrix, then
  /// what every build records (finishBuild).
  LogicalResult emitBuild(OpBuilder &builder, Location loc,
                          const Neighbors &structure, Value positions,
                          Value box, double reach, double cellWidth);
  /// Stops the run, through the runtime, if `notNumbers` positions, as a
  /// build counted them, are not numbers (D107).
  void emitStopNotNumbers(OpBuilder &builder, Location loc, Value notNumbers);
  LogicalResult emitGroupsBuild(OpBuilder &builder, Location loc,
                                const Neighbors &structure, Value positions,
                                Value box, double reach);
  LogicalResult finishBuild(OpBuilder &builder, Location loc,
                            const Neighbors &structure, Value positions,
                            Value box);

  /// Launches a kernel with one thread for each of `count` items. `body`
  /// emits what the thread of an item does.
  gpu::LaunchOp launchOver(OpBuilder &builder, Location loc, Value count,
                           function_ref<void(OpBuilder &, Value)> body);

  /// Launches a kernel with a group of threads for each of `count`
  /// particles, which share its row (RowLanes). With `order`, the order of
  /// the cells of a neighbor matrix, an item is a place, and a place that
  /// the build left empty (D107) is not valid.
  /// What a launch of rows holds besides its rows: block memory, and what
  /// its kernel does before and after them (the table of a block,
  /// D291).
  struct RowExtras {
    ArrayRef<Type> attributions;
    function_ref<void(OpBuilder &, gpu::LaunchOp)> before;
    function_ref<void(OpBuilder &)> after;
  };
  void launchRows(
      OpBuilder &builder, Location loc, Value count,
      function_ref<void(OpBuilder &, Value, const RowLanes &)> body,
      Value order = Value(), const RowExtras *extras = nullptr);


  /// Gives the kernel of `launch` the values from outside as it can take
  /// them. A kernel takes numbers and buffers as arguments: a vector enters
  /// as its elements. A constant becomes a constant of the kernel.
  void bringIn(gpu::LaunchOp launch);

  /// Adds up what each of `contributions` holds for `size` particles, or
  /// takes the maximum, and returns the results on the host. `partials`
  /// take the results of the chunks.
  ///
  /// All of them are reduced by one pair of kernels, and the results
  /// reach the host in one copy for each type of number.
  /// The runs of loops that are lowered together, by their last loop, and
  /// the loops of the runs.
  DenseMap<Operation *, SmallVector<Operation *>> rows;
  /// The members on the device of each incidence structure on the device.
  DenseMap<Value, Value> members;
  /// Whether a loop over tuples evaluates each tuple once, adding to its
  /// members with atomics: by default, for a loop that is not over disjoint
  /// tuples and adds to its destinations, where the stated algebra of every
  /// value it reduces allows another order (D301). Its
  /// global sums are summed by a thread a particle over the tuples it takes
  /// (D103), which groups them otherwise than the rows of the particles do:
  /// a `fixed_order` sum (the deterministic mode) takes the rows.
  bool evaluatesOnce(md_exec::TupleForOp op) {
    if (!tuplesOnce || op.getDisjoint() || !everythingAllowsReorder(op))
      return false;
    for (unsigned i = 0, e = op.getOuts().size(); i != e; ++i)
      if (op.overwrites(i))
        return false;
    return true;
  }
  DenseSet<Operation *> inRows;

  /// Whether the stated algebra of every destination of `op` (a loop over
  /// pairs or tuples, or `scatter_add`) allows its values to be added in
  /// an order that the threads decide (D301). The pass
  /// refuses an op without an algebra before it lowers any.
  static bool destinationsAllowReorder(Operation *op) {
    std::optional<SmallVector<md_exec::Algebra>> algebras =
        md_exec::algebra::getDestinationAlgebras(op);
    return algebras && md_exec::algebra::allowReorder(*algebras);
  }
  /// Whether every value that `op` reduces, its destinations and its global
  /// sums, allows reordering.
  static bool everythingAllowsReorder(Operation *op) {
    std::optional<SmallVector<md_exec::Algebra>> algebras =
        md_exec::algebra::getAlgebras(op);
    return algebras && md_exec::algebra::allowReorder(*algebras);
  }

  /// How a loop provides the contributions of its rows to its global sums
  /// when one kernel can also compute them: `produce` launches the kernel
  /// that stores them in the buffers of contributions, and `row` emits, in
  /// a thread of the kernel of the reduction, the contributions of row `i`.
  struct RowSums {
    function_ref<void(OpBuilder &)> produce;
    function_ref<SmallVector<Value>(OpBuilder &, Value)> row;
  };

  /// Adds up, or takes the maximum of, `values` over the threads of a block
  /// in one pass (D150): each warp by a butterfly of shuffles, then the
  /// warps in their order through `shared`. Every thread gets the totals.
  /// The block reduction of the emitters (ReductionEmitter.h).
  SmallVector<Value> reduceInBlock(OpBuilder &builder, Location loc,
                                   ValueRange values, Value thread,
                                   Value shared, kernels::Combiner combiner);
  /// Launches `blocks` blocks of threads with shared memory for `numbers`
  /// numbers of each warp; `body` takes the block, the thread, and the
  /// shared memory.
  void launchSharedBlocks(
      OpBuilder &builder, Location loc, Value blocks, int64_t numbers,
      function_ref<void(OpBuilder &, Value, Value, Value)> body);

  /// `rows`, if given, lets a reduction of one part compute the
  /// contributions of the rows itself rather than load them: a set of few
  /// tuples then takes one kernel for its sums instead of two (#20).
  SmallVector<Value> emitReductions(OpBuilder &builder, Location loc,
                                    ArrayRef<Value> contributions,
                                    ArrayRef<Value> partials, Value size,
                                    kernels::Combiner combiner,
                                    std::optional<RowSums> rows = {});

  /// The integration runs (D110), by their loop after, where they are
  /// lowered.
  DenseMap<Operation *, kernels::IntegrationRun> integrations;
  /// Records `run`, a run of loops over disjoint tuples, as an integration
  /// run if a loop over particles before it writes what it reads, a loop
  /// over particles after it reads what they wrote, and nothing else does
  /// between them. Returns whether it did.
  bool recordIntegration(ArrayRef<Operation *> run);
  /// Lowers an integration run to one kernel (emitIntegrationThread) and
  /// the reductions of its loop after.
  LogicalResult lowerIntegration(const kernels::IntegrationRun &given);

  /// Finds the runs of loops over pairs and tuples in `function` that one
  /// kernel can do (lowerRows), and records them in `rows`.
  void findRows(func::FuncOp function);
  /// The runs of loops over tuples that evaluate each tuple once and have no
  /// global sums, by their last loop: one kernel launches the tuples of all
  /// of them (lowerOnceRun), as the bonded terms of a step, or the forces of
  /// a term over the centers of groups beside them (#20).
  DenseMap<Operation *, SmallVector<md_exec::TupleForOp>> onceRuns;
  DenseSet<Operation *> inOnceRuns;
  /// Finds the runs of `onceRuns` in `function`.
  void findOnceRuns(func::FuncOp function);

  /// A loop with global sums over tuples, each evaluated once, whose sums
  /// reach nothing but a later loop over tuples evaluated once, through
  /// arithmetic on the host: the centers of a term over the centers of
  /// groups and its forces (D139). One block of the kernel of the run of
  /// the later loop computes the sums of a reduction of one part, as the
  /// kernel of that reduction would, and then evaluates the later loop,
  /// so that the sums take no kernel of their own (#66).
  struct CenterFusion {
    md_exec::TupleForOp sums, forces;
    /// The arithmetic from the sums to the later loop, in its order.
    SmallVector<Operation *> chain;
    /// The values that stand for the results of `sums` once it is lowered.
    SmallVector<Value> placeholders;
    /// A buffer of the device for the totals of several parts.
    Value totals;
  };
  SmallVector<std::unique_ptr<CenterFusion>> fusions;
  DenseMap<Operation *, CenterFusion *> fusionOfSums, fusionOfForces;
  /// Finds the loops of `fusions` in `function`.
  void findCenterFusions(func::FuncOp function);
  /// Lowers the sums of `fusion` where the loop is: the kernels of a
  /// reduction of several parts, launched only when there are several,
  /// which leave the totals in a buffer of the fusion.
  void lowerFusedSums(CenterFusion &fusion, Value tupleMembers, Value rows,
                      Value tuples, Value box, Value inverse);
  /// Lowers the loops of `run` to one kernel: a thread takes the tuple of
  /// its number in the tuples of the loops, one loop after the other.
  LogicalResult lowerOnceRun(ArrayRef<md_exec::TupleForOp> run);
  /// What a thread adds to the destination `buffer` for the particle
  /// `member` (launchTupleBlocks).
  using AddToBuffer =
      function_ref<void(OpBuilder &, Value buffer, Value member, Value value)>;
  /// Launches a thread for each of `count` items of the loops `loops`, which
  /// evaluate each tuple once, as `emitItem` emits them, with the sums of a
  /// block (D283): what the tuples of a block add to a
  /// particle is added in a table in block memory, keyed by the particle,
  /// and after a barrier each particle of the table is added to each
  /// destination of the loops once. The table is the strategy
  /// `scatter(hash(S, P, L))` of each loop (md-exec-choose-scatter,
  /// D285). Returns false, launching nothing, where a loop
  /// does not take it, the loops take different probes or bounds, or the
  /// joint table of their destinations would not fit the block memory;
  /// fails where the precondition of a loop's own table does not hold.
  FailureOr<bool> launchTupleBlocks(
      OpBuilder &builder, Location loc, Value count,
      ArrayRef<md_exec::TupleForOp> loops,
      function_ref<void(OpBuilder &, Value, AddToBuffer)> emitItem);
  /// Lowers the loops over pairs and tuples of `run` to one kernel, in
  /// which the group of threads of a particle does each loop in turn, and
  /// their global sums to one reduction.
  LogicalResult lowerRows(ArrayRef<Operation *> run);

  /// Gathers the positions and the fields of `ins` of a loop over pairs
  /// into the order of the cells of `structure`, in buffers of their own
  /// that are freed after `after` (D86).
  PairLayout gatherInOrder(OpBuilder &builder, Location loc,
                           const Neighbors &structure, Value positions,
                           ValueRange ins, Operation *after);

  /// Stores the contributions of a particle and returns, for each global
  /// sum of a loop, its result.
  /// Lowers a loop over tuples with a flag in `reduce`
  /// (D278).
  LogicalResult lowerTupleForWithFlags(md_exec::TupleForOp op);

  LogicalResult finishSums(Operation *op, OpBuilder &builder,
                           ValueRange reduce, ValueRange scratch, Value size,
                           std::optional<RowSums> rows = {});

  /// A place for `count` numbers of the type `element`.
  Cell getCell(Type element, int64_t count, Location loc);

  /// Flag number `number` of the function. It is not set where a kernel
  /// begins that sets it: `replaceWithFlag` sees to that.
  Flag getFlag(unsigned number, Location loc);

  /// Replaces `result`, the reduction of a flag that `start` begins, with
  /// `start` or whether the flag is set, which it leaves not set: the copy of the flag starts at `builder`, and the
  /// host waits for it only before the first op of the block that uses
  /// `result`, so that it issues the work between before it waits (D113).
  void replaceWithFlag(OpBuilder &builder, Location loc, const Flag &flag,
                       Value start, Value result);
  /// Replaces `results` as `replaceWithFlag` does, for flags that one
  /// kernel sets: one event after the kernel, waited for before the first
  /// op of the block that uses one of them, after which the others are read
  /// as they are (`mdrtFlagTake`, D278).
  void replaceWithFlags(OpBuilder &builder, Location loc, ArrayRef<Flag> flags,
                        ArrayRef<Value> starts, ArrayRef<Value> results);

  /// Copies what `source` holds to `destination`.
  void createTransfer(OpBuilder &builder, Location loc, Value destination,
                      Value source);

  Value createSize(OpBuilder &builder, Location loc, Value buffer) {
    return memref::DimOp::create(builder, loc, buffer,
                                 createIndex(builder, loc, 0));
  }

  /// The number of groups of `group` items that hold `count` items.
  Value createGroups(OpBuilder &builder, Location loc, Value count,
                     int64_t group) {
    Value padded = arith::AddIOp::create(builder, loc, count,
                                         createIndex(builder, loc, group - 1));
    return arith::DivUIOp::create(builder, loc, padded,
                                  createIndex(builder, loc, group));
  }

  /// Emit the matrix build specialized for position type `real`.
  LogicalResult addMatrixBuild(Type real);
  /// Adds the build of the groups (GroupsBuild.h), or with `tilted` that
  /// of a triclinic cell.
  LogicalResult addGroupsBuild(bool tilted);
  /// Adds the build over the units of `kinds` taken kinds
  /// (emitSegmentsBuild), with the helpers that the module lacks.
  LogicalResult addSegmentsBuild(bool tilted, unsigned kinds);
  func::FuncOp getOrDeclare(StringRef name, FunctionType type);
  /// Emits the particle mesh Ewald stages for these types, with
  /// `tilted` the kernels of a triclinic cell as well, and with
  /// `potential` the kernel of the potential at the particles, and with
  /// `listed` the kernels of a list of the particles, and with `tiles` E
  /// the binning and the spreading into tiles of bins of E points
  /// (D282).
  LogicalResult addPMEKernels(Type position, Type charge, Type force,
                                int64_t order, bool tilted, bool potential,
                                bool listed, int64_t tiles = 0);
  /// Adds the kernels of the prolate kernel (D266) for these
  /// types and points of the window, and with `listed` those of a list of
  /// the particles, and with `tiles` E the spreading into tiles of bins
  /// of E points (D282).
  LogicalResult addProlateKernels(Type position, Type charge, Type force,
                                    int64_t order, bool listed,
                                    int64_t tiles = 0);
  LogicalResult lowerReciprocal(md_exec::ReciprocalOp op);
  /// Whether the PME tables in `tables` must be computed again for
  /// `inputs` (D485): an i1 of the host, true
  /// unless the inputs of their last computation were these, bit for bit.
  /// `record` stores the inputs after the tables are computed.
  Value tablesStale(OpBuilder &builder, Location loc, Value tables,
                    ArrayRef<Value> inputs);
  void recordTables(OpBuilder &builder, Location loc, Value tables,
                    ArrayRef<Value> inputs);
  /// The inputs of the last computation of each buffer of PME tables:
  /// a word that says whether there was one, then the words of the inputs,
  /// in the memory of the host where the function begins.
  llvm::DenseMap<Value, Value> tablesInputs;
  LogicalResult inlineFrameReadbacks(func::FuncOp function);
  LogicalResult lowerLinearTransform(md_exec::LinearTransformOp op);

  ModuleOp module;
  MLIRContext *context;
  int64_t blockSize;
  /// The threads that share the rows of a particle (launchRows).
  int64_t rowLanes;
  /// Whether runs of loops over rows become one kernel (findRows).
  bool fuseRows;
  bool fuseIntegration;
  /// Whether sums are added in an order that the threads do not decide
  /// (D84).
  bool deterministic;
  /// Whether the module has a triclinic cell.
  bool triclinic = false;
  /// The number of elements of a cell lowered to a vector.
  int64_t getCellSize() const { return triclinic ? 6 : 3; }
  bool tuplesOnce;
  bool fuseCenters;

  /// The function that is being lowered.
  func::FuncOp current;
  /// What the kernels that are being made compute, for their names: the op
  /// that they come from (nameKernel).
  std::string purpose = "kernel";
  int64_t numKernels = 0;
  /// The flags of the module so far: each place that a function takes a
  /// flag from has a number of its own, by which the runtime gives it the
  /// same memory at every call (mdrtFlagMemory, D118).
  int64_t numFlags = 0;
  void setPurpose(Operation *op);
  void nameKernel(gpu::LaunchOp launch);

  llvm::DenseMap<Value, Neighbors> neighbors;
  llvm::DenseMap<Type, SmallVector<Cell, 2>> cells;
  /// Where global sums arrive to be read later (deferReadbacks): a slot of
  /// its own for each sum of the function, in one buffer for each type.
  llvm::DenseMap<Type, Cell> resultCells;
  llvm::DenseMap<Type, int64_t> nextResult;
  int64_t numReadbacks = 0;
  /// The places of the page-locked results of the host (mdrtHostResults).
  int64_t numHostResults = 0;
  Cell getResults(Type element, Location loc);
  SmallVector<Flag, 2> flags;
  llvm::DenseSet<Type> matrixBuildTypes;

  /// The ops that have been lowered, in the order of the program.
  SmallVector<Operation *> lowered;
};

} // namespace

/// The type of a buffer on the device.
static MemRefType getDeviceType(ArrayRef<int64_t> shape, Type element) {
  return MemRefType::get(
      shape, element, MemRefLayoutAttrInterface(),
      IntegerAttr::get(IntegerType::get(element.getContext(), 64), 1));
}

/// The applications of batched stages in the kernel of `loop`
/// (D293).
static SmallVector<md::ApplyStageOp> getBatchedApplications(Operation *loop) {
  SmallVector<md::ApplyStageOp> applications;
  if (!isa<md_exec::PairForOp, md_exec::ParticleForOp>(loop))
    return applications;
  loop->walk([&](md::ApplyStageOp apply) {
    auto stage = SymbolTable::lookupNearestSymbolFrom<md::StageOp>(
        apply, apply.getStageAttr());
    if (stage && stage.getRows())
      applications.push_back(apply);
  });
  return applications;
}

static bool appliesBatchedStage(Operation *loop) {
  return !getBatchedApplications(loop).empty();
}

static bool isDeviceType(Type type) {
  auto buffer = dyn_cast<MemRefType>(type);
  return buffer && buffer.getMemorySpace();
}

static Value createDeviceBuffer(OpBuilder &builder, Location loc,
                                MemRefType type, ValueRange sizes) {
  return gpu::AllocOp::create(builder, loc, type, /*asyncToken=*/Type(),
                              /*asyncDependencies=*/ValueRange(), sizes,
                              /*symbolOperands=*/ValueRange())
      .getMemref();
}

//===----------------------------------------------------------------------===//
// Kernels
//===----------------------------------------------------------------------===//

void Lowering::createTransfer(OpBuilder &builder, Location loc,
                              Value destination, Value source) {
  Type token = gpu::AsyncTokenType::get(context);
  Value begin =
      gpu::WaitOp::create(builder, loc, token, ValueRange()).getAsyncToken();
  Value copied = gpu::MemcpyOp::create(builder, loc, token,
                                       ValueRange{begin}, destination, source)
                     .getAsyncToken();
  gpu::WaitOp::create(builder, loc, Type(), ValueRange{copied});
}

/// The purpose of the kernels of `op`: its name, such as `tuple_for`
/// (D354). Before, the line of the input where the op begins
/// followed (`tuple_for_l2449`); a kernel's name then changed with every
/// line added above its loop in the builder's text, and with how that text
/// was printed (#568).
void Lowering::setPurpose(Operation *op) {
  purpose = op->getName().stripDialect().str();
}

/// Names the kernel that `launch` becomes, and its module: the function,
/// the purpose, and the ordinal of the kernel in the lowering of the module,
/// which makes the name unique (D354). The name depends on the
/// ops of the program and their order alone: not on the locations of the
/// ops, nor on the text the program was parsed from. A profiler, a
/// sanitizer, and the trace of the runtime report kernels by these names.
void Lowering::nameKernel(gpu::LaunchOp launch) {
  if (launch.getFunctionAttr())
    return;
  std::string name = (current ? current.getName().str() + "_" : "") +
                     purpose + "_" + std::to_string(numKernels++);
  launch.setFunctionAttr(FlatSymbolRefAttr::get(context, name));
  launch.setModuleAttr(FlatSymbolRefAttr::get(context, name));
}

void Lowering::bringIn(gpu::LaunchOp launch) {
  nameKernel(launch);
  Region &region = launch.getBody();
  OpBuilder outside(launch);
  OpBuilder inside(&region.front(), region.front().begin());

  llvm::DenseMap<Value, Value> brought;
  region.walk([&](Operation *op) {
    for (OpOperand &operand : op->getOpOperands()) {
      Value value = operand.get();
      if (region.isAncestor(value.getParentRegion()))
        continue;

      // A constant is a constant of the kernel. As an argument it would be
      // a value that the kernel does not know: a power with that exponent
      // would be a loop.
      Operation *definition = value.getDefiningOp();
      bool isConstant = definition && matchPattern(definition, m_Constant());
      auto type = dyn_cast<VectorType>(value.getType());
      if (!isConstant && !type)
        continue;

      Value &replacement = brought[value];
      if (!replacement) {
        Location loc = value.getLoc();
        if (isConstant) {
          replacement = inside.clone(*definition)->getResult(0);
        } else {
          SmallVector<Value, 4> elements;
          for (int64_t i = 0, e = type.getNumElements(); i != e; ++i)
            elements.push_back(
                vector::ExtractOp::create(outside, loc, value, i));
          replacement =
              vector::FromElementsOp::create(inside, loc, type, elements);
        }
      }
      operand.set(replacement);
    }
  });
}

gpu::LaunchOp
Lowering::launchOver(OpBuilder &builder, Location loc, Value count,
                     function_ref<void(OpBuilder &, Value)> body) {
  Value one = createIndex(builder, loc, 1);
  Value block = createIndex(builder, loc, blockSize);
  Value grid = createGroups(builder, loc, count, blockSize);
  auto launch =
      gpu::LaunchOp::create(builder, loc, grid, one, one, block, one, one);

  OpBuilder kernel = OpBuilder::atBlockEnd(&launch.getBody().front());
  Value threads = createIndex(kernel, loc, blockSize);
  Value base =
      arith::MulIOp::create(kernel, loc, launch.getBlockIds().x, threads);
  Value item =
      arith::AddIOp::create(kernel, loc, base, launch.getThreadIds().x);
  // The threads beyond the last item do nothing.
  Value inside = arith::CmpIOp::create(kernel, loc, arith::CmpIPredicate::ult,
                                       item, count);
  scf::IfOp::create(kernel, loc, inside, [&](OpBuilder &then, Location) {
    body(then, item);
    scf::YieldOp::create(then, loc);
  });
  gpu::TerminatorOp::create(kernel, loc);
  bringIn(launch);
  return launch;
}

Cell Lowering::getResults(Type element, Location loc) {
  auto found = resultCells.find(element);
  if (found != resultCells.end())
    return found->second;
  Block &entry = current.getBody().front();
  OpBuilder builder(&entry, entry.begin());
  Cell cell;
  cell.capacity = resultCapacity;
  cell.device = createDeviceBuffer(
      builder, loc, getDeviceType({resultCapacity}, element), ValueRange());
  // Page-locked memory of the runtime for the f64 results, which the
  // coupling step and the rows read, with the coupling step on the device
  // (D452); the stack otherwise.
  if (element.isF64() && deviceCoupling) {
    Type wide = builder.getI64Type();
    func::FuncOp memory = getOrDeclare(
        "mdrtHostResults",
        builder.getFunctionType(
            {wide, wide}, {MemRefType::get({resultCapacity}, element)}));
    memory->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
    Value place = arith::ConstantOp::create(
        builder, loc, wide, builder.getI64IntegerAttr(numHostResults++));
    Value count = arith::ConstantOp::create(
        builder, loc, wide, builder.getI64IntegerAttr(resultCapacity));
    cell.host = func::CallOp::create(builder, loc, memory,
                                     ValueRange{place, count})
                    .getResult(0);
  } else {
    cell.host = memref::AllocaOp::create(
        builder, loc, MemRefType::get({resultCapacity}, element));
  }
  // A copy brings the whole buffer, the slots that no sum has written yet
  // too: they hold zeros.
  Value device = cell.device;
  launchOver(builder, loc, createIndex(builder, loc, resultCapacity),
             [&](OpBuilder &body, Value slot) {
               memref::StoreOp::create(body, loc, createZero(body, loc, element),
                                       device, ValueRange{slot});
             });
  resultCells[element] = cell;
  return cell;
}

Cell Lowering::getCell(Type element, int64_t count, Location loc) {
  SmallVector<Cell, 2> &known = cells[element];
  for (const Cell &cell : known)
    if (cell.capacity >= count)
      return cell;

  // Allocated once, where the function begins.
  Block &entry = current.getBody().front();
  OpBuilder builder(&entry, entry.begin());
  Cell cell;
  cell.capacity = count;
  cell.device = createDeviceBuffer(builder, loc,
                                   getDeviceType({count}, element),
                                   ValueRange());
  cell.host = memref::AllocaOp::create(builder, loc,
                                       MemRefType::get({count}, element));
  known.push_back(cell);
  return cell;
}

Flag Lowering::getFlag(unsigned number, Location loc) {
  Block &entry = current.getBody().front();
  OpBuilder builder(&entry, entry.begin());
  Type narrow = builder.getI32Type();
  while (flags.size() <= number) {
    // Allocated once, where the function begins, and not set.
    Flag flag;
    Type wide = builder.getI64Type();
    func::FuncOp memory = getOrDeclare(
        flagMemoryName,
        builder.getFunctionType({wide}, {getDeviceType({1}, narrow)}));
    memory->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
    Value place = arith::ConstantOp::create(
        builder, loc, wide, builder.getI64IntegerAttr(numFlags++));
    flag.device = func::CallOp::create(builder, loc, memory, ValueRange{place})
                      .getResult(0);
    flags.push_back(flag);
  }
  return flags[number];
}

void Lowering::replaceWithFlag(OpBuilder &builder, Location loc,
                               const Flag &flag, Value start, Value result) {
  replaceWithFlags(builder, loc, {flag}, {start}, {result});
}

void Lowering::replaceWithFlags(OpBuilder &builder, Location loc,
                                ArrayRef<Flag> flags, ArrayRef<Value> starts,
                                ArrayRef<Value> results) {
  Type i64 = builder.getI64Type();
  Type i32 = builder.getI32Type();
  auto pointerType = LLVM::LLVMPointerType::get(context);
  auto getPointer = [&](OpBuilder &b, const Flag &flag) -> Value {
    Value address = arith::IndexCastOp::create(
        b, loc, i64,
        memref::ExtractAlignedPointerAsIndexOp::create(b, loc, flag.device));
    return LLVM::IntToPtrOp::create(b, loc, pointerType, address);
  };
  Value slot =
      func::CallOp::create(
          builder, loc,
          getOrDeclare(flagStartName,
                       builder.getFunctionType({pointerType}, {i64})),
          ValueRange{getPointer(builder, flags.front())})
          .getResult(0);
  // The first op of the block that uses a result, directly or within.
  Block *block = builder.getInsertionBlock();
  Operation *first = nullptr;
  for (Value result : results)
    for (Operation *user : result.getUsers()) {
      Operation *inBlock = block->findAncestorOpInBlock(*user);
      if (inBlock && (!first || inBlock->isBeforeInBlock(first)))
        first = inBlock;
    }
  OpBuilder wait(builder.getContext());
  if (first)
    wait.setInsertionPoint(first);
  else
    wait.setInsertionPoint(builder.getInsertionBlock(),
                           builder.getInsertionPoint());
  Value zero =
      arith::ConstantOp::create(wait, loc, i32, wait.getI32IntegerAttr(0));
  for (auto [index, flag] : llvm::enumerate(flags)) {
    // The first flag waits for the event after the kernel; the others,
    // which the same kernel sets (D278), are read
    // after that wait, without an event of their own.
    Value value =
        index == 0
            ? func::CallOp::create(
                  wait, loc,
                  getOrDeclare(flagFinishName,
                               wait.getFunctionType({i64}, {i32})),
                  ValueRange{slot})
                  .getResult(0)
            : func::CallOp::create(
                  wait, loc,
                  getOrDeclare(flagTakeName,
                               wait.getFunctionType({pointerType}, {i32})),
                  ValueRange{getPointer(wait, flag)})
                  .getResult(0);
    Value isSet = arith::CmpIOp::create(wait, loc, arith::CmpIPredicate::ne,
                                        value, zero);
    // The runtime clears the flag as it reads it (D118); a copy of a zero
    // from the host waited for the reciprocal sum issued before it.
    Value result = results[index];
    result.replaceAllUsesWith(
        arith::OrIOp::create(wait, loc, starts[index], isSet));
  }
}

/// The numbers of `types`: one for a number, and the elements of a vector.
static int64_t countKernelNumbers(TypeRange types) {
  int64_t count = 0;
  for (Type type : types)
    count += isa<VectorType>(type) ? cast<VectorType>(type).getNumElements()
                                   : 1;
  return count;
}

SmallVector<Value> Lowering::reduceInBlock(OpBuilder &b, Location loc,
                                           ValueRange values, Value thread,
                                           Value shared,
                                           kernels::Combiner combiner) {
  return kernels::emitBlockReduce(b, loc, values, thread, shared, combiner,
                                  blockSize);
}

void Lowering::launchSharedBlocks(
    OpBuilder &at, Location loc, Value blocks, int64_t numbers,
    function_ref<void(OpBuilder &, Value, Value, Value)> body) {
  int64_t warps = blockSize / 32;
  Value one = createIndex(at, loc, 1);
  Value threads = createIndex(at, loc, blockSize);
  auto workgroup = gpu::AddressSpaceAttr::get(
      context, gpu::GPUDialect::getWorkgroupAddressSpace());
  auto shared = MemRefType::get({warps * numbers}, at.getF64Type(),
                                MemRefLayoutAttrInterface(), workgroup);
  auto launch = gpu::LaunchOp::create(
      at, loc, blocks, one, one, threads, one, one,
      /*dynamicSharedMemorySize=*/nullptr, /*asyncTokenType=*/nullptr,
      /*asyncDependencies=*/{}, /*workgroupAttributions=*/TypeRange{shared});
  OpBuilder kernel = OpBuilder::atBlockEnd(&launch.getBody().front());
  body(kernel, launch.getBlockIds().x, launch.getThreadIds().x,
       launch.getWorkgroupAttributionBBArgs().front());
  gpu::TerminatorOp::create(kernel, loc);
  bringIn(launch);
}

SmallVector<Value>
Lowering::emitReductions(OpBuilder &builder, Location loc,
                         ArrayRef<Value> contributions,
                         ArrayRef<Value> partials, Value size,
                         kernels::Combiner combiner,
                         std::optional<RowSums> rows) {
  if (contributions.empty())
    return {};

  // A number, or a vector of numbers.
  SmallVector<Type> types;
  for (Value buffer : contributions)
    types.push_back(md_exec::getKernelValueType(buffer.getType()));
  auto combine = [&](OpBuilder &b, Value lhs, Value rhs) -> Value {
    return kernels::emitCombine(b, loc, combiner, lhs, rhs);
  };

  // A block of threads for each part of the particles, and one block for
  // the results of the parts. A thread adds up the particles that it takes,
  // every so manyth, and the block adds up its threads for all the sums of
  // the kernel in one pass: each warp by a butterfly of shuffles, its first
  // lane writes the totals of the warp to shared memory, and after one
  // barrier every thread adds the warps in their order (D150). The order
  // of a sum, and the sum, depend only on the number of particles. A block
  // takes at least four particles per thread, and there are no more parts
  // than threads in a block.
  auto countNumbers = [](TypeRange types) { return countKernelNumbers(types); };
  auto reduceTogether = [&](OpBuilder &b, ValueRange values, Value thread,
                            Value shared) -> SmallVector<Value> {
    return reduceInBlock(b, loc, values, thread, shared, combiner);
  };
  auto launchBlocks = [&](OpBuilder &at, Value blocks, int64_t numbers,
                          function_ref<void(OpBuilder &, Value, Value, Value)>
                              body) {
    launchSharedBlocks(at, loc, blocks, numbers, body);
  };
  // The sums go to the kernels in runs whose buffers fit a budget of
  // parameters: a kernel passes each buffer as its descriptor, two
  // pointers, an offset, and a size and a stride for each dimension, and
  // PTX before ISA 8.1 allows 4352 bytes of parameters. A loop with many
  // sums (the centers of a dihedral, its energy and its output together)
  // takes more than one pair of kernels; each sum keeps its tree.
  auto getDescriptorBytes = [](Value buffer) -> int64_t {
    return 8 * (3 + 2 * cast<MemRefType>(buffer.getType()).getRank());
  };
  const int64_t budget = 3072;
  SmallVector<std::pair<size_t, size_t>> runs;
  for (size_t first = 0, e = contributions.size(); first != e;) {
    size_t last = first;
    int64_t bytes = 0;
    while (last != e) {
      int64_t more = getDescriptorBytes(contributions[last]) +
                     getDescriptorBytes(partials[last]);
      if (last != first && bytes + more > budget)
        break;
      bytes += more;
      ++last;
    }
    runs.push_back({first, last});
    first = last;
  }

  // Where the results arrive. Numbers of one type are next to one another,
  // so that one copy brings them to the host.
  struct Place {
    Cell cell;
    int64_t offset;
    int64_t count;
  };
  llvm::MapVector<Type, int64_t> totals;
  SmallVector<Place> places;
  for (Type type : types) {
    Type element = getElementTypeOrSelf(type);
    auto vector = dyn_cast<VectorType>(type);
    int64_t count = vector ? vector.getNumElements() : 1;
    places.push_back({Cell(), totals[element], count});
    totals[element] += count;
  }
  // Each sum has slots of its own in the buffer of results of its type,
  // so that the copy to the host can wait until the host uses them
  // (deferReadbacks); a function with more sums than the buffer holds
  // shares a cell among them and reads at once.
  bool deferred = llvm::all_of(totals, [&](auto &entry) {
    return nextResult[entry.first] + entry.second <= resultCapacity;
  });
  llvm::DenseMap<Type, int64_t> base;
  for (auto &[element, total] : totals) {
    base[element] = deferred ? nextResult[element] : 0;
    if (deferred)
      nextResult[element] += total;
  }
  for (auto [index, type] : llvm::enumerate(types)) {
    Type element = getElementTypeOrSelf(type);
    places[index].cell = deferred ? getResults(element, loc)
                                  : getCell(element, totals[element], loc);
    places[index].offset += base[element];
  }

  // Stores the totals of the sums `begin` to `end` where the results
  // arrive.
  auto storeResults = [&](OpBuilder &then, size_t begin, size_t end,
                          ArrayRef<Value> totals) {
    for (size_t index = begin; index != end; ++index) {
      const Place &place = places[index];
      Value result = totals[index - begin];
      for (int64_t c = 0; c != place.count; ++c) {
        Value number =
            isa<VectorType>(result.getType())
                ? Value(vector::ExtractOp::create(then, loc, result, c))
                : result;
        memref::StoreOp::create(
            then, loc, number, place.cell.device,
            ValueRange{createIndex(then, loc, place.offset + c)});
      }
    }
  };

  Value parts = arith::MinSIOp::create(
      builder, loc, createIndex(builder, loc, blockSize),
      createGroups(builder, loc, size, 4 * blockSize));
  // With one part, as for a set of few tuples, its block gives the results
  // and the second kernel is not launched.
  Value onePart = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                        parts, createIndex(builder, loc, 1));
  // A reduction of one part may compute the contributions of the rows in
  // its own block, in the order the buffers would hold them, so that the
  // kernel that stores them is not launched. With several runs of sums each
  // run would evaluate the rows again, and their stores to the
  // destinations of the loop with them, so only one run computes them.
  bool fused = rows && runs.size() == 1;
  if (fused) {
    Value several = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::ne, parts,
        createIndex(builder, loc, 1));
    scf::IfOp::create(builder, loc, several, [&](OpBuilder &then, Location) {
      rows->produce(then);
      scf::YieldOp::create(then, loc);
    });
  } else if (rows) {
    rows->produce(builder);
  }
  for (const auto &run : runs) {
    size_t begin = run.first, end = run.second;
    ArrayRef<Value> those = contributions.slice(begin, end - begin);
    ArrayRef<Value> into = partials.slice(begin, end - begin);
    int64_t numbers =
        countNumbers(ArrayRef<Type>(types).slice(begin, end - begin));
    launchBlocks(builder, parts, numbers, [&](OpBuilder &b, Value block,
                                              Value thread, Value shared) {
      Value threads = createIndex(b, loc, blockSize);
      Value first = arith::AddIOp::create(
          b, loc, arith::MulIOp::create(b, loc, block, threads), thread);
      Value stride = arith::MulIOp::create(b, loc, parts, threads);
      SmallVector<Value> zeros;
      for (Type type : ArrayRef<Type>(types).slice(begin, end - begin))
        zeros.push_back(createZero(b, loc, type));
      auto loop = scf::ForOp::create(
          b, loc, first, size, stride, zeros,
          [&](OpBuilder &inner, Location, Value i, ValueRange sums) {
            SmallVector<Value> values;
            if (fused) {
              SmallVector<Type> wanted;
              for (Value buffer : those)
                wanted.push_back(
                    md_exec::getKernelValueType(buffer.getType()));
              auto choose = scf::IfOp::create(
                  inner, loc, wanted, onePart, /*withElseRegion=*/true);
              OpBuilder computed = choose.getThenBodyBuilder();
              scf::YieldOp::create(computed, loc, rows->row(computed, i));
              OpBuilder loaded = choose.getElseBodyBuilder();
              SmallVector<Value> fromBuffers;
              for (Value buffer : those)
                fromBuffers.push_back(loadElement(loaded, loc, buffer, i));
              scf::YieldOp::create(loaded, loc, fromBuffers);
              values.append(choose.getResults().begin(),
                            choose.getResults().end());
            } else {
              for (Value buffer : those)
                values.push_back(loadElement(inner, loc, buffer, i));
            }
            SmallVector<Value> next;
            for (auto [value, sum] : llvm::zip(values, sums))
              next.push_back(combine(inner, sum, value));
            scf::YieldOp::create(inner, loc, next);
          });
      SmallVector<Value> totals =
          reduceTogether(b, loop.getResults(), thread, shared);
      Value leader = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                           thread, createIndex(b, loc, 0));
      scf::IfOp::create(b, loc, leader, [&](OpBuilder &then, Location) {
        for (auto [total, partial] : llvm::zip(totals, into))
          storeElement(then, loc, total, partial, block);
        scf::IfOp::create(then, loc, onePart, [&](OpBuilder &only, Location) {
          storeResults(only, begin, end, totals);
          scf::YieldOp::create(only, loc);
        });
        scf::YieldOp::create(then, loc);
      });
    });
  }

  // One block for the results of the parts, for each run of sums.
  Value severalParts =
      arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ugt, parts,
                            createIndex(builder, loc, 1));
  auto several = scf::IfOp::create(builder, loc, severalParts);
  OpBuilder second = several.getThenBodyBuilder();
  for (const auto &run : runs) {
    size_t begin = run.first, end = run.second;
    int64_t numbers =
        countNumbers(ArrayRef<Type>(types).slice(begin, end - begin));
    launchBlocks(second, createIndex(second, loc, 1), numbers,
                 [&](OpBuilder &b, Value, Value thread, Value shared) {
      Value inside = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult,
                                           thread, parts);
      Value slot = arith::SelectOp::create(b, loc, inside, thread,
                                           createIndex(b, loc, 0));
      SmallVector<Value> values;
      for (size_t index = begin; index != end; ++index) {
        Value value = loadElement(b, loc, partials[index], slot);
        Value nothing = createZero(b, loc, types[index]);
        values.push_back(
            arith::SelectOp::create(b, loc, inside, value, nothing));
      }
      SmallVector<Value> totals = reduceTogether(b, values, thread, shared);
      Value leader = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                           thread, createIndex(b, loc, 0));
      scf::IfOp::create(b, loc, leader, [&](OpBuilder &then, Location) {
        storeResults(then, begin, end, totals);
        scf::YieldOp::create(then, loc);
      });
    });
  }

  // The copies and the loads of the results are marked, so that they can
  // be moved to where the host first needs them.
  int64_t readback = numReadbacks++;
  auto mark = [&](Operation *op) {
    if (deferred)
      op->setAttr("mdir.readback", builder.getI64IntegerAttr(readback));
  };
  for (auto &[element, total] : totals) {
    Cell cell = deferred ? getResults(element, loc)
                         : getCell(element, total, loc);
    Type token = gpu::AsyncTokenType::get(context);
    auto begin = gpu::WaitOp::create(builder, loc, token, ValueRange());
    auto copy = gpu::MemcpyOp::create(builder, loc, token,
                                      ValueRange{begin.getAsyncToken()},
                                      cell.host, cell.device);
    auto done = gpu::WaitOp::create(builder, loc, Type(),
                                    ValueRange{copy.getAsyncToken()});
    for (Operation *op : {begin.getOperation(), copy.getOperation(),
                          done.getOperation()})
      mark(op);
  }

  SmallVector<Value> results;
  for (auto [place, type] : llvm::zip(places, types)) {
    SmallVector<Value, 9> numbers;
    for (int64_t c = 0; c != place.count; ++c) {
      auto load = memref::LoadOp::create(
          builder, loc, place.cell.host,
          ValueRange{createIndex(builder, loc, place.offset + c)});
      mark(load);
      mark(load.getIndices()[0].getDefiningOp());
      numbers.push_back(load);
    }
    if (isa<VectorType>(type))
      results.push_back(
          vector::FromElementsOp::create(builder, loc, type, numbers));
    else
      results.push_back(numbers.front());
  }
  return results;
}

//===----------------------------------------------------------------------===//
// Loops
//===----------------------------------------------------------------------===//

/// Returns true if `loop` tells in a value of `reduce` whether its kernel
/// yields true for some tuple, which takes a flag (D278).
static bool hasFlags(md_exec::TupleForOp loop) {
  return llvm::any_of(loop.getReduce(), [](Value value) {
    return value.getType().isInteger(1);
  });
}

/// Verifies that a loop with global sums has the buffers that it needs.
static LogicalResult checkScratch(Operation *op, unsigned sums,
                                  unsigned scratch) {
  if (scratch == 2 * sums)
    return success();
  return op->emitOpError()
         << "needs 2 buffers in 'scratch' for each global sum; run "
            "'md-exec-assign-storage' with 'memory=device'";
}

LogicalResult Lowering::finishSums(Operation *op, OpBuilder &builder,
                                   ValueRange reduce, ValueRange scratch,
                                   Value size, std::optional<RowSums> rows) {
  Location loc = op->getLoc();
  SmallVector<Value> contributions, partials;
  for (unsigned i = 0, e = reduce.size(); i != e; ++i) {
    contributions.push_back(scratch[2 * i]);
    partials.push_back(scratch[2 * i + 1]);
  }
  SmallVector<Value> sums = emitReductions(builder, loc, contributions,
                                           partials, size,
                                           kernels::Combiner::Add,
                                           rows);
  for (unsigned i = 0, e = reduce.size(); i != e; ++i) {
    Value total = arith::AddFOp::create(builder, loc, reduce[i], sums[i]);
    op->getResult(i).replaceAllUsesWith(total);
  }
  return success();
}

static void storeContributions(OpBuilder &builder, Location loc,
                               ArrayRef<Value> contributions,
                               ValueRange scratch, Value particle,
                               const RowLanes &sharing);

void Lowering::findCenterFusions(func::FuncOp function) {
  if (!fuseCenters)
    return;
  function.walk([&](md_exec::TupleForOp sums) {
    if (sums.getReduce().empty() || hasFlags(sums) ||
        !sums.getOuts().empty() || !evaluatesOnce(sums) ||
        inRows.contains(sums) ||
        sums->hasAttr(md_exec::kSideAttrName))
      return;
    // The sums are numbers in f64, and the kernels of several parts take
    // all their buffers within the budget of parameters of emitReductions.
    int64_t bytes = 0;
    for (Value buffer : sums.getScratch()) {
      if (!md_exec::getKernelValueType(buffer.getType()).isF64())
        return;
      bytes += 8 * (3 + 2 * cast<MemRefType>(buffer.getType()).getRank());
    }
    if (bytes > 3072)
      return;
    Block *block = sums->getBlock();
    // The arithmetic on the host that the sums reach, and the one loop
    // that it reaches, inside whose kernel it is used.
    llvm::SetVector<Operation *> chain;
    md_exec::TupleForOp forces;
    SmallVector<Value> pending(sums->getResults());
    while (!pending.empty()) {
      Value value = pending.pop_back_val();
      for (OpOperand &use : value.getUses()) {
        Operation *user = use.getOwner();
        Operation *top = block->findAncestorOpInBlock(*user);
        if (!top)
          return;
        if (top != user) {
          auto loop = dyn_cast<md_exec::TupleForOp>(top);
          if (!loop || (forces && forces != loop))
            return;
          forces = loop;
          continue;
        }
        if (user->getNumRegions() != 0 || !isMemoryEffectFree(user) ||
            isa_and_nonnull<md_exec::MDExecDialect, md::MDDialect>(
                user->getDialect()) ||
            !llvm::all_of(user->getResultTypes(),
                          [](Type type) { return type.isIntOrIndexOrFloat(); }))
          return;
        if (chain.insert(user))
          pending.append(user->result_begin(), user->result_end());
      }
    }
    if (!forces || !sums->isBeforeInBlock(forces) ||
        !forces.getReduce().empty() || !evaluatesOnce(forces) ||
        inRows.contains(forces) || fusionOfForces.contains(forces) ||
        forces->hasAttr(md_exec::kSideAttrName) ||
        forces.getPositions() != sums.getPositions() ||
        forces.getCellMutable().get() != sums.getCellMutable().get())
      return;
    for (Operation *op : chain)
      if (!op->isBeforeInBlock(forces))
        return;
    // With one part the sums move to the kernel of the later loop: nothing
    // between them may write what the sums read. Their scratch is used
    // only by the kernels of several parts, where the loop is.
    DenseSet<Value> read;
    for (Value operand : sums->getOperands())
      if (isa<MemRefType>(operand.getType()) &&
          !llvm::is_contained(sums.getScratch(), operand))
        read.insert(operand);
    for (Operation *op = sums->getNextNode(); op != forces;
         op = op->getNextNode()) {
      if (chain.contains(op) || isMemoryEffectFree(op))
        continue;
      SmallVector<Value> writes;
      if (auto pair = dyn_cast<md_exec::PairForOp>(op)) {
        llvm::append_range(writes, pair.getOuts());
        llvm::append_range(writes, pair.getScratch());
      } else if (auto pair = dyn_cast<md_alg::TraversePairsOp>(op)) {
        llvm::append_range(writes, pair.getOuts());
        llvm::append_range(writes, pair.getScratch());
      } else if (auto particle = dyn_cast<md_exec::ParticleForOp>(op)) {
        llvm::append_range(writes, particle.getOuts());
        llvm::append_range(writes, particle.getScratch());
      } else if (auto tuple = dyn_cast<md_exec::TupleForOp>(op)) {
        llvm::append_range(writes, tuple.getOuts());
        llvm::append_range(writes, tuple.getScratch());
      } else {
        // Any other op is taken to write every buffer it uses.
        bool touches = false;
        op->walk([&](Operation *inner) {
          for (Value operand : inner->getOperands())
            touches |= read.contains(operand);
        });
        if (touches)
          return;
        continue;
      }
      for (Value buffer : writes)
        if (read.contains(buffer))
          return;
    }
    auto fusion = std::make_unique<CenterFusion>();
    fusion->sums = sums;
    fusion->forces = forces;
    fusion->chain.assign(chain.begin(), chain.end());
    llvm::sort(fusion->chain, [](Operation *a, Operation *b) {
      return a->isBeforeInBlock(b);
    });
    fusionOfSums[sums] = fusion.get();
    fusionOfForces[forces] = fusion.get();
    fusions.push_back(std::move(fusion));
  });
}

void Lowering::findOnceRuns(func::FuncOp function) {
  auto isOnceLoop = [&](Operation *op) {
    auto tuple = dyn_cast<md_exec::TupleForOp>(op);
    return tuple && !inRows.contains(op) &&
           (usesBondedUnits(tuple) || evaluatesOnce(tuple)) &&
           tuple.getReduce().empty();
  };
  auto finish = [&](SmallVector<md_exec::TupleForOp> &run) {
    // A loop whose kernel computes the sums of a term over centers is a
    // run of its own as well (#66).
    if (run.size() >= 2 ||
        (run.size() == 1 && fusionOfForces.contains(run.front()))) {
      onceRuns[run.back()] = run;
      for (md_exec::TupleForOp loop : run)
        inOnceRuns.insert(loop);
    }
    run.clear();
  };
  function.walk([&](Block *block) {
    SmallVector<md_exec::TupleForOp> run;
    // What the loops of the run add to, and what they read besides.
    DenseSet<Value> written, read;
    for (Operation &op : *block) {
      if (!isOnceLoop(&op)) {
        // Constants and arithmetic on the host may lie between the loops of a
        // run, as the coordinate of a term over centers that its loop takes:
        // they touch no memory, and the kernel of the run is launched at its
        // last loop, after them.
        if (op.getNumRegions() == 0 && isMemoryEffectFree(&op) &&
            !isa_and_nonnull<md_exec::MDExecDialect, md::MDDialect>(
                op.getDialect()))
          continue;
        finish(run);
        written.clear();
        read.clear();
        continue;
      }
      auto loop = cast<md_exec::TupleForOp>(op);
      // A loop joins if it takes the same positions and cell, reads nothing
      // that another loop of the run adds to, and adds to nothing that one
      // reads: then the loops of the run may run at once. Loops that add to
      // the same destination do so with atomics, in any order, as they do
      // one after the other (D84).
      // A run is on one stream: its kernel is launched once, at its last
      // loop (D449).
      bool joins = !run.empty() &&
                   md_exec::getSideLane(loop) ==
                       md_exec::getSideLane(run.front()) &&
                   loop.getPositions() == run.front().getPositions() &&
                   loop.getCellMutable().get() ==
                       run.front().getCellMutable().get();
      bool correctionFirst =
          joins && run.front()->hasAttr("mdir.bonded_publication");
      if (correctionFirst)
        joins = usesBondedUnits(loop) && run.size() <= 5 &&
                loop.getOuts()[0] == run.front().getOuts()[0] &&
                !loop.overwrites(0);
      else if (joins && (usesBondedUnits(loop) || usesBondedUnits(run.front())))
        joins = usesBondedUnits(loop) && usesBondedUnits(run.front()) &&
                run.size() < 5 &&
                loop.getOuts()[0] == run.front().getOuts()[0] &&
                !loop.overwrites(0) && !run.front().overwrites(0);
      ValueRange outs = loop.getOuts();
      if (joins)
        for (Value operand : op.getOperands())
          joins &= !(written.contains(operand) &&
                     !llvm::is_contained(outs, operand));
      for (Value out : outs)
        joins &= !read.contains(out);
      if (!joins)
        finish(run), written.clear(), read.clear();
      run.push_back(loop);
      for (Value operand : op.getOperands())
        if (!llvm::is_contained(outs, operand))
          read.insert(operand);
      written.insert(outs.begin(), outs.end());
    }
    finish(run);
  });
}

FailureOr<bool> Lowering::launchTupleBlocks(
    OpBuilder &builder, Location loc, Value count,
    ArrayRef<md_exec::TupleForOp> loops,
    function_ref<void(OpBuilder &, Value, AddToBuffer)> emitItem) {
  // The table where each loop of the launch takes it
  // (md-exec-choose-scatter), each loop's precondition checked again with
  // the pass's function (Scatter.h). The slots are the most that a loop
  // takes: room for the members of a block's tuples of the largest arity,
  // rounded up to a power of two.
  int64_t slots = 0, probes = 0, least = 0;
  for (md_exec::TupleForOp loop : loops) {
    md_exec::ScatterAttr scatter = loop.getScatterAttr();
    if (!scatter || !scatter.isHash())
      return false;
    if (md_exec::scatter::Refusal refused = md_exec::scatter::checkHash(
            scatter.getSlots(), loop.getOuts().getTypes(),
            md_exec::algebra::getDestinationAlgebras(loop),
            launch.blockMemoryBytes))
      return loop->emitOpError()
             << "takes the strategy 'hash', whose precondition does not "
                "hold: "
             << *refused;
    if (slots == 0) {
      probes = scatter.getProbes();
      least = scatter.getLeast();
    } else if (scatter.getProbes() != probes || scatter.getLeast() != least) {
      return false;
    }
    slots = std::max(slots, scatter.getSlots());
  }
  // The destinations of the loops, each with its components and type.
  // Each with the algebra that its first loop states for it.
  SmallVector<Value> outs;
  SmallVector<md_exec::Algebra> algebras;
  for (md_exec::TupleForOp loop : loops) {
    std::optional<SmallVector<md_exec::Algebra>> stated =
        md_exec::algebra::getDestinationAlgebras(loop);
    for (auto [index, out] : llvm::enumerate(loop.getOuts()))
      if (!llvm::is_contained(outs, out)) {
        outs.push_back(out);
        algebras.push_back((*stated)[index]);
      }
  }
  // The joint table of a run of loops may not fit where each loop's does:
  // then the run keeps the atomics.
  SmallVector<md_exec::scatter::Destination> destinations;
  if (md_exec::scatter::checkHash(slots, ValueRange(outs).getTypes(),
                                  algebras, launch.blockMemoryBytes,
                                  &destinations))
    return false;
  SmallVector<Type> attributions =
      kernels::getHashAttributions(context, slots, destinations);

  // A run of fewer than `least` tuples (the L of `hash`, which
  // md-exec-choose-scatter sets from `hash-least`) keeps the atomics: the
  // device holds all its blocks at once, and the table lengthens each
  // (measured on one RTX 4090 and one RTX PRO 6000: JAC, 55,000 tuples, ran
  // 1.5% and 3% slower with the table, Factor IX, 165,000, 2.3% and 1%
  // faster). The host chooses by the count.
  std::optional<OpBuilder> chosen;
  if (least > 0) {
    Value many = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::uge, count,
        createIndex(builder, loc, least));
    auto choice = scf::IfOp::create(builder, loc, many, /*withElseRegion=*/true);
    OpBuilder few = choice.getElseBodyBuilder();
    launchOver(few, loc, count, [&](OpBuilder &b, Value item) {
      emitItem(b, item, nullptr);
    });
    chosen.emplace(choice.getThenBodyBuilder());
  } else {
    chosen.emplace(builder);
  }
  OpBuilder &at = *chosen;
  Value one = createIndex(at, loc, 1);
  Value threads = createIndex(at, loc, blockSize);
  Value grid = createGroups(at, loc, count, blockSize);
  auto launch = gpu::LaunchOp::create(
      at, loc, grid, one, one, threads, one, one,
      /*dynamicSharedMemorySize=*/nullptr, /*asyncTokenType=*/nullptr,
      /*asyncDependencies=*/{}, /*workgroupAttributions=*/attributions);
  OpBuilder kernel = OpBuilder::atBlockEnd(&launch.getBody().front());
  Value thread = launch.getThreadIds().x;
  // The table of the block (the emitter of `hash`, ScatterEmitter.h).
  kernels::BlockHashTable table(kernel, loc, slots, probes,
                                launch.getWorkgroupAttributionBBArgs(), outs,
                                destinations, thread, threads);
  table.emitClear(kernel);

  // The thread's item, if it has one; the threads past the last item reach
  // the barriers as well.
  Value base =
      arith::MulIOp::create(kernel, loc, launch.getBlockIds().x, threads);
  Value item = arith::AddIOp::create(kernel, loc, base, thread);
  Value inside = arith::CmpIOp::create(kernel, loc, arith::CmpIPredicate::ult,
                                       item, count);
  scf::IfOp::create(kernel, loc, inside, [&](OpBuilder &then, Location) {
    auto add = [&](OpBuilder &b, Value buffer, Value member, Value value) {
      table.add(b, buffer, member, value);
    };
    emitItem(then, item, add);
    scf::YieldOp::create(then, loc);
  });

  // Each particle of the table, once to each destination.
  table.emitFlush(kernel);
  gpu::TerminatorOp::create(kernel, loc);
  bringIn(launch);
  return true;
}

LogicalResult Lowering::lowerScatterAdd(md_exec::ScatterAddOp op) {
  if (!op.isStorageForm())
    return op.emitOpError()
           << "is not in the storage form; run 'md-exec-assign-storage' first";
  Location loc = op.getLoc();
  OpBuilder builder(op);
  Value values = op.getValues(), indices = op.getIndices(),
        dest = op.getDest();
  auto destType = cast<MemRefType>(dest.getType());
  for (Value buffer : {values, indices, dest})
    if (!isDeviceType(buffer.getType()))
      return op.emitOpError() << "takes buffers on the device";
  auto loadIndex = [&](OpBuilder &b, Value k) -> Value {
    Value index = memref::LoadOp::create(
        b, loc, indices,
        cast<MemRefType>(indices.getType()).getRank() == 1
            ? ValueRange{k}
            : ValueRange{k, createIndex(b, loc, 0)});
    return arith::IndexCastOp::create(b, loc, b.getIndexType(), index);
  };
  if (op.overwrites()) {
    Value rows = createSize(builder, loc, dest);
    Type element = destType.getElementType();
    Type row = destType.getRank() == 1
                   ? element
                   : VectorType::get({destType.getDimSize(1)}, element);
    launchOver(builder, loc, rows, [&](OpBuilder &body, Value i) {
      storeElement(body, loc, createZero(body, loc, row), dest, i);
    });
  }
  Value count = createSize(builder, loc, values);
  // A thread a value, each added with an atomic of its own.
  auto emitAtomics = [&](OpBuilder &at) {
    launchOver(at, loc, count, [&](OpBuilder &body, Value k) {
      emitAtomicAdd(body, loc, loadElement(body, loc, values, k), dest,
                    loadIndex(body, k));
    });
  };
  // The atomics and the table add in an order that the threads decide,
  // which the stated algebra of the sum must allow (D301);
  // a `fixed_order` sum has no form on a device yet (fixed point is #416,
  // step 2).
  if (!destinationsAllowReorder(op))
    return op.emitOpError()
           << "adds with atomics in an order that the threads decide, and "
              "its sum is 'fixed_order'; no form of a fixed order exists on "
              "a device";
  md_exec::ScatterAttr scatter = op.getScatterAttr();
  if (!scatter || !scatter.isHash()) {
    emitAtomics(builder);
    return success();
  }
  // The table of a block, its precondition checked again with the
  // chooser's function (Scatter.h); from `least` values on, chosen on the
  // host by the count, as for the tuples (D283).
  SmallVector<md_exec::scatter::Destination> destinations;
  if (md_exec::scatter::Refusal refused = md_exec::scatter::checkHash(
          scatter.getSlots(), TypeRange{destType},
          md_exec::algebra::getDestinationAlgebras(op),
          launch.blockMemoryBytes, &destinations))
    return op.emitOpError()
           << "takes the strategy 'hash', whose precondition does not hold: "
           << *refused;
  std::optional<OpBuilder> chosen;
  if (scatter.getLeast() > 0) {
    Value many = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::uge, count,
        createIndex(builder, loc, scatter.getLeast()));
    auto choice = scf::IfOp::create(builder, loc, many, /*withElseRegion=*/true);
    OpBuilder few = choice.getElseBodyBuilder();
    emitAtomics(few);
    chosen.emplace(choice.getThenBodyBuilder());
  } else {
    chosen.emplace(builder);
  }
  OpBuilder &at = *chosen;
  Value one = createIndex(at, loc, 1);
  Value threads = createIndex(at, loc, blockSize);
  Value grid = createGroups(at, loc, count, blockSize);
  auto launch = gpu::LaunchOp::create(
      at, loc, grid, one, one, threads, one, one,
      /*dynamicSharedMemorySize=*/nullptr, /*asyncTokenType=*/nullptr,
      /*asyncDependencies=*/{},
      /*workgroupAttributions=*/
      kernels::getHashAttributions(context, scatter.getSlots(), destinations));
  OpBuilder kernel = OpBuilder::atBlockEnd(&launch.getBody().front());
  Value thread = launch.getThreadIds().x;
  kernels::BlockHashTable table(kernel, loc, scatter.getSlots(),
                                scatter.getProbes(),
                                launch.getWorkgroupAttributionBBArgs(), {dest},
                                destinations, thread, threads);
  table.emitClear(kernel);
  Value item = arith::AddIOp::create(
      kernel, loc,
      arith::MulIOp::create(kernel, loc, launch.getBlockIds().x, threads),
      thread);
  Value inside = arith::CmpIOp::create(kernel, loc, arith::CmpIPredicate::ult,
                                       item, count);
  scf::IfOp::create(kernel, loc, inside, [&](OpBuilder &then, Location) {
    table.add(then, dest, loadIndex(then, item),
              loadElement(then, loc, values, item));
    scf::YieldOp::create(then, loc);
  });
  table.emitFlush(kernel);
  gpu::TerminatorOp::create(kernel, loc);
  bringIn(launch);
  return success();
}

/// Lowers the op `at` by `lower`, which issues its work before `at`. If `at`
/// is marked to run on the second stream, that work goes there: between
/// calls of mdrtSideBegin and mdrtSideEnd, and it must allocate and free no
/// memory of the device, since the allocator hands a freed block to the
/// next allocation without waiting (D87, D449). The
/// reciprocal sums issue these calls themselves.
LogicalResult
Lowering::lowerOnSide(Operation *at, llvm::function_ref<LogicalResult()> lower) {
  if (!at->hasAttr(md_exec::kSideAttrName))
    return lower();
  OpBuilder builder(at);
  Location loc = at->getLoc();
  FunctionType none = builder.getFunctionType({}, {});
  unsigned lane = md_exec::getSideLane(at);
  if (lane != 1 && lane != 2)
    return at->emitOpError() << "names side stream " << lane
                             << "; there are streams 1 and 2";
  auto begin = func::CallOp::create(
      builder, loc,
      getOrDeclare(lane == 2 ? "mdrtSide2Begin" : "mdrtSideBegin", none),
      ValueRange());
  if (failed(lower()))
    return failure();
  builder.setInsertionPoint(at);
  auto end = func::CallOp::create(
      builder, loc,
      getOrDeclare(lane == 2 ? "mdrtSide2End" : "mdrtSideEnd", none),
      ValueRange());
  bool launches = false;
  for (Operation *issued = begin->getNextNode(); issued != end;
       issued = issued->getNextNode()) {
    if (allocates(issued))
      return at->emitOpError()
             << "allocates or frees memory on a second stream";
    issued->walk([&](gpu::LaunchOp) { launches = true; });
  }
  if (!launches)
    return at->emitOpError()
           << "runs on a second stream, but its lowering launches nothing "
              "there";
  return success();
}

LogicalResult Lowering::lowerOnceRun(ArrayRef<md_exec::TupleForOp> run) {
  md_exec::TupleForOp first = run.front();
  if (first->hasAttr("mdir.bonded_publication") && run.size() > 1 &&
      usesBondedUnits(run[1]))
    return lowerBondedUnits(run.drop_front(), first);
  if (usesBondedUnits(first))
    return lowerBondedUnits(run);
  Location loc = first.getLoc();
  setPurpose(run.back());
  OpBuilder builder(run.back());
  Value positions = first.getPositions();
  Type real = cast<MemRefType>(positions.getType()).getElementType();
  Value box = convertReal(builder, loc, first.getCellMutable().get(), real);
  Value inverse = createInverse(builder, loc, box);
  // The loops whose block computes the sums of a term over centers (#66),
  // and the others.
  SmallVector<CenterFusion *> fused;
  SmallVector<md_exec::TupleForOp> others;
  for (md_exec::TupleForOp loop : run) {
    if (CenterFusion *fusion = fusionOfForces.lookup(loop))
      fused.push_back(fusion);
    else
      others.push_back(loop);
  }
  auto getMembers = [&](md_exec::TupleForOp loop) -> FailureOr<Value> {
    Value found = members.lookup(loop.getIncidence());
    if (!found)
      return loop->emitOpError()
             << "has no members on the device to evaluate each tuple once";
    return found;
  };
  // The tuples of the other loops, one after the other: loop k takes the
  // numbers from ends[k - 1] to ends[k].
  SmallVector<Value> tupleMembers, ends;
  for (md_exec::TupleForOp loop : others) {
    FailureOr<Value> found = getMembers(loop);
    if (failed(found))
      return failure();
    tupleMembers.push_back(*found);
    Value count = createSize(builder, loc, *found);
    ends.push_back(ends.empty()
                       ? count
                       : arith::AddIOp::create(builder, loc, ends.back(),
                                               count));
  }
  // What the thread of item `item` of the other loops does; with `add`,
  // the values go to the table of the block (launchTupleBlocks).
  auto emitItemTo = [&](OpBuilder &body, Value item, AddToBuffer add) {
    std::function<void(OpBuilder &, size_t)> emitFrom = [&](OpBuilder &at,
                                                           size_t k) {
      auto emitLoop = [&](OpBuilder &b) {
        Value tuple = k == 0 ? item
                             : arith::SubIOp::create(b, loc, item,
                                                     ends[k - 1]);
        IRMapping local;
        md_exec::TupleForOp loop = others[k];
        auto toBuffer = [&](OpBuilder &c, unsigned out, Value member,
                            Value value) {
          add(c, loop.getOuts()[out], member, value);
        };
        emitTupleOnce(b, loop, tupleMembers[k], tuple, box, inverse, local,
                      add ? AddToMember(toBuffer) : AddToMember());
      };
      if (k + 1 == others.size()) {
        emitLoop(at);
        return;
      }
      Value mine = arith::CmpIOp::create(at, loc, arith::CmpIPredicate::ult,
                                         item, ends[k]);
      scf::IfOp::create(
          at, loc, mine,
          [&](OpBuilder &then, Location) {
            emitLoop(then);
            scf::YieldOp::create(then, loc);
          },
          [&](OpBuilder &otherwise, Location) {
            emitFrom(otherwise, k + 1);
            scf::YieldOp::create(otherwise, loc);
          });
    };
    emitFrom(body, 0);
  };
  auto emitItem = [&](OpBuilder &body, Value item) {
    emitItemTo(body, item, nullptr);
  };
  if (fused.empty()) {
    FailureOr<bool> launched =
        launchTupleBlocks(builder, loc, ends.back(), others, emitItemTo);
    if (failed(launched))
      return failure();
    if (!*launched)
      launchOver(builder, loc, ends.back(), emitItem);
    return success();
  }

  // Block k computes the sums of fusion k as a reduction of one part
  // computes them (emitReductions), the same rows in the same order, or
  // takes the totals of several parts from the buffer of the fusion
  // (lowerFusedSums); then the arithmetic after them, and the
  // tuples of its loop of forces, every so manyth. The blocks after them
  // take the items of the other loops.
  struct Fused {
    Value sumsMembers, forcesMembers, rows, tuples, forcesTuples, onePart;
    SmallVector<Type> types;
  };
  SmallVector<Fused> setup;
  int64_t numbers = 1;
  Value size = createSize(builder, loc, positions);
  for (CenterFusion *fusion : fused) {
    Fused entry;
    FailureOr<Value> sumsMembers = getMembers(fusion->sums);
    FailureOr<Value> forcesMembers = getMembers(fusion->forces);
    if (failed(sumsMembers) || failed(forcesMembers))
      return failure();
    entry.sumsMembers = *sumsMembers;
    entry.forcesMembers = *forcesMembers;
    entry.tuples = createSize(builder, loc, entry.sumsMembers);
    entry.forcesTuples = createSize(builder, loc, entry.forcesMembers);
    entry.rows = arith::MinUIOp::create(builder, loc, size, entry.tuples);
    Value parts = arith::MinSIOp::create(
        builder, loc, createIndex(builder, loc, blockSize),
        createGroups(builder, loc, entry.rows, 4 * blockSize));
    entry.onePart =
        arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq, parts,
                              createIndex(builder, loc, 1));
    for (unsigned i = 0, e = fusion->sums.getReduce().size(); i != e; ++i)
      entry.types.push_back(md_exec::getKernelValueType(
          fusion->sums.getScratch()[2 * i].getType()));
    numbers = std::max(numbers, countKernelNumbers(entry.types));
    setup.push_back(entry);
  }
  Value numFused = createIndex(builder, loc, fused.size());
  Value blocks = numFused;
  if (!others.empty())
    blocks = arith::AddIOp::create(
        builder, loc, blocks,
        createGroups(builder, loc, ends.back(), blockSize));

  auto emitFused = [&](OpBuilder &b, size_t k, Value thread, Value shared) {
    CenterFusion &fusion = *fused[k];
    const Fused &entry = setup[k];
    md_exec::TupleForOp sums = fusion.sums;
    Value threads = createIndex(b, loc, blockSize);
    auto choose = scf::IfOp::create(b, loc, entry.types, entry.onePart,
                                    /*withElseRegion=*/true);
    {
      OpBuilder one = choose.getThenBodyBuilder();
      SmallVector<Value> zeros;
      for (Type type : entry.types)
        zeros.push_back(createZero(one, loc, type));
      auto loop = scf::ForOp::create(
          one, loc, thread, entry.rows, threads, zeros,
          [&](OpBuilder &inner, Location, Value i, ValueRange partial) {
            SmallVector<Value> values = emitTuplesOnceWithSums(
                inner, sums, entry.sumsMembers, i, entry.rows, entry.tuples,
                box, inverse);
            SmallVector<Value> next;
            for (auto [sum, value] : llvm::zip(partial, values))
              next.push_back(arith::AddFOp::create(inner, loc, sum, value));
            scf::YieldOp::create(inner, loc, next);
          });
      scf::YieldOp::create(one, loc,
                           reduceInBlock(one, loc, loop.getResults(), thread,
                                         shared, kernels::Combiner::Add));
    }
    {
      OpBuilder several = choose.getElseBodyBuilder();
      SmallVector<Value> totals;
      for (unsigned i = 0, e = entry.types.size(); i != e; ++i)
        totals.push_back(memref::LoadOp::create(
            several, loc, fusion.totals,
            ValueRange{createIndex(several, loc, i)}));
      scf::YieldOp::create(several, loc, totals);
    }
    // As finishSums adds them to the values the loop starts from.
    IRMapping map;
    for (auto [i, placeholder] : llvm::enumerate(fusion.placeholders))
      map.map(placeholder,
              arith::AddFOp::create(b, loc, sums.getReduce()[i],
                                    choose.getResult(i)));
    for (Operation *op : fusion.chain)
      b.clone(*op, map);
    IRMapping local;
    for (Operation *op : fusion.chain)
      for (Value result : op->getResults())
        local.map(result, map.lookup(result));
    scf::ForOp::create(b, loc, thread, entry.forcesTuples, threads,
                       ValueRange(),
                       [&](OpBuilder &inner, Location, Value tuple,
                           ValueRange) {
                         IRMapping inside = local;
                         emitTupleOnce(inner, fusion.forces,
                                       entry.forcesMembers, tuple, box,
                                       inverse, inside);
                         scf::YieldOp::create(inner, loc);
                       });
  };
  launchSharedBlocks(
      builder, loc, blocks, numbers,
      [&](OpBuilder &body, Value block, Value thread, Value shared) {
        std::function<void(OpBuilder &, size_t)> dispatch =
            [&](OpBuilder &at, size_t k) {
              if (k == fused.size()) {
                if (others.empty())
                  return;
                Value item = arith::AddIOp::create(
                    at, loc,
                    arith::MulIOp::create(
                        at, loc,
                        arith::SubIOp::create(at, loc, block, numFused),
                        createIndex(at, loc, blockSize)),
                    thread);
                Value inside = arith::CmpIOp::create(
                    at, loc, arith::CmpIPredicate::ult, item, ends.back());
                scf::IfOp::create(at, loc, inside,
                                  [&](OpBuilder &then, Location) {
                                    emitItem(then, item);
                                    scf::YieldOp::create(then, loc);
                                  });
                return;
              }
              Value mine =
                  arith::CmpIOp::create(at, loc, arith::CmpIPredicate::eq,
                                        block, createIndex(at, loc, k));
              scf::IfOp::create(
                  at, loc, mine,
                  [&](OpBuilder &then, Location) {
                    emitFused(then, k, thread, shared);
                    scf::YieldOp::create(then, loc);
                  },
                  [&](OpBuilder &otherwise, Location) {
                    dispatch(otherwise, k + 1);
                    scf::YieldOp::create(otherwise, loc);
                  });
            };
        dispatch(body, 0);
      });
  return success();
}

void Lowering::findRows(func::FuncOp function) {
  // A loop over tuples with a flag is lowered alone
  // (D278).
  auto isRowLoop = [&](Operation *op) {
    if (auto tuple = dyn_cast<md_exec::TupleForOp>(op))
      return !usesBondedUnits(tuple) && !tuple.getDisjoint() &&
             !evaluatesOnce(tuple) && !hasFlags(tuple);
    // A loop that takes each pair once runs over groups, not rows (D89). A
    // loop over the rows of a domain is lowered alone (D290), and so is a
    // loop of batched stages (D293).
    auto pair = dyn_cast<md_exec::PairForOp>(op);
    return pair && !module->hasAttr("mdir.towers_grid") && !appliesBatchedStage(pair) &&
           pair.getTraversal() == md_exec::Traversal::Directed &&
           pair.getConflict() == md_exec::Conflict::OwnerOnly &&
           !pair.getCenters() &&
           pair.getImages() == md_exec::Images::Minimum;
  };
  auto getPositions = [](Operation *op) -> Value {
    if (auto pair = dyn_cast<md_exec::PairForOp>(op))
      return pair.getPositions();
    return cast<md_exec::TupleForOp>(op).getPositions();
  };
  auto getOuts = [](Operation *op) -> ValueRange {
    if (auto pair = dyn_cast<md_exec::PairForOp>(op))
      return pair.getOuts();
    return cast<md_exec::TupleForOp>(op).getOuts();
  };
  auto finish = [&](SmallVector<Operation *> &run) {
    if (run.size() >= 2 && fuseRows) {
      rows[run.back()] = run;
      inRows.insert(run.begin(), run.end());
    }
    run.clear();
  };
  function.walk([&](Block *block) {
    SmallVector<Operation *> run;
    DenseSet<Value> written, read, sums;
    for (Operation &op : *block) {
      if (!isRowLoop(&op)) {
        // Constants may lie between the loops of a run; they are not
        // loops, and are lowered where they are.
        if (isa<arith::ConstantOp>(op))
          continue;
        finish(run);
        written.clear();
        read.clear();
        sums.clear();
        continue;
      }
      // A loop joins the run if it takes the same positions, reads nothing
      // that a loop of the run writes and writes nothing that one reads,
      // so that the order of the loops within a thread is the only order
      // that matters, and has buffers for its global sums of its own:
      // storage may give loops that ran one after the other the same
      // buffers, which one kernel would write at once.
      ValueRange scratch = isa<md_exec::PairForOp>(op)
                               ? cast<md_exec::PairForOp>(op).getScratch()
                               : cast<md_exec::TupleForOp>(op).getScratch();
      // A run is on one stream (D449).
      bool joins = !run.empty() && getPositions(&op) == getPositions(run[0]) &&
                   md_exec::getSideLane(&op) == md_exec::getSideLane(run[0]);
      // The loops over pairs of a run share the order of one structure.
      if (auto pair = dyn_cast<md_exec::PairForOp>(op))
        for (Operation *member : run)
          if (auto other = dyn_cast<md_exec::PairForOp>(member))
            joins &= other.getNeighbors() == pair.getNeighbors();
      if (joins)
        for (Value operand : op.getOperands())
          if ((written.contains(operand) &&
               !llvm::is_contained(getOuts(&op), operand)) ||
              sums.contains(operand))
            joins = false;
      for (Value out : llvm::concat<Value>(getOuts(&op), scratch))
        joins &= !read.contains(out);
      if (!joins) {
        finish(run);
        written.clear();
        read.clear();
        sums.clear();
      }
      run.push_back(&op);
      for (Value out : getOuts(&op))
        written.insert(out);
      for (Value operand : op.getOperands())
        if (!llvm::is_contained(getOuts(&op), operand))
          read.insert(operand);
      for (Value buffer : scratch)
        sums.insert(buffer);
    }
    finish(run);
  });

  // Runs of loops over disjoint tuples: a thread evaluates the tuple of
  // each loop whose member at place 0 it is. A loop joins the run if it
  // reads nothing that a loop of the run writes and writes nothing that
  // one reads, in its destinations or its scratch (a loop that
  // overwrites writes every particle), and has
  // buffers for its global sums of its own. The sets of a disjoint union
  // give such runs (md-bypass-updates, D83). A run between a loop over
  // particles that it reads and one that reads it is an integration run,
  // one kernel with them (D110).
  auto finishDisjoint = [&](SmallVector<Operation *> &run) {
    if (fuseRows && fuseIntegration && !run.empty() &&
        recordIntegration(run))
      run.clear();
    else
      finish(run);
  };
  function.walk([&](Block *block) {
    SmallVector<Operation *> run;
    DenseSet<Value> written, read, sums;
    for (Operation &op : *block) {
      auto tuple = dyn_cast<md_exec::TupleForOp>(op);
      if (!tuple || !tuple.getDisjoint()) {
        if (isa<arith::ConstantOp>(op))
          continue;
        finishDisjoint(run);
        written.clear();
        read.clear();
        sums.clear();
        continue;
      }
      // The loops with flags, the tests of the constraints, are a run of
      // their own: one kernel, whose flags one event covers
      // (D278); no other loop joins them.
      bool joins = !run.empty() &&
                   hasFlags(tuple) ==
                       hasFlags(cast<md_exec::TupleForOp>(run.front()));
      for (Value operand : op.getOperands())
        joins &= !written.contains(operand) && !sums.contains(operand);
      for (Value out :
           llvm::concat<Value>(tuple.getOuts(), tuple.getScratch()))
        joins &= !read.contains(out);
      if (!joins) {
        finishDisjoint(run);
        written.clear();
        read.clear();
        sums.clear();
      }
      run.push_back(&op);
      for (Value out : tuple.getOuts())
        written.insert(out);
      for (Value operand : op.getOperands())
        if (!llvm::is_contained(tuple.getOuts(), operand))
          read.insert(operand);
      for (Value buffer : tuple.getScratch())
        sums.insert(buffer);
    }
    finishDisjoint(run);
  });
}

/// Returns true if `op` writes every element of `buffer` and reads none:
/// a loop that overwrites it, or the forces of the reciprocal sum.
static bool overwritesAll(Operation *op, Value buffer) {
  auto readsOnlyAs = [&](ValueRange outs) {
    unsigned uses = 0;
    for (Value operand : op->getOperands())
      uses += operand == buffer;
    return uses == unsigned(llvm::count(outs, buffer));
  };
  if (auto loop = dyn_cast<md_exec::ParticleForOp>(op))
    return llvm::is_contained(loop.getOuts(), buffer) &&
           readsOnlyAs(loop.getOuts());
  auto overwrites = [&](auto loop) {
    for (auto [index, out] : llvm::enumerate(loop.getOuts()))
      if (out == buffer && !loop.overwrites(index))
        return false;
    return llvm::is_contained(loop.getOuts(), buffer) &&
           readsOnlyAs(loop.getOuts());
  };
  if (auto loop = dyn_cast<md_exec::TupleForOp>(op))
    return overwrites(loop);
  if (auto loop = dyn_cast<md_exec::PairForOp>(op))
    return overwrites(loop);
  if (auto loop = dyn_cast<md_alg::TraversePairsOp>(op))
    return overwrites(loop);
  if (auto reciprocal = dyn_cast<md_exec::ReciprocalOp>(op))
    return reciprocal.getOut() == buffer &&
           readsOnlyAs(ValueRange(reciprocal.getOut()));
  return false;
}

/// Returns true if nothing reads `buffer` after `op` before an op writes
/// all of it: the ops after `op` in its block, and, in the body of an
/// scf.for that passes `buffer` on to the next iteration unchanged, the
/// ops before `op` too and the ops after the loop for its result.
static bool isDeadAfter(Value buffer, Operation *op) {
  Block *block = op->getBlock();
  auto touches = [&](Operation *other) {
    return llvm::any_of(buffer.getUsers(), [&](Operation *user) {
      return other->isAncestor(user);
    });
  };
  bool wrapped = false;
  for (Operation *next = op->getNextNode(); next && next != op;) {
    if (next->hasTrait<OpTrait::IsTerminator>()) {
      auto loop = dyn_cast<scf::ForOp>(block->getParentOp());
      auto argument = dyn_cast<BlockArgument>(buffer);
      if (wrapped || !loop || !argument || argument.getOwner() != block ||
          argument.getArgNumber() == 0)
        return false;
      unsigned index = argument.getArgNumber() - 1;
      if (next->getOperand(index) != buffer ||
          !isDeadAfter(loop.getResult(index), loop))
        return false;
      wrapped = true;
      next = &block->front();
      continue;
    }
    if (touches(next))
      return overwritesAll(next, buffer);
    next = next->getNextNode();
  }
  return false;
}

bool Lowering::recordIntegration(ArrayRef<Operation *> run) {
  // The loop before: the op before the run but constants, a loop over
  // particles with no reductions whose destinations the run reads.
  Operation *first = run.front();
  Operation *previous = first->getPrevNode();
  while (previous && isa<arith::ConstantOp>(previous))
    previous = previous->getPrevNode();
  // A loop of an other run (the loop after of the run before, in a
  // minimization) stays there.
  auto before = dyn_cast_or_null<md_exec::ParticleForOp>(previous);
  if (!before || !before.getReduce().empty() || before.getOuts().empty())
    return false;
  // A loop that is the loop after of a run is the loop before of a further
  // stage of it (D482) where the loops take the tuples of the
  // same sets, in the same order, and nothing lies between them and their
  // loop after; otherwise it stays there.
  kernels::IntegrationRun *chain = nullptr;
  if (inRows.contains(before)) {
    auto found = integrations.find(before);
    if (!chainIntegration || found == integrations.end())
      return false;
    chain = &found->second;
    if (chain->loops.size() != run.size())
      return false;
    for (auto [op, first] : llvm::zip(run, chain->loops)) {
      auto loop = cast<md_exec::TupleForOp>(op);
      if (loop.getIncidence() != first.getIncidence() ||
          loop.getArity() != first.getArity())
        return false;
    }
  }
  DenseSet<Value> beforeOuts(before.getOuts().begin(),
                             before.getOuts().end());
  DenseSet<Value> loopOuts;
  SmallVector<md_exec::TupleForOp, 4> loops;
  Value positions;
  bool readsBefore = false;
  for (Operation *op : run) {
    auto loop = cast<md_exec::TupleForOp>(op);
    // A loop on the second stream is issued there alone, not in a kernel
    // with loops of the first (D449).
    if (loop->hasAttr(md_exec::kSideAttrName))
      return false;
    // The loops take the particles of one set, have no reductions but a
    // flag each at most, the test of the constraints that the member at
    // place 0 sets (D278), and write none of what the
    // loop before wrote.
    if (loop.getOuts().empty() || loop.getReduce().size() > 1 ||
        (loop.getReduce().size() == 1 &&
         !loop.getReduce().front().getType().isInteger(1)))
      return false;
    if (!positions)
      positions = loop.getPositions();
    else if (loop.getPositions() != positions)
      return false;
    for (Value out : loop.getOuts())
      if (beforeOuts.contains(out))
        return false;
    for (Value operand : loop.getOperands())
      readsBefore |= beforeOuts.contains(operand);
    loops.push_back(loop);
    loopOuts.insert(loop.getOuts().begin(), loop.getOuts().end());
  }
  if (!readsBefore)
    return false;
  // The loop after: the first op after the run that touches what the loop
  // before or the run wrote, a loop over particles that reads it; the ops
  // between touch none of it.
  Operation *next = run.back()->getNextNode();
  md_exec::ParticleForOp after;
  while (next) {
    bool touches = llvm::any_of(next->getOperands(), [&](Value operand) {
      return beforeOuts.contains(operand) || loopOuts.contains(operand);
    });
    if (touches) {
      after = dyn_cast<md_exec::ParticleForOp>(next);
      break;
    }
    if (next->hasTrait<OpTrait::IsTerminator>() || next->getNumRegions() != 0)
      return false;
    // Between the loops of a chain and their loop after lie only ops
    // without effects on memory (the scalars of the loop after): the
    // kernels take the place of the last loop after.
    if (chain && !isMemoryEffectFree(next))
      return false;
    next = next->getNextNode();
  }
  if (!after || inRows.contains(after))
    return false;
  // The loop after reads what the loop before wrote and what the loops
  // over tuples wrote, and takes the particles of the loop before.
  bool readsLoops = false;
  for (Value in : after.getIns())
    readsLoops |= loopOuts.contains(in);
  if (!readsLoops || after.getIns().empty() || before.getIns().empty())
    return false;
  SmallVector<SmallVector<bool, 2>, 4> keepOuts;
  for (md_exec::TupleForOp loop : loops) {
    SmallVector<bool, 2> keep;
    for (Value out : loop.getOuts())
      keep.push_back(!isDeadAfter(out, after));
    keepOuts.push_back(keep);
  }
  if (chain) {
    // Without the chain, a stage whose loop before was the loop after of
    // a joined stage would have been lowered alone, and the next one
    // joined: the stages alternate. A stage that would have been alone
    // takes the positions as stored, as the kernel of the loops alone
    // computes their displacements, so that the chain rounds as the
    // kernels it replaces (#102).
    bool previousJoined =
        chain->chained.empty() || chain->chained.back().joinedWithoutChain;
    kernels::IntegrationRun::Stage stage;
    stage.loops = loops;
    stage.after = after;
    stage.keepOuts = keepOuts;
    stage.joinedWithoutChain = !previousJoined;
    stage.storedPositions = deterministic || !stage.joinedWithoutChain;
    kernels::IntegrationRun extended = *chain;
    extended.chained.push_back(stage);
    integrations.erase(before);
    integrations[after] = extended;
    inRows.insert(run.begin(), run.end());
    inRows.insert(after);
    return true;
  }
  kernels::IntegrationRun integration;
  // In the deterministic mode the joined kernel computes the displacements
  // of the tuples as the kernels of the loops alone do (#102).
  integration.storedPositions = deterministic;
  integration.before = before;
  integration.loops = loops;
  integration.after = after;
  integration.keepOuts = keepOuts;
  integrations[after] = integration;
  inRows.insert(before);
  inRows.insert(run.begin(), run.end());
  inRows.insert(after);
  return true;
}

LogicalResult Lowering::lowerIntegration(const kernels::IntegrationRun &given) {
  kernels::IntegrationRun run = given;
  // The kernels take the place of the last loop after, that of the last
  // stage of a chain (D482).
  md_exec::ParticleForOp before = run.before,
                         after = run.chained.empty()
                                     ? run.after
                                     : run.chained.back().after;
  Location loc = after.getLoc();
  OpBuilder builder(after);
  setPurpose(before);
  purpose += "_integration" + std::to_string(run.loops.size());
  if (!run.chained.empty())
    purpose += "_chain" + std::to_string(run.chained.size() + 1);

  // The loops over tuples of every stage, in order.
  SmallVector<md_exec::TupleForOp> allLoops(run.loops.begin(),
                                            run.loops.end());
  for (const kernels::IntegrationRun::Stage &stage : run.chained)
    allLoops.append(stage.loops.begin(), stage.loops.end());

  // The flag of each loop that tests its tuples (D278),
  // one of its own (D118).
  SmallVector<Flag> loopFlags;
  auto flagsOf = [&](ArrayRef<md_exec::TupleForOp> loops,
                     SmallVectorImpl<Value> &of) {
    for (md_exec::TupleForOp loop : loops) {
      if (loop.getReduce().empty()) {
        of.push_back(Value());
        continue;
      }
      loopFlags.push_back(getFlag(flags.size(), loc));
      of.push_back(loopFlags.back().device);
    }
  };
  flagsOf(run.loops, run.flags);
  for (kernels::IntegrationRun::Stage &stage : run.chained)
    flagsOf(stage.loops, stage.flags);

  // The cells of the loops over tuples, in the type of their kernels.
  SmallVector<Value> boxes, inverses;
  for (md_exec::TupleForOp loop : allLoops) {
    Type real = cast<MemRefType>(loop.getPositions().getType()).getElementType();
    Type computed =
        cast<VectorType>(loop.getKernel().front().getArgument(0).getType())
            .getElementType();
    Value box = convertReal(builder, loc, loop.getCellMutable().get(), real);
    boxes.push_back(convertReal(builder, loc, box, computed));
    inverses.push_back(
        convertReal(builder, loc, createInverse(builder, loc, box), computed));
  }

  // The reductions of the loop after, as lowerParticleFor has them.
  SmallVector<int> places;
  unsigned numSums = 0, numFlags = 0;
  for (Value value : after.getReduce())
    places.push_back(value.getType().isInteger(1) ? -int(++numFlags)
                                                  : int(numSums++));
  if (failed(checkScratch(after, numSums, after.getScratch().size())))
    return failure();
  SmallVector<Flag, 2> used;
  for (unsigned i = 0; i != numFlags; ++i)
    // A flag of its own for each loop: the runtime reads a flag after the
    // kernels issued before the read, not at its place in the stream, so a
    // later loop that shared it could set it before the read (D118).
    used.push_back(getFlag(flags.size(), loc));

  Value size = createSize(builder, loc, before.getIns().front());
  auto storeAfter = [&](OpBuilder &b, Value member,
                        ArrayRef<Value> contributions) {
          for (auto [index, value] : llvm::enumerate(contributions)) {
            int place = places[index];
            if (place >= 0) {
              storeElement(b, loc, value, after.getScratch()[2 * place],
                           member);
              continue;
            }
            Value device = used[-place - 1].device;
            scf::IfOp::create(b, loc, value, [&](OpBuilder &then, Location) {
              Value set = arith::ConstantOp::create(
                  then, loc, then.getI32Type(), then.getI32IntegerAttr(1));
              memref::StoreOp::create(then, loc, set, device,
                                      ValueRange{createIndex(then, loc, 0)});
              scf::YieldOp::create(then, loc);
            });
          }
  };
  // The particles in no tuple and the tuples within a warp, which list
  // the tuples across warps; then those. The count of the list (word 0)
  // and the count of the blocks of the second kernel that are done with
  // it (word 1) are allocated once, where the function begins, and the
  // second kernel leaves them zero.
  Type narrow = builder.getI32Type();
  Value acrossList = createDeviceBuffer(
      builder, loc, getDeviceType({ShapedType::kDynamic}, narrow),
      ValueRange{size});
  Value acrossCount;
  {
    Block &entry = current.getBody().front();
    OpBuilder atEntry(&entry, entry.begin());
    acrossCount = createDeviceBuffer(atEntry, loc, getDeviceType({2}, narrow),
                                     ValueRange());
    launchOver(atEntry, loc, createIndex(atEntry, loc, 2),
               [&](OpBuilder &body, Value word) {
                 memref::StoreOp::create(
                     body, loc,
                     arith::ConstantOp::create(body, loc, narrow,
                                               body.getI32IntegerAttr(0)),
                     acrossCount, ValueRange{word});
               });
  }
  int64_t stride = kernels::getIntegrationStride(run);
  Value warps = arith::CeilDivUIOp::create(builder, loc, size,
                                           createIndex(builder, loc, stride));
  Value slots = arith::MulIOp::create(builder, loc, warps,
                                      createIndex(builder, loc, 32));
  launchOver(builder, loc, slots, [&](OpBuilder &body, Value thread) {
    kernels::emitIntegrationThread(body, run, boxes, inverses, thread, size,
                                   acrossList, acrossCount, /*across=*/false,
                                   storeAfter);
  });
  // The second kernel: a warp in each block, one block for every 1024
  // particles, so that the listed tuples, a thread each, spread over the
  // multiprocessors instead of waiting in turns in one block. Where the
  // list is not empty, the last block to finish clears the counts; every
  // block has read the count of the list before it counts itself done.
  // TYK2 under TOWERS (470 tuples a step, RTX 4090): 21 to 4.6 us a
  // kernel; an empty list (JAC) takes 0.9 us, as in one block.
  {
    const int64_t tailBlock = 32, tailParticles = 1024;
    Value one = createIndex(builder, loc, 1);
    Value grid = createGroups(builder, loc, size, tailParticles);
    Value block = createIndex(builder, loc, tailBlock);
    auto launch =
        gpu::LaunchOp::create(builder, loc, grid, one, one, block, one, one);
    OpBuilder kernel = OpBuilder::atBlockEnd(&launch.getBody().front());
    Value local = launch.getThreadIds().x;
    Value thread = arith::AddIOp::create(
        kernel, loc,
        arith::MulIOp::create(kernel, loc, launch.getBlockIds().x, block),
        local);
    Value span = arith::MulIOp::create(kernel, loc, launch.getGridSize().x,
                                       block);
    // An empty list leaves both counts zero: no block counts itself done.
    Value listed = arith::CmpIOp::create(
        kernel, loc, arith::CmpIPredicate::ne,
        memref::LoadOp::create(kernel, loc, acrossCount,
                               ValueRange{createIndex(kernel, loc, 0)}),
        arith::ConstantOp::create(kernel, loc, narrow,
                                  kernel.getI32IntegerAttr(0)));
    kernels::emitIntegrationThread(kernel, run, boxes, inverses, thread, span,
                                   acrossList, acrossCount, /*across=*/true,
                                   storeAfter);
    auto any = scf::IfOp::create(kernel, loc, listed, /*withElseRegion=*/false);
    OpBuilder inside = OpBuilder::atBlockBegin(any.thenBlock());
    gpu::BarrierOp::create(inside, loc);
    Value first = arith::CmpIOp::create(inside, loc, arith::CmpIPredicate::eq,
                                        local, createIndex(inside, loc, 0));
    scf::IfOp::create(inside, loc, first, [&](OpBuilder &b, Location) {
      Type i64 = b.getI64Type();
      Value base = arith::IndexCastOp::create(
          b, loc, i64,
          memref::ExtractAlignedPointerAsIndexOp::create(b, loc, acrossCount));
      Value address = arith::AddIOp::create(
          b, loc, base,
          arith::ConstantOp::create(b, loc, i64, b.getI64IntegerAttr(4)));
      Value pointer = LLVM::IntToPtrOp::create(
          b, loc, LLVM::LLVMPointerType::get(b.getContext(), 1), address);
      Value done = LLVM::AtomicRMWOp::create(
          b, loc, LLVM::AtomicBinOp::add, pointer,
          arith::ConstantOp::create(b, loc, narrow, b.getI32IntegerAttr(1)),
          LLVM::AtomicOrdering::acq_rel, StringRef("device"));
      Value blocks = arith::IndexCastOp::create(
          b, loc, narrow,
          arith::SubIOp::create(b, loc, launch.getGridSize().x,
                                createIndex(b, loc, 1)));
      Value last = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                         done, blocks);
      scf::IfOp::create(b, loc, last, [&](OpBuilder &c, Location) {
        Value zero = arith::ConstantOp::create(c, loc, narrow,
                                               c.getI32IntegerAttr(0));
        for (int64_t word = 0; word != 2; ++word)
          memref::StoreOp::create(c, loc, zero, acrossCount,
                                  ValueRange{createIndex(c, loc, word)});
        scf::YieldOp::create(c, loc);
      });
      scf::YieldOp::create(b, loc);
    });
    gpu::TerminatorOp::create(kernel, loc);
    bringIn(launch);
  }
  {
    auto type = cast<MemRefType>(acrossList.getType());
    Value plain = memref::MemorySpaceCastOp::create(
        builder, loc, MemRefType::get(type.getShape(), type.getElementType()),
        acrossList);
    gpu::DeallocOp::create(builder, loc, /*asyncToken=*/Type(),
                           /*asyncDependencies=*/ValueRange(), plain);
  }

  SmallVector<Value> contributions, partials;
  for (unsigned i = 0; i != numSums; ++i) {
    contributions.push_back(after.getScratch()[2 * i]);
    partials.push_back(after.getScratch()[2 * i + 1]);
  }
  SmallVector<Value> sums = emitReductions(builder, loc, contributions,
                                           partials, size,
                                           kernels::Combiner::Add);
  for (auto [index, start] : llvm::enumerate(after.getReduce())) {
    int place = places[index];
    if (place < 0) {
      replaceWithFlag(builder, loc, used[-place - 1], start,
                      after.getResult(index));
      continue;
    }
    Value total = arith::AddFOp::create(builder, loc, start, sums[place]);
    after.getResult(index).replaceAllUsesWith(total);
  }
  // The flags of the loops over tuples, which both kernels set: one event
  // after them for all.
  if (!loopFlags.empty()) {
    SmallVector<Value> starts, results;
    for (md_exec::TupleForOp loop : allLoops)
      if (!loop.getReduce().empty()) {
        starts.push_back(loop.getReduce().front());
        results.push_back(loop.getResult(0));
      }
    replaceWithFlags(builder, loc, loopFlags, starts, results);
  }
  return success();
}

/// The particle at `place` of `order`, the order of the cells of a
/// neighbor matrix, or particle 0 at a place that the build left empty
/// because the positions that it found there are not numbers or are beyond
/// any cell (D107): every index stays inside the buffers of the particles.
static Value emitPlacedParticle(OpBuilder &builder, Location loc, Value order,
                                Value place) {
  Value at = memref::LoadOp::create(builder, loc, order, ValueRange{place});
  Value zero = arith::ConstantOp::create(
      builder, loc, at.getType(), builder.getIntegerAttr(at.getType(), 0));
  Value placed = arith::CmpIOp::create(builder, loc,
                                       arith::CmpIPredicate::sge, at, zero);
  Value safe = arith::SelectOp::create(builder, loc, placed, at, zero);
  return arith::IndexCastOp::create(builder, loc, builder.getIndexType(),
                                    safe);
}

PairLayout Lowering::gatherInOrder(OpBuilder &builder, Location loc,
                                   const Neighbors &structure,
                                   Value positions, ValueRange ins,
                                   Operation *after) {
  PairLayout layout;
  layout.order = structure.order;
  SmallVector<Value> sources = {positions};
  sources.append(ins.begin(), ins.end());
  SmallVector<Value> targets;
  for (Value source : sources) {
    auto type = cast<MemRefType>(source.getType());
    SmallVector<Value> sizes = {structure.size};
    Value target = createDeviceBuffer(builder, loc, type, sizes);
    targets.push_back(target);
  }
  launchOver(builder, loc, structure.size, [&](OpBuilder &body, Value place) {
    // A place left empty by the build (D107) takes the values of particle
    // 0, which no loop reads there (launchRows).
    Value particle = emitPlacedParticle(body, loc, structure.order, place);
    for (auto [source, target] : llvm::zip(sources, targets))
      storeElement(body, loc, loadElement(body, loc, source, particle),
                   target, place);
  });
  // The buffers are freed once the loop has read them.
  OpBuilder release(after->getContext());
  release.setInsertionPointAfter(after);
  for (Value target : targets) {
    auto type = cast<MemRefType>(target.getType());
    Value plain = memref::MemorySpaceCastOp::create(
        release, loc, MemRefType::get(type.getShape(), type.getElementType()),
        target);
    gpu::DeallocOp::create(release, loc, /*asyncToken=*/Type(),
                           /*asyncDependencies=*/ValueRange(), plain);
  }
  layout.positions = targets.front();
  layout.ins.assign(targets.begin() + 1, targets.end());
  return layout;
}

LogicalResult Lowering::lowerRows(ArrayRef<Operation *> run) {
  Operation *last = run.back();
  // The kernel of a run is named after its first loop and its length.
  setPurpose(run.front());
  purpose += "_run" + std::to_string(run.size());
  Location loc = last->getLoc();
  OpBuilder builder(last);

  // What each loop needs from the host: its structure of neighbors, and
  // the cell as the vector of its edge lengths.
  struct Loop {
    Operation *op;
    Neighbors structure;
    Value box, inverse;
    /// The rows of the neighbor matrix of a loop over pairs.
    Value entries;
  };
  SmallVector<Loop> loops;
  Value positions;
  for (Operation *op : run) {
    Loop loop;
    loop.op = op;
    Value cell;
    if (auto pair = dyn_cast<md_exec::PairForOp>(op)) {
      if (failed(checkScratch(op, pair.getReduce().size(),
                              pair.getScratch().size())) ||
          failed(getNeighbors(op, pair.getNeighbors(), loop.structure)))
        return failure();
      positions = pair.getPositions();
      cell = pair.getCellMutable().get();
      loop.entries = getMatrixEntries(builder, loc, loop.structure.handle);
    } else {
      auto tuple = cast<md_exec::TupleForOp>(op);
      if (!hasFlags(tuple) &&
          failed(checkScratch(op, tuple.getReduce().size(),
                              tuple.getScratch().size())))
        return failure();
      positions = tuple.getPositions();
      cell = tuple.getCellMutable().get();
    }
    Type real = cast<MemRefType>(positions.getType()).getElementType();
    loop.box = convertReal(builder, loc, cell, real);
    loop.inverse = createInverse(builder, loc, loop.box);
    loops.push_back(loop);
  }
  Value size = createSize(builder, loc, positions);

  // The loops over pairs run in the order of the cells of their structure,
  // which is one for the run (findRows), and the loops over tuples take the
  // particle at the place of the thread (D86).
  DenseMap<Operation *, PairLayout> layouts;
  Value order;
  for (Loop &loop : loops)
    if (auto pair = dyn_cast<md_exec::PairForOp>(loop.op)) {
      layouts[loop.op] = gatherInOrder(builder, loc, loop.structure,
                                       pair.getPositions(), pair.getIns(),
                                       last);
      order = loop.structure.order;
    }

  // Loops over disjoint tuples: one thread for each particle, which
  // evaluates the tuples of which it is the member at place 0. The loops
  // may be over particles of different sets, and a thread past those of
  // a loop does nothing in it.
  auto isDisjoint = [](Operation *op) {
    auto tuple = dyn_cast<md_exec::TupleForOp>(op);
    return tuple && tuple.getDisjoint();
  };
  if (isDisjoint(run.front())) {
    SmallVector<Value> sizes;
    for (Loop &loop : loops) {
      sizes.push_back(createSize(
          builder, loc, cast<md_exec::TupleForOp>(loop.op).getPositions()));
      size = arith::MaxUIOp::create(builder, loc, size, sizes.back());
    }
    // A run of loops with flags (findRows): each loop a flag of its own,
    // set by a thread whose tuple yields true (D278).
    bool flagged = hasFlags(cast<md_exec::TupleForOp>(run.front()));
    SmallVector<SmallVector<Flag, 1>> loopFlags(loops.size());
    if (flagged)
      for (auto [loop, used] : llvm::zip(loops, loopFlags)) {
        auto tuple = cast<md_exec::TupleForOp>(loop.op);
        if (!llvm::all_of(tuple.getReduce(), [](Value value) {
              return value.getType().isInteger(1);
            }))
          return tuple->emitOpError()
                 << "joins a run of loops with flags with a global sum";
        for (unsigned i = 0, e = tuple.getReduce().size(); i != e; ++i)
          used.push_back(getFlag(flags.size(), loc));
      }
    launchOver(builder, loc, size, [&](OpBuilder &body, Value particle) {
      for (auto [loop, own, used] : llvm::zip(loops, sizes, loopFlags)) {
        auto tuple = cast<md_exec::TupleForOp>(loop.op);
        Value inside = arith::CmpIOp::create(
            body, loc, arith::CmpIPredicate::ult, particle, own);
        auto branch = scf::IfOp::create(body, loc, inside);
        OpBuilder then = branch.getThenBodyBuilder();
        IRMapping local;
        SmallVector<Value> contributions =
            emitTupleKernel(then, tuple, tuple.getIncidence(), loop.box,
                            loop.inverse, particle, local);
        for (auto [index, value] : llvm::enumerate(contributions)) {
          if (!flagged) {
            storeElement(then, loc, value, tuple.getScratch()[2 * index],
                         particle);
            continue;
          }
          Value device = used[index].device;
          scf::IfOp::create(then, loc, value, [&](OpBuilder &set, Location) {
            Value one = arith::ConstantOp::create(set, loc, set.getI32Type(),
                                                  set.getI32IntegerAttr(1));
            memref::StoreOp::create(set, loc, one, device,
                                    ValueRange{createIndex(set, loc, 0)});
            scf::YieldOp::create(set, loc);
          });
        }
      }
    });
    if (flagged) {
      // One event after the kernel for all the flags of the run.
      SmallVector<Flag> all;
      SmallVector<Value> starts, results;
      for (auto [loop, used] : llvm::zip(loops, loopFlags)) {
        auto tuple = cast<md_exec::TupleForOp>(loop.op);
        for (auto [index, start] : llvm::enumerate(tuple.getReduce())) {
          all.push_back(used[index]);
          starts.push_back(start);
          results.push_back(tuple->getResult(index));
        }
      }
      replaceWithFlags(builder, loc, all, starts, results);
      return success();
    }
    // The global sums of each loop, over its own particles.
    for (auto [loop, own] : llvm::zip(loops, sizes)) {
      auto tuple = cast<md_exec::TupleForOp>(loop.op);
      if (failed(finishSums(tuple, builder, tuple.getReduce(),
                            tuple.getScratch(), own)))
        return failure();
    }
    return success();
  }

  launchRows(builder, loc, size, [&](OpBuilder &body, Value particle,
                                     const RowLanes &sharing) {
    // What the loops add to each destination, in their order, stored once
    // at the end: loops of a run may add to one buffer, as the terms of a
    // potential add to the forces (md-exec-accumulate-destinations). The
    // additions are those that the loops would make one after the other.
    struct Destination {
      bool loads = false;
      SmallVector<Value, 4> additions;
    };
    llvm::MapVector<Value, Destination> destinations;
    Value place = particle;
    if (order)
      particle = emitPlacedParticle(body, loc, order, place);
    for (Loop &loop : loops) {
      IRMapping local;
      SmallVector<Value> contributions, totals;
      ValueRange scratch, outs;
      auto overwrites = [&](unsigned i) {
        if (auto pair = dyn_cast<md_exec::PairForOp>(loop.op))
          return pair.overwrites(i);
        return cast<md_exec::TupleForOp>(loop.op).overwrites(i);
      };
      if (auto pair = dyn_cast<md_exec::PairForOp>(loop.op)) {
        contributions = emitPairKernel(
            body, pair, loop.structure.counts, loop.entries,
            loop.box, loop.inverse, place, local, &sharing, &totals,
            &layouts[loop.op]);
        scratch = pair.getScratch();
        outs = pair.getOuts();
      } else {
        auto tuple = cast<md_exec::TupleForOp>(loop.op);
        contributions = emitTupleKernel(body, tuple, tuple.getIncidence(),
                                        loop.box, loop.inverse, particle,
                                        local, &sharing, &totals);
        scratch = tuple.getScratch();
        outs = tuple.getOuts();
      }
      for (auto [i, out] : llvm::enumerate(outs)) {
        Destination &destination = destinations[out];
        if (overwrites(i)) {
          destination.loads = false;
          destination.additions.clear();
        } else if (destination.additions.empty()) {
          destination.loads = true;
        }
        destination.additions.push_back(totals[i]);
      }
      storeContributions(body, loc, contributions, scratch, particle,
                         sharing);
    }
    if (destinations.empty())
      return;
    Value leader = arith::CmpIOp::create(body, loc, arith::CmpIPredicate::eq,
                                         sharing.lane,
                                         createIndex(body, loc, 0));
    Value writes = arith::AndIOp::create(body, loc, leader, sharing.valid);
    scf::IfOp::create(body, loc, writes, [&](OpBuilder &then, Location) {
      for (auto &[buffer, destination] : destinations) {
        Value total;
        ArrayRef<Value> additions = destination.additions;
        if (destination.loads) {
          total = loadElement(then, loc, buffer, particle);
        } else {
          total = additions.front();
          additions = additions.drop_front();
        }
        for (Value addition : additions)
          total = arith::AddFOp::create(then, loc, total, addition);
        storeElement(then, loc, total, buffer, particle);
      }
      scf::YieldOp::create(then, loc);
    });
  }, order);

  // One reduction for the global sums of all the loops.
  SmallVector<Value> contributions, partials;
  for (Loop &loop : loops) {
    ValueRange scratch = isa<md_exec::PairForOp>(loop.op)
                             ? cast<md_exec::PairForOp>(loop.op).getScratch()
                             : cast<md_exec::TupleForOp>(loop.op).getScratch();
    for (unsigned i = 0, e = loop.op->getNumResults(); i != e; ++i) {
      contributions.push_back(scratch[2 * i]);
      partials.push_back(scratch[2 * i + 1]);
    }
  }
  SmallVector<Value> sums = emitReductions(builder, loc, contributions,
                                           partials, size,
                                           kernels::Combiner::Add);
  unsigned next = 0;
  for (Loop &loop : loops) {
    ValueRange reduce = isa<md_exec::PairForOp>(loop.op)
                            ? cast<md_exec::PairForOp>(loop.op).getReduce()
                            : cast<md_exec::TupleForOp>(loop.op).getReduce();
    for (unsigned i = 0, e = loop.op->getNumResults(); i != e; ++i) {
      Value total =
          arith::AddFOp::create(builder, loc, reduce[i], sums[next++]);
      loop.op->getResult(i).replaceAllUsesWith(total);
    }
  }
  return success();
}

LogicalResult Lowering::lowerParticleFor(md_exec::ParticleForOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);

  // A value in `reduce` is a sum, which takes two buffers, or tells whether
  // the kernel yields true for any particle, which takes a flag.
  SmallVector<int> places;
  unsigned numSums = 0, numFlags = 0;
  for (Value value : op.getReduce())
    places.push_back(value.getType().isInteger(1) ? -int(++numFlags)
                                                  : int(numSums++));
  if (failed(checkScratch(op, numSums, op.getScratch().size())))
    return failure();
  SmallVector<Flag, 2> used;
  for (unsigned i = 0; i != numFlags; ++i)
    // A flag of its own for each loop: the runtime reads a flag after the
    // kernels issued before the read, not at its place in the stream, so a
    // later loop that shared it could set it before the read (D118).
    used.push_back(getFlag(flags.size(), loc));

  Value size = createSize(builder, loc, op.getIns().empty()
                                            ? op.getOuts().front()
                                            : op.getIns().front());
  launchOver(builder, loc, size, [&](OpBuilder &body, Value particle) {
    IRMapping local;
    SmallVector<Value> contributions =
        emitParticleKernel(body, op, particle, local);
    for (auto [index, value] : llvm::enumerate(contributions)) {
      int place = places[index];
      if (place >= 0) {
        storeElement(body, loc, value, op.getScratch()[2 * place], particle);
        continue;
      }
      // Every thread that writes the flag writes the same value, so the
      // threads need not take turns.
      Value device = used[-place - 1].device;
      scf::IfOp::create(body, loc, value, [&](OpBuilder &then, Location) {
        Value set = arith::ConstantOp::create(then, loc, then.getI32Type(),
                                              then.getI32IntegerAttr(1));
        memref::StoreOp::create(then, loc, set, device,
                                ValueRange{createIndex(then, loc, 0)});
        scf::YieldOp::create(then, loc);
      });
    }
  });

  SmallVector<Value> contributions, partials;
  for (unsigned i = 0; i != numSums; ++i) {
    contributions.push_back(op.getScratch()[2 * i]);
    partials.push_back(op.getScratch()[2 * i + 1]);
  }
  SmallVector<Value> sums = emitReductions(builder, loc, contributions,
                                           partials, size,
                                           kernels::Combiner::Add);

  for (auto [index, start] : llvm::enumerate(op.getReduce())) {
    int place = places[index];
    if (place < 0) {
      replaceWithFlag(builder, loc, used[-place - 1], start,
                      op.getResult(index));
      continue;
    }
    Value total = arith::AddFOp::create(builder, loc, start, sums[place]);
    op.getResult(index).replaceAllUsesWith(total);
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Neural stages in tiles (D293)
//===----------------------------------------------------------------------===//

namespace {
/// One application of a batched stage in a kernel and the buffers of the
/// rows of a tile that its body takes and gives.
struct StageCall {
  md::ApplyStageOp apply;
  func::FuncOp body;
  /// 0 if its operands depend on no other application, else one more than
  /// the highest level of those they depend on.
  unsigned level = 0;
  SmallVector<Value> inputs, outputs;
};

/// The tiles of a loop: the applications of its kernel and their rows.
struct Tiling {
  int64_t rows = 0;
  unsigned levels = 0;
  SmallVector<StageCall> calls;
  llvm::DenseMap<Operation *, unsigned> callOf;
};
} // namespace

/// The value `value` of a kernel converted for a buffer of rows of the
/// element type `element`, or back.
static Value convertRow(OpBuilder &builder, Location loc, Value value,
                        Type element) {
  Type type = value.getType();
  Type from = getElementTypeOrSelf(type);
  if (from == element || !isa<FloatType>(from))
    return value;
  Type to = element;
  if (auto vector = dyn_cast<VectorType>(type))
    to = VectorType::get(vector.getShape(), element);
  if (element.getIntOrFloatBitWidth() < from.getIntOrFloatBitWidth())
    return arith::TruncFOp::create(builder, loc, to, value);
  return arith::ExtFOp::create(builder, loc, to, value);
}

/// Finds the applications of batched stages in the kernel of `loop`, their
/// levels, and their bodies, and allocates the rows of a tile for each.
static LogicalResult planTiles(Operation *loop, OpBuilder &builder,
                               Tiling &tiling) {
  Block &kernel = loop->getRegion(0).front();
  ModuleOp module = loop->getParentOfType<ModuleOp>();
  // The level of each value: -1 if it depends on no application.
  llvm::DenseMap<Value, int> depth;
  auto depthOf = [&](Value value) { return depth.lookup(value) - 1; };
  for (Operation &op : kernel.without_terminator()) {
    int deepest = -1;
    op.walk([&](Operation *inner) {
      for (Value operand : inner->getOperands())
        deepest = std::max(deepest, depthOf(operand));
    });
    auto apply = dyn_cast<md::ApplyStageOp>(&op);
    if (!apply) {
      for (Value result : op.getResults())
        depth[result] = deepest + 1;
      continue;
    }
    auto stage = SymbolTable::lookupNearestSymbolFrom<md::StageOp>(
        apply, apply.getStageAttr());
    if (!stage || !stage.getRows())
      return apply.emitOpError()
             << "applies a stage whose body is not batched, in a loop of "
                "batched stages; run 'md-inline' first";
    FlatSymbolRefAttr name =
        apply.getVjp() ? stage.getVjpAttr() : stage.getForwardAttr();
    auto body = module.lookupSymbol<func::FuncOp>(name.getAttr());
    if (!body || !md::hasStageBody(body.getOperation()))
      return apply.emitOpError()
             << "applies the body '" << name.getValue()
             << "', which is not lowered; run 'md-exec-lower-stage-bodies' "
                "first";
    FunctionType type = body.getFunctionType();
    if (type.getNumInputs() != apply.getNumOperands() + apply.getNumResults() ||
        type.getNumResults() != 0)
      return apply.emitOpError()
             << "expected the lowered body '" << name.getValue()
             << "' to take the operands and then a buffer for each result";
    if (tiling.rows && tiling.rows != stage.getRows())
      return apply.emitOpError()
             << "applies a stage of " << stage.getRows()
             << " rows in a kernel whose other stages take " << tiling.rows;
    tiling.rows = stage.getRows();
    StageCall call;
    call.apply = apply;
    call.body = body;
    call.level = deepest + 1;
    tiling.levels = std::max(tiling.levels, call.level + 1);
    for (Type input : type.getInputs()) {
      auto buffer = cast<MemRefType>(input);
      Value rows = createDeviceBuffer(
          builder, loop->getLoc(),
          getDeviceType(buffer.getShape(), buffer.getElementType()),
          ValueRange());
      if (call.inputs.size() < apply.getNumOperands())
        call.inputs.push_back(rows);
      else
        call.outputs.push_back(rows);
    }
    for (Value result : apply.getResults())
      depth[result] = call.level + 1;
    tiling.callOf[apply] = tiling.calls.size();
    tiling.calls.push_back(call);
  }
  return success();
}

namespace {
/// Where the kernel's argument of a field finds its value: a buffer and the
/// particle.
struct ArgumentSource {
  Value buffer, particle;
};

/// Emits what the kernel of a loop of batched stages does for one row of a
/// tile. A value is emitted only where something needs it: an application
/// of a lower level takes its results from its rows, and the fields of the
/// kernel's arguments are loaded where they are read. A vector of more than
/// `kWide` components (features) is not built as one value: a copy into a
/// row goes component by component, and the components of a wide value
/// that the kernel yields are computed one at a time, through the
/// elementwise ops that make it; LLVM takes vectors of hundreds of
/// components to the device slowly and spills them.
class StagedEmitter {
public:
  static constexpr int64_t kWide = 16;

  StagedEmitter(OpBuilder &builder, Location loc, Block &kernel,
                Tiling &tiling, Value row,
                llvm::DenseMap<Value, ArgumentSource> sources,
                IRMapping mapping)
      : builder(builder), loc(loc), kernel(kernel), tiling(tiling), row(row),
        sources(std::move(sources)), mapping(std::move(mapping)) {}

  static bool isWide(Type type) {
    auto vector = dyn_cast<VectorType>(type);
    return vector && vector.getNumElements() > kWide;
  }

  /// Stores the operands of the applications of the level `level` to their
  /// rows.
  void emitPack(unsigned level) {
    for (StageCall &call : tiling.calls) {
      if (call.level != level)
        continue;
      for (auto [operand, buffer] :
           llvm::zip(call.apply.getOperands(), call.inputs)) {
        Type element = cast<MemRefType>(buffer.getType()).getElementType();
        if (!isWide(operand.getType())) {
          storeElement(builder, loc,
                       convertRow(builder, loc, get(operand), element), buffer,
                       row);
          continue;
        }
        forComponents(operand.getType(), [&](OpBuilder &b, Value c) {
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(b.getInsertionBlock(),
                                    b.getInsertionPoint());
          Value value = component(operand, c);
          memref::StoreOp::create(builder, loc,
                                  convertRow(builder, loc, value, element),
                                  buffer, ValueRange{row, c});
        });
      }
    }
  }

  /// The value that the kernel yields at `index`, which must not be wide.
  Value yielded(unsigned index) {
    return get(kernel.getTerminator()->getOperand(index));
  }

  /// The component `c` of the value that the kernel yields at `index`.
  Value yieldedComponent(unsigned index, Value c) {
    return component(kernel.getTerminator()->getOperand(index), c);
  }

  /// Runs `body` for each component of the vector type `type`, in a loop.
  void forComponents(Type type, function_ref<void(OpBuilder &, Value)> body) {
    int64_t n = cast<VectorType>(type).getNumElements();
    auto loop = scf::ForOp::create(builder, loc, createIndex(builder, loc, 0),
                                   createIndex(builder, loc, n),
                                   createIndex(builder, loc, 1));
    OpBuilder inner(loop.getBody()->getTerminator());
    // What the loop's body emits stays in it.
    IRMapping saved = mapping;
    body(inner, loop.getInductionVar());
    mapping = saved;
  }

  /// The value `value` of the kernel, emitted with what it needs.
  Value get(Value value) {
    if (Value known = mapping.lookupOrNull(value))
      return known;
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      if (argument.getOwner() != &kernel)
        return value;
      auto found = sources.find(value);
      assert(found != sources.end() && "an argument without its source");
      Value loaded = loadElement(builder, loc, found->second.buffer,
                                 found->second.particle);
      mapping.map(value, loaded);
      return loaded;
    }
    Operation *op = value.getDefiningOp();
    // Defined outside the kernel: the launch brings it in.
    if (!op || !kernel.getParentOp()->isProperAncestor(op))
      return value;
    if (auto apply = dyn_cast<md::ApplyStageOp>(op)) {
      StageCall &call = tiling.calls[tiling.callOf.lookup(apply)];
      for (auto [result, buffer] : llvm::zip(apply.getResults(), call.outputs))
        mapping.map(result,
                    convertRow(builder, loc, loadElement(builder, loc, buffer, row),
                               getElementTypeOrSelf(result)));
      return mapping.lookup(value);
    }
    // The values that the op reads, in it and in its regions, first.
    op->walk([&](Operation *inner) {
      for (Value operand : inner->getOperands())
        if (!op->isAncestor(operand.getParentRegion()->getParentOp()))
          get(operand);
    });
    builder.clone(*op, mapping);
    return mapping.lookup(value);
  }

  /// The component `c` of the wide value `value`, a number.
  Value component(Value value, Value c) {
    Type real = getElementTypeOrSelf(value.getType());
    if (auto argument = dyn_cast<BlockArgument>(value)) {
      auto found = sources.find(value);
      if (argument.getOwner() == &kernel && found != sources.end())
        return memref::LoadOp::create(
            builder, loc, found->second.buffer,
            ValueRange{found->second.particle, c});
    } else if (Operation *op = value.getDefiningOp()) {
      if (auto apply = dyn_cast<md::ApplyStageOp>(op)) {
        StageCall &call = tiling.calls[tiling.callOf.lookup(apply)];
        unsigned index = cast<OpResult>(value).getResultNumber();
        Value loaded = memref::LoadOp::create(builder, loc,
                                              call.outputs[index],
                                              ValueRange{row, c});
        return convertRow(builder, loc, loaded, real);
      }
      if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::DivFOp,
              arith::MaximumFOp, arith::MinimumFOp>(op)) {
        Value lhs = component(op->getOperand(0), c);
        Value rhs = component(op->getOperand(1), c);
        OperationState state(loc, op->getName(), ValueRange{lhs, rhs},
                             TypeRange{real}, op->getAttrs());
        return builder.create(state)->getResult(0);
      }
      if (isa<arith::NegFOp>(op)) {
        Value operand = component(op->getOperand(0), c);
        OperationState state(loc, op->getName(), ValueRange{operand},
                             TypeRange{real}, op->getAttrs());
        return builder.create(state)->getResult(0);
      }
      if (isa<arith::ExtFOp, arith::TruncFOp>(op))
        return convertRow(builder, loc, component(op->getOperand(0), c), real);
      if (auto broadcast = dyn_cast<vector::BroadcastOp>(op))
        if (!isa<VectorType>(broadcast.getSource().getType()))
          return get(broadcast.getSource());
      DenseElementsAttr constant;
      if (matchPattern(value, m_Constant(&constant)) && constant.isSplat())
        return arith::ConstantOp::create(
            builder, loc, real, constant.getSplatValue<TypedAttr>());
    }
    // Anything else: the whole value, and its component.
    return vector::ExtractOp::create(builder, loc, get(value),
                                     ArrayRef<OpFoldResult>{c});
  }

private:
  OpBuilder &builder;
  Location loc;
  Block &kernel;
  Tiling &tiling;
  Value row;
  llvm::DenseMap<Value, ArgumentSource> sources;
  IRMapping mapping;
};
} // namespace

/// Calls the bodies of the level `level` on the rows of the tile.
static void callBodies(OpBuilder &builder, Location loc, Tiling &tiling,
                       unsigned level) {
  for (StageCall &call : tiling.calls) {
    if (call.level != level)
      continue;
    SmallVector<Value> arguments;
    for (auto [buffer, type] :
         llvm::zip(llvm::concat<Value>(call.inputs, call.outputs),
                   call.body.getFunctionType().getInputs())) {
      auto device = cast<MemRefType>(buffer.getType());
      Value generic = memref::MemorySpaceCastOp::create(
          builder, loc,
          MemRefType::get(device.getShape(), device.getElementType()), buffer);
      arguments.push_back(memref::CastOp::create(builder, loc, type, generic));
    }
    func::CallOp::create(builder, loc, call.body, arguments);
  }
}

static void releaseTiles(OpBuilder &builder, Location loc, Tiling &tiling) {
  // Back to the runtime's pool (mgpuMemFree), which takes a pointer of the
  // generic space.
  for (StageCall &call : tiling.calls)
    for (Value buffer : llvm::concat<Value>(call.inputs, call.outputs)) {
      auto device = cast<MemRefType>(buffer.getType());
      gpu::DeallocOp::create(
          builder, loc, TypeRange(), ValueRange(),
          memref::MemorySpaceCastOp::create(
              builder, loc,
              MemRefType::get(device.getShape(), device.getElementType()),
              buffer));
    }
}

LogicalResult Lowering::lowerStagedParticleFor(md_exec::ParticleForOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);
  for (Value value : op.getReduce())
    if (value.getType().isInteger(1))
      return op.emitOpError() << "applies batched stages and tells whether "
                                 "the kernel yields true, which a loop in "
                                 "tiles does not do";
  unsigned numSums = op.getReduce().size();
  if (failed(checkScratch(op, numSums, op.getScratch().size())))
    return failure();
  Tiling tiling;
  if (failed(planTiles(op, builder, tiling)))
    return failure();
  Block &kernel = op.getKernel().front();
  Value size = createSize(builder, loc, op.getIns().empty()
                                            ? op.getOuts().front()
                                            : op.getIns().front());
  Value rows = createIndex(builder, loc, tiling.rows);
  Value zero = createIndex(builder, loc, 0);
  Value one = createIndex(builder, loc, 1);
  auto sourcesAt = [&](Value particle) {
    llvm::DenseMap<Value, ArgumentSource> sources;
    for (auto [argument, field] :
         llvm::zip(kernel.getArguments(), op.getIns()))
      sources[argument] = {field, particle};
    return sources;
  };
  // The loop over the tiles is in place before the kernels go into it.
  auto tiles = scf::ForOp::create(builder, loc, zero, size, rows);
  {
    OpBuilder tile(tiles.getBody()->getTerminator());
    Value start = tiles.getInductionVar();
    Value last = arith::SubIOp::create(tile, loc, size, one);
    for (unsigned level = 0; level != tiling.levels; ++level) {
      launchOver(tile, loc, rows, [&](OpBuilder &body, Value row) {
        // The rows beyond the particles repeat the last one; their
        // results are not read.
        Value particle = arith::MinUIOp::create(
            body, loc, arith::AddIOp::create(body, loc, start, row), last);
        StagedEmitter emitter(body, loc, kernel, tiling, row,
                              sourcesAt(particle), IRMapping());
        emitter.emitPack(level);
      });
      callBodies(tile, loc, tiling, level);
    }
    Value count = arith::MinUIOp::create(
        tile, loc, rows, arith::SubIOp::create(tile, loc, size, start));
    launchOver(tile, loc, count, [&](OpBuilder &body, Value row) {
      Value particle = arith::AddIOp::create(body, loc, start, row);
      StagedEmitter emitter(body, loc, kernel, tiling, row, sourcesAt(particle),
                            IRMapping());
      unsigned numOuts = op.getOuts().size();
      for (unsigned k = 0; k != numOuts; ++k) {
        Value field = op.getOuts()[k];
        Type type = kernel.getTerminator()->getOperand(k).getType();
        if (!StagedEmitter::isWide(type)) {
          storeElement(body, loc, emitter.yielded(k), field, particle);
          continue;
        }
        emitter.forComponents(type, [&](OpBuilder &inner, Value c) {
          OpBuilder::InsertionGuard guard(body);
          body.setInsertionPoint(inner.getInsertionBlock(),
                                 inner.getInsertionPoint());
          memref::StoreOp::create(body, loc, emitter.yieldedComponent(k, c),
                                  field, ValueRange{particle, c});
        });
      }
      for (unsigned i = 0; i != numSums; ++i)
        storeElement(body, loc, emitter.yielded(numOuts + i),
                     op.getScratch()[2 * i], particle);
    });
  }
  releaseTiles(builder, loc, tiling);

  if (numSums) {
    SmallVector<Value> contributions, partials;
    for (unsigned i = 0; i != numSums; ++i) {
      contributions.push_back(op.getScratch()[2 * i]);
      partials.push_back(op.getScratch()[2 * i + 1]);
    }
    SmallVector<Value> sums = emitReductions(builder, loc, contributions,
                                             partials, size,
                                             kernels::Combiner::Add);
    for (auto [index, start] : llvm::enumerate(op.getReduce()))
      op.getResult(index).replaceAllUsesWith(
          arith::AddFOp::create(builder, loc, start, sums[index]));
  }
  return success();
}

LogicalResult Lowering::lowerStagedPairFor(md_exec::PairForOp op) {
  Location loc = op.getLoc();
  if (op.getTraversal() != md_exec::Traversal::Directed ||
      op.getConflict() != md_exec::Conflict::OwnerOnly || op.getCenters() ||
      op.getImages() != md_exec::Images::Minimum || !op.getReduce().empty())
    return op.emitOpError()
           << "applies batched stages: a loop in tiles takes the directed "
              "pairs of every particle, gathers, and has no global sums";
  Neighbors structure;
  if (failed(getNeighbors(op, op.getNeighbors(), structure)))
    return failure();
  if (!structure.edges)
    return op.emitOpError() << "applies batched stages over a structure that "
                               "is not a matrix keeping the slots of the "
                               "pairs of images; choose the matrix";
  OpBuilder builder(op);
  Tiling tiling;
  if (failed(planTiles(op, builder, tiling)))
    return failure();
  Block &kernel = op.getKernel().front();
  Value positions = op.getPositions();
  Value box = op.getCellMutable().get();
  double cutoff = op.getCutoff().convertToDouble();

  // The slots of the pairs of images at these positions: those within the
  // cutoff first in the slots of each particle, counted (D277). Every image
  // of a neighbor is a pair; within a cell wider than twice the cutoff
  // there is one, the minimum image of the loop.
  emitEdgesWithin(builder, loc, structure, positions, box, cutoff);
  Value slots = getEdgesBuffer(builder, loc, structure.edgesHandle, 1);
  Value offsets = structure.edgeOffsets, counts = structure.edgeCounts;
  Value numSlots = memref::DimOp::create(builder, loc, slots,
                                         createIndex(builder, loc, 0));
  Value size = structure.size;
  Value rows = createIndex(builder, loc, tiling.rows);
  Value zero = createIndex(builder, loc, 0);
  Value one = createIndex(builder, loc, 1);

  // The destinations that the loop overwrites start from zero.
  for (unsigned index = 0, e = op.getOuts().size(); index != e; ++index) {
    if (!op.overwrites(index))
      continue;
    Value out = op.getOuts()[index];
    launchOver(builder, loc, size, [&](OpBuilder &body, Value particle) {
      Type type = md_exec::getKernelValueType(out.getType());
      storeElement(body, loc, createZero(body, loc, type), out, particle);
    });
  }

  // The kernel's arguments for the slot `slot`: r², d = x_i − x_j − s H,
  // and the fields at both ends.
  auto emitterAt = [&](OpBuilder &body, Value slot,
                       Value row) -> std::unique_ptr<StagedEmitter> {
    auto column = [&](int64_t c) {
      return memref::LoadOp::create(body, loc, slots,
                                    ValueRange{slot, createIndex(body, loc, c)})
          .getResult();
    };
    Type indexType = body.getIndexType();
    Value i = arith::IndexCastOp::create(body, loc, indexType, column(0));
    Value j = arith::IndexCastOp::create(body, loc, indexType, column(1));
    SmallVector<Value, 3> cells;
    for (int64_t c = 2; c != 5; ++c)
      cells.push_back(
          arith::SIToFPOp::create(body, loc, body.getF64Type(), column(c)));
    Value shift = emitLatticeShift(
        body, loc,
        vector::FromElementsOp::create(
            body, loc, VectorType::get({3}, body.getF64Type()), cells),
        box);
    Value xi = loadElement(body, loc, positions, i);
    Value xj = loadElement(body, loc, positions, j);
    Type real = getElementTypeOrSelf(xi.getType());
    Value d = arith::SubFOp::create(
        body, loc, arith::SubFOp::create(body, loc, xi, xj),
        convertReal(body, loc, shift, real));
    Value r2 = vector::ReductionOp::create(
        body, loc, vector::CombiningKind::ADD,
        arith::MulFOp::create(body, loc, d, d));
    IRMapping mapping;
    mapping.map(kernel.getArgument(0), r2);
    mapping.map(kernel.getArgument(1), d);
    // The fields at both ends are loaded where the kernel reads them.
    llvm::DenseMap<Value, ArgumentSource> sources;
    for (auto [index, field] : llvm::enumerate(op.getIns())) {
      sources[kernel.getArgument(2 + 2 * index)] = {field, i};
      sources[kernel.getArgument(3 + 2 * index)] = {field, j};
    }
    return std::make_unique<StagedEmitter>(body, loc, kernel, tiling, row,
                                           std::move(sources),
                                           std::move(mapping));
  };

  // The loop over the tiles is in place before the kernels go into it.
  auto tiles = scf::ForOp::create(builder, loc, zero, numSlots, rows);
  {
    OpBuilder tile(tiles.getBody()->getTerminator());
    Value start = tiles.getInductionVar();
    Value last = arith::SubIOp::create(tile, loc, numSlots, one);
    for (unsigned level = 0; level != tiling.levels; ++level) {
      launchOver(tile, loc, rows, [&](OpBuilder &body, Value row) {
        // The rows beyond the slots repeat the last one, and the slots
        // beyond the cutoff are evaluated too; their results are not read.
        Value slot = arith::MinUIOp::create(
            body, loc, arith::AddIOp::create(body, loc, start, row), last);
        emitterAt(body, slot, row)->emitPack(level);
      });
      callBodies(tile, loc, tiling, level);
    }
    // Each center adds up its rows of the tile that are within the cutoff,
    // in the order of its slots: a gather, with no atomics. The slots are
    // ordered by center, so the centers that meet the tile are those of its
    // rows: the row of a center's first slot in the tile leads, and the
    // others do nothing (D300). A wide destination (features)
    // is added up by a thread for each row and component, the threads of a
    // row next to each other, so that a center's components are read
    // together; the narrow ones by a thread for each row.
    Value end = arith::AddIOp::create(tile, loc, start, rows);
    Value count = arith::MinUIOp::create(
        tile, loc, rows, arith::SubIOp::create(tile, loc, numSlots, start));
    SmallVector<unsigned> narrow, wide;
    for (unsigned k = 0, e = op.getOuts().size(); k != e; ++k)
      (StagedEmitter::isWide(kernel.getTerminator()->getOperand(k).getType())
           ? wide
           : narrow)
          .push_back(k);
    Type indexType = tile.getIndexType();
    // For the row `row` of the tile, whether it leads its center's rows and,
    // if it does, the body of the sum over the center's slots in the tile
    // within the cutoff, from its own.
    auto ifLeads = [&](OpBuilder &body, Value row,
                       function_ref<void(OpBuilder &, Value, Value, Value)>
                           sum) {
      Value slot = arith::AddIOp::create(body, loc, start, row);
      auto centerAt = [&](OpBuilder &b, Value at) {
        return memref::LoadOp::create(
                   b, loc, slots, ValueRange{at, createIndex(b, loc, 0)})
            .getResult();
      };
      Value center32 = centerAt(body, slot);
      Value first = arith::CmpIOp::create(body, loc, arith::CmpIPredicate::eq,
                                          row, createIndex(body, loc, 0));
      // The slot before, or the slot itself for the first row.
      Value previous = arith::SelectOp::create(
          body, loc, first, slot,
          arith::SubIOp::create(body, loc, slot, createIndex(body, loc, 1)));
      Value leads = arith::OrIOp::create(
          body, loc, first,
          arith::CmpIOp::create(body, loc, arith::CmpIPredicate::ne,
                                centerAt(body, previous), center32));
      scf::IfOp::create(
          body, loc, leads, [&](OpBuilder &then, Location) {
            Value center =
                arith::IndexCastOp::create(then, loc, indexType, center32);
            Value begin = arith::IndexCastOp::create(
                then, loc, indexType,
                memref::LoadOp::create(then, loc, offsets, ValueRange{center}));
            Value within = arith::IndexCastOp::create(
                then, loc, indexType,
                memref::LoadOp::create(then, loc, counts, ValueRange{center}));
            Value to = arith::MaxUIOp::create(
                then, loc, slot,
                arith::MinUIOp::create(
                    then, loc, arith::AddIOp::create(then, loc, begin, within),
                    end));
            sum(then, center, slot, to);
            scf::YieldOp::create(then, loc);
          });
    };
    if (!narrow.empty())
      launchOver(tile, loc, count, [&](OpBuilder &body, Value row) {
        ifLeads(body, row, [&](OpBuilder &b, Value center, Value from,
                               Value to) {
          SmallVector<Value> inits;
          for (unsigned k : narrow)
            inits.push_back(createZero(
                b, loc, md_exec::getKernelValueType(op.getOuts()[k].getType())));
          auto sum = scf::ForOp::create(
              b, loc, from, to, one, inits,
              [&](OpBuilder &inner, Location, Value slot, ValueRange totals) {
                Value row = arith::SubIOp::create(inner, loc, slot, start);
                auto emitter = emitterAt(inner, slot, row);
                SmallVector<Value> next;
                for (auto [total, k] : llvm::zip(totals, narrow))
                  next.push_back(arith::AddFOp::create(inner, loc, total,
                                                       emitter->yielded(k)));
                scf::YieldOp::create(inner, loc, next);
              });
          for (auto [total, k] : llvm::zip(sum.getResults(), narrow)) {
            Value out = op.getOuts()[k];
            Value old = loadElement(b, loc, out, center);
            storeElement(b, loc, arith::AddFOp::create(b, loc, old, total), out,
                         center);
          }
        });
      });
    for (unsigned k : wide) {
      Value out = op.getOuts()[k];
      int64_t n =
          cast<VectorType>(kernel.getTerminator()->getOperand(k).getType())
              .getNumElements();
      Value width = createIndex(tile, loc, n);
      Type element = cast<MemRefType>(out.getType()).getElementType();
      launchOver(
          tile, loc, arith::MulIOp::create(tile, loc, count, width),
          [&](OpBuilder &body, Value item) {
            Value row = arith::DivUIOp::create(body, loc, item, width);
            Value c = arith::RemUIOp::create(body, loc, item, width);
            ifLeads(body, row, [&](OpBuilder &b, Value center, Value from,
                                   Value to) {
              auto sum = scf::ForOp::create(
                  b, loc, from, to, one, ValueRange{createZero(b, loc, element)},
                  [&](OpBuilder &inner, Location, Value slot,
                      ValueRange totals) {
                    Value at = arith::SubIOp::create(inner, loc, slot, start);
                    auto emitter = emitterAt(inner, slot, at);
                    Value value = emitter->yieldedComponent(k, c);
                    scf::YieldOp::create(
                        inner, loc,
                        ValueRange{arith::AddFOp::create(inner, loc, totals[0],
                                                         value)});
                  });
              Value old =
                  memref::LoadOp::create(b, loc, out, ValueRange{center, c});
              memref::StoreOp::create(
                  b, loc, arith::AddFOp::create(b, loc, old, sum.getResult(0)),
                  out, ValueRange{center, c});
            });
          });
    }
  }
  releaseTiles(builder, loc, tiling);
  return success();
}

/// Launches `rowLanes` threads for each of `count` particles, in groups of
/// adjacent threads of one warp, and emits `body` for each with the
/// particle and how its group shares the row. Every thread of a launched
/// block runs the body, so that the warps stay whole for the shuffles;
/// those beyond the last particle take the particle 0, not valid.
void Lowering::launchRows(
    OpBuilder &builder, Location loc, Value count,
    function_ref<void(OpBuilder &, Value, const RowLanes &)> body,
    Value order, const RowExtras *extras) {
  Value lanes = createIndex(builder, loc, rowLanes);
  Value threads = arith::MulIOp::create(builder, loc, count, lanes);
  Value one = createIndex(builder, loc, 1);
  Value block = createIndex(builder, loc, blockSize);
  Value grid = createGroups(builder, loc, threads, blockSize);
  auto launch = gpu::LaunchOp::create(
      builder, loc, grid, one, one, block, one, one,
      /*dynamicSharedMemorySize=*/nullptr, /*asyncTokenType=*/nullptr,
      /*asyncDependencies=*/{},
      /*workgroupAttributions=*/extras ? TypeRange(extras->attributions)
                                       : TypeRange());
  OpBuilder kernel = OpBuilder::atBlockEnd(&launch.getBody().front());
  if (extras)
    extras->before(kernel, launch);
  Value base = arith::MulIOp::create(kernel, loc, launch.getBlockIds().x,
                                     createIndex(kernel, loc, blockSize));
  Value thread =
      arith::AddIOp::create(kernel, loc, base, launch.getThreadIds().x);
  Value item = arith::DivUIOp::create(kernel, loc, thread, lanes);
  RowLanes sharing;
  sharing.lane = arith::RemUIOp::create(kernel, loc, thread, lanes);
  sharing.lanes = rowLanes;
  sharing.valid = arith::CmpIOp::create(kernel, loc, arith::CmpIPredicate::ult,
                                        item, count);
  sharing.combine = [lanes = rowLanes](OpBuilder &builder, Location loc,
                                       Value value) {
    return kernels::emitWarpReduce(builder, loc, value,
                                   kernels::Combiner::Add, lanes);
  };
  Value particle = arith::SelectOp::create(kernel, loc, sharing.valid, item,
                                           createIndex(kernel, loc, 0));
  if (order) {
    // A place left empty by a build that found positions that are not
    // numbers or are beyond any cell holds no particle (D107): its group
    // does nothing, so that no access goes before the buffers of the
    // particles while the part that has failed runs to its end (#168).
    Value at = memref::LoadOp::create(kernel, loc, order, ValueRange{particle});
    Value placed = arith::CmpIOp::create(
        kernel, loc, arith::CmpIPredicate::sge, at,
        arith::ConstantOp::create(kernel, loc, at.getType(),
                                  kernel.getIntegerAttr(at.getType(), 0)));
    sharing.valid = arith::AndIOp::create(kernel, loc, sharing.valid, placed);
  }
  body(kernel, particle, sharing);
  if (extras)
    extras->after(kernel);
  gpu::TerminatorOp::create(kernel, loc);
  bringIn(launch);
}

/// Stores `contributions` to the global sums of the particle in `scratch`,
/// from the first thread of a group whose particle is valid.
static void storeContributions(OpBuilder &builder, Location loc,
                               ArrayRef<Value> contributions,
                               ValueRange scratch, Value particle,
                               const RowLanes &sharing) {
  if (contributions.empty())
    return;
  Value leader = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq,
                                       sharing.lane,
                                       createIndex(builder, loc, 0));
  Value writes = arith::AndIOp::create(builder, loc, leader, sharing.valid);
  scf::IfOp::create(builder, loc, writes, [&](OpBuilder &then, Location) {
    for (auto [index, value] : llvm::enumerate(contributions))
      storeElement(then, loc, value, scratch[2 * index], particle);
    scf::YieldOp::create(then, loc);
  });
}

LogicalResult Lowering::lowerPairFor(md_exec::PairForOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);
  if (failed(checkScratch(op, op.getReduce().size(), op.getScratch().size())))
    return failure();

  if (module->hasAttr("mdir.towers_grid")) {
    auto refresh =
        op.getNeighbors().getDefiningOp<md_exec::RefreshNeighborsOp>();
    func::CallOp::create(
        builder, loc,
        getOrDeclare(countBuildName, builder.getFunctionType({}, {})),
        ValueRange{});
    Neighbors tower;
    if (failed(getNeighbors(op, op.getNeighbors(), tower)))
      return failure();
    Value words;
    auto consumers = towerConsumers.find(op);
    auto result = lowerTowersPair(
        op, refresh ? refresh.getPositions() : Value(), bool(tower.excluded),
        numKernels++,
        [&](OpBuilder &at, Location l, Value count, auto body) {
          launchOver(at, l, count, body);
        },
        [&](OpBuilder &at, Location l, Value to, Value from) {
          createTransfer(at, l, to, from);
        },
        consumers != towerConsumers.end() ? &words : nullptr);
    if (succeeded(result) && consumers != towerConsumers.end()) {
      for (Operation *consumer : consumers->second)
        bondedTowerWords[consumer] = {
            words, consumer == consumers->second.back(), op.overwrites(0)};
    }
    return result;
  }

  Neighbors structure;
  if (failed(getNeighbors(op, op.getNeighbors(), structure)))
    return failure();
  bool unique = op.getTraversal() == md_exec::Traversal::Unique;
  if (unique != structure.groups)
    return op.emitOpError()
           << (unique ? "takes each pair once, which only a structure of "
                        "groups gives"
                      : "takes each pair in both orders, which a structure "
                        "of groups does not give");
  if (unique)
    return op.emitOpError()
           << "takes each pair once over groups, which "
              "'convert-md-exec-to-md-alg' turns into "
              "'md_alg.traverse_pairs' before this pass";
  // The rows of a domain (D290): the rows of the centers alone, and
  // with (directed, atomic) the values at the neighbors as well, which a
  // destination that the loop overwrote would lose.
  Value centers = op.getCenters();
  if ((centers || op.getConflict() == md_exec::Conflict::Atomic) &&
      op.getOverwrite() && llvm::is_contained(*op.getOverwrite(), true))
    return op.emitOpError()
           << "writes not every value of a destination once, which it "
              "cannot overwrite";
  // A destination whose stated algebra is `fixed_order` (D301).
  if (op.getConflict() == md_exec::Conflict::Atomic &&
      !destinationsAllowReorder(op))
    return op.emitOpError()
           << "adds at the neighbors with floating-point atomics, whose "
              "order depends on the threads; the deterministic mode (D84) "
              "takes the policy (directed, owner_only)";

  Value positions = op.getPositions();
  Value size = createSize(builder, loc, positions);

  // The cell has become the vector of its edge lengths.
  Type real = cast<MemRefType>(positions.getType()).getElementType();
  Value box = convertReal(builder, loc, op.getCellMutable().get(), real);
  Value inverse = createInverse(builder, loc, box);

  // The loop runs in the order of the cells of the last build (D86).
  PairLayout layout = gatherInOrder(builder, loc, structure, positions,
                                    op.getIns(), op);
  Value entries = getMatrixEntries(builder, loc, structure.handle);
  // The table of a block for the values at the neighbors and at the
  // centers of a loop that adds at both (`scatter(hash(S, P, L))`,
  // D291): the rows of a block are neighbors in the order of the
  // cells, and share most of their entries. Its precondition is checked
  // again with the chooser's function (Scatter.h).
  md_exec::ScatterAttr scatter = op.getScatterAttr();
  bool tabled = scatter && scatter.isHash() &&
                op.getConflict() == md_exec::Conflict::Atomic &&
                !op.getOuts().empty() &&
                isDeviceType(op.getOuts().front().getType());
  SmallVector<md_exec::scatter::Destination> destinations;
  SmallVector<Type> attributions;
  SmallVector<Value> outs(op.getOuts());
  if (tabled) {
    if (md_exec::scatter::Refusal refused = md_exec::scatter::checkHash(
            scatter.getSlots(), op.getOuts().getTypes(),
            md_exec::algebra::getDestinationAlgebras(op),
            launch.blockMemoryBytes, &destinations))
      return op.emitOpError()
             << "takes the strategy 'hash', whose precondition does not "
                "hold: "
             << *refused;
    attributions =
        kernels::getHashAttributions(context, scatter.getSlots(), destinations);
  }
  std::optional<kernels::BlockHashTable> table;
  auto openTable = [&](OpBuilder &kernel, gpu::LaunchOp launch) {
    table.emplace(kernel, loc, scatter.getSlots(), scatter.getProbes(),
                  launch.getWorkgroupAttributionBBArgs(), outs, destinations,
                  launch.getThreadIds().x,
                  createIndex(kernel, loc, blockSize));
    table->emitClear(kernel);
  };
  auto closeTable = [&](OpBuilder &kernel) { table->emitFlush(kernel); };
  auto addToTable = [&](OpBuilder &b, unsigned out, Value member,
                        Value value) {
    table->add(b, outs[out], member, value);
  };
  RowExtras extras{attributions, openTable, closeTable};
  launchRows(builder, loc, size, [&](OpBuilder &body, Value central,
                                     const RowLanes &sharing) {
    IRMapping local;
    // The places run in the order of the cells, which mixes the centers
    // with the other rows: a place whose particle is not a center does
    // nothing, as a place past the last does.
    RowLanes lanes = sharing;
    if (centers) {
      Value particle = arith::IndexCastOp::create(
          body, loc, body.getIndexType(),
          memref::LoadOp::create(body, loc, structure.order,
                                 ValueRange{central}));
      Value isCenter = arith::CmpIOp::create(
          body, loc, arith::CmpIPredicate::ult, particle, centers);
      lanes.valid = arith::AndIOp::create(body, loc, sharing.valid, isCenter);
      if (Value selected = op.getCenterSet()) {
        auto member = scf::IfOp::create(
            body, loc, TypeRange{body.getI1Type()}, lanes.valid,
            /*withElseRegion=*/true);
        {
          OpBuilder then = OpBuilder::atBlockEnd(member.thenBlock());
          Value bit = memref::LoadOp::create(then, loc, selected,
                                            ValueRange{particle});
          Value active = arith::CmpIOp::create(
              then, loc, arith::CmpIPredicate::ne, bit,
              arith::ConstantIntOp::create(then, loc, 0, 32));
          scf::YieldOp::create(then, loc, active);
        }
        {
          OpBuilder otherwise = OpBuilder::atBlockEnd(member.elseBlock());
          Value no = arith::ConstantIntOp::create(otherwise, loc, 0, 1);
          scf::YieldOp::create(otherwise, loc, ValueRange{no});
        }
        lanes.valid = member.getResult(0);
      }
    }
    // Every lane must reach the row reduction: its shuffle names the full
    // warp even when one of the warp's two rows is outside the center set.
    // An invalid row has an empty pair loop and contributes zero.
    SmallVector<Value> contributions = emitPairKernel(
        body, op, structure.counts, entries, box, inverse, central,
        local, &lanes, /*outTotals=*/nullptr, &layout,
        tabled ? AddToMember(addToTable) : AddToMember());
    // A place that is not a center contributes zeros to the sums, which
    // its slot of the scratch must hold.
    storeContributions(body, loc, contributions, op.getScratch(), central,
                       sharing);
  }, structure.order, tabled ? &extras : nullptr);
  return finishSums(op, builder, op.getReduce(), op.getScratch(), size);
}

//===----------------------------------------------------------------------===//
// Loops over pairs over groups (md_alg.traverse_pairs, D415)
//===----------------------------------------------------------------------===//

void Lowering::findSharedFrames(func::FuncOp function,
                                md_exec::BufferAliases &aliases) {
  MLIRContext *context = function.getContext();
  SmallVector<md_alg::TraversePairsOp> shares;
  function.walk([&](md_alg::TraversePairsOp pair) {
    pair.setFrames(false);
    pair.removePruneGroupsAttr();
    pair.removePruneReachAttr();
    if (pair.isBufferForm())
      return;
    auto refresh =
        pair.getNeighbors().getDefiningOp<md_exec::RefreshNeighborsOp>();
    if (!refresh || !refresh.getPruneSkin() ||
        refresh->getBlock() != pair->getBlock() ||
        refresh.getPositions() != pair.getPositions() ||
        refresh.getCellMutable().get() != pair.getCell())
      return;
    Value positions = pair.getPositions();
    for (Operation *crossed = refresh->getNextNode(); crossed != pair;
         crossed = crossed->getNextNode()) {
      // An op whose effects are not all declared, or that may write or
      // free the positions, ends the sharing.
      std::optional<SmallVector<MemoryEffects::EffectInstance>> effects =
          getEffectsRecursively(crossed);
      if (!effects)
        return;
      for (const MemoryEffects::EffectInstance &effect : *effects) {
        if (!isa<MemoryEffects::Write, MemoryEffects::Free>(
                effect.getEffect()))
          continue;
        Value value = effect.getValue();
        if (!value || aliases.mayAlias(value, positions))
          return;
      }
    }
    shares.push_back(pair);
  });
  for (md_alg::TraversePairsOp pair : shares)
    pair.setFrames(true);
  if (!fusePruning)
    return;
  // A loop that shares the frames prunes for its refresh if it is also the
  // first op that takes the refresh's result: nothing reads the inner
  // list before the loop writes it.
  for (md_alg::TraversePairsOp pair : shares) {
    auto refresh =
        pair.getNeighbors().getDefiningOp<md_exec::RefreshNeighborsOp>();
    if (!refresh.getStale())
      continue;
    Value result = refresh.getResult();
    bool first = true;
    for (Operation *crossed = refresh->getNextNode();
         first && crossed != pair.getOperation();
         crossed = crossed->getNextNode())
      crossed->walk([&](Operation *inner) {
        first &= !llvm::is_contained(inner->getOperands(), result);
      });
    if (!first)
      continue;
    pair.setPruneGroupsAttr(
        IntegerAttr::get(IntegerType::get(context, 64), fusePruningGroups));
    pair.setPruneReachAttr(FloatAttr::get(
        Float64Type::get(context), refresh.getCutoff().convertToDouble() +
                                       refresh.getPruneSkin()->convertToDouble()));
  }
}

namespace {
/// What the SIMT schedule of md_alg.traverse_pairs takes from this pass
/// (TraversePairs.h): the pass calls the schedule in place, in the order of
/// the program, so that the names of the kernels, the order of the host's
/// code, and the work after the ops are those of the loop before the op
/// existed (the maintainer's ruling on #887; #888 frees it).
class GroupsHost final : public kernels::TraverseHost {
public:
  GroupsHost(Lowering &lowering, md_alg::TraversePairsOp op,
             const Neighbors &structure)
      : lowering(lowering), op(op), structure(structure) {}

  int64_t getBlockSize() override { return lowering.blockSize; }
  int64_t getBlockMemoryBytes() override {
    return lowering.launch.blockMemoryBytes;
  }
  void bringIn(gpu::LaunchOp launch) override { lowering.bringIn(launch); }
  void launchOver(OpBuilder &builder, Location loc, Value count,
                  function_ref<void(OpBuilder &, Value)> body) override {
    lowering.launchOver(builder, loc, count, body);
  }
  Value createDeviceBuffer(OpBuilder &builder, Location loc, MemRefType type,
                           ValueRange sizes) override {
    return ::createDeviceBuffer(builder, loc, type, sizes);
  }
  Value getSizes() override { return structure.sizes; }
  bool isDual() override { return structure.dual; }
  Value getPrunedNow() override { return structure.prunedNow; }
  GroupBuffers getGroupsBuffers(OpBuilder &builder, Location loc) override {
    return lowering.getGroupsBuffers(builder, loc, structure.handle);
  }
  InnerLists getInnerLists(OpBuilder &builder, Location loc) override {
    return lowering.getInnerLists(builder, loc, structure.handle);
  }
  PruneBuffers getPruneBuffers(OpBuilder &builder, Location loc) override {
    return lowering.getPruneBuffers(builder, loc, structure.handle);
  }
  Value getGroupsPlaced(OpBuilder &builder, Location loc) override {
    return lowering.getGroupsPlaced(builder, loc, structure.handle);
  }
  Value takesFusedPruning(OpBuilder &builder, Location loc,
                          int64_t groups) override {
    return lowering.takesFusedPruning(builder, loc, structure, groups);
  }
  void countFusedPruning(OpBuilder &builder, Location loc) override {
    func::CallOp::create(builder, loc,
                         lowering.getOrDeclare("mdrtCountFusedPrune",
                                               builder.getFunctionType({}, {})),
                         ValueRange());
  }
  PruneContext getPruneContext(OpBuilder &builder, Location loc, Value box,
                               double reach) override {
    return lowering.getPruneContext(builder, loc, structure, box, reach);
  }
  Value emitPruneGroup(OpBuilder &b, Location loc, const PruneContext &ctx,
                       Value group, Value lane) override {
    return lowering.emitPruneGroup(b, loc, ctx, group, lane);
  }
  void emitActiveUnits(OpBuilder &builder, Location loc,
                       const PruneContext &ctx) override {
    lowering.emitActiveUnits(builder, loc, ctx);
  }
  void emitFusedPruningCheck(OpBuilder &builder, Location loc, Value positions,
                             Value cell) override {
    if (!lowering.checkPruning)
      return;
    auto refresh =
        op.getNeighbors().getDefiningOp<md_exec::RefreshNeighborsOp>();
    lowering.emitPruneCheck(builder, loc, structure, positions, cell,
                            refresh.getCutoff().convertToDouble());
  }
  LogicalResult finishSums(Operation *loop, OpBuilder &builder,
                           ValueRange reduce, ValueRange scratch,
                           Value count) override {
    return lowering.finishSums(loop, builder, reduce, scratch, count);
  }

private:
  Lowering &lowering;
  md_alg::TraversePairsOp op;
  const Neighbors &structure;
};
} // namespace

LogicalResult Lowering::lowerTraversePairs(md_alg::TraversePairsOp op) {
  // The kernels keep the names of the loops over pairs (D354).
  purpose = "pair_for";
  if (op.isBufferForm())
    return op.emitOpError()
           << "takes its list as buffers, a form for the serial oracle and "
              "the tests; the pipeline takes the structure form, whose "
              "contract is in the type";
  if (op.isSegmented()) {
    // The SIMT schedule of the segments (D421), or the
    // serial definition, D417's oracle, on the host over copies of the
    // lists that the device built (D419).
    Neighbors structure;
    if (failed(getNeighbors(op, op.getNeighbors(), structure)))
      return failure();
    assert(structure.segmented && "a loop of segments over groups");
    if (op.getInner() != structure.dual)
      return op.emitOpError()
             << (op.getInner() ? "reads the inner records of a list of units "
                                 "that its refresh does not keep dual"
                               : "reads the outer records of a dual list of "
                                 "units, which the loops take through the "
                                 "inner records");
    SmallVector<std::pair<unsigned, unsigned>> visited;
    for (unsigned r = 0, e = op.getSegmentKernels().size(); r != e; ++r)
      visited.push_back(mdrt::getSegmentKinds(op.getSegmentsAttr(), r));
    if (failed(md_exec::verifySegmentCoverage(
            op, op.getNeighbors(), op.getCutoff().convertToDouble(), visited)))
      return failure();
    if (traverseOracle != "simt")
      return lowerTraversePairsSerial(op, structure);
    if (failed(checkScratch(op, op.getReduce().size(), op.getScratch().size())))
      return failure();
    OpBuilder at(op);
    Location loc = op.getLoc();
    auto slot = [&](MdrtGroupsSlot which) {
      return getGroupsBuffer(at, loc, structure.handle, which);
    };
    GroupBuffers buffers = getGroupsBuffers(at, loc, structure.handle);
    kernels::SegmentLists lists;
    lists.order = slot(GROUPS_SEGMENT_ORDER);
    lists.shifts = buffers.shifts;
    lists.entries = slot(GROUPS_RECORD_ENTRIES);
    lists.masks = slot(GROUPS_RECORD_MASKS);
    lists.groups = slot(GROUPS_RECORD_GROUPS);
    lists.counts = slot(GROUPS_RECORD_COUNTS);
    lists.offsets = slot(GROUPS_SEGMENT_OFFSETS);
    lists.rankPlaces = structure.segmented->rankPlaces;
    lists.dual = structure.dual;
    // The frames that the list's refresh left, at these positions and in
    // this cell (D422). An op between the refresh and
    // the loop that writes the positions would leave frames that the
    // writer did not check, so it is refused.
    auto framed = unitFrames.find(op.getNeighbors());
    auto refreshOp =
        op.getNeighbors().getDefiningOp<md_exec::RefreshSegmentedPairsOp>();
    (void)refreshOp;
    if (framed != unitFrames.end() && framedLoops.contains(op)) {
      UnitFrameBuffers frames =
          getUnitFrameBuffers(at, loc, structure, framed->second.fields);
      lists.frameAnchors = frames.anchors;
      lists.frameOffsets = frames.offsets;
      for (Value in : op.getIns()) {
        Value packed;
        for (auto [source, buffer] : llvm::zip(frames.sources, frames.fields))
          if (source == in)
            packed = buffer;
        lists.frameFields.push_back(packed);
      }
    }
    if (structure.dual) {
      lists.inner = getInnerLists(at, loc, structure.handle);
      PruneBuffers prune = getPruneBuffers(at, loc, structure.handle);
      lists.active = prune.activeUnits;
      lists.activeCount = prune.activeCount;
    }
    // The rotation of the op, or that of the policy's entry, which the op
    // then records (D417, Section 4.2); with the block, in the module's
    // record of the policies, for the log and the manifest (D408).
    int64_t rotation = op.getRotate() ? int64_t(*op.getRotate())
                                      : segmentsPolicy.rotationLanes;
    if (!op.getRotate())
      op.setRotateAttr(at.getI64IntegerAttr(rotation));
    {
      SmallVector<Attribute> policy;
      if (auto recorded = module->getAttrOfType<ArrayAttr>(
              kernels::kPolicyAttrName))
        llvm::append_range(policy, recorded.getValue());
      SmallVector<NamedAttribute> fields = {
          at.getNamedAttr("function",
                          at.getStringAttr(op->getParentOfType<func::FuncOp>()
                                               .getSymName())),
          at.getNamedAttr("op", at.getStringAttr("traverse_pairs")),
          at.getNamedAttr("determinism", at.getStringAttr("unordered")),
          at.getNamedAttr("strategy",
                          at.getStringAttr("segments rotate(" +
                                           std::to_string(rotation) + ")")),
          at.getNamedAttr("launch",
                          at.getStringAttr("(?," +
                                           std::to_string(
                                               segmentsPolicy.blockSize) +
                                           ",1)"))};
      policy.push_back(at.getDictionaryAttr(fields));
      module->setAttr(kernels::kPolicyAttrName, at.getArrayAttr(policy));
    }
    GroupsHost host(*this, op, structure);
    // The pruning in the loop, where its refresh left it.
    kernels::SegmentsFusedPruning fused;
    auto found = fusedSegmentsPruning.find(op);
    if (found != fusedSegmentsPruning.end()) {
      double innerReach = found->second;
      auto state = std::make_shared<SegmentsPrune>();
      Value cell = op.getCell();
      fused.now = structure.prunedNow;
      fused.prepare = [=, &structure](OpBuilder &b) {
        *state = getSegmentsPrune(
            b, loc, structure, convertReal(b, loc, cell, b.getF64Type()),
            innerReach);
      };
      fused.pruneRecord = [=](OpBuilder &b, Value w, Value lane, Value base,
                              Value cursor, Value low, Value high) {
        return emitSegmentsPruneRecord(b, loc, *state, w, lane, base, cursor,
                                       low, high);
      };
      fused.recordActive = [=](OpBuilder &b, Value w, Value kept) {
        emitSegmentsRecordActive(b, loc, *state, w, kept);
      };
      fused.finish = [=](OpBuilder &b) { emitActiveUnits(b, loc, state->ctx); };
    }
    return kernels::lowerTraversePairsSegmentsSIMT(
        op, host, lists, segmentsPolicy.blockSize, rotation,
        fused.now ? &fused : nullptr);
  }
  // The loops over a matrix stay md_exec.pair_for in this step.
  if (op.getMultiplicity() != md_alg::Multiplicity::Unique)
    return op.emitOpError()
           << "visits each pair in both orders, which only the loops over a "
              "matrix do: they stay 'md_exec.pair_for'";
  if (failed(checkScratch(op, op.getReduce().size(), op.getScratch().size())))
    return failure();
  Neighbors structure;
  if (failed(getNeighbors(op, op.getNeighbors(), structure)))
    return failure();
  // A `unique` type is a structure of groups: no other build may state it
  // (D413), and the verifier compared the op with the type.
  assert(structure.groups && "a unique traversal over a matrix");
  if (op.getInner() != structure.dual)
    return op.emitOpError()
           << (op.getInner() ? "reads the inner list of a structure that its "
                               "refresh does not keep dual"
                             : "reads the outer list of a dual list, which "
                               "the loops take through the inner list");
  // The cutoff is within the reach that the structure was built for
  // (D357), whatever made the op.
  if (failed(md_exec::verifyNeighborCoverage(op, op.getNeighbors(),
                                             op.getCutoff().convertToDouble())))
    return failure();
  if (traverseOracle != "simt")
    return lowerTraversePairsSerial(op, structure);
  GroupsHost host(*this, op, structure);
  return kernels::lowerTraversePairsSIMT(op, host);
}

LogicalResult
Lowering::lowerTraversePairsSerial(md_alg::TraversePairsOp op,
                                   const Neighbors &structure) {
  if (traverseOracle != "serial" && traverseOracle != "serial-reversed" &&
      traverseOracle != "serial-magnitudes" && traverseOracle != "omitted")
    return op.emitOpError() << "has no lowering '" << traverseOracle
                            << "'; 'simt', 'serial', 'serial-reversed', "
                               "'serial-magnitudes', or 'omitted'";
  if (op.getPruneGroups())
    return op.emitOpError()
           << "prunes for its refresh (D284), which its serial definition "
              "does not: the oracle takes the pruning in the refresh";
  Location loc = op.getLoc();
  OpBuilder builder(op);
  SmallVector<Value> copies;
  auto toHost = [&](Value device) -> Value {
    auto type = cast<MemRefType>(device.getType());
    SmallVector<Value> sizes;
    for (int64_t k = 0, e = type.getRank(); k != e; ++k)
      if (type.isDynamicDim(k))
        sizes.push_back(memref::DimOp::create(builder, loc, device,
                                              createIndex(builder, loc, k)));
    Value host = memref::AllocOp::create(
        builder, loc, MemRefType::get(type.getShape(), type.getElementType()),
        sizes);
    createTransfer(builder, loc, host, device);
    copies.push_back(host);
    return host;
  };
  kernels::SerialLists lists;
  GroupBuffers buffers = getGroupsBuffers(builder, loc, structure.handle);
  if (structure.segmented) {
    // The records in the order of the segments, the order of the places
    // as the traversal reads it, the offsets of the segments, and the
    // members of the units.
    auto slot = [&](MdrtGroupsSlot which) {
      return toHost(getGroupsBuffer(builder, loc, structure.handle, which));
    };
    lists.groups = {slot(GROUPS_SEGMENT_ORDER),  slot(GROUPS_RECORD_COUNTS),
                    slot(GROUPS_RECORD_ENTRIES), slot(GROUPS_RECORD_MASKS),
                    slot(GROUPS_RECORD_GROUPS),  toHost(buffers.ordinals),
                    toHost(buffers.shifts)};
    lists.segments = slot(GROUPS_SEGMENT_OFFSETS);
  } else {
    lists.groups = {toHost(buffers.order),   toHost(buffers.counts),
                    toHost(buffers.entries), toHost(buffers.masks),
                    toHost(buffers.units),   toHost(buffers.ordinals),
                    toHost(buffers.shifts)};
  }
  lists.dual = structure.dual;
  if (structure.dual) {
    InnerLists inner = getInnerLists(builder, loc, structure.handle);
    lists.inner = {toHost(inner.entries), toHost(inner.masks),
                   toHost(inner.counts)};
    PruneBuffers prune = getPruneBuffers(builder, loc, structure.handle);
    lists.active = toHost(prune.activeUnits);
    lists.activeCount = toHost(prune.activeCount);
  }
  auto size = [&](int64_t which) -> Value {
    return arith::IndexCastOp::create(
        builder, loc, builder.getIndexType(),
        memref::LoadOp::create(builder, loc, structure.sizes,
                               ValueRange{createIndex(builder, loc, which)}));
  };
  lists.places = size(0);
  lists.units = size(2);
  lists.positions = toHost(op.getPositions());
  Type real = cast<MemRefType>(op.getPositions().getType()).getElementType();
  lists.cell = convertReal(builder, loc, op.getCell(), real);
  for (Value in : op.getIns())
    lists.ins.push_back(toHost(in));
  for (Value out : op.getOuts())
    lists.outs.push_back(toHost(out));
  // The tables that the region reads, from outside it.
  llvm::SetVector<Value> captured;
  // Those of every region: the groups' one, or each segment's.
  for (Region &region : op->getRegions())
    region.walk([&](Operation *nested) {
      for (Value operand : nested->getOperands())
        if (isDeviceType(operand.getType()) &&
            !region.isAncestor(operand.getParentRegion()))
          captured.insert(operand);
    });
  for (Value value : captured)
    lists.captures.push_back({value, toHost(value)});
  kernels::SerialOptions options;
  options.reverse = traverseOracle == "serial-reversed";
  options.magnitudes = traverseOracle == "serial-magnitudes";
  options.omitted = traverseOracle == "omitted";
  SmallVector<Value> results =
      kernels::emitTraversePairsSerial(builder, op, lists, options);
  for (auto [out, host] : llvm::zip(op.getOuts(), lists.outs))
    createTransfer(builder, loc, out, host);
  for (Value host : copies)
    memref::DeallocOp::create(builder, loc, host);
  for (auto [result, value] : llvm::zip(op.getResults(), results))
    result.replaceAllUsesWith(value);
  return success();
}

void Lowering::lowerFusedSums(CenterFusion &fusion, Value tupleMembers,
                              Value rows, Value tuples, Value box,
                              Value inverse) {
  md_exec::TupleForOp op = fusion.sums;
  Location loc = op.getLoc();
  OpBuilder builder(op);
  SmallVector<Value> contributions, partials;
  SmallVector<Type> types;
  for (unsigned i = 0, e = op.getReduce().size(); i != e; ++i) {
    contributions.push_back(op.getScratch()[2 * i]);
    partials.push_back(op.getScratch()[2 * i + 1]);
    types.push_back(md_exec::getKernelValueType(contributions[i].getType()));
  }
  int64_t numbers = countKernelNumbers(types);
  {
    Block &entry = current.getBody().front();
    OpBuilder at(&entry, entry.begin());
    fusion.totals = createDeviceBuffer(
        at, loc, getDeviceType({numbers}, builder.getF64Type()), ValueRange());
  }
  // The parts as emitReductions takes them (D150). Several parts are
  // reduced by its kernels, in its order, into the buffer of the totals,
  // for the block of the forces.
  Value parts = arith::MinSIOp::create(
      builder, loc, createIndex(builder, loc, blockSize),
      createGroups(builder, loc, rows, 4 * blockSize));
  Value several = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne,
                                        parts, createIndex(builder, loc, 1));
  scf::IfOp::create(builder, loc, several, [&](OpBuilder &then, Location) {
    launchOver(then, loc, rows, [&](OpBuilder &body, Value row) {
      SmallVector<Value> values = emitTuplesOnceWithSums(
          body, op, tupleMembers, row, rows, tuples, box, inverse);
      for (auto [index, value] : llvm::enumerate(values))
        storeElement(body, loc, value, contributions[index], row);
    });
    launchSharedBlocks(
        then, loc, parts, numbers,
        [&](OpBuilder &b, Value block, Value thread, Value shared) {
          Value threads = createIndex(b, loc, blockSize);
          Value first = arith::AddIOp::create(
              b, loc, arith::MulIOp::create(b, loc, block, threads), thread);
          Value stride = arith::MulIOp::create(b, loc, parts, threads);
          SmallVector<Value> zeros;
          for (Type type : types)
            zeros.push_back(createZero(b, loc, type));
          auto loop = scf::ForOp::create(
              b, loc, first, rows, stride, zeros,
              [&](OpBuilder &inner, Location, Value i, ValueRange sums) {
                SmallVector<Value> next;
                for (auto [buffer, sum] : llvm::zip(contributions, sums))
                  next.push_back(arith::AddFOp::create(
                      inner, loc, sum, loadElement(inner, loc, buffer, i)));
                scf::YieldOp::create(inner, loc, next);
              });
          SmallVector<Value> totals = reduceInBlock(
              b, loc, loop.getResults(), thread, shared,
              kernels::Combiner::Add);
          Value leader = arith::CmpIOp::create(
              b, loc, arith::CmpIPredicate::eq, thread, createIndex(b, loc, 0));
          scf::IfOp::create(b, loc, leader, [&](OpBuilder &lead, Location) {
            for (auto [total, partial] : llvm::zip(totals, partials))
              storeElement(lead, loc, total, partial, block);
            scf::YieldOp::create(lead, loc);
          });
        });
    launchSharedBlocks(
        then, loc, createIndex(then, loc, 1), numbers,
        [&](OpBuilder &b, Value, Value thread, Value shared) {
          Value inside = arith::CmpIOp::create(
              b, loc, arith::CmpIPredicate::ult, thread, parts);
          Value slot = arith::SelectOp::create(b, loc, inside, thread,
                                               createIndex(b, loc, 0));
          SmallVector<Value> values;
          for (auto [partial, type] : llvm::zip(partials, types))
            values.push_back(arith::SelectOp::create(
                b, loc, inside, loadElement(b, loc, partial, slot),
                createZero(b, loc, type)));
          SmallVector<Value> totals =
              reduceInBlock(b, loc, values, thread, shared,
              kernels::Combiner::Add);
          Value leader = arith::CmpIOp::create(
              b, loc, arith::CmpIPredicate::eq, thread, createIndex(b, loc, 0));
          scf::IfOp::create(b, loc, leader, [&](OpBuilder &lead, Location) {
            for (auto [index, total] : llvm::enumerate(totals))
              memref::StoreOp::create(lead, loc, total, fusion.totals,
                                      ValueRange{createIndex(lead, loc, index)});
            scf::YieldOp::create(lead, loc);
          });
        });
    scf::YieldOp::create(then, loc);
  });
  // The arithmetic after the sums is computed in the kernel of the forces;
  // on the host it takes these and is erased with the loop of the forces.
  for (Value result : op->getResults()) {
    Value zero = createZero(builder, loc, result.getType());
    result.replaceAllUsesWith(zero);
    fusion.placeholders.push_back(zero);
  }
}

LogicalResult Lowering::lowerTupleForWithFlags(md_exec::TupleForOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);

  // A value in `reduce` is a sum, which takes two buffers, or tells whether
  // the kernel yields true for some tuple, which takes a flag of the loop's
  // own (D118), as in a loop over particles (D278).
  SmallVector<int> places;
  unsigned numSums = 0, numFlags = 0;
  for (Value value : op.getReduce())
    places.push_back(value.getType().isInteger(1) ? -int(++numFlags)
                                                  : int(numSums++));
  if (failed(checkScratch(op, numSums, op.getScratch().size())))
    return failure();
  if (!op.getDisjoint() && !evaluatesOnce(op))
    return op->emitOpError()
           << "takes a flag in 'reduce' over tuples that may share "
              "particles, which a device evaluates once per tuple only "
              "where the algebra of every value it reduces allows another "
              "order (D301); an 'fixed_order' sum takes the "
              "rows of the particles";
  SmallVector<Flag, 2> used;
  for (unsigned i = 0; i != numFlags; ++i)
    used.push_back(getFlag(flags.size(), loc));

  Value positions = op.getPositions();
  Value size = createSize(builder, loc, positions);
  Type real = cast<MemRefType>(positions.getType()).getElementType();
  Value box = convertReal(builder, loc, op.getCellMutable().get(), real);
  Value inverse = createInverse(builder, loc, box);

  // The contributions of a row: a sum to its buffer, and a flag set by a
  // thread whose tuples yield true. Every thread that writes the flag
  // writes the same value, so the threads need not take turns.
  auto store = [&](OpBuilder &body, ArrayRef<Value> contributions,
                   Value row) {
    for (auto [index, value] : llvm::enumerate(contributions)) {
      int place = places[index];
      if (place >= 0) {
        storeElement(body, loc, value, op.getScratch()[2 * place], row);
        continue;
      }
      Value device = used[-place - 1].device;
      scf::IfOp::create(body, loc, value, [&](OpBuilder &then, Location) {
        Value set = arith::ConstantOp::create(then, loc, then.getI32Type(),
                                              then.getI32IntegerAttr(1));
        memref::StoreOp::create(then, loc, set, device,
                                ValueRange{createIndex(then, loc, 0)});
        scf::YieldOp::create(then, loc);
      });
    }
  };

  Value rows = size;
  if (op.getDisjoint()) {
    // Each tuple once, by the thread of its member at place 0.
    launchOver(builder, loc, size, [&](OpBuilder &body, Value particle) {
      IRMapping local;
      store(body,
            emitTupleKernel(body, op, op.getIncidence(), box, inverse,
                            particle, local),
            particle);
    });
  } else {
    // Each tuple once, by one of m rows, which takes the tuples r, r + m,
    // ..., as a loop with global sums does (D103).
    Value tupleMembers = members.lookup(op.getIncidence());
    if (!tupleMembers)
      return op->emitOpError()
             << "has no members on the device to evaluate each tuple once";
    Value tuples = createSize(builder, loc, tupleMembers);
    rows = arith::MinUIOp::create(builder, loc, size, tuples);
    launchOver(builder, loc, rows, [&](OpBuilder &body, Value row) {
      store(body,
            emitTuplesOnceWithSums(body, op, tupleMembers, row, rows, tuples,
                                   box, inverse),
            row);
    });
  }

  SmallVector<Value> contributions, partials;
  for (unsigned i = 0; i != numSums; ++i) {
    contributions.push_back(op.getScratch()[2 * i]);
    partials.push_back(op.getScratch()[2 * i + 1]);
  }
  SmallVector<Value> sums = emitReductions(builder, loc, contributions,
                                           partials, rows,
                                           kernels::Combiner::Add);
  for (auto [index, start] : llvm::enumerate(op.getReduce())) {
    int place = places[index];
    if (place < 0) {
      replaceWithFlag(builder, loc, used[-place - 1], start,
                      op.getResult(index));
      continue;
    }
    Value total = arith::AddFOp::create(builder, loc, start, sums[place]);
    op.getResult(index).replaceAllUsesWith(total);
  }
  return success();
}

LogicalResult Lowering::checkBondedUnits(ArrayRef<md_exec::TupleForOp> loops,
                                         OpBuilder &at, OpBuilder &setup,
                                         Value box, Value inverse, Value size) {
  auto last = loops.back();
  Location loc = last.getLoc();
  Value dest = last.getOuts()[0];
  auto type = cast<MemRefType>(dest.getType());
  Value count = arith::IndexCastOp::create(at, loc, at.getI64Type(), size);
  Value check = callRuntime(at, loc, "mdrtBondedCheckBegin", {count},
                            at.getI64Type(), false);
  Value scale = createReal(at, loc, at.getF64Type(), forceWordScale);
  auto buffer = [&](MemRefType type, Value rows) {
    Value v = createDeviceBuffer(setup, loc, type, {rows});
    freeDeviceAtEndOfBlock(bondedPlans.lookup(last.getIncidence()).setup, v);
    return v;
  };
  auto dynamic = [&](Value v) -> Value {
    Type elem = cast<MemRefType>(v.getType()).getElementType();
    return memref::CastOp::create(
        at, loc,
        getDeviceType({ShapedType::kDynamic, ShapedType::kDynamic}, elem), v);
  };
  auto &plan = bondedPlans.find(last.getIncidence())->second;
  Value shadow = buffer(type, createSize(setup, loc, plan.words));
  launchOver(at, loc, size, [&](OpBuilder &b, Value atom) {
    storeElement(
        b, loc, createZero(b, loc, VectorType::get({3}, type.getElementType())),
        shadow, atom);
  });
  // The direct evaluator reads the renumbered global relation. Save the
  // unrounded force of every slot for an independent host integer sum.
  for (auto loop : loops) {
    auto &p = bondedPlans.find(loop.getIncidence())->second;
    Value terms = createSize(setup, loc, p.members);
    auto evaluateSlots = [&](bool fixedRounding) {
      Value slots = buffer(
          getDeviceType({ShapedType::kDynamic, int64_t(3 * loop.getArity())},
                        at.getF64Type()),
          terms);
      auto direct = launchOver(at, loc, terms, [&](OpBuilder &b, Value t) {
        IRMapping local;
        int slot = 0;
        emitTupleOnce(
            b, loop, p.members, t, box, inverse, local,
            [&](OpBuilder &body, unsigned, Value, Value vector) {
              Value wide = convertReal(body, loc, vector, body.getF64Type());
              for (int c = 0; c < 3; ++c) {
                Value v = vector::ExtractOp::create(body, loc, wide, c);
                memref::StoreOp::create(body, loc, v, slots,
                                        {t, createIndex(body, loc, slot++)});
              }
            });
      });
      if (fixedRounding)
        direct->setAttr("mdir.fixed_slot_rounding", at.getUnitAttr());
      return dynamic(slots);
    };
    bool cmap = loop->hasAttr("mdir.bonded_cmap");
    Value fixed = evaluateSlots(cmap);
    Value original = cmap ? evaluateSlots(false) : fixed;
    callRuntime(at, loc, "mdrtBondedCheckTerms",
                {check, p.handle, fixed, original, scale}, Type(), true);
  }
  // Run the existing floating-point lowering into a zeroed shadow field.
  for (auto loop : loops) {
    loop.getOutsMutable().assign(shadow);
    loop->removeAttr("mdir.bonded_force");
  }
  if (evaluatesOnce(last)) {
    if (failed(lowerOnceRun(loops)))
      return failure();
  } else {
    for (auto loop : loops)
      launchRows(at, loc, size,
                 [&](OpBuilder &b, Value i, const RowLanes &sharing) {
                   IRMapping local;
                   emitTupleKernel(b, loop, loop.getIncidence(), box, inverse,
                                   i, local, &sharing);
                 });
  }
  for (auto loop : loops) {
    loop->setAttr("mdir.bonded_force", at.getUnitAttr());
    loop.getOutsMutable().assign(dest);
  }
  callRuntime(at, loc,
              type.getElementType().isF32() ? "mdrtBondedCheckF32"
                                            : "mdrtBondedCheckF64",
              {check, dynamic(plan.words), dynamic(shadow), scale}, Type(),
              true);
  return success();
}

LogicalResult Lowering::lowerBondedUnits(ArrayRef<md_exec::TupleForOp> loops,
                                         md_exec::TupleForOp correction) {
  auto op = loops.back();
  setPurpose(op);
  auto found = bondedPlans.find(op.getIncidence());
  if (found == bondedPlans.end())
    return op.emitOpError("missing the topology's bonded work-unit directory");
  const BondedPlan &plan = found->second;
  Operation *last = plan.setup;
  SmallVector<Value> handles;
  for (auto loop : loops) {
    const auto &p = bondedPlans.find(loop.getIncidence())->second;
    if (p.setup->getBlock() != last->getBlock() || p.place != plan.place)
      return loop.emitOpError("inconsistent permutation in bonded work units");
    if (last->isBeforeInBlock(p.setup))
      last = p.setup;
    handles.push_back(p.handle);
  }
  Location loc = op.getLoc();
  OpBuilder at(op), setup(last);
  int mode = bondedUnits == 4 ? 1 : bondedUnits;
  handles.resize(5, createZero(setup, loc, setup.getI64Type()));
  handles.insert(handles.begin(),
                 arith::ConstantIntOp::create(setup, loc, mode != 1, 32));
  Value handle = callRuntime(setup, loc, "mdrtBondedDirectory", handles,
                             setup.getI64Type(), false);
  Value directory = callRuntime(
      setup, loc, "mdrtBondedWords", {handle},
      getDeviceType({ShapedType::kDynamic}, setup.getI32Type()), true);
  Value blocks = callRuntime(setup, loc, "mdrtBondedBlockCount", {handle},
                             setup.getI64Type(), false);
  blocks = arith::IndexCastOp::create(setup, loc, setup.getIndexType(), blocks);

  Value size = createSize(at, loc, op.getPositions());
  Value terms = createSize(setup, loc, plan.members);
  SmallVector<Value> observerTerms;
  for (unsigned i = 0; i < op.getNumResults(); ++i) {
    auto type = cast<MemRefType>(op.getScratch()[2 * i].getType());
    // In mixed MD these scalar sums are the potential and per-term
    // energies. The strain channels are vectors.
    bool energy = isa<FloatType>(op.getResult(i).getType());
    if (energy)
      type = getDeviceType({ShapedType::kDynamic}, at.getI64Type());
    Value buffer = createDeviceBuffer(
        setup, loc, type, {energy ? createIndex(setup, loc, 1) : terms});
    if (energy)
      launchOver(at, loc, createIndex(at, loc, 1), [&](OpBuilder &b, Value i) {
        memref::StoreOp::create(b, loc, createZero(b, loc, b.getI64Type()),
                                buffer, ValueRange{i});
      });
    freeDeviceAtEndOfBlock(plan.setup, buffer);
    observerTerms.push_back(buffer);
  }
  Value dest = op.getOuts()[0];
  Type real = cast<MemRefType>(op.getPositions().getType()).getElementType();
  Value box = convertReal(at, loc, op.getCellMutable().get(), real);
  Value inverse = createInverse(at, loc, box);
  TowerPublication tower = bondedTowerWords.lookup(op);
  Value words = tower.words ? tower.words : plan.words;
  // Early publication needs the destination to be independent of every
  // value another block could still be reading.
  md_exec::BufferAliases aliases;
  auto readsDestination = [&](md_exec::TupleForOp loop) {
    auto overlaps = [&](Value value) {
      return isa<MemRefType>(value.getType()) && aliases.mayAlias(value, dest);
    };
    return overlaps(loop.getPositions()) ||
           llvm::any_of(loop.getIns(), overlaps) ||
           llvm::any_of(loop.getParameters(), overlaps) ||
           loop.getKernel()
               .walk([&](Operation *nested) {
                 for (Value v : nested->getOperands())
                   if (!loop.getKernel().isAncestor(v.getParentRegion()) &&
                       overlaps(v))
                     return WalkResult::interrupt();
                 return WalkResult::advance();
               })
               .wasInterrupted();
  };
  Value arrivals;
  if (mode == 1 && !tower.words && !op.overwrites(0) && observerTerms.empty() &&
      llvm::none_of(loops, readsDestination)) {
    Value groups = createGroups(setup, loc, createSize(setup, loc, words), 128);
    arrivals = createDeviceBuffer(
        setup, loc, getDeviceType({ShapedType::kDynamic}, setup.getI32Type()),
        {groups});
    freeDeviceAtEndOfBlock(plan.setup, arrivals);
    launchOver(setup, loc, groups, [&](OpBuilder &body, Value group) {
      memref::StoreOp::create(
          body, loc, createZero(body, loc, body.getI32Type()), arrivals, group);
    });
  }
  auto emitPhysical = [&](OpBuilder &body, md_exec::TupleForOp excluded = {},
                          Value pairs = {}, bool hash = false) {
    bringIn(emitBondedUnits(body, loops, blocks, directory, plan.place, box,
                            inverse, words, observerTerms, mode, arrivals,
                            bondedUnits == 4, excluded, pairs, hash));
  };
  if (correction && (!arrivals || readsDestination(correction))) {
    if (failed(lowerTupleFor(correction)))
      return failure();
    correction = {};
  }
  if (correction) {
    Value pairs = members.lookup(correction.getIncidence());
    if (!pairs)
      return correction.emitOpError("missing exclusion pair members");
    Value count = createSize(at, loc, pairs);
    Value small = arith::CmpIOp::create(
        at, loc, arith::CmpIPredicate::ult, count,
        createIndex(at, loc, correction.getScatterAttr().getLeast()));
    // Short lists use device atomics already, so their CTAs can share the
    // physical grid. Long lists retain their selected hash policy.
    auto choice = scf::IfOp::create(at, loc, small, /*withElseRegion=*/true);
    OpBuilder few = choice.getThenBodyBuilder();
    emitPhysical(few, correction, pairs);
    OpBuilder many = choice.getElseBodyBuilder();
    auto scatter = correction.getScatterAttr();
    if (md_exec::scatter::Refusal refused = md_exec::scatter::checkHash(
            scatter.getSlots(), correction.getOuts().getTypes(),
            md_exec::algebra::getDestinationAlgebras(correction),
            launch.blockMemoryBytes))
      return correction.emitOpError() << *refused;
    if (scatter.getSlots() <= 256 &&
        getElementTypeOrSelf(dest.getType()) == real) {
      emitPhysical(many, correction, pairs, true);
    } else {
      if (failed(launchOnceTuple(many, correction, pairs, count, box, inverse)))
        return failure();
      emitPhysical(many);
    }
  } else {
    emitPhysical(at);
  }
  if (bondedUnits == 4 &&
      failed(checkBondedUnits(loops, at, setup, box, inverse, size)))
    return failure();
  // Split owners publish after every contributing block completes.
  auto publish = [&](OpBuilder &builder) {
    launchOver(builder, loc, size, [&](OpBuilder &body, Value atom) {
      Type type = cast<MemRefType>(dest.getType()).getElementType();
      for (int c = 0; c < 3; ++c) {
        SmallVector<Value> idx{atom, createIndex(body, loc, c)};
        Value word = memref::LoadOp::create(body, loc, words, idx);
        if (!tower.words)
          memref::StoreOp::create(
              body, loc, createZero(body, loc, body.getI64Type()), words, idx);
        Value force = arith::SIToFPOp::create(body, loc, type, word);
        force = arith::MulFOp::create(
            body, loc, force,
            createReal(body, loc, type, 1.0 / forceWordScale));
        if (!(tower.words ? tower.overwrite : op.overwrites(0)))
          force = arith::AddFOp::create(
              body, loc, memref::LoadOp::create(body, loc, dest, idx), force);
        memref::StoreOp::create(body, loc, force, dest, idx);
      }
    });
  };
  if (arrivals) {
    if (bondedUnits == 4)
      clearBondedWords(at, loc, size, words);
  } else if (!tower.words || tower.last) {
    publish(at);
  }
  if (observerTerms.empty())
    return success();
  Value rows = arith::MinUIOp::create(at, loc, size, terms);
  launchOver(at, loc, rows, [&](OpBuilder &body, Value row) {
    SmallVector<Value> zeros;
    for (Type type : op.getResultTypes())
      zeros.push_back(createZero(body, loc, type));
    auto loop = scf::ForOp::create(
        body, loc, row, terms, rows, zeros,
        [&](OpBuilder &b, Location, Value t, ValueRange partials) {
          SmallVector<Value> next;
          for (auto [i, buffer] : llvm::enumerate(observerTerms)) {
            if (isa<FloatType>(op.getResult(i).getType())) {
              next.push_back(partials[i]);
              continue;
            }
            next.push_back(arith::AddFOp::create(
                b, loc, partials[i], loadElement(b, loc, buffer, t)));
          }
          scf::YieldOp::create(b, loc, next);
        });
    for (auto [i, v] : llvm::enumerate(loop.getResults())) {
      Value contribution = v;
      if (isa<FloatType>(v.getType())) {
        Value zero = createIndex(body, loc, 0);
        Value word = memref::LoadOp::create(body, loc, observerTerms[i], zero);
        Value decoded = arith::SIToFPOp::create(body, loc, v.getType(), word);
        decoded = arith::MulFOp::create(
            body, loc, decoded,
            createReal(body, loc, v.getType(), 1.0 / bondedEnergyScale));
        Value first = arith::CmpIOp::create(body, loc, arith::CmpIPredicate::eq,
                                            row, zero);
        contribution = arith::SelectOp::create(body, loc, first, decoded, v);
      }
      storeElement(body, loc, contribution, op.getScratch()[2 * i], row);
    }
  });
  return finishSums(op, at, op.getReduce(), op.getScratch(), rows);
}

LogicalResult Lowering::launchOnceTuple(OpBuilder &builder,
                                        md_exec::TupleForOp op,
                                        Value tupleMembers, Value tuples,
                                        Value box, Value inverse) {
  Location loc = op.getLoc();
  auto emitItemTo = [&](OpBuilder &body, Value tuple, AddToBuffer add) {
    IRMapping local;
    auto toBuffer = [&](OpBuilder &c, unsigned out, Value member, Value value) {
      add(c, op.getOuts()[out], member, value);
    };
    emitTupleOnce(body, op, tupleMembers, tuple, box, inverse, local,
                  add ? AddToMember(toBuffer) : AddToMember());
  };
  FailureOr<bool> launched =
      launchTupleBlocks(builder, loc, tuples, {op}, emitItemTo);
  if (failed(launched))
    return failure();
  if (!*launched)
    launchOver(builder, loc, tuples, [&](OpBuilder &body, Value tuple) {
      emitItemTo(body, tuple, nullptr);
    });
  return success();
}

LogicalResult Lowering::lowerTupleFor(md_exec::TupleForOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);
  if (usesBondedUnits(op))
    return lowerBondedUnits({op});
  if (hasFlags(op))
    return lowerTupleForWithFlags(op);
  if (failed(checkScratch(op, op.getReduce().size(), op.getScratch().size())))
    return failure();

  Value positions = op.getPositions();
  Value size = createSize(builder, loc, positions);

  // The cell has become the vector of its edge lengths.
  Type real = cast<MemRefType>(positions.getType()).getElementType();
  Value box = convertReal(builder, loc, op.getCellMutable().get(), real);
  Value inverse = createInverse(builder, loc, box);

  // By default a set whose tuples may share particles has each tuple
  // evaluated once, by a thread of its own, which adds to the members with
  // atomics (D84).
  if (evaluatesOnce(op)) {
    Value tupleMembers = members.lookup(op.getIncidence());
    if (!tupleMembers)
      return op->emitOpError()
             << "has no members on the device to evaluate each tuple once";
    Value tuples = createSize(builder, loc, tupleMembers);
    if (op.getReduce().empty()) {
      return launchOnceTuple(builder, op, tupleMembers, tuples, box, inverse);
    }
    // With global sums, a thread for each of m rows, the tuples or the
    // particles if they are fewer, takes the tuples r, r + m, ..., and
    // writes the sums of their contributions to its row: the reduction is
    // over the rows, in an order that does not depend on the threads. A
    // set of few tuples, as the pairs of the centers of groups (D139),
    // launches and reduces as many rows as it has tuples.
    // Few rows, as those of such a set, are reduced in one part, whose
    // block computes them itself (#20).
    Value rows = arith::MinUIOp::create(builder, loc, size, tuples);
    // The sums of a term over centers, which the kernel of its forces
    // computes with one part (#66).
    if (CenterFusion *fusion = fusionOfSums.lookup(op)) {
      lowerFusedSums(*fusion, tupleMembers, rows, tuples, box, inverse);
      return success();
    }
    auto produce = [&](OpBuilder &at) {
      launchOver(at, loc, rows, [&](OpBuilder &body, Value row) {
        SmallVector<Value> contributions = emitTuplesOnceWithSums(
            body, op, tupleMembers, row, rows, tuples, box, inverse);
        for (auto [index, value] : llvm::enumerate(contributions))
          storeElement(body, loc, value, op.getScratch()[2 * index], row);
      });
    };
    auto row = [&](OpBuilder &body, Value i) {
      return emitTuplesOnceWithSums(body, op, tupleMembers, i, rows, tuples,
                                    box, inverse);
    };
    return finishSums(op, builder, op.getReduce(), op.getScratch(), rows,
                      RowSums{produce, row});
  }
  // A set whose tuples share no particle has each tuple evaluated once, by
  // the thread of its first member; its rows hold one tuple at most, which
  // a group of threads would not share.
  if (op.getDisjoint()) {
    launchOver(builder, loc, size, [&](OpBuilder &body, Value particle) {
      IRMapping local;
      SmallVector<Value> contributions = emitTupleKernel(
          body, op, op.getIncidence(), box, inverse, particle, local);
      for (auto [index, value] : llvm::enumerate(contributions))
        storeElement(body, loc, value, op.getScratch()[2 * index], particle);
    });
    return finishSums(op, builder, op.getReduce(), op.getScratch(), size);
  }
  launchRows(builder, loc, size, [&](OpBuilder &body, Value particle,
                                     const RowLanes &sharing) {
    IRMapping local;
    SmallVector<Value> contributions = emitTupleKernel(
        body, op, op.getIncidence(), box, inverse, particle, local, &sharing);
    storeContributions(body, loc, contributions, op.getScratch(), particle,
                       sharing);
  });
  return finishSums(op, builder, op.getReduce(), op.getScratch(), size);
}

/// The structure is built on the host, where the members are, and copied to
/// the device.
void Lowering::lowerBuildIncidence(md_exec::BuildIncidenceOp op) {
  Location loc = op.getLoc();
  // The structure of the members of a tuple set, in the order of the files
  // or renumbered, is the runtime's to keep, with the copy of the members
  // for the loops that evaluate each tuple once; one of tuples that the
  // program finds (the triplets) is built here.
  if (deviceTuples) {
    auto found = deviceTuplesOf.find(op.getRelation());
    if (found != deviceTuplesOf.end()) {
      buildOnDevice(op, found->second);
      return;
    }
    if (isGivenToFunction(op.getRelation())) {
      buildOnDevice(op, takeOnDevice(op, op.getRelation(), Value(),
                                     op.getSize()));
      return;
    }
  }
  if (keptTuples && (runtimeMembers.count(op.getRelation()) ||
                     isGivenToFunction(op.getRelation()))) {
    Value relation = op.getRelation();
    Value device =
        takeFromRuntime(op, tuplesIncidenceName, relation, op.getSize(),
                        cast<MemRefType>(op.getResult().getType()));
    op.getResult().replaceAllUsesWith(device);
    auto hostType = cast<MemRefType>(relation.getType());
    if (!tuplesMayReorder || !tuplesOnce || hostType.getRank() != 2)
      return;
    members[device] = takeFromRuntime(
        op, tuplesMembersName, relation, Value(),
        getDeviceType(hostType.getShape(), hostType.getElementType()));
    return;
  }
  OpBuilder builder(op);
  Value host =
      emitBuildIncidence(builder, loc, op.getRelation(), op.getSize());
  auto type = cast<MemRefType>(op.getResult().getType());
  Value zero = createIndex(builder, loc, 0);
  Value one = createIndex(builder, loc, 1);
  Value device = createDeviceBuffer(
      builder, loc, type,
      ValueRange{memref::DimOp::create(builder, loc, host, zero)});
  createTransfer(builder, loc, device, host);
  memref::DeallocOp::create(builder, loc, host);
  op.getResult().replaceAllUsesWith(device);
  freeDeviceAtEndOfBlock(op, device);

  // The members too, for the loops that evaluate each tuple once.
  if (!tuplesMayReorder || !tuplesOnce)
    return;
  Value relation = op.getRelation();
  auto hostType = dyn_cast<MemRefType>(relation.getType());
  if (!hostType || hostType.getRank() != 2)
    return;
  Value rows = memref::DimOp::create(builder, loc, relation, zero);
  Value copy = createDeviceBuffer(
      builder, loc,
      getDeviceType(hostType.getShape(), hostType.getElementType()),
      hostType.isDynamicDim(1)
          ? ValueRange{rows, memref::DimOp::create(builder, loc, relation, one)}
          : ValueRange{rows});
  createTransfer(builder, loc, copy, relation);
  members[device] = copy;
  freeDeviceAtEndOfBlock(op, copy);
}

Value Lowering::takeFromRuntime(Operation *op, StringRef name, Value members,
                                Value other, MemRefType type) {
  Location loc = op->getLoc();
  OpBuilder builder(op);
  Type narrow = builder.getI32Type();
  MemRefType wide = MemRefType::get(
      {ShapedType::kDynamic, ShapedType::kDynamic}, narrow);
  // An incidence structure is a buffer of ragged rows (RaggedRows.h), of
  // rank 1; the members are of rank 2.
  bool rows = type.getRank() == 1;
  SmallVector<int64_t, 2> shape(type.getRank(), ShapedType::kDynamic);
  MemRefType plainType = MemRefType::get(shape, narrow);
  MemRefType given =
      type.getMemorySpace() ? getDeviceType(shape, narrow) : plainType;
  if (members.getType() != wide)
    members = memref::CastOp::create(builder, loc, wide, members);
  SmallVector<Value, 2> arguments = {members};
  SmallVector<Type, 2> types = {wide};
  if (other) {
    arguments.push_back(other);
    types.push_back(other.getType());
  }
  func::FuncOp callee =
      getOrDeclare(name, builder.getFunctionType(types, {given}));
  callee->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
  // The runtime copies the members it is given and compares them, and
  // never writes them (`mdrtTuplesMembersOf`, D258).
  callee.setArgAttr(0, mdrt::getReadOnlyAttrName(), builder.getUnitAttr());
  Value taken =
      func::CallOp::create(builder, loc, callee, arguments).getResult(0);
  // The runtime frees it, or keeps it for the next activation.
  OpBuilder atEnd(op->getBlock()->getTerminator());
  Value plain = taken;
  if (given != plainType)
    plain = memref::MemorySpaceCastOp::create(atEnd, loc, plainType, taken);
  func::FuncOp release =
      getOrDeclare(rows ? tuplesReleaseRowsName : tuplesReleaseName,
                   atEnd.getFunctionType({plainType}, {}));
  release->setAttr("llvm.emit_c_interface", atEnd.getUnitAttr());
  func::CallOp::create(atEnd, loc, release, ValueRange{plain});
  if (type == given)
    return taken;
  return memref::CastOp::create(builder, loc, type, taken);
}

Value Lowering::callRuntime(OpBuilder &builder, Location loc, StringRef name,
                            ValueRange arguments, Type result, bool memrefs) {
  SmallVector<Type> types;
  for (Value argument : arguments)
    types.push_back(argument.getType());
  SmallVector<Type, 1> results;
  if (result)
    results.push_back(result);
  func::FuncOp callee =
      getOrDeclare(name, builder.getFunctionType(types, results));
  // A function that takes or gives a buffer has the C interface.
  if (memrefs)
    callee->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
  auto call = func::CallOp::create(builder, loc, callee, arguments);
  return result ? call.getResult(0) : Value();
}

/// The identities `ids` against the store's copy of the last order: a
/// kernel sets a flag where one differs (every such thread writes the same
/// value), and the runtime reads the flag, once in a block for each value
/// of the identities (D257).
void Lowering::compareOrder(Operation *op, Value ids) {
  if (!comparedOrders.insert({ids, op->getBlock()}).second)
    return;
  Location loc = op->getLoc();
  OpBuilder builder(op);
  Type narrow = builder.getI32Type();
  Value kept = callRuntime(builder, loc, "mdrtDeviceTuplesOrderKept", {ids},
                           ids.getType(), true);
  Value flag = callRuntime(builder, loc, "mdrtDeviceTuplesOrderFlag", {},
                           getDeviceType({1}, narrow), true);
  Value count =
      memref::DimOp::create(builder, loc, ids, createIndex(builder, loc, 0));
  launchOver(builder, loc, count, [&](OpBuilder &body, Value p) {
    Value now = memref::LoadOp::create(body, loc, ids, ValueRange{p});
    Value before = memref::LoadOp::create(body, loc, kept, ValueRange{p});
    Value differs = arith::CmpIOp::create(body, loc, arith::CmpIPredicate::ne,
                                          now, before);
    scf::IfOp::create(body, loc, differs, [&](OpBuilder &then, Location) {
      memref::StoreOp::create(
          then, loc,
          arith::ConstantOp::create(then, loc, narrow,
                                    then.getI32IntegerAttr(1)),
          flag, ValueRange{createIndex(then, loc, 0)});
      scf::YieldOp::create(then, loc);
    });
  });
  callRuntime(builder, loc, "mdrtDeviceTuplesOrderEnd", {ids}, Type(), true);
}

/// Takes the entry of the store for `members` (on the host), in the order
/// `ids` or, without them, in the order of the files; where the runtime
/// says to build it, launches the inverse of the order and the renumbered
/// members. The entry is given back at the end of the block.
Lowering::DeviceTuples Lowering::takeOnDevice(Operation *op, Value members,
                                              Value ids, Value particles) {
  Location loc = op->getLoc();
  if (ids)
    compareOrder(op, ids);
  OpBuilder builder(op);
  Type narrow = builder.getI32Type();
  Type wide64 = builder.getI64Type();
  MemRefType wide = MemRefType::get(
      {ShapedType::kDynamic, ShapedType::kDynamic}, narrow);
  MemRefType device2 =
      getDeviceType({ShapedType::kDynamic, ShapedType::kDynamic}, narrow);
  MemRefType device1 = getDeviceType({ShapedType::kDynamic}, narrow);
  DeviceTuples tuples;
  tuples.arity = cast<MemRefType>(members.getType()).getDimSize(1);
  tuples.ids = ids;
  tuples.particles = particles;
  Value given = members;
  if (given.getType() != wide)
    given = memref::CastOp::create(builder, loc, wide, given);
  Value count = arith::IndexCastOp::create(builder, loc, wide64, particles);
  Value ordered = arith::ConstantOp::create(
      builder, loc, narrow, builder.getI32IntegerAttr(ids ? 1 : 0));
  tuples.handle = callRuntime(builder, loc, "mdrtDeviceTuplesTake",
                              {given, count, ordered}, wide64, true);
  // The runtime copies the members and compares them, and never writes
  // them (`mdrtTuplesMembersOf`, D258).
  cast<func::FuncOp>(SymbolTable::lookupSymbolIn(module, "mdrtDeviceTuplesTake"))
      .setArgAttr(0, mdrt::getReadOnlyAttrName(), builder.getUnitAttr());
  Value build = callRuntime(builder, loc, "mdrtDeviceTuplesBuild",
                            {tuples.handle}, narrow, false);
  tuples.build = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::ne, build,
      arith::ConstantOp::create(builder, loc, narrow,
                                builder.getI32IntegerAttr(0)));
  tuples.file = callRuntime(builder, loc, "mdrtDeviceTuplesFile",
                            {tuples.handle}, device2, true);
  tuples.renumbered = callRuntime(builder, loc, "mdrtDeviceTuplesRenumbered",
                                  {tuples.handle}, device2, true);
  if (ids) {
    Value place = callRuntime(builder, loc, "mdrtDeviceTuplesPlace",
                              {tuples.handle}, device1, true);
    Value file = tuples.file, renumbered = tuples.renumbered;
    int64_t arity = tuples.arity;
    Value tupleCount = memref::DimOp::create(builder, loc, file,
                                             createIndex(builder, loc, 0));
    Value elements = arith::MulIOp::create(builder, loc, tupleCount,
                                           createIndex(builder, loc, arity));
    scf::IfOp::create(builder, loc, tuples.build, [&](OpBuilder &then,
                                                       Location) {
      // The inverse of the order: place[ids[p]] = p, each element once.
      launchOver(then, loc, particles, [&](OpBuilder &body, Value p) {
        Value id = memref::LoadOp::create(body, loc, ids, ValueRange{p});
        memref::StoreOp::create(
            body, loc, arith::IndexCastOp::create(body, loc, narrow, p), place,
            ValueRange{arith::IndexCastOp::create(body, loc,
                                                  body.getIndexType(), id)});
      });
      // The members at their places.
      Value hasTuples = arith::CmpIOp::create(
          then, loc, arith::CmpIPredicate::ugt, elements,
          createIndex(then, loc, 0));
      scf::IfOp::create(then, loc, hasTuples, [&](OpBuilder &some, Location) {
        launchOver(some, loc, elements, [&](OpBuilder &body, Value i) {
          Value a = createIndex(body, loc, arity);
          Value t = arith::DivUIOp::create(body, loc, i, a);
          Value s = arith::RemUIOp::create(body, loc, i, a);
          Value member =
              memref::LoadOp::create(body, loc, file, ValueRange{t, s});
          Value now = memref::LoadOp::create(
              body, loc, place,
              ValueRange{arith::IndexCastOp::create(
                  body, loc, body.getIndexType(), member)});
          memref::StoreOp::create(body, loc, now, renumbered,
                                  ValueRange{t, s});
        });
        scf::YieldOp::create(some, loc);
      });
      scf::YieldOp::create(then, loc);
    });
  }
  OpBuilder atEnd(op->getBlock()->getTerminator());
  callRuntime(atEnd, loc, "mdrtDeviceTuplesDone", {tuples.handle}, Type(),
              false);
  return tuples;
}

/// The incidence structure of an entry taken by `takeOnDevice`, where it
/// is to be built: ragged rows (RaggedRows.h) from the members on the
/// device, renumbered or in the order of the files, by the primitives of
/// D296 (emitDeviceRaggedRows): the memberships m = a t + s counted by
/// particle, the offsets of the rows scanned, each membership scattered to
/// a slot of its particle's row, and each row sorted by m, which puts its
/// tuples in ascending order of their numbers, the order of the host's
/// build, whatever order the atomics took. A thread for each slot then
/// writes its entry, and a thread for each row its offset.
void Lowering::buildOnDevice(md_exec::BuildIncidenceOp op,
                             const DeviceTuples &tuples) {
  Location loc = op.getLoc();
  OpBuilder builder(op);
  Type narrow = builder.getI32Type();
  MemRefType device1 = getDeviceType({ShapedType::kDynamic}, narrow);
  Value structure = callRuntime(builder, loc, "mdrtDeviceTuplesStructure",
                                {tuples.handle}, device1, true);
  int64_t arity = tuples.arity, entry = arity + 2;
  Value particles = tuples.particles, renumbered = tuples.renumbered;
  Value tupleCount = memref::DimOp::create(builder, loc, renumbered,
                                           createIndex(builder, loc, 0));
  Value memberships = arith::MulIOp::create(
      builder, loc, tupleCount, createIndex(builder, loc, arity));
  // Built in place, so that the kernels' bodies take the values of the
  // branch as values of a region that is in the function.
  auto building =
      scf::IfOp::create(builder, loc, tuples.build, /*withElseRegion=*/false);
  {
    OpBuilder then = building.getThenBodyBuilder();
    Value one = createIndex(then, loc, 1);
    // The scan's blocks of 1024 counts (emitDeviceScan).
    Value threads = createIndex(then, loc, 256);
    Value blocks = arith::MaxUIOp::create(
        then, loc,
        arith::DivUIOp::create(
            then, loc,
            arith::AddIOp::create(then, loc, particles,
                                  createIndex(then, loc, 1023)),
            createIndex(then, loc, 1024)),
        one);
    auto scratch = [&](Value size) {
      return createDeviceBuffer(then, loc, device1, ValueRange{size});
    };
    Value counts = scratch(arith::MaxUIOp::create(then, loc, particles, one));
    Value cursor = scratch(arith::MaxUIOp::create(then, loc, particles, one));
    Value start =
        scratch(arith::AddIOp::create(then, loc, particles, one));
    Value items =
        scratch(arith::MaxUIOp::create(then, loc, memberships, one));
    Value sums = scratch(blocks);
    // The particle of each membership: the members that `renumbered`
    // holds, as one row.
    Value keys = callRuntime(then, loc, "mdrtDeviceTuplesMemberships",
                             {tuples.handle}, device1, true);
    Block *body = then.getInsertionBlock();
    llvm::SmallPtrSet<Operation *, 8> before;
    for (Operation &existing : *body)
      before.insert(&existing);
    emitDeviceRaggedRows(then, loc, keys, memberships, particles, counts,
                         start, cursor, items, sums, blocks, threads, one);
    SmallVector<gpu::LaunchOp> launches;
    for (Operation &emitted : *body)
      if (auto launch = dyn_cast<gpu::LaunchOp>(&emitted);
          launch && !before.count(launch))
        launches.push_back(launch);
    for (gpu::LaunchOp launch : launches)
      bringIn(launch);

    // The number of rows, the offsets, and the entry of zeros at the end.
    Value header = arith::AddIOp::create(then, loc, particles,
                                         createIndex(then, loc, 2));
    Value last = arith::AddIOp::create(
        then, loc, header,
        arith::MulIOp::create(then, loc, memberships,
                              createIndex(then, loc, entry)));
    Value heads = arith::MaxUIOp::create(
        then, loc, arith::AddIOp::create(then, loc, particles, one),
        createIndex(then, loc, entry));
    launchOver(then, loc, heads, [&](OpBuilder &b, Value i) {
      Value i0 = createIndex(b, loc, 0);
      Value rows = arith::CmpIOp::create(
          b, loc, arith::CmpIPredicate::ule, i, particles);
      scf::IfOp::create(b, loc, rows, [&](OpBuilder &c, Location) {
        Value offset = memref::LoadOp::create(c, loc, start, ValueRange{i});
        memref::StoreOp::create(
            c, loc, offset, structure,
            ValueRange{arith::AddIOp::create(c, loc, i,
                                             createIndex(c, loc, 1))});
        scf::YieldOp::create(c, loc);
      });
      Value first =
          arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, i, i0);
      scf::IfOp::create(b, loc, first, [&](OpBuilder &c, Location) {
        memref::StoreOp::create(
            c, loc, arith::IndexCastOp::create(c, loc, narrow, particles),
            structure, ValueRange{i0});
        scf::YieldOp::create(c, loc);
      });
      Value zeros = arith::CmpIOp::create(
          b, loc, arith::CmpIPredicate::ult, i, createIndex(b, loc, entry));
      scf::IfOp::create(b, loc, zeros, [&](OpBuilder &c, Location) {
        memref::StoreOp::create(
            c, loc,
            arith::ConstantOp::create(c, loc, narrow, c.getI32IntegerAttr(0)),
            structure, ValueRange{arith::AddIOp::create(c, loc, last, i)});
        scf::YieldOp::create(c, loc);
      });
    });
    // The entry of each slot: the tuple, the place, and the members.
    Value some = arith::CmpIOp::create(then, loc, arith::CmpIPredicate::ugt,
                                       memberships,
                                       createIndex(then, loc, 0));
    scf::IfOp::create(then, loc, some, [&](OpBuilder &any, Location) {
      launchOver(any, loc, memberships, [&](OpBuilder &b, Value j) {
        Type index = b.getIndexType();
        Value item = arith::IndexCastOp::create(
            b, loc, index, memref::LoadOp::create(b, loc, items, ValueRange{j}));
        Value a = createIndex(b, loc, arity);
        Value t = arith::DivUIOp::create(b, loc, item, a);
        Value place = arith::RemUIOp::create(b, loc, item, a);
        Value base = arith::AddIOp::create(
            b, loc, header,
            arith::MulIOp::create(b, loc, j, createIndex(b, loc, entry)));
        auto store = [&](Value value, int64_t c) {
          memref::StoreOp::create(
              b, loc, value, structure,
              ValueRange{arith::AddIOp::create(b, loc, base,
                                               createIndex(b, loc, c))});
        };
        store(arith::IndexCastOp::create(b, loc, narrow, t), 0);
        store(arith::IndexCastOp::create(b, loc, narrow, place), 1);
        for (int64_t q = 0; q != arity; ++q)
          store(memref::LoadOp::create(b, loc, renumbered,
                                       ValueRange{t, createIndex(b, loc, q)}),
                2 + q);
      });
      scf::YieldOp::create(any, loc);
    });
    for (Value buffer : {counts, cursor, start, items, sums}) {
      Value plain = memref::MemorySpaceCastOp::create(
          then, loc, MemRefType::get({ShapedType::kDynamic}, narrow), buffer);
      gpu::DeallocOp::create(then, loc, /*asyncToken=*/Type(),
                             /*asyncDependencies=*/ValueRange(), plain);
    }
  }
  callRuntime(builder, loc, "mdrtDeviceTuplesBuilt", {tuples.handle}, Type(),
              false);
  auto type = cast<MemRefType>(op.getResult().getType());
  Value result = structure;
  if (type != device1)
    result = memref::CastOp::create(builder, loc, type, structure);
  op.getResult().replaceAllUsesWith(result);

  if (bondedUnits && llvm::any_of(result.getUsers(), [&](Operation *user) {
        auto tuple = dyn_cast<md_exec::TupleForOp>(user);
        return tuple && usesBondedUnits(tuple);
      })) {
    auto &storage =
        bondedStorage[{op->getBlock(), tuples.ids ? tuples.ids : particles}];
    auto &[place, words] = storage;
    if (!words) {
      if (tuples.ids) {
        place = createDeviceBuffer(builder, loc, device1, {particles});
        freeDeviceAtEndOfBlock(op, place);
        launchOver(builder, loc, particles, [&](OpBuilder &at, Value current) {
          Value file = memref::LoadOp::create(at, loc, tuples.ids, current);
          Value atom =
              arith::IndexCastOp::create(at, loc, at.getIndexType(), file);
          Value index =
              arith::IndexCastOp::create(at, loc, at.getI32Type(), current);
          memref::StoreOp::create(at, loc, index, place, atom);
        });
      }
      words = createDeviceBuffer(
          builder, loc,
          getDeviceType({ShapedType::kDynamic, 3}, builder.getI64Type()),
          {particles});
      clearBondedWords(builder, loc, particles, words);
      freeDeviceAtEndOfBlock(op, words);
    }
    bondedPlans[result] = {tuples.handle, place, renumbered, words, op};
  }
  // The members for the loops that evaluate each tuple once: the renumbered
  // members on the device, written before on the same stream.
  auto hostType = cast<MemRefType>(op.getRelation().getType());
  if (!tuplesMayReorder || !tuplesOnce || hostType.getRank() != 2)
    return;
  MemRefType membersType =
      getDeviceType(hostType.getShape(), hostType.getElementType());
  Value copy = renumbered;
  if (copy.getType() != membersType)
    copy = memref::CastOp::create(builder, loc, membersType, copy);
  members[result] = copy;
}

void Lowering::freeDeviceAtEndOfBlock(Operation *op, Value buffer) {
  // The lowering of `gpu.dealloc` takes a buffer without a memory space.
  OpBuilder builder(op->getBlock()->getTerminator());
  auto type = cast<MemRefType>(buffer.getType());
  Value plain = memref::MemorySpaceCastOp::create(
      builder, op->getLoc(),
      MemRefType::get(type.getShape(), type.getElementType()), buffer);
  gpu::DeallocOp::create(builder, op->getLoc(), /*asyncToken=*/Type(),
                         /*asyncDependencies=*/ValueRange(), plain);
}

/// The members are renumbered on the host; the numbers of the particles
/// are copied there from the device.
void Lowering::lowerRenumber(md_exec::RenumberOp op) {
  Location loc = op.getLoc();
  if (deviceTuples) {
    // The renumbered members are on the device; the result of the op on
    // the host is read by nothing but the build of its structure, which
    // takes the entry from here.
    OpBuilder builder(op);
    Value ids = op.getIds();
    Value particles =
        memref::DimOp::create(builder, loc, ids, createIndex(builder, loc, 0));
    DeviceTuples tuples = takeOnDevice(op, op.getMembers(), ids, particles);
    // A value of its own, so that two renumberings of one set (the anchors
    // in the order before and in the new one) keep their entries apart.
    Value result = memref::CastOp::create(
        builder, loc, op.getResult().getType(), op.getMembers());
    op.getResult().replaceAllUsesWith(result);
    deviceTuplesOf[result] = tuples;
    return;
  }
  if (keptTuples) {
    Value members =
        takeFromRuntime(op, tuplesRenumberName, op.getMembers(), op.getIds(),
                        cast<MemRefType>(op.getResult().getType()));
    runtimeMembers.insert(members);
    op.getResult().replaceAllUsesWith(members);
    return;
  }
  OpBuilder builder(op);
  Value ids = op.getIds();
  auto type = cast<MemRefType>(ids.getType());
  Value host = memref::AllocOp::create(
      builder, loc, MemRefType::get(type.getShape(), type.getElementType()),
      ValueRange{memref::DimOp::create(builder, loc, ids,
                                       createIndex(builder, loc, 0))});
  createTransfer(builder, loc, host, ids);
  Value members = emitRenumber(builder, loc, op.getMembers(), host);
  memref::DeallocOp::create(builder, loc, host);
  op.getResult().replaceAllUsesWith(members);
  freeAtEndOfBlock(op, members);
}

//===----------------------------------------------------------------------===//
// Neighbor structures
//===----------------------------------------------------------------------===//

func::FuncOp Lowering::getOrDeclare(StringRef name, FunctionType type) {
  if (Operation *existing = SymbolTable::lookupSymbolIn(module, name))
    return cast<func::FuncOp>(existing);
  auto function = func::FuncOp::create(module.getLoc(), name, type);
  function.setPrivate();
  module.push_back(function);
  return function;
}

LogicalResult Lowering::addMatrixBuild(Type real) {
  if (!matrixBuildTypes.insert(real).second)
    return success();
  // Partially lowered modules can already contain this specialization.
  if (SymbolTable::lookupSymbolIn(
          module, getInstanceName(buildNeighborsName, real)))
    return success();

  OwningOpRef<ModuleOp> definitions = ModuleOp::create(module.getLoc());
  kernels::emitMatrixBuild(*definitions, real);
  if (failed(instantiateTemplates(*definitions, real)))
    return failure();
  for (Operation &op : llvm::make_early_inc_range(*definitions)) {
    op.remove();
    module.push_back(&op);
  }
  return success();
}

LogicalResult Lowering::addGroupsBuild(bool tilted) {
  if (SymbolTable::lookupSymbolIn(
          module, kernels::getGroupsBuildName(tilted)))
    return success();
  // The build, written by its emitter (GroupsBuild.h) into a module of
  // its own; its md_alg ops stay for convert-md-alg-to-gpu
  // (D408).
  OwningOpRef<ModuleOp> templates = ModuleOp::create(module.getLoc());
  kernels::emitGroupsBuild(*templates, tilted, singlePassGroupScan,
                           groupsColumnParticles);
  // The helpers that the build over units shares are taken once.
  for (Operation &op : llvm::make_early_inc_range(*templates)) {
    auto symbol = dyn_cast<SymbolOpInterface>(op);
    if (symbol && SymbolTable::lookupSymbolIn(module, symbol.getName()))
      continue;
    op.remove();
    module.push_back(&op);
  }
  return success();
}

LogicalResult Lowering::addSegmentsBuild(bool tilted, unsigned kinds) {
  if (SymbolTable::lookupSymbolIn(
          module, kernels::getSegmentsBuildName(tilted, kinds)))
    return success();
  OwningOpRef<ModuleOp> templates = ModuleOp::create(module.getLoc());
  kernels::emitSegmentsBuild(*templates, tilted, singlePassGroupScan, kinds,
                             segmentsColumnUnits);
  // The helpers that the groups' build shares are taken once.
  for (Operation &op : llvm::make_early_inc_range(*templates)) {
    auto symbol = dyn_cast<SymbolOpInterface>(op);
    if (symbol && SymbolTable::lookupSymbolIn(module, symbol.getName()))
      continue;
    op.remove();
    module.push_back(&op);
  }
  return success();
}

/// Unrolls, in the kernels of `root`, every loop whose trip count is a
/// constant of at most `limit`, innermost first, folding constants between
/// the rounds so that a loop whose bounds were the induction variables of
/// the loops around it unrolls too. The B-splines of PME are held in small
/// arrays indexed by the loops over the order: unrolled, the indices are
/// constants and the arrays become registers; otherwise they stay in local
/// memory (the gather of Cellulose took 303 us so).
static void unrollSmallLoops(Operation *root, int64_t limit) {
  MLIRContext *context = root->getContext();
  RewritePatternSet patterns(context);
  for (Dialect *dialect : context->getLoadedDialects())
    dialect->getCanonicalizationPatterns(patterns);
  for (RegisteredOperationName name : context->getRegisteredOperations())
    name.getCanonicalizationPatterns(patterns, context);
  FrozenRewritePatternSet frozen(std::move(patterns));
  for (;;) {
    (void)applyPatternsGreedily(root, frozen);
    SmallVector<scf::ForOp> loops;
    root->walk([&](scf::ForOp loop) {
      if (!loop->getParentOfType<gpu::LaunchOp>())
        return;
      // The innermost of the loops that can unroll: a loop inside whose
      // bounds are not constants yet may become one once this unrolls.
      bool innermost = true;
      loop.getBody()->walk([&](scf::ForOp inner) {
        std::optional<APInt> count = inner.getStaticTripCount();
        innermost &= !(count && count->getSExtValue() <= limit);
      });
      std::optional<APInt> count = loop.getStaticTripCount();
      if (innermost && count && count->getSExtValue() <= limit)
        loops.push_back(loop);
    });
    if (loops.empty())
      return;
    for (scf::ForOp loop : loops)
      (void)loopUnrollFull(loop);
  }
}

LogicalResult Lowering::addPMEKernels(Type position, Type charge,
                                        Type force, int64_t order,
                                        bool tilted, bool potential,
                                        bool listed, int64_t tiles) {
  // A triclinic cell takes the kernels of its own as well, which only it
  // emits (docs/triclinic.md); the spreading into
  // bricks, of its list too.
  if (tilted && failed(addPMEKernels(position, charge, force, order,
                                       /*tilted=*/false, /*potential=*/false,
                                       listed, tiles)))
    return failure();
  auto has = [&](StringRef name) {
    std::string full = tilted ? (name + "_triclinic").str() : name.str();
    return SymbolTable::lookupSymbolIn(
               module, getPMEInstanceName(full, position, charge, force,
                                          order)) != nullptr;
  };
  // The functions of the tiles of an edge (D282), which do not
  // depend on the cell: shared by both cells.
  std::string edge = std::to_string(tiles);
  auto hasTiles = [&]() {
    if (!tiles)
      return true;
    auto named = [&](StringRef name) {
      return SymbolTable::lookupSymbolIn(
                 module, getPMEInstanceName(name, position, charge, force,
                                            order)) != nullptr;
    };
    return named("mdrt_gpu_pme_spread_tiles" + edge) &&
           named("mdrt_gpu_pme_bin" + edge + (listed ? "_listed" : ""));
  };
  if (has("mdrt_gpu_pme_spread") &&
      (!potential || has("mdrt_gpu_pme_potential")) &&
      (!listed || has("mdrt_gpu_pme_spread_listed")) && hasTiles())
    return success();
  OwningOpRef<ModuleOp> stages = ModuleOp::create(module.getLoc());
  OpBuilder pmeBuilder(context);
  kernels::DevicePME emitter(pmeBuilder, *stages, position, charge, force, order,
                             launch.getGatherLanes(order));
  if (tilted)
    emitter.emitSplineStages<true>(potential, listed, tiles);
  else
    emitter.emitSplineStages<false>(potential, listed, tiles);
  if (failed(kernels::instantiatePMESymbols(*stages, position, charge,
                                            force, order)))
    return failure();
  // The periodic grid accessors (md_alg.wrap, md_alg.grid_read) are
  // lowered here, not by convert-md-alg-to-gpu: the unrolling and the
  // promotion below fold their arithmetic, and they have no order and no
  // collection for a later pass to transform (D408).
  if (failed(kernels::lowerAlgToSIMT(*stages)))
    return failure();
  unrollSmallLoops(stages->getOperation(), /*limit=*/8);
  // The arrays of the splines, indexed by constants now, become values.
  PassManager promote(context);
  promote.addPass(createSROA());
  promote.addPass(createMem2Reg());
  promote.addPass(createCanonicalizerPass());
  if (failed(promote.run(*stages)))
    return module.emitError()
           << "cannot promote the splines of particle mesh Ewald to values";
  // The canonicalization hoists the constants of the kernels to their
  // functions, where the outlining would make them arguments: a division
  // by 32 became one by an argument, of 64 bits, at twice the time of the
  // spreading (2026-10-01). They go back into the kernels.
  WalkResult sunk = stages->walk([](gpu::LaunchOp launch) {
    return failed(sinkOperationsIntoLaunchOp(
               launch, [](Operation *op) {
                 return isa<arith::ConstantOp>(op);
               }))
               ? WalkResult::interrupt()
               : WalkResult::advance();
  });
  if (sunk.wasInterrupted())
    return module.emitError()
           << "cannot sink the constants of particle mesh Ewald into its "
              "kernels";
  // The functions of the potential at the particles (the fourth result of
  // md.reciprocal), and those of a list of the particles
  // (D262), only where a sum asks for them, so
  // that a module without one is what it was; they may come after the
  // others, for a sum of the same types that was lowered before.
  for (Operation &op : llvm::make_early_inc_range(*stages)) {
    auto function = dyn_cast<func::FuncOp>(&op);
    if (function && SymbolTable::lookupSymbolIn(module, function.getSymName())) {
      op.erase();
      continue;
    }
    op.remove();
    module.push_back(&op);
  }
  return success();
}

LogicalResult Lowering::addProlateKernels(Type position, Type charge,
                                            Type force, int64_t order,
                                            bool listed, int64_t tiles) {
  auto has = [&](StringRef name) {
    return SymbolTable::lookupSymbolIn(
               module,
               getPMEInstanceName(name, position, charge, force, order)) !=
           nullptr;
  };
  std::string edge = std::to_string(tiles);
  if (has("mdrt_gpu_pme_prolate_gather") &&
      (!listed || has("mdrt_gpu_pme_prolate_gather_listed")) &&
      (!tiles || has("mdrt_gpu_pme_prolate_spread_tiles" + edge)))
    return success();
  OwningOpRef<ModuleOp> stages = ModuleOp::create(module.getLoc());
  OpBuilder pmeBuilder(context);
  kernels::DevicePME emitter(pmeBuilder, *stages, position, charge, force, order,
                             launch.getGatherLanes(order));
  emitter.emitProlate(listed, tiles);
  if (failed(kernels::instantiatePMESymbols(*stages, position, charge,
                                            force, order)))
    return failure();
  // The accessors here, as addPMEKernels.
  if (failed(kernels::lowerAlgToSIMT(*stages)))
    return failure();
  // As addPMEKernels: the loops over the points unroll, and the
  // constants go back into the kernels.
  unrollSmallLoops(stages->getOperation(), /*limit=*/8);
  PassManager promote(context);
  promote.addPass(createCanonicalizerPass());
  if (failed(promote.run(*stages)))
    return module.emitError()
           << "cannot canonicalize the kernels of the prolate kernel";
  WalkResult sunk = stages->walk([](gpu::LaunchOp launch) {
    return failed(sinkOperationsIntoLaunchOp(
               launch, [](Operation *op) {
                 return isa<arith::ConstantOp>(op);
               }))
               ? WalkResult::interrupt()
               : WalkResult::advance();
  });
  if (sunk.wasInterrupted())
    return module.emitError()
           << "cannot sink the constants of the prolate kernel into its "
              "kernels";
  // The kernels of a list of the particles (D262) only where a sum asks
  // for them, as addPMEKernels.
  for (Operation &op : llvm::make_early_inc_range(*stages)) {
    auto function = dyn_cast<func::FuncOp>(&op);
    if (function && SymbolTable::lookupSymbolIn(module, function.getSymName())) {
      op.erase();
      continue;
    }
    op.remove();
    module.push_back(&op);
  }
  return success();
}

/// The bricks of the spreading (D108), the scratch after the factors of
/// the influence function where the grid is in f32; the bins of the tiles
/// (D282), in i32, come after them where the sum has `tiles`.
static Value getBricks(md_exec::ReciprocalOp op) {
  if (op.getScratch().size() <= 6)
    return Value();
  Value bricks = op.getScratch()[6];
  if (cast<MemRefType>(bricks.getType()).getElementType().isInteger(32))
    return Value();
  return bricks;
}

/// The points of an edge of a bin of the tiles of `op`
/// (`scatter(tile(E))`, D282, D285), or 0.
static int64_t getTileEdge(md_exec::ReciprocalOp op) {
  md_exec::ScatterAttr scatter = op.getScatterAttr();
  return scatter && scatter.isTile() ? scatter.getEdge() : 0;
}

/// The bins of the spreading into tiles (D282): the last scratch
/// of a sum with `tiles`.
static Value getBins(md_exec::ReciprocalOp op) {
  if (!getTileEdge(op) || op.getScratch().empty())
    return Value();
  Value bins = op.getScratch().back();
  if (!cast<MemRefType>(bins.getType()).getElementType().isInteger(32))
    return Value();
  return bins;
}

LogicalResult Lowering::lowerLinearTransform(md_exec::LinearTransformOp op) {
  if (!isDeviceType(op.getInput().getType()) ||
      !isDeviceType(op.getOut().getType()))
    return op->emitOpError()
           << "expected buffers on the device; run 'md-exec-assign-storage' "
              "with 'memory=device'";
  OpBuilder builder(op);
  Location loc = op.getLoc();
  Type buffer = op.getInput().getType();
  Type wide = builder.getI64Type();
  bool narrow = cast<MemRefType>(buffer).getElementType().isF32();
  std::string name = "mdrtCudaFFT";
  name += op.getDirection() == "forward" ? "Forward3D" : "Backward3D";
  if (narrow)
    name += "F32";
  auto type = builder.getFunctionType({buffer, buffer, wide, wide, wide}, {});
  func::FuncOp function = getOrDeclare(name, type);
  function->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
  SmallVector<Value> operands{op.getInput(), op.getOut()};
  for (int64_t n : op.getGrid())
    operands.push_back(arith::ConstantOp::create(
        builder, loc, wide, builder.getI64IntegerAttr(n)));
  func::CallOp::create(builder, loc, function, operands);
  return success();
}

// Record each distinct resolved plan once. Both the log and the manifest
// consume this record after lowering, including paths that kept cuFFT.
static void recordFFTPlan(ModuleOp module, md_exec::ReciprocalOp op,
                          StringRef reason, func::FuncOp generated = {}) {
  auto requested = op->getAttrOfType<StringAttr>("md_exec.fft_requested");
  if (!requested)
    return;
  Builder b(module.getContext());
  NamedAttrList fields;
  auto text = [&](StringRef key, StringRef value) {
    fields.set(key, b.getStringAttr(value));
  };
  text("category", "rule");
  text("requested",
       requested.getValue() == "auto-cufft" ? "auto" : requested.getValue());
  text("backend", generated ? "axis" : "cufft");
  text("reason", reason);
  text("evaluation", op.getEnergy().use_empty() && op.getVirial().use_empty()
                         ? "forces"
                         : "observed");
  fields.set("grid", b.getDenseI64ArrayAttr(op.getGrid()));
  if (generated) {
    text("twiddles",
         cast<MemRefType>(op.getScratch()[1].getType()).getElementType().isF64()
             ? "f64 butterfly constants and cross phases"
             : "f64-rounded butterfly constants, f32 SFU cross phases");
    text("influence", op.getProlate()
                          ? "prolate radial spectrum and window deconvolution"
                      : isTriclinic(op.getCellMutable().get())
                          ? "axis tables and triclinic Gaussian"
                          : "prepared axis tables");
    generated.walk([&](gpu::LaunchOp launch) {
      if (auto stage = launch->getAttrOfType<StringAttr>("mdir.fft_stage"))
        fields.set(stage.getValue(), launch->getAttr("mdir.fft_layout"));
    });
  }
  SmallVector<Attribute> plans;
  if (auto existing = module->getAttrOfType<ArrayAttr>(kAxisFFTPlans))
    llvm::append_range(plans, existing);
  Attribute entry = fields.getDictionary(b.getContext());
  if (!llvm::is_contained(plans, entry)) {
    plans.push_back(entry);
    module->setAttr(kAxisFFTPlans, b.getArrayAttr(plans));
  }
}

Value Lowering::tablesStale(OpBuilder &builder, Location loc, Value tables,
                           ArrayRef<Value> inputs) {
  Type wide = builder.getI64Type();
  Value &memory = tablesInputs[tables];
  if (!memory) {
    // Where the function begins, with no computation yet: each call of the
    // function computes the tables at its first evaluation.
    Block &entry = current.getBody().front();
    OpBuilder start(&entry, entry.begin());
    memory = memref::AllocaOp::create(
        start, loc,
        MemRefType::get({static_cast<int64_t>(inputs.size()) + 1}, wide));
    memref::StoreOp::create(
        start, loc,
        arith::ConstantOp::create(start, loc, wide, start.getI64IntegerAttr(0)),
        memory, ValueRange{createIndex(start, loc, 0)});
  }
  if (cast<MemRefType>(memory.getType()).getNumElements() !=
      static_cast<int64_t>(inputs.size()) + 1)
    return arith::ConstantOp::create(builder, loc, builder.getBoolAttr(true));
  Value same = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::ne,
      memref::LoadOp::create(builder, loc, memory,
                             ValueRange{createIndex(builder, loc, 0)}),
      arith::ConstantOp::create(builder, loc, wide,
                                builder.getI64IntegerAttr(0)));
  for (auto [i, input] : llvm::enumerate(inputs)) {
    Value last = memref::LoadOp::create(
        builder, loc, memory, ValueRange{createIndex(builder, loc, i + 1)});
    same = arith::AndIOp::create(
        builder, loc, same,
        arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq, last,
                              input));
  }
  return arith::XOrIOp::create(
      builder, loc, same,
      arith::ConstantOp::create(builder, loc, builder.getBoolAttr(true)));
}

void Lowering::recordTables(OpBuilder &builder, Location loc, Value tables,
                            ArrayRef<Value> inputs) {
  Value memory = tablesInputs.lookup(tables);
  if (!memory || cast<MemRefType>(memory.getType()).getNumElements() !=
                     static_cast<int64_t>(inputs.size()) + 1)
    return;
  for (auto [i, input] : llvm::enumerate(inputs))
    memref::StoreOp::create(builder, loc, input, memory,
                            ValueRange{createIndex(builder, loc, i + 1)});
  memref::StoreOp::create(
      builder, loc,
      arith::ConstantOp::create(builder, loc, builder.getI64Type(),
                                builder.getI64IntegerAttr(1)),
      memory, ValueRange{createIndex(builder, loc, 0)});
}

LogicalResult Lowering::lowerReciprocal(md_exec::ReciprocalOp op) {
  if (!op.isStorageForm() || !isDeviceType(op.getPositions().getType()))
    return op->emitOpError()
           << "expected the storage form with the buffers on the device; "
              "run 'md-exec-assign-storage' with 'memory=device'";
  Location loc = op.getLoc();
  OpBuilder builder(op);
  Value positions = op.getPositions(), charges = op.getCharges();
  Value forces = op.getOut();
  auto elementOf = [](Value buffer) {
    return cast<MemRefType>(buffer.getType()).getElementType();
  };
  Type position = elementOf(positions), charge = elementOf(charges),
       force = elementOf(forces);
  // A triclinic cell takes the kernels of its own where they depend on the
  // cell (docs/triclinic.md).
  bool tilted = isTriclinic(op.getCellMutable().get());
  // Influence "P3M" factors over the edges of a rectangular cell alone
  // (D304; #475): neither its tables nor either product has a triclinic
  // form, so a module that reaches here with one is refused, in a release
  // build too.
  if (op.getP3m() && tilted)
    return op->emitOpError()
           << "'p3m' takes a rectangular cell; this cell is triclinic";
  // The listed particles alone (D262); the
  // potential at the particles takes every particle.
  Value listed = op.getPotential() ? Value() : op.getListed();
  // The spreading adds in an order that the threads decide unless its
  // stated algebra is `fixed_order` (the deterministic mode): then its charges
  // are added in fixed point, exact in any order (D70, D84,
  // D301).
  bool fixedPoint =
      md_exec::algebra::getAlgebra(op, 0) == md_exec::Algebra::FixedOrder;
  // The spreading into tiles (D282): where the preconditions of
  // md-exec-choose-scatter hold, checked here with its functions
  // (Scatter.h, D285); never where the spreading is `fixed_order` (the
  // deterministic mode), whose grid is in fixed point (D70, D84).
  int64_t tiles = getTileEdge(op);
  Value bins = getBins(op);
  if (tiles) {
    if (md_exec::scatter::Refusal refused =
            md_exec::scatter::checkTile(op, tiles, launch.blockMemoryBytes))
      return op->emitOpError()
             << "takes the strategy 'tile', whose precondition does not "
                "hold: "
             << *refused;
    if (!bins)
      return op->emitOpError() << "has tiles but no buffer of the bins";
  }
  if (failed(addPMEKernels(position, charge, force, op.getOrder(), tilted,
                             op.getPotential(), static_cast<bool>(listed),
                             tiles)))
    return failure();
  // The kernels that do not depend on the cell, which a triclinic cell
  // shares: the conversion from fixed point, the bricks, the binning and
  // the tiles.
  auto instance = [&](StringRef name) {
    bool own = tilted && name != "mdrt_gpu_pme_real" &&
               name != "mdrt_gpu_pme_prolate_coefficients" &&
               !name.starts_with("mdrt_gpu_pme_prolate_spread") &&
               name != "mdrt_gpu_pme_spread_bricks" &&
               name != "mdrt_gpu_pme_spread_bricks_listed" &&
               !name.starts_with("mdrt_gpu_pme_bin") &&
               !name.starts_with("mdrt_gpu_pme_spread_tiles");
    std::string full = own ? (name + "_triclinic").str() : name.str();
    return cast<func::FuncOp>(SymbolTable::lookupSymbolIn(
        module,
        getPMEInstanceName(full, position, charge, force, op.getOrder())));
  };

  ArrayRef<int64_t> grid = op.getGrid();
  Value k1 = createIndex(builder, loc, grid[0]);
  Value k2 = createIndex(builder, loc, grid[1]);
  Value k3 = createIndex(builder, loc, grid[2]);
  Value order = createIndex(builder, loc, op.getOrder());
  Value beta = arith::ConstantOp::create(
      builder, loc, builder.getF64FloatAttr(op.getBeta().convertToDouble()));
  Value coulomb = arith::ConstantOp::create(
      builder, loc,
      builder.getF64FloatAttr(op.getCoulomb().convertToDouble()));
  // The cell is the vector of its edge lengths by now.
  Value box = op.getCellMutable().get();
  Value fixed = op.getScratch()[0], real = op.getScratch()[1],
        complex = op.getScratch()[2], rows = op.getScratch()[3];
  // Splines of order 4 in f32 use the particle weights for gathering
  // whether their spreading takes tiles or bricks (D85, D108, D282).
  Value weights = op.getScratch().size() > 4 ? op.getScratch()[4] : Value();
  Value bricks = getBricks(op);
  // The potential at the particles (the fourth result of md.reciprocal)
  // has the kernel of its own, which takes no weights.
  bool narrowGrid = cast<MemRefType>(real.getType()).getElementType().isF32();
  bool usesWeights = !fixedPoint && op.getOrder() == 4 && narrowGrid &&
                     !op.getPotential() && (tiles || bricks);
  if (usesWeights && !weights)
    return op->emitOpError()
           << "needs particle weights for f32 order-4 gathering";

  // Marked, the sum runs on a second stream, beside the ops up to its join
  // (md_exec.join, D87). All the work that it issues goes there, and none
  // of it allocates or frees memory: the runtime hands a block that is
  // freed to the next allocation without waiting, as work that runs in
  // the order in which it was issued may.
  bool side = op->hasAttr(md_exec::kSideAttrName);
  func::CallOp begin;
  if (side)
    begin = func::CallOp::create(
        builder, loc,
        getOrDeclare("mdrtSideBegin", builder.getFunctionType({}, {})),
        ValueRange());
  // Both prolate assignments use the radial influence kernels.
  if (op.getProlate()) {
    if (failed(addProlateKernels(position, charge, force, op.getOrder(),
                                   static_cast<bool>(listed), tiles)))
      return failure();
  }
  if (op.getScratch().size() <= 5)
    return op->emitOpError()
           << "expected a buffer for the factors of the influence function";
  Value tables = op.getScratch()[5];
  // The tables depend on the cell, the splitting parameter, the Coulomb
  // constant, the grid, and the moduli of the window alone; an evaluation
  // computes them only when these differ from those of the last computation
  // into the same buffer (D485): at a fixed cell,
  // once per call of the program. Graph replay of TOWERS steps (D439,
  // D450) captures the host's decisions once, so a module made for it
  // computes them at every evaluation, as before.
  bool radial = op.getProlate();
  bool prolateWindow = radial && !op.getSplineAssignment();
  // The sum of the dispersion multiplies by an influence function of its
  // own (D162); it spreads and gathers as the Coulomb sum does.
  std::string kind = op.getDispersion() ? "_dispersion" : "";
  // Influence "P3M" (D304) takes tables and a product with the
  // virial of its own; its tables give `scale` eq. 2.28 as they are.
  std::string tabled = op.getP3m() ? "_p3m" : kind;
  std::string tableKernel = prolateWindow ? "mdrt_gpu_pme_prolate_tables"
                            : radial      ? "mdrt_gpu_pme_radial_spline_tables"
                                          : "mdrt_gpu_pme_tables" + tabled;
  Value staleTables;
  SmallVector<Value> tableInputs;
  if (!module->hasAttr("mdir.towers_dt")) {
    Type wide = builder.getI64Type();
    auto word = [&](int64_t value) -> Value {
      return arith::ConstantOp::create(builder, loc, wide,
                                       builder.getI64IntegerAttr(value));
    };
    // The kernels that write the buffer, by name, and the constants.
    std::string writers = getPMEInstanceName(
        (tableKernel + (tilted ? "_triclinic" : "") +
         (prolateWindow ? "+coefficients" : "")),
        position, charge, force, op.getOrder());
    tableInputs.push_back(
        word(static_cast<int64_t>(llvm::xxh3_64bits(writers))));
    tableInputs.push_back(word(static_cast<int64_t>(
        op.getBeta().bitcastToAPInt().getZExtValue())));
    tableInputs.push_back(word(static_cast<int64_t>(
        op.getCoulomb().bitcastToAPInt().getZExtValue())));
    for (int64_t points : grid)
      tableInputs.push_back(word(points));
    Value moduli = memref::ExtractAlignedPointerAsIndexOp::create(
        builder, loc, op.getModuli());
    tableInputs.push_back(arith::IndexCastOp::create(builder, loc, wide, moduli));
    auto cell = cast<VectorType>(box.getType());
    for (int64_t i = 0; i != cell.getNumElements(); ++i)
      tableInputs.push_back(arith::BitcastOp::create(
          builder, loc, wide, vector::ExtractOp::create(builder, loc, box, i)));
    staleTables = tablesStale(builder, loc, tables, tableInputs);
  }
  // Emits `emit` where the tables are computed: under the test above.
  auto computeTables = [&](llvm::function_ref<void()> emit, bool last) {
    if (!staleTables) {
      emit();
      return;
    }
    auto gate = scf::IfOp::create(builder, loc, staleTables,
                                  /*withElseRegion=*/false);
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(gate.thenYield());
    emit();
    if (last)
      recordTables(builder, loc, tables, tableInputs);
  };
  // The charges in fixed point where the spreading is `fixed_order` (the
  // deterministic mode), then converted;
  // by default with floating-point atomics, straight to the grid (D84).
  // With a list, the gathering stores the forces of the listed particles
  // and a force of zero at each of the others.
  // Into tiles: the places of every particle (the weights kernel, for the
  // gathering of order 4 as well), the binning of the particles or of the
  // entries of the list, and the tiles.
  std::string edge = std::to_string(tiles);
  if (prolateWindow) {
    computeTables(
        [&] {
          func::CallOp::create(builder, loc,
                               instance("mdrt_gpu_pme_prolate_coefficients"),
                               ValueRange{op.getModuli(), tables, k1, k2, k3});
        },
        /*last=*/false);
    func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_prolate_places"),
                         ValueRange{positions, box, weights, k1, k2, k3});
    // The list follows the charges in the kernels that take it.
    auto withList = [&](ValueRange values) {
      SmallVector<Value> operands(values);
      if (listed)
        operands.insert(operands.begin() + 1, listed);
      return operands;
    };
    std::string spreadTag = listed ? "_listed" : "";
    // Into tiles (D282): the bins of the PME emitter from the weights,
    // then the window into the tiles.
    if (tiles) {
      func::CallOp::create(
          builder, loc, instance("mdrt_gpu_pme_bin" + edge + spreadTag),
          withList({charges, weights, bins, real, k1, k2, k3}));
      func::CallOp::create(
          builder, loc, instance("mdrt_gpu_pme_prolate_spread_tiles" + edge),
          ValueRange{charges, weights, tables, bins, real, k1, k2, k3});
    } else if (fixedPoint || !bricks) {
      func::CallOp::create(
          builder, loc,
          instance("mdrt_gpu_pme_prolate_spread_fixed" + spreadTag),
          withList({charges, weights, tables, fixed, k1, k2, k3}));
      func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_real"),
                           ValueRange{fixed, real});
    } else {
      func::CallOp::create(
          builder, loc,
          instance("mdrt_gpu_pme_prolate_spread_bricks" + spreadTag),
          withList({charges, weights, tables, bricks, real, k1, k2, k3}));
    }
  } else if (tiles) {
    func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_weights"),
                         ValueRange{positions, box, weights, k1, k2, k3});
    SmallVector<Value> binned = {charges};
    if (listed)
      binned.push_back(listed);
    binned.append({weights, bins, real, k1, k2, k3});
    func::CallOp::create(
        builder, loc,
        instance("mdrt_gpu_pme_bin" + edge + (listed ? "_listed" : "")),
        binned);
    func::CallOp::create(builder, loc,
                         instance("mdrt_gpu_pme_spread_tiles" + edge),
                         ValueRange{charges, weights, bins, real, k1, k2, k3});
  } else if (listed && fixedPoint) {
    func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_spread_listed"),
                         ValueRange{positions, charges, listed, box, fixed, k1,
                                    k2, k3, order});
    func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_real"),
                         ValueRange{fixed, real});
  } else if (listed && usesWeights) {
    // The weights of every particle, for a gathering of every particle as
    // well as of the listed ones.
    func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_weights"),
                         ValueRange{positions, box, weights, k1, k2, k3});
    func::CallOp::create(builder, loc,
                         instance("mdrt_gpu_pme_spread_bricks_listed"),
                         ValueRange{positions, charges, listed, weights,
                                    bricks, real, k1, k2, k3});
  } else if (listed) {
    func::CallOp::create(builder, loc,
                         instance("mdrt_gpu_pme_spread_float_listed"),
                         ValueRange{positions, charges, listed, box, real, k1,
                                    k2, k3, order});
  } else if (fixedPoint) {
    func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_spread"),
                         ValueRange{positions, charges, box, fixed, k1, k2,
                                    k3, order});
    func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_real"),
                         ValueRange{fixed, real});
  } else if (usesWeights) {
    // The weights of the particles once, then the charges into bricks of
    // the grid and the bricks into the grid (PMESpreadBricks.cpp).
    func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_weights"),
                         ValueRange{positions, box, weights, k1, k2, k3});
    func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_spread_bricks"),
                         ValueRange{positions, charges, weights, bricks, real,
                                    k1, k2, k3});
  } else {
    func::CallOp::create(builder, loc,
                         instance("mdrt_gpu_pme_spread_float"),
                         ValueRange{positions, charges, box, real, k1, k2, k3,
                                    order});
  }
  // Without its energy and virial, a step only scales the transform, and
  // the host need not wait for the sums of the rows.
  // The factors of the influence function along the edges first (D104).
  func::CallOp convolve;
  auto pitch = op->getAttrOfType<IntegerAttr>("md_exec.fft_pitch");
  bool forceOnly = op.getEnergy().use_empty() && op.getVirial().use_empty();
  StringRef fallback;
  auto requested = op->getAttrOfType<StringAttr>("md_exec.fft_requested");
  StringRef request = requested ? requested.getValue() : StringRef();
  if (!supportsAxisFFT(grid))
    fallback = "unsupported axis length";
  else if (request == "off")
    fallback = "cuFFT requested";
  else if (fixedPoint)
    fallback = "fixed-order evaluation";
  else if (request == "auto-cufft")
    fallback = radial ? "no qualified timing for this prolate target or split"
               : op.getP3m()
                   ? "P3M AUTO requires sm_89 and mixed precision"
                   : "Gaussian AUTO requires sm_89 and mixed precision";
  else if (!position.isF64())
    fallback = "requires f64 positions";
  else if (!radial && op.getOrder() != 4)
    fallback = "unqualified spline order";
  else if (op.getDispersion())
    fallback = "dispersion sum";
  else if (radial && request != "on" && tilted && !isFoldingFFTMesh(grid))
    fallback = "unqualified triclinic mesh";
  else if (radial && request == "auto" && !tilted && isFoldingFFTMesh(grid))
    fallback = "no qualified prolate axis timing for this mesh";
  else if (op.getPotential())
    fallback = "charge derivative";
  else if (op->hasAttr("md_exec.fft_measured_cufft"))
    fallback = "axis did not win both whole-step timings";
  else if (!radial && request == "auto" && !inGaussianAxisFFTRange(grid))
    fallback = op.getP3m() ? kP3MAxisFFTOutsideRange
                           : kGaussianAxisFFTOutsideRange;
  else if (!pitch || pitch.getInt() != axisFFTPitch(grid[2]))
    fallback = radial      ? "no qualified prolate axis timing for this mesh"
               : op.getP3m() ? "no qualified P3M axis timing for this mesh"
                             : "no qualified Gaussian axis timing for this mesh";
  else if (!forceOnly && (grid[2] / 2 + 8) / 8 > grid[0])
    fallback = "insufficient block partial storage";
  if (fallback.empty()) {
    computeTables(
        [&] {
          func::CallOp::create(builder, loc, instance(tableKernel),
                               ValueRange{op.getModuli(), tables, box, beta,
                                          coulomb, k1, k2, k3});
        },
        /*last=*/true);
    std::string name = "mdrt_gpu_pme_axis_fft_" + std::to_string(grid[0]) +
                       "x" + std::to_string(grid[1]) + "x" +
                       std::to_string(grid[2]);
    if (radial)
      name += "_prolate";
    if (op.getP3m())
      name += "_p3m";
    if (!narrowGrid)
      name += "_f64";
    if (tilted)
      name += "_triclinic";
    if (!forceOnly)
      name += "_observed";
    auto fn = module.lookupSymbol<func::FuncOp>(name);
    if (!fn) {
      OpBuilder stages(module.getContext());
      DevicePME emitter(stages, module, position, charge, force, op.getOrder(),
                        32);
      fn = emitter.emitAxisFFT(name, grid, pitch.getInt(), !forceOnly, tilted,
                               radial, op.getP3m());
    }
    StringRef reason = "supported mixed-radix mesh";
    if (request == "auto") {
      if (radial)
        reason = tilted ? "qualified triclinic prolate folding mesh"
                        : "prolate axis faster in both timing orders";
      else
        reason = op.getP3m() ? kP3MAxisFFTRange : kGaussianAxisFFTRange;
    }
    recordFFTPlan(module, op, reason, fn);
    SmallVector<Value> args{real, complex, tables};
    if (!forceOnly)
      args.push_back(rows);
    if (!radial && (!forceOnly || tilted))
      args.push_back(beta);
    if (tilted)
      args.push_back(box);
    auto call = func::CallOp::create(builder, loc, fn, args);
    if (!forceOnly)
      convolve = call;
  } else {
    recordFFTPlan(module, op, fallback);
    Type wide = builder.getI64Type();
    SmallVector<Value> sizes;
    for (int64_t points : grid)
      sizes.push_back(arith::ConstantOp::create(
          builder, loc, wide, builder.getI64IntegerAttr(points)));
    Type buffer = real.getType();
    FunctionType transform =
        builder.getFunctionType({buffer, buffer, wide, wide, wide}, {});
    // The transforms of cuFFT in the type of the grid.
    bool narrow = cast<MemRefType>(buffer).getElementType().isF32();
    func::FuncOp forward = getOrDeclare(
        narrow ? "mdrtCudaFFTForward3DF32" : "mdrtCudaFFTForward3D", transform);
    func::FuncOp backward = getOrDeclare(
        narrow ? "mdrtCudaFFTBackward3DF32" : "mdrtCudaFFTBackward3D",
        transform);
    for (func::FuncOp function : {forward, backward})
      function->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
    func::CallOp::create(builder, loc, forward,
                         ValueRange{real, complex, sizes[0], sizes[1], sizes[2]});
    computeTables(
        [&] {
          func::CallOp::create(builder, loc, instance(tableKernel),
                               ValueRange{op.getModuli(), tables, box, beta,
                                          coulomb, k1, k2, k3});
        },
        /*last=*/true);
    bool fuse = false;
#ifdef MDIR_PME_CALLBACK
    // The callback indexes three table rows per axis with unsigned offsets.
    // cuFFT requires every prime factor of each dimension to be < 127.
    auto supportsCallback = [](int64_t n) {
      if (n > UINT32_MAX / 3)
        return false;
      for (int factor = 2; factor < 127 && n > 1; ++factor)
        while (n % factor == 0)
          n /= factor;
      return n == 1;
    };
    // A charge derivative can have a separate potential sum at these positions.
    fuse = !radial && forceOnly && narrow && position.isF64() && !tilted &&
           !op.getDispersion() && llvm::all_of(grid, supportsCallback) &&
           grid[0] <= UINT32_MAX / grid[1] / (grid[2] / 2 + 1) &&
           llvm::none_of(op->getBlock()->getOps<md_exec::ReciprocalOp>(),
                         [&](auto sum) {
                           return sum.getPotential() &&
                                  sum.getPositions() == positions;
                         });
#endif
    if (fuse) {
      auto inverse = getOrDeclare(
          "mdrtCudaFFTGaussianBackwardF32",
          builder.getFunctionType({buffer, buffer, buffer, wide, wide, wide}, {}));
      inverse->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
      func::CallOp::create(
          builder, loc, inverse,
          ValueRange{complex, real, tables, sizes[0], sizes[1], sizes[2]});
    } else {
      if (forceOnly)
        func::CallOp::create(builder, loc, instance(radial ? "mdrt_gpu_pme_prolate_scale"
                                                  : "mdrt_gpu_pme_scale" + kind),
                             ValueRange{complex, tables, box, beta, coulomb, k1,
                                        k2, k3});
      else
        convolve = func::CallOp::create(
            builder, loc, instance(radial ? "mdrt_gpu_pme_prolate_convolve"
                                          : "mdrt_gpu_pme_convolve" + tabled),
            ValueRange{complex, tables, rows, box, beta, coulomb, k1, k2, k3});
      func::CallOp::create(builder, loc, backward,
                           ValueRange{complex, real, sizes[0], sizes[1], sizes[2]});
    }
  }
  // The gathering takes the places of the particles from the weights
  // where it has them (D102). With a list, it takes the listed particles,
  // or with `gather_all` every particle, as without a list: there most
  // particles are listed, and the others share the points of the grid of
  // their neighbors in a warp (D262).
  if (op.getGatherAll())
    listed = Value();
  if (prolateWindow) {
    SmallVector<Value> operands{charges};
    if (listed)
      operands.push_back(listed);
    operands.append({weights, tables, real, box, k1, k2, k3, forces});
    func::CallOp::create(
        builder, loc,
        instance(op.getPotential() ? "mdrt_gpu_pme_prolate_potential"
                 : listed          ? "mdrt_gpu_pme_prolate_gather_listed"
                                   : "mdrt_gpu_pme_prolate_gather"),
        operands);
  } else if (listed && usesWeights)
    func::CallOp::create(builder, loc,
                         instance("mdrt_gpu_pme_gather_weights_listed"),
                         ValueRange{positions, charges, listed, real, box,
                                    weights, k1, k2, k3, forces});
  else if (listed)
    func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_gather_listed"),
                         ValueRange{positions, charges, listed, real, box, k1,
                                    k2, k3, order, forces});
  else if (usesWeights)
    func::CallOp::create(builder, loc, instance("mdrt_gpu_pme_gather_weights"),
                         ValueRange{positions, charges, real, box, weights,
                                    k1, k2, k3, forces});
  else
    func::CallOp::create(builder, loc,
                         instance(op.getPotential() ? "mdrt_gpu_pme_potential"
                                                    : "mdrt_gpu_pme_gather"),
                         ValueRange{positions, charges, real, box, k1, k2, k3,
                                    order, forces});
  if (side) {
    auto end = func::CallOp::create(
        builder, loc,
        getOrDeclare("mdrtSideEnd", builder.getFunctionType({}, {})),
        ValueRange());
    for (Operation *issued = begin->getNextNode(); issued != end;
         issued = issued->getNextNode())
      if (allocates(issued))
        return op->emitOpError()
               << "allocates or frees memory on a second stream";
  }
  if (convolve) {
    op.getEnergy().replaceAllUsesWith(convolve.getResult(0));
    op.getVirial().replaceAllUsesWith(convolve.getResult(1));
  }
  return success();
}

/// The functions of the runtime without a body here that allocate and free
/// nothing with the allocator of the runtime: the transforms of cuFFT,
/// whose plans hold their work areas (runtime/mdrt_cuda.c).
static bool isAuditedNotToAllocate(StringRef name) {
  return name == "mdrtCudaFFTForward3D" || name == "mdrtCudaFFTBackward3D" ||
         name == "mdrtCudaFFTForward3DF32" ||
         name == "mdrtCudaFFTBackward3DF32" ||
         name == "mdrtCudaFFTGaussianBackwardF32";
}

bool Lowering::allocates(Operation *op) {
  DenseSet<Operation *> seen;
  SmallVector<Operation *> pending = {op};
  while (!pending.empty()) {
    Operation *next = pending.pop_back_val();
    if (!seen.insert(next).second)
      continue;
    WalkResult result = next->walk([&](Operation *nested) {
      // Memory of the host comes from malloc, which orders nothing on the
      // device.
      if (isa<gpu::AllocOp, gpu::DeallocOp>(nested))
        return WalkResult::interrupt();
      if (auto alloc = dyn_cast<memref::AllocOp>(nested))
        if (alloc.getType().getMemorySpace())
          return WalkResult::interrupt();
      if (auto dealloc = dyn_cast<memref::DeallocOp>(nested))
        if (dealloc.getMemref().getType().getMemorySpace())
          return WalkResult::interrupt();
      auto call = dyn_cast<func::CallOp>(nested);
      if (!call)
        return WalkResult::advance();
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          module, call.getCalleeAttr());
      if (!callee)
        return WalkResult::interrupt();
      if (callee.isExternal())
        return isAuditedNotToAllocate(callee.getName())
                   ? WalkResult::advance()
                   : WalkResult::interrupt();
      pending.push_back(callee);
      return WalkResult::advance();
    });
    if (result.wasInterrupted())
      return true;
  }
  return false;
}

LogicalResult Lowering::getNeighbors(Operation *op, Value structure,
                                     Neighbors &storage) {
  auto found = neighbors.find(structure);
  if (found == neighbors.end())
    return op->emitOpError()
           << "the neighbor structure has no storage; only the result of "
              "'md_exec.empty_neighbors' in the storage form, in the same "
              "function, is supported";
  storage = found->second;
  return success();
}

/// Whether the structure `value` reaches `md_exec.build_edges`, through
/// refreshes and the arguments and results of loops.
static bool feedsEdges(Value value) {
  SmallVector<Value> pending = {value};
  llvm::DenseSet<Value> seen;
  while (!pending.empty()) {
    Value next = pending.pop_back_val();
    if (!seen.insert(next).second)
      continue;
    for (OpOperand &use : next.getUses()) {
      Operation *user = use.getOwner();
      if (isa<md_exec::BuildEdgesOp>(user))
        return true;
      // A loop of batched stages runs over the slots (D293).
      if (isa<md_exec::PairForOp>(user) && appliesBatchedStage(user))
        return true;
      if (auto refresh = dyn_cast<md_exec::RefreshNeighborsOp>(user))
        pending.push_back(refresh.getResult());
      if (auto loop = dyn_cast<scf::ForOp>(user)) {
        if (use.getOperandNumber() >= loop.getNumControlOperands()) {
          unsigned index = use.getOperandNumber() - loop.getNumControlOperands();
          pending.push_back(loop.getRegionIterArgs()[index]);
          pending.push_back(loop.getResult(index));
        }
      }
      if (auto yield = dyn_cast<scf::YieldOp>(user))
        if (auto loop = dyn_cast<scf::ForOp>(yield->getParentOp())) {
          pending.push_back(loop.getResult(use.getOperandNumber()));
          pending.push_back(
              loop.getRegionIterArgs()[use.getOperandNumber()]);
        }
    }
  }
  return false;
}

void Lowering::lowerEmptyNeighbors(md_exec::EmptyNeighborsOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);
  Type narrow = builder.getI32Type();
  auto positions = cast<MemRefType>(*op.getPositions());

  Neighbors structure;
  structure.size = op.getSize();
  if (module->hasAttr("mdir.towers_grid")) {
    structure.builds = memref::AllocaOp::create(builder,loc,MemRefType::get({},builder.getI64Type()));
    memref::StoreOp::create(builder,loc,createZero(builder,loc,builder.getI64Type()),structure.builds,ValueRange{});
    neighbors[op.getResult()] = structure;
    return;
  }
  structure.width = createIndex(builder, loc, op.getWidth());
  if (op.getKind() == md_exec::NeighborKind::Groups) {
    // Groups of 16 (D89). The runtime holds the buffers, sized from an
    // estimate, and makes them larger when a build finds them too small
    // (emitGroupsBuild). The compact order leaves at most 63 places of a
    // chunk empty, one chunk for each column at most. A list takes blocks
    // of 64 entries as it fills them; it holds the neighbors at later
    // places of the 16 particles of its group, on average half of their
    // union, about as many as a row of the matrix.
    structure.groups = true;
    Type wide = builder.getI64Type();
    // Places for a quarter more than the particles and a chunk. Blocks: one
    // for each group, so that the first build, which counts the blocks it
    // takes even where they do not fit, sizes the pool at a quarter more
    // than it took (emitGroupsBuild, `mdrtGroupsGrow`; D331).
    // The lists hold about as many entries a group as a particle has
    // neighbors within the reach, a few blocks, and a sum over all the
    // groups, which the density fixes, is what the pool needs. The width,
    // from the particle with the most neighbors, gave nearly twice that.
    Value places = arith::AddIOp::create(
        builder, loc,
        arith::AddIOp::create(
            builder, loc, structure.size,
            arith::DivUIOp::create(builder, loc, structure.size,
                                   createIndex(builder, loc, 4))),
        createIndex(builder, loc, 64));
    Value filled = arith::AddIOp::create(
        builder, loc,
        arith::DivUIOp::create(builder, loc, structure.size,
                               createIndex(builder, loc, 16)),
        createIndex(builder, loc, 1));
    Value blocks = filled;
    structure.handle =
        func::CallOp::create(
            builder, loc,
            getOrDeclare(createGroupsName,
                         builder.getFunctionType({wide, wide}, {wide})),
            ValueRange{
                arith::IndexCastOp::create(builder, loc, wide, places),
                arith::IndexCastOp::create(builder, loc, wide, blocks)})
            .getResult(0);
    structure.placeOf = createDeviceBuffer(
        builder, loc, getDeviceType({ShapedType::kDynamic}, narrow),
        ValueRange{structure.size});
    // The places, the longest list, the blocks, the groups whose excluded
    // partners did not fit the memory of a warp (D106), and the positions
    // that are not numbers (D107).
    structure.sizes =
        memref::AllocOp::create(builder, loc, MemRefType::get({5}, narrow));
  } else {
    structure.counts = createDeviceBuffer(
        builder, loc, getDeviceType({ShapedType::kDynamic}, narrow),
        ValueRange{structure.size});
    // The runtime holds the rows, which grow wider when a build finds them
    // too narrow (emitBuild).
    Type wide = builder.getI64Type();
    structure.handle =
        func::CallOp::create(
            builder, loc,
            getOrDeclare(createMatrixName,
                         builder.getFunctionType({wide, wide}, {wide})),
            ValueRange{
                arith::IndexCastOp::create(builder, loc, wide, structure.size),
                arith::IndexCastOp::create(builder, loc, wide,
                                           structure.width)})
            .getResult(0);
    structure.order = createDeviceBuffer(
        builder, loc, getDeviceType({ShapedType::kDynamic}, narrow),
        ValueRange{structure.size});
  }
  structure.reference =
      createDeviceBuffer(builder, loc, positions, ValueRange{structure.size});
  // The test of validity reads the configuration before the first build,
  // and ignores what it finds; it reads zeros, not memory that nothing has
  // written.
  {
    Value reference = structure.reference;
    Type element = positions.getElementType();
    launchOver(builder, loc, structure.size, [&](OpBuilder &body,
                                                 Value particle) {
      Value zero = createZero(body, loc, VectorType::get({3}, element));
      storeElement(body, loc, zero, reference, particle);
    });
  }

  // The state of the structure is on the host.
  structure.box = memref::AllocOp::create(
      builder, loc, MemRefType::get({getCellSize()}, builder.getF64Type()));
  // The configuration and the cell of the last pruning of a dual list
  // (D114). The cell is not a number until then, so that the test of the
  // inner list fails before the first pruning.
  if (structure.groups) {
    structure.prunedReference = createDeviceBuffer(
        builder, loc, positions, ValueRange{structure.size});
    structure.prunedBox = memref::AllocOp::create(
        builder, loc, MemRefType::get({getCellSize()}, builder.getF64Type()));
    Value notNumber = arith::ConstantOp::create(
        builder, loc, builder.getF64Type(),
        builder.getF64FloatAttr(std::numeric_limits<double>::quiet_NaN()));
    for (int64_t c = 0; c < getCellSize(); ++c)
      memref::StoreOp::create(builder, loc, notNumber, structure.prunedBox,
                              ValueRange{createIndex(builder, loc, c)});
    Value pruned = structure.prunedReference;
    Type element = positions.getElementType();
    launchOver(builder, loc, structure.size, [&](OpBuilder &body,
                                                 Value particle) {
      Value zero = createZero(body, loc, VectorType::get({3}, element));
      storeElement(body, loc, zero, pruned, particle);
    });
    structure.prunedNow = memref::AllocOp::create(
        builder, loc, MemRefType::get({}, builder.getI1Type()));
    memref::StoreOp::create(
        builder, loc,
        arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                  builder.getBoolAttr(false)),
        structure.prunedNow, ValueRange{});
  }
  structure.valid = memref::AllocOp::create(
      builder, loc, MemRefType::get({}, builder.getI1Type()));
  structure.builds = memref::AllocOp::create(
      builder, loc, MemRefType::get({}, builder.getI64Type()));
  structure.age = memref::AllocOp::create(
      builder, loc, MemRefType::get({}, builder.getI64Type()));

  Value no = arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                       builder.getBoolAttr(false));
  Value none = arith::ConstantOp::create(builder, loc, builder.getI64Type(),
                                         builder.getI64IntegerAttr(0));
  memref::StoreOp::create(builder, loc, no, structure.valid, ValueRange{});
  memref::StoreOp::create(builder, loc, none, structure.builds, ValueRange{});
  memref::StoreOp::create(builder, loc, none, structure.age, ValueRange{});
  // The slots of the pairs of images, where a matrix gives them
  // (D277).
  if (!structure.groups && feedsEdges(op.getResult())) {
    structure.edges = true;
    structure.edgesHandle =
        func::CallOp::create(
            builder, loc,
            getOrDeclare(createEdgesName,
                         builder.getFunctionType({}, {builder.getI64Type()})),
            ValueRange())
            .getResult(0);
    Value more = arith::AddIOp::create(builder, loc, structure.size,
                                       createIndex(builder, loc, 1));
    structure.edgeCounts = createDeviceBuffer(
        builder, loc, getDeviceType({ShapedType::kDynamic}, narrow),
        ValueRange{structure.size});
    structure.edgeOffsets = createDeviceBuffer(
        builder, loc, getDeviceType({ShapedType::kDynamic}, narrow),
        ValueRange{more});
    structure.hostEdgeCounts = memref::AllocOp::create(
        builder, loc, MemRefType::get({ShapedType::kDynamic}, narrow),
        ValueRange{structure.size});
    structure.hostEdgeOffsets = memref::AllocOp::create(
        builder, loc, MemRefType::get({ShapedType::kDynamic}, narrow),
        ValueRange{more});
    // The copies on the host are freed where the function ends; the
    // buffers of the device go back to the pool with the activation.
    structure.edgeSerial = memref::AllocOp::create(
        builder, loc, MemRefType::get({}, builder.getI64Type()));
    memref::StoreOp::create(
        builder, loc,
        arith::ConstantOp::create(builder, loc, builder.getI64Type(),
                                  builder.getI64IntegerAttr(-1)),
        structure.edgeSerial, ValueRange{});
    freeAtEndOfBlock(op, structure.hostEdgeCounts);
    freeAtEndOfBlock(op, structure.hostEdgeOffsets);
    freeAtEndOfBlock(op, structure.edgeSerial);
  }
  structure.excluded = op.getExcluded();
  neighbors[op.getResult()] = structure;
}

static void emitAtomicAddI32(OpBuilder &b, Location loc, Value buffer,
                             Value index, Value value);

//===----------------------------------------------------------------------===//
// Lists of units (D417, D419)
//===----------------------------------------------------------------------===//

/// The positions that the list `list` is refreshed at: those of a refresh
/// of it, through the values that loops carry (md-exec-reuse-neighbors's
/// form) and the refreshes of refreshes, as feedsEdges walks them.
static Value findSegmentPositions(Value list) {
  SmallVector<Value> pending = {list};
  llvm::DenseSet<Value> seen;
  while (!pending.empty()) {
    Value next = pending.pop_back_val();
    if (!seen.insert(next).second)
      continue;
    for (OpOperand &use : next.getUses()) {
      Operation *user = use.getOwner();
      if (auto refresh = dyn_cast<md_exec::RefreshSegmentedPairsOp>(user))
        return refresh.getPositions();
      if (auto loop = dyn_cast<scf::ForOp>(user)) {
        if (use.getOperandNumber() >= loop.getNumControlOperands()) {
          unsigned index = use.getOperandNumber() - loop.getNumControlOperands();
          pending.push_back(loop.getRegionIterArgs()[index]);
          pending.push_back(loop.getResult(index));
        }
      }
      if (auto yield = dyn_cast<scf::YieldOp>(user))
        if (auto loop = dyn_cast<scf::ForOp>(yield->getParentOp()))
          pending.push_back(loop.getResult(use.getOperandNumber()));
    }
  }
  return Value();
}

/// The state of a list of units. Its units are topology: they are formed
/// once, on the host, from the relations of the kinds and the anchors, and
/// kept on the device. The units of the rest come first, in the order of
/// their particles; then the copies of each taken kind from K - 1 to 0, in
/// the order of the relation. The structure is one of groups (D89), whose
/// runtime buffers take the segments' (GroupsABI.h).
LogicalResult
Lowering::lowerEmptySegmentedPairs(md_exec::EmptySegmentedPairsOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);
  auto type = cast<mdrt::SegmentedPairsType>(op.getResult().getType());
  unsigned K = type.getNumKinds();
  if (K == 0)
    return op.emitOpError()
           << "is a list of units of no taken kind: the rest alone is a "
              "structure of groups ('md_exec.empty_neighbors' with "
              "kind(groups))";
  Type narrow = builder.getI32Type();
  Type wide = builder.getI64Type();
  Value excluded = op.getExcluded();
  Value zero = createIndex(builder, loc, 0);
  Value one = createIndex(builder, loc, 1);
  Value N = memref::DimOp::create(builder, loc, op.getUniverse(), zero);

  // The relations on the host: a program's tuples are there already
  // (D253); a copy is made of those on the device.
  SmallVector<Value> hostCopies;
  auto toHost = [&](Value device) -> Value {
    if (!isDeviceType(device.getType()))
      return device;
    auto deviceType = cast<MemRefType>(device.getType());
    auto hostType =
        MemRefType::get(deviceType.getShape(), deviceType.getElementType());
    SmallVector<Value> sizes;
    for (int64_t d = 0; d < deviceType.getRank(); ++d)
      if (deviceType.isDynamicDim(d))
        sizes.push_back(memref::DimOp::create(
            builder, loc, device, createIndex(builder, loc, d)));
    Value host = memref::AllocOp::create(builder, loc, hostType, sizes);
    createTransfer(builder, loc, host, device);
    hostCopies.push_back(host);
    return host;
  };
  auto release = [&](Value host) {
    if (llvm::is_contained(hostCopies, host))
      memref::DeallocOp::create(builder, loc, host);
  };
  // A relation whose members the program renumbers on the device
  // (`device-tuples`, D257) holds them on the host in the order of the
  // files. They are renumbered here, on the host, by the ids of the order
  // that the device holds, as a renumbering on the host does: the device's
  // renumbered copy is the runtime's to keep and to fill.
  auto relationOnHost = [&](Value relation) -> Value {
    if (deviceTuples)
      if (auto found = deviceTuplesOf.find(relation);
          found != deviceTuplesOf.end() && found->second.ids) {
        Value ids = found->second.ids;
        auto type = cast<MemRefType>(ids.getType());
        Value hostIds = memref::AllocOp::create(
            builder, loc,
            MemRefType::get(type.getShape(), type.getElementType()),
            ValueRange{memref::DimOp::create(builder, loc, ids, zero)});
        createTransfer(builder, loc, hostIds, ids);
        Value members = emitRenumber(builder, loc, relation, hostIds);
        memref::DeallocOp::create(builder, loc, hostIds);
        hostCopies.push_back(members);
        return members;
      }
    return toHost(relation);
  };
  SmallVector<Value> tuples, copies;
  // `copyBase[f]` numbers the copies of kind f after those of the kinds
  // before it, for the check of the exclusions.
  Value takenUnits = zero, takenParticles = zero;
  SmallVector<Value> copyBase;
  for (unsigned f = 0; f < K; ++f) {
    Value relation = op.getKinds()[f];
    Value host = relationOnHost(relation);
    tuples.push_back(host);
    Value c = memref::DimOp::create(builder, loc, relation, zero);
    copies.push_back(c);
    copyBase.push_back(takenUnits);
    takenUnits = arith::AddIOp::create(builder, loc, takenUnits, c);
    Value places = arith::MulIOp::create(
        builder, loc, c,
        createIndex(builder, loc, type.getKind(f).getSize()));
    takenParticles = arith::AddIOp::create(builder, loc, takenParticles,
                                           places);
  }
  // The rest: the particles of no copy of a taken kind (D403's kinds hold
  // each particle once at most).
  Value restCount = arith::SubIOp::create(builder, loc, N, takenParticles);
  Value U = arith::AddIOp::create(builder, loc, restCount, takenUnits);
  auto hostI32 = MemRefType::get({ShapedType::kDynamic}, narrow);
  Value refH = memref::AllocOp::create(builder, loc, hostI32, ValueRange{U});
  Value valueH = memref::AllocOp::create(builder, loc, hostI32, ValueRange{U});
  Value unitOfH = memref::AllocOp::create(builder, loc, hostI32, ValueRange{N});
  Value c0i = arith::ConstantOp::create(builder, loc, narrow,
                                        builder.getI32IntegerAttr(0));
  Value none = arith::ConstantOp::create(builder, loc, narrow,
                                         builder.getI32IntegerAttr(-1));
  auto loop = [&](Value count, ValueRange inits,
                  function_ref<SmallVector<Value>(OpBuilder &, Value,
                                                  ValueRange)>
                      body) {
    return scf::ForOp::create(
               builder, loc, zero, count, one, inits,
               [&](OpBuilder &in, Location, Value i, ValueRange carried) {
                 scf::YieldOp::create(in, loc, body(in, i, carried));
               })
        .getResults();
  };
  // Every particle of the rest until the kinds mark theirs; the copy of a
  // taken kind that holds each particle, for the check of the exclusions.
  Value copyOfH = memref::AllocOp::create(builder, loc, hostI32, ValueRange{N});
  loop(N, {}, [&](OpBuilder &in, Value p, ValueRange) {
    memref::StoreOp::create(in, loc, c0i, unitOfH, ValueRange{p});
    memref::StoreOp::create(in, loc, none, copyOfH, ValueRange{p});
    return SmallVector<Value>{};
  });
  for (unsigned f = 0; f < K; ++f) {
    unsigned size = type.getKind(f).getSize();
    loop(copies[f], {}, [&](OpBuilder &in, Value c, ValueRange) {
      for (unsigned k = 0; k < size; ++k) {
        Value particle = memref::LoadOp::create(
            in, loc, tuples[f], ValueRange{c, createIndex(in, loc, k)});
        Value at = arith::IndexCastOp::create(in, loc, in.getIndexType(),
                                              particle);
        memref::StoreOp::create(in, loc, none, unitOfH, ValueRange{at});
        Value copy = arith::IndexCastOp::create(
            in, loc, narrow, arith::AddIOp::create(in, loc, copyBase[f], c));
        memref::StoreOp::create(in, loc, copy, copyOfH, ValueRange{at});
      }
      return SmallVector<Value>{};
    });
  }
  // The units of the rest, in the order of their particles.
  loop(N, {c0i}, [&](OpBuilder &in, Value p, ValueRange carried) {
    Value mark = memref::LoadOp::create(in, loc, unitOfH, ValueRange{p});
    Value rest = arith::CmpIOp::create(in, loc, arith::CmpIPredicate::eq,
                                       mark, c0i);
    Value p32 = arith::IndexCastOp::create(in, loc, narrow, p);
    auto branch = scf::IfOp::create(in, loc, TypeRange{narrow}, rest,
                                    /*withElseRegion=*/true);
    {
      OpBuilder then = OpBuilder::atBlockEnd(branch.thenBlock());
      Value u = carried[0];
      Value ui = arith::IndexCastOp::create(then, loc, then.getIndexType(), u);
      memref::StoreOp::create(then, loc, u, unitOfH, ValueRange{p});
      memref::StoreOp::create(then, loc, p32, refH, ValueRange{ui});
      memref::StoreOp::create(then, loc, p32, valueH, ValueRange{ui});
      Value next = arith::AddIOp::create(
          then, loc, u,
          arith::ConstantOp::create(then, loc, narrow,
                                    then.getI32IntegerAttr(1)));
      scf::YieldOp::create(then, loc, ValueRange{next});
      OpBuilder otherwise = OpBuilder::atBlockEnd(branch.elseBlock());
      memref::StoreOp::create(otherwise, loc, none, unitOfH, ValueRange{p});
      scf::YieldOp::create(otherwise, loc, ValueRange{carried[0]});
    }
    return SmallVector<Value>{branch.getResult(0)};
  });
  // The anchors of the rest (#799): its reference particle.
  if (Value anchored = op.getAnchored()) {
    Value pairs = relationOnHost(anchored);
    Value count = memref::DimOp::create(builder, loc, anchored, zero);
    loop(count, {}, [&](OpBuilder &in, Value k, ValueRange) {
      Value member = memref::LoadOp::create(
          in, loc, pairs, ValueRange{k, createIndex(in, loc, 0)});
      Value anchor = memref::LoadOp::create(
          in, loc, pairs, ValueRange{k, createIndex(in, loc, 1)});
      Value unit = memref::LoadOp::create(
          in, loc, unitOfH,
          ValueRange{arith::IndexCastOp::create(in, loc, in.getIndexType(),
                                                member)});
      Value rest = arith::CmpIOp::create(in, loc, arith::CmpIPredicate::sge,
                                         unit, c0i);
      scf::IfOp::create(in, loc, rest, [&](OpBuilder &then, Location) {
        memref::StoreOp::create(
            then, loc, anchor, refH,
            ValueRange{arith::IndexCastOp::create(
                then, loc, then.getIndexType(), unit)});
        scf::YieldOp::create(then, loc);
      });
      return SmallVector<Value>{};
    });
    release(pairs);
  }
  // The units of the taken kinds by rank, K - 1 first: the reference
  // particle is the anchor, the first frame atom; the value of `order` is
  // the particle of the copy's place 0, its places being consecutive
  // particles (D446).
  Neighbors structure;
  structure.segmented = std::make_shared<SegmentedState>();
  SegmentedState &units = *structure.segmented;
  units.kinds = K;
  units.type = type;
  units.cutoff = op.getCutoff().convertToDouble();
  units.rankEnd.push_back(restCount);
  double radius = op.getRadius() ? op.getRadius()->convertToDouble() : 0.0;
  units.extents.push_back(radius);
  Value start = restCount;
  for (unsigned r = 1; r <= K; ++r) {
    unsigned f = K - r;
    md::RigidKindAttr kind = type.getKind(f);
    ArrayRef<int64_t> frame = kind.getFrame().asArrayRef();
    units.extents.push_back(kind.getExtent().getValueAsDouble());
    Value first = start;
    unsigned size = kind.getSize();
    Value scattered = loop(copies[f], {zero}, [&](OpBuilder &in, Value c,
                                                 ValueRange carried) {
      Value unit = arith::AddIOp::create(in, loc, first, c);
      // The places of a copy are consecutive particles from that of its
      // place 0, which `order` holds (D446); a copy whose
      // places are not stops the run below.
      Value base = memref::LoadOp::create(
          in, loc, tuples[f], ValueRange{c, createIndex(in, loc, 0)});
      Value apart = arith::ConstantOp::create(in, loc, in.getI1Type(),
                                              in.getBoolAttr(false));
      for (unsigned p = 1; p < size; ++p) {
        Value particle = memref::LoadOp::create(
            in, loc, tuples[f], ValueRange{c, createIndex(in, loc, p)});
        Value expected = arith::AddIOp::create(
            in, loc, base,
            arith::ConstantOp::create(in, loc, narrow,
                                      in.getI32IntegerAttr(p)));
        apart = arith::OrIOp::create(
            in, loc, apart,
            arith::CmpIOp::create(in, loc, arith::CmpIPredicate::ne, particle,
                                  expected));
      }
      memref::StoreOp::create(in, loc, base, valueH, ValueRange{unit});
      Value next = arith::AddIOp::create(
          in, loc, carried[0],
          arith::SelectOp::create(in, loc, apart, one, zero));
      // The reference particle is the anchor, the first frame atom.
      memref::StoreOp::create(
          in, loc,
          memref::LoadOp::create(
              in, loc, tuples[f],
              ValueRange{c, createIndex(in, loc, frame[0])}),
          refH, ValueRange{unit});
      return SmallVector<Value>{next};
    })[0];
    Value any = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne,
                                      scattered, zero);
    scf::IfOp::create(builder, loc, any, [&](OpBuilder &then, Location) {
      func::CallOp::create(
          then, loc,
          getOrDeclare("mdrtSegmentsStopScattered",
                       then.getFunctionType({wide}, {})),
          ValueRange{arith::IndexCastOp::create(then, loc, wide, scattered)});
      scf::YieldOp::create(then, loc);
    });
    start = arith::AddIOp::create(builder, loc, start, copies[f]);
    units.rankEnd.push_back(start);
  }
  for (Value host : tuples)
    release(host);
  auto deviceI32 = getDeviceType({ShapedType::kDynamic}, narrow);
  // The excluded pairs as the incidence structure that the build reads
  // (RaggedRows.h): for each particle, an entry (pair, place, i, j) of
  // each pair of it, in the order of the pairs.
  if (excluded) {
    Value pairs = relationOnHost(excluded);
    Value P = memref::DimOp::create(builder, loc, excluded, zero);
    Value rowsH = memref::AllocOp::create(builder, loc, hostI32,
                                          ValueRange{arith::AddIOp::create(
                                              builder, loc, N, one)});
    loop(arith::AddIOp::create(builder, loc, N, one), {},
         [&](OpBuilder &in, Value p, ValueRange) {
           memref::StoreOp::create(in, loc, c0i, rowsH, ValueRange{p});
           return SmallVector<Value>{};
         });
    Value c1i = arith::ConstantOp::create(builder, loc, narrow,
                                          builder.getI32IntegerAttr(1));
    auto member = [&](OpBuilder &in, Value t, int64_t k) {
      return arith::IndexCastOp::create(
          in, loc, in.getIndexType(),
          memref::LoadOp::create(in, loc, pairs,
                                 ValueRange{t, createIndex(in, loc, k)}));
    };
    // The count of each row, at the row after it; then the offsets. An
    // excluded pair that the build cannot remove is counted: one of the
    // rest and a copy of a taken kind, or of two copies (D405 says there is
    // none; the build would list it).
    Type wide = builder.getI64Type();
    Value zero64 = arith::ConstantOp::create(builder, loc, wide,
                                             builder.getI64IntegerAttr(0));
    Value outside = loop(P, {zero64}, [&](OpBuilder &in, Value t,
                                          ValueRange carried) {
      for (int64_t k = 0; k != 2; ++k) {
        Value at = arith::AddIOp::create(in, loc, member(in, t, k),
                                         createIndex(in, loc, 1));
        Value had = memref::LoadOp::create(in, loc, rowsH, ValueRange{at});
        memref::StoreOp::create(in, loc,
                                arith::AddIOp::create(in, loc, had, c1i),
                                rowsH, ValueRange{at});
      }
      Value ci = memref::LoadOp::create(in, loc, copyOfH,
                                        ValueRange{member(in, t, 0)});
      Value cj = memref::LoadOp::create(in, loc, copyOfH,
                                        ValueRange{member(in, t, 1)});
      auto taken = [&](Value c) {
        return arith::CmpIOp::create(in, loc, arith::CmpIPredicate::sge, c,
                                     c0i);
      };
      Value ti = taken(ci), tj = taken(cj);
      Value either = arith::OrIOp::create(in, loc, ti, tj);
      Value apart = arith::CmpIOp::create(in, loc, arith::CmpIPredicate::ne,
                                          ci, cj);
      Value bad = arith::AndIOp::create(in, loc, either, apart);
      Value one64 = arith::ConstantOp::create(in, loc, wide,
                                              in.getI64IntegerAttr(1));
      Value next = arith::AddIOp::create(
          in, loc, carried[0],
          arith::SelectOp::create(in, loc, bad, one64, zero64));
      return SmallVector<Value>{next};
    })[0];
    Value any = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::ne,
                                      outside, zero64);
    scf::IfOp::create(builder, loc, any, [&](OpBuilder &then, Location) {
      func::CallOp::create(
          then, loc,
          getOrDeclare("mdrtSegmentsStopExclusions",
                       then.getFunctionType({wide}, {})),
          ValueRange{outside});
      scf::YieldOp::create(then, loc);
    });
    loop(N, {}, [&](OpBuilder &in, Value p, ValueRange) {
      Value next = arith::AddIOp::create(in, loc, p, createIndex(in, loc, 1));
      Value sum = arith::AddIOp::create(
          in, loc, memref::LoadOp::create(in, loc, rowsH, ValueRange{p}),
          memref::LoadOp::create(in, loc, rowsH, ValueRange{next}));
      memref::StoreOp::create(in, loc, sum, rowsH, ValueRange{next});
      return SmallVector<Value>{};
    });
    // N, the offsets, 4 values an entry, and an entry of zeros.
    Value entries2 = arith::MulIOp::create(builder, loc, P,
                                           createIndex(builder, loc, 2));
    Value size = arith::AddIOp::create(
        builder, loc,
        arith::AddIOp::create(builder, loc, N, createIndex(builder, loc, 6)),
        arith::MulIOp::create(builder, loc, entries2,
                              createIndex(builder, loc, 4)));
    Value raggedH =
        memref::AllocOp::create(builder, loc, hostI32, ValueRange{size});
    loop(size, {}, [&](OpBuilder &in, Value k, ValueRange) {
      memref::StoreOp::create(in, loc, c0i, raggedH, ValueRange{k});
      return SmallVector<Value>{};
    });
    memref::StoreOp::create(builder, loc,
                            arith::IndexCastOp::create(builder, loc, narrow, N),
                            raggedH, ValueRange{zero});
    loop(arith::AddIOp::create(builder, loc, N, one), {},
         [&](OpBuilder &in, Value p, ValueRange) {
           memref::StoreOp::create(
               in, loc, memref::LoadOp::create(in, loc, rowsH, ValueRange{p}),
               raggedH,
               ValueRange{arith::AddIOp::create(in, loc, p,
                                                createIndex(in, loc, 1))});
           return SmallVector<Value>{};
         });
    // The entries, at the cursor of each row (the offsets, moved on).
    Value header = arith::AddIOp::create(builder, loc, N,
                                         createIndex(builder, loc, 2));
    loop(P, {}, [&](OpBuilder &in, Value t, ValueRange) {
      Value t32 = arith::IndexCastOp::create(in, loc, narrow, t);
      Value i = memref::LoadOp::create(in, loc, pairs,
                                       ValueRange{t, createIndex(in, loc, 0)});
      Value j = memref::LoadOp::create(in, loc, pairs,
                                       ValueRange{t, createIndex(in, loc, 1)});
      for (int64_t k = 0; k != 2; ++k) {
        Value row = member(in, t, k);
        Value cursor = memref::LoadOp::create(in, loc, rowsH, ValueRange{row});
        memref::StoreOp::create(in, loc,
                                arith::AddIOp::create(in, loc, cursor, c1i),
                                rowsH, ValueRange{row});
        Value at = arith::AddIOp::create(
            in, loc, header,
            arith::MulIOp::create(
                in, loc,
                arith::IndexCastOp::create(in, loc, in.getIndexType(), cursor),
                createIndex(in, loc, 4)));
        Value place = arith::ConstantOp::create(in, loc, narrow,
                                                in.getI32IntegerAttr(k));
        Value values[] = {t32, place, i, j};
        for (int64_t v = 0; v != 4; ++v)
          memref::StoreOp::create(
              in, loc, values[v], raggedH,
              ValueRange{arith::AddIOp::create(in, loc, at,
                                               createIndex(in, loc, v))});
      }
      return SmallVector<Value>{};
    });
    memref::DeallocOp::create(builder, loc, rowsH);
    release(pairs);
    excluded = createDeviceBuffer(builder, loc, deviceI32, ValueRange{size});
    createTransfer(builder, loc, excluded, raggedH);
    memref::DeallocOp::create(builder, loc, raggedH);
  }
  memref::DeallocOp::create(builder, loc, copyOfH);
  auto toDevice = [&](Value host, Value size) {
    Value device = createDeviceBuffer(builder, loc, deviceI32, ValueRange{size});
    createTransfer(builder, loc, device, host);
    memref::DeallocOp::create(builder, loc, host);
    return device;
  };
  units.unitRef = toDevice(refH, U);
  units.unitValue = toDevice(valueH, U);
  units.unitOfParticle = toDevice(unitOfH, N);
  units.rankPlaces = createDeviceBuffer(
      builder, loc, deviceI32, ValueRange{createIndex(builder, loc, K + 2)});
  units.units = U;
  structure.size = N;

  // The structure of groups over the units. Places for half more than the
  // units and a chunk for each rank, which the columns of the ranks and the
  // cubes of the rest pad (a build that needs more grows it); a block for
  // each group, which the first build sizes (D331).
  structure.groups = true;
  Value places = arith::AddIOp::create(
      builder, loc,
      arith::AddIOp::create(
          builder, loc, U,
          arith::DivUIOp::create(builder, loc, U,
                                 createIndex(builder, loc, 2))),
      createIndex(builder, loc, 64 * (K + 1)));
  Value blocks = arith::AddIOp::create(
      builder, loc,
      arith::DivUIOp::create(builder, loc, U, createIndex(builder, loc, 16)),
      one);
  structure.handle =
      func::CallOp::create(
          builder, loc,
          getOrDeclare(createGroupsName,
                       builder.getFunctionType({wide, wide}, {wide})),
          ValueRange{arith::IndexCastOp::create(builder, loc, wide, places),
                     arith::IndexCastOp::create(builder, loc, wide, blocks)})
          .getResult(0);
  func::CallOp::create(
      builder, loc,
      getOrDeclare("mdrtGroupsSetSegments",
                   builder.getFunctionType({wide, wide}, {})),
      ValueRange{structure.handle,
                 arith::ConstantOp::create(
                     builder, loc, wide,
                     builder.getI64IntegerAttr(type.getNumSegments()))});
  structure.placeOf = createDeviceBuffer(builder, loc, deviceI32, ValueRange{U});
  structure.sizes =
      memref::AllocOp::create(builder, loc, MemRefType::get({5}, narrow));
  structure.excluded = excluded;

  // The configuration of the last build, for the test of validity, and the
  // state on the host, as for the groups.
  Value positionsBuffer = findSegmentPositions(op.getResult());
  if (!positionsBuffer)
    return op.emitOpError()
           << "has no refresh, which gives the positions it is built at";
  auto positions = cast<MemRefType>(positionsBuffer.getType());
  structure.reference =
      createDeviceBuffer(builder, loc, positions, ValueRange{N});
  {
    Value reference = structure.reference;
    Type element = positions.getElementType();
    launchOver(builder, loc, N, [&](OpBuilder &body, Value particle) {
      Value zeroV = createZero(body, loc, VectorType::get({3}, element));
      storeElement(body, loc, zeroV, reference, particle);
    });
  }
  // The displacements of the reference points and their maximum, for the
  // test of each refresh.
  auto scratchType =
      getDeviceType({ShapedType::kDynamic}, positions.getElementType());
  units.moved = createDeviceBuffer(builder, loc, scratchType, ValueRange{U});
  units.farthest =
      createDeviceBuffer(builder, loc, scratchType, ValueRange{U});
  units.movedInner =
      createDeviceBuffer(builder, loc, scratchType, ValueRange{U});
  units.farthestInner =
      createDeviceBuffer(builder, loc, scratchType, ValueRange{U});
  // The configuration and the cell of the last pruning of a dual list
  // (D114): the cell is not a number until then.
  structure.prunedReference =
      createDeviceBuffer(builder, loc, positions, ValueRange{N});
  {
    Value pruned = structure.prunedReference;
    Type element = positions.getElementType();
    launchOver(builder, loc, N, [&](OpBuilder &body, Value particle) {
      Value zeroV = createZero(body, loc, VectorType::get({3}, element));
      storeElement(body, loc, zeroV, pruned, particle);
    });
  }
  structure.prunedBox = memref::AllocOp::create(
      builder, loc, MemRefType::get({getCellSize()}, builder.getF64Type()));
  {
    Value notNumber = arith::ConstantOp::create(
        builder, loc, builder.getF64Type(),
        builder.getF64FloatAttr(std::numeric_limits<double>::quiet_NaN()));
    for (int64_t c = 0; c < getCellSize(); ++c)
      memref::StoreOp::create(builder, loc, notNumber, structure.prunedBox,
                              ValueRange{createIndex(builder, loc, c)});
  }
  structure.prunedNow = memref::AllocOp::create(
      builder, loc, MemRefType::get({}, builder.getI1Type()));
  memref::StoreOp::create(
      builder, loc,
      arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                builder.getBoolAttr(false)),
      structure.prunedNow, ValueRange{});
  structure.box = memref::AllocOp::create(
      builder, loc, MemRefType::get({getCellSize()}, builder.getF64Type()));
  structure.valid = memref::AllocOp::create(
      builder, loc, MemRefType::get({}, builder.getI1Type()));
  structure.builds = memref::AllocOp::create(
      builder, loc, MemRefType::get({}, builder.getI64Type()));
  structure.age = memref::AllocOp::create(
      builder, loc, MemRefType::get({}, builder.getI64Type()));
  Value no = arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                       builder.getBoolAttr(false));
  Value noBuilds = arith::ConstantOp::create(builder, loc, wide,
                                             builder.getI64IntegerAttr(0));
  memref::StoreOp::create(builder, loc, no, structure.valid, ValueRange{});
  memref::StoreOp::create(builder, loc, noBuilds, structure.builds,
                          ValueRange{});
  memref::StoreOp::create(builder, loc, noBuilds, structure.age, ValueRange{});
  neighbors[op.getResult()] = structure;
  return success();
}

/// The covering reach of segment s(f, g) of a list built for the reach
/// `reach` (D417, Section 1): the build, the pruning, and the coverage query
/// take it from md_exec::getSegmentCoveringReach.
static double getSegmentReach(double reach, double ef, double eg) {
  return md_exec::getSegmentCoveringReach(reach, ef, eg);
}

/// The covering reaches of the segments of a list of units for `reach`, in
/// the order of s(f, g); `extents` by rank (the rest rank 0, kind f rank
/// K - f).
static SmallVector<double> getSegmentReaches(double reach,
                                             ArrayRef<double> extents) {
  unsigned K = extents.size() - 1;
  SmallVector<double> reaches;
  for (unsigned f = 0; f <= K; ++f)
    for (unsigned g = 0; g <= f; ++g)
      reaches.push_back(getSegmentReach(reach, extents[K - f], extents[K - g]));
  return reaches;
}

LogicalResult Lowering::emitSegmentsBuild(OpBuilder &builder, Location loc,
                                          const Neighbors &structure,
                                          Value positions, Value box,
                                          double reach) {
  // The refresh, the only caller, refuses positions in another type.
  assert(cast<MemRefType>(positions.getType()).getElementType().isF64() &&
         "a list of units built from positions that are not in f64");
  const SegmentedState &units = *structure.segmented;
  bool tilted = isTriclinic(box);
  unsigned K = units.kinds;
  if (failed(addSegmentsBuild(tilted, K)))
    return failure();
  Type wide = builder.getI64Type();
  Type f64 = builder.getF64Type();

  // The reach against the cell (#795): the largest covering reach, R plus
  // twice the largest radius, must be at most half the least face width,
  // so that a pair has one image within it and `minimum` holds. Checked at
  // every build, where the cell is read.
  double widest = 0.0;
  for (double e : units.extents)
    widest = std::max(widest, e);
  SmallVector<double> reaches = getSegmentReaches(reach, units.extents);
  double largest = 0.0;
  for (double r : reaches)
    largest = std::max(largest, r);
  {
    Value widths = tilted ? emitFaceWidths(builder, loc, box) : box;
    Value least = vector::ExtractOp::create(builder, loc, widths, 0);
    for (int64_t axis = 1; axis != 3; ++axis)
      least = arith::MinimumFOp::create(
          builder, loc, least,
          vector::ExtractOp::create(builder, loc, widths, axis));
    Value half = arith::MulFOp::create(builder, loc,
                                       createReal(builder, loc, f64, 0.5),
                                       least);
    Value largestValue = createReal(builder, loc, f64, largest);
    Value exceeds = arith::CmpFOp::create(
        builder, loc, arith::CmpFPredicate::UGT, largestValue, half);
    scf::IfOp::create(builder, loc, exceeds, [&](OpBuilder &stop, Location) {
      func::CallOp::create(
          stop, loc,
          getOrDeclare("mdrtSegmentsStopReach",
                       stop.getFunctionType({f64, f64, f64}, {})),
          ValueRange{largestValue, createReal(stop, loc, f64, widest), half});
      scf::YieldOp::create(stop, loc);
    });
  }

  Value excluded = structure.excluded;
  Value noExcluded;
  if (!excluded) {
    MemRefType type =
        getDeviceType({ShapedType::kDynamic}, builder.getI32Type());
    noExcluded = createDeviceBuffer(builder, loc, type,
                                    ValueRange{createIndex(builder, loc, 0)});
    excluded = noExcluded;
  }
  auto build = cast<func::FuncOp>(SymbolTable::lookupSymbolIn(
      module, kernels::getSegmentsBuildName(tilted, K)));
  Value reachValue = createReal(builder, loc, f64, reach);

  auto again = scf::WhileOp::create(builder, loc, TypeRange(), ValueRange());
  {
    Block *before = builder.createBlock(&again.getBefore());
    OpBuilder at = OpBuilder::atBlockEnd(before);
    GroupBuffers buffers = getGroupsBuffers(at, loc, structure.handle);
    auto slot = [&](MdrtGroupsSlot which) {
      return getGroupsBuffer(at, loc, structure.handle, which);
    };
    SmallVector<Value> operands = {positions, box, reachValue};
    for (double r : reaches)
      operands.push_back(createReal(at, loc, f64, r));
    for (Value end : units.rankEnd)
      operands.push_back(end);
    operands.append({excluded, buffers.order, structure.placeOf,
                     buffers.entries, buffers.masks,
                     slot(GROUPS_SEGMENT_COUNTS), buffers.units,
                     buffers.ordinals, buffers.shifts, units.unitRef,
                     units.unitValue, units.unitOfParticle,
                     slot(GROUPS_SEGMENT_LAST), slot(GROUPS_SEGMENT_ORDER),
                     slot(GROUPS_RECORD_ENTRIES), slot(GROUPS_RECORD_MASKS),
                     slot(GROUPS_RECORD_GROUPS), slot(GROUPS_RECORD_COUNTS),
                     slot(GROUPS_SEGMENT_OFFSETS), units.rankPlaces,
                     structure.sizes});
    func::CallOp::create(at, loc, build, operands);
    auto load = [&](int64_t which) -> Value {
      return arith::ExtUIOp::create(
          at, loc, wide,
          memref::LoadOp::create(at, loc, structure.sizes,
                                 ValueRange{createIndex(at, loc, which)}));
    };
    auto capacity = [&](Value buffer) -> Value {
      return arith::IndexCastOp::create(
          at, loc, wide,
          memref::DimOp::create(at, loc, buffer, createIndex(at, loc, 0)));
    };
    Value places = load(0), blocks = load(2);
    Value more = arith::OrIOp::create(
        at, loc,
        arith::CmpIOp::create(at, loc, arith::CmpIPredicate::ugt, places,
                              capacity(buffers.order)),
        arith::CmpIOp::create(at, loc, arith::CmpIPredicate::ugt, blocks,
                              capacity(buffers.units)));
    scf::IfOp::create(at, loc, more, [&](OpBuilder &then, Location) {
      func::CallOp::create(
          then, loc,
          getOrDeclare(growGroupsName,
                       then.getFunctionType({wide, wide, wide}, {})),
          ValueRange{structure.handle, places, blocks});
      scf::YieldOp::create(then, loc);
    });
    Value complete = arith::XOrIOp::create(
        at, loc, more,
        arith::ConstantOp::create(at, loc, at.getBoolAttr(true)));
    scf::IfOp::create(at, loc, complete, [&](OpBuilder &then, Location) {
      Value late =
          func::CallOp::create(
              then, loc,
              getOrDeclare(builtGroupsName,
                           then.getFunctionType({wide}, {wide})),
              ValueRange{structure.handle})
              .getResult(0);
      func::CallOp::create(
          then, loc,
          getOrDeclare(noteGroupsName,
                       then.getFunctionType({wide, wide, wide, wide, wide},
                                            {})),
          ValueRange{blocks, capacity(buffers.units), load(1), load(3),
                     late});
      scf::YieldOp::create(then, loc);
    });
    scf::ConditionOp::create(at, loc, more, ValueRange());
    Block *after = builder.createBlock(&again.getAfter());
    OpBuilder close = OpBuilder::atBlockEnd(after);
    scf::YieldOp::create(close, loc);
  }
  builder.setInsertionPointAfter(again);
  func::CallOp::create(
      builder, loc,
      getOrDeclare(countBuildName, builder.getFunctionType({}, {})),
      ValueRange());
  emitStopNotNumbers(
      builder, loc,
      arith::ExtUIOp::create(
          builder, loc, wide,
          memref::LoadOp::create(builder, loc, structure.sizes,
                                 ValueRange{createIndex(builder, loc, 4)})));
  if (noExcluded) {
    Value plain = memref::MemorySpaceCastOp::create(
        builder, loc,
        MemRefType::get({ShapedType::kDynamic}, builder.getI32Type()),
        noExcluded);
    gpu::DeallocOp::create(builder, loc, /*asyncToken=*/Type(),
                           /*asyncDependencies=*/ValueRange(), plain);
  }
  return success();
}

/// A refresh: one test of the units' reference points against the last
/// build renews every segment (#799). A barostat scales the reference with
/// the cell, m = L / L_ref (the least ratio of the edges), and the test
/// takes the least half-margin of the segments, half of the least over s of
/// m (R + E_s) - (r_c + E_s), E_s = e_f + e_g, which is that of the groups
/// (D80) when every E_s is 0. A dual list (D114)
/// tests the same points against its last pruning, with the inner reach in
/// place of R: where the outer list is not valid it is built and pruned;
/// where only the inner one is not, it is pruned again.
LogicalResult
Lowering::lowerRefreshSegmentedPairs(md_exec::RefreshSegmentedPairsOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);
  Neighbors structure;
  if (failed(getNeighbors(op, op.getList(), structure)))
    return failure();
  // The type of the op makes the structure a list of units.
  assert(structure.segmented && "a refresh of units over another structure");
  const SegmentedState &units = *structure.segmented;
  Value positions = op.getPositions();
  if (!cast<MemRefType>(positions.getType()).getElementType().isF64())
    return op.emitOpError()
           << "builds a list of units from positions in "
           << cast<MemRefType>(positions.getType()).getElementType()
           << "; lists of units are built from positions in f64";
  Value box = op.getCellMutable().get();
  double cutoff = op.getCutoff().convertToDouble();
  double skin = op.getSkin().convertToDouble();
  double pruneSkin = op.getPruneSkin().convertToDouble();
  bool dual = pruneSkin < skin;
  double reach = cutoff + skin;
  double innerReach = cutoff + pruneSkin;
  Type real = cast<MemRefType>(positions.getType()).getElementType();
  Type f64 = builder.getF64Type();

  // The square of the half-margin of a reach `of` against the cell `then`
  // that the reference was taken in, and the scale of that reference.
  auto limits = [&](Value then, double of) -> std::array<Value, 4> {
    SmallVector<Value, 3> edges;
    for (int64_t c = 0; c < 3; ++c)
      edges.push_back(memref::LoadOp::create(
          builder, loc, then, ValueRange{createIndex(builder, loc, c)}));
    Value scale = arith::DivFOp::create(
        builder, loc, getEdges(builder, loc, box),
        vector::FromElementsOp::create(builder, loc,
                                       VectorType::get({3}, f64), edges));
    Value least = vector::ReductionOp::create(
        builder, loc, vector::CombiningKind::MINNUMF, scale);
    // The least half-margin of the segments: m (r + E_s) - (r_c + E_s),
    // E_s = e_f + e_g, is linear in E_s with the slope m - 1, so a cell that
    // shrinks (m < 1) takes it at the largest E_s and one that grows at the
    // least; each segment's is formed, and the least taken.
    Value margin;
    unsigned K = units.kinds;
    for (unsigned f = 0; f <= K; ++f)
      for (unsigned g = 0; g <= f; ++g) {
        double ef = units.extents[K - f], eg = units.extents[K - g];
        Value segment = arith::SubFOp::create(
            builder, loc,
            arith::MulFOp::create(
                builder, loc, least,
                createReal(builder, loc, f64, getSegmentReach(of, ef, eg))),
            createReal(builder, loc, f64, getSegmentReach(cutoff, ef, eg)));
        margin = margin ? arith::MinimumFOp::create(builder, loc, margin, segment)
                        : segment;
      }
    Value halfMargin = arith::MulFOp::create(
        builder, loc,
        arith::MaximumFOp::create(builder, loc, margin,
                                  createReal(builder, loc, f64, 0.0)),
        createReal(builder, loc, f64, 0.5));
    Value limit2 = arith::MulFOp::create(builder, loc, halfMargin, halfMargin);
    Value scaleReal = scale, limitReal = limit2;
    if (!real.isF64()) {
      scaleReal = arith::TruncFOp::create(builder, loc,
                                          VectorType::get({3}, real), scale);
      limitReal = arith::TruncFOp::create(builder, loc, real, limit2);
    }
    return {scaleReal, limitReal, scale, halfMargin};
  };
  Value yes = arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                        builder.getBoolAttr(true));
  Value valid =
      memref::LoadOp::create(builder, loc, structure.valid, ValueRange{});
  Value stale, nearInnerOf;
  if (Value writerMoved = op.getMoved()) {
    // The writer has made the test (D422): `moved`
    // and `stale` are its flags, which the host takes here.
    stale = arith::XOrIOp::create(
        builder, loc,
        arith::AndIOp::create(
            builder, loc, valid,
            arith::XOrIOp::create(builder, loc, writerMoved, yes)),
        yes);
  } else {
  auto [scaleOuter, limitOuter, scaleOuter64, halfOuter64] =
      limits(structure.box, reach);
  (void)scaleOuter64;
  (void)halfOuter64;
  Value scaleInner, limitInner;
  if (dual) {
    auto inner = limits(structure.prunedBox, innerReach);
    scaleInner = inner[0];
    limitInner = inner[1];
  }
  // The displacements of the reference points, in one kernel.
  Value unitRef = units.unitRef, reference = structure.reference;
  Value prunedReference = structure.prunedReference;
  Value moved = units.moved, movedInner = units.movedInner;
  launchOver(builder, loc, units.units, [&](OpBuilder &body, Value unit) {
    Value particle = arith::IndexCastOp::create(
        body, loc, body.getIndexType(),
        memref::LoadOp::create(body, loc, unitRef, ValueRange{unit}));
    Value now = loadElement(body, loc, positions, particle);
    auto distance2 = [&](Value from, Value scale) {
      Value then = arith::MulFOp::create(
          body, loc, loadElement(body, loc, from, particle), scale);
      Value change = arith::SubFOp::create(body, loc, now, then);
      Value squares = arith::MulFOp::create(body, loc, change, change);
      return vector::ReductionOp::create(body, loc,
                                         vector::CombiningKind::ADD, squares);
    };
    memref::StoreOp::create(body, loc, distance2(reference, scaleOuter),
                            moved, ValueRange{unit});
    if (dual)
      memref::StoreOp::create(body, loc,
                              distance2(prunedReference, scaleInner),
                              movedInner, ValueRange{unit});
  });
  SmallVector<Value> sources = {moved}, partials = {units.farthest};
  if (dual) {
    sources.push_back(movedInner);
    partials.push_back(units.farthestInner);
  }
  SmallVector<Value> farthest = emitReductions(
      builder, loc, sources, partials, units.units, kernels::Combiner::Max);
  Value near = arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::OLE,
                                     farthest[0], limitOuter);
  stale = arith::XOrIOp::create(
      builder, loc, arith::AndIOp::create(builder, loc, valid, near), yes);
  if (dual)
    nearInnerOf = arith::CmpFOp::create(builder, loc,
                                        arith::CmpFPredicate::OLE,
                                        farthest[1], limitInner);
  }
  // A pruning below says that it pruned (D268).
  if (dual)
    memref::StoreOp::create(
        builder, loc,
        arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                  builder.getBoolAttr(false)),
        structure.prunedNow, ValueRange{});
  auto rebuild = scf::IfOp::create(builder, loc, stale,
                                   /*withElseRegion=*/dual);
  OpBuilder then(rebuild.thenBlock()->getTerminator());
  if (failed(emitSegmentsBuild(then, loc, structure, positions, box, reach)))
    return failure();
  if (failed(finishBuild(then, loc, structure, positions, box)))
    return failure();
  // The frames of every place, at the places of the build
  // (D422).
  SmallVector<Value> framedFields = getFramedFields(op);
  emitPackUnitFrames(then, loc, structure, positions, box, framedFields);
  if (dual) {
    // Where the first traversal that takes the result prunes in its loop
    // (D284, D421), the refresh moves the reference
    // points into their frames and leaves the pruning to it.
    md_alg::TraversePairsOp fusedLoop =
        traverseOracle == "simt" ? getSegmentsFusedLoop(op)
                                 : md_alg::TraversePairsOp();
    if (fusedLoop)
      fusedSegmentsPruning[fusedLoop] = innerReach;
    auto emitPrune = [&](OpBuilder &at) {
      if (fusedLoop)
        emitPruneFrames(at, loc, structure, positions, box);
      else
        emitSegmentsPrune(at, loc, structure, positions, box, innerReach);
    };
    emitPrune(then);
    // A cell that is not a number before the first pruning fails the
    // test, which a valid outer list then prunes.
    OpBuilder otherwise(rebuild.elseBlock()->getTerminator());
    Value staleInner =
        op.getMoved()
            ? op.getStale()
            : Value(arith::XOrIOp::create(otherwise, loc, nearInnerOf, yes));
    auto again = scf::IfOp::create(otherwise, loc, staleInner,
                                   /*withElseRegion=*/false);
    OpBuilder prune(again.thenBlock()->getTerminator());
    emitPrune(prune);
    structure.dual = true;
  }
  // Without a writer, the frames of every place at these positions, so
  // that the loops read the list's frames as after any refresh.
  if (!op.getMoved())
    emitPackUnitFrames(builder, loc, structure, positions, box, framedFields);
  unitFrames[op.getResult()] = {positions, box, framedFields};
  // For the tests: the list as the refresh leaves it.
  if (dumpSegments) {
    Type wide = builder.getI64Type();
    auto size = [&](int64_t which) -> Value {
      return arith::ExtUIOp::create(
          builder, loc, wide,
          memref::LoadOp::create(builder, loc, structure.sizes,
                                 ValueRange{createIndex(builder, loc, which)}));
    };
    Value builds =
        memref::LoadOp::create(builder, loc, structure.builds, ValueRange{});
    Value prunes =
        func::CallOp::create(builder, loc,
                             getOrDeclare("mdrtGetPruneCount",
                                          builder.getFunctionType({}, {wide})),
                             ValueRange())
            .getResult(0);
    func::CallOp::create(
        builder, loc,
        getOrDeclare("mdrtSegmentsDump",
                     builder.getFunctionType({wide, wide, wide, wide, wide},
                                             {})),
        ValueRange{structure.handle, size(0), size(2), builds, prunes});
  }
  neighbors[op.getResult()] = structure;
  return success();
}

//===----------------------------------------------------------------------===//
// The writer of a list of units (D422)
//===----------------------------------------------------------------------===//

/// The f32 at most `limit` nearest it.
static float floatAtMost(double limit) {
  float narrow = static_cast<float>(limit);
  while (static_cast<double>(narrow) > limit)
    narrow = std::nextafter(narrow, 0.0f);
  return narrow;
}

SmallVector<Value>
Lowering::getFramedFields(md_exec::RefreshSegmentedPairsOp refresh) {
  // The fields that the loops over the refresh's result read, in the
  // order in which the loops name them, each once.
  SmallVector<Value> fields;
  for (Operation *user : refresh.getResult().getUsers()) {
    auto loop = dyn_cast<md_alg::TraversePairsOp>(user);
    if (!loop || !loop.isSegmented() || loop.isBufferForm())
      continue;
    SmallVector<bool> read = kernels::getSegmentFieldsRead(loop);
    for (auto [j, in] : llvm::enumerate(loop.getIns()))
      if (read[j] && !llvm::is_contained(fields, in) &&
          getElementTypeOrSelf(in.getType()).getIntOrFloatBitWidth() == 32)
        fields.push_back(in);
  }
  if (fields.size() > MDRT_GROUPS_FRAMES - 2)
    fields.resize(MDRT_GROUPS_FRAMES - 2);
  return fields;
}

Value Lowering::getUnitFrame(OpBuilder &builder, Location loc, Value handle,
                             int64_t which, int64_t rows) {
  Type wide = builder.getI64Type();
  MemRefType type =
      getDeviceType({ShapedType::kDynamic, 3}, builder.getF32Type());
  func::FuncOp getter = getOrDeclare(
      "mdrtGroupsFrame", builder.getFunctionType({wide, wide, wide}, {type}));
  getter->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
  auto constant = [&](int64_t v) -> Value {
    return arith::ConstantOp::create(builder, loc, wide,
                                     builder.getI64IntegerAttr(v));
  };
  return func::CallOp::create(builder, loc, getter,
                              ValueRange{handle, constant(which),
                                         constant(rows)})
      .getResult(0);
}

Value Lowering::getUnitFrameField(OpBuilder &builder, Location loc,
                                  Value handle, int64_t which, int64_t rows,
                                  Type element) {
  Type wide = builder.getI64Type();
  MemRefType type = getDeviceType({ShapedType::kDynamic}, element);
  func::FuncOp getter = getOrDeclare(
      element.isF32() ? "mdrtGroupsFrameFieldF32" : "mdrtGroupsFrameFieldI32",
      builder.getFunctionType({wide, wide, wide}, {type}));
  getter->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
  auto constant = [&](int64_t v) -> Value {
    return arith::ConstantOp::create(builder, loc, wide,
                                     builder.getI64IntegerAttr(v));
  };
  return func::CallOp::create(builder, loc, getter,
                              ValueRange{handle, constant(which),
                                         constant(rows)})
      .getResult(0);
}

Lowering::UnitFrameBuffers
Lowering::getUnitFrameBuffers(OpBuilder &builder, Location loc,
                              const Neighbors &structure,
                              ArrayRef<Value> fields) {
  UnitFrameBuffers frames;
  frames.maxMembers =
      kernels::getSegmentMaxMembers(structure.segmented->type);
  frames.anchors = getUnitFrame(builder, loc, structure.handle, 0, 1);
  if (frames.maxMembers > 1)
    frames.offsets = getUnitFrame(builder, loc, structure.handle, 1,
                                  frames.maxMembers - 1);
  for (auto [j, field] : llvm::enumerate(fields))
    frames.fields.push_back(getUnitFrameField(
        builder, loc, structure.handle, 2 + j, frames.maxMembers,
        getElementTypeOrSelf(field.getType())));
  frames.sources.assign(fields.begin(), fields.end());
  return frames;
}

/// The shift of a place, ten bits an axis from -512 (GROUPS_SHIFTS), in the
/// type of `box`.
static Value emitPlaceShift(OpBuilder &b, Location loc, Value packed,
                            Value box) {
  Type real = getElementTypeOrSelf(box.getType());
  Type i32 = b.getI32Type();
  auto ci = [&](int64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, i32, b.getI32IntegerAttr(v));
  };
  SmallVector<Value> cells;
  for (int64_t k = 0; k != 3; ++k) {
    Value bits = arith::AndIOp::create(
        b, loc, arith::ShRUIOp::create(b, loc, packed, ci(10 * k)), ci(1023));
    cells.push_back(arith::SIToFPOp::create(
        b, loc, real, arith::SubIOp::create(b, loc, bits, ci(512))));
  }
  return emitLatticeShift(
      b, loc,
      vector::FromElementsOp::create(b, loc, VectorType::get({3}, real),
                                     cells),
      box);
}

/// The minimum image of `raw` (f64), narrowed to f32: found in f32, and in
/// f64 only where the f32 image moves it (a bond split by a face of the
/// cell). Returns the image in f64 and in f32.
template <typename Cell>
static std::pair<Value, Value> emitBondImage(OpBuilder &b, Location loc,
                                             Value raw, const Cell &cell) {
  Type f32 = b.getF32Type(), f64 = b.getF64Type();
  auto v3 = [&](Type t) { return VectorType::get({3}, t); };
  Value narrow = arith::TruncFOp::create(b, loc, v3(f32), raw);
  Value imaged = emitMinimumImage(b, loc, narrow, cell.box32, cell.inverse32);
  Value moved = vector::ReductionOp::create(
      b, loc, vector::CombiningKind::OR,
      arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UNE, imaged,
                            narrow));
  auto choice = scf::IfOp::create(b, loc, TypeRange{v3(f64), v3(f32)}, moved,
                                  /*withElseRegion=*/true);
  {
    OpBuilder then = OpBuilder::atBlockEnd(choice.thenBlock());
    Value wide = emitMinimumImage(then, loc, raw, cell.box, cell.inverse);
    scf::YieldOp::create(
        then, loc,
        ValueRange{wide, arith::TruncFOp::create(then, loc, v3(f32), wide)});
    OpBuilder otherwise = OpBuilder::atBlockEnd(choice.elseBlock());
    scf::YieldOp::create(otherwise, loc, ValueRange{raw, narrow});
  }
  return {choice.getResult(0), choice.getResult(1)};
}

Lowering::UnitFrameValues Lowering::emitUnitFrame(
    OpBuilder &at, Location loc, const Neighbors &structure,
    const UnitFrameBuffers &frames, const UnitCell &cell, unsigned kind,
    Value held, Value place, Value positions) {
  const SegmentedState &units = *structure.segmented;
  mdrt::SegmentedPairsType type = units.type;
  unsigned K = units.kinds;
  unsigned m = type.getNumMembers(kind);
  Type f32 = at.getF32Type();
  auto index = [&](Value v) -> Value {
    return arith::IndexCastOp::create(at, loc, at.getIndexType(), v);
  };
  auto ix = [&](int64_t v) { return createIndex(at, loc, v); };
  UnitFrameValues values;
  // The places of a copy of a taken kind are consecutive particles from
  // the one that `held` names (D446).
  for (unsigned k = 0; k != m; ++k)
    values.particles.push_back(
        kind == K ? index(held)
                  : index(arith::AddIOp::create(
                        at, loc, held,
                        arith::ConstantOp::create(
                            at, loc, at.getI32Type(),
                            at.getI32IntegerAttr(
                                type.getKind(kind).getFrame()[k])))));
  Value x0 = loadElement(at, loc, positions, values.particles[0]);
  values.x0 = x0;
  Value shift = emitPlaceShift(
      at, loc, memref::LoadOp::create(at, loc, cell.shifts, ValueRange{place}),
      cell.box);
  storeElement(at, loc,
               convertReal(at, loc, arith::AddFOp::create(at, loc, x0, shift),
                           f32),
               frames.anchors, place);
  for (unsigned k = 1; k < m; ++k) {
    Value xk = loadElement(at, loc, positions, values.particles[k]);
    auto [wide, narrow] = emitBondImage(
        at, loc, arith::SubFOp::create(at, loc, xk, x0), cell);
    values.h64.push_back(wide);
    values.h32.push_back(narrow);
    Value row = arith::AddIOp::create(
        at, loc,
        arith::MulIOp::create(at, loc, place, ix(frames.maxMembers - 1)),
        ix(k - 1));
    storeElement(at, loc, narrow, frames.offsets, row);
  }
  for (auto [source, packed] : llvm::zip(frames.sources, frames.fields))
    for (unsigned k = 0; k != m; ++k) {
      Value row = arith::AddIOp::create(
          at, loc, arith::MulIOp::create(at, loc, place, ix(frames.maxMembers)),
          ix(k));
      storeElement(at, loc, loadElement(at, loc, source, values.particles[k]),
                   packed, row);
    }
  return values;
}

Lowering::UnitCell Lowering::getUnitCell(OpBuilder &builder, Location loc,
                                         const Neighbors &structure,
                                         Value box) {
  UnitCell cell;
  cell.box = box;
  cell.inverse = createInverse(builder, loc, box);
  cell.box32 = convertReal(builder, loc, box, builder.getF32Type());
  cell.inverse32 = createInverse(builder, loc, cell.box32);
  cell.shifts = getGroupsBuffers(builder, loc, structure.handle).shifts;
  return cell;
}

void Lowering::emitPackUnitFrames(OpBuilder &builder, Location loc,
                                  const Neighbors &structure, Value positions,
                                  Value box, ArrayRef<Value> fields) {
  const SegmentedState &units = *structure.segmented;
  unsigned K = units.kinds;
  UnitFrameBuffers frames =
      getUnitFrameBuffers(builder, loc, structure, fields);
  UnitCell cell = getUnitCell(builder, loc, structure, box);
  Value order =
      getGroupsBuffer(builder, loc, structure.handle, GROUPS_SEGMENT_ORDER);
  Value rankPlaces = units.rankPlaces;
  Type f32 = builder.getF32Type();
  Type i32 = builder.getI32Type();
  Value places = arith::IndexCastOp::create(
      builder, loc, builder.getIndexType(),
      memref::LoadOp::create(builder, loc, structure.sizes,
                             ValueRange{createIndex(builder, loc, 0)}));
  launchOver(builder, loc, places, [&](OpBuilder &body, Value place) {
    auto ci = [&](OpBuilder &b, int64_t v) -> Value {
      return arith::ConstantOp::create(b, loc, i32, b.getI32IntegerAttr(v));
    };
    auto ix = [&](OpBuilder &b, int64_t v) { return createIndex(b, loc, v); };
    Value held = memref::LoadOp::create(body, loc, order, ValueRange{place});
    Value holds = arith::CmpIOp::create(body, loc, arith::CmpIPredicate::sge,
                                        held, ci(body, 0));
    // An empty place packs zeros: a record reads the places of its groups
    // before their masks select them, so that what it reads was written.
    auto empty = [&](OpBuilder &at, Location) {
      Value zero3 = createZero(at, loc, VectorType::get({3}, f32));
      storeElement(at, loc, zero3, frames.anchors, place);
      for (unsigned k = 1; k < frames.maxMembers; ++k)
        storeElement(
            at, loc, zero3, frames.offsets,
            arith::AddIOp::create(
                at, loc,
                arith::MulIOp::create(at, loc, place,
                                      ix(at, frames.maxMembers - 1)),
                ix(at, k - 1)));
      for (Value packed : frames.fields) {
        Value zero = createZero(at, loc, getElementTypeOrSelf(packed.getType()));
        for (unsigned k = 0; k != frames.maxMembers; ++k)
          storeElement(at, loc, zero, packed,
                       arith::AddIOp::create(
                           at, loc,
                           arith::MulIOp::create(at, loc, place,
                                                 ix(at, frames.maxMembers)),
                           ix(at, k)));
      }
      scf::YieldOp::create(at, loc);
    };
    scf::IfOp::create(body, loc, holds, [&](OpBuilder &in, Location) {
      // The rank of the place's group: the rest rank 0, kind f rank K - f.
      Value place32 = arith::IndexCastOp::create(in, loc, i32, place);
      Value rank = ci(in, 0);
      for (unsigned r = 1; r <= K; ++r) {
        Value past = arith::CmpIOp::create(
            in, loc, arith::CmpIPredicate::sge, place32,
            memref::LoadOp::create(in, loc, rankPlaces,
                                   ValueRange{ix(in, r)}));
        rank = arith::SelectOp::create(in, loc, past, ci(in, r), rank);
      }
      for (unsigned kind = 0; kind <= K; ++kind) {
        Value is = arith::CmpIOp::create(in, loc, arith::CmpIPredicate::eq,
                                         rank, ci(in, K - kind));
        scf::IfOp::create(in, loc, is, [&](OpBuilder &at, Location) {
          emitUnitFrame(at, loc, structure, frames, cell, kind, held, place,
                        positions);
          scf::YieldOp::create(at, loc);
        });
      }
      scf::YieldOp::create(in, loc);
    }, empty);
  });
}

LogicalResult Lowering::lowerWriteUnitFrames(md_exec::WriteUnitFramesOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);
  Neighbors structure;
  if (failed(getNeighbors(op, op.getList(), structure)))
    return failure();
  // The op's type makes the list one of units.
  assert(structure.segmented && "a writer of a list of groups");
  const SegmentedState &units = *structure.segmented;
  mdrt::SegmentedPairsType type = units.type;
  unsigned K = units.kinds;
  Value positions = op.getPositions();
  // The verifier takes positions in f64 alone.
  assert(cast<MemRefType>(positions.getType()).getElementType().isF64() &&
         "a writer of positions in another type");
  // The refresh that takes the test: the next op in the block that uses
  // `moved`, at the same positions and cell, and nothing between that
  // writes the positions (the rule of the writer: after the last writer
  // of the positions and before the first reader of the frames).
  md_exec::RefreshSegmentedPairsOp refresh;
  for (Operation *user : op.getMoved().getUsers())
    if (auto r = dyn_cast<md_exec::RefreshSegmentedPairsOp>(user))
      if (r->getBlock() == op->getBlock())
        refresh = r;
  // checkUnitFrames refused a writer without one, before any op was lowered.
  assert(refresh && "a writer without a refresh in its block");
  Value box = op.getCellMutable().get();
  double cutoff = op.getCutoff().convertToDouble();
  double skin = op.getSkin().convertToDouble();
  double pruneSkin = op.getPruneSkin().convertToDouble();
  bool dual = pruneSkin < skin;
  Type f32 = builder.getF32Type(), f64 = builder.getF64Type();
  Type i32 = builder.getI32Type();
  auto v3 = [&](Type t) { return VectorType::get({3}, t); };

  // The least half-margin of the segments against the cell `then` of the
  // reference, and the scale of that reference, on the host (D419,
  // Section 3): the half-margin narrowed below itself to f32.
  auto limits = [&](Value then, double of) -> std::pair<Value, Value> {
    SmallVector<Value, 3> edges;
    for (int64_t c = 0; c < 3; ++c)
      edges.push_back(memref::LoadOp::create(
          builder, loc, then, ValueRange{createIndex(builder, loc, c)}));
    Value scale = arith::DivFOp::create(
        builder, loc, getEdges(builder, loc, box),
        vector::FromElementsOp::create(builder, loc, v3(f64), edges));
    Value least = vector::ReductionOp::create(
        builder, loc, vector::CombiningKind::MINNUMF, scale);
    Value margin;
    for (unsigned f = 0; f <= K; ++f)
      for (unsigned g = 0; g <= f; ++g) {
        double ef = units.extents[K - f], eg = units.extents[K - g];
        Value segment = arith::SubFOp::create(
            builder, loc,
            arith::MulFOp::create(
                builder, loc, least,
                createReal(builder, loc, f64, getSegmentReach(of, ef, eg))),
            createReal(builder, loc, f64, getSegmentReach(cutoff, ef, eg)));
        margin = margin ? arith::MinimumFOp::create(builder, loc, margin, segment)
                        : segment;
      }
    Value half = arith::MulFOp::create(
        builder, loc,
        arith::MaximumFOp::create(builder, loc, margin,
                                  createReal(builder, loc, f64, 0.0)),
        createReal(builder, loc, f64, 0.5 * (1.0 - std::ldexp(1.0, -22))));
    return {arith::TruncFOp::create(builder, loc, v3(f32), scale),
            arith::TruncFOp::create(builder, loc, f32, half)};
  };
  auto [scaleOuter, zetaOuter] = limits(structure.box, cutoff + skin);
  Value scaleInner, zetaInner;
  if (dual)
    std::tie(scaleInner, zetaInner) =
        limits(structure.prunedBox, cutoff + pruneSkin);

  SmallVector<Value> fields = getFramedFields(refresh);
  SmallVector<Flag, 3> used;
  for (unsigned i = 0; i != 3; ++i)
    used.push_back(getFlag(flags.size(), loc));
  Value valid =
      memref::LoadOp::create(builder, loc, structure.valid, ValueRange{});
  // The bounds of the checks of the extents, at most e^2 (1 - 2^-20) in
  // f32: an f32 square of an offset narrowed from f64 is within 11 2^-24 of
  // the true square, so a place beyond its radius never passes (#795, U5).
  auto bound32 = [&](double e) {
    return floatAtMost(e * e * (1.0 - std::ldexp(1.0, -20)));
  };
  // The branch is filled once it is in the function: the launch looks up
  // where it is.
  auto guard = scf::IfOp::create(builder, loc, valid, /*withElseRegion=*/false);
  {
    OpBuilder host(guard.thenBlock()->getTerminator());
    UnitFrameBuffers frames =
        getUnitFrameBuffers(host, loc, structure, fields);
    UnitCell cell = getUnitCell(host, loc, structure, box);
    Value reference = structure.reference;
    Value pruned = structure.prunedReference;
    // A thread for each member of each place, M = the members of a unit at
    // most: thread M p + k takes member k of the unit at place p, so that
    // the frames are written in the order of the places, which the loops
    // read (D446). The thread of the anchor (k = 0) writes the
    // anchor and tests the reference point; the thread of member k >= 1
    // writes its offset and checks its extent. Three threads to a water
    // hide the latency of the loads that one thread a unit leaves exposed.
    // An empty place is left as the refresh that built the list wrote it.
    unsigned M = frames.maxMembers;
    Value places = arith::IndexCastOp::create(
        host, loc, host.getIndexType(),
        memref::LoadOp::create(host, loc, structure.sizes,
                               ValueRange{createIndex(host, loc, 0)}));
    Value threads =
        arith::MulIOp::create(host, loc, places, createIndex(host, loc, M));
    Value order =
        getGroupsBuffer(host, loc, structure.handle, GROUPS_SEGMENT_ORDER);
    launchOver(host, loc, threads, [&](OpBuilder &body, Value thread) {
      auto ci = [&](OpBuilder &b, int64_t v) -> Value {
        return arith::ConstantOp::create(b, loc, i32, b.getI32IntegerAttr(v));
      };
      auto ix = [&](OpBuilder &b, int64_t v) { return createIndex(b, loc, v); };
      auto index = [&](OpBuilder &b, Value v) -> Value {
        return arith::IndexCastOp::create(b, loc, b.getIndexType(), v);
      };
      auto setFlag = [&](OpBuilder &b, Value condition, unsigned which) {
        scf::IfOp::create(b, loc, condition, [&](OpBuilder &then, Location) {
          memref::StoreOp::create(then, loc, ci(then, 1), used[which].device,
                                  ValueRange{createIndex(then, loc, 0)});
          scf::YieldOp::create(then, loc);
        });
      };
      // In 32 bits, where a division by a constant is a multiplication.
      Value thread32 = arith::IndexCastOp::create(body, loc, i32, thread);
      Value place32 = M == 1 ? thread32
                             : Value(arith::DivUIOp::create(body, loc, thread32,
                                                            ci(body, M)));
      Value place = index(body, place32);
      Value k = M == 1 ? ix(body, 0)
                       : index(body, arith::RemUIOp::create(body, loc, thread32,
                                                            ci(body, M)));
      // The particle of the unit's first place, or of the particle of the
      // rest; negative at an empty place.
      Value held = memref::LoadOp::create(body, loc, order, ValueRange{place});
      Value holds = arith::CmpIOp::create(body, loc, arith::CmpIPredicate::sge,
                                          held, ci(body, 0));
      // The rank of the place's group, from the places where the ranks
      // begin: the rest rank 0, kind f rank K - f.
      Value rank = ci(body, 0);
      for (unsigned r = 1; r <= K; ++r) {
        Value past = arith::CmpIOp::create(
            body, loc, arith::CmpIPredicate::sge, place32,
            memref::LoadOp::create(body, loc, units.rankPlaces,
                                   ValueRange{ix(body, r)}));
        rank = arith::SelectOp::create(body, loc, past, ci(body, r), rank);
      }
      // The displacement of the reference point x from m ⊙ x_ref, in f32
      // (D80; D419, Section 3): with a = fl(x), t = fl(fl(x_ref) fl(m)), and
      // d = fl(a - t), each component of d is within 8 u (|a_c| + |t_c|) of
      // the exact one (u = 2^-24), so |d_exact| <= |d| + delta with
      // delta = 2^-20 (|a|_1 + |t|_1). The test passes where
      // fl(d . d) <= fl(fl(z z) c), z = fl(zeta - delta) > 0, c = 1 - 2^-18:
      // the factor c takes the roundings of the squares and of z, so
      // |d| + delta < zeta, and zeta is the half-margin narrowed below
      // itself. A displacement or a margin that is not a number fails.
      // |v| as max(v, -v), which needs no library of the device.
      auto magnitude = [&](OpBuilder &b, Value v) -> Value {
        return arith::MaximumFOp::create(b, loc, v,
                                         arith::NegFOp::create(b, loc, v));
      };
      auto far = [&](OpBuilder &b, Value a, Value ref, Value from, Value scale,
                     Value zeta) -> Value {
        Value t = arith::MulFOp::create(
            b, loc,
            arith::TruncFOp::create(b, loc, v3(f32),
                                    loadElement(b, loc, from, ref)),
            scale);
        Value d = arith::SubFOp::create(b, loc, a, t);
        Value sizes = vector::ReductionOp::create(
            b, loc, vector::CombiningKind::ADD,
            arith::AddFOp::create(b, loc, magnitude(b, a), magnitude(b, t)));
        Value delta = arith::MulFOp::create(
            b, loc, sizes, createReal(b, loc, f32, std::ldexp(1.0, -20)));
        Value z = arith::SubFOp::create(b, loc, zeta, delta);
        Value d2 = vector::ReductionOp::create(
            b, loc, vector::CombiningKind::ADD,
            arith::MulFOp::create(b, loc, d, d));
        Value bound = arith::MulFOp::create(
            b, loc, arith::MulFOp::create(b, loc, z, z),
            createReal(b, loc, f32, 1.0 - std::ldexp(1.0, -18)));
        Value ok = arith::AndIOp::create(
            b, loc,
            arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OGT, z,
                                  createReal(b, loc, f32, 0.0)),
            arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLE, d2,
                                  bound));
        return arith::XOrIOp::create(
            b, loc, ok,
            arith::ConstantOp::create(b, loc, b.getI1Type(),
                                      b.getBoolAttr(true)));
      };
      auto beyond32 = [&](OpBuilder &b, Value h32, double e) -> Value {
        Value q = vector::ReductionOp::create(
            b, loc, vector::CombiningKind::ADD,
            arith::MulFOp::create(b, loc, h32, h32));
        return arith::CmpFOp::create(b, loc, arith::CmpFPredicate::UGT, q,
                                     createReal(b, loc, f32, bound32(e)));
      };
      auto tests = [&](OpBuilder &b, Value x0, Value ref) {
        Value a = arith::TruncFOp::create(b, loc, v3(f32), x0);
        setFlag(b, far(b, a, ref, reference, scaleOuter, zetaOuter), 0);
        if (dual)
          setFlag(b, far(b, a, ref, pruned, scaleInner, zetaInner), 1);
      };
      // The particle of member `which` of a unit of taken kind `kind`:
      // `held` plus the place of frame atom `which`, since the places of a
      // copy are consecutive particles (D446).
      auto memberOf = [&](OpBuilder &b, unsigned kind, Value which) -> Value {
        ArrayRef<int64_t> frame = type.getKind(kind).getFrame();
        Value which32 = arith::IndexCastOp::create(b, loc, i32, which);
        Value place = which32;
        if (!llvm::all_of(llvm::enumerate(frame), [](auto e) {
              return e.value() == int64_t(e.index());
            })) {
          place = ci(b, frame[0]);
          for (unsigned j = 1; j < frame.size(); ++j)
            place = arith::SelectOp::create(
                b, loc,
                arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                      which32, ci(b, j)),
                ci(b, frame[j]), place);
        }
        return index(b, arith::AddIOp::create(b, loc, held, place));
      };
      auto storeFields = [&](OpBuilder &b, Value particle, Value member) {
        for (auto [source, packed] : llvm::zip(frames.sources, frames.fields))
          storeElement(
              b, loc, loadElement(b, loc, source, particle), packed,
              arith::AddIOp::create(
                  b, loc, arith::MulIOp::create(b, loc, place, ix(b, M)),
                  member));
      };
      Value isAnchor = arith::CmpIOp::create(body, loc, arith::CmpIPredicate::eq,
                                             k, ix(body, 0));
      for (unsigned kind = 0; kind <= K; ++kind) {
        unsigned m = type.getNumMembers(kind);
        Value is = arith::AndIOp::create(
            body, loc,
            arith::AndIOp::create(
                body, loc, holds,
                arith::CmpIOp::create(body, loc, arith::CmpIPredicate::eq,
                                      rank, ci(body, K - kind))),
            arith::CmpIOp::create(body, loc, arith::CmpIPredicate::ult, k,
                                  ix(body, m)));
        scf::IfOp::create(body, loc, is, [&](OpBuilder &at, Location) {
          if (kind == K) {
            // A particle of the rest: its own reference point, or a member
            // whose anchor's unit tests the anchor, within rho of it.
            Value particle = index(at, held);
            Value x = loadElement(at, loc, positions, particle);
            Value shift = emitPlaceShift(
                at, loc,
                memref::LoadOp::create(at, loc, cell.shifts, ValueRange{place}),
                cell.box);
            storeElement(
                at, loc,
                convertReal(at, loc, arith::AddFOp::create(at, loc, x, shift),
                            f32),
                frames.anchors, place);
            storeFields(at, particle, ix(at, 0));
            Value unit = index(at, memref::LoadOp::create(
                                       at, loc, units.unitOfParticle,
                                       ValueRange{particle}));
            Value ref = index(at, memref::LoadOp::create(
                                      at, loc, units.unitRef, ValueRange{unit}));
            Value own = arith::CmpIOp::create(at, loc, arith::CmpIPredicate::eq,
                                              particle, ref);
            scf::IfOp::create(
                at, loc, own,
                [&](OpBuilder &self, Location) {
                  tests(self, x, ref);
                  scf::YieldOp::create(self, loc);
                },
                [&](OpBuilder &member, Location) {
                  Value anchor = loadElement(member, loc, positions, ref);
                  auto [wide, narrow] = emitBondImage(
                      member, loc,
                      arith::SubFOp::create(member, loc, x, anchor), cell);
                  (void)wide;
                  setFlag(member, beyond32(member, narrow, units.extents[0]),
                          2);
                  scf::YieldOp::create(member, loc);
                });
            scf::YieldOp::create(at, loc);
            return;
          }
          double e = units.extents[K - kind];
          // The sites that the convex rule does not cover (D417, Section
          // 3): a weight outside [0, 1]. The anchor's thread forms them.
          SmallVector<unsigned> outside;
          for (unsigned p = m, n = type.getNumPlaces(kind); p != n; ++p) {
            SmallVector<double> weights = type.getPlaceWeights(kind, p);
            if (!llvm::all_of(weights,
                              [](double w) { return w >= 0.0 && w <= 1.0; }))
              outside.push_back(p);
          }
          Value x0 = loadElement(at, loc, positions, memberOf(at, kind, ix(at, 0)));
          scf::IfOp::create(
              at, loc, isAnchor,
              [&](OpBuilder &anchor, Location) {
                Value shift = emitPlaceShift(
                    anchor, loc,
                    memref::LoadOp::create(anchor, loc, cell.shifts,
                                           ValueRange{place}),
                    cell.box);
                storeElement(anchor, loc,
                             convertReal(anchor, loc,
                                         arith::AddFOp::create(anchor, loc, x0,
                                                               shift),
                                         f32),
                             frames.anchors, place);
                storeFields(anchor, memberOf(anchor, kind, ix(anchor, 0)),
                            ix(anchor, 0));
                // The reference point of a copy is its anchor, its first
                // frame atom.
                tests(anchor, x0, memberOf(anchor, kind, ix(anchor, 0)));
                if (!outside.empty()) {
                  SmallVector<Value> h64;
                  for (unsigned j = 1; j < m; ++j)
                    h64.push_back(
                        emitBondImage(anchor, loc,
                                      arith::SubFOp::create(
                                          anchor, loc,
                                          loadElement(anchor, loc, positions,
                                                      memberOf(anchor, kind,
                                                               ix(anchor, j))),
                                          x0),
                                      cell)
                            .first);
                  Value out = arith::ConstantOp::create(
                      anchor, loc, anchor.getI1Type(),
                      anchor.getBoolAttr(false));
                  for (unsigned p : outside) {
                    SmallVector<double> weights = type.getPlaceWeights(kind, p);
                    Value c;
                    for (unsigned j = 1; j < m; ++j) {
                      if (weights[j] == 0.0)
                        continue;
                      Value term = arith::MulFOp::create(
                          anchor, loc,
                          vector::BroadcastOp::create(
                              anchor, loc, v3(f64),
                              createReal(anchor, loc, f64, weights[j])),
                          h64[j - 1]);
                      c = c ? Value(arith::AddFOp::create(anchor, loc, c, term))
                            : term;
                    }
                    if (!c)
                      continue;
                    Value q = vector::ReductionOp::create(
                        anchor, loc, vector::CombiningKind::ADD,
                        arith::MulFOp::create(anchor, loc, c, c));
                    out = arith::OrIOp::create(
                        anchor, loc, out,
                        arith::CmpFOp::create(
                            anchor, loc, arith::CmpFPredicate::UGT, q,
                            createReal(anchor, loc, f64,
                                       e * e * (1.0 - std::ldexp(1.0, -40)))));
                  }
                  setFlag(anchor, out, 2);
                }
                scf::YieldOp::create(anchor, loc);
              },
              [&](OpBuilder &member, Location) {
                // Member k >= 1: its offset, the image of its bond nearest
                // the anchor, and its distance from the anchor against the
                // kind's radius, which covers every site whose weights lie
                // in [0, 1] (the convex rule).
                Value particle = memberOf(member, kind, k);
                auto [wide, narrow] = emitBondImage(
                    member, loc,
                    arith::SubFOp::create(
                        member, loc, loadElement(member, loc, positions, particle),
                        x0),
                    cell);
                (void)wide;
                storeElement(
                    member, loc, narrow, frames.offsets,
                    arith::SubIOp::create(
                        member, loc,
                        arith::AddIOp::create(
                            member, loc,
                            arith::MulIOp::create(member, loc, place,
                                                  ix(member, M - 1)),
                            k),
                        ix(member, 1)));
                storeFields(member, particle, k);
                setFlag(member, beyond32(member, narrow, e), 2);
                scf::YieldOp::create(member, loc);
              });
          scf::YieldOp::create(at, loc);
        });
      }
    });
  }
  // The flags are read where the refresh needs them, after the launches
  // that come between (the reciprocal sum): U3 of #795. A unit beyond its
  // radius stops the run there.
  OpBuilder before(refresh);
  Value placeholder = arith::ConstantOp::create(
      before, loc, before.getI1Type(), before.getBoolAttr(false));
  scf::IfOp::create(before, loc, placeholder, [&](OpBuilder &stop, Location) {
    func::CallOp::create(stop, loc,
                         getOrDeclare("mdrtSegmentsStopExtent",
                                      stop.getFunctionType({}, {})),
                         ValueRange());
    scf::YieldOp::create(stop, loc);
  });
  Value no = arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                       builder.getBoolAttr(false));
  Value unbuilt = arith::XOrIOp::create(
      builder, loc, valid,
      arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                builder.getBoolAttr(true)));
  replaceWithFlags(builder, loc, used, {unbuilt, no, no},
                   {op.getMoved(), op.getStale(), placeholder});
  placeholder.getDefiningOp()->erase();
  return success();
}

/// The pruning of the records: a warp a record, each entry tested at the
/// positions of the reference points in the frames of their groups
/// (emitPruneFrames) against the inner reach of the record's segment,
/// r_c + prune_skin + e_f + e_g widened as the build widens its reach; the
/// entries kept fill the front of the inner record, in their order. The
/// records that keep entries are the active units (D268).
Lowering::SegmentsPrune
Lowering::getSegmentsPrune(OpBuilder &builder, Location loc,
                           const Neighbors &structure, Value box,
                           double innerReach) {
  const SegmentedState &units = *structure.segmented;
  unsigned K = units.kinds;
  SegmentsPrune prune;
  prune.segments = (K + 1) * (K + 2) / 2;
  prune.ctx = getPruneContext(builder, loc, structure, box, innerReach);
  Type f32 = builder.getF32Type();
  Type f64 = builder.getF64Type();
  // The widening of the build, 3e-6 of the sum of the edges (and of the
  // magnitudes of the tilts), and the square of each segment's inner reach.
  Value sum = vector::ReductionOp::create(
      builder, loc, vector::CombiningKind::ADD,
      prune.ctx.triclinic ? Value(math::AbsFOp::create(builder, loc, box))
                          : box);
  Value widening = arith::MulFOp::create(builder, loc, sum,
                                         createReal(builder, loc, f64, 3.0e-6));
  for (unsigned f = 0; f <= K; ++f)
    for (unsigned g = 0; g <= f; ++g) {
      // Kind f at rank K - f; the rest, kind K, at rank 0.
      double ef = units.extents[K - f], eg = units.extents[K - g];
      Value widened = arith::AddFOp::create(
          builder, loc,
          createReal(builder, loc, f64, getSegmentReach(innerReach, ef, eg)),
          widening);
      prune.reach2.push_back(arith::TruncFOp::create(
          builder, loc, f32,
          arith::MulFOp::create(builder, loc, widened, widened)));
    }
  auto slot = [&](MdrtGroupsSlot which) {
    return getGroupsBuffer(builder, loc, structure.handle, which);
  };
  prune.entries = slot(GROUPS_RECORD_ENTRIES);
  prune.masks = slot(GROUPS_RECORD_MASKS);
  prune.groups = slot(GROUPS_RECORD_GROUPS);
  prune.counts = slot(GROUPS_RECORD_COUNTS);
  prune.offsets = slot(GROUPS_SEGMENT_OFFSETS);
  return prune;
}

Value Lowering::emitSegmentsPruneRecord(OpBuilder &b, Location loc,
                                        const SegmentsPrune &prune, Value w,
                                        Value lane, Value base, Value cursor,
                                        Value low, Value high) {
  Type i32 = b.getI32Type();
  Type f32 = b.getF32Type();
  auto vector3 = VectorType::get({3}, f32);
  const InnerLists &inner = prune.ctx.inner;
  Value placed = prune.ctx.placed, box32 = prune.ctx.box32;
  bool triclinic = prune.ctx.triclinic;
  unsigned S = prune.segments;
  auto constant32 = [&](OpBuilder &c, int64_t v) -> Value {
    return arith::ConstantOp::create(c, loc, i32, c.getI32IntegerAttr(v));
  };
  auto toIndex = [&](OpBuilder &c, Value v) -> Value {
    return arith::IndexCastOp::create(c, loc, c.getIndexType(), v);
  };
  Value w32 = arith::IndexCastOp::create(b, loc, i32, w);
  // The segment of the record.
  Value segment = createIndex(b, loc, 0);
  for (unsigned t = 1; t < S; ++t) {
    Value begins = memref::LoadOp::create(b, loc, prune.offsets,
                                          ValueRange{createIndex(b, loc, t)});
    Value past =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, w32, begins);
    segment =
        arith::SelectOp::create(b, loc, past, createIndex(b, loc, t), segment);
  }
  Value r2 = prune.reach2[0];
  for (unsigned t = 1; t < S; ++t)
    r2 = arith::SelectOp::create(
        b, loc,
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, segment,
                              createIndex(b, loc, t)),
        prune.reach2[t], r2);
  Value group = memref::LoadOp::create(b, loc, prune.groups, ValueRange{w});
  Value count = memref::LoadOp::create(b, loc, prune.counts, ValueRange{w});
  // The reference points of the group, in every lane.
  Value u = arith::AndIOp::create(b, loc, lane, constant32(b, 15));
  Value member = toIndex(
      b, arith::AddIOp::create(
             b, loc, arith::MulIOp::create(b, loc, group, constant32(b, 16)),
             u));
  Value mine = loadElement(b, loc, placed, member);
  SmallVector<Value> members;
  for (int64_t p = 0; p != 16; ++p) {
    SmallVector<Value> parts;
    for (int64_t c = 0; c != 3; ++c)
      parts.push_back(
          gpu::ShuffleOp::create(b, loc,
                                 vector::ExtractOp::create(b, loc, mine, c),
                                 constant32(b, p), constant32(b, 32),
                                 gpu::ShuffleMode::IDX)
              .getShuffleResult());
    members.push_back(vector::FromElementsOp::create(b, loc, vector3, parts));
  }
  Value below = kernels::emitLanesBelow(b, loc, lane);
  Value from0 = arith::MulIOp::create(b, loc, w, createIndex(b, loc, 64));
  Value kept = constant32(b, 0);
  for (int64_t half = 0; half != 2; ++half) {
    Value e = arith::AddIOp::create(b, loc, lane, constant32(b, 32 * half));
    Value has =
        arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, e, count);
    Value at = arith::AddIOp::create(
        b, loc, from0,
        toIndex(b, arith::SelectOp::create(b, loc, has, e, constant32(b, 0))));
    Value entry = arith::SelectOp::create(
        b, loc, has, memref::LoadOp::create(b, loc, prune.entries, ValueRange{at}),
        constant32(b, 0));
    Value mask = arith::SelectOp::create(
        b, loc, has, memref::LoadOp::create(b, loc, prune.masks, ValueRange{at}),
        constant32(b, 0));
    Value position = loadElement(b, loc, placed, toIndex(b, entry));
    int64_t width = getEntryShiftBits(triclinic);
    int64_t offset = getEntryShiftOffset(triclinic);
    SmallVector<Value> cells;
    for (int64_t axis = 0; axis != 3; ++axis) {
      Value bits = arith::AndIOp::create(
          b, loc,
          arith::ShRUIOp::create(b, loc, mask, constant32(b, 16 + width * axis)),
          constant32(b, (1 << width) - 1));
      cells.push_back(arith::SIToFPOp::create(
          b, loc, f32, arith::SubIOp::create(b, loc, bits, constant32(b, offset))));
    }
    position = arith::AddFOp::create(
        b, loc, position,
        emitLatticeShift(b, loc,
                         vector::FromElementsOp::create(b, loc, vector3, cells),
                         box32));
    Value kept16 = constant32(b, 0);
    for (int64_t p = 0; p != 16; ++p) {
      Value d = arith::SubFOp::create(b, loc, members[p], position);
      Value dd = vector::ReductionOp::create(
          b, loc, vector::CombiningKind::ADD, arith::MulFOp::create(b, loc, d, d));
      Value within =
          arith::CmpFOp::create(b, loc, arith::CmpFPredicate::OLE, dd, r2);
      Value bit = constant32(b, 1 << p);
      Value had = arith::CmpIOp::create(
          b, loc, arith::CmpIPredicate::ne,
          arith::AndIOp::create(b, loc, mask, bit), constant32(b, 0));
      kept16 = arith::SelectOp::create(
          b, loc, arith::AndIOp::create(b, loc, had, within),
          arith::OrIOp::create(b, loc, kept16, bit), kept16);
    }
    Value keep = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                       kept16, constant32(b, 0));
    Value ballot = kernels::emitWarpBallot(b, loc, keep);
    Value before = kernels::emitWarpRank(b, loc, ballot, below);
    Value from = arith::AddIOp::create(b, loc, cursor, kept);
    Value number = arith::AddIOp::create(b, loc, from, before);
    Value writes = keep;
    if (low)
      writes = arith::AndIOp::create(
          b, loc, keep,
          arith::AndIOp::create(
              b, loc,
              arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sge, number,
                                    low),
              arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, number,
                                    high)));
    scf::IfOp::create(b, loc, writes, [&](OpBuilder &d, Location) {
      Value to = arith::AddIOp::create(
          d, loc, base,
          toIndex(d, low ? Value(arith::SubIOp::create(d, loc, number, low))
                         : number));
      memref::StoreOp::create(d, loc, entry, inner.entries, ValueRange{to});
      memref::StoreOp::create(
          d, loc,
          arith::OrIOp::create(
              d, loc, arith::AndIOp::create(d, loc, mask, constant32(d, ~0xFFFF)),
              kept16),
          inner.masks, ValueRange{to});
      scf::YieldOp::create(d, loc);
    });
    kept = arith::AddIOp::create(b, loc, kept, kernels::emitWarpCount(b, loc, ballot));
  }
  return kept;
}

void Lowering::emitSegmentsRecordActive(OpBuilder &b, Location loc,
                                        const SegmentsPrune &prune, Value w,
                                        Value kept) {
  Type i32 = b.getI32Type();
  auto constant32 = [&](OpBuilder &c, int64_t v) -> Value {
    return arith::ConstantOp::create(c, loc, i32, c.getI32IntegerAttr(v));
  };
  scf::IfOp::create(
      b, loc,
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, kept,
                            constant32(b, 0)),
      [&](OpBuilder &d, Location) {
        emitAtomicAddI32(d, loc, prune.ctx.prune.runSums,
                         arith::DivUIOp::create(d, loc, w, createIndex(d, loc, 32)),
                         constant32(d, 1));
        emitAtomicAddI32(
            d, loc, prune.ctx.prune.wideSums,
            arith::DivUIOp::create(d, loc, w, createIndex(d, loc, 1024)),
            constant32(d, 1));
        scf::YieldOp::create(d, loc);
      });
}

void Lowering::emitSegmentsPrune(OpBuilder &builder, Location loc,
                                 const Neighbors &structure, Value positions,
                                 Value box, double innerReach) {
  emitPruneFrames(builder, loc, structure, positions, box);
  SegmentsPrune prune =
      getSegmentsPrune(builder, loc, structure, box, innerReach);
  Type i32 = builder.getI32Type();
  Value records = arith::IndexCastOp::create(
      builder, loc, builder.getIndexType(),
      memref::LoadOp::create(builder, loc, structure.sizes,
                             ValueRange{createIndex(builder, loc, 2)}));
  Value warp32 = createIndex(builder, loc, 32);
  launchOver(
      builder, loc, arith::MulIOp::create(builder, loc, records, warp32),
      [&](OpBuilder &b, Value thread) {
        Value w = arith::DivUIOp::create(b, loc, thread, warp32);
        Value lane = arith::IndexCastOp::create(
            b, loc, i32, arith::RemUIOp::create(b, loc, thread, warp32));
        Value zero = arith::ConstantOp::create(b, loc, i32,
                                               b.getI32IntegerAttr(0));
        Value kept = emitSegmentsPruneRecord(
            b, loc, prune, w, lane,
            arith::MulIOp::create(b, loc, w, createIndex(b, loc, 64)), zero);
        Value lead =
            arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, lane, zero);
        scf::IfOp::create(b, loc, lead, [&](OpBuilder &c, Location) {
          memref::StoreOp::create(c, loc, kept, prune.ctx.inner.counts,
                                  ValueRange{w});
          emitSegmentsRecordActive(c, loc, prune, w, kept);
          scf::YieldOp::create(c, loc);
        });
      });
  emitActiveUnits(builder, loc, prune.ctx);
}

/// A build in the storage form, where no loop over steps carries the list
/// (md-exec-reuse-neighbors moves the others out): the state and one build
/// at the op.
LogicalResult
Lowering::lowerBuildSegmentedPairs(md_exec::BuildSegmentedPairsOp op) {
  return op.emitOpError()
         << "builds a list of units in place; run 'md-exec-reuse-neighbors' "
            "to give it an empty list and a refresh";
}

void Lowering::emitStopNotNumbers(OpBuilder &builder, Location loc,
                                  Value notNumbers) {
  // A position that is not a number would send every particle into one
  // bin of the build, which sorts a bin in one thread: the builds give such
  // a position no place and count it, and the run, which has failed by
  // then, stops with a word (D107).
  Type wide = builder.getI64Type();
  Value failed = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::ne, notNumbers,
      arith::ConstantOp::create(builder, loc, wide,
                                builder.getI64IntegerAttr(0)));
  scf::IfOp::create(builder, loc, failed, [&](OpBuilder &then, Location) {
    func::CallOp::create(
        then, loc,
        getOrDeclare("mdrtStopNotNumbers", then.getFunctionType({wide}, {})),
        ValueRange{notNumbers});
    scf::YieldOp::create(then, loc);
  });
}

LogicalResult Lowering::emitBuild(OpBuilder &builder, Location loc,
                                  const Neighbors &structure, Value positions,
                                  Value box, double reach,
                                  double cellWidth) {
  if (structure.groups) {
    if (failed(emitGroupsBuild(builder, loc, structure, positions, box,
                               reach)))
      return failure();
    // The block of each group's list by its number, for the prunings of a
    // dual list until the next build (D268); a build by a
    // refresh that does not prune can precede the first pruning.
    emitGroupsBlockIndex(builder, loc, structure);
    return finishBuild(builder, loc, structure, positions, box);
  }
  Type real = cast<MemRefType>(positions.getType()).getElementType();
  if (failed(addMatrixBuild(real)))
    return failure();

  Value reachValue = createReal(builder, loc, real, reach);
  Value leastValue = createReal(builder, loc, real, cellWidth);
  Value boxValue = convertReal(builder, loc, box, real);
  // A triclinic cell is searched in its fractional coordinates, whose cells
  // have the widths of the cell between its faces.
  bool tilted = isTriclinic(box);
  Value widthsValue =
      tilted ? emitFaceWidths(builder, loc, boxValue) : boxValue;

  // The width of the cells follows from the density, which is known when
  // the structure is built.
  auto choose = cast<func::FuncOp>(SymbolTable::lookupSymbolIn(
      module, getInstanceName(cellWidthName, real)));
  Value widthValue =
      func::CallOp::create(builder, loc, choose,
                           ValueRange{structure.size, widthsValue, reachValue,
                                      leastValue})
          .getResult(0);

  // The search enters the excluded pairs as the particle itself; without
  // them it takes a buffer of no elements, which has no rows (RaggedRows.h).
  Value excluded = structure.excluded;
  Value noExcluded;
  if (!excluded) {
    MemRefType type =
        getDeviceType({ShapedType::kDynamic}, builder.getI32Type());
    noExcluded = createDeviceBuffer(builder, loc, type,
                                    ValueRange{createIndex(builder, loc, 0)});
    excluded = noExcluded;
  }
  auto build = cast<func::FuncOp>(SymbolTable::lookupSymbolIn(
      module,
      getInstanceName(tilted ? std::string(buildNeighborsName) + "_triclinic"
                             : std::string(buildNeighborsName),
                      real)));
  // Build; if a row was too narrow to hold the neighbors of a particle,
  // the runtime makes the rows wider, and the build is made again.
  Type wide = builder.getI64Type();
  auto again = scf::WhileOp::create(builder, loc, TypeRange(), ValueRange());
  {
    Block *before = builder.createBlock(&again.getBefore());
    OpBuilder at = OpBuilder::atBlockEnd(before);
    Value entries = getMatrixEntries(at, loc, structure.handle);
    SmallVector<Value, 9> operands = {positions, boxValue};
    if (tilted)
      operands.push_back(widthsValue);
    operands.append({reachValue, widthValue, excluded, structure.counts,
                     entries, structure.order});
    auto built = func::CallOp::create(at, loc, build, operands);
    Value largest = built.getResult(0);
    emitStopNotNumbers(
        at, loc, arith::IndexCastOp::create(at, loc, wide, built.getResult(1)));
    Value width =
        memref::DimOp::create(at, loc, entries, createIndex(at, loc, 1));
    Value tooMany = arith::CmpIOp::create(
        at, loc, arith::CmpIPredicate::ugt, largest, width);
    scf::IfOp::create(at, loc, tooMany, [&](OpBuilder &then, Location) {
      func::CallOp::create(
          then, loc,
          getOrDeclare(growMatrixName,
                       then.getFunctionType({wide, wide}, {})),
          ValueRange{structure.handle,
                     arith::IndexCastOp::create(then, loc, wide, largest)});
      scf::YieldOp::create(then, loc);
    });
    scf::ConditionOp::create(at, loc, tooMany, ValueRange());
    Block *after = builder.createBlock(&again.getAfter());
    OpBuilder close = OpBuilder::atBlockEnd(after);
    scf::YieldOp::create(close, loc);
  }
  builder.setInsertionPointAfter(again);

  // The runtime counts the builds, for the log of the run.
  func::CallOp::create(
      builder, loc,
      getOrDeclare(countBuildName, builder.getFunctionType({}, {})),
      ValueRange());

  if (noExcluded) {
    Value plain = memref::MemorySpaceCastOp::create(
        builder, loc,
        MemRefType::get({ShapedType::kDynamic}, builder.getI32Type()),
        noExcluded);
    gpu::DeallocOp::create(builder, loc, /*asyncToken=*/Type(),
                           /*asyncDependencies=*/ValueRange(), plain);
  }

  if (failed(finishBuild(builder, loc, structure, positions, box)))
    return failure();
  if (structure.edges)
    emitEdgeSlots(builder, loc, structure, positions, box, reach);
  return success();
}

Value Lowering::getMatrixEntries(OpBuilder &builder, Location loc,
                                Value handle) {
  MemRefType type = getDeviceType(
      {ShapedType::kDynamic, ShapedType::kDynamic}, builder.getI32Type());
  func::FuncOp getter = getOrDeclare(
      matrixEntriesName,
      builder.getFunctionType({builder.getI64Type()}, {type}));
  getter->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
  return func::CallOp::create(builder, loc, getter, ValueRange{handle})
      .getResult(0);
}

//===----------------------------------------------------------------------===//
// The pairs of images of a learned potential (D277)
//===----------------------------------------------------------------------===//

Value Lowering::getEdgesBuffer(OpBuilder &builder, Location loc, Value handle,
                               int64_t which) {
  Type wide = builder.getI64Type();
  Type narrow = builder.getI32Type();
  MemRefType any =
      getDeviceType({ShapedType::kDynamic, ShapedType::kDynamic}, narrow);
  func::FuncOp getter = getOrDeclare(
      edgesBufferName, builder.getFunctionType({wide, wide}, {any}));
  getter->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
  Value buffer =
      func::CallOp::create(
          builder, loc, getter,
          ValueRange{handle, arith::ConstantOp::create(
                                 builder, loc, wide,
                                 builder.getI64IntegerAttr(which))})
          .getResult(0);
  return memref::CastOp::create(
      builder, loc,
      getDeviceType({ShapedType::kDynamic, which == 0 ? 4 : 5}, narrow),
      buffer);
}

/// Visits the images `s` of the displacement `d` (three f64) in the cell
/// `box` (a vector of three edges, or of six for a triclinic cell) whose
/// displacement d + s H has each component within `reach`: the s_c of
/// [(-d_z - reach) / c_z, (-d_z + reach) / c_z], for each the s_b of the
/// same range of the y component over b_y, and for each the s_a of that of
/// the x component over a_x, as the lower-triangular cell orders them
/// (docs/triclinic.md, Section 2). `visit` takes the image (three i32),
/// the squared length of d + s H, and the count carried, and returns the
/// count carried on. A range is at most 1024 a side, so that a cell or a
/// displacement that is not a number gives loops that end (#168).
static Value forImages(
    OpBuilder &builder, Location loc, Value d, Value box, double reach,
    Value carried,
    function_ref<Value(OpBuilder &, Value, Value, Value, Value, Value)>
        visit) {
  Type real = builder.getF64Type();
  Type narrow = builder.getI32Type();
  auto constant = [&](OpBuilder &b, double value) -> Value {
    return arith::ConstantOp::create(b, loc, real, b.getF64FloatAttr(value));
  };
  auto element = [&](OpBuilder &b, Value vector, int64_t k) -> Value {
    return vector::ExtractOp::create(b, loc, vector, k);
  };
  auto mul = [&](OpBuilder &b, Value x, Value y) -> Value {
    return arith::MulFOp::create(b, loc, x, y);
  };
  auto add = [&](OpBuilder &b, Value x, Value y) -> Value {
    return arith::AddFOp::create(b, loc, x, y);
  };
  bool tilted = isTriclinic(box);
  Value ax = element(builder, box, 0), by = element(builder, box, 1),
        cz = element(builder, box, 2);
  Value bx = tilted ? element(builder, box, 3) : constant(builder, 0.0);
  Value cx = tilted ? element(builder, box, 4) : constant(builder, 0.0);
  Value cy = tilted ? element(builder, box, 5) : constant(builder, 0.0);
  Value dx = element(builder, d, 0), dy = element(builder, d, 1),
        dz = element(builder, d, 2);
  Value one = arith::ConstantOp::create(builder, loc, narrow,
                                        builder.getI32IntegerAttr(1));
  // The whole numbers k with |u + k L| <= reach, as the range [low, high).
  auto range = [&](OpBuilder &b, Value u, Value length) {
    Value r = constant(b, reach);
    Value most = constant(b, 1024.0), least = constant(b, -1024.0);
    Value minus = arith::NegFOp::create(b, loc, u);
    Value low = math::CeilOp::create(
        b, loc,
        arith::DivFOp::create(b, loc, arith::SubFOp::create(b, loc, minus, r),
                              length));
    Value high = math::FloorOp::create(
        b, loc,
        arith::DivFOp::create(b, loc, arith::AddFOp::create(b, loc, minus, r),
                              length));
    low = arith::MinNumFOp::create(
        b, loc, arith::MaxNumFOp::create(b, loc, low, least), most);
    high = arith::MinNumFOp::create(
        b, loc, arith::MaxNumFOp::create(b, loc, high, least), most);
    Value lowWhole = arith::FPToSIOp::create(b, loc, narrow, low);
    Value highWhole = arith::AddIOp::create(
        b, loc, arith::FPToSIOp::create(b, loc, narrow, high), one);
    return std::make_pair(lowWhole, highWhole);
  };
  auto real64 = [&](OpBuilder &b, Value whole) -> Value {
    return arith::SIToFPOp::create(b, loc, real, whole);
  };
  auto [lowC, highC] = range(builder, dz, cz);
  auto overC = scf::ForOp::create(
      builder, loc, lowC, highC, one, ValueRange{carried},
      [&](OpBuilder &bc, Location, Value sc, ValueRange carriedC) {
        Value fc = real64(bc, sc);
        Value z = add(bc, dz, mul(bc, fc, cz));
        Value y1 = add(bc, dy, mul(bc, fc, cy));
        Value x1 = add(bc, dx, mul(bc, fc, cx));
        Value zz = mul(bc, z, z);
        auto [lowB, highB] = range(bc, y1, by);
        auto overB = scf::ForOp::create(
            bc, loc, lowB, highB, one, carriedC,
            [&](OpBuilder &bb, Location, Value sb, ValueRange carriedB) {
              Value fb = real64(bb, sb);
              Value y = add(bb, y1, mul(bb, fb, by));
              Value x2 = add(bb, x1, mul(bb, fb, bx));
              Value zy = add(bb, zz, mul(bb, y, y));
              auto [lowA, highA] = range(bb, x2, ax);
              auto overA = scf::ForOp::create(
                  bb, loc, lowA, highA, one, carriedB,
                  [&](OpBuilder &ba, Location, Value sa,
                      ValueRange carriedA) {
                    Value x = add(ba, x2, mul(ba, real64(ba, sa), ax));
                    Value r2 = add(ba, zy, mul(ba, x, x));
                    scf::YieldOp::create(
                        ba, loc,
                        visit(ba, sa, sb, sc, r2, carriedA.front()));
                  });
              scf::YieldOp::create(bb, loc, overA.getResults());
            });
        scf::YieldOp::create(bc, loc, overB.getResults());
      });
  return overC.getResult(0);
}

/// For the particle at `place` of the last build of a matrix, its
/// candidates: every image `s` of each particle `j` of its row, and of the
/// particle `i` itself but the image 0, with |x_j - x_i + s H| < `member`
/// at `positions` (f64) in the cell `box`, in the order of the row, then of
/// the images (forImages). `taken` takes `i`, `j` (i32), the image, and the
/// count of the candidates before, and is emitted where the candidate is
/// taken. Returns `i` (index) and the count of the candidates, which are
/// meaningful only where `placed` (also returned) holds: a place that the
/// build left empty (D107) has none.
struct CandidateWalk {
  Value placed, particle, count;
};
static CandidateWalk forCandidates(
    OpBuilder &builder, Location loc, Value order, Value counts,
    Value entries, Value positions, Value box, double member, Value place,
    function_ref<void(OpBuilder &, Value, Value, Value, Value, Value, Value)>
        taken) {
  Type narrow = builder.getI32Type();
  Type index = builder.getIndexType();
  auto whole = [&](OpBuilder &b, int64_t value) -> Value {
    return arith::ConstantOp::create(b, loc, narrow,
                                     b.getI32IntegerAttr(value));
  };
  Value at = memref::LoadOp::create(builder, loc, order, ValueRange{place});
  Value zero32 = whole(builder, 0);
  CandidateWalk walk;
  walk.placed = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::sge,
                                      at, zero32);
  Value safeAt = arith::SelectOp::create(builder, loc, walk.placed, at, zero32);
  Value i = arith::IndexCastOp::create(builder, loc, index, safeAt);
  walk.particle = i;
  Value xi = loadElement(builder, loc, positions, i);
  // An empty place visits nothing.
  Value row = arith::IndexCastOp::create(
      builder, loc, index,
      memref::LoadOp::create(builder, loc, counts, ValueRange{place}));
  Value total = arith::SelectOp::create(
      builder, loc, walk.placed,
      arith::AddIOp::create(builder, loc, row, createIndex(builder, loc, 1)),
      createIndex(builder, loc, 0));
  Value self = arith::IndexCastOp::create(builder, loc, narrow, place);
  Value limit2 = createReal(builder, loc, builder.getF64Type(),
                            member * member);
  auto loop = scf::ForOp::create(
      builder, loc, createIndex(builder, loc, 0), total,
      createIndex(builder, loc, 1), ValueRange{zero32},
      [&](OpBuilder &b, Location, Value k, ValueRange found) {
        // The entry k of the row, or the place itself after the row.
        Value inRow =
            arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, k, row);
        Value last = arith::SubIOp::create(
            b, loc, arith::MaxUIOp::create(b, loc, row, createIndex(b, loc, 1)),
            createIndex(b, loc, 1));
        Value safe = arith::MinUIOp::create(b, loc, k, last);
        Value entry =
            memref::LoadOp::create(b, loc, entries, ValueRange{place, safe});
        Value q = arith::SelectOp::create(b, loc, inRow, entry, self);
        // A row enters an excluded pair as the place itself; the
        // neighborhood of the edges excludes none, and the particle's own
        // images come after the row, once.
        Value repeated = arith::AndIOp::create(
            b, loc, inRow,
            arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, q, self));
        auto skip = scf::IfOp::create(b, loc, TypeRange{narrow}, repeated,
                                      /*withElseRegion=*/true);
        {
          OpBuilder same = skip.getThenBodyBuilder();
          scf::YieldOp::create(same, loc, found.front());
        }
        {
          OpBuilder other = skip.getElseBodyBuilder();
          Value jValue = memref::LoadOp::create(
              other, loc, order,
              ValueRange{arith::IndexCastOp::create(other, loc, index, q)});
          Value j = arith::IndexCastOp::create(other, loc, index, jValue);
          Value d = arith::SubFOp::create(
              other, loc, loadElement(other, loc, positions, j), xi);
          Value isSelf = arith::CmpIOp::create(
              other, loc, arith::CmpIPredicate::eq, j, i);
          Value counted = forImages(
              other, loc, d, box, member, found.front(),
              [&](OpBuilder &v, Value sa, Value sb, Value sc, Value r2,
                  Value carried) -> Value {
                auto isZero = [&](Value s) -> Value {
                  return arith::CmpIOp::create(v, loc,
                                               arith::CmpIPredicate::eq, s,
                                               whole(v, 0));
                };
                Value zeroShift = arith::AndIOp::create(
                    v, loc, arith::AndIOp::create(v, loc, isZero(sa),
                                                  isZero(sb)),
                    isZero(sc));
                Value itself =
                    arith::AndIOp::create(v, loc, isSelf, zeroShift);
                Value within = arith::CmpFOp::create(
                    v, loc, arith::CmpFPredicate::OLT, r2, limit2);
                Value notItself = arith::XOrIOp::create(
                    v, loc, itself,
                    arith::ConstantOp::create(v, loc, v.getI1Type(),
                                              v.getBoolAttr(true)));
                Value take = arith::AndIOp::create(v, loc, within, notItself);
                auto when = scf::IfOp::create(v, loc, TypeRange{narrow}, take,
                                              /*withElseRegion=*/true);
                {
                  OpBuilder then = when.getThenBodyBuilder();
                  taken(then, i, jValue, sa, sb, sc, carried);
                  scf::YieldOp::create(
                      then, loc,
                      arith::AddIOp::create(then, loc, carried,
                                            whole(then, 1))
                          .getResult());
                }
                {
                  OpBuilder otherwise = when.getElseBodyBuilder();
                  scf::YieldOp::create(otherwise, loc, carried);
                }
                return when.getResult(0);
              });
          scf::YieldOp::create(other, loc, counted);
        }
        scf::YieldOp::create(b, loc, skip.getResult(0));
      });
  walk.count = loop.getResult(0);
  return walk;
}

void Lowering::emitEdgeSlots(OpBuilder &builder, Location loc,
                             const Neighbors &structure, Value positions,
                             Value box, double reach) {
  Type narrow = builder.getI32Type();
  Type wide = builder.getI64Type();
  // A candidate is an image within the reach at the build, with a margin
  // for the rounding of the test of the refresh: a pair within the cutoff
  // at a configuration for which the structure is valid was within the
  // reach here (`md_exec.refresh_neighbors`, D80).
  double member = reach * (1.0 + 1e-6);
  Value order = structure.order, counts = structure.counts;
  Value entries = getMatrixEntries(builder, loc, structure.handle);
  Value edgeCounts = structure.edgeCounts;
  Value edgeOffsets = structure.edgeOffsets;
  Value hostCounts = structure.hostEdgeCounts;
  Value hostOffsets = structure.hostEdgeOffsets;
  auto none = [](OpBuilder &, Value, Value, Value, Value, Value, Value) {};

  // The candidates of each particle; a particle that the build gave no
  // place (D107), which stops the run, has none.
  launchOver(builder, loc, structure.size, [&](OpBuilder &body, Value i) {
    memref::StoreOp::create(
        body, loc,
        arith::ConstantOp::create(body, loc, narrow, body.getI32IntegerAttr(0)),
        edgeCounts, ValueRange{i});
  });
  launchOver(builder, loc, structure.size, [&](OpBuilder &body, Value place) {
    CandidateWalk walk = forCandidates(body, loc, order, counts, entries,
                                       positions, box, member, place, none);
    scf::IfOp::create(body, loc, walk.placed, [&](OpBuilder &then, Location) {
      memref::StoreOp::create(then, loc, walk.count, edgeCounts,
                              ValueRange{walk.particle});
      scf::YieldOp::create(then, loc);
    });
  });

  // Their offsets, on the host: the build has waited for the device, and
  // waits for this copy. A count beyond int32 stops the run.
  createTransfer(builder, loc, hostCounts, edgeCounts);
  Value zero64 =
      arith::ConstantOp::create(builder, loc, wide, builder.getI64IntegerAttr(0));
  memref::StoreOp::create(
      builder, loc, arith::TruncIOp::create(builder, loc, narrow, zero64),
      hostOffsets, ValueRange{createIndex(builder, loc, 0)});
  auto sums = scf::ForOp::create(
      builder, loc, createIndex(builder, loc, 0), structure.size,
      createIndex(builder, loc, 1), ValueRange{zero64},
      [&](OpBuilder &b, Location, Value i, ValueRange sum) {
        Value count = arith::ExtSIOp::create(
            b, loc, wide, memref::LoadOp::create(b, loc, hostCounts, i));
        Value next = arith::AddIOp::create(b, loc, sum.front(), count);
        Value after = arith::AddIOp::create(b, loc, i, createIndex(b, loc, 1));
        memref::StoreOp::create(
            b, loc, arith::TruncIOp::create(b, loc, narrow, next), hostOffsets,
            ValueRange{after});
        scf::YieldOp::create(b, loc, next);
      });
  Value length = sums.getResult(0);
  Value tooMany = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::sgt, length,
      arith::ConstantOp::create(builder, loc, wide,
                                builder.getI64IntegerAttr(INT32_MAX)));
  // The runtime stops at a negative length.
  Value reserved = arith::SelectOp::create(
      builder, loc, tooMany,
      arith::ConstantOp::create(builder, loc, wide,
                                builder.getI64IntegerAttr(-1)),
      length);
  Value serial =
      func::CallOp::create(
          builder, loc,
          getOrDeclare(reserveEdgesName,
                       builder.getFunctionType({wide, wide}, {wide})),
          ValueRange{structure.edgesHandle, reserved})
          .getResult(0);
  memref::StoreOp::create(builder, loc, serial, structure.edgeSerial,
                          ValueRange{});
  createTransfer(builder, loc, edgeOffsets, hostOffsets);

  // The candidates in their slots, in the same order.
  Value candidates = getEdgesBuffer(builder, loc, structure.edgesHandle, 0);
  launchOver(builder, loc, structure.size, [&](OpBuilder &body, Value place) {
    Value at = memref::LoadOp::create(body, loc, order, ValueRange{place});
    Value placed = arith::CmpIOp::create(
        body, loc, arith::CmpIPredicate::sge, at,
        arith::ConstantOp::create(body, loc, narrow,
                                  body.getI32IntegerAttr(0)));
    Value safeAt = arith::SelectOp::create(
        body, loc, placed, at,
        arith::ConstantOp::create(body, loc, narrow,
                                  body.getI32IntegerAttr(0)));
    Value i = arith::IndexCastOp::create(body, loc, body.getIndexType(),
                                         safeAt);
    Value begin = memref::LoadOp::create(body, loc, edgeOffsets, ValueRange{i});
    Value end = memref::LoadOp::create(
        body, loc, edgeOffsets,
        ValueRange{arith::AddIOp::create(body, loc, i,
                                         createIndex(body, loc, 1))});
    Value room = arith::SubIOp::create(body, loc, end, begin);
    forCandidates(
        body, loc, order, counts, entries, positions, box, member, place,
        [&](OpBuilder &b, Value, Value j, Value sa, Value sb, Value sc,
            Value before) {
          // The same candidates as counted; a slot beyond the particle's
          // would be another's, and is not written.
          Value fits = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt,
                                             before, room);
          scf::IfOp::create(b, loc, fits, [&](OpBuilder &then, Location) {
            Value slot = arith::IndexCastOp::create(
                then, loc, then.getIndexType(),
                arith::AddIOp::create(then, loc, begin, before));
            Value values[4] = {j, sa, sb, sc};
            for (int64_t c = 0; c != 4; ++c)
              memref::StoreOp::create(then, loc, values[c], candidates,
                                      ValueRange{slot, createIndex(then, loc,
                                                                   c)});
            scf::YieldOp::create(then, loc);
          });
        });
  });
}

LogicalResult Lowering::lowerBuildEdges(md_exec::BuildEdgesOp op) {
  if (!op.isStorageForm())
    return op.emitOpError() << "is not in the storage form; run "
                               "'md-exec-assign-storage' first";
  Neighbors structure;
  if (failed(getNeighbors(op, op.getNeighbors(), structure)))
    return failure();
  if (!structure.edges)
    return op.emitOpError() << "the neighbor structure is not a matrix that "
                               "keeps the slots of the pairs of images";
  Location loc = op.getLoc();
  OpBuilder builder(op);
  setPurpose(op);
  emitEdgesWithin(builder, loc, structure, op.getPositions(),
                op.getCellMutable().get(), op.getCutoff().convertToDouble());
  op.getResult(0).replaceAllUsesWith(
      getEdgesBuffer(builder, loc, structure.edgesHandle, 1));
  op.getResult(1).replaceAllUsesWith(structure.edgeCounts);
  op.getResult(2).replaceAllUsesWith(structure.edgeOffsets);
  op.getResult(3).replaceAllUsesWith(
      memref::LoadOp::create(builder, loc, structure.edgeSerial, ValueRange{}));
  return success();
}

void Lowering::emitEdgesWithin(OpBuilder &builder, Location loc,
                             const Neighbors &structure, Value positions,
                             Value box, double cutoff) {
  Type narrow = builder.getI32Type();
  Value candidates = getEdgesBuffer(builder, loc, structure.edgesHandle, 0);
  Value slots = getEdgesBuffer(builder, loc, structure.edgesHandle, 1);
  Value offsets = structure.edgeOffsets, counts = structure.edgeCounts;

  // Each particle's candidates, those within the cutoff now first, in the
  // order of the candidates, then the others from the end of its slots.
  launchOver(builder, loc, structure.size, [&](OpBuilder &body, Value i) {
    Value i32 = arith::IndexCastOp::create(body, loc, narrow, i);
    Value begin = arith::IndexCastOp::create(
        body, loc, body.getIndexType(),
        memref::LoadOp::create(body, loc, offsets, ValueRange{i}));
    Value end = arith::IndexCastOp::create(
        body, loc, body.getIndexType(),
        memref::LoadOp::create(
            body, loc, offsets,
            ValueRange{arith::AddIOp::create(body, loc, i,
                                             createIndex(body, loc, 1))}));
    Value xi = loadElement(body, loc, positions, i);
    Value limit2 =
        createReal(body, loc, body.getF64Type(), cutoff * cutoff);
    auto loop = scf::ForOp::create(
        body, loc, begin, end, createIndex(body, loc, 1),
        ValueRange{begin, end},
        [&](OpBuilder &b, Location, Value k, ValueRange ends) {
          Value row[4];
          for (int64_t c = 0; c != 4; ++c)
            row[c] = memref::LoadOp::create(
                b, loc, candidates, ValueRange{k, createIndex(b, loc, c)});
          Value j = arith::IndexCastOp::create(b, loc, b.getIndexType(),
                                               row[0]);
          SmallVector<Value, 3> cells;
          for (int64_t c = 1; c != 4; ++c)
            cells.push_back(
                arith::SIToFPOp::create(b, loc, b.getF64Type(), row[c]));
          Value shift = emitLatticeShift(
              b, loc,
              vector::FromElementsOp::create(
                  b, loc, VectorType::get({3}, b.getF64Type()), cells),
              box);
          // In f64, whatever the type of the positions: a loop of batched
          // stages in mixed precision takes them in f32.
          Type f64 = b.getF64Type();
          Value d = arith::AddFOp::create(
              b, loc,
              arith::SubFOp::create(
                  b, loc,
                  convertReal(b, loc, loadElement(b, loc, positions, j), f64),
                  convertReal(b, loc, xi, f64)),
              shift);
          Value d2 = arith::MulFOp::create(b, loc, d, d);
          Value r2 = vector::ReductionOp::create(
              b, loc, vector::CombiningKind::ADD, d2);
          Value within = arith::CmpFOp::create(
              b, loc, arith::CmpFPredicate::OLT, r2, limit2);
          Value back =
              arith::SubIOp::create(b, loc, ends[1], createIndex(b, loc, 1));
          Value slot = arith::SelectOp::create(b, loc, within, ends[0], back);
          Value values[5] = {i32, row[0], row[1], row[2], row[3]};
          for (int64_t c = 0; c != 5; ++c)
            memref::StoreOp::create(b, loc, values[c], slots,
                                    ValueRange{slot, createIndex(b, loc, c)});
          Value front = arith::SelectOp::create(
              b, loc, within,
              arith::AddIOp::create(b, loc, ends[0], createIndex(b, loc, 1)),
              ends[0]);
          Value rear = arith::SelectOp::create(b, loc, within, ends[1], back);
          scf::YieldOp::create(b, loc, ValueRange{front, rear});
        });
    Value strict = arith::SubIOp::create(body, loc, loop.getResult(0), begin);
    memref::StoreOp::create(
        body, loc, arith::IndexCastOp::create(body, loc, narrow, strict),
        counts, ValueRange{i});
  });
}

GroupBuffers Lowering::getGroupsBuffers(OpBuilder &builder, Location loc,
                                       Value handle) {
  Type wide = builder.getI64Type();
  MemRefType type =
      getDeviceType({ShapedType::kDynamic}, builder.getI32Type());
  func::FuncOp getter = getOrDeclare(
      groupsBufferName, builder.getFunctionType({wide, wide}, {type}));
  getter->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
  auto get = [&](MdrtGroupsSlot which) -> Value {
    return func::CallOp::create(
               builder, loc, getter,
               ValueRange{handle, arith::ConstantOp::create(
                                      builder, loc, wide,
                                      builder.getI64IntegerAttr(which))})
        .getResult(0);
  };
  GroupBuffers buffers;
  buffers.order = get(GROUPS_ORDER);
  buffers.counts = get(GROUPS_COUNTS);
  buffers.entries = get(GROUPS_ENTRIES);
  buffers.masks = get(GROUPS_MASKS);
  buffers.units = get(GROUPS_UNIT_GROUPS);
  buffers.ordinals = get(GROUPS_UNIT_ORDINALS);
  buffers.shifts = get(GROUPS_SHIFTS);
  return buffers;
}

Value Lowering::getGroupsBuffer(OpBuilder &builder, Location loc,
                                Value handle, MdrtGroupsSlot which) {
  Type wide = builder.getI64Type();
  MemRefType type =
      getDeviceType({ShapedType::kDynamic}, builder.getI32Type());
  func::FuncOp getter = getOrDeclare(
      groupsBufferName, builder.getFunctionType({wide, wide}, {type}));
  getter->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
  return func::CallOp::create(
             builder, loc, getter,
             ValueRange{handle, arith::ConstantOp::create(
                                    builder, loc, wide,
                                    builder.getI64IntegerAttr(which))})
      .getResult(0);
}

InnerLists Lowering::getInnerLists(OpBuilder &builder, Location loc,
                                   Value handle) {
  return {getGroupsBuffer(builder, loc, handle, GROUPS_INNER_ENTRIES),
          getGroupsBuffer(builder, loc, handle, GROUPS_INNER_MASKS),
          getGroupsBuffer(builder, loc, handle, GROUPS_INNER_COUNTS)};
}

PruneBuffers Lowering::getPruneBuffers(OpBuilder &builder, Location loc,
                                       Value handle) {
  PruneBuffers buffers;
  buffers.blockOf = getGroupsBuffer(builder, loc, handle, GROUPS_BLOCK_OF);
  buffers.activeUnits = getGroupsBuffer(builder, loc, handle, GROUPS_ACTIVE_UNITS);
  buffers.activeCount = getGroupsBuffer(builder, loc, handle, GROUPS_ACTIVE_COUNT);
  buffers.runSums = getGroupsBuffer(builder, loc, handle, GROUPS_ACTIVE_RUNS);
  buffers.wideSums = getGroupsBuffer(builder, loc, handle, GROUPS_ACTIVE_WIDE_RUNS);
  return buffers;
}

Value Lowering::getGroupsPlaced(OpBuilder &builder, Location loc,
                                Value handle) {
  Type wide = builder.getI64Type();
  MemRefType type =
      getDeviceType({ShapedType::kDynamic, 3}, builder.getF32Type());
  func::FuncOp getter = getOrDeclare(
      placedGroupsName, builder.getFunctionType({wide}, {type}));
  getter->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
  return func::CallOp::create(builder, loc, getter, ValueRange{handle})
      .getResult(0);
}

std::pair<Value, Value> Lowering::getGroupsShape(OpBuilder &builder,
                                                 Location loc,
                                                 const Neighbors &structure) {
  auto size = [&](int64_t which) -> Value {
    return arith::IndexCastOp::create(
        builder, loc, builder.getIndexType(),
        memref::LoadOp::create(builder, loc, structure.sizes,
                               ValueRange{createIndex(builder, loc, which)}));
  };
  Value groups = arith::DivUIOp::create(builder, loc, size(0),
                                        createIndex(builder, loc, 16));
  // The blocks of a group at most: of its longest list.
  Value stride = arith::CeilDivUIOp::create(builder, loc, size(1),
                                            createIndex(builder, loc, 64));
  stride = arith::MaxUIOp::create(builder, loc, stride,
                                  createIndex(builder, loc, 1));
  return {groups, stride};
}

Value Lowering::takesFusedPruning(OpBuilder &builder, Location loc,
                                  const Neighbors &structure,
                                  int64_t least) {
  Value groups = getGroupsShape(builder, loc, structure).first;
  return arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::uge, groups,
      createIndex(builder, loc, least));
}

void Lowering::emitGroupsBlockIndex(OpBuilder &builder, Location loc,
                                    const Neighbors &structure) {
  Type i32 = builder.getI32Type();
  Type wide = builder.getI64Type();
  auto [groups, stride] = getGroupsShape(builder, loc, structure);
  Value blocks = arith::IndexCastOp::create(
      builder, loc, builder.getIndexType(),
      memref::LoadOp::create(builder, loc, structure.sizes,
                             ValueRange{createIndex(builder, loc, 2)}));
  // A row of `stride` blocks for each group; the runtime makes room for
  // them before the buffer is taken.
  func::CallOp::create(
      builder, loc,
      getOrDeclare(reserveBlockOfName,
                   builder.getFunctionType({wide, wide}, {})),
      ValueRange{structure.handle,
                 arith::IndexCastOp::create(
                     builder, loc, wide,
                     arith::MulIOp::create(builder, loc, groups, stride))});
  GroupBuffers buffers = getGroupsBuffers(builder, loc, structure.handle);
  Value blockOf = getGroupsBuffer(builder, loc, structure.handle, GROUPS_BLOCK_OF);
  launchOver(builder, loc, blocks, [&](OpBuilder &b, Value block) {
    Value group = arith::IndexCastOp::create(
        b, loc, b.getIndexType(),
        memref::LoadOp::create(b, loc, buffers.units, ValueRange{block}));
    Value ordinal = arith::IndexCastOp::create(
        b, loc, b.getIndexType(),
        memref::LoadOp::create(b, loc, buffers.ordinals, ValueRange{block}));
    memref::StoreOp::create(
        b, loc, arith::IndexCastOp::create(b, loc, i32, block), blockOf,
        ValueRange{arith::AddIOp::create(
            b, loc, arith::MulIOp::create(b, loc, group, stride), ordinal)});
  });
}

void Lowering::emitFramePositions(
    OpBuilder &builder, Location loc, const GroupBuffers &buffers,
    Value places, Value positions, Value box, Value placed, Value reference,
    Value particles, ArrayRef<std::pair<Value, Value>> cleared) {
  Type i32 = builder.getI32Type();
  Type f64 = builder.getF64Type();
  auto vector3 = VectorType::get({3}, builder.getF32Type());
  auto constant32 = [&](OpBuilder &b, int64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, i32, b.getI32IntegerAttr(v));
  };
  auto when = [&](OpBuilder &b, Value condition,
                  function_ref<void(OpBuilder &)> fill) {
    scf::IfOp::create(b, loc, condition, [&](OpBuilder &then, Location) {
      fill(then);
      scf::YieldOp::create(then, loc);
    });
  };
  Value count = places;
  if (reference)
    count = arith::MaxUIOp::create(builder, loc, count, particles);
  for (auto [buffer, length] : cleared)
    count = arith::MaxUIOp::create(builder, loc, count, length);
  launchOver(builder, loc, count, [&](OpBuilder &b, Value item) {
    // The positions as they are stored, particle by particle, in their
    // order: the configuration of a pruning (D268).
    if (reference)
      when(b,
           arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, item,
                                 particles),
           [&](OpBuilder &c) {
             storeElement(c, loc, loadElement(c, loc, positions, item),
                          reference, item);
           });
    when(b,
         arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, item,
                               places),
         [&](OpBuilder &c) {
           Value place = item;
           Value at = memref::LoadOp::create(c, loc, buffers.order,
                                             ValueRange{place});
           // An empty place takes the frame of the particle 0, as the loop
           // over pairs gives it, which no pair reads.
           Value empty = arith::CmpIOp::create(
               c, loc, arith::CmpIPredicate::slt, at, constant32(c, 0));
           Value particle = arith::SelectOp::create(
               c, loc, empty, createIndex(c, loc, 0),
               arith::IndexCastOp::create(c, loc, c.getIndexType(), at));
           Value packed = memref::LoadOp::create(c, loc, buffers.shifts,
                                                 ValueRange{place});
           SmallVector<Value> cells;
           for (int64_t k = 0; k != 3; ++k) {
             Value bits = arith::AndIOp::create(
                 c, loc,
                 arith::ShRUIOp::create(c, loc, packed, constant32(c, 10 * k)),
                 constant32(c, 1023));
             cells.push_back(arith::SIToFPOp::create(
                 c, loc, f64,
                 arith::SubIOp::create(c, loc, bits, constant32(c, 512))));
           }
           Value shift = emitLatticeShift(
               c, loc,
               vector::FromElementsOp::create(c, loc,
                                              VectorType::get({3}, f64), cells),
               box);
           storeElement(
               c, loc,
               arith::TruncFOp::create(
                   c, loc, vector3,
                   arith::AddFOp::create(
                       c, loc, loadElement(c, loc, positions, particle),
                       shift)),
               placed, place);
         });
    for (auto [buffer, length] : cleared)
      when(b,
           arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, item,
                                 length),
           [&, buffer = buffer](OpBuilder &c) {
             memref::StoreOp::create(c, loc, constant32(c, 0), buffer,
                                     ValueRange{item});
           });
  });
}

/// Adds `value`, an i32, to element `index` of the buffer of the device
/// `buffer` of i32, atomically.
static void emitAtomicAddI32(OpBuilder &b, Location loc, Value buffer,
                             Value index, Value value) {
  Type wide = b.getI64Type();
  Value base = arith::IndexCastOp::create(
      b, loc, wide,
      memref::ExtractAlignedPointerAsIndexOp::create(b, loc, buffer));
  Value address = arith::AddIOp::create(
      b, loc, base,
      arith::MulIOp::create(
          b, loc, arith::IndexCastOp::create(b, loc, wide, index),
          arith::ConstantOp::create(b, loc, wide, b.getI64IntegerAttr(4))));
  Value pointer = LLVM::IntToPtrOp::create(
      b, loc, LLVM::LLVMPointerType::get(b.getContext(), 1), address);
  LLVM::AtomicRMWOp::create(b, loc, LLVM::AtomicBinOp::add, pointer, value,
                            LLVM::AtomicOrdering::monotonic,
                            StringRef("device"));
}

void Lowering::emitPruneFrames(OpBuilder &builder, Location loc,
                               const Neighbors &structure, Value positions,
                               Value box) {
  // Remember the cell of the pruning; the kernel of the frames below
  // remembers the configuration.
  for (int64_t c = 0; c < getCellSize(); ++c)
    memref::StoreOp::create(builder, loc,
                            vector::ExtractOp::create(builder, loc, box, c),
                            structure.prunedBox,
                            ValueRange{createIndex(builder, loc, c)});
  func::CallOp::create(
      builder, loc,
      getOrDeclare("mdrtCountPrune", builder.getFunctionType({}, {})),
      ValueRange());

  GroupBuffers buffers = getGroupsBuffers(builder, loc, structure.handle);
  PruneBuffers prune = getPruneBuffers(builder, loc, structure.handle);
  Value placed = getGroupsPlaced(builder, loc, structure.handle);
  Value index = createIndex(builder, loc, 0);
  Value places = arith::IndexCastOp::create(
      builder, loc, builder.getIndexType(),
      memref::LoadOp::create(builder, loc, structure.sizes,
                             ValueRange{index}));
  Value blocks = arith::IndexCastOp::create(
      builder, loc, builder.getIndexType(),
      memref::LoadOp::create(builder, loc, structure.sizes,
                             ValueRange{createIndex(builder, loc, 2)}));
  Value runs = arith::CeilDivUIOp::create(builder, loc, blocks,
                                          createIndex(builder, loc, 32));
  Value wideRuns = arith::CeilDivUIOp::create(
      builder, loc, blocks, createIndex(builder, loc, 1024));

  // The positions of the places in the frames of their groups, in f32, as
  // the loop over pairs takes them (D95, D101), which the loop that follows
  // at the same positions takes as they are (lowerGroupPairFor); the
  // configuration of the pruning, in place of a copy; and the counts of the
  // active units of the runs, and of all, from zero: a build that placed no
  // particle (D107) leaves no block, and no kernel below counts them.
  emitFramePositions(builder, loc, buffers, places, positions, box, placed,
                     structure.prunedReference, structure.size,
                     {{prune.runSums, runs},
                      {prune.wideSums, wideRuns},
                      {prune.activeCount, createIndex(builder, loc, 1)}});

  // The loops over pairs at these positions may take the frames as they are
  // (lowerGroupPairFor).
  memref::StoreOp::create(
      builder, loc,
      arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                builder.getBoolAttr(true)),
      structure.prunedNow, ValueRange{});
}

PruneContext Lowering::getPruneContext(OpBuilder &builder, Location loc,
                                       const Neighbors &structure, Value box,
                                       double reach) {
  Type f32 = builder.getF32Type();
  Type f64 = builder.getF64Type();
  Type index = builder.getIndexType();
  PruneContext ctx;
  ctx.buffers = getGroupsBuffers(builder, loc, structure.handle);
  ctx.inner = getInnerLists(builder, loc, structure.handle);
  ctx.prune = getPruneBuffers(builder, loc, structure.handle);
  ctx.placed = getGroupsPlaced(builder, loc, structure.handle);
  std::tie(ctx.groups, ctx.stride) = getGroupsShape(builder, loc, structure);
  ctx.triclinic = isTriclinic(box);
  // The reach widened as the build widens it: by 3e-6 of the sum of the
  // edges, far more than the rounding of the positions to f32 can move a
  // distance, so that every pair within the reach in f64 is kept.
  // For a triclinic cell, the diagonal and the magnitudes of the tilts.
  Value sum = vector::ReductionOp::create(
      builder, loc, vector::CombiningKind::ADD,
      ctx.triclinic ? Value(math::AbsFOp::create(builder, loc, box)) : box);
  Value widened = arith::AddFOp::create(
      builder, loc, createReal(builder, loc, f64, reach),
      arith::MulFOp::create(builder, loc, sum,
                            createReal(builder, loc, f64, 3.0e-6)));
  ctx.reach2 = arith::TruncFOp::create(
      builder, loc, f32, arith::MulFOp::create(builder, loc, widened, widened));
  ctx.box32 = arith::TruncFOp::create(
      builder, loc,
      VectorType::get({cast<VectorType>(box.getType()).getNumElements()}, f32),
      box);
  // The blocks of the outer list, in runs of 32 and of 1024, for the active
  // units.
  ctx.blocks = arith::IndexCastOp::create(
      builder, loc, index,
      memref::LoadOp::create(builder, loc, structure.sizes,
                             ValueRange{createIndex(builder, loc, 2)}));
  ctx.runs = arith::CeilDivUIOp::create(builder, loc, ctx.blocks,
                                        createIndex(builder, loc, 32));
  ctx.wideRuns = arith::CeilDivUIOp::create(builder, loc, ctx.blocks,
                                            createIndex(builder, loc, 1024));
  return ctx;
}

void Lowering::emitGroupsPrune(OpBuilder &builder, Location loc,
                               const Neighbors &structure, Value positions,
                               Value box, double reach) {
  emitPruneFrames(builder, loc, structure, positions, box);
  PruneContext ctx = getPruneContext(builder, loc, structure, box, reach);
  Value warp32 = createIndex(builder, loc, 32);
  // A warp for each group (emitPruneGroup).
  launchOver(builder, loc,
             arith::MulIOp::create(builder, loc, ctx.groups, warp32),
             [&](OpBuilder &b, Value thread) {
               Value group = arith::DivUIOp::create(b, loc, thread, warp32);
               Value lane = arith::IndexCastOp::create(
                   b, loc, b.getI32Type(),
                   arith::RemUIOp::create(b, loc, thread, warp32));
               emitPruneGroup(b, loc, ctx, group, lane);
             });
  emitActiveUnits(builder, loc, ctx);
}

Value Lowering::emitPruneGroup(OpBuilder &b, Location loc,
                               const PruneContext &ctx, Value group,
                               Value lane) {
  Type i32 = b.getI32Type();
  Type f32 = b.getF32Type();
  auto vector3 = VectorType::get({3}, f32);
  auto constant32 = [&](OpBuilder &b, int64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, i32, b.getI32IntegerAttr(v));
  };
  auto toIndex = [&](OpBuilder &b, Value v) -> Value {
    return arith::IndexCastOp::create(b, loc, b.getIndexType(), v);
  };
  const GroupBuffers &buffers = ctx.buffers;
  const InnerLists &inner = ctx.inner;
  const PruneBuffers &prune = ctx.prune;
  Value placed = ctx.placed;
  Value stride = ctx.stride;
  Value reach2 = ctx.reach2;
  Value box32 = ctx.box32;
  // The blocks of each group in the order of its list, made at the build
  // (emitGroupsBlockIndex).
  Value blockOf = prune.blockOf;

  // The warp takes the entries of the outer list of the group in their
  // order, 32 at a time, and writes those with a pair within the reach to
  // the front of the blocks of the group, in their order (a ballot and a
  // count of the bits below each lane), so that the inner list fills its
  // blocks and adds no order of its own to that of the outer list.
  Value count = memref::LoadOp::create(b, loc, buffers.counts,
                                       ValueRange{group});
  Value base = arith::MulIOp::create(b, loc, group, stride);
  // The particles of the group, in every lane.
  Value u = arith::AndIOp::create(b, loc, lane, constant32(b, 15));
  Value member = arith::AddIOp::create(
      b, loc,
      arith::MulIOp::create(b, loc, group, createIndex(b, loc, 16)),
      toIndex(b, u));
  Value mine = loadElement(b, loc, placed, member);
  Value width = constant32(b, 32);
  SmallVector<Value> members;
  for (int64_t p = 0; p != 16; ++p) {
    SmallVector<Value> parts;
    for (int64_t c = 0; c != 3; ++c)
      parts.push_back(
          gpu::ShuffleOp::create(
              b, loc, vector::ExtractOp::create(b, loc, mine, c),
              constant32(b, p), width, gpu::ShuffleMode::IDX)
              .getShuffleResult());
    members.push_back(
        vector::FromElementsOp::create(b, loc, vector3, parts));
  }
  Value below = kernels::emitLanesBelow(b, loc, lane);
  // The slot of entry `e` of the list of the group.
  auto slotOf = [&](OpBuilder &c, Value e) -> Value {
    Value block = memref::LoadOp::create(
        c, loc, blockOf,
        ValueRange{arith::AddIOp::create(
            c, loc, base,
            toIndex(c, arith::DivUIOp::create(c, loc, e,
                                              constant32(c, 64))))});
    return arith::AddIOp::create(
        c, loc,
        arith::MulIOp::create(c, loc, toIndex(c, block),
                              createIndex(c, loc, 64)),
        toIndex(c, arith::RemUIOp::create(c, loc, e,
                                          constant32(c, 64))));
  };
  auto rounds = scf::ForOp::create(
      b, loc, constant32(b, 0), count, constant32(b, 32),
      ValueRange{constant32(b, 0)},
      [&](OpBuilder &c, Location, Value first, ValueRange carried) {
        Value kept = carried[0];
        Value e = arith::AddIOp::create(c, loc, first, lane);
        Value has = arith::CmpIOp::create(
            c, loc, arith::CmpIPredicate::slt, e, count);
        Value at = slotOf(
            c, arith::SelectOp::create(c, loc, has, e, first));
        Value entry = memref::LoadOp::create(c, loc, buffers.entries,
                                             ValueRange{at});
        Value mask = arith::SelectOp::create(
            c, loc, has,
            memref::LoadOp::create(c, loc, buffers.masks,
                                   ValueRange{at}),
            constant32(c, 0));
        // The entry in the frame of the group: moved by the whole
        // cells, or lattice vectors, of the shift in its mask (D95,
        // D115).
        Value position = loadElement(
            c, loc, placed,
            toIndex(c, arith::SelectOp::create(c, loc, has, entry,
                                               constant32(c, 0))));
        int64_t width = getEntryShiftBits(ctx.triclinic);
        int64_t offset = getEntryShiftOffset(ctx.triclinic);
        SmallVector<Value> cells;
        for (int64_t axis = 0; axis != 3; ++axis) {
          Value bits = arith::AndIOp::create(
              c, loc,
              arith::ShRUIOp::create(c, loc, mask,
                                     constant32(c, 16 + width * axis)),
              constant32(c, (1 << width) - 1));
          cells.push_back(arith::SIToFPOp::create(
              c, loc, f32,
              arith::SubIOp::create(c, loc, bits,
                                    constant32(c, offset))));
        }
        position = arith::AddFOp::create(
            c, loc, position,
            emitLatticeShift(
                c, loc,
                vector::FromElementsOp::create(c, loc, vector3, cells),
                box32));
        // The bits of the pairs still within the reach.
        Value kept16 = constant32(c, 0);
        for (int64_t p = 0; p != 16; ++p) {
          Value d = arith::SubFOp::create(c, loc, members[p], position);
          Value r2 = vector::ReductionOp::create(
              c, loc, vector::CombiningKind::ADD,
              arith::MulFOp::create(c, loc, d, d));
          Value within = arith::CmpFOp::create(
              c, loc, arith::CmpFPredicate::OLE, r2, reach2);
          Value bit = constant32(c, 1 << p);
          Value had = arith::CmpIOp::create(
              c, loc, arith::CmpIPredicate::ne,
              arith::AndIOp::create(c, loc, mask, bit),
              constant32(c, 0));
          kept16 = arith::SelectOp::create(
              c, loc, arith::AndIOp::create(c, loc, had, within),
              arith::OrIOp::create(c, loc, kept16, bit), kept16);
        }
        Value keep = arith::CmpIOp::create(
            c, loc, arith::CmpIPredicate::ne, kept16, constant32(c, 0));
        // A warp compaction (CompactionEmitter.h).
        Value ballot = kernels::emitWarpBallot(c, loc, keep);
        Value before = kernels::emitWarpRank(c, loc, ballot, below);
        scf::IfOp::create(c, loc, keep, [&](OpBuilder &d, Location) {
          Value to = slotOf(d, arith::AddIOp::create(d, loc, kept,
                                                     before));
          memref::StoreOp::create(d, loc, entry, inner.entries,
                                  ValueRange{to});
          memref::StoreOp::create(
              d, loc,
              arith::OrIOp::create(
                  d, loc,
                  arith::AndIOp::create(d, loc, mask,
                                        constant32(d, ~0xFFFF)),
                  kept16),
              inner.masks, ValueRange{to});
          scf::YieldOp::create(d, loc);
        });
        scf::YieldOp::create(
            c, loc,
            ValueRange{arith::AddIOp::create(
                c, loc, kept, kernels::emitWarpCount(c, loc, ballot))});
      });
  // The entries that each block of the group keeps: its blocks fill
  // in order.
  Value kept = rounds.getResult(0);
  Value blocksOfGroup = arith::CeilDivUIOp::create(b, loc, count,
                                                   constant32(b, 64));
  scf::ForOp::create(
      b, loc, lane, blocksOfGroup, constant32(b, 32), ValueRange(),
      [&](OpBuilder &c, Location, Value k, ValueRange) {
        Value block = memref::LoadOp::create(
            c, loc, blockOf,
            ValueRange{arith::AddIOp::create(c, loc, base,
                                             toIndex(c, k))});
        Value left = arith::SubIOp::create(
            c, loc, kept,
            arith::MulIOp::create(c, loc, k, constant32(c, 64)));
        Value held = arith::MaxSIOp::create(
            c, loc,
            arith::MinSIOp::create(c, loc, left, constant32(c, 64)),
            constant32(c, 0));
        memref::StoreOp::create(c, loc, held, inner.counts,
                                ValueRange{toIndex(c, block)});
        // A block that holds entries is an active unit: it counts in
        // its runs of 32 and 1024 blocks (D268).
        scf::IfOp::create(
            c, loc,
            arith::CmpIOp::create(c, loc, arith::CmpIPredicate::sgt,
                                  held, constant32(c, 0)),
            [&](OpBuilder &d, Location) {
              Value at = toIndex(d, block);
              emitAtomicAddI32(
                  d, loc, prune.runSums,
                  arith::DivUIOp::create(d, loc, at,
                                         createIndex(d, loc, 32)),
                  constant32(d, 1));
              emitAtomicAddI32(
                  d, loc, prune.wideSums,
                  arith::DivUIOp::create(d, loc, at,
                                         createIndex(d, loc, 1024)),
                  constant32(d, 1));
              scf::YieldOp::create(d, loc);
            });
        scf::YieldOp::create(c, loc);
      });
  return kept;
}

void Lowering::emitActiveUnits(OpBuilder &builder, Location loc,
                               const PruneContext &ctx) {
  Type i32 = builder.getI32Type();
  auto constant32 = [&](OpBuilder &b, int64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, i32, b.getI32IntegerAttr(v));
  };
  auto toIndex = [&](OpBuilder &b, Value v) -> Value {
    return arith::IndexCastOp::create(b, loc, b.getIndexType(), v);
  };
  const InnerLists &inner = ctx.inner;
  const PruneBuffers &prune = ctx.prune;
  Value blocks = ctx.blocks, runs = ctx.runs;
  Value warp32 = createIndex(builder, loc, 32);
  // The active units (D268): the blocks that hold entries of
  // the inner list, in the order of the blocks, as the loop over pairs took
  // all blocks before, so that it launches no work for a block that the
  // pruning left empty. A warp for each run of 32 blocks: an active block
  // follows those of the runs of 1024 blocks before its own (their counts),
  // of the runs of 32 before its own in that run of 1024 (their counts), and
  // of the blocks before it in its run (a ballot).
  launchOver(
      builder, loc, arith::MulIOp::create(builder, loc, runs, warp32),
      [&](OpBuilder &b, Value block) {
        Value run = arith::DivUIOp::create(b, loc, block, warp32);
        Value laneIndex = arith::RemUIOp::create(b, loc, block, warp32);
        Value lane = arith::IndexCastOp::create(b, loc, i32, laneIndex);
        Value wide = arith::DivUIOp::create(b, loc, run, warp32);
        Value inside = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult,
                                             block, blocks);
        Value held = memref::LoadOp::create(
            b, loc, inner.counts,
            ValueRange{arith::SelectOp::create(b, loc, inside, block,
                                               createIndex(b, loc, 0))});
        Value active = arith::AndIOp::create(
            b, loc, inside,
            arith::CmpIOp::create(b, loc, arith::CmpIPredicate::sgt, held,
                                  constant32(b, 0)));
        // A warp compaction (CompactionEmitter.h).
        Value ballot = kernels::emitWarpBallot(b, loc, active);
        Value below = kernels::emitLanesBelow(b, loc, lane);
        Value rank = kernels::emitWarpRank(b, loc, ballot, below);
        // The runs of 1024 blocks before this one, a lane each in turn.
        Value earlier =
            scf::ForOp::create(
                b, loc, laneIndex, wide, warp32, ValueRange{constant32(b, 0)},
                [&](OpBuilder &c, Location, Value j, ValueRange carried) {
                  scf::YieldOp::create(
                      c, loc,
                      ValueRange{arith::AddIOp::create(
                          c, loc, carried[0],
                          memref::LoadOp::create(c, loc, prune.wideSums,
                                                 ValueRange{j}))});
                })
                .getResult(0);
        // The runs of 32 before this one in its run of 1024, a lane each.
        Value near = arith::AddIOp::create(
            b, loc, arith::MulIOp::create(b, loc, wide, warp32), laneIndex);
        Value before = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult,
                                             near, run);
        earlier = arith::AddIOp::create(
            b, loc, earlier,
            arith::SelectOp::create(
                b, loc, before,
                memref::LoadOp::create(
                    b, loc, prune.runSums,
                    ValueRange{arith::SelectOp::create(
                        b, loc, before, near, createIndex(b, loc, 0))}),
                constant32(b, 0)));
        earlier = kernels::emitWarpReduce(b, loc, earlier,
                                          kernels::Combiner::Add);
        scf::IfOp::create(b, loc, active, [&](OpBuilder &c, Location) {
          memref::StoreOp::create(
              c, loc, arith::IndexCastOp::create(c, loc, i32, block),
              prune.activeUnits,
              ValueRange{toIndex(c, arith::AddIOp::create(c, loc, earlier,
                                                          rank))});
          scf::YieldOp::create(c, loc);
        });
        // The first lane of the last run writes the number of all.
        Value last = arith::AndIOp::create(
            b, loc,
            arith::CmpIOp::create(
                b, loc, arith::CmpIPredicate::eq, run,
                arith::SubIOp::create(b, loc, runs, createIndex(b, loc, 1))),
            arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, lane,
                                  constant32(b, 0)));
        scf::IfOp::create(b, loc, last, [&](OpBuilder &c, Location) {
          memref::StoreOp::create(
              c, loc,
              arith::AddIOp::create(c, loc, earlier,
                                    kernels::emitWarpCount(c, loc, ballot)),
              prune.activeCount, ValueRange{createIndex(c, loc, 0)});
          scf::YieldOp::create(c, loc);
        });
      });
}

void Lowering::emitPruneCheck(OpBuilder &builder, Location loc,
                              const Neighbors &structure, Value positions,
                              Value box, double cutoff) {
  Type i32 = builder.getI32Type();
  Type f32 = builder.getF32Type();
  Type wide = builder.getI64Type();
  auto vector3 = VectorType::get({3}, f32);
  auto constant32 = [&](OpBuilder &b, int64_t v) -> Value {
    return arith::ConstantOp::create(b, loc, i32, b.getI32IntegerAttr(v));
  };
  auto toIndex = [&](OpBuilder &b, Value v) -> Value {
    return arith::IndexCastOp::create(b, loc, b.getIndexType(), v);
  };
  GroupBuffers buffers = getGroupsBuffers(builder, loc, structure.handle);
  InnerLists inner = getInnerLists(builder, loc, structure.handle);
  PruneBuffers prune = getPruneBuffers(builder, loc, structure.handle);
  auto size = [&](int64_t which) -> Value {
    return toIndex(builder, memref::LoadOp::create(
                                builder, loc, structure.sizes,
                                ValueRange{createIndex(builder, loc, which)}));
  };
  Value places = size(0), blocks = size(2);
  // The frames of this step's positions, apart from those of the pruning,
  // in a buffer of the room of the places, as those of a loop over the
  // groups (D312).
  Value placed = createDeviceBuffer(
      builder, loc, getDeviceType({ShapedType::kDynamic, 3}, f32),
      ValueRange{memref::DimOp::create(builder, loc, buffers.order,
                                       createIndex(builder, loc, 0))});
  emitFramePositions(builder, loc, buffers, places, positions, box, placed,
                     Value(), Value(), {});
  // The two counts, from zero.
  Value counts = createDeviceBuffer(
      builder, loc, getDeviceType({2}, i32), ValueRange());
  launchOver(builder, loc, createIndex(builder, loc, 2),
             [&](OpBuilder &b, Value slot) {
               memref::StoreOp::create(b, loc, constant32(b, 0), counts,
                                       ValueRange{slot});
             });
  Value box32 = arith::TruncFOp::create(
      builder, loc,
      VectorType::get({cast<VectorType>(box.getType()).getNumElements()}, f32),
      box);
  float cutoff2 = static_cast<float>(cutoff * cutoff);
  // The pairs within the cutoff of entry `slot` of `entries` and `masks`,
  // of the group `group`, if `valid`.
  auto countPairs = [&](OpBuilder &o, Value group, Value slot, Value entries,
                        Value masks, Value valid) -> Value {
    Value entry = arith::SelectOp::create(
        o, loc, valid,
        memref::LoadOp::create(o, loc, entries, ValueRange{slot}),
        constant32(o, 0));
    Value mask = arith::SelectOp::create(
        o, loc, valid,
        memref::LoadOp::create(o, loc, masks, ValueRange{slot}),
        constant32(o, 0));
    Value position = loadElement(o, loc, placed, toIndex(o, entry));
    int64_t width = getEntryShiftBits(isTriclinic(box));
    int64_t offset = getEntryShiftOffset(isTriclinic(box));
    SmallVector<Value> cells;
    for (int64_t axis = 0; axis != 3; ++axis)
      cells.push_back(arith::SIToFPOp::create(
          o, loc, f32,
          arith::SubIOp::create(
              o, loc,
              arith::AndIOp::create(
                  o, loc,
                  arith::ShRUIOp::create(o, loc, mask,
                                         constant32(o, 16 + width * axis)),
                  constant32(o, (1 << width) - 1)),
              constant32(o, offset))));
    position = arith::AddFOp::create(
        o, loc, position,
        emitLatticeShift(
            o, loc, vector::FromElementsOp::create(o, loc, vector3, cells),
            box32));
    Value pairs = constant32(o, 0);
    for (int64_t q = 0; q != 16; ++q) {
      Value member = loadElement(
          o, loc, placed,
          arith::AddIOp::create(
              o, loc,
              arith::MulIOp::create(o, loc, group, createIndex(o, loc, 16)),
              createIndex(o, loc, q)));
      Value d = arith::SubFOp::create(o, loc, member, position);
      Value r2 = vector::ReductionOp::create(
          o, loc, vector::CombiningKind::ADD,
          arith::MulFOp::create(o, loc, d, d));
      Value within = arith::AndIOp::create(
          o, loc,
          arith::CmpFOp::create(
              o, loc, arith::CmpFPredicate::OLE, r2,
              arith::ConstantOp::create(o, loc, f32,
                                        o.getF32FloatAttr(cutoff2))),
          arith::CmpIOp::create(
              o, loc, arith::CmpIPredicate::ne,
              arith::AndIOp::create(o, loc, mask, constant32(o, 1 << q)),
              constant32(o, 0)));
      pairs = arith::AddIOp::create(
          o, loc, pairs, arith::ExtUIOp::create(o, loc, i32, within));
    }
    return pairs;
  };
  Value c64 = createIndex(builder, loc, 64);
  Value slots = arith::MulIOp::create(builder, loc, blocks, c64);
  // The outer list: every block of every group.
  launchOver(builder, loc, slots, [&](OpBuilder &b, Value t) {
    Value block = arith::DivUIOp::create(b, loc, t, c64);
    Value slot = arith::RemUIOp::create(b, loc, t, c64);
    Value group = toIndex(
        b, memref::LoadOp::create(b, loc, buffers.units, ValueRange{block}));
    Value ordinal = toIndex(
        b, memref::LoadOp::create(b, loc, buffers.ordinals, ValueRange{block}));
    Value count = toIndex(
        b, memref::LoadOp::create(b, loc, buffers.counts, ValueRange{group}));
    Value valid = arith::CmpIOp::create(
        b, loc, arith::CmpIPredicate::ult,
        arith::AddIOp::create(
            b, loc, arith::MulIOp::create(b, loc, ordinal, c64), slot),
        count);
    emitAtomicAddI32(b, loc, counts, createIndex(b, loc, 0),
                     countPairs(b, group, t, buffers.entries, buffers.masks,
                                valid));
  });
  // The inner list: the blocks of the active units only, so that a unit
  // that they leave out loses its pairs.
  launchOver(builder, loc, slots, [&](OpBuilder &b, Value t) {
    Value i = arith::DivUIOp::create(b, loc, t, c64);
    Value slot = arith::RemUIOp::create(b, loc, t, c64);
    Value active = arith::CmpIOp::create(
        b, loc, arith::CmpIPredicate::ult, i,
        toIndex(b, memref::LoadOp::create(b, loc, prune.activeCount,
                                          ValueRange{createIndex(b, loc, 0)})));
    scf::IfOp::create(b, loc, active, [&](OpBuilder &c, Location) {
      Value block = toIndex(c, memref::LoadOp::create(
                                   c, loc, prune.activeUnits, ValueRange{i}));
      Value group = toIndex(
          c, memref::LoadOp::create(c, loc, buffers.units, ValueRange{block}));
      Value valid = arith::CmpIOp::create(
          c, loc, arith::CmpIPredicate::ult, slot,
          toIndex(c, memref::LoadOp::create(c, loc, inner.counts,
                                            ValueRange{block})));
      Value at = arith::AddIOp::create(
          c, loc, arith::MulIOp::create(c, loc, block, c64), slot);
      emitAtomicAddI32(c, loc, counts, createIndex(c, loc, 1),
                       countPairs(c, group, at, inner.entries, inner.masks,
                                  valid));
      scf::YieldOp::create(c, loc);
    });
  });
  Value host = memref::AllocOp::create(builder, loc, MemRefType::get({2}, i32));
  createTransfer(builder, loc, host, counts);
  auto read = [&](int64_t which) -> Value {
    return arith::ExtUIOp::create(
        builder, loc, wide,
        memref::LoadOp::create(builder, loc, host,
                               ValueRange{createIndex(builder, loc, which)}));
  };
  func::CallOp::create(
      builder, loc,
      getOrDeclare(checkPrunedName, builder.getFunctionType({wide, wide}, {})),
      ValueRange{read(0), read(1)});
  memref::DeallocOp::create(builder, loc, host);
  for (Value buffer : {placed, counts}) {
    auto type = cast<MemRefType>(buffer.getType());
    Value plain = memref::MemorySpaceCastOp::create(
        builder, loc,
        MemRefType::get(type.getShape(), type.getElementType()), buffer);
    gpu::DeallocOp::create(builder, loc, /*asyncToken=*/Type(),
                           /*asyncDependencies=*/ValueRange(), plain);
  }
}

LogicalResult Lowering::emitGroupsBuild(OpBuilder &builder, Location loc,
                                        const Neighbors &structure,
                                        Value positions, Value box,
                                        double reach) {
  Type real = cast<MemRefType>(positions.getType()).getElementType();
  if (!real.isF64())
    return module.emitError()
           << "structures of groups of neighbors are built from positions "
              "in f64, not "
           << real;
  // A triclinic cell takes the build of its own (docs/triclinic.md).
  bool tilted = isTriclinic(box);
  if (failed(addGroupsBuild(tilted)))
    return failure();

  // Without excluded pairs the build takes a buffer of no elements, which
  // has no rows (RaggedRows.h).
  Value excluded = structure.excluded;
  Value noExcluded;
  if (!excluded) {
    MemRefType type =
        getDeviceType({ShapedType::kDynamic}, builder.getI32Type());
    noExcluded = createDeviceBuffer(builder, loc, type,
                                    ValueRange{createIndex(builder, loc, 0)});
    excluded = noExcluded;
  }
  auto build = cast<func::FuncOp>(SymbolTable::lookupSymbolIn(
      module, kernels::getGroupsBuildName(tilted)));
  Type wide = builder.getI64Type();
  Value reachValue = createReal(builder, loc, builder.getF64Type(), reach);

  // Build; if a buffer was too small, the runtime makes more room, and the
  // build is made again.
  auto again = scf::WhileOp::create(builder, loc, TypeRange(), ValueRange());
  {
    Block *before = builder.createBlock(&again.getBefore());
    OpBuilder at = OpBuilder::atBlockEnd(before);
    GroupBuffers buffers = getGroupsBuffers(at, loc, structure.handle);
    func::CallOp::create(
        at, loc, build,
        ValueRange{positions, box, reachValue, excluded, buffers.order,
                   structure.placeOf, buffers.entries, buffers.masks,
                   buffers.counts, buffers.units, buffers.ordinals,
                   buffers.shifts, structure.sizes});
    auto load = [&](int64_t which) -> Value {
      return arith::ExtUIOp::create(
          at, loc, wide,
          memref::LoadOp::create(at, loc, structure.sizes,
                                 ValueRange{createIndex(at, loc, which)}));
    };
    auto capacity = [&](Value buffer) -> Value {
      return arith::IndexCastOp::create(
          at, loc, wide,
          memref::DimOp::create(at, loc, buffer, createIndex(at, loc, 0)));
    };
    Value places = load(0), blocks = load(2);
    Value more = arith::OrIOp::create(
        at, loc,
        arith::CmpIOp::create(at, loc, arith::CmpIPredicate::ugt, places,
                              capacity(buffers.order)),
        arith::CmpIOp::create(at, loc, arith::CmpIPredicate::ugt, blocks,
                              capacity(buffers.units)));
    scf::IfOp::create(at, loc, more, [&](OpBuilder &then, Location) {
      func::CallOp::create(
          then, loc,
          getOrDeclare(growGroupsName,
                       then.getFunctionType({wide, wide, wide}, {})),
          ValueRange{structure.handle, places, blocks});
      scf::YieldOp::create(then, loc);
    });
    // Of a complete build, the runtime keeps the largest use of the blocks,
    // counts the groups with too many excluded partners, and counts the
    // growths of the structure after its first build (D331),
    // for the log.
    Value complete = arith::XOrIOp::create(
        at, loc, more,
        arith::ConstantOp::create(at, loc, at.getBoolAttr(true)));
    scf::IfOp::create(at, loc, complete, [&](OpBuilder &then, Location) {
      Value late =
          func::CallOp::create(
              then, loc,
              getOrDeclare(builtGroupsName,
                           then.getFunctionType({wide}, {wide})),
              ValueRange{structure.handle})
              .getResult(0);
      func::CallOp::create(
          then, loc,
          getOrDeclare(noteGroupsName,
                       then.getFunctionType({wide, wide, wide, wide, wide},
                                            {})),
          ValueRange{blocks, capacity(buffers.units), load(1), load(3),
                     late});
      scf::YieldOp::create(then, loc);
    });
    scf::ConditionOp::create(at, loc, more, ValueRange());
    Block *after = builder.createBlock(&again.getAfter());
    OpBuilder close = OpBuilder::atBlockEnd(after);
    scf::YieldOp::create(close, loc);
  }
  builder.setInsertionPointAfter(again);
  func::CallOp::create(
      builder, loc,
      getOrDeclare(countBuildName, builder.getFunctionType({}, {})),
      ValueRange());
  emitStopNotNumbers(
      builder, loc,
      arith::ExtUIOp::create(
          builder, loc, wide,
          memref::LoadOp::create(builder, loc, structure.sizes,
                                 ValueRange{createIndex(builder, loc, 4)})));

  if (noExcluded) {
    Value plain = memref::MemorySpaceCastOp::create(
        builder, loc,
        MemRefType::get({ShapedType::kDynamic}, builder.getI32Type()),
        noExcluded);
    gpu::DeallocOp::create(builder, loc, /*asyncToken=*/Type(),
                           /*asyncDependencies=*/ValueRange(), plain);
  }
  return success();
}

LogicalResult Lowering::finishBuild(OpBuilder &builder, Location loc,
                                    const Neighbors &structure,
                                    Value positions, Value box) {
  Type wide = builder.getI64Type();
  // Remember the configuration that the structure was built at.
  createTransfer(builder, loc, structure.reference, positions);
  for (int64_t c = 0; c < getCellSize(); ++c) {
    Value edge = vector::ExtractOp::create(builder, loc, box, c);
    memref::StoreOp::create(builder, loc, edge, structure.box,
                            ValueRange{createIndex(builder, loc, c)});
  }

  Value yes = arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                        builder.getBoolAttr(true));
  memref::StoreOp::create(builder, loc, yes, structure.valid, ValueRange{});

  Value builds =
      memref::LoadOp::create(builder, loc, structure.builds, ValueRange{});
  Value increment = arith::ConstantOp::create(
      builder, loc, wide, builder.getI64IntegerAttr(1));
  Value more = arith::AddIOp::create(builder, loc, builds, increment);
  memref::StoreOp::create(builder, loc, more, structure.builds, ValueRange{});
  Value fresh =
      arith::ConstantOp::create(builder, loc, wide, builder.getI64IntegerAttr(0));
  memref::StoreOp::create(builder, loc, fresh, structure.age, ValueRange{});
  return success();
}

LogicalResult
Lowering::lowerRefreshNeighbors(md_exec::RefreshNeighborsOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);

  Neighbors structure;
  if (failed(getNeighbors(op, op.getNeighbors(), structure)))
    return failure();
  // The structure is refreshed where it is.
  neighbors[op.getResult()] = structure;

  if (module->hasAttr("mdir.towers_grid")) {
    Value previous = memref::LoadOp::create(builder,loc,structure.builds,ValueRange{});
    Value next = arith::AddIOp::create(builder,loc,previous,arith::ConstantIntOp::create(builder,loc,1,64));
    memref::StoreOp::create(builder,loc,next,structure.builds,ValueRange{});
    return success();
  }

  Value positions = op.getPositions();
  Value box = op.getCellMutable().get();
  if (positions.getType() != structure.reference.getType())
    return op.emitOpError()
           << "the storage of the neighbor structure is for positions that "
              "are stored in "
           << structure.reference.getType() << ", but these are stored in "
           << positions.getType();

  Type real = cast<MemRefType>(positions.getType()).getElementType();
  double reach =
      op.getCutoff().convertToDouble() + op.getSkin().convertToDouble();
  double skin = op.getSkin().convertToDouble();
  double cellWidth = op.getCellWidth().convertToDouble();

  if (op.getPolicy() == md_exec::RebuildPolicy::Always)
    return emitBuild(builder, loc, structure, positions, box, reach,
                     cellWidth);

  Value moved = op.getMoved();
  if (!moved && op.getScratch().size() != 2)
    return op.emitOpError()
           << "needs 2 buffers in 'scratch' for the test of validity; run "
              "'md-exec-assign-storage' with 'memory=device'";

  // Whether no particle has moved more than half the skin since the
  // structure was built, emitted where `at` is. A barostat scales the
  // positions with the cell: the reference is compared scaled as the cell
  // was, m = L / L_ref, against half of min(m) R − r_c (D80).
  auto emitNear = [&](OpBuilder &at) -> Value {
    SmallVector<Value, 3> builtEdges;
    for (int64_t c = 0; c < 3; ++c)
      builtEdges.push_back(memref::LoadOp::create(
          at, loc, structure.box, ValueRange{createIndex(at, loc, c)}));
    Value scale = arith::DivFOp::create(
        at, loc, getEdges(at, loc, box),
        vector::FromElementsOp::create(
            at, loc, VectorType::get({3}, at.getF64Type()), builtEdges));
    Value least = vector::ReductionOp::create(
        at, loc, vector::CombiningKind::MINNUMF, scale);
    Value margin = arith::SubFOp::create(
        at, loc,
        arith::MulFOp::create(at, loc, least,
                              createReal(at, loc, at.getF64Type(), reach)),
        createReal(at, loc, at.getF64Type(),
                   op.getCutoff().convertToDouble()));
    Value halfMargin = arith::MulFOp::create(
        at, loc,
        arith::MaximumFOp::create(at, loc, margin,
                                  createReal(at, loc, at.getF64Type(), 0.0)),
        createReal(at, loc, at.getF64Type(), 0.5));
    Value limit2 = arith::MulFOp::create(at, loc, halfMargin, halfMargin);
    Value scaleReal = scale;
    if (!real.isF64())
      scaleReal = arith::TruncFOp::create(
          at, loc, VectorType::get({3}, real), scale);
    Value limitReal = limit2;
    if (!real.isF64())
      limitReal = arith::TruncFOp::create(at, loc, real, limit2);

    Value yes = arith::ConstantOp::create(at, loc, at.getI1Type(),
                                          at.getBoolAttr(true));
    // A loop has made the test.
    if (moved)
      return arith::XOrIOp::create(at, loc, moved, yes);
    Value moved2 = op.getScratch()[0];
    launchOver(at, loc, structure.size, [&](OpBuilder &body, Value particle) {
      Value now = loadElement(body, loc, positions, particle);
      Value then = arith::MulFOp::create(
          body, loc, loadElement(body, loc, structure.reference, particle),
          scaleReal);
      Value change = arith::SubFOp::create(body, loc, now, then);
      Value squares = arith::MulFOp::create(body, loc, change, change);
      Value distance2 = vector::ReductionOp::create(
          body, loc, vector::CombiningKind::ADD, squares);
      memref::StoreOp::create(body, loc, distance2, moved2,
                              ValueRange{particle});
    });
    Value farthest =
        emitReductions(at, loc, {moved2}, {op.getScratch()[1]},
                       structure.size, kernels::Combiner::Max)
            .front();
    return arith::CmpFOp::create(at, loc, arith::CmpFPredicate::OLE,
                                 farthest, limitReal);
  };
  (void)skin;

  Value yes = arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                        builder.getBoolAttr(true));
  // Before the first build the configuration that the test compares with
  // holds nothing, and the structure is not valid whatever the test says.
  Value valid =
      memref::LoadOp::create(builder, loc, structure.valid, ValueRange{});
  LogicalResult status = success();

  if (op.getPolicy() == md_exec::RebuildPolicy::Interval) {
    // NOT A DEFAULT (D88): the structure is built every `interval`
    // refreshes whether it is valid or not, and may leave out pairs within
    // the cutoff in between. It is tested at a build only, and a build that
    // finds it no longer valid is counted for the log.
    Type wide = builder.getI64Type();
    Value age = arith::AddIOp::create(
        builder, loc,
        memref::LoadOp::create(builder, loc, structure.age, ValueRange{}),
        arith::ConstantOp::create(builder, loc, wide,
                                  builder.getI64IntegerAttr(1)));
    memref::StoreOp::create(builder, loc, age, structure.age, ValueRange{});
    Value old = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::sge, age,
        arith::ConstantOp::create(builder, loc, wide,
                                  builder.getI64IntegerAttr(*op.getInterval())));
    Value due = arith::OrIOp::create(
        builder, loc, arith::XOrIOp::create(builder, loc, valid, yes), old);
    // The branches are filled once they are in the function: the test
    // launches kernels, which look up where they are.
    auto emitIf = [&](OpBuilder &at, Value condition,
                      llvm::function_ref<void(OpBuilder &)> fill) {
      auto branch = scf::IfOp::create(at, loc, condition,
                                      /*withElseRegion=*/false);
      OpBuilder inner(branch.thenBlock()->getTerminator());
      fill(inner);
    };
    emitIf(builder, due, [&](OpBuilder &then) {
      emitIf(then, valid, [&](OpBuilder &test) {
        Value late = arith::XOrIOp::create(
            test, loc, emitNear(test),
            arith::ConstantOp::create(test, loc, test.getI1Type(),
                                      test.getBoolAttr(true)));
        emitIf(test, late, [&](OpBuilder &count) {
          func::CallOp::create(
              count, loc,
              getOrDeclare(countLateBuildName,
                           count.getFunctionType({}, {})),
              ValueRange());
        });
      });
      status = emitBuild(then, loc, structure, positions, box, reach,
                         cellWidth);
    });
    return status;
  }

  // The structure is valid if it has been built, in this cell, and no
  // particle has moved more than half the skin since.
  valid = arith::AndIOp::create(builder, loc, valid, emitNear(builder));
  Value stale = arith::XOrIOp::create(builder, loc, valid, yes);

  // A dual list (D114): where the outer list is not valid it is built and
  // the inner one pruned from it; where only the inner one is not, the
  // inner one is pruned again.
  if (std::optional<APFloat> prune = op.getPruneSkin()) {
    if (!structure.groups)
      return op.emitOpError()
             << "keeps a dual list (D114), which needs a structure of groups";
    if (!op.getStale())
      return op.emitOpError() << "keeps a dual list without the test of "
                                 "its inner list ('stale')";
    double inner =
        op.getCutoff().convertToDouble() + prune->convertToDouble();
    // A pruning below says that it pruned (D268).
    memref::StoreOp::create(
        builder, loc,
        arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                  builder.getBoolAttr(false)),
        structure.prunedNow, ValueRange{});
    // The branches are filled once they are in the function: the pruning
    // launches kernels, which look up where they are.
    // Where the first loop over pairs that takes the result prunes
    // (D284), the refresh moves the positions into their frames
    // and leaves the rest to the loop, from the groups at which the loop
    // takes it.
    md_alg::TraversePairsOp fusedLoop = getFusedPruning(op);
    bool fused = static_cast<bool>(fusedLoop);
    auto emitPrune = [&](OpBuilder &at) {
      if (!fused) {
        emitGroupsPrune(at, loc, structure, positions, box, inner);
        return;
      }
      auto choice = scf::IfOp::create(
          at, loc,
          takesFusedPruning(at, loc, structure, *fusedLoop.getPruneGroups()),
          /*withElseRegion=*/true);
      OpBuilder inLoop(choice.thenBlock()->getTerminator());
      emitPruneFrames(inLoop, loc, structure, positions, box);
      OpBuilder here(choice.elseBlock()->getTerminator());
      emitGroupsPrune(here, loc, structure, positions, box, inner);
    };
    auto rebuild = scf::IfOp::create(builder, loc, stale,
                                     /*withElseRegion=*/true);
    {
      OpBuilder then(rebuild.thenBlock()->getTerminator());
      status = emitBuild(then, loc, structure, positions, box, reach,
                         cellWidth);
      emitPrune(then);
      OpBuilder otherwise(rebuild.elseBlock()->getTerminator());
      auto again = scf::IfOp::create(otherwise, loc, op.getStale(),
                                     /*withElseRegion=*/false);
      OpBuilder prune(again.thenBlock()->getTerminator());
      emitPrune(prune);
    }
    // The loop that prunes checks after it.
    if (checkPruning && !fused)
      emitPruneCheck(builder, loc, structure, positions, box,
                     op.getCutoff().convertToDouble());
    structure.dual = true;
    neighbors[op.getResult()] = structure;
    return status;
  }

  // The branch is filled once it is in the function: a build of groups
  // launches kernels, which look up where they are.
  auto rebuild = scf::IfOp::create(builder, loc, stale,
                                   /*withElseRegion=*/false);
  OpBuilder then(rebuild.thenBlock()->getTerminator());
  return emitBuild(then, loc, structure, positions, box, reach, cellWidth);
}

//===----------------------------------------------------------------------===//
// The order of the particles
//===----------------------------------------------------------------------===//

LogicalResult Lowering::lowerSpatialOrder(md_exec::SpatialOrderOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);
  Value positions = op.getPositions();
  // By the numbers alone, a permutation (D483): a thread for each
  // particle writes it to the place of its number.
  if (op.getRanks()) {
    Value ids = op.getIds(), order = op.getOrder();
    launchOver(builder, loc, createSize(builder, loc, ids),
               [&](OpBuilder &body, Value particle) {
      Value rank = arith::IndexCastOp::create(
          body, loc, body.getIndexType(),
          memref::LoadOp::create(body, loc, ids, ValueRange{particle}));
      Value value = arith::IndexCastOp::create(body, loc, body.getI32Type(),
                                               particle);
      memref::StoreOp::create(body, loc, value, order, ValueRange{rank});
    });
    return success();
  }
  Type real = cast<MemRefType>(positions.getType()).getElementType();
  if (failed(addMatrixBuild(real)))
    return failure();

  // The cell has become the vector of its edge lengths; a triclinic one
  // orders the particles by the cells of its diagonal, which only their
  // locality depends on.
  Value box = convertReal(
      builder, loc, getEdges(builder, loc, op.getCellMutable().get()), real);
  Value width =
      createReal(builder, loc, real, op.getWidth().convertToDouble());
  auto order = cast<func::FuncOp>(SymbolTable::lookupSymbolIn(
      module, getInstanceName(spatialOrderName, real)));
  func::CallOp::create(
      builder, loc, order,
      ValueRange{positions, box, width, op.getIds(), op.getOrder()});
  return success();
}

void Lowering::lowerPermute(md_exec::PermuteOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);
  Value field = op.getField();
  Value order = op.getOrder();
  Value out = op.getOut();
  Value size = createSize(builder, loc, field);
  launchOver(builder, loc, size, [&](OpBuilder &body, Value place) {
    Value from =
        memref::LoadOp::create(body, loc, order, ValueRange{place});
    Value particle =
        arith::IndexCastOp::create(body, loc, body.getIndexType(), from);
    storeElement(body, loc, loadElement(body, loc, field, particle), out,
                 place);
  });
}

/// The places of the particles whose value is not zero, in ascending
/// order, then −1 − the place of each of the others, in ascending order
/// (D262), in integers: a thread counts the
/// listed particles of each chunk of 256 places, one thread sums the counts
/// of the chunks before each and of all, and a thread writes the entries
/// of each chunk from there. It runs where the particles take a new order,
/// not at every step.
void Lowering::lowerNonzero(md_exec::NonzeroOp op) {
  Location loc = op.getLoc();
  OpBuilder builder(op);
  Value field = op.getField(), out = op.getOut();
  Value size = createSize(builder, loc, field);
  Value one = createIndex(builder, loc, 1);
  const int64_t width = 256;
  Value chunk = createIndex(builder, loc, width);
  Value chunks = createGroups(builder, loc, size, width);
  Type i32 = builder.getI32Type();
  Type element = cast<MemRefType>(field.getType()).getElementType();
  // The counts of the chunks, and after them that of all.
  Value counts = createDeviceBuffer(
      builder, loc, getDeviceType({ShapedType::kDynamic}, i32),
      ValueRange{arith::AddIOp::create(builder, loc, chunks, one)});

  // The places of chunk `c`, and whether particle `i` is listed: a value
  // that is not a number is.
  auto bounds = [&](OpBuilder &body, Value c) {
    Value from = arith::MulIOp::create(body, loc, c, chunk);
    Value to = arith::MinUIOp::create(
        body, loc, arith::AddIOp::create(body, loc, from, chunk), size);
    return std::make_pair(from, to);
  };
  auto isListed = [&](OpBuilder &body, Value i) -> Value {
    Value value = memref::LoadOp::create(body, loc, field, ValueRange{i});
    Value none = arith::ConstantOp::create(body, loc,
                                           body.getFloatAttr(element, 0.0));
    return arith::CmpFOp::create(body, loc, arith::CmpFPredicate::UNE, value,
                                 none);
  };
  auto constant = [&](OpBuilder &body, int32_t value) -> Value {
    return arith::ConstantOp::create(body, loc, body.getI32IntegerAttr(value));
  };
  launchOver(builder, loc, chunks, [&](OpBuilder &body, Value c) {
    auto [from, to] = bounds(body, c);
    Value add = constant(body, 1);
    auto loop = scf::ForOp::create(
        body, loc, from, to, createIndex(body, loc, 1),
        ValueRange{constant(body, 0)},
        [&](OpBuilder &inner, Location, Value i, ValueRange args) {
          Value more = arith::AddIOp::create(inner, loc, args[0], add);
          Value next = arith::SelectOp::create(inner, loc, isListed(inner, i),
                                               more, args[0]);
          scf::YieldOp::create(inner, loc, ValueRange{next});
        });
    memref::StoreOp::create(body, loc, loop.getResult(0), counts,
                            ValueRange{c});
  });
  // The counts of the chunks become their offsets, on one thread
  // (CompactionEmitter.h).
  launchOver(builder, loc, one, [&](OpBuilder &body, Value) {
    kernels::emitSerialScan(body, loc, counts, chunks, counts, chunks);
  });
  launchOver(builder, loc, chunks, [&](OpBuilder &body, Value c) {
    auto [from, to] = bounds(body, c);
    // The listed particles of the chunk from the count of those before it,
    // the others from the count of all and of the others before it.
    Value listedFirst =
        memref::LoadOp::create(body, loc, counts, ValueRange{c});
    Value all = memref::LoadOp::create(body, loc, counts, ValueRange{chunks});
    Value from32 = arith::IndexCastOp::create(body, loc, i32, from);
    Value othersFirst = arith::AddIOp::create(
        body, loc, all, arith::SubIOp::create(body, loc, from32, listedFirst));
    Value add = constant(body, 1);
    Value minusOne = constant(body, -1);
    scf::ForOp::create(
        body, loc, from, to, createIndex(body, loc, 1),
        ValueRange{listedFirst, othersFirst},
        [&](OpBuilder &inner, Location, Value i, ValueRange args) {
          Value listed = isListed(inner, i);
          Value place = arith::IndexCastOp::create(inner, loc, i32, i);
          Value other = arith::SubIOp::create(inner, loc, minusOne, place);
          Value at32 =
              arith::SelectOp::create(inner, loc, listed, args[0], args[1]);
          Value entry =
              arith::SelectOp::create(inner, loc, listed, place, other);
          Value at = arith::IndexCastOp::create(inner, loc,
                                                inner.getIndexType(), at32);
          memref::StoreOp::create(inner, loc, entry, out, ValueRange{at});
          Value nextListed = arith::SelectOp::create(
              inner, loc, listed,
              arith::AddIOp::create(inner, loc, args[0], add), args[0]);
          Value nextOthers = arith::SelectOp::create(
              inner, loc, listed, args[1],
              arith::AddIOp::create(inner, loc, args[1], add));
          scf::YieldOp::create(inner, loc,
                               ValueRange{nextListed, nextOthers});
        });
  });
  freeDeviceAtEndOfBlock(op, counts);
}

//===----------------------------------------------------------------------===//
// Ops and functions
//===----------------------------------------------------------------------===//

LogicalResult Lowering::lowerOp(Operation *op) {
  setPurpose(op);
  if (llvm::any_of(op->getOperandTypes(), md_exec::isValueFormType) ||
      llvm::any_of(op->getResultTypes(), md_exec::isValueFormType))
    return op->emitOpError()
           << "is not in the storage form; run 'md-exec-assign-storage' "
              "first";

  // The members of tuples are on the host, and the incidence structure is
  // built there.
  if (isa_and_nonnull<md_exec::MDExecDialect>(op->getDialect()) &&
      !isa<md_exec::BuildIncidenceOp, md_exec::RenumberOp>(op)) {
    bool onHost = llvm::any_of(op->getOperandTypes(), [](Type type) {
      return isa<MemRefType>(type) && !isDeviceType(type);
    });
    if (auto empty = dyn_cast<md_exec::EmptyNeighborsOp>(op))
      if (auto positions = empty.getPositions())
        onHost |= !isDeviceType(*positions);
    // The relations of a list of units, its kinds' copies, its excluded
    // pairs, and its anchors, are read on the host when it is lowered, as
    // a program's tuples are (D419).
    if (auto empty = dyn_cast<md_exec::EmptySegmentedPairsOp>(op))
      onHost = !isDeviceType(empty.getUniverse().getType());
    if (onHost)
      return op->emitOpError()
             << "has its buffers on the host; use "
                "'convert-md-exec-to-loops', or run "
                "'md-exec-assign-storage' with 'memory=device'";
  }

  // A loop over a list of units is lowered as the traversal that
  // convert-md-exec-to-md-alg makes of it (D417, D421).
  if (isa<md_exec::SegmentForOp>(op))
    return op->emitOpError()
           << "is a loop over a list of units, which this pass lowers as "
              "'md_alg.traverse_pairs': run 'convert-md-exec-to-md-alg' "
              "first";
  if (isa<md_exec::EmptySegmentedPairsOp, md_exec::RefreshSegmentedPairsOp,
          md_exec::BuildSegmentedPairsOp, md_exec::WriteUnitFramesOp>(op)) {
    LogicalResult status = success();
    if (auto writer = dyn_cast<md_exec::WriteUnitFramesOp>(op))
      status = lowerWriteUnitFrames(writer);
    else if (auto empty = dyn_cast<md_exec::EmptySegmentedPairsOp>(op))
      status = lowerEmptySegmentedPairs(empty);
    else if (auto refresh = dyn_cast<md_exec::RefreshSegmentedPairsOp>(op))
      status = lowerRefreshSegmentedPairs(refresh);
    else
      status = lowerBuildSegmentedPairs(cast<md_exec::BuildSegmentedPairsOp>(op));
    if (failed(status))
      return failure();
    lowered.push_back(op);
    return success();
  }

  if (auto empty = dyn_cast<md_exec::EmptyNeighborsOp>(op)) {
    if (!empty.isStorageForm())
      return op->emitOpError()
             << "is not in the storage form; run 'md-exec-assign-storage' "
                "first";
    if (module->hasAttr("mdir.towers_grid") && feedsEdges(empty.getResult()))
      return empty.emitError("TOWERS does not supply explicit edge slots");
    lowerEmptyNeighbors(empty);
  } else if (auto refresh = dyn_cast<md_exec::RefreshNeighborsOp>(op)) {
    if (failed(lowerRefreshNeighbors(refresh)))
      return failure();
  } else if (auto order = dyn_cast<md_exec::SpatialOrderOp>(op)) {
    if (failed(lowerSpatialOrder(order)))
      return failure();
  } else if (auto permute = dyn_cast<md_exec::PermuteOp>(op)) {
    lowerPermute(permute);
  } else if (auto nonzero = dyn_cast<md_exec::NonzeroOp>(op)) {
    lowerNonzero(nonzero);
  } else if (auto cell = dyn_cast<md_exec::ReferenceCellOp>(op)) {
    // The cell that the structure was built in, or its inner list pruned
    // in (D114), as the vector of its edges that cells have become.
    Neighbors structure;
    if (failed(getNeighbors(op, cell.getNeighbors(), structure)))
      return failure();
    if (cell.getPruned() && !structure.prunedBox)
      return op->emitOpError()
             << "takes the cell of the pruning of a dual list, which only "
                "a structure of groups keeps";
    OpBuilder builder(op);
    Location loc = op->getLoc();
    SmallVector<Value, 6> edges;
    for (int64_t c = 0; c < getCellSize(); ++c)
      edges.push_back(memref::LoadOp::create(
          builder, loc, cell.getPruned() ? structure.prunedBox : structure.box,
          ValueRange{createIndex(builder, loc, c)}));
    cell->getResult(0).replaceAllUsesWith(vector::FromElementsOp::create(
        builder, loc, VectorType::get({getCellSize()}, builder.getF64Type()),
        edges));
  } else if (auto numbers = dyn_cast<md_exec::CellNumbersOp>(op)) {
    // The cell is the vector of its edges by now, or of its diagonal and
    // tilts; an orthorhombic one takes tilts of zero.
    OpBuilder builder(op);
    Location loc = op->getLoc();
    Value cell = numbers->getOperand(0);
    Value result = cell;
    if (cast<VectorType>(cell.getType()).getDimSize(0) != 6) {
      Value zero = arith::ConstantOp::create(builder, loc,
                                             builder.getF64FloatAttr(0.0));
      SmallVector<Value, 6> values;
      for (int64_t k = 0; k != 3; ++k)
        values.push_back(vector::ExtractOp::create(builder, loc, cell, k));
      values.append(3, zero);
      result = vector::FromElementsOp::create(
          builder, loc, VectorType::get({6}, builder.getF64Type()), values);
    }
    numbers.getResult().replaceAllUsesWith(result);
  } else if (auto edges = dyn_cast<md_exec::CellEdgesOp>(op)) {
    // The cell is the vector of its edges by now, or of its diagonal and
    // tilts.
    OpBuilder builder(op);
    edges.getResult().replaceAllUsesWith(
        getEdges(builder, op->getLoc(), edges->getOperand(0)));
  } else if (auto reference = dyn_cast<md_exec::ReferencePositionsOp>(op)) {
    Neighbors structure;
    if (failed(getNeighbors(op, reference.getNeighbors(), structure)))
      return failure();
    if (reference.getPruned() && !structure.prunedReference)
      return op->emitOpError()
             << "takes the configuration of the pruning of a dual list, "
                "which only a structure of groups keeps";
    if (reference.getResult().getType() != structure.reference.getType())
      return op->emitOpError()
             << "the structure holds the positions in "
             << structure.reference.getType() << ", not in "
             << reference.getResult().getType();
    reference.getResult().replaceAllUsesWith(
        reference.getPruned() ? structure.prunedReference
                              : structure.reference);
  } else if (auto reset = dyn_cast<md_exec::ResetNeighborsOp>(op)) {
    Neighbors structure;
    if (failed(getNeighbors(op, reset.getNeighbors(), structure)))
      return failure();
    if (Value excluded = reset.getExcluded())
      neighbors[reset.getNeighbors()].excluded = excluded;
    OpBuilder builder(op);
    Location loc = op->getLoc();
    Value no = arith::ConstantOp::create(builder, loc, builder.getI1Type(),
                                         builder.getBoolAttr(false));
    Value none = arith::ConstantOp::create(
        builder, loc, builder.getI64Type(), builder.getI64IntegerAttr(0));
    if (structure.valid)
      memref::StoreOp::create(builder, loc, no, structure.valid, ValueRange{});
    memref::StoreOp::create(builder, loc, none, structure.builds,
                            ValueRange{});
  } else if (auto edges = dyn_cast<md_exec::BuildEdgesOp>(op)) {
    if (failed(lowerBuildEdges(edges)))
      return failure();
  } else if (auto count = dyn_cast<md_exec::RebuildCountOp>(op)) {
    Neighbors structure;
    if (failed(getNeighbors(op, count.getNeighbors(), structure)))
      return failure();
    OpBuilder builder(op);
    count.getResult().replaceAllUsesWith(memref::LoadOp::create(
        builder, op->getLoc(), structure.builds, ValueRange{}));
  } else if (isa<md_exec::JoinOp>(op)) {
    // The first stream waits for the work of the second.
    OpBuilder builder(op);
    func::CallOp::create(
        builder, op->getLoc(),
        getOrDeclare("mdrtSideJoin", builder.getFunctionType({}, {})),
        ValueRange());
  } else if (auto scatter = dyn_cast<md_exec::ScatterAddOp>(op)) {
    if (failed(lowerScatterAdd(scatter)))
      return failure();
  } else if (auto loop = dyn_cast<md_exec::ParticleForOp>(op)) {
    if (failed(appliesBatchedStage(loop) ? lowerStagedParticleFor(loop)
                                         : lowerParticleFor(loop)))
      return failure();
  } else if (auto loop = dyn_cast<md_exec::PairForOp>(op)) {
    if (failed(appliesBatchedStage(loop) ? lowerStagedPairFor(loop)
                                         : lowerPairFor(loop)))
      return failure();
  } else if (auto loop = dyn_cast<md_alg::TraversePairsOp>(op)) {
    if (failed(lowerTraversePairs(loop)))
      return failure();
  } else if (auto loop = dyn_cast<md_exec::TupleForOp>(op)) {
    if (failed(lowerTupleFor(loop)))
      return failure();
  } else if (auto build = dyn_cast<md_exec::BuildIncidenceOp>(op)) {
    if (!build.isStorageForm() ||
        !isDeviceType(build.getResult().getType()))
      return op->emitOpError()
             << "expected the storage form with the structure on the device; "
                "run 'md-exec-assign-storage' with 'memory=device'";
    lowerBuildIncidence(build);
  } else if (auto renumber = dyn_cast<md_exec::RenumberOp>(op)) {
    lowerRenumber(renumber);
  } else if (auto transform = dyn_cast<md_exec::LinearTransformOp>(op)) {
    if (failed(lowerLinearTransform(transform)))
      return failure();
  } else if (auto reciprocal = dyn_cast<md_exec::ReciprocalOp>(op)) {
    if (failed(lowerReciprocal(reciprocal)))
      return failure();
  } else if (auto cell = dyn_cast<md::OrthorhombicCellOp>(op)) {
    OpBuilder builder(op);
    Type real = builder.getF64Type();
    SmallVector<Value, 6> values = {cell.getLx(), cell.getLy(), cell.getLz()};
    // In a module with a triclinic cell, an orthorhombic one has no tilts.
    if (triclinic)
      values.append(3, createReal(builder, op->getLoc(), real, 0.0));
    cell->getResult(0).replaceAllUsesWith(vector::FromElementsOp::create(
        builder, op->getLoc(),
        VectorType::get({static_cast<int64_t>(values.size())}, real),
        values));
  } else if (auto cell = dyn_cast<md::TriclinicCellOp>(op)) {
    OpBuilder builder(op);
    Type real = builder.getF64Type();
    cell->getResult(0).replaceAllUsesWith(vector::FromElementsOp::create(
        builder, op->getLoc(), VectorType::get({6}, real),
        ValueRange{cell.getLx(), cell.getLy(), cell.getLz(), cell.getBx(),
                   cell.getCx(), cell.getCy()}));
  } else if (isa_and_nonnull<md::MDDialect>(op->getDialect()) ||
             isa_and_nonnull<md_exec::MDExecDialect>(op->getDialect()) ||
             isa_and_nonnull<mdrt::MDRTDialect>(op->getDialect()) ||
             op->getName().getDialectNamespace() == "dyn") {
    return op->emitOpError()
           << "cannot be lowered; run 'md-differentiate', 'md-inline', "
              "'convert-md-to-md-exec', and 'md-exec-assign-storage' first";
  } else {
    // The op stays. It must not use what the lowering removes.
    if (llvm::any_of(op->getOperandTypes(), [](Type type) {
          return isa<mdrt::NeighborsType>(type);
        }))
      return op->emitOpError()
             << "cannot be lowered: the op is not known to the pass and "
                "uses a neighbor structure";
    return success();
  }

  lowered.push_back(op);
  return success();
}

/// Writes out every power with a constant exponent in the kernels of
/// `function` as products, by squaring: a device would call a function of
/// libdevice for each, and a pair of Lennard-Jones has five of them.
static void expandPowers(func::FuncOp function) {
  SmallVector<math::FPowIOp> powers;
  function.walk([&](math::FPowIOp power) {
    if (power->getParentOfType<gpu::LaunchOp>())
      powers.push_back(power);
  });
  for (math::FPowIOp power : powers) {
    APInt exponent;
    if (!matchPattern(power.getRhs(), m_ConstantInt(&exponent)))
      continue;
    int64_t n = exponent.getSExtValue();
    if (n < -32 || n > 32)
      continue;
    OpBuilder builder(power);
    Location loc = power.getLoc();
    Value base = power.getLhs();
    Type type = base.getType();
    Value one = createReal(builder, loc, getElementTypeOrSelf(type), 1.0);
    if (auto vector = dyn_cast<VectorType>(type))
      one = vector::BroadcastOp::create(builder, loc, vector, one);
    Value result;
    Value square = base;
    for (int64_t m = n < 0 ? -n : n; m != 0; m >>= 1) {
      if (m & 1)
        result = result ? arith::MulFOp::create(builder, loc, result, square)
                        : square;
      if (m >> 1)
        square = arith::MulFOp::create(builder, loc, square, square);
    }
    if (!result)
      result = one;
    if (n < 0)
      result = arith::DivFOp::create(builder, loc, one, result);
    power.getResult().replaceAllUsesWith(result);
    power.erase();
  }
}

/// Device batch parameters are loaded by their consuming kernels, including
/// kernels on a side stream. Clone their scalar expressions without changing
/// the f64 operations, and reject a surviving host consumer rather than
/// reading a device address on the host. Ordinary entries do not use this path.
static LogicalResult keepFrameParametersOnDevice(func::FuncOp function) {
  SmallVector<memref::LoadOp> inputs;
  function.walk([&](memref::LoadOp load) {
    if (load->hasAttr("mdir.frame_parameter") &&
        !load->getParentOfType<gpu::LaunchOp>())
      inputs.push_back(load);
  });
  if (inputs.empty())
    return success();
  for (memref::LoadOp load : inputs) {
    if (!function->hasAttr("mdir.frame_batch"))
      return load.emitOpError()
             << "a device scalar input requires a frame batch entry";
    auto space = dyn_cast_or_null<IntegerAttr>(
        load.getMemRefType().getMemorySpace());
    if (!space || space.getInt() != 1 || !load.getType().isF64())
      return load.emitOpError()
             << "a frame parameter requires an f64 buffer in device memory space 1";
  }
  llvm::DenseSet<Operation *> sources;
  for (memref::LoadOp load : inputs)
    sources.insert(load);
  auto isPure = [](Operation *op) {
    return op->getNumRegions() == 0 && isMemoryEffectFree(op);
  };
  llvm::DenseMap<Value, bool> dependent;
  std::function<bool(Value)> readsParameter = [&](Value value) {
    auto found = dependent.find(value);
    if (found != dependent.end())
      return found->second;
    dependent[value] = false;
    Operation *def = value.getDefiningOp();
    bool result = sources.contains(def);
    if (def && isPure(def))
      for (Value operand : def->getOperands())
        result |= readsParameter(operand);
    dependent[value] = result;
    return result;
  };
  SmallVector<gpu::LaunchOp> launches;
  function.walk([&](gpu::LaunchOp launch) { launches.push_back(launch); });
  for (gpu::LaunchOp launch : launches) {
    Region &body = launch.getBody();
    llvm::SetVector<Value> captured;
    body.walk([&](Operation *op) {
      for (Value value : op->getOperands())
        if (!body.isAncestor(value.getParentRegion()))
          captured.insert(value);
    });
    OpBuilder builder = OpBuilder::atBlockBegin(&body.front());
    IRMapping mapping;
    std::function<Value(Value)> clone = [&](Value value) -> Value {
      if (Value done = mapping.lookupOrNull(value))
        return done;
      if (!readsParameter(value))
        return value;
      Operation *def = value.getDefiningOp();
      for (Value operand : def->getOperands())
        mapping.map(operand, clone(operand));
      Operation *copy = builder.clone(*def, mapping);
      copy->removeAttr("mdir.frame_parameter");
      return copy->getResult(cast<OpResult>(value).getResultNumber());
    };
    for (Value value : captured) {
      if (!readsParameter(value))
        continue;
      Value inside = clone(value);
      value.replaceUsesWithIf(inside, [&](OpOperand &use) {
        return body.isAncestor(use.getOwner()->getParentRegion());
      });
    }
  }
  // Remove only the parameter-dependent chains. Ordinary programs and
  // their host scalar computations do not enter this path.
  bool erased;
  do {
    SmallVector<Operation *> dead;
    function.walk([&](Operation *op) {
      if (op->use_empty() && op->getNumResults() &&
          (sources.contains(op) || isPure(op)) &&
          llvm::any_of(op->getResults(), readsParameter))
        dead.push_back(op);
    });
    erased = !dead.empty();
    for (Operation *op : dead) {
      sources.erase(op);
      op->erase();
    }
  } while (erased);
  for (Operation *load : sources)
    return load->emitOpError()
           << "a frame parameter cannot be consumed on the host";
  return success();
}

/// Kernels that take a value the host computes from global sums compute it
/// themselves from the copy of the sums on the device, so that the host
/// need not wait for the sums to launch them (D156). The value is a chain
/// of pure ops over loads of the results that emitReductions marked
/// `mdir.readback`; the chain is cloned into the kernel with each load
/// reading the device's buffer, which the kernel of the reduction wrote
/// before, in the order of the stream. A group of copies whose loads the
/// host then no longer needs is removed. The work of a second stream (D87)
/// is left as it is for ordinary programs. Device batches join both queues
/// after a side-stream reader, before storage assignment's old last use
/// can release and reuse its source on another stream.
static LogicalResult keepReadbacksOnDevice(func::FuncOp function,
                                           bool joinSide = false) {
  const bool batch = function->hasAttr("mdir.frame_batch");
  // With the coupling step on the device, its one-thread kernels on the
  // main stream also read the sums of the second stream, the reciprocal
  // virial among them, after a join by event, as a device frame does
  // (D452). Other kernels keep their host values.
  bool sideSums = batch;
  llvm::DenseMap<Value, Value> deviceOf;
  function.walk([&](gpu::MemcpyOp copy) {
    if (copy->hasAttr("mdir.readback"))
      deviceOf[copy.getDst()] = copy.getSrc();
  });
  if (deviceOf.empty())
    return success();
  // The ops of the work of a second stream.
  llvm::DenseSet<Operation *> side;
  function.walk([&](Block *block) {
    bool inside = false;
    for (Operation &op : *block) {
      if (auto call = dyn_cast<func::CallOp>(op)) {
        if (call.getCallee() == "mdrtSideBegin" ||
            call.getCallee() == "mdrtSide2Begin")
          inside = true;
        else if (call.getCallee() == "mdrtSideEnd" ||
                 call.getCallee() == "mdrtSide2End")
          inside = false;
      }
      if (inside)
        op.walk([&](Operation *nested) { side.insert(nested); });
    }
  });
  auto isPure = [](Operation *op) {
    return op->getNumRegions() == 0 && isMemoryEffectFree(op);
  };
  auto isSum = [&](Operation *op) {
    auto load = dyn_cast_or_null<memref::LoadOp>(op);
    return load && load->hasAttr("mdir.readback") &&
           deviceOf.count(load.getMemRef()) && (sideSums || !side.contains(op));
  };
  // Whether `value` is computed by pure ops from at least one load of the
  // sums.
  llvm::DenseMap<Value, bool> fromSums;
  std::function<bool(Value)> readsSums = [&](Value value) -> bool {
    auto found = fromSums.find(value);
    if (found != fromSums.end())
      return found->second;
    fromSums[value] = false;
    Operation *def = value.getDefiningOp();
    bool result = false;
    if (isSum(def)) {
      result = true;
    } else if (def && isPure(def) && (sideSums || !side.contains(def))) {
      for (Value operand : def->getOperands())
        result |= readsSums(operand);
    }
    fromSums[value] = result;
    return result;
  };

  SmallVector<gpu::LaunchOp> launches;
  function.walk([&](gpu::LaunchOp launch) {
    if (batch || !side.contains(launch))
      launches.push_back(launch);
  });
  for (gpu::LaunchOp launch : launches) {
    bool coupling = joinSide && launch->hasAttr("mdir.coupling_step");
    if (!batch && sideSums != coupling) {
      sideSums = coupling;
      fromSums.clear();
    }
    Region &body = launch.getBody();
    llvm::SetVector<Value> captured;
    body.walk([&](Operation *op) {
      for (Value operand : op->getOperands())
        if (!body.isAncestor(operand.getParentRegion()))
          captured.insert(operand);
    });
    bool sideReader = batch && side.contains(launch) &&
        llvm::any_of(captured, readsSums);
    if (sideReader) {
      auto allocation = [](Value value) {
        while (Operation *op = value.getDefiningOp()) {
          if (!isa<memref::CastOp, memref::MemorySpaceCastOp,
                   memref::ReinterpretCastOp, memref::SubViewOp,
                   memref::ViewOp>(op))
            break;
          value = op->getOperand(0);
        }
        return value;
      };
      llvm::DenseSet<Value> checked;
      std::function<LogicalResult(Value)> checkLifetime = [&](Value value) -> LogicalResult {
        if (!readsSums(value) || !checked.insert(value).second)
          return success();
        Operation *definition = value.getDefiningOp();
        if (auto load = dyn_cast<memref::LoadOp>(definition)) {
          Value source = allocation(deviceOf.lookup(load.getMemRef()));
          bool released = false;
          function.walk([&](gpu::DeallocOp release) {
            if (allocation(release.getMemref()) == source &&
                (release->getBlock() != launch->getBlock() ||
                 !launch->isBeforeInBlock(release.getOperation())))
              released = true;
          });
          if (released)
            return launch.emitOpError(
                "a side-stream frame readback source may be released before its reader");
          return success();
        }
        for (Value operand : definition->getOperands())
          if (failed(checkLifetime(operand))) return failure();
        return success();
      };
      for (Value value : captured)
        if (failed(checkLifetime(value))) return failure();
    }
    if (sideSums && !side.empty() && !side.contains(launch) &&
        llvm::any_of(captured, readsSums)) {
      // A device frame reads reciprocal sums on its caller stream. The
      // ordinary path keeps its existing host copy and stream behavior.
      // Join by event before borrowing a side stream's reduction buffer.
      OpBuilder outside(launch);
      func::CallOp::create(outside, launch.getLoc(), "mdrtSideJoin", TypeRange{}, ValueRange{});
    }
    OpBuilder builder = OpBuilder::atBlockBegin(&body.front());
    IRMapping mapping;
    std::function<Value(Value)> clone = [&](Value value) -> Value {
      if (Value done = mapping.lookupOrNull(value))
        return done;
      if (!readsSums(value))
        return value;
      Operation *def = value.getDefiningOp();
      Value result;
      if (auto load = dyn_cast<memref::LoadOp>(def)) {
        SmallVector<Value> indices;
        for (Value index : load.getIndices())
          indices.push_back(builder.clone(*index.getDefiningOp())->getResult(0));
        result = memref::LoadOp::create(builder, load.getLoc(),
                                        deviceOf.lookup(load.getMemRef()),
                                        indices);
      } else {
        for (Value operand : def->getOperands())
          mapping.map(operand, clone(operand));
        Operation *copy = builder.clone(*def, mapping);
        result = copy->getResult(cast<OpResult>(value).getResultNumber());
      }
      mapping.map(value, result);
      return result;
    };
    for (Value value : captured) {
      if (!readsSums(value))
        continue;
      Value inside = clone(value);
      value.replaceUsesWithIf(inside, [&](OpOperand &use) {
        return body.isAncestor(use.getOwner()->getParentRegion());
      });
    }
    if (sideReader) {
      // Storage assignment precedes this cloning, so it cannot extend a
      // pooled source's lifetime to the new side-stream load. Complete
      // that reader before any following release; reopen the side region
      // so subsequent work retains its original stream. These are event
      // dependencies in both directions, not a wait on the host.
      auto module = function->getParentOfType<ModuleOp>();
      if (!module.lookupSymbol<func::FuncOp>("mdrtSideJoin")) {
        OpBuilder declarations(module.getContext());
        declarations.setInsertionPointToEnd(module.getBody());
        auto join = func::FuncOp::create(declarations, launch.getLoc(),
            "mdrtSideJoin", declarations.getFunctionType({}, {}));
        join.setPrivate();
      }
      OpBuilder after(launch);
      after.setInsertionPointAfter(launch);
      for (StringRef name : {"mdrtSideEnd", "mdrtSideJoin", "mdrtSideBegin"})
        func::CallOp::create(after, launch.getLoc(), name, TypeRange{}, ValueRange{});
    }
  }

  // The host's chains of pure ops and loads that nothing uses any more,
  // and then the copies whose loads are all gone.
  if (!batch && sideSums != joinSide) {
    sideSums = joinSide;
    fromSums.clear();
  }
  bool erased = true;
  while (erased) {
    erased = false;
    SmallVector<Operation *> dead;
    function.walk([&](Operation *op) {
      if (op->use_empty() && op->getNumResults() > 0 &&
          (isPure(op) || isSum(op)))
        dead.push_back(op);
    });
    for (Operation *op : dead)
      op->erase();
    erased = !dead.empty();
  }
  llvm::MapVector<int64_t, SmallVector<Operation *>> groups;
  function.walk([&](Operation *op) {
    if (auto id = op->getAttrOfType<IntegerAttr>("mdir.readback"))
      groups[id.getInt()].push_back(op);
  });
  for (auto &[id, group] : groups) {
    if (llvm::any_of(group, [](Operation *op) {
          return isa<memref::LoadOp>(op);
        }))
      continue;
    SmallVector<Operation *> trio;
    for (Operation *op : group)
      if (isa<gpu::WaitOp, gpu::MemcpyOp>(op))
        trio.push_back(op);
    // Users first: the last wait, the copy, the first wait of each copy.
    for (Operation *op : llvm::reverse(trio))
      if (op->use_empty() ||
          llvm::all_of(op->getUsers(), [](Operation *) { return false; }))
        op->erase();
  }
  bool escaped = false;
  if (batch)
    function.walk([&](memref::LoadOp load) {
      if (load->hasAttr("mdir.readback") && isa<FloatType>(load.getType()) &&
          !load->getParentOfType<gpu::LaunchOp>()) {
        load.emitOpError("device frame result still requires a host readback");
        escaped = true;
      }
    });
  return failure(escaped);
}

/// Moves each group of ops that reads global sums back to the host (marked
/// `mdir.readback` by emitReductions) down its block to just before the
/// first op that needs its values and may have effects, taking the pure ops
/// that use the values along. A copy that then follows another copy of the
/// same buffer with nothing but such ops between is left out: the sums
/// that it would bring were computed before the first copy, which brought
/// the whole buffer. The host then waits once where it used to wait for
/// each sum.
static void deferReadbacks(func::FuncOp function) {
  llvm::MapVector<int64_t, SmallVector<Operation *>> groups;
  function.walk([&](Operation *op) {
    if (auto id = op->getAttrOfType<IntegerAttr>("mdir.readback"))
      groups[id.getInt()].push_back(op);
  });
  auto isPure = [](Operation *op) {
    return op->getNumRegions() == 0 && isMemoryEffectFree(op);
  };
  for (auto &[id, group] : groups) {
    Block *block = group.front()->getBlock();
    if (llvm::any_of(group, [&](Operation *op) {
          return op->getBlock() != block;
        }))
      continue;
    // The ops that move: the group, and the pure ops of the block that use
    // what moves, until the first op that needs it and is not pure.
    llvm::SetVector<Operation *> moving(group.begin(), group.end());
    Operation *target = nullptr;
    for (Operation *op = group.front()->getNextNode(); op;
         op = op->getNextNode()) {
      if (moving.contains(op))
        continue;
      // A group stays out of the work of a second stream, which begins
      // with a call to mdrtSideBegin: issued there, a copy would go to
      // that stream (D87).
      if (auto call = dyn_cast<func::CallOp>(op))
        if (call.getCallee().starts_with("mdrtSide")) {
          target = op;
          break;
        }
      bool uses = false;
      op->walk([&](Operation *nested) {
        for (Value operand : nested->getOperands())
          if (Operation *def = operand.getDefiningOp())
            uses |= moving.contains(def);
      });
      if (!uses)
        continue;
      if (isPure(op) && !op->hasTrait<OpTrait::IsTerminator>()) {
        moving.insert(op);
        continue;
      }
      target = op;
      break;
    }
    if (!target || target->isBeforeInBlock(group.back()))
      continue;
    for (Operation *op : moving)
      op->moveBefore(target);
  }

  // Copies that follow a copy of the same buffer.
  SmallVector<Operation *> redundant;
  function.walk([&](Block *block) {
    llvm::DenseSet<Value> copied;
    for (Operation &op : *block) {
      auto copy = dyn_cast<gpu::MemcpyOp>(op);
      if (copy && op.hasAttr("mdir.readback")) {
        if (!copied.insert(copy.getDst()).second) {
          redundant.push_back(*copy.getAsyncToken().user_begin());
          redundant.push_back(copy);
          redundant.push_back(
              copy.getAsyncDependencies().front().getDefiningOp());
        }
        continue;
      }
      if (op.hasAttr("mdir.readback") || isPure(&op))
        continue;
      copied.clear();
    }
  });
  for (Operation *op : redundant)
    op->erase();
  function.walk([](Operation *op) { op->removeAttr("mdir.readback"); });
}

LogicalResult Lowering::inlineFrameReadbacks(func::FuncOp function) {
  // A coupling step on the device under a barostat takes the reciprocal
  // virial that the helpers of PME read back as well (D452).
  bool coupling = deviceCoupling &&
      function.walk([](func::CallOp call) {
        return call.getCallee().starts_with("mdrtBarostatStrain")
                   ? WalkResult::interrupt()
                   : WalkResult::advance();
      }).wasInterrupted();
  if (!function->hasAttr("mdir.frame_batch") && !coupling) return success();
  auto numericalCopy = [](gpu::MemcpyOp copy) {
    auto host = dyn_cast<MemRefType>(copy.getDst().getType());
    auto device = dyn_cast<MemRefType>(copy.getSrc().getType());
    return host && device && host.getMemorySpaceAsInt() == 0 &&
        device.getMemorySpaceAsInt() == 1 && isa<FloatType>(host.getElementType());
  };
  SmallVector<func::CallOp> calls;
  function.walk([&](func::CallOp call) { calls.push_back(call); });
  for (func::CallOp call : calls) {
    auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
    if (!callee || callee.isExternal()) continue;
    bool readsNumbers = false;
    callee.walk([&](gpu::MemcpyOp copy) { readsNumbers |= numericalCopy(copy); });
    if (!readsNumbers) continue;
    if (!function->hasAttr("mdir.frame_batch")) {
      // Outside a device frame, only a helper whose readbacks this can
      // snapshot, and the call stays otherwise.
      bool small = llvm::hasSingleElement(callee.getBody());
      callee.walk([&](gpu::MemcpyOp copy) {
        auto host = cast<MemRefType>(copy.getDst().getType());
        if (numericalCopy(copy) && (host.getRank() != 1 || !host.hasStaticShape() ||
                                    host.getNumElements() > 16))
          small = false;
      });
      if (!small) continue;
    }
    if (!llvm::hasSingleElement(callee.getBody()))
      return call.emitOpError("device frame numerical helper must have one return block");
    OpBuilder at(call);
    IRMapping mapping;
    for (auto [argument, value] : llvm::zip(callee.getArguments(), call.getOperands()))
      mapping.map(argument, value);
    SmallVector<gpu::MemcpyOp> readbacks;
    for (Operation &op : callee.front().without_terminator()) {
      Operation *copy = at.clone(op, mapping);
      copy->walk([&](gpu::LaunchOp launch) { bringIn(launch); });
      copy->walk([&](gpu::MemcpyOp transfer) {
        if (numericalCopy(transfer)) readbacks.push_back(transfer);
      });
    }
    auto returned = cast<func::ReturnOp>(callee.front().getTerminator());
    for (auto [old, value] : llvm::zip(call.getResults(), returned.getOperands()))
      old.replaceAllUsesWith(mapping.lookupOrDefault(value));
    call.erase();
    for (gpu::MemcpyOp copy : readbacks) {
      auto host = cast<MemRefType>(copy.getDst().getType());
      if (host.getRank() != 1 || !host.hasStaticShape() || host.getNumElements() > 16)
        return copy.emitOpError("device frame helper has an unsupported numerical readback shape");
      // A helper's row scratch can be reused by the next evaluation.
      // Snapshot its small result on the producer stream, into storage
      // owned by the activation rather than allocated for every frame.
      OpBuilder entry = OpBuilder::atBlockBegin(&function.front());
      auto type = MemRefType::get(host.getShape(), host.getElementType(),
          MemRefLayoutAttrInterface(), entry.getI64IntegerAttr(1));
      Value stable = gpu::AllocOp::create(entry, copy.getLoc(), type, Type(),
          ValueRange(), ValueRange(), ValueRange()).getMemref();
      OpBuilder snapshot(copy);
      Value count = createIndex(snapshot, copy.getLoc(), host.getNumElements());
      launchOver(snapshot, copy.getLoc(), count, [&](OpBuilder &write, Value index) {
        Value value = memref::LoadOp::create(write, copy.getLoc(), copy.getSrc(), index);
        memref::StoreOp::create(write, copy.getLoc(), value, stable, index);
      });
      copy.getSrcMutable().assign(stable);
      int64_t id = numReadbacks++;
      auto mark = [&](Operation *op) {
        op->setAttr("mdir.readback", snapshot.getI64IntegerAttr(id));
      };
      mark(copy);
      for (Value token : copy.getAsyncDependencies())
        if (auto wait = token.getDefiningOp<gpu::WaitOp>()) mark(wait);
      for (Operation *user : copy->getUsers())
        if (isa<gpu::WaitOp>(user)) mark(user);
      SmallVector<memref::LoadOp> loads;
      for (Operation *user : copy.getDst().getUsers())
        if (auto load = dyn_cast<memref::LoadOp>(user)) loads.push_back(load);
      for (memref::LoadOp load : loads) {
        mark(load);
        for (Value index : load.getIndices())
          if (Operation *definition = index.getDefiningOp()) mark(definition);
      }
    }
  }
  return success();
}

/// A list of units in the storage form is refreshed where it is: a loop
/// that carries it (md-exec-reuse-neighbors's form, which
/// md-exec-assign-storage keeps) carries the same list, so its argument and
/// its result are the list it begins with, and the loop stops carrying it.
/// That holds only for a loop that yields its argument through refreshes of
/// it, and only scf.for is uncarried: a loop that yields another list, and
/// a list that passes through the results or the block arguments of
/// another op with regions (scf.if, scf.while), are refused here, naming
/// the op (#898).
static LogicalResult uncarrySegmentedLists(func::FuncOp function) {
  auto isList = [](Type type) { return isa<mdrt::SegmentedPairsType>(type); };
  WalkResult regions = function.walk([&](Operation *op) {
    if (op == function.getOperation() || isa<scf::ForOp>(op) ||
        op->getNumRegions() == 0)
      return WalkResult::advance();
    bool carries = llvm::any_of(op->getResultTypes(), isList);
    for (Region &region : op->getRegions())
      for (Block &block : region)
        carries |= llvm::any_of(block.getArgumentTypes(), isList);
    if (!carries)
      return WalkResult::advance();
    op->emitOpError()
        << "passes a list of units through its results or its block "
           "arguments; only scf.for carries one, refreshed where it is "
           "(md-exec-reuse-neighbors's form)";
    return WalkResult::interrupt();
  });
  if (regions.wasInterrupted())
    return failure();
  bool changed = true;
  bool refused = false;
  while (changed && !refused) {
    changed = false;
    function.walk([&](scf::ForOp loop) {
      if (changed || refused)
        return;
      for (unsigned k = 0, e = loop.getInitArgs().size(); k != e; ++k) {
        if (!isa<mdrt::SegmentedPairsType>(loop.getInitArgs()[k].getType()))
          continue;
        Value init = loop.getInitArgs()[k];
        // The yielded list must be the argument, through its refreshes:
        // the loop then carries one list. Inner loops are uncarried first
        // (the walk is post-order), so their results are their inits here.
        auto yield = cast<scf::YieldOp>(loop.getBody()->getTerminator());
        Value chain = yield.getOperand(k);
        while (auto refresh =
                   chain.getDefiningOp<md_exec::RefreshSegmentedPairsOp>())
          chain = refresh.getList();
        if (chain != loop.getRegionIterArgs()[k]) {
          loop.emitOpError()
              << "yields a list of units as its value " << k
              << " that is not its argument through refreshes of it; a loop "
                 "carries one list, refreshed where it is "
                 "(md-exec-reuse-neighbors's form)";
          refused = true;
          return;
        }
        loop.getRegionIterArgs()[k].replaceAllUsesWith(init);
        loop.getResult(k).replaceAllUsesWith(init);
        SmallVector<Value> yielded, inits;
        for (unsigned j = 0; j != e; ++j)
          if (j != k) {
            yielded.push_back(yield.getOperand(j));
            inits.push_back(loop.getInitArgs()[j]);
          }
        OpBuilder builder(loop);
        auto replacement = scf::ForOp::create(
            builder, loop.getLoc(), loop.getLowerBound(), loop.getUpperBound(),
            loop.getStep(), inits);
        replacement->setAttrs(loop->getAttrs());
        Block *body = replacement.getBody();
        // The builder ends the body with a yield only where the loop carries
        // nothing else.
        if (!body->empty())
          body->getTerminator()->erase();
        Block *old = loop.getBody();
        // The old body, its argument k dropped, into the new loop.
        SmallVector<Value> arguments = {replacement.getInductionVar()};
        unsigned kept = 0;
        for (unsigned j = 0; j != e; ++j)
          arguments.push_back(j != k ? replacement.getRegionIterArgs()[kept++]
                                     : init);
        builder.setInsertionPointToEnd(body);
        yield->setOperands(yielded);
        body->getOperations().splice(body->end(), old->getOperations());
        for (auto [from, to] : llvm::zip(old->getArguments(), arguments))
          from.replaceAllUsesWith(to);
        unsigned r = 0;
        for (unsigned j = 0; j != e; ++j)
          if (j != k)
            loop.getResult(j).replaceAllUsesWith(replacement.getResult(r++));
        loop.erase();
        changed = true;
        return;
      }
    });
  }
  return failure(refused);
}

LogicalResult Lowering::checkUnitFrames(func::FuncOp function) {
  // The ops between `from` and `to` in a block that write `positions`.
  auto written = [&](Operation *from, Operation *to,
                     Value positions) -> Operation * {
    for (Operation *at = from->getNextNode(); at && at != to;
         at = at->getNextNode())
      if (writesBuffer(at, positions))
        return at;
    return nullptr;
  };
  auto refuse = [&](Operation *op, Operation *writer,
                    StringRef what) -> LogicalResult {
    InFlightDiagnostic diagnostic = op->emitOpError() << what;
    diagnostic.attachNote(writer->getLoc()) << "the op that writes them";
    return diagnostic;
  };
  WalkResult result = function.walk([&](Operation *op) {
    if (auto writer = dyn_cast<md_exec::WriteUnitFramesOp>(op)) {
      md_exec::RefreshSegmentedPairsOp refresh;
      for (Operation *user : writer.getMoved().getUsers())
        if (auto r = dyn_cast<md_exec::RefreshSegmentedPairsOp>(user))
          if (r->getBlock() == writer->getBlock())
            refresh = r;
      if (!refresh) {
        writer.emitOpError() << "has no refresh in its block that takes its "
                                "test";
        return WalkResult::interrupt();
      }
      if (Operation *at = written(writer, refresh, writer.getPositions())) {
        (void)refuse(writer, at,
                     "is followed by an op that writes the positions before "
                     "the refresh that takes its test; the writer comes after "
                     "the last writer of the positions");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    }
    auto loop = dyn_cast<md_alg::TraversePairsOp>(op);
    if (!loop || !loop.isSegmented() || loop.isBufferForm())
      return WalkResult::advance();
    auto refresh =
        loop.getNeighbors().getDefiningOp<md_exec::RefreshSegmentedPairsOp>();
    if (!refresh || refresh->getBlock() != loop->getBlock() ||
        refresh.getPositions() != loop.getPositions() ||
        refresh.getCellMutable().get() != loop.getCell())
      return WalkResult::advance();
    // An op between the refresh and the loop that writes the positions
    // would leave frames that the writer did not check.
    if (Operation *at = written(refresh, loop, loop.getPositions())) {
      if (refresh.getMoved()) {
        (void)refuse(loop, at,
                     "reads the frames of a list of units whose positions an "
                     "op writes after its writer; the writer of the list "
                     "comes after the last writer of the positions");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    }
    framedLoops.insert(loop);
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

LogicalResult Lowering::lowerFunction(func::FuncOp function) {
  if (failed(uncarrySegmentedLists(function)))
    return failure();
  if (failed(checkUnitFrames(function)))
    return failure();
  FunctionType type = function.getFunctionType();
  Type box = VectorType::get({getCellSize()}, Float64Type::get(context));
  auto convertType = [&](Type type) -> Type {
    return isa<md::CellType>(type) ? box : type;
  };

  SmallVector<Type> inputs, results;
  for (Type part : llvm::concat<const Type>(type.getInputs(),
                                            type.getResults())) {
    if (md_exec::isValueFormType(part))
      return function.emitOpError()
             << "has " << part << " in its signature, which is not in the "
             << "storage form; run 'md-exec-assign-storage' first";
    if (isa<mdrt::NeighborsType>(part))
      return function.emitOpError()
             << "cannot lower " << part << " in a signature";
  }
  for (Type input : type.getInputs())
    inputs.push_back(convertType(input));
  for (Type result : type.getResults())
    results.push_back(convertType(result));
  function.setType(FunctionType::get(context, inputs, results));
  if (function.isExternal())
    return success();

  // The ops that run on a second stream are independent of the ops before
  // their joins, which the lowering issues in the same order (D87).
  md_exec::BufferAliases aliases;
  WalkResult sides = function.walk([&](Operation *op) {
    if (!op->hasAttr(md_exec::kSideAttrName))
      return WalkResult::advance();
    // A loop over tuples may run there too (D449): it
    // declares what it reads and writes, its tables included, and its
    // lowering allocates nothing, which the lowering checks.
    auto tuple = dyn_cast<md_exec::TupleForOp>(op);
    if (!isa<md_exec::ReciprocalOp>(op) && !tuple) {
      op->emitOpError() << "cannot run on a second stream; only the "
                           "reciprocal sums of PME and loops over tuples "
                           "can";
      return WalkResult::interrupt();
    }
    if (tuple && !tuple.getReduce().empty()) {
      op->emitOpError() << "cannot run on a second stream: it reduces "
                           "values, which the host may read";
      return WalkResult::interrupt();
    }
    return failed(md_exec::verifySide(op, aliases)) ? WalkResult::interrupt()
                                           : WalkResult::advance();
  });
  if (sides.wasInterrupted())
    return failure();

  current = function;
  cells.clear();
  resultCells.clear();
  nextResult.clear();
  flags.clear();

  SmallVector<Operation *> ops;
  function.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (op != function.getOperation() &&
        !(module->hasAttr("mdir.towers_grid") && op->getParentOfType<md_exec::PairForOp>()))
      ops.push_back(op);
  });

  // A cell is the vector of its edge lengths.
  for (Block &block : function.getBody())
    for (BlockArgument argument : block.getArguments())
      argument.setType(convertType(argument.getType()));
  for (Operation *op : ops) {
    if (isa<md::OrthorhombicCellOp>(op))
      continue;
    for (Value result : op->getResults())
      result.setType(convertType(result.getType()));
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (BlockArgument argument : block.getArguments())
          argument.setType(convertType(argument.getType()));
  }

  // A reciprocal sum between the test of a neighbor structure and the
  // first loop that takes the structure goes before the test: it takes
  // the positions only, and the device computes it while the host waits
  // for the test (D113). Its operands, its scratch included, must already
  // be there: a run of one step with no energies allocates the scratch
  // after the test. Buffer dominance does not imply that its contents are
  // ready: do not cross a producer of charges or another memory dependency
  // (D179, issue #26).
  DominanceInfo dominance(function);
  function.walk([&](md_exec::RefreshNeighborsOp refresh) {
    SmallVector<md_exec::ReciprocalOp> sums;
    for (Operation *next = refresh->getNextNode(); next;
         next = next->getNextNode()) {
      bool uses = llvm::any_of(refresh->getResults(), [&](Value result) {
        return llvm::any_of(result.getUsers(), [&](Operation *user) {
          return next->isAncestor(user);
        });
      });
      if (uses || next->hasTrait<OpTrait::IsTerminator>())
        break;
      // A sum on the second stream has its window from
      // md-exec-assign-streams, which this leaves as it is (D87).
      auto reciprocal = dyn_cast<md_exec::ReciprocalOp>(next);
      if (!reciprocal || reciprocal->hasAttr(md_exec::kSideAttrName))
        continue;
      bool independent = true;
      for (Value written : llvm::concat<Value>(
               reciprocal.getOut() ? ValueRange(reciprocal.getOut())
                                   : ValueRange(),
               reciprocal.getScratch()))
        independent &= !llvm::is_contained(refresh->getOperands(), written);
      for (Value operand : reciprocal->getOperands())
        independent &= !llvm::is_contained(refresh->getResults(), operand) &&
                       dominance.properlyDominates(operand, refresh);
      // A sum that moves as well keeps its place before this one, so this
      // one need not be independent of it: sums of one function share
      // their scratch (D315).
      for (Operation *crossed = refresh->getNextNode();
           independent && crossed != next; crossed = crossed->getNextNode())
        independent =
            llvm::any_of(sums,
                         [&](md_exec::ReciprocalOp moved) {
                           return moved.getOperation() == crossed;
                         }) ||
            md_exec::areIndependent(crossed, reciprocal, aliases);
      if (independent)
        sums.push_back(reciprocal);
    }
    for (md_exec::ReciprocalOp reciprocal : sums)
      reciprocal->moveBefore(refresh);
  });

  // The execution choices of the loops over pairs over groups that need
  // the order of the program after the moves above (D268, D284).
  findSharedFrames(function, aliases);

  // The kernels are copied into the loops, so the ops inside them are not
  // lowered where they are. A run of loops is lowered at its last loop.
  findRows(function);
  findCenterFusions(function);
  findOnceRuns(function);
  // Delay floating-point publication only while the force destination has
  // no intervening reader or writer. Other memory effects retain their order.
  if (bondedUnits && bondedUnits != 4 && module->hasAttr("mdir.towers_grid"))
    function.walk([&](md_exec::PairForOp pair) {
      if (pair.getOuts().size() != 1 || pair->hasAttr(md_exec::kSideAttrName))
        return;
      Value dest = pair.getOuts().front();
      SmallVector<Operation *> consumers;
      for (Operation *next = pair->getNextNode(); next;
           next = next->getNextNode()) {
        if (auto loop = dyn_cast<md_exec::TupleForOp>(next)) {
          if (usesBondedUnits(loop) && loop.getOuts()[0] == dest &&
              !loop.overwrites(0) && !loop->hasAttr(md_exec::kSideAttrName) &&
              !aliases.mayAlias(dest, loop.getPositions()) &&
              llvm::none_of(
                  llvm::concat<Value>(loop.getIns(), loop.getParameters(),
                                      loop.getScratch()),
                  [&](Value v) { return aliases.mayAlias(dest, v); }) &&
              !loop.getKernel()
                   .walk([&](Operation *nested) {
                     for (Value v : nested->getOperands())
                       if (isa<MemRefType>(v.getType()) &&
                           !loop.getKernel().isAncestor(v.getParentRegion()) &&
                           aliases.mayAlias(dest, v))
                         return WalkResult::interrupt();
                     return WalkResult::advance();
                   })
                   .wasInterrupted()) {
            consumers.push_back(loop);
            continue;
          }
        }
        if (next->hasAttr(md_exec::kSideAttrName) ||
            isa<md_exec::PairForOp>(next) ||
            next->hasTrait<OpTrait::IsTerminator>())
          break;
        if (next->getNumRegions() == 0 && isMemoryEffectFree(next))
          continue;
        if (isa<gpu::AllocOp, gpu::WaitOp>(next))
          continue;
        if (!isa<gpu::MemsetOp, md_exec::ReciprocalOp, md_exec::ParticleForOp>(
                next) ||
            !md_exec::areIndependent(next, pair, aliases))
          break;
      }
      if (!consumers.empty())
        towerConsumers[pair] = std::move(consumers);
    });
  for (Operation *op : ops) {
    Operation *parent = op->getParentOp();
    if (isa<md_exec::ParticleForOp, md_exec::PairForOp, md_exec::TupleForOp,
            md_alg::TraversePairsOp>(parent))
      continue;
    if (inOnceRuns.contains(op)) {
      auto run = onceRuns.find(op);
      if (run != onceRuns.end()) {
        if (failed(lowerOnSide(op, [&] { return lowerOnceRun(run->second); })))
          return failure();
        // The arithmetic of a fused term over centers goes after its loop.
        for (md_exec::TupleForOp loop : run->second)
          if (CenterFusion *fusion = fusionOfForces.lookup(loop))
            lowered.append(fusion->chain.begin(), fusion->chain.end());
        for (md_exec::TupleForOp loop : run->second)
          lowered.push_back(loop);
      }
      continue;
    }
    if (inRows.contains(op)) {
      auto run = rows.find(op);
      if (run != rows.end()) {
        if (failed(lowerOnSide(op, [&] { return lowerRows(run->second); })))
          return failure();
        for (Operation *loop : run->second)
          lowered.push_back(loop);
      }
      auto integration = integrations.find(op);
      if (integration != integrations.end()) {
        const kernels::IntegrationRun &fused = integration->second;
        if (failed(lowerIntegration(fused)))
          return failure();
        lowered.push_back(fused.before);
        for (md_exec::TupleForOp loop : fused.loops)
          lowered.push_back(loop);
        lowered.push_back(fused.after);
        for (const kernels::IntegrationRun::Stage &stage : fused.chained) {
          for (md_exec::TupleForOp loop : stage.loops)
            lowered.push_back(loop);
          lowered.push_back(stage.after);
        }
      }
      continue;
    }
    if (failed(isa<md_exec::TupleForOp>(op)
                   ? lowerOnSide(op, [&] { return lowerOp(op); })
                   : lowerOp(op)))
      return failure();
  }
  rows.clear();
  integrations.clear();
  inRows.clear();
  bondedPlans.clear();
  bondedStorage.clear();
  towerConsumers.clear();
  bondedTowerWords.clear();
  onceRuns.clear();
  inOnceRuns.clear();
  fusionOfSums.clear();
  fusionOfForces.clear();
  fusions.clear();

  // Users come after what they use, so erase from the back.
  for (Operation *op : llvm::reverse(lowered))
    op->erase();
  lowered.clear();
  neighbors.clear();

  // The kernels read tables from their buffers.
  if (failed(inlineFrameReadbacks(function)))
    return failure();
  lowerLookups(function);
  expandPowers(function);
  if (failed(keepFrameParametersOnDevice(function)))
    return failure();
  if (deviceCoupling) {
    kernels::CouplingResults coupling;
    Location at = function.getLoc();
    Type f64 = Float64Type::get(context);
    coupling.cells = [&]() -> std::pair<Value, Value> {
      Cell cell = getResults(f64, at);
      return {cell.device, cell.host};
    };
    coupling.slot = [&] { return nextResult[f64]++; };
    coupling.readback = [&] { return numReadbacks++; };
    coupling.bringIn = [&](gpu::LaunchOp launch) { bringIn(launch); };
    coupling.room = [&] { return resultCapacity - nextResult[f64]; };
    // Page-locked memory of the runtime for a small host buffer of f64.
    coupling.pinned = [&](int64_t count) -> Value {
      Block &entry = function.getBody().front();
      OpBuilder builder(&entry, entry.begin());
      Type wide = builder.getI64Type();
      func::FuncOp memory = getOrDeclare(
          "mdrtHostResults",
          builder.getFunctionType({wide, wide},
                                  {MemRefType::get({resultCapacity}, f64)}));
      memory->setAttr("llvm.emit_c_interface", builder.getUnitAttr());
      Value place = arith::ConstantOp::create(
          builder, at, wide, builder.getI64IntegerAttr(numHostResults++));
      Value number = arith::ConstantOp::create(
          builder, at, wide, builder.getI64IntegerAttr(resultCapacity));
      Value whole = func::CallOp::create(builder, at, memory,
                                         ValueRange{place, number})
                        .getResult(0);
      return memref::SubViewOp::create(
          builder, at, MemRefType::get({count}, f64), whole,
          ArrayRef<int64_t>{0}, ArrayRef<int64_t>{count}, ArrayRef<int64_t>{1});
    };
    // The pressures of a scaling of the cell, which the host reads: a few
    // numbers of their own, so that the copy is small.
    std::optional<std::pair<Value, Value>> scalars;
    coupling.scalars = [&]() -> std::pair<Value, Value> {
      if (scalars)
        return *scalars;
      Block &entry = function.getBody().front();
      OpBuilder builder(&entry, entry.begin());
      Type wide = builder.getI64Type();
      int64_t count = kernels::CouplingResults::numScalars;
      (void)wide;
      Value device = createDeviceBuffer(builder, at,
                                        getDeviceType({count}, f64), {});
      Value host = coupling.pinned(count);
      scalars = std::make_pair(device, host);
      return *scalars;
    };
    std::string reason = kernels::placeCouplingOnDevice(function, coupling);
    // Not reached by the programs that the driver writes (D452,
    // Section 6), but said where it is.
    if (!reason.empty())
      function.emitWarning() << "coupling_step: the coupling step of this "
                                "function stays on the host: "
                             << reason;
  }
  if (failed(keepReadbacksOnDevice(function, deviceCoupling)))
    return failure();
  // The observed virials of TOWERS stay where their dispatch read them.
  function.walk([](Operation *op) {
    if (op->removeAttr("mdir.observer_readback"))
      op->removeAttr("mdir.readback");
  });
  deferReadbacks(function);

  releaseStack(function);
  return md_exec::verifyTransfers(function);
}

/// Makes every loop of the host in `function` that launches kernels or calls
/// functions release, at the end of an iteration, the stack that the
/// iteration has taken. The arguments of a launch and of a call are put on
/// the stack where the launch or the call is. In a loop, the stack would
/// grow with every iteration until the function returns.
void Lowering::releaseStack(func::FuncOp function) {
  SmallVector<scf::ForOp> loops;
  function.walk([&](scf::ForOp loop) {
    if (loop->getParentOfType<gpu::LaunchOp>())
      return;
    bool takesStack = false;
    loop.getBody()->walk([&](Operation *op) {
      takesStack |=
          isa<gpu::LaunchOp, func::CallOp, mdrt::HostCallOp>(op);
    });
    if (takesStack)
      loops.push_back(loop);
  });

  Type pointer = LLVM::LLVMPointerType::get(context);
  for (scf::ForOp loop : loops) {
    Block &body = *loop.getBody();
    OpBuilder builder(&body, body.begin());
    Value stack = LLVM::StackSaveOp::create(builder, loop.getLoc(), pointer);
    builder.setInsertionPoint(body.getTerminator());
    LLVM::StackRestoreOp::create(builder, loop.getLoc(), stack);
  }
}

LogicalResult Lowering::run() {
  if (blockSize <= 0)
    return module.emitError() << "expected a positive size of a block";
  // A reduction has at most a part a thread of a block, and the buffers of
  // the partial sums in `scratch` have that many rows (#711).
  if (blockSize > md_exec::maxReductionParts)
    return module.emitError()
           << "expected a block of at most " << md_exec::maxReductionParts
           << " threads";
  if (rowLanes < 1 || rowLanes > 32 || (rowLanes & (rowLanes - 1)) != 0 ||
      blockSize % rowLanes != 0)
    return module.emitError()
           << "expected a power of two up to 32 that divides the block for "
              "'row-lanes'";

  // The batched bodies of stages are lowered already
  // (md-exec-lower-stage-bodies).
  SmallVector<func::FuncOp> functions;
  for (Operation &op : module)
    if (auto function = dyn_cast<func::FuncOp>(&op))
      if (!md::hasStageBody(function.getOperation()))
        functions.push_back(function);
  for (func::FuncOp function : functions)
    if (failed(lowerFunction(function)))
      return failure();

  // The frame-copy audit distinguishes typed integer metadata (neighbor
  // capacity and invalid-coordinate counts) from numerical results. Tag
  // the next actual copy, without changing its synchronization or data.
  // Ordinary programs have no batch marker and emit exactly their old IR.
  bool frameBatch = llvm::any_of(functions, [](func::FuncOp function) {
    return function->hasAttr("mdir.frame_batch");
  });
  if (frameBatch)
    module.walk([&](gpu::MemcpyOp copy) {
      auto destination = dyn_cast<MemRefType>(copy.getDst().getType());
      auto source = dyn_cast<MemRefType>(copy.getSrc().getType());
      if (!destination || !source || destination.getMemorySpaceAsInt() != 0 ||
          source.getMemorySpaceAsInt() != 1 || !isa<IntegerType>(destination.getElementType()))
        return;
      OpBuilder at(copy);
      Location loc = copy.getLoc();
      auto metadata = memref::ExtractStridedMetadataOp::create(at, loc, copy.getDst());
      Value base = memref::ExtractAlignedPointerAsIndexOp::create(at, loc, copy.getDst());
      Value width = createIndex(at, loc, (destination.getElementTypeBitWidth() + 7) / 8);
      Value offset = arith::MulIOp::create(at, loc, metadata.getOffset(), width);
      Value address = arith::AddIOp::create(at, loc, base, offset);
      Value pointer = arith::IndexCastOp::create(at, loc, at.getI64Type(), address);
      func::CallOp::create(at, loc,
          getOrDeclare("mdrtDeviceAuditMetadataCopy", at.getFunctionType({at.getI64Type()}, {})),
          ValueRange{pointer});
    });

  // What is left of the semantic dialects are definitions that nothing
  // refers to any more.
  for (Operation &op : llvm::make_early_inc_range(module)) {
    if (isa<func::FuncOp>(op))
      continue;
    // Ops of other dialects, such as globals, stay.
    if (!isa_and_nonnull<md::MDDialect, md_exec::MDExecDialect,
                         mdrt::MDRTDialect>(op.getDialect()) &&
        op.getName().getDialectNamespace() != "dyn")
      continue;
    if (isa<md::ParticleSetOp, md::TupleSetOp, md::DisjointUnionOp>(op)) {
      op.erase();
      continue;
    }
    // A stage whose batched bodies the tiles call (D293).
    if (auto stage = dyn_cast<md::StageOp>(op); stage && stage.getRows()) {
      op.erase();
      continue;
    }
    return op.emitOpError()
           << "cannot be lowered; run 'md-inline' first";
  }
  return success();
}

namespace mdir {

#define GEN_PASS_DEF_CONVERTMDEXECTOGPU
#include "mdir/Conversion/Passes.h.inc"

namespace {
/// Calls `body` on each region of `module` whose code runs in a kernel: the
/// body of every launch (but those marked `mdir.frame_host_arithmetic`,
/// with `skipHostArithmetic`), and every region of an md_alg op outside a
/// launch, the key region of a `sort_by_key`, whose body becomes the key
/// kernel when convert-md-alg-to-gpu lowers the op (D408). The
/// arithmetic of the kernels is finished here, so it is finished in those
/// regions too, as it was when the ops were lowered inside this pass.
static void forEachKernelRegion(ModuleOp module, bool skipHostArithmetic,
                                function_ref<void(Region &)> body) {
  module->walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto launch = dyn_cast<gpu::LaunchOp>(op)) {
      if (!(skipHostArithmetic &&
            launch->hasAttr("mdir.frame_host_arithmetic")))
        body(launch.getBody());
      return WalkResult::skip();
    }
    if (isa_and_nonnull<md_alg::MDAlgDialect>(op->getDialect()) &&
        op->getNumRegions()) {
      for (Region &region : op->getRegions())
        body(region);
      return WalkResult::skip();
    }
    return WalkResult::advance();
  });
}

class ConvertMDExecToGPU
    : public impl::ConvertMDExecToGPUBase<ConvertMDExecToGPU> {
public:
  using impl::ConvertMDExecToGPUBase<
      ConvertMDExecToGPU>::ConvertMDExecToGPUBase;

  void runOnOperation() final {
    if (failed(md_exec::verifyTransfers(getOperation())))
      return signalPassFailure();
    if (getOperation()->hasAttr("mdir.towers_grid"))
      markTowersExclusions(getOperation());
    if (bondedUnits) {
      getOperation().walk([&](md_exec::TupleForOp op) {
        auto set = op->getAttrOfType<FlatSymbolRefAttr>("md_exec.tuple_set");
        if ((bondedUnits == 1 || bondedUnits == 4) &&
            !getOperation()->hasAttr("mdir.towers_grid") && set &&
            set.getValue() == "excluded" && op.getOuts().size() == 1 &&
            op.getReduce().empty() && !op.getDisjoint() && !op.overwrites(0) &&
            op.getScatterAttr() && op.getScatterAttr().isHash() &&
            op.getScatterAttr().getLeast() > 0)
          op->setAttr("mdir.bonded_publication", UnitAttr::get(&getContext()));
        if (set && set.getValue() == "cmap")
          op->setAttr("mdir.bonded_cmap", UnitAttr::get(&getContext()));
        if (set && ((getOperation()->hasAttr("mdir.towers_grid") &&
                     set.getValue() == "excluded") ||
                    llvm::is_contained(ArrayRef<StringRef>{"bonds", "angles",
                                                           "dihedrals", "cmap",
                                                           "pairs14"},
                                       set.getValue())))
          op->setAttr("mdir.bonded_force", UnitAttr::get(&getContext()));
      });
    }
    if (failed(md_exec::eraseStorageSets(getOperation())))
      return signalPassFailure();
    if (getOperation()->hasAttr("md.derivative_check")) {
      getOperation().emitError("derivative checking requires the CPU lowering");
      return signalPassFailure();
    }
    // The lowering reads the algebra of each sum, not the mode, where it
    // chooses how to combine (D301): an op that reduces
    // without stating it is refused, rather than given an algebra here.
    bool stated = true;
    bool tuplesMayReorder = true;
    getOperation()->walk([&](Operation *op) {
      if (!md_exec::algebra::needsAlgebra(op))
        return;
      std::optional<SmallVector<md_exec::Algebra>> algebras =
          md_exec::algebra::getAlgebras(op);
      if (!algebras) {
        op->emitOpError() << md_exec::algebra::getMissingMessage();
        stated = false;
        return;
      }
      if (isa<md_exec::TupleForOp>(op) &&
          !md_exec::algebra::allowReorder(*algebras))
        tuplesMayReorder = false;
    });
    if (!stated)
      return signalPassFailure();
    // The block and the lanes that the options leave to the launch policy
    // of the architecture (-1), from its entry (D420).
    md_exec::policy::DevicePolicy policy =
        md_exec::policy::getDevicePolicy(arch);
    Lowering lowering(
        getOperation(), blockSize == -1 ? policy.launch.blockSize : blockSize,
        rowLanes == -1 ? policy.launch.rowLanes : rowLanes, fuseRows,
        fuseIntegration, deterministic, tuplesOnce, fuseCenters);
    lowering.chainIntegration = chainIntegration;
    lowering.launch = policy.launch;
    lowering.segmentsPolicy = policy.segments;
    lowering.segmentsColumnUnits = segmentsColumnUnits > 0
                                       ? double(segmentsColumnUnits)
                                       : policy.segments.columnUnits;
    // -1 takes the policy's entry; any other value must be a count.
    if (groupsColumnParticles != -1 && groupsColumnParticles <= 0) {
      getOperation().emitError()
          << "convert-md-exec-to-gpu: groups-column-particles="
          << int64_t(groupsColumnParticles)
          << " is not a number of particles: it takes -1 (the entry of the "
             "tuning policy for the architecture) or a positive count";
      return signalPassFailure();
    }
    lowering.groupsColumnParticles = groupsColumnParticles > 0
                                         ? double(groupsColumnParticles)
                                         : policy.groups.columnParticles;
    lowering.bondedUnits = bondedUnits;
    lowering.tuplesMayReorder = tuplesMayReorder;
    lowering.keptTuples = keptTuples;
    lowering.deviceTuples = keptTuples && deviceTuples;
    lowering.checkPruning = checkPruning;
    lowering.dumpSegments = dumpSegments;
    lowering.traverseOracle = traverseOracle;
    lowering.fusePruning = fusePruning;
    lowering.fusePruningGroups = fusePruningGroups;
    lowering.singlePassGroupScan = singlePassGroupScan;
    lowering.deviceCoupling = deviceCoupling;
    if (failed(lowering.run()))
      return signalPassFailure();
    // The ops whose algebras the mark of the deterministic mode verifies
    // are lowered (D301).
    getOperation()->removeAttr(md_exec::algebra::kDeterministicAttrName);
    // Products and sums in the kernels may become fused multiply-adds, as
    // nvcc makes them by default: the backend fuses only what is marked.
    if (contract)
      forEachKernelRegion(
          getOperation(), /*skipHostArithmetic=*/true, [](Region &kernel) {
            kernel.walk([](arith::ArithFastMathInterface op) {
              // CMAP interpolation can put a force on a word boundary. The
              // instruction layout must not select the rounding of its
              // products.
              for (Operation *parent = op->getParentOp(); parent;
                   parent = parent->getParentOp()) {
                if (parent->hasAttr("mdir.fixed_slot_rounding"))
                  return;
                if (isa<gpu::LaunchOp>(parent))
                  break;
              }
              arith::FastMathFlags flags = arith::FastMathFlags::none;
              if (arith::FastMathFlagsAttr given = op.getFastMathFlagsAttr())
                flags = given.getValue();
              op->setAttr(op.getFastMathAttrName(),
                          arith::FastMathFlagsAttr::get(
                              op->getContext(),
                              flags | arith::FastMathFlags::contract));
            });
          });
    // Explicit fused multiply-adds (#102): every sum or difference with a
    // product as an operand becomes one, by a rule of the formula alone.
    // LLVM contracts only a product with one use, so the further uses
    // that the energies and the virial of a step give a product would
    // decide its rounding; here the product stays for its other uses. Of
    // two products, the first operand is fused.
    // Only the frame-batch postprocessing kernels are left out: they
    // implement the host entry's chain rule and output arithmetic, whose
    // separate roundings are part of the entry equivalence gate.
    if (explicitFma)
      forEachKernelRegion(getOperation(), /*skipHostArithmetic=*/true,
                          [](Region &kernel) {
        SmallVector<Operation *> sums;
        kernel.walk([&](Operation *op) {
          if (isa<arith::AddFOp, arith::SubFOp>(op))
            sums.push_back(op);
        });
        for (Operation *op : sums) {
          Value lhs = op->getOperand(0), rhs = op->getOperand(1);
          auto lhsProduct = lhs.getDefiningOp<arith::MulFOp>();
          auto rhsProduct = rhs.getDefiningOp<arith::MulFOp>();
          if (!lhsProduct && !rhsProduct)
            continue;
          OpBuilder builder(op);
          Location loc = op->getLoc();
          Value result;
          bool subtract = isa<arith::SubFOp>(op);
          if (lhsProduct) {
            // a * b + c, or a * b - c = fma(a, b, -c).
            Value addend = subtract
                               ? arith::NegFOp::create(builder, loc, rhs)
                                     .getResult()
                               : rhs;
            result = math::FmaOp::create(builder, loc, lhsProduct.getLhs(),
                                         lhsProduct.getRhs(), addend);
          } else {
            // c + a * b, or c - a * b = fma(-a, b, c).
            Value factor = rhsProduct.getLhs();
            if (subtract)
              factor = arith::NegFOp::create(builder, loc, factor);
            result = math::FmaOp::create(builder, loc, factor,
                                         rhsProduct.getRhs(), lhs);
          }
          op->getResult(0).replaceAllUsesWith(result);
          op->erase();
        }
      });
    // An approximate division in f32 is a product with an approximate
    // reciprocal that flushes subnormal numbers (D98).
    forEachKernelRegion(getOperation(), /*skipHostArithmetic=*/false,
                        [](Region &kernel) {
      SmallVector<arith::DivFOp> divisions;
      kernel.walk([&](arith::DivFOp op) {
        if (op.getType().isF32() &&
            arith::bitEnumContainsAll(op.getFastmath(),
                                      arith::FastMathFlags::afn))
          divisions.push_back(op);
      });
      for (arith::DivFOp op : divisions) {
        OpBuilder builder(op);
        Value reciprocal = NVVM::RcpApproxFtzF32Op::create(
            builder, op.getLoc(), builder.getF32Type(), op.getRhs());
        Value result = reciprocal;
        // Round the approximate quotient before subsequent arithmetic.
        // Contracting this product with a cutoff shift changes cancellation
        // in parameter derivatives even when the reciprocal is unchanged.
        if (!matchPattern(op.getLhs(), m_OneFloat()))
          result = arith::MulFOp::create(
              builder, op.getLoc(), op.getLhs(), reciprocal,
              op.getFastmath() & ~arith::FastMathFlags::contract);
        op.replaceAllUsesWith(result);
        op.erase();
      }
    });
  }
};
} // namespace

} // namespace mdir
