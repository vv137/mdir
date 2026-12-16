// A simulation that persists across runs (D196,
// docs/python-segments.md). It compiles one program of segments, whose
// entry begins the run as `mdir run` does on its first call and continues
// the state that the last call left on the others, as `mdir run --continue`
// continues a checkpoint (D211); the entry takes the
// counts of its loops, so that the program runs any number of steps from any
// step of the period of coupling.
#include "mdir/Compiler/Simulation.h"
#include "mdir/Compiler/Compile.h"
#include "mdir/Compiler/TowersShape.h"
#include "mdir/Driver/Builder.h"
#include "mdir/Driver/Checkpoint.h"
#include "mdir/Driver/Fingerprint.h"
#include "mdir/Driver/H5MD.h"
#include "mdir/Driver/ModelTerm.h"
#include "mdir/Driver/Output.h"
#include "mdir/Driver/Profile.h"
#include "mdir/Runtime/CopyAudit.h"
#include "mlir/ExecutionEngine/CRunnerUtils.h"
#include "mdir/Compiler/JITEngine.h"
#include "llvm/ExecutionEngine/Orc/Mangling.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SHA256.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <numeric>
#include <type_traits>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <unordered_set>

using namespace mdir;
using namespace mdir::driver;
using compiler::Simulation;
using compiler::SimulationState;
using llvm::StringRef;

char compiler::SimulationError::ID = 0;

namespace {
/// A buffer of the host in the type that the program takes, as the buffers
/// of `mdir run` are (tools/mdir/Run.cpp).
template <unsigned Rank> struct HostBuffer {
  HostBuffer() = default;
  HostBuffer(const std::vector<double> &values, Element element, size_t count) {
    fill(values.data(), values.size(), element, count);
  }
  /// Gives the buffer `size` values in its type, `count` rows, in the
  /// storage it has if that is of the size needed: one copy where the type
  /// is f64 (#326).
  void fill(const double *values, size_t size, Element element, size_t count) {
    size_t width = element == Element::F32 ? sizeof(float) : sizeof(double);
    storage.resize(size * width);
    assign(values, size, element);
    describe(count);
  }
  /// The same with `size` zeros.
  void fillZeros(size_t size, Element element, size_t count) {
    size_t width = element == Element::F32 ? sizeof(float) : sizeof(double);
    storage.assign(size * width, 0);
    describe(count);
  }
  void describe(size_t count) {
    descriptor.basePtr = descriptor.data = storage.data();
    descriptor.offset = 0;
    descriptor.sizes[0] = count;
    descriptor.strides[Rank - 1] = 1;
    if (Rank == 2) {
      descriptor.sizes[1] = 3;
      descriptor.strides[0] = 3;
    }
  }
  void addTo(std::vector<void *> &arguments) {
    arguments.push_back(&descriptor.basePtr);
    arguments.push_back(&descriptor.data);
    arguments.push_back(&descriptor.offset);
    for (unsigned i = 0; i != Rank; ++i)
      arguments.push_back(&descriptor.sizes[i]);
    for (unsigned i = 0; i != Rank; ++i)
      arguments.push_back(&descriptor.strides[i]);
  }
  /// Fills the buffer with `size` values, in its type.
  void assign(const double *values, size_t size, Element element) {
    if (element != Element::F32) {
      if (size)
        std::memcpy(storage.data(), values, size * sizeof(double));
      return;
    }
    float *narrow = reinterpret_cast<float *>(storage.data());
    for (size_t i = 0; i != size; ++i)
      narrow[i] = static_cast<float>(values[i]);
  }
  std::vector<char> storage;
  StridedMemRefType<char, Rank> descriptor;
};

template <class T, int Rank> void addDescriptor(std::vector<void *> &arguments,
                                                StridedMemRefType<T, Rank> &d) {
  arguments.push_back(&d.basePtr);
  arguments.push_back(&d.data);
  arguments.push_back(&d.offset);
  for (int i = 0; i != Rank; ++i)
    arguments.push_back(&d.sizes[i]);
  for (int i = 0; i != Rank; ++i)
    arguments.push_back(&d.strides[i]);
}

llvm::Error simulationError(const llvm::Twine &message) {
  return llvm::make_error<compiler::SimulationError>(message.str());
}
llvm::Error inputError(const llvm::Twine &message) {
  return llvm::make_error<model::ModelError>(model::ModelError::Input,
                                             message.str());
}
llvm::Error unsupported(const llvm::Twine &message) {
  return llvm::make_error<model::ModelError>(model::ModelError::Unsupported,
                                             message.str());
}

/// One simulation runs at a time in a process: the output that compiled code
/// reports to and the streams and allocations of the runtime are the
/// process's (docs/python-segments.md, Ownership).
std::mutex &getRunMutex() {
  static std::mutex mutex;
  return mutex;
}
/// The device of the GPU simulations of the process, once one has run.
int64_t usedDevice = -1;

/// The first failure that the runtime reports during a part: a build of the
/// neighbor structures that found positions that are not numbers
/// (mdrtStopNotNumbers), or constraints that failed in a step
/// (mdrtStopConstraintFailure, D278), or a plan of FFT on a device that
/// could not be made (#323). The part goes on to its end and is discarded.
std::string stopMessage;
extern "C" void stopPart(const char *message) {
  if (stopMessage.empty())
    stopMessage = message;
}

/// The memory of the host that compiled code allocates (`malloc` and `free`
/// of its module), by activation (D215): what an activation
/// leaves allocated is its own and is freed when it ends (#110). The code of
/// an activation runs while its set is current. A pointer that compiled code
/// did not allocate goes to `free` as it is.
std::mutex &getAllocationMutex() {
  static std::mutex mutex;
  return mutex;
}
std::unordered_set<void *> *currentAllocations = nullptr;
extern "C" void *allocateForCode(size_t size) {
  void *pointer = std::malloc(size);
  if (pointer) {
    std::lock_guard<std::mutex> lock(getAllocationMutex());
    if (currentAllocations)
      currentAllocations->insert(pointer);
  }
  return pointer;
}
extern "C" void freeForCode(void *pointer) {
  if (!pointer)
    return;
  {
    std::lock_guard<std::mutex> lock(getAllocationMutex());
    if (currentAllocations)
      currentAllocations->erase(pointer);
  }
  std::free(pointer);
}

/// A function of a runtime library, or null if the library is not loaded.
template <typename Function> Function *findRuntime(const char *name) {
  return reinterpret_cast<Function *>(
      llvm::sys::DynamicLibrary::SearchForAddressOfSymbol(name));
}
} // namespace

bool compiler::Simulation::readModelTerms(double &energy,
                                          std::array<double, 9> &virial) const {
  if (!output || !output->models)
    return false;
  output->models->read(energy, virial);
  return true;
}

/// A compiled program of segments and what its entry takes besides the state.
struct Simulation::Engine {
  Control control;
  Program program;
  std::unique_ptr<mlir::MLIRContext> context;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  std::unique_ptr<compiler::JITEngine> engine;
  void (*function)(void **) = nullptr;
  /// What compiling it cost (D212).
  compiler::CompileStats stats;
  /// The volume that the constants of the program are for.
  double volume = 0.0;
  /// The masses of the particles, in the order of the input; shared, so
  /// that a start can tell that a conversion of them is current
  /// (D258).
  SharedArray<double> masses;
};

namespace {
/// A buffer that the entry takes without a copy, read-only
/// (D258): where it is, for the check of
/// MDRT_CHECK_KEPT_TUPLES, which copies it at the start and compares it at
/// the end of the activation.
struct HandedBuffer {
  std::string name;
  const char *data = nullptr;
  size_t bytes = 0;
  std::vector<char> atStart;
};

/// What a call of an entry takes (D258, #326): the
/// descriptors, made for each start, of buffers that the simulation keeps
/// from one start to the next (the state, the identities, and the
/// conversions of the arrays of the program that are not in the type of
/// the program) and of the arrays of the program itself, which the entry
/// is proven never to write (`check-read-only-arguments`). The arrays that
/// are handed are held here, so that they live as long as the activation.
struct Arguments {
  std::vector<std::unique_ptr<StridedMemRefType<char, 1>>> reals;
  std::vector<std::unique_ptr<StridedMemRefType<int32_t, 1>>> integerFields;
  std::vector<std::unique_ptr<StridedMemRefType<double, 2>>> tables;
  std::vector<std::unique_ptr<StridedMemRefType<int32_t, 2>>> members;
  std::vector<std::unique_ptr<StridedMemRefType<double, 1>>> tupleFields;
  StridedMemRefType<int32_t, 1> identities;
  std::vector<SharedArray<double>> heldReals;
  std::vector<SharedArray<int32_t>> heldMembers;
  std::vector<HandedBuffer> handed;
  /// Copies of the arrays, made for this start, in a simulation that keeps
  /// nothing for its starts (`Simulation::setKeepsStartArguments`).
  std::vector<std::vector<char>> copies;
  std::vector<void *> pointers;
};
} // namespace

/// The buffers of the arguments of the starts that a simulation keeps from
/// one start to the next (D258).
///
/// - The state (positions, velocities, forces) and the identities, which
///   the entry may write (on the CPU it works in them): every start writes
///   every number of them, in the memory of the last start.
/// - A conversion of an array of the program into the type that the entry
///   takes (the masses and the fields of the particles in f32, the types
///   of the particles in i32), with the array it was made from. Programs
///   share an array and never write one that is shared (SharedArray,
///   D256), and this holds a share: so the array that a later start
///   is given is the one converted if it is the same array, which the
///   start compares (`shares`), and the conversion is that of its numbers.
///   The entry never writes the conversion: it is a read-only argument.
struct Simulation::StartArguments {
  HostBuffer<2> positions, velocities, forces;
  std::vector<int32_t> identities;
  struct Converted {
    SharedArray<double> source;
    Element element = Element::F64;
    bool integer = false;
    std::vector<char> storage;
  };
  /// By slot: the masses, then the fields of the particles in their order.
  std::vector<Converted> converted;
  /// The arrays handed without a copy, the conversions taken as they were
  /// kept, and those made (or made anew), over the starts.
  std::array<int64_t, 3> counts{};
};

/// The activation of the entry of a program of segments that runs the parts
/// of a simulation (D215). The entry runs on a stack of its
/// own; at the end of each part it hands the host its state where it is
/// (mdrtPartBoundary) and waits there, holding its buffers, its order of the
/// particles, and its neighbor structures, until the host gives it the
/// next part. It never returns: the host ends it at a boundary by freeing
/// what it allocated, which its records list, and its stack. The code holds
/// nothing else on its stack.
struct compiler::Activation {
  Simulation::Engine *engine = nullptr;
  bool onDevice = false;
  /// What the entry was given at its start: the buffers of the host, which
  /// the program works in on the CPU, and the scalars.
  Arguments arguments;
  double box[3] = {0.0, 0.0, 0.0};
  double timestep = 0.0, firstSize = 0.0;
  int64_t runCount = 0, seed = 0;
  /// The values of Program::startValues (D227).
  std::vector<double> startValues;
  int64_t start = 0, firstCall = 0;
  /// The records of what the activation allocates: of the runtime of the
  /// host, of that of the device, and of the memory of the host that its
  /// code takes.
  void *hostRecord = nullptr, *deviceRecord = nullptr;
  std::unordered_set<void *> allocations;
  /// Where the activation runs, and where the host waits for it.
  ucontext_t context, host;
  void *stack = nullptr;
  size_t stackSize = 0;
  /// The frame of the call of the last boundary on that stack, which is
  /// how deep the entry was there (Simulation::getStackInUse).
  const char *boundary = nullptr;
  bool atBoundary = false, returned = false;
  /// The state at the last boundary, where it is, in the order of the
  /// program, and the number of its components that are not numbers.
  StridedMemRefType<char, 2> x{}, v{}, f{};
  StridedMemRefType<int32_t, 1> id{};
  double notNumbers = 0.0;
  /// The step that the next part begins after, and its counts.
  std::array<int64_t, 9> next{};
  /// The next frame of a program of frames (D251): its
  /// positions, in the order of the input and the type of the state, in a
  /// buffer that the entry takes at each boundary, and its cell, the
  /// diagonal and the tilts.
  std::unique_ptr<HostBuffer<2>> framePositions;
  std::array<double, 6> frameCell{};
  /// What the host asks of that frame, each 1 or 0: its forces, its virial
  /// (D252).
  std::array<double, 2> frameAsks{};
  /// A complete batch is handed over at one boundary. Position bytes are
  /// borrowed from the caller; cell values are the one host copy of the
  /// batch's K by 6 metadata, retained until the boundary is reached again.
  StridedMemRefType<char, 1> frameBatchPositionBytes{};
  StridedMemRefType<double, 2> frameBatchCells{};
  StridedMemRefType<double, 1> frameBatchParameters{};
  StridedMemRefType<double, 1> frameBatchEnergies{};
  StridedMemRefType<char, 1> frameBatchGradients{};
  StridedMemRefType<double, 2> frameBatchStrain{};
  StridedMemRefType<char, 1> frameBatchRows{};
  int64_t frameBatchPositionWidth = 8;
  StridedMemRefType<double, 1> frameBatchTangent{}, frameBatchCotangent{};
  StridedMemRefType<double, 1> frameBatchJvp{}, frameBatchVjp{};
  StridedMemRefType<char, 1> frameBatchAux{};
  StridedMemRefType<int64_t, 1> frameBatchStatus{};
  int64_t frameBatchInitialStatus = std::numeric_limits<int64_t>::max();
  int64_t frameBatchCurrentFrame = 0;
  std::function<void(int64_t)> frameBatchFrame;
  /// Of a product program (D381, #726): the cotangent of
  /// the gradient in the positions of the next frame, in the order of the
  /// input and the type of the state, and that of its energy, which the
  /// entry takes at each boundary in place of the asks (D380: request 2,
  /// returned buffer 1).
  std::unique_ptr<HostBuffer<2>> frameCotangent;
  double frameEnergyCotangent = 0.0;
  /// Of a product program of forward mode (#726,
  /// D389): the directions of the slots, then those
  /// of each field of the gradient, N values each, in f64, which the entry
  /// takes at each frame through mdrtFrameDirection.
  std::vector<double> frameDirections;
  size_t frameDirectionSlots = 0;
  /// The particle at each place of the program, once read.
  std::vector<int32_t> places;
};

namespace {
/// The activation whose code runs, and one that is about to begin.
compiler::Activation *runningActivation = nullptr;
compiler::Activation *startingActivation = nullptr;

/// The stack of an activation. The entry ran on the stack of the thread that
/// called it, of 8 MiB on Linux; its pages are committed as they are used.
constexpr size_t activationStack = size_t(64) << 20;

void runActivation() {
  compiler::Activation *a = startingActivation;
  a->engine->function(a->arguments.pointers.data());
  // The loop over parts has no end; the host ends an activation at a
  // boundary.
  a->returned = true;
}

/// The end of a part, or the end of the start of an activation: the state
/// where it is, and the memory where the next part's step and counts go.
extern "C" void _mlir_ciface_mdrtPartBoundary(StridedMemRefType<char, 2> *x,
                                              StridedMemRefType<char, 2> *v,
                                              StridedMemRefType<char, 2> *f,
                                              StridedMemRefType<int32_t, 1> *id,
                                              double notNumbers,
                                              StridedMemRefType<int64_t, 1> *counts) {
  compiler::Activation *a = runningActivation;
  // The frames of the part, and the changes of the cell of the trajectory
  // queued with them, are in the trajectory when it returns to the host
  // (D400). The entry gives the host control only here, so this
  // is the one wait of a simulation for its frames: the changes of the
  // reporters, a cell set from Python, a checkpoint, a frame of the state,
  // and the end of the simulation all come after it, with nothing queued.
  if (driver::Output *output = driver::getOutput())
    driver::waitForFrames(*output);
  a->x = *x;
  a->v = *v;
  a->f = *f;
  a->id = *id;
  a->notNumbers = notNumbers;
  a->boundary = static_cast<const char *>(__builtin_frame_address(0));
  a->atBoundary = true;
  swapcontext(&a->context, &a->host);
  // The next part.
  for (size_t k = 0; k != a->next.size(); ++k)
    counts->data[counts->offset + k * counts->strides[0]] = a->next[k];
}

/// The boundary of a program of frames (D251): the entry
/// waits here for the next frame, and takes the buffer of the host that
/// holds its positions as the result, its cell in `cell`, and in `asks`
/// what the host asks of it besides (D252). What the last
/// frame gave has reached the host through the calls of its evaluation.
extern "C" void
_mlir_ciface_mdrtFrameBoundary(StridedMemRefType<char, 2> *positions,
                               StridedMemRefType<double, 1> *cell,
                               StridedMemRefType<double, 1> *asks) {
  compiler::Activation *a = runningActivation;
  a->boundary = static_cast<const char *>(__builtin_frame_address(0));
  a->atBoundary = true;
  swapcontext(&a->context, &a->host);
  *positions = a->framePositions->descriptor;
  for (size_t k = 0; k != a->frameCell.size(); ++k)
    cell->data[cell->offset + k * cell->strides[0]] = a->frameCell[k];
  for (size_t k = 0; k != a->frameAsks.size(); ++k)
    asks->data[asks->offset + k * asks->strides[0]] = a->frameAsks[k];
}
/// The boundary of a product program (D381, #726): as
/// `mdrtFrameBoundary`, with the buffer of the cotangent of the gradient in
/// the positions as a second result and the cotangent of the energy in
/// element 2 of `asks` (D380).
struct FrameProductBuffers {
  StridedMemRefType<char, 2> positions, cotangent;
};
struct FrameBatchBuffers {
  StridedMemRefType<char, 1> positions;
  StridedMemRefType<double, 2> cells;
  StridedMemRefType<double, 1> parameters;
  StridedMemRefType<double, 1> energies;
  StridedMemRefType<char, 1> gradients;
  StridedMemRefType<double, 2> strain;
  StridedMemRefType<char, 1> rows;
  int64_t positionWidth;
  StridedMemRefType<double, 1> tangent, cotangent, jvp, vjp;
  StridedMemRefType<char, 1> aux;
  int64_t initialStatus;
};
extern "C" void mdrtFrameBatchFrame(int64_t frame) {
  runningActivation->frameBatchCurrentFrame = frame;
  if (runningActivation->frameBatchFrame)
    runningActivation->frameBatchFrame(frame);
}
extern "C" void
_mlir_ciface_mdrtFrameBatchBoundary(FrameBatchBuffers *buffers,
                                   StridedMemRefType<double, 1> *asks,
                                   StridedMemRefType<int64_t, 1> *status) {
  compiler::Activation *a = runningActivation;
  a->frameBatchStatus = *status;
  a->boundary = static_cast<const char *>(__builtin_frame_address(0));
  a->atBoundary = true;
  swapcontext(&a->context, &a->host);
  buffers->positions = a->frameBatchPositionBytes;
  buffers->cells = a->frameBatchCells;
  buffers->parameters = a->frameBatchParameters;
  buffers->energies = a->frameBatchEnergies;
  buffers->gradients = a->frameBatchGradients;
  buffers->strain = a->frameBatchStrain;
  buffers->rows = a->frameBatchRows;
  buffers->positionWidth = a->frameBatchPositionWidth;
  buffers->tangent = a->frameBatchTangent;
  buffers->cotangent = a->frameBatchCotangent;
  buffers->jvp = a->frameBatchJvp;
  buffers->vjp = a->frameBatchVjp;
  buffers->aux = a->frameBatchAux;
  buffers->initialStatus = a->frameBatchInitialStatus;
  for (size_t k = 0; k != a->frameAsks.size(); ++k)
    asks->data[asks->offset + k * asks->strides[0]] = a->frameAsks[k];
}
extern "C" void
_mlir_ciface_mdrtFrameProductBoundary(FrameProductBuffers *buffers,
                                      StridedMemRefType<double, 1> *cell,
                                      StridedMemRefType<double, 1> *asks) {
  compiler::Activation *a = runningActivation;
  a->boundary = static_cast<const char *>(__builtin_frame_address(0));
  a->atBoundary = true;
  swapcontext(&a->context, &a->host);
  buffers->positions = a->framePositions->descriptor;
  buffers->cotangent = a->frameCotangent->descriptor;
  for (size_t k = 0; k != a->frameCell.size(); ++k)
    cell->data[cell->offset + k * cell->strides[0]] = a->frameCell[k];
  double values[3] = {0.0, 0.0, a->frameEnergyCotangent};
  for (size_t k = 0; k != 3; ++k)
    asks->data[asks->offset + k * asks->strides[0]] = values[k];
}
/// The directions of forward mode (#726, D389):
/// those of the slots for `part` -1, those of field `part` otherwise, into
/// `values`, whose size the entry gives.
extern "C" void
_mlir_ciface_mdrtFrameDirection(int64_t part,
                                StridedMemRefType<double, 1> *values) {
  compiler::Activation *a = runningActivation;
  size_t begin = part < 0 ? 0 : a->frameDirectionSlots + part * values->sizes[0];
  for (int64_t k = 0; k != values->sizes[0]; ++k) {
    size_t at = begin + k;
    values->data[values->offset + k * values->strides[0]] =
        at < a->frameDirections.size() ? a->frameDirections[at] : 0.0;
  }
}
} // namespace

Simulation::~Simulation() {
  std::lock_guard<std::mutex> lock(getRunMutex());
  // The files of the reports are complete when the simulation ends.
  if (output) {
    // Gives back the slots of the frames; nothing is queued after the end
    // of the last part (mdrtPartBoundary).
    driver::finishFrames(*output);
    output->energies.close();
    if (output->trajectory)
      output->trajectory->close();
  }
  // The activation runs the code of the engine, and is ended first
  // (D199).
  endActivation(Ended::NotBegun);
  freeSnapshot();
  // What was kept for the activations of the entry, after the last of them.
  if (keptTuples)
    if (auto close = findRuntime<void(void *)>(keptTuplesOnDevice
                                                   ? "mdrtDeviceTuplesClose"
                                                   : "mdrtTuplesClose"))
      close(keptTuples);
  compiled.reset();
}

std::tuple<int64_t, int64_t, double> Simulation::getKeptTuples() const {
  int64_t counts[2] = {0, 0};
  double seconds = 0.0;
  if (keptTuples) {
    if (auto read = findRuntime<void(void *, int64_t *)>(
            keptTuplesOnDevice ? "mdrtDeviceTuplesCounts"
                               : "mdrtTuplesCounts"))
      read(keptTuples, counts);
    if (auto read = findRuntime<double(void *)>(
            keptTuplesOnDevice ? "mdrtDeviceTuplesSeconds"
                               : "mdrtTuplesSeconds"))
      seconds = read(keptTuples);
  }
  return {counts[0], counts[1], seconds};
}

std::array<int64_t, 3> Simulation::getStartArguments() const {
  return startArguments ? startArguments->counts : std::array<int64_t, 3>{};
}

bool Simulation::spoilStartArgument() {
  if (!activation || activation->arguments.handed.empty())
    return false;
  const HandedBuffer &handed = activation->arguments.handed.front();
  if (!handed.bytes)
    return false;
  ++*const_cast<char *>(handed.data);
  return true;
}

std::array<int64_t, 5> Simulation::getTunableBuilds() const {
  if (!tuned)
    return {0, 0, 0, 0, 0};
  std::pair<size_t, size_t> arrays =
      tuned->arrays ? countArrays(*tuned->arrays) : std::pair<size_t, size_t>();
  return {tuned->keptBuilds, tuned->anewBuilds,
          static_cast<int64_t>(arrays.first),
          static_cast<int64_t>(arrays.second), tuned->comparisons};
}

const std::string &Simulation::getProgramText() const {
  return compiled->program.module;
}

std::vector<std::string> Simulation::getStartValueNames() const {
  std::vector<std::string> names;
  for (const auto &value : compiled->program.startValues)
    names.push_back(value.name);
  return names;
}

size_t Simulation::getStackInUse() const {
  if (!activation || !activation->boundary)
    return 0;
  const char *top =
      static_cast<const char *>(activation->stack) + activation->stackSize;
  return static_cast<size_t>(top - activation->boundary);
}

static llvm::Expected<std::unique_ptr<Simulation::Engine>>
compileEngine(const Control &control, const System &system,
              const model::Execution &execution, bool cache,
              compiler::CodeStore *store) {
  auto engine = std::make_unique<Simulation::Engine>();
  engine->control = control;
  // The program of a model term asks the plugin for its cutoff
  // (D277).
  driver::setPluginDirectory(compiler::getRuntimeDirectory());
  auto program = buildProgram(control, system);
  if (!program)
    return program.takeError();
  engine->program = std::move(*program);
  engine->volume = system.box[0] * system.box[1] * system.box[2];
  if (control.target == Target::GPU)
    compiler::useCudaToolkit();
  // The context lowers with the threads of the process, so that a
  // simulation keeps no pool of its own (D211).
  engine->context = std::make_unique<mlir::MLIRContext>(
      compiler::getRegistry(), mlir::MLIRContext::Threading::DISABLED);
  compiler::shareThreadPool(*engine->context);
  auto seconds = [start = std::chrono::steady_clock::now()] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         start).count();
  };
  auto gpu = compiler::getGpuOptions(control, execution.device, cache);
  if (!gpu)
    return gpu.takeError();
  static std::once_flag native;
  std::call_once(native, [] {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
  });
  // The code that an earlier simulation of the program left, under the key
  // of everything that the lowering and the code generation read: the
  // module, the pipeline with its options, the entry, and the machine
  // (D236). `cache=False` generates everything anew.
  auto targetMachine = compiler::createHostMachine();
  if (!targetMachine)
    return targetMachine.takeError();
  std::string codegen = compiler::hostCodegen();
  std::string key;
  std::shared_ptr<const compiler::KeptCode> kept;
  if (!cache)
    store = nullptr;
  if (store) {
    // The CUDA toolkit, whose libdevice and ptxas the lowering of a GPU
    // program takes, is not an option of the pipeline.
    std::string machine = compiler::describeMachine(**targetMachine, codegen);
    if (control.target == Target::GPU)
      for (const char *name : {"CUDA_ROOT", "CUDA_HOME", "CUDA_PATH"}) {
        const char *root = std::getenv(name);
        machine += std::string(name) + "=" + (root ? root : "") + "\n";
      }
    key = compiler::getCodeKey(
        engine->program.module,
        compiler::getPipeline(control, engine->program, *gpu),
        engine->program.entry, machine);
    kept = store->find(key);
  }
  if (!kept) {
    auto module = compiler::lowerModule(*engine->context, control,
                                        engine->program, &engine->stats, *gpu);
    if (!module)
      return module.takeError();
    engine->module = std::move(*module);
    engine->stats.pipelineSeconds = seconds();
  }
  std::string directory = compiler::getRuntimeDirectory();
  if (directory.empty())
    return unsupported("cannot find the MDIR runtime (libmdrt.so); set "
                       "MDIR_RUNTIME_DIR to the directory that holds it");
  auto library = [&](StringRef dir, StringRef name) {
    llvm::SmallString<256> path(dir);
    llvm::sys::path::append(path, name);
    return std::string(path);
  };
  std::vector<std::string> paths = {library(directory, "libmdrt.so")};
  if (control.target == Target::GPU) {
    paths.push_back(library(directory, "libmdrt_cuda.so"));
  } else if (control.threads > 1) {
    setenv("OMP_NUM_THREADS", std::to_string(control.threads).c_str(), 1);
    std::string omp = library(directory, "libomp.so");
    if (!llvm::sys::fs::exists(omp))
      omp = library(MDIR_LLVM_LIBRARY_DIR, "libomp.so");
    paths.push_back(omp);
  }
  for (const std::string &path : paths)
    if (!llvm::sys::fs::exists(path))
      return unsupported("cannot find '" + path + "'");

  // The fast scheduler for the host code, and the option as it was once
  // the code is generated, so that a run that compiles after a skin search
  // still finds the scheduler of its command line, or none (#829).
  compiler::FastHostScheduler fastScheduler(/*keepCommandLine=*/false);
  double jitStart = seconds();
  auto created = compiler::JITEngine::create(
      kept ? mlir::ModuleOp() : *engine->module, std::move(*targetMachine),
      paths, engine->program.entry, codegen, cache, /*keep=*/store != nullptr,
      kept);
  if (!created) {
    return llvm::make_error<compiler::CompileError>(
        "cannot compile the program for execution: " +
        llvm::toString(created.takeError()));
  }
  engine->engine = std::move(*created);
  bool writesForces = engine->program.writesForces;
  auto symbolError = engine->engine->registerSymbols([&](llvm::orc::MangleAndInterner interner) {
    llvm::orc::SymbolMap symbols;
    auto add = [&](StringRef name, void *function) {
      symbols[interner(name)] = {llvm::orc::ExecutorAddr::fromPtr(function),
                                 llvm::JITSymbolFlags::Exported};
    };
    add("_mlir_ciface_mdrtWriteEnergies", (void *)&_mlir_ciface_mdrtWriteEnergies);
    add("_mlir_ciface_mdrtWriteFrame", (void *)&_mlir_ciface_mdrtWriteFrame);
    add("_mlir_ciface_mdrtStageFrame", (void *)&_mlir_ciface_mdrtStageFrame);
    add("_mlir_ciface_mdrtCheckSpread", (void *)&_mlir_ciface_mdrtCheckSpread);
    add("_mlir_ciface_mdrtWriteTerms", (void *)&_mlir_ciface_mdrtWriteTerms);
    add("_mlir_ciface_mdrtWriteVirial", (void *)&_mlir_ciface_mdrtWriteVirial);
    add("_mlir_ciface_mdrtModelEvaluate",
        (void *)&_mlir_ciface_mdrtModelEvaluate);
    add("_mlir_ciface_mdrtModelEvaluateEnergy",
        (void *)&_mlir_ciface_mdrtModelEvaluateEnergy);
    add("_mlir_ciface_mdrtModelEvaluateEdges",
        (void *)&_mlir_ciface_mdrtModelEvaluateEdges);
    add("_mlir_ciface_mdrtModelEvaluateEdgesEnergy",
        (void *)&_mlir_ciface_mdrtModelEvaluateEdgesEnergy);
    add("_mlir_ciface_mdrtWriteFrameForces",
        (void *)&_mlir_ciface_mdrtWriteFrameForces);
    add("_mlir_ciface_mdrtWriteFrameProductForces",
        (void *)&_mlir_ciface_mdrtWriteFrameProductForces);
    add("_mlir_ciface_mdrtFrameDirection",
        (void *)&_mlir_ciface_mdrtFrameDirection);
    add("_mlir_ciface_mdrtWriteFrameVirial",
        (void *)&_mlir_ciface_mdrtWriteFrameVirial);
    add("_mlir_ciface_mdrtAddBath", (void *)&_mlir_ciface_mdrtAddBath);
    add("mdrtNoseHooverFactor", (void *)&mdrtNoseHooverFactor);
    add("mdrtWriteSolvent", (void *)&mdrtWriteSolvent);
    add("mdrtBath", (void *)&mdrtBath);
    add("mdrtSetBath", (void *)&mdrtSetBath);
    add("_mlir_ciface_mdrtWritePull", (void *)&_mlir_ciface_mdrtWritePull);
    add("_mlir_ciface_mdrtWriteFreeEnergy",
        (void *)&_mlir_ciface_mdrtWriteFreeEnergy);
    add("_mlir_ciface_mdrtWriteObservables",
        (void *)&_mlir_ciface_mdrtWriteObservables);
    add("_mlir_ciface_mdrtWriteTunableGradient",
        (void *)&_mlir_ciface_mdrtWriteTunableGradient);
    add("_mlir_ciface_mdrtWriteTunableGradientField",
        (void *)&_mlir_ciface_mdrtWriteTunableGradientField);
    add("_mlir_ciface_mdrtScaleMasterEdge", (void *)&_mlir_ciface_mdrtScaleMasterEdge);
    add("_mlir_ciface_mdrtSetBox", (void *)&_mlir_ciface_mdrtSetBox);
    add("_mlir_ciface_mdrtSetTilt", (void *)&_mlir_ciface_mdrtSetTilt);
    add("_mlir_ciface_mdrtSetBarostatState",
        (void *)&_mlir_ciface_mdrtSetBarostatState);
    add("_mlir_ciface_mdrtWriteMinimization",
        (void *)&_mlir_ciface_mdrtWriteMinimization);
    add("_mlir_ciface_mdrtFinish", (void *)&_mlir_ciface_mdrtFinish);
    // The memory of the host that the code allocates, freed after each call.
    add("malloc", (void *)&allocateForCode);
    add("free", (void *)&freeForCode);
    add("_mlir_ciface_mdrtPartBoundary",
        (void *)&_mlir_ciface_mdrtPartBoundary);
    add("_mlir_ciface_mdrtFrameBoundary",
        (void *)&_mlir_ciface_mdrtFrameBoundary);
    add("_mlir_ciface_mdrtFrameBatchBoundary",
        (void *)&_mlir_ciface_mdrtFrameBatchBoundary);
    add("mdrtFrameBatchFrame", (void *)&mdrtFrameBatchFrame);
    add("_mlir_ciface_mdrtFrameProductBoundary",
        (void *)&_mlir_ciface_mdrtFrameProductBoundary);
    add("_mlir_ciface_mdrtWriteCheckpoint",
        writesForces ? (void *)&_mlir_ciface_mdrtWriteCheckpointWithForces
                     : (void *)&_mlir_ciface_mdrtWriteCheckpoint);
    return symbols;
  });

  if (symbolError)
    return std::move(symbolError);

  // The runtime takes the failures that it cannot return from to the
  // simulation, and a GPU simulation the device that the process uses.
  if (auto set = reinterpret_cast<void (*)(void (*)(const char *))>(
          llvm::sys::DynamicLibrary::SearchForAddressOfSymbol(
              "mdrtSetStopHandler")))
    set(&stopPart);
  // The runtime of a device stops a run whose plan of FFT cannot be made
  // (#323).
  if (auto set = reinterpret_cast<void (*)(void (*)(const char *))>(
          llvm::sys::DynamicLibrary::SearchForAddressOfSymbol(
              "mdrtCudaSetStopHandler")))
    set(&stopPart);
  if (control.target == Target::GPU) {
    if (usedDevice >= 0 && usedDevice != execution.device) {
      return unsupported("this process runs its GPU simulations on device " +
                         llvm::Twine(usedDevice) + "; a simulation on device " +
                         llvm::Twine(execution.device) +
                         " needs a process of its own");
    }
    if (usedDevice < 0) {
      auto select = reinterpret_cast<void (*)(int32_t)>(
          llvm::sys::DynamicLibrary::SearchForAddressOfSymbol(
              "mgpuSetDefaultDevice"));
      if (!select) {
        return unsupported("the GPU runtime does not select devices");
      }
      select(static_cast<int32_t>(execution.device));
      usedDevice = execution.device;
    }
  }
  // Loads the kernels of a GPU; the functions of the driver are known.
  if (auto error = engine->engine->initialize())
    return llvm::make_error<compiler::CompileError>(llvm::toString(std::move(error)));
  auto function = engine->engine->lookupPacked(engine->program.entry);
  if (!function)
    return llvm::make_error<compiler::CompileError>(
        llvm::toString(function.takeError()));
  engine->function = *function;
  engine->stats += engine->engine->getCompileStats();
  engine->stats.programs = 1;
  engine->stats.bypassed = cache ? 0 : 1;
  engine->stats.engineSeconds = seconds() - jitStart;
  if (kept) {
    engine->stats.reused = 1;
    engine->stats.reuseSavedSeconds = kept->seconds;
  } else if (store) {
    // What a later simulation saves: the pipeline, and the object as this
    // simulation came by it.
    const compiler::CompileStats &s = engine->stats;
    if (auto code = engine->engine->takeCode(
            s.pipelineSeconds + s.compileSeconds + s.lookupSeconds))
      store->insert(key, std::move(code));
  }

  engine->masses = system.masses;
  return std::move(engine);
}

llvm::Expected<std::unique_ptr<Simulation>>
Simulation::create(const model::PreparedModel &prepared, bool cache,
                   compiler::CodeStore *store, bool frames,
                   bool frameProduct, bool frameProductPositions, bool deviceBatch,
                   bool frameProductDirection, const Checkpoint *checkpoint,
                   bool retuneTowers) {
  if (deviceBatch && (!frames || frameProduct))
    return inputError("the device batch entry requires frames without the separate force product");
  std::unique_lock<std::mutex> lock(getRunMutex());
  const Control &given = prepared.control;
  bool trotter = given.barostat &&
                 (given.barostatWork == BarostatWork::Trotter ||
                  given.barostatWork == BarostatWork::TrotterFirstOrder);
  if (trotter && given.barostatPeriod == 1)
    return unsupported("a simulation with a barostat that scales the cell "
                       "every step (coupling period 1) is not supported yet");
  const System &start = prepared.system;
  std::unique_ptr<Simulation> simulation(new Simulation());
  struct UnlockBeforeCleanup {
    std::unique_lock<std::mutex> &lock;
    ~UnlockBeforeCleanup() { if (lock.owns_lock()) lock.unlock(); }
  } unlockBeforeCleanup{lock};
  simulation->prepared = prepared;
  Control &control = simulation->prepared.control;
  // A minimization takes the steps of its schedule unless told otherwise,
  // and begins with the step of the control (D202).
  simulation->minimizationSteps = control.numSteps;
  simulation->minimizationSize = control.minimizeStep * units::length;
  // A tolerance is checked every energy period of the program, at the
  // steps where `mdir run` writes its rows (D219).
  simulation->minimizationCheckPeriod = control.energyPeriod;
  control = compiler::getSegmentsControl(control);
  control.frames = frames;
  if (deviceBatch) {
    control.frameMode = Control::FrameMode::DeviceBatch;
    control.frameBatchTunables = std::make_shared<model::TunableSet>(prepared.tunables);
  }
  control.frameProduct = frames && frameProduct;
  control.frameProductPositions = control.frameProduct && frameProductPositions;
  control.frameProductDirection = control.frameProduct && !frameProductPositions &&
                                  frameProductDirection;
  System &system = simulation->system;
  system = start;
  size_t count = system.getNumParticles();
  // A state without velocities begins at rest.
  if (system.velocities.size() != 3 * count)
    system.velocities.assign(3 * count, 0.0);
  // The reference of restraints is the model's (D198),
  // or the positions it begins at; its cell is that of the start.
  if (system.referencePositions.size() != system.positions.size())
    system.referencePositions = system.positions;
  for (int k = 0; k != 3; ++k)
    system.inputBox[k] = system.box[k];

  if (control.neighborStructure == NeighborStructure::Towers) {
    StringRef height;
    if (checkpoint && checkpoint->getNumParticles() == count)
      height = checkpoint->towersCellHeight;
    bool changedHeight =
        !height.empty() && height != control.towersSetup.launch.cellHeight;
    if (retuneTowers || changedHeight) {
      std::optional<System> trial;
      if (!height.empty()) {
        trial = system;
        trial->positions = checkpoint->positions;
        trial->setInitialCell(control, checkpoint->box, checkpoint->tilt);
      }
      auto report = compiler::checkTowersShape(
          control, trial ? *trial : system, /*setup=*/true, height,
          &control.towersSetup, cache, prepared.execution.device);
      if (!report)
        return report.takeError();
    }
  }

  // The values of the tunables are put into the system that the program is
  // built from to build them anew (D213).
  simulation->compiledSystem = system;
  simulation->tunableValues = prepared.tunables.values;
  simulation->tunablesHistory = {{0, 0}};
  simulation->publishTunables();
  auto engine =
      compileEngine(control, system, prepared.execution, cache, store);
  if (!engine) {
    lock.unlock();
    return engine.takeError();
  }
  simulation->compiled = std::move(*engine);

  auto output = std::make_unique<Output>();
  output->log.quiet = true;
  output->embedded = true;
  output->timestep = control.timestep;
  output->couples = control.getCouplingPeriod() > 0 && !control.isLangevin();
  output->changesCell = control.barostat;
  if (control.barostat && control.precision != Precision::Double)
    output->checkpoint.masterCell.assign(system.inputMasterCell.begin(),
                                         system.inputMasterCell.end());
  // Brownian dynamics has no momenta (D163b), and a Nose-Hoover chain
  // begins at rest (D163a), as in `mdir run` (D249).
  output->overdamped = control.isBrownian();
  output->halfTemperature = control.isLangevin();
  output->setChain(control, system);
  output->bathKinetic = 0.5 * system.getDegreesOfFreedom() *
                        units::boltzmann * control.temperature;
  output->leastEdge = 2.0 * control.cutoffDistance * units::length;
  output->leastReachEdge =
      control.neighborStructure == driver::NeighborStructure::Groups
          ? control.pairlistDistance * units::length / 0.999
          : 0.0;
  output->degreesOfFreedom = system.getDegreesOfFreedom();
  output->solventFreedom = system.getSolventDegreesOfFreedom();
  output->periodic = control.periodic;
  output->listReach = control.pairlistDistance * units::length;
  for (int k = 0; k != 3; ++k) {
    output->box[k] = system.box[k];
    // A barostat reports the cell it has scaled to the checkpoint of the
    // output (`mdrtSetBox`, `mdrtSetTilt`); until its first scaling the
    // cell is that of the start.
    output->checkpoint.box[k] = system.box[k];
    output->checkpoint.tilt[k] = system.tilt[k];
  }
  output->volume = system.box[0] * system.box[1] * system.box[2];
  output->endStep = 0;
  output->tunablesVersion = prepared.tunables.empty() ? -1 : 0;
  output->minimizeStepFloor = control.getMinimizeStepFloor() * units::length;
  output->minimizeFirstStep = simulation->minimizationSize;
  // The learned potentials (D270) on the device that the
  // simulation's runtime uses. In Python the module has imported torch
  // and checked its version against the plugin's before.
  if (!control.models.empty()) {
    auto models = driver::ModelTerms::load(control, system,
                                           compiler::getRuntimeDirectory());
    if (!models) {
      lock.unlock();
      return llvm::make_error<compiler::CompileError>(
          llvm::toString(models.takeError()));
    }
    output->models = std::move(*models);
  }
  simulation->output = std::move(output);
  lock.unlock();
  return std::move(simulation);
}

compiler::CompileStats Simulation::getCompileStats() const {
  CompileStats stats;
  if (compiled)
    stats += compiled->stats;
  return stats;
}

llvm::Expected<Simulation::Engine *> Simulation::getEngine() {
  return compiled.get();
}

llvm::Error Simulation::startActivation(int64_t firstCall) {
  HostProfile::Scope profiled(hostTimes);
  HostMark mark("start.arguments");
  Engine &engine = *compiled;
  const Program &p = engine.program;
  auto a = std::make_unique<Activation>();
  a->engine = &engine;
  a->onDevice = engine.control.target == Target::GPU;
  output->onDevice = a->onDevice;
  size_t count = system.getNumParticles();
  // The arguments in the order of the entry (Builder.h), from the state of
  // the host. The first call begins the run and ignores the forces that it
  // is given (D211); a later one continues those given.
  Arguments &args = a->arguments;
  if (!startArguments)
    startArguments = std::make_unique<StartArguments>();
  StartArguments &kept = *startArguments;
  // With MDRT_CHECK_KEPT_TUPLES, each conversion that is taken as it was
  // kept is made anew and compared, and each buffer that the entry takes
  // without a copy is copied here and compared when the activation ends
  // (D258).
  bool checks = std::getenv("MDRT_CHECK_KEPT_TUPLES") != nullptr;
  auto handOver = [&](std::string name, const void *data, size_t bytes) {
    HandedBuffer handed;
    handed.name = std::move(name);
    handed.data = static_cast<const char *>(data);
    handed.bytes = bytes;
    if (checks && bytes)
      handed.atStart.assign(handed.data, handed.data + bytes);
    args.handed.push_back(std::move(handed));
  };
  // An array of the program in the type of the entry: handed as it is, or,
  // in a simulation that keeps nothing for its starts, copied.
  auto hand = [&](std::string name, const void *data, size_t bytes) -> void * {
    if (!keepsStartArguments) {
      const char *from = static_cast<const char *>(data);
      args.copies.emplace_back(from, from + bytes);
      ++kept.counts[2];
      return args.copies.back().data();
    }
    handOver(std::move(name), data, bytes);
    ++kept.counts[0];
    return const_cast<void *>(data);
  };
  // An array of the program that the entry takes in its own type is handed
  // as it is; one in another type, as the conversion that the simulation
  // keeps for its slot if that was made from the same array.
  kept.converted.resize(1 + p.fields.size());
  auto readOnly = [&](size_t slot, const SharedArray<double> &source,
                      Element element, bool integer,
                      const std::string &name) -> void * {
    if (!integer && element == Element::F64) {
      args.heldReals.push_back(source);
      return hand(name, source.data(), source.size() * sizeof(double));
    }
    StartArguments::Converted &c = kept.converted[slot];
    size_t width = integer ? sizeof(int32_t)
                           : (element == Element::F32 ? sizeof(float)
                                                      : sizeof(double));
    auto convert = [&](std::vector<char> &to) {
      to.resize(source.size() * width);
      const double *from = source.data();
      for (size_t i = 0, e = source.size(); i != e; ++i) {
        if (integer) {
          int32_t value = static_cast<int32_t>(from[i]);
          std::memcpy(&to[i * width], &value, width);
        } else {
          float value = static_cast<float>(from[i]);
          std::memcpy(&to[i * width], &value, width);
        }
      }
    };
    if (!keepsStartArguments) {
      args.copies.emplace_back();
      convert(args.copies.back());
      ++kept.counts[2];
      return args.copies.back().data();
    }
    bool current = c.source.shares(source) && c.element == element &&
                   c.integer == integer &&
                   c.storage.size() == source.size() * width;
    if (current) {
      ++kept.counts[1];
      if (checks) {
        std::vector<char> anew;
        convert(anew);
        if (anew != c.storage) {
          llvm::errs() << "mdir: the conversion of " << name
                       << " that was kept from an earlier start differs "
                          "from the one made anew; this is a defect of "
                          "mdir\n";
          std::abort();
        }
      }
    } else {
      ++kept.counts[2];
      convert(c.storage);
      c.source = source;
      c.element = element;
      c.integer = integer;
    }
    handOver("the conversion of " + name, c.storage.data(), c.storage.size());
    return c.storage.data();
  };
  auto real = [&](void *data) {
    auto d = std::make_unique<StridedMemRefType<char, 1>>();
    d->basePtr = d->data = static_cast<char *>(data);
    d->offset = 0;
    d->sizes[0] = count;
    d->strides[0] = 1;
    addDescriptor(args.pointers, *d);
    args.reals.push_back(std::move(d));
  };
  // The arguments by kind, for the measurements (#326).
  HostMark kind("start.arguments.state");
  kept.positions.fill(system.positions.data(), system.positions.size(),
                      p.state, count);
  kept.positions.addTo(args.pointers);
  if (engine.control.frames && engine.control.frameMode == Control::FrameMode::Host)
    a->framePositions =
        std::make_unique<HostBuffer<2>>(system.positions, p.state, count);
  if (engine.control.frames && engine.control.frameProduct)
    a->frameCotangent = std::make_unique<HostBuffer<2>>(
        std::vector<double>(system.positions.size(), 0.0), p.state, count);
  kept.velocities.fill(system.velocities.data(), system.velocities.size(),
                       p.state, count);
  kept.velocities.addTo(args.pointers);
  kind.next("start.arguments.forces");
  if (p.takesForces) {
    if (hasRun)
      kept.forces.fill(forces.data(), forces.size(), p.force, count);
    else
      kept.forces.fillZeros(3 * count, p.force, count);
    kept.forces.addTo(args.pointers);
  }
  kind.next("start.arguments.masses");
  real(readOnly(0, engine.masses, p.mass, false, "the masses"));
  kind.next("start.arguments.fields");
  for (size_t k = 0; k != p.fields.size(); ++k) {
    const Program::Field &field = p.fields[k];
    void *data = readOnly(1 + k, field.values, p.parameter, field.isInteger,
                          "the field '" + field.name + "' of the particles");
    if (!field.isInteger) {
      real(data);
      continue;
    }
    auto d = std::make_unique<StridedMemRefType<int32_t, 1>>();
    d->basePtr = d->data = static_cast<int32_t *>(data);
    d->offset = 0;
    d->sizes[0] = count;
    d->strides[0] = 1;
    addDescriptor(args.pointers, *d);
    args.integerFields.push_back(std::move(d));
  }
  // The tables are those of the program of the engine, which an update
  // replaces only after the activation has ended.
  kind.next("start.arguments.tables");
  for (const Program::Table &table : p.tables) {
    auto d = std::make_unique<StridedMemRefType<double, 2>>();
    d->basePtr = d->data = static_cast<double *>(
        hand("the table '" + table.name + "'", table.values.data(),
             table.values.size() * sizeof(double)));
    d->offset = 0;
    d->sizes[0] = table.count;
    d->sizes[1] = table.getColumns();
    d->strides[0] = table.getColumns();
    d->strides[1] = 1;
    addDescriptor(args.pointers, *d);
    args.tables.push_back(std::move(d));
  }
  kind.end();
  for (const Program::TupleSet &set : p.tupleSets) {
    HostMark tupleKind("start.arguments.members");
    args.heldMembers.push_back(set.members);
    auto m = std::make_unique<StridedMemRefType<int32_t, 2>>();
    m->basePtr = m->data = static_cast<int32_t *>(
        hand("the members of the tuple set '" + set.name + "'",
             set.members.data(), set.members.size() * sizeof(int32_t)));
    m->offset = 0;
    m->sizes[0] = set.size();
    m->sizes[1] = set.arity;
    m->strides[0] = set.arity;
    m->strides[1] = 1;
    addDescriptor(args.pointers, *m);
    args.members.push_back(std::move(m));
    tupleKind.next("start.arguments.tuple-fields");
    for (const Program::Field &field : set.fields) {
      args.heldReals.push_back(field.values);
      auto v = std::make_unique<StridedMemRefType<double, 1>>();
      v->basePtr = v->data = static_cast<double *>(
          hand("the field '" + field.name + "' of the tuple set '" +
                   set.name + "'",
               field.values.data(), field.values.size() * sizeof(double)));
      v->offset = 0;
      v->sizes[0] = set.size();
      v->strides[0] = 1;
      addDescriptor(args.pointers, *v);
      args.tupleFields.push_back(std::move(v));
    }
  }
  // The identities, which the entry may write, are written anew.
  kind.next("start.arguments.identities");
  kept.identities.resize(count);
  std::iota(kept.identities.begin(), kept.identities.end(), 0);
  args.identities.basePtr = args.identities.data = kept.identities.data();
  args.identities.offset = 0;
  args.identities.sizes[0] = count;
  args.identities.strides[0] = 1;
  addDescriptor(args.pointers, args.identities);
  kind.end();
  for (int k = 0; k != 3; ++k)
    a->box[k] = output->box[k];
  a->timestep = engine.control.timestep;
  a->start = step;
  a->runCount = p.runCount;
  a->seed = static_cast<int64_t>(engine.control.seed);
  a->firstCall = firstCall;
  a->firstSize = minimizationSize;
  // The tilts are those of the state of the host, which a commit of a
  // borrow may have changed since the program was built
  // (D238); the other values are the program's.
  static const char *const tiltNames[3] = {"tilt_bx", "tilt_cx", "tilt_cy"};
  for (const Program::StartValue &value : p.startValues) {
    double taken = value.value;
    if (value.name == "tunable_gradient" && gradientAsked)
      taken = 1.0;
    for (int k = 0; k != 3; ++k)
      if (value.name == tiltNames[k])
        taken = system.tilt[k];
    a->startValues.push_back(taken);
  }
  for (double &edge : a->box)
    args.pointers.push_back(&edge);
  args.pointers.push_back(&a->timestep);
  args.pointers.push_back(&a->start);
  args.pointers.push_back(&a->runCount);
  args.pointers.push_back(&a->seed);
  if (engine.control.minimize)
    args.pointers.push_back(&a->firstSize);
  args.pointers.push_back(&a->firstCall);
  for (double &value : a->startValues)
    args.pointers.push_back(&value);

  // A stack of its own, below which a page that is not mapped stops an
  // overflow.
  mark.next("start.open");
  void *stack = mmap(nullptr, activationStack, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_STACK,
                     -1, 0);
  if (stack == MAP_FAILED)
    return simulationError("cannot map the stack of the program: " +
                           llvm::Twine(std::strerror(errno)));
  size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  mprotect(stack, page, PROT_NONE);
  a->stack = stack;
  a->stackSize = activationStack;
  if (auto open = findRuntime<void *()>("mdrtActivationOpen"))
    a->hostRecord = open();
  if (a->onDevice)
    if (auto open = findRuntime<void *()>("mdrtDeviceActivationOpen"))
      a->deviceRecord = open();
  // What the activation before this one held of the kept structures of the
  // tuples is free to be taken or built anew (D253).
  if (!keptTuples) {
    keptTuplesOnDevice = a->onDevice;
    if (auto open = findRuntime<void *()>(a->onDevice ? "mdrtDeviceTuplesOpen"
                                                      : "mdrtTuplesOpen"))
      keptTuples = open();
  }
  if (keptTuples) {
    if (auto keep = findRuntime<void(void *, int32_t)>(
            keptTuplesOnDevice ? "mdrtDeviceTuplesKeep" : "mdrtTuplesKeep"))
      keep(keptTuples, keepsTuples ? 1 : 0);
    if (auto begin = findRuntime<void(void *)>(keptTuplesOnDevice
                                                   ? "mdrtDeviceTuplesBegin"
                                                   : "mdrtTuplesBegin"))
      begin(keptTuples);
  }
  getcontext(&a->context);
  a->context.uc_stack.ss_sp = stack;
  a->context.uc_stack.ss_size = activationStack;
  a->context.uc_link = &a->host;
  makecontext(&a->context, runActivation, 0);
  startingActivation = a.get();
  activation = std::move(a);
  mark.next("start.program");
  resumeActivation();
  mark.end();
  startingActivation = nullptr;
  return llvm::Error::success();
}

void Simulation::resumeActivation() {
  Activation &a = *activation;
  waitForConsumers();
  ++generation;
  a.atBoundary = false;
  if (auto enter = findRuntime<void(void *)>("mdrtActivationEnter"))
    enter(a.hostRecord);
  if (a.onDevice)
    if (auto enter = findRuntime<void(void *)>("mdrtDeviceActivationEnter"))
      enter(a.deviceRecord);
  if (keptTuples)
    if (auto enter = findRuntime<void(void *)>(keptTuplesOnDevice
                                                   ? "mdrtDeviceTuplesEnter"
                                                   : "mdrtTuplesEnter"))
      enter(keptTuples);
  {
    std::lock_guard<std::mutex> lock(getAllocationMutex());
    currentAllocations = &a.allocations;
  }
  runningActivation = &a;
  swapcontext(&a.host, &a.context);
  runningActivation = nullptr;
  {
    std::lock_guard<std::mutex> lock(getAllocationMutex());
    currentAllocations = nullptr;
  }
  if (auto leave = findRuntime<void()>("mdrtActivationLeave"))
    leave();
  if (a.onDevice)
    if (auto leave = findRuntime<void()>("mdrtDeviceActivationLeave"))
      leave();
  if (keptTuples)
    if (auto leave = findRuntime<void()>(keptTuplesOnDevice
                                             ? "mdrtDeviceTuplesLeave"
                                             : "mdrtTuplesLeave"))
      leave();
}

void Simulation::endActivation(Ended reason) {
  if (!activation)
    return;
  HostProfile::Scope profiled(hostTimes);
  HostMark mark("end");
  ended = reason;
  Activation &a = *activation;
  waitForConsumers();
  ++generation;
  // The buffers that the entry took without a copy are those it was given
  // (D258): checked where they were copied at the start.
  for (const HandedBuffer &handed : a.arguments.handed) {
    if (handed.atStart.size() != handed.bytes || !handed.bytes)
      continue;
    if (std::memcmp(handed.atStart.data(), handed.data, handed.bytes) != 0) {
      llvm::errs() << "mdir: " << handed.name
                   << ", which the entry of the program takes without a "
                      "copy and never writes, differs at the end of the "
                      "activation from what it was given; this is a defect "
                      "of mdir\n";
      std::abort();
    }
  }
  // Its code waits at a boundary and never runs again. What it allocated
  // is freed: its blocks of the device return to the pool of the runtime
  // (#110).
  if (a.deviceRecord)
    if (auto close = findRuntime<void(void *)>("mdrtDeviceActivationClose"))
      close(a.deviceRecord);
  if (a.hostRecord)
    if (auto close = findRuntime<void(void *)>("mdrtActivationClose"))
      close(a.hostRecord);
  {
    std::lock_guard<std::mutex> lock(getAllocationMutex());
    for (void *pointer : a.allocations)
      std::free(pointer);
    a.allocations.clear();
  }
  if (a.stack)
    munmap(a.stack, a.stackSize);
  activation.reset();
}

namespace {
size_t getWidth(Element element) {
  return element == Element::F32 ? sizeof(float) : sizeof(double);
}
/// The address of the first element of a buffer that the program gave.
template <typename T, int Rank>
const char *getStart(const StridedMemRefType<T, Rank> &buffer, size_t width) {
  return reinterpret_cast<const char *>(buffer.data) + buffer.offset * width;
}

/// The state of the program, in its order and in the types it is stored
/// in, as the state of the host: in the order of the input and in double
/// precision.
void readState(compiler::Activation &a, const Program &p, const void *x,
               const void *v, const void *f, bool onDevice,
               std::vector<double> &positions,
               std::vector<double> &velocities,
               std::vector<double> &forces) {
  size_t count = static_cast<size_t>(a.x.sizes[0]);
  auto copy = [&](void *to, const void *from, size_t bytes) {
    if (!onDevice) {
      std::memcpy(to, from, bytes);
      return;
    }
    static auto toHost = findRuntime<void(void *, const void *, uint64_t)>(
        "mdrtDeviceCopyToHost");
    toHost(to, from, bytes);
  };
  if (a.places.size() != count) {
    a.places.resize(count);
    copy(a.places.data(), getStart(a.id, sizeof(int32_t)),
         count * sizeof(int32_t));
  }
  auto read = [&](const void *source, Element element,
                  std::vector<double> &values) {
    size_t width = getWidth(element);
    std::vector<char> raw(3 * count * width);
    copy(raw.data(), source, raw.size());
    values.assign(3 * count, 0.0);
    for (size_t i = 0; i != count; ++i) {
      size_t place = static_cast<size_t>(a.places[i]);
      for (size_t c = 0; c != 3; ++c) {
        double value;
        if (element == Element::F32) {
          float narrow;
          std::memcpy(&narrow, &raw[(3 * i + c) * width], sizeof narrow);
          value = narrow;
        } else {
          std::memcpy(&value, &raw[(3 * i + c) * width], sizeof value);
        }
        values[3 * place + c] = value;
      }
    }
  };
  read(x, p.state, positions);
  read(v, p.state, velocities);
  read(f, p.force, forces);
}
} // namespace

void Simulation::downloadState() const {
  if (hostCurrent || !activation)
    return;
  HostProfile::Scope profiled(hostTimes);
  HostMark mark("download");
  Activation &a = *activation;
  const Program &p = compiled->program;
  readState(a, p, getStart(a.x, getWidth(p.state)),
            getStart(a.v, getWidth(p.state)), getStart(a.f, getWidth(p.force)),
            a.onDevice, system.positions, system.velocities, forces);
  hostCurrent = true;
}

void Simulation::takeSnapshot() {
  Activation &a = *activation;
  const Program &p = compiled->program;
  size_t count = system.getNumParticles();
  size_t stateBytes = 3 * count * getWidth(p.state);
  size_t forceBytes = 3 * count * getWidth(p.force);
  if (!snapshot.positions) {
    snapshot.onDevice = a.onDevice;
    snapshot.stateBytes = stateBytes;
    snapshot.forceBytes = forceBytes;
    if (a.onDevice) {
      static auto keep =
          findRuntime<void *(uint64_t)>("mdrtDeviceAllocateKept");
      snapshot.positions = keep(stateBytes);
      snapshot.velocities = keep(stateBytes);
      snapshot.forces = keep(forceBytes);
    } else {
      snapshot.host.resize(2 * stateBytes + forceBytes);
      snapshot.positions = snapshot.host.data();
      snapshot.velocities = snapshot.host.data() + stateBytes;
      snapshot.forces = snapshot.host.data() + 2 * stateBytes;
    }
  }
  const void *sources[3] = {getStart(a.x, getWidth(p.state)),
                            getStart(a.v, getWidth(p.state)),
                            getStart(a.f, getWidth(p.force))};
  void *targets[3] = {snapshot.positions, snapshot.velocities,
                      snapshot.forces};
  size_t bytes[3] = {stateBytes, stateBytes, forceBytes};
  for (int k = 0; k != 3; ++k) {
    if (a.onDevice) {
      // On the stream of the kernels, before the work of the next part;
      // the host does not wait.
      static auto within = findRuntime<void(void *, const void *, uint64_t)>(
          "mdrtDeviceCopyWithin");
      within(targets[k], sources[k], bytes[k]);
    } else {
      std::memcpy(targets[k], sources[k], bytes[k]);
    }
  }
  snapshot.valid = true;
}

void Simulation::restoreSnapshot() {
  readState(*activation, compiled->program, snapshot.positions,
            snapshot.velocities, snapshot.forces, snapshot.onDevice,
            system.positions, system.velocities, forces);
  hostCurrent = true;
}

void Simulation::freeSnapshot() {
  if (snapshot.onDevice && snapshot.positions) {
    if (auto release = findRuntime<void(void *)>("mdrtDeviceFreeKept"))
      for (void *pointer :
           {snapshot.positions, snapshot.velocities, snapshot.forces})
        release(pointer);
  }
  snapshot = Snapshot();
}

void Simulation::describeProgram(Output &out, const Program &p) const {
  out.state = p.state;
  out.force = p.force;
  out.firstVolume = compiled->volume;
  out.dispersionEnergy = p.dispersionEnergy;
  out.dispersionVirial = p.dispersionVirial;
  out.observableVolumeConstants = p.observableVolumeConstants;
  out.observableFixedConstants = p.observableFixedConstants;
  out.dispersionFixedEnergy = p.dispersionFixedEnergy;
  out.pme = p.pme;
  out.reactionField = p.reactionField;
  out.coulombConstantEnergy = p.coulombConstantEnergy;
  out.coulombConstantVirial = p.coulombConstantVirial;
  out.coulombSelfEnergy = p.coulombSelfEnergy;
  out.ljpme = p.ljpme;
  out.ljpmeSelfEnergy = p.ljpmeSelfEnergy;
}

llvm::Error Simulation::runPart(Engine &engine, Part part) {
  // The entry of a frame evaluator's program is a loop over frames.
  if (engine.control.frames)
    return simulationError("the simulation of a frame evaluator takes no "
                           "steps and no evaluation of its state");
  std::lock_guard<std::mutex> lock(getRunMutex());
  Output &out = *output;
  const Program &p = engine.program;
  describeProgram(out, p);
  int64_t closing = p.segmentPeriod ? p.closingSteps : 0;
  // An interval of the second nest: periods of coupling, or plain steps
  // and the step of energy.
  int64_t interval = p.segmentPeriod
                         ? (part.closePeriods + 1) * (part.closeInner + closing)
                         : part.closeInner + 1;
  out.endStep = step + part.outer * (p.segmentPeriod ? part.inner + closing : 1) +
                part.tail + part.plain + part.close * interval;

  // What a failed part leaves besides the state (D196).
  std::array<double, 6> cellBefore = getCell();
  const auto masterBefore = output->checkpoint.masterCell;
  double systemBoxBefore[3] = {system.box[0], system.box[1], system.box[2]};
  double bathBefore = out.bath;
  std::vector<double> chainBefore = out.chain;
  Output::MinimizationRow rowBefore = out.lastMinimization;

  std::string failure;
  auto fail = [&](const std::string &message) {
    if (failure.empty())
      failure = message;
  };
  out.fail = fail;
  out.system = &system;
  setOutput(&out);
  out.quietStep = refreshing ? step : -1;
  out.tunablesVersion = prepared.tunables.empty() ? -1 : tunablesVersion;
  stopMessage.clear();

  // A part continues the activation that the last one left, with its
  // order of the particles and its neighbor structures; the first part,
  // and the first after the values of the program have changed, begin one
  // from the state of the host (D215). A part that begins
  // an activation and fails leaves the state of the host as it was; a later
  // one, the state at the end of the last part (the snapshot).
  bool begins = !activation;
  if (begins) {
    size_t count = system.getNumParticles();
    if (p.takesForces && hasRun && forces.size() != 3 * count) {
      out.fail = nullptr;
      return simulationError("the segment takes forces, but has none; this "
                             "is a defect of mdir");
    }
    // 2: the forces of the state given anew, after an update of the
    // tunables (D213), or at the start of a stage of other physics
    // (D223).
    int64_t firstCall = hasRun ? (refreshing || startRefresh ? 2 : 0) : 1;
    if (startRefresh)
      out.quietStep = step;
    if (llvm::Error error = startActivation(firstCall)) {
      out.fail = nullptr;
      return error;
    }
  }
  Activation &a = *activation;
  if (out.endStep > step && a.atBoundary) {
    a.next = {step,       part.outer, part.inner,      part.tail,
              part.plain, part.close, part.closeInner, part.closePeriods,
              reports.getProgramFramePeriod()};
    resumeActivation();
  }
  out.fail = nullptr;
  if (failure.empty())
    failure = stopMessage;
  size_t count = system.getNumParticles();
  if (failure.empty() &&
      (a.returned || !a.atBoundary ||
       static_cast<size_t>(a.x.sizes[0]) != count || a.x.strides[0] != 3 ||
       a.x.strides[1] != 1 || a.v.strides[0] != 3 || a.f.strides[0] != 3 ||
       a.id.strides[0] != 1))
    failure = "the program gave no state at the end of the part; this is a "
              "defect of mdir";
  // On the CPU the structures do not test the positions (D107 does on a
  // device): a state that is not numbers ends the part here.
  if (failure.empty() && a.notNumbers > 0.0)
    failure = "the state at its end is not numbers (a time step too long, "
              "a bad contact, or a defect of mdir)";
  // Without a periodic cell, whether the particles have spread too far at
  // the end of the part (D142).
  std::vector<double> x, v, f;
  if (failure.empty() && !engine.control.periodic) {
    readState(a, p, getStart(a.x, getWidth(p.state)),
              getStart(a.v, getWidth(p.state)),
              getStart(a.f, getWidth(p.force)), a.onDevice, x, v, f);
    out.fail = fail;
    checkParticleSpread(out, x, out.endStep);
    out.fail = nullptr;
  }
  if (!failure.empty()) {
    if (!begins)
      restoreSnapshot();
    endActivation(Ended::Failure);
    // The cell with its tilts, as a commit that is undone restores it
    // (D238).
    setCell(cellBefore);
    output->checkpoint.masterCell = masterBefore;
    for (int k = 0; k != 3; ++k)
      system.box[k] = systemBoxBefore[k];
    out.bath = bathBefore;
    // The Nose-Hoover chain, which moved with the couplings of the part.
    out.chain = chainBefore;
    out.checkpoint.thermostatState = chainBefore;
    out.lastMinimization = rowBefore;
    failed = true;
    return simulationError("the simulation failed after step " +
                           llvm::Twine(step) + ": " + failure +
                           "; it keeps the state of step " + llvm::Twine(step));
  }
  takeSnapshot();
  // A barostat scales the tilts of a triclinic cell with its columns
  // (D127) and reports them at each scaling (`mdrtSetTilt`): they become
  // those of the state of the host, which the next activation begins with
  // (D238), a checkpoint and a frame carry, and a borrow lends
  // (D244).
  if (engine.control.barostat && hasTriclinicCell())
    for (int k = 0; k != 3; ++k)
      system.tilt[k] = out.checkpoint.tilt[k];
  startRefresh = false;
  if (!x.empty()) {
    system.positions = std::move(x);
    system.velocities = std::move(v);
    forces = std::move(f);
    hostCurrent = true;
  } else {
    hostCurrent = false;
  }
  step = out.endStep;
  if (engine.control.minimize)
    minimizationSize = out.lastMinimization.stepSize;
  hasRun = true;
  return llvm::Error::success();
}

llvm::Expected<int64_t> Simulation::run(int64_t count,
                                        const std::function<bool()> &poll,
                                        bool energy) {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  if (llvm::Error error = checkLeases("run"))
    return std::move(error);
  if (failed)
    return simulationError("the simulation failed earlier; it keeps the "
                           "state of step " + llvm::Twine(step) +
                           " and runs no further");
  if (prepared.control.minimize)
    return inputError("this simulation minimizes: its program's integrator "
                      "minimizes; call minimize(steps)");
  if (count < 0)
    return inputError("run takes a nonnegative number of steps");
  stopRequested = false;
  if (count == 0)
    return 0;
  // The files of the checkpoint continue in the reporters of the first run
  // only; a reporter added later begins its file (D223).
  keepThrough.reset();
  continuedTrajectory.clear();
  continuedFrames = 0;
  int64_t period = compiled->program.segmentPeriod;
  int64_t closing = compiled->program.closingSteps;
  // The two steps that close a period of the barostat of Trotter type are
  // one: the first gives the strain that the second applies (D92).
  if (period > 0 && closing == 2 && (step + count) % period == period - 1)
    return inputError(
        "the run would end at step " + llvm::Twine(step + count) +
        ", between the two steps that close a period of coupling of the "
        "barostat of Trotter type (every " + llvm::Twine(period) +
        " steps); take one step more or fewer");

  int64_t unit = std::max<int64_t>(1, period);
  // A part of `remaining` steps at most, as D196 cuts a run, whose last
  // step is a step of energy if `energyAtEnd` and it reaches the end.
  auto planPart = [&](int64_t remaining, bool energyAtEnd) {
    Part part;
    part.inner = period > 0 ? period - closing : 0;
    int64_t partSteps = getPartSteps(unit);
    if (period == 0) {
      part.outer = std::min(remaining, partSteps);
    } else {
      int64_t phase = step % period;
      if (phase != 0) {
        // The rest of the period under way: its plain steps, and the steps
        // that close it if the run reaches them.
        int64_t plain = period - closing - phase;
        if (remaining < plain + closing) {
          part.tail = remaining;
        } else {
          part.outer = 1;
          part.inner = plain;
        }
      } else {
        int64_t periods = remaining / period;
        int64_t most = std::max<int64_t>(1, partSteps / period);
        part.outer = std::min(periods, most);
        if (part.outer == periods)
          part.tail = remaining % period;
      }
    }
    int64_t planned = part.outer * (period > 0 ? part.inner + closing : 1) +
                      part.tail;
    // The last step of the run is a step of energy, as `mdir run` takes at
    // a row of its log: a plain one, or one that closes a period.
    if (energyAtEnd && planned == remaining) {
      if (period == 0) {
        --part.outer;
        part.plain = 1;
      } else if (part.tail > 0) {
        --part.tail;
        part.plain = 1;
      } else {
        --part.outer;
        part.close = 1;
        part.closeInner = part.inner;
      }
    }
    return part;
  };
  // The interval of the reports inside a part (D207): the
  // greatest common divisor of their periods, if it holds whole periods of
  // coupling; otherwise each report ends a part.
  int64_t interval = 0;
  for (int64_t p : {reports.energyPeriod, reports.getProgramFramePeriod(),
                    reports.observablesPeriod})
    if (p > 0)
      interval = interval ? std::gcd(interval, p) : p;
  if (interval % unit != 0)
    interval = 0;
  int64_t end = step + count;
  int64_t taken = 0;
  while (taken < count) {
    if (taken > 0 && (stopRequested || (poll && poll())))
      break;
    int64_t remaining = count - taken;
    Part part;
    if (interval > 0 && step % interval == 0 && remaining >= interval) {
      // Intervals of the reports, each ending with a step of energy, inside
      // one call.
      int64_t most = std::max<int64_t>(1, getPartSteps(interval) / interval);
      part.close = std::min(remaining / interval, most);
      if (period > 0) {
        part.closePeriods = interval / period - 1;
        part.closeInner = period - closing;
      } else {
        part.closeInner = interval - 1;
      }
    } else {
      // Up to the next report, which a step of energy takes, or the end.
      int64_t next = getNextReport(step);
      if (next > 0 && next < end)
        part = planPart(next - step, true);
      else
        part = planPart(remaining, energy || next == end);
    }
    auto engine = getEngine();
    if (!engine)
      return engine.takeError();
    auto began = std::chrono::steady_clock::now();
    int64_t before = step;
    if (llvm::Error error = runPart(**engine, part))
      return std::move(error);
    int64_t steps = step - before;
    taken += steps;
    double seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - began)
                         .count();
    if (steps >= 8 && seconds > 0.0)
      secondsPerStep = seconds / steps;
  }
  return taken;
}

// The steps of a part: about `partSeconds` long, in whole multiples of
// `unit` (periods of coupling), from the time that steps took; 100 steps
// until that is known.
int64_t Simulation::getPartSteps(int64_t unit) const {
  double steps = secondsPerStep > 0.0 ? partSeconds / secondsPerStep : 100.0;
  if (!(steps < 1e15))
    steps = 1e15;
  int64_t whole = static_cast<int64_t>(steps) / unit * unit;
  return std::max(unit, whole);
}

llvm::Expected<int64_t> Simulation::minimize(std::optional<int64_t> count,
                                             const std::function<bool()> &poll,
                                             std::optional<double> tolerance) {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  if (llvm::Error error = checkLeases("minimize"))
    return std::move(error);
  if (failed)
    return simulationError("the simulation failed earlier; it keeps the "
                           "state of step " + llvm::Twine(step) +
                           " and runs no further");
  if (!prepared.control.minimize)
    return inputError("this simulation runs dynamics: minimize() takes a "
                      "program whose integrator minimizes");
  int64_t total = count ? *count : minimizationSteps;
  if (total < 0)
    return inputError("minimize takes a nonnegative number of steps");
  int64_t period = minimizationCheckPeriod;
  if (tolerance && !(std::isfinite(*tolerance) && *tolerance > 0.0))
    return inputError("minimize takes a positive, finite tolerance");
  if (tolerance && period <= 0)
    return inputError("a tolerance is checked every energy period of the "
                      "program, whose Schedule.energy_period is 0");
  stopRequested = false;
  // With a tolerance (D219), the row at the
  // end of each part is compared with it, as the host of `mdir run` compares
  // each row of its log, and the parts end at the steps of those rows.
  // An activation begins with a row at its first step, which a part of no
  // step writes.
  const Output::MinimizationRow &row = output->lastMinimization;
  auto below = [&]() {
    return row.step == step && row.maxForce < *tolerance;
  };
  if (tolerance) {
    minimizationConverged = false;
    minimizationCheckedStep = step;
    if (!activation || row.step != step) {
      auto engine = getEngine();
      if (!engine)
        return engine.takeError();
      if (llvm::Error error = runPart(**engine, Part()))
        return std::move(error);
    }
    if (below()) {
      minimizationConverged = true;
      return 0;
    }
  } else {
    minimizationConverged.reset();
  }
  // A step shrunk below the floor ends the minimization at the row of the
  // end of a part (D274), as at a row of `mdir run`;
  // without a tolerance the parts end at other steps than its rows.
  auto stalled = [&]() {
    return row.step == step && driver::isMinimizationStalled(*output,
                                                             row.stepSize);
  };
  if (hasRun && stalled()) {
    minimizationStalledStep = step;
    return 0;
  }
  // Parts as those of run: the program of the parts after the first takes
  // the positions and the length of the step that the last left.
  int64_t taken = 0;
  while (taken < total) {
    if (taken > 0 && (stopRequested || (poll && poll())))
      break;
    Part part;
    part.outer = std::min(total - taken, getPartSteps(1));
    if (tolerance)
      part.outer = std::min(part.outer, (step / period + 1) * period - step);
    auto engine = getEngine();
    if (!engine)
      return engine.takeError();
    auto began = std::chrono::steady_clock::now();
    int64_t before = step;
    if (llvm::Error error = runPart(**engine, part))
      return std::move(error);
    int64_t steps = step - before;
    taken += steps;
    double seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - began)
                         .count();
    if (steps >= 8 && seconds > 0.0)
      secondsPerStep = seconds / steps;
    if (tolerance) {
      minimizationCheckedStep = step;
      if (below()) {
        minimizationConverged = true;
        break;
      }
    }
    if (stalled()) {
      minimizationStalledStep = step;
      break;
    }
  }
  return taken;
}

int64_t Simulation::getNextReport(int64_t from) const {
  int64_t next = -1;
  for (int64_t p : {reports.energyPeriod, reports.getProgramFramePeriod(),
                    reports.observablesPeriod})
    if (p > 0) {
      int64_t due = (from / p + 1) * p;
      next = next < 0 ? due : std::min(next, due);
    }
  return next;
}

std::vector<std::string> Simulation::getObservableNames() const {
  std::vector<std::string> names;
  for (const auto &[name, unit] : prepared.control.getObservableColumns())
    names.push_back(name);
  return names;
}

llvm::Error Simulation::setReports(const Reports &given) {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  if (prepared.control.minimize &&
      (given.energyPeriod || given.framePeriod || given.observablesPeriod))
    return inputError("a minimization takes no reporters");
  if (given.energyPeriod < 0 || given.framePeriod < 0 ||
      given.observablesPeriod < 0)
    return inputError("a reporter's period must be positive");
  if ((given.energyPeriod > 0) == given.energyPath.empty() ||
      (given.framePeriod > 0) == given.trajectoryPath.empty() ||
      (given.observablesPeriod > 0) == given.observablesPath.empty())
    return inputError("a reporter needs both a file and a period");
  if (given.framePeriod > 0 &&
      given.trajectoryFormat == driver::TrajectoryFormat::H5MD &&
      !hasCheckpointSupport())
    return unsupported("this build of MDIR has no HDF5, which a trajectory "
                       "in H5MD needs");
  if (given.observablesPeriod > 0 && prepared.control.observables.empty())
    return inputError("ObservablesReporter: no term of the program gives "
                      "'observe', so there is no column to write");
  // The steps of energy of the reports must not fall between the two steps
  // that close a period of the barostat of Trotter type (D92).
  int64_t period = compiled->program.segmentPeriod;
  if (period > 0 && compiled->program.closingSteps == 2)
    for (int64_t p : {given.energyPeriod, given.framePeriod,
                      given.observablesPeriod})
      if (p > 0 && p % period != 0)
        return inputError("with the barostat of Trotter type a reporter's "
                          "period must be a multiple of the coupling period, " +
                          llvm::Twine(period));
  std::lock_guard<std::mutex> lock(getRunMutex());
  Output &out = *output;
  // The files of a run that a checkpoint continues: the energy file keeps
  // its rows up to the checkpoint and the trajectory that it counts the
  // frames of is cut to them, and both are appended to, as `mdir run
  // --continue` continues them (D129, D130, D149).
  std::string energyFile = getReportPath(given.energyPath);
  std::string trajectoryFile = getReportPath(given.trajectoryPath);
  std::string observablesFile = getReportPath(given.observablesPath);
  bool appendsEnergies = false, appendsFrames = false;
  bool appendsObservables = false;
  if (keepThrough && given.energyPath != reports.energyPath &&
      !given.energyPath.empty())
    appendsEnergies = llvm::sys::fs::exists(energyFile);
  if (keepThrough && given.observablesPath != reports.observablesPath &&
      !given.observablesPath.empty())
    appendsObservables = llvm::sys::fs::exists(observablesFile);
  if (keepThrough && given.trajectoryPath != reports.trajectoryPath &&
      !given.trajectoryPath.empty() && !continuedTrajectory.empty()) {
    StringRef name = llvm::sys::path::filename(trajectoryFile);
    if (name != continuedTrajectory)
      return inputError("the checkpoint counts the frames of '" +
                        continuedTrajectory + "', which is not the "
                        "trajectory of the reporter, '" + name + "'; "
                        "continue with append=False to write the frames "
                        "that follow to a part of their own");
    if (llvm::sys::fs::exists(trajectoryFile))
      appendsFrames = true;
    else if (continuedFrames > 0)
      return inputError("'" + trajectoryFile + "' is missing, and the "
                        "checkpoint counts " + llvm::Twine(continuedFrames) +
                        " frames in it; continue with append=False to write "
                        "the frames that follow to a part of their own");
  }
  std::vector<std::string> opened;
  if (given.energyPath != reports.energyPath && !given.energyPath.empty() &&
      !appendsEnergies)
    opened.push_back(energyFile);
  if (given.observablesPath != reports.observablesPath &&
      !given.observablesPath.empty() && !appendsObservables)
    opened.push_back(observablesFile);
  if (given.trajectoryPath != reports.trajectoryPath &&
      !given.trajectoryPath.empty() && !appendsFrames)
    opened.push_back(trajectoryFile);
  // None is moved unless all can be, as `mdir run` backs up (D149).
  for (const std::string &file : opened)
    if (llvm::Error error = checkBackup(file))
      return inputError(llvm::toString(std::move(error)));
  for (const std::string &file : opened) {
    auto backup = backUpOutput(file);
    if (!backup)
      return inputError(llvm::toString(backup.takeError()));
  }
  if (given.energyPath != reports.energyPath) {
    out.energies.close();
    if (!given.energyPath.empty())
      if (llvm::Error error = out.energies.open(
              energyFile, getEnergyColumns(out),
              appendsEnergies ? keepThrough : std::nullopt))
        return inputError(llvm::toString(std::move(error)));
  }
  out.energyPeriod = given.energyPeriod;
  // The file of `[output] observables`, with the header of `mdir run`
  // (D189, D232).
  if (given.observablesPath != reports.observablesPath) {
    out.observables.close();
    if (!given.observablesPath.empty()) {
      std::vector<ColumnFile::Column> columns = {{"step", "-", true},
                                                 {"time", "ps"}};
      for (const auto &[name, unit] : prepared.control.getObservableColumns())
        columns.push_back({name, unit});
      if (out.tunablesVersion >= 0)
        columns.push_back({"tunables_version", "-", true});
      if (llvm::Error error = out.observables.open(
              observablesFile, columns,
              appendsObservables ? keepThrough : std::nullopt))
        return inputError(llvm::toString(std::move(error)));
    }
  }
  out.observablesPeriod = given.observablesPeriod;
  // The forces that the units carry move the force of a site to its frame
  // by the constant weights of D403, not by the Jacobian of its placement
  // that #795's ruling 6 asks of written frames (#916): refused where a
  // taken kind has a site (the maintainer's ruling on #915).
  if (given.frameForces && !given.trajectoryPath.empty()) {
    const driver::RigidUnitsRoute &route = prepared.control.rigidUnitsRoute;
    if (route.units)
      for (const driver::RigidUnitsRoute::Kind &kind : route.kinds)
        if (kind.taken && kind.sites)
          return inputError(
              "'rigid_units = \"ON\"' cannot apply: frames that write their "
              "forces, where a taken kind has a site: kind " +
              std::to_string(kind.number) +
              " has one, and the written forces would not take the general "
              "transpose of its placement (#916)");
  }
  if (given.trajectoryPath != reports.trajectoryPath ||
      given.trajectoryFormat != reports.trajectoryFormat ||
      given.frameSingle != reports.frameSingle ||
      given.frameVariableStrings != reports.frameVariableStrings ||
      given.frameVelocities != reports.frameVelocities ||
      given.frameForces != reports.frameForces ||
      given.framePeriod != reports.framePeriod) {
    if (out.trajectory)
      out.trajectory->close();
    out.trajectory.reset();
    out.hasTrajectory = false;
    if (!given.trajectoryPath.empty()) {
      double cell[3], tilts[3];
      for (int k = 0; k != 3; ++k) {
        cell[k] = out.box[k] / units::length;
        tilts[k] = system.tilt[k] / units::length;
      }
      std::unique_ptr<driver::TrajectoryWriter> writer;
      if (given.trajectoryFormat == driver::TrajectoryFormat::H5MD) {
        // The frames of the state without loss (D239). Every
        // report of a simulation is a step of energy (D207), so every
        // frame has its potential energy.
        driver::H5MDOptions options;
        options.single = given.frameSingle;
        options.variableStrings = given.frameVariableStrings;
        options.velocities = given.frameVelocities;
        options.forces = given.frameForces;
        options.energy = true;
        options.tunables = !prepared.tunables.empty();
        options.triclinic = system.tilt[0] != 0.0 || system.tilt[1] != 0.0 ||
                            system.tilt[2] != 0.0;
        // Leapfrog's velocities are half a step behind once it has run,
        // and no frame is written before.
        options.velocityOffset =
            prepared.control.integrator == Integrator::Leapfrog ? -0.5 : 0.0;
        options.masses = system.masses;
        options.species.assign(system.types.begin(), system.types.end());
        options.creatorVersion = given.creatorVersion;
        options.frontEnd = "python";
        options.precision =
            prepared.control.precision == Precision::Single
                ? "single"
                : prepared.control.precision == Precision::Mixed ? "mixed"
                                                                 : "double";
        writer = std::make_unique<driver::H5MDWriter>(std::move(options));
        writer->setExactEdges(out.box);
        writer->setExactTilt(system.tilt);
      } else {
        writer = createTrajectoryWriter(given.trajectoryFormat);
      }
      writer->setPeriodic(prepared.control.periodic);
      int64_t firstFrame = (step / given.framePeriod + 1) * given.framePeriod;
      if (appendsFrames) {
        auto removed = writer->append(trajectoryFile, system.getNumParticles(),
                                      continuedFrames, given.framePeriod,
                                      prepared.control.timestep, cell);
        if (!removed)
          return inputError(llvm::toString(removed.takeError()));
        if (auto last = writer->getLastStep(); last && *last > step)
          return inputError("'" + trajectoryFile + "' holds a frame of step " +
                            llvm::Twine(*last) + " among the " +
                            llvm::Twine(continuedFrames) + " that the "
                            "checkpoint counts, past its step, " +
                            llvm::Twine(step) + ": it is not the trajectory "
                            "of this run");
      } else if (llvm::Error error = writer->open(
                     trajectoryFile, system.getNumParticles(), firstFrame,
                     given.framePeriod, prepared.control.timestep, cell)) {
        return inputError(llvm::toString(std::move(error)));
      }
      writer->setTilt(tilts);
      out.trajectory = std::move(writer);
      out.hasTrajectory = true;
    }
  }
  reports = given;
  return llvm::Error::success();
}

llvm::Error Simulation::writeStateFrame() {
  if (!reports.framesFromState() || !output->trajectory ||
      !output->trajectory->isExact())
    return simulationError("the simulation writes no frames of its state");
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  std::lock_guard<std::mutex> lock(getRunMutex());
  // Nothing is queued for the thread of the frames here: the frames of a
  // trajectory written from the state are not staged
  // (Reports::getProgramFramePeriod), and the changes of its cell that a
  // barostat queues within a part are done at its end (mdrtPartBoundary).
  downloadState();
  size_t count = system.getNumParticles();
  auto &writer = static_cast<driver::H5MDWriter &>(*output->trajectory);
  if (reports.frameForces && forces.size() != 3 * count)
    return simulationError("the state has no forces for its frame; this is "
                           "a defect of mdir");
  writer.setExactEdges(output->box);
  writer.setExactTilt(system.tilt);
  driver::H5MDExtras extras;
  if (output->lastEnergies.step == step)
    extras.potential = output->lastEnergies.potential;
  extras.tunablesVersion = tunablesVersion;
  if (!writer.writeState(system.positions.data(), system.velocities.data(),
                         forces.empty() ? nullptr : forces.data(), step,
                         getTime(), extras))
    return simulationError(writer.getFailure());
  return llvm::Error::success();
}

void Simulation::closeReports() {
  std::lock_guard<std::mutex> lock(getRunMutex());
  // Gives back the slots of the frames, as at the end of the simulation.
  driver::finishFrames(*output);
  output->energies.close();
  output->observables.close();
  output->observablesPeriod = 0;
  if (output->trajectory)
    output->trajectory->close();
  output->trajectory.reset();
  output->hasTrajectory = false;
  output->energyPeriod = 0;
  reports = Reports();
}

llvm::Error Simulation::checkLeases(const char *operation) {
  int64_t live = leases;
  if (borrowed) {
    if (live > 0)
      return simulationError(
          llvm::Twine(operation) +
          " is refused while a writable borrow of this simulation is live (" +
          llvm::Twine(live) + (live == 1 ? " lease" : " leases") +
          "): commit or abandon it (Borrow.commit(), Borrow.abandon()) and "
          "delete the tensors taken from it first");
    // Abandoned, and its last tensor is gone.
    undoBorrow();
    return llvm::Error::success();
  }
  if (live <= 0)
    return llvm::Error::success();
  return simulationError(llvm::Twine(operation) + " is refused while " +
                         llvm::Twine(live) +
                         (live == 1 ? " lease of a view" : " leases of views") +
                         " of this simulation " + (live == 1 ? "is" : "are") +
                         " alive: release the view (View.release()) and "
                         "delete the tensors taken from it first");
}

void Simulation::undoBorrow() {
  std::lock_guard<std::mutex> lock(getRunMutex());
  unsigned written = borrowWritten.exchange(0);
  if (activation && written && snapshot.valid) {
    // What the consumer wrote, on any stream, comes first.
    waitForConsumers();
    Activation &a = *activation;
    size_t width = getWidth(compiled->program.state);
    auto restore = [&](const StridedMemRefType<char, 2> &buffer,
                       const void *from) {
      void *to = const_cast<char *>(getStart(buffer, width));
      if (a.onDevice) {
        static auto within = findRuntime<void(void *, const void *, uint64_t)>(
            "mdrtDeviceCopyWithin");
        within(to, from, snapshot.stateBytes);
      } else {
        std::memcpy(to, from, snapshot.stateBytes);
      }
    };
    if (written & WrittenPositions)
      restore(a.x, snapshot.positions);
    if (written & WrittenVelocities)
      restore(a.v, snapshot.velocities);
    ++generation;
  }
  borrowed = false;
}

void Simulation::waitForConsumers() {
  // Work of a consumer on any stream of the context may still read the
  // buffers that it was given (D220).
  if (!exported.exchange(false))
    return;
  if (auto wait = findRuntime<void()>("mdrtDeviceWaitAll"))
    wait();
}

llvm::Error Simulation::describeNoActivation() const {
  const char *host = "its state is on the host only, which state() copies";
  if (activation)
    return simulationError("the program of the simulation is inside a part; "
                           "this is a defect of mdir");
  // A failure is final (the simulation runs no further), whatever was undone
  // after it.
  if (failed || ended == Ended::Failure)
    return simulationError(llvm::Twine("the simulation failed; ") + host);
  // What brings the state back where the program keeps it: a part, or an
  // evaluation where the simulation takes one (`evaluate`, `evaluatePart`).
  const Control &control = prepared.control;
  bool first = ended == Ended::NotRun || ended == Ended::Continued;
  std::string remedy;
  if (control.minimize)
    remedy = first ? "call minimize(steps) first"
                   : "minimize(steps) brings it back";
  else if (hasRun && control.integrator == Integrator::Leapfrog &&
           !compiled->program.tunable)
    remedy = first ? "run it first (leapfrog takes no evaluation without a "
                     "step here: run(0, energy=True) is refused)"
                   : "a run brings it back (leapfrog takes no evaluation "
                     "without a step after its first run: run(0, "
                     "energy=True) is refused)";
  else
    remedy = first ? "run it, or evaluate it with run(0, energy=True), first"
                   : "a run, or an evaluation with run(0, energy=True), "
                     "brings it back";
  const char *lost = "the simulation has no state where its program keeps it";
  switch (ended) {
  case Ended::NotRun:
    return simulationError(llvm::Twine(lost) + " before its first run; " +
                           remedy);
  case Ended::Continued:
    return simulationError(llvm::Twine(lost) + " before its first run from "
                           "the checkpoint that it continues; " + host +
                           "; " + remedy);
  case Ended::Checkpoint:
    return simulationError(llvm::Twine(lost) + " after a checkpoint, which "
                           "ended the activation of the program "
                           "(save_checkpoint or a CheckpointReporter at step " +
                           llvm::Twine(step) + "); " + host + "; " + remedy);
  case Ended::UndoneCommit:
    return simulationError(llvm::Twine(lost) + " after a commit of a borrow "
                           "that failed and was undone; " + host + "; " +
                           remedy);
  case Ended::UndoneUpdate:
    return simulationError(llvm::Twine(lost) + " after an update of the "
                           "tunables that failed and was undone; " + host +
                           "; " + remedy);
  case Ended::UndoneFrame:
    return simulationError(llvm::Twine(lost) + " after an evaluation of a "
                           "frame that failed; " + host + "; " + remedy);
  case Ended::Update:
    return simulationError(llvm::Twine(lost) + " after an update of the "
                           "tunables, at which a simulation that minimizes "
                           "evaluates nothing; " + host + "; " + remedy);
  case Ended::NotBegun:
  case Ended::Failure:
    break;
  }
  return simulationError(llvm::Twine(lost) + " after a run or an evaluation "
                         "that could not begin; " + host + "; " + remedy);
}

llvm::Expected<compiler::SimulationView> Simulation::takeView() {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  if (borrowed)
    if (llvm::Error error = checkLeases("a view"))
      return std::move(error);
  if (compiled->control.frames)
    return unsupported("the simulation of a frame evaluator lends no state: "
                       "its program holds a frame, not a state");
  if (!activation || !activation->atBoundary)
    return describeNoActivation();
  compiler::SimulationView view = describeView();
  ++leases;
  return view;
}

compiler::SimulationView Simulation::describeView() const {
  Activation &a = *activation;
  const Program &p = compiled->program;
  compiler::SimulationView view;
  view.stateWidth = getWidth(p.state);
  view.forceWidth = getWidth(p.force);
  view.positions = getStart(a.x, view.stateWidth);
  view.velocities = getStart(a.v, view.stateWidth);
  view.forces = getStart(a.f, view.forceWidth);
  view.ids = reinterpret_cast<const int32_t *>(getStart(a.id, sizeof(int32_t)));
  view.count = static_cast<size_t>(a.x.sizes[0]);
  view.onDevice = a.onDevice;
  if (a.onDevice) {
    std::lock_guard<std::mutex> lock(getRunMutex());
    static auto ordinal = findRuntime<int32_t()>("mdrtDeviceOrdinal");
    view.device = ordinal ? ordinal() : 0;
  }
  view.step = step;
  view.time = getTime();
  view.velocityOffset =
      hasRun && prepared.control.integrator == Integrator::Leapfrog ? -0.5
                                                                    : 0.0;
  view.generation = generation;
  return view;
}

uint64_t compiler::trimDeviceMemory() {
  // Looked up at each call: the library is loaded with the first program
  // of a device.
  auto trim = findRuntime<uint64_t()>("mdrtDeviceTrim");
  if (!trim)
    return 0;
  // Between the parts of the simulations, which use the device under this
  // lock.
  std::lock_guard<std::mutex> lock(getRunMutex());
  return trim();
}

void Simulation::handOff(uint64_t consumer) {
  if (pausePoint)
    pausePoint("hand-off");
  if (!activation || !activation->onDevice)
    return;
  exported = true;
  std::lock_guard<std::mutex> lock(getRunMutex());
  static auto handoff = findRuntime<void(uint64_t)>("mdrtDeviceHandOff");
  if (handoff)
    handoff(consumer);
}

llvm::Expected<compiler::SimulationView> Simulation::takeBorrow() {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  if (llvm::Error error = checkLeases("a writable borrow"))
    return std::move(error);
  if (prepared.control.minimize)
    return unsupported("a simulation that minimizes takes no writable "
                       "borrow");
  if (compiled->control.frames)
    return unsupported("the simulation of a frame evaluator lends no state: "
                       "its program holds a frame, not a state");
  if (!activation || !activation->atBoundary)
    return describeNoActivation();
  compiler::SimulationView view = describeView();
  borrowWritten = 0;
  borrowed = true;
  ++leases;
  return view;
}

std::array<double, 6> Simulation::getCell() const {
  return {output->box[0], output->box[1], output->box[2],
          system.tilt[0], system.tilt[1], system.tilt[2]};
}

bool Simulation::hasTriclinicCell() const {
  // What the builder asks (`isTriclinic`): it decides the arguments of the
  // entry and the kernels, so it is fixed when the program is compiled.
  return prepared.control.periodic &&
         (compiledSystem.tilt[0] != 0.0 || compiledSystem.tilt[1] != 0.0 ||
          compiledSystem.tilt[2] != 0.0);
}

static std::array<double, 6> effectiveCell(const Control &control,
                                           std::array<double, 6> cell) {
  for (double &component : cell)
    component = periodicComponent(control, component);
  return cell;
}

void Simulation::setCell(const std::array<double, 6> &given) {
  if (!output->checkpoint.masterCell.empty())
    output->checkpoint.masterCell.assign(given.begin(), given.end());
  auto cell = effectiveCell(prepared.control, given);
  for (int k = 0; k != 3; ++k) {
    system.box[k] = output->box[k] = output->checkpoint.box[k] = cell[k];
    system.tilt[k] = output->checkpoint.tilt[k] = cell[3 + k];
  }
  output->volume = output->box[0] * output->box[1] * output->box[2];
  // The frames of a reporter that is open take the cell from the program
  // only when a barostat changes it.
  if (output->trajectory) {
    double edges[3], tilts[3];
    for (int k = 0; k != 3; ++k) {
      edges[k] = cell[k] / units::length;
      tilts[k] = cell[3 + k] / units::length;
    }
    output->trajectory->setBox(edges);
    output->trajectory->setTilt(tilts);
    output->trajectory->setExactEdges(system.box);
    output->trajectory->setExactTilt(system.tilt);
  }
}

llvm::Error
Simulation::checkCommittedCell(const std::array<double, 6> &given) const {
  auto cell = effectiveCell(prepared.control, given);
  static const char *const names[6] = {"a_x", "b_y", "c_z",
                                       "b_x", "c_x", "c_y"};
  const Control &control = compiled->control;
  bool triclinic = hasTriclinicCell();
  for (int k = 3; k != 6; ++k)
    if (!std::isfinite(cell[k]))
      return inputError("the tilt " + llvm::Twine(names[k]) +
                        " written for the cell is not finite; nothing is "
                        "committed");
  bool tilted = cell[3] != 0.0 || cell[4] != 0.0 || cell[5] != 0.0;
  // Whether a cell has tilts decides the arguments of the entry and the
  // kernels of the program (D123): the change is structural.
  if (tilted && !triclinic)
    return inputError("the tilts written for the cell are not zero, and "
                      "the program of the simulation was compiled for an "
                      "orthorhombic cell: a cell with tilts changes the "
                      "program, not only its values; compile it from a "
                      "state with that cell; nothing is committed");
  if (!tilted && triclinic)
    return inputError("the tilts written for the cell are all zero, which "
                      "would make the triclinic cell of the program "
                      "orthorhombic and changes the program, not only its "
                      "values: compile it from a state with that cell; "
                      "nothing is committed");
  // A pair is taken once, in the minimum image, which holds every image
  // within the cutoff only while the diagonal is at least twice the
  // cutoff (I2 of docs/triclinic.md), as the builder asks.
  double least = 2.0 * control.cutoffDistance * units::length;
  for (int k = 0; k != 3; ++k)
    if (!std::isfinite(cell[k]) || cell[k] < least)
      return inputError(
          (triclinic ? "the entry " + llvm::Twine(names[k])
                     : "the edge " + llvm::Twine(k)) +
          " written for the cell, " + std::to_string(cell[k]) +
          " nm, is not finite or is less than twice the cutoff, " +
          std::to_string(least) + " nm; nothing is committed");
  // The reduced form (I1), which the minimum image in one pass and the
  // neighbor structures assume; the tolerance is that of `reduceCell`.
  // What was written is not adjusted: a cell that is not reduced is
  // refused, as that of an InitialState is. An orthorhombic cell has no
  // tilts.
  const double tolerance = 1e-6;
  const int bounds[3] = {0, 0, 1};
  for (int k = 0; triclinic && k != 3; ++k)
    if (std::fabs(cell[3 + k]) >
        0.5 * cell[bounds[k]] * (1.0 + tolerance))
      return inputError(
          "the cell written is not reduced: the tilt " +
          llvm::Twine(names[3 + k]) + ", " + std::to_string(cell[3 + k]) +
          " nm, exceeds half of " + names[bounds[k]] + ", " +
          std::to_string(0.5 * cell[bounds[k]]) +
          " nm; write the reduced cell of the lattice (|b_x| <= a_x/2, "
          "|c_x| <= a_x/2, |c_y| <= b_y/2); nothing is committed");
  // The neighbor matrix holds every pair with an image within its reach,
  // whatever the cell (docs/triclinic.md, Section 2), so I2 is all that
  // a commit asks of it; the groups hold every image within their reach
  // while it is less than the least edge of the cell, the least of a_x,
  // b_y, c_z of a triclinic one, as the builder asks (D242). The check
  // is of either kind of cell: an orthorhombic one returned before it
  // until a Python simulation could have the groups (D245).
  double reach = control.pairlistDistance * units::length;
  double most = 0.999 * std::min({cell[0], cell[1], cell[2]});
  if (control.neighborStructure == driver::NeighborStructure::Groups &&
      reach > most)
    return inputError("the pairlist distance of the program, " +
                      std::to_string(reach) + " nm, exceeds 0.999 of the "
                      "least " +
                      (triclinic ? "of a_x, b_y, c_z" : "edge") +
                      " of the cell written, " + std::to_string(most) +
                      " nm, the most that the groups take; nothing is "
                      "committed");
  return llvm::Error::success();
}

llvm::Expected<std::vector<std::string>> Simulation::commitBorrow(
    const std::optional<std::array<double, 6>> &cell,
    const std::vector<std::pair<std::string, std::vector<double>>> &changes) {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  if (!borrowed)
    return simulationError("this simulation has no writable borrow to "
                           "commit");
  // An exported tensor cannot be revoked, and what it wrote after the
  // commit would not be tracked.
  int64_t live = leases;
  if (live != 1)
    return simulationError(
        "a commit is refused while " + llvm::Twine(live - 1) +
        (live == 2 ? " tensor" : " tensors") + " taken from the borrow " +
        (live == 2 ? "is" : "are") + " alive: delete " +
        (live == 2 ? "it" : "them") + " first");
  if (!activation || !activation->atBoundary || !snapshot.valid)
    return simulationError("the borrow has no buffers; this is a defect of "
                           "mdir");
  unsigned written = borrowWritten;
  bool changesCell = false;
  const std::array<double, 6> cellBefore = getCell();
  const auto masterBefore = output->checkpoint.masterCell;
  if (cell)
    changesCell = std::memcmp(cell->data(), cellBefore.data(),
                              sizeof cellBefore) != 0;
  if (!written && !changesCell && changes.empty()) {
    borrowed = false;
    return std::vector<std::string>();
  }
  Activation &a = *activation;
  // What the consumer wrote, where the program keeps it, and the state of
  // before the borrow, which a commit that fails returns to.
  std::vector<double> x, v, f, x0, v0, f0;
  {
    std::lock_guard<std::mutex> lock(getRunMutex());
    const Program &p = compiled->program;
    // The writes of the consumer, on any stream of the device, come first.
    waitForConsumers();
    if (written)
      readState(a, p, getStart(a.x, getWidth(p.state)),
                getStart(a.v, getWidth(p.state)),
                getStart(a.f, getWidth(p.force)), a.onDevice, x, v, f);
    readState(a, p, snapshot.positions, snapshot.velocities, snapshot.forces,
              snapshot.onDevice, x0, v0, f0);
  }
  // Everything is checked before anything changes.
  auto finite = [&](const std::vector<double> &values,
                    const char *name) -> llvm::Error {
    for (size_t i = 0; i != values.size(); ++i)
      if (!std::isfinite(values[i]))
        return inputError("the " + llvm::Twine(name) +
                          " written for particle " + llvm::Twine(i / 3) +
                          " of the input are not finite; nothing is "
                          "committed");
    return llvm::Error::success();
  };
  if (written & WrittenPositions)
    if (llvm::Error error = finite(x, "positions"))
      return std::move(error);
  if (written & WrittenVelocities)
    if (llvm::Error error = finite(v, "velocities"))
      return std::move(error);
  if (changesCell)
    if (llvm::Error error = checkCommittedCell(*cell))
      return std::move(error);
  std::optional<Program> program;
  std::vector<std::vector<double>> values = tunableValues;
  if (!changes.empty()) {
    const model::TunableSet &set = prepared.tunables;
    for (const auto &[name, given] : changes) {
      int k = set.find(name);
      if (k < 0)
        return inputError("this simulation has no tunable named '" + name +
                          "'");
      values[k] = given;
    }
    auto built = rebuildTunables(values);
    if (!built)
      return built.takeError();
    program.emplace(std::move(*built));
  }

  // The commit: the state of the host is the committed one, and the
  // program takes it, with the new values, in an activation of its own
  // (D215), whose order, neighbor structures, and forces are those of that
  // state.
  double systemBoxBefore[3] = {system.box[0], system.box[1], system.box[2]};
  system.positions = written & WrittenPositions ? std::move(x) : x0;
  system.velocities = written & WrittenVelocities ? std::move(v) : v0;
  forces = f0;
  hostCurrent = true;
  {
    std::lock_guard<std::mutex> lock(getRunMutex());
    endActivation(Ended::NotBegun);
  }
  if (changesCell)
    setCell(*cell);
  std::vector<std::vector<double>> valuesBefore;
  if (program) {
    std::swap(compiled->program, *program);
    valuesBefore = std::move(tunableValues);
    tunableValues = std::move(values);
  }
  borrowWritten = 0;
  borrowed = false;
  if (llvm::Error error = evaluatePart(/*committed=*/true)) {
    if (program) {
      std::swap(compiled->program, *program);
      tunableValues = std::move(valuesBefore);
    }
    if (changesCell) {
      setCell(cellBefore);
      output->checkpoint.masterCell = masterBefore;
      for (int k = 0; k != 3; ++k)
        system.box[k] = systemBoxBefore[k];
    }
    system.positions = std::move(x0);
    system.velocities = std::move(v0);
    forces = std::move(f0);
    hostCurrent = true;
    failed = false;
    ended = Ended::UndoneCommit;
    output->lastEnergies.step = -1;
    return simulationError("the committed state: " +
                           llvm::toString(std::move(error)) +
                           "; the commit is undone, and the borrow has ended");
  }
  std::vector<std::string> fields;
  if (written & WrittenPositions) {
    ++stateVersions.positions;
    fields.push_back("positions");
  }
  if (written & WrittenVelocities) {
    ++stateVersions.velocities;
    fields.push_back("velocities");
  }
  if (changesCell) {
    ++stateVersions.cell;
    fields.push_back("cell");
  }
  if (program) {
    ++tunablesVersion;
    tunablesHistory.push_back({step, tunablesVersion});
    output->tunablesVersion = tunablesVersion;
    publishTunables();
    fields.push_back("tunables");
  }
  commits.push_back({step, fields});
  return fields;
}

double Simulation::getTime() const {
  // A minimization has no time.
  if (prepared.control.minimize)
    return 0.0;
  // From the time of a checkpoint that the simulation continues
  // (D223).
  return output->getTime(step);
}

llvm::Expected<SimulationState> Simulation::getState() const {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  // Under a writable borrow the buffers hold values that are not a state.
  if (borrowed)
    if (llvm::Error error =
            const_cast<Simulation *>(this)->checkLeases("state()")) {
      busy = false;
      return std::move(error);
    }
  SimulationState state;
  {
    // The copy of the state, from where the program keeps it.
    std::lock_guard<std::mutex> lock(getRunMutex());
    downloadState();
  }
  state.step = step;
  state.time = getTime();
  state.positions = system.positions;
  state.velocities = system.velocities;
  state.forces = forces;
  state.velocityOffset =
      hasRun && prepared.control.integrator == Integrator::Leapfrog ? -0.5
                                                                    : 0.0;
  for (int k = 0; k != 3; ++k) {
    state.box[k] = output->box[k];
    state.tilt[k] = system.tilt[k];
  }
  const auto &least = output->lastMinimization;
  if (prepared.control.minimize && hasRun && least.step == step)
    state.minimization =
        SimulationMinimization{least.energy, least.rmsForce, least.maxForce,
                               least.stepSize, least.maxForceParticle,
                               minimizationCheckedStep == step
                                   ? minimizationConverged
                                   : std::nullopt,
                               minimizationStalledStep == step};
  state.tunablesVersion = tunablesVersion;
  const auto &row = output->lastEnergies;
  if (hasRun && !prepared.control.minimize && row.step == step)
    state.energies = SimulationEnergies{row.potential, row.kinetic, row.total,
                                        row.conserved, row.temperature,
                                        row.virial, row.pressure, row.volume};
  // The observed terms at that step (D232).
  const auto &observed = output->lastObservables;
  if (state.energies && observed.step == step && !observed.values.empty()) {
    state.observables.emplace();
    std::vector<std::string> names = getObservableNames();
    for (size_t k = 0; k != names.size() && k != observed.values.size(); ++k)
      state.observables->push_back({names[k], observed.values[k]});
  }
  busy = false;
  return state;
}

llvm::Error Simulation::updateTunables(
    const std::vector<std::pair<std::string, std::vector<double>>> &changes) {
  HostProfile::Scope profiled(hostTimes);
  HostMark whole("update");
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  if (llvm::Error error = checkLeases("an update of the tunables"))
    return std::move(error);
  if (failed)
    return simulationError("the simulation failed earlier; it keeps the "
                           "state of step " + llvm::Twine(step) +
                           " and takes no new values");
  const model::TunableSet &set = prepared.tunables;
  if (set.empty())
    return inputError("the program of this simulation declares no tunable "
                      "parameters (System.tunables)");
  std::vector<std::vector<double>> values = tunableValues;
  for (const auto &[name, given] : changes) {
    int k = set.find(name);
    if (k < 0)
      return inputError("this simulation has no tunable named '" + name + "'");
    values[k] = given;
  }
  auto program = rebuildTunables(values);
  if (!program)
    return program.takeError();
  // The program takes the new values from the state of the host, in an
  // activation of its own (D215).
  {
    std::lock_guard<std::mutex> lock(getRunMutex());
    downloadState();
    endActivation(Ended::Update);
  }
  std::swap(compiled->program, *program);
  std::vector<std::vector<double>> before = std::move(tunableValues);
  tunableValues = std::move(values);
  // The forces that the next step begins with, at the new values; a
  // minimization takes none.
  if (hasRun && !prepared.control.minimize) {
    if (llvm::Error error = evaluatePart()) {
      std::swap(compiled->program, *program);
      tunableValues = std::move(before);
      failed = false;
      ended = Ended::UndoneUpdate;
      output->lastEnergies.step = -1;
      return simulationError("the new values of the tunables: " +
                             llvm::toString(std::move(error)) +
                             "; the update is undone");
    }
  } else {
    output->lastEnergies.step = -1;
  }
  if (pausePoint)
    pausePoint("tunables");
  ++tunablesVersion;
  tunablesHistory.push_back({step, tunablesVersion});
  output->tunablesVersion = tunablesVersion;
  publishTunables();
  return llvm::Error::success();
}

Simulation::TunableSnapshot Simulation::getTunableSnapshot() const {
  std::lock_guard<std::mutex> lock(tunablesMutex);
  return publishedTunables;
}

void Simulation::publishTunables() {
  TunableSnapshot snapshot{tunableValues, tunablesVersion, tunablesHistory};
  std::lock_guard<std::mutex> lock(tunablesMutex);
  publishedTunables = std::move(snapshot);
}

llvm::Expected<Program>
Simulation::buildAnew(const std::vector<std::vector<double>> &values) {
  // A copy of the model of the compile with the values in it, and every
  // array, constant, and line of the program from it.
  HostMark mark("rebuild.copy");
  Control control = compiled->control;
  System system = compiledSystem;
  mark.next("rebuild.apply");
  if (llvm::Error error =
          model::applyTunables(prepared.tunables, values, control, system))
    return error;
  control.neighborWidth = compiled->program.neighborWidth;
  mark.next("rebuild.build");
  auto program = buildProgram(control, system);
  if (!program)
    return inputError("the new values of the tunables: " +
                      llvm::toString(program.takeError()));
  return program;
}

void Simulation::keepModel() {
  if (tuned)
    return;
  // The model that the values are put into is the simulation's own: the
  // control and the system of the compile with a topology that nothing
  // else holds, made at the first update and written in place at each
  // (D254). A copy of both at every update, with the topology,
  // took 62 of the 220 ms of an update of 408,609 atoms.
  tuned = std::make_shared<Tuned>();
  tuned->control = compiled->control;
  tuned->system = compiledSystem;
  tuned->system.topology = std::make_shared<Topology>(*compiledSystem.topology);
  // The width of the neighbor structures is the compiled program's:
  // counting the neighbors anew took 0.8 s of the 0.81 s of an update on
  // JAC.
  tuned->control.neighborWidth = compiled->program.neighborWidth;
  // The arrays of the program that no value of a tunable enters are those
  // that a build makes the same, to the bit, from a model that holds no
  // such value: every site of every tunable is not a number in it
  // (D256). They are kept, as the arrays of the compiled
  // program, which every later program shares; the others are made at
  // every update. The model holds no values until an update puts them in,
  // which writes every site that this wrote (U1 of D254).
  model::poisonTunables(prepared.tunables, tuned->control, tuned->system);
  auto arrays = buildArrays(tuned->control, tuned->system);
  if (!arrays)
    llvm::consumeError(arrays.takeError());
  else if (keepArraysOf(**arrays, compiled->program))
    tuned->arrays = std::move(*arrays);
}

bool Simulation::spoilKeptModel() {
  if (prepared.tunables.empty())
    return false;
  keepModel();
  // The edge of the cell, which the constants of every build read; the
  // arrays that the updates keep (bonds, say) are not built from the model.
  tuned->system.box[0] *= 1.0 + 1.0e-9;
  return true;
}

bool Simulation::spoilKeptArray() {
  if (prepared.tunables.empty())
    return false;
  keepModel();
  return tuned->arrays && spoilArray(*tuned->arrays);
}

llvm::Expected<Program>
Simulation::buildTuned(const std::vector<std::vector<double>> &values) {
  const model::TunableSet &set = prepared.tunables;
  // Nothing that is not allowed is put into the model.
  if (llvm::Error error = model::checkTunableValues(set, values))
    return error;
  HostMark mark("rebuild.model");
  keepModel();
  if (tuned->differs) {
    ++tuned->anewBuilds;
    return buildAnew(values);
  }
  Control &control = tuned->control;
  System &system = tuned->system;
  mark.next("rebuild.apply");
  if (llvm::Error error =
          model::applyTunablesInPlace(set, values, control, system))
    return error;
  mark.next("rebuild.build");
  // With the kept arrays the build makes the arrays that a value of a
  // tunable enters, the constants, and the text (D256).
  auto program = buildProgram(control, system, tuned->arrays.get());
  if (!program)
    program = inputError("the new values of the tunables: " +
                         llvm::toString(program.takeError()));
  ++tuned->keptBuilds;
  // The program is also built as before D254, from a copy of the
  // model of the compile with the values put into it, and the two are
  // compared member for member and to the bit: with
  // MDRT_CHECK_KEPT_TUPLES at every update; without it, with kept arrays,
  // at the first update of each set of tunables that changed. An array
  // that a value enters only through a condition, which a number that is
  // not one passes without a trace, is kept as it was made at the first
  // update; an update that changes the tunables of that condition is the
  // first of its set and is compared. A difference is a defect of mdir:
  // under the variable the update fails and names it; without it the
  // simulation says it once on the standard error and builds every program
  // from a copy of the model of the compile from then on.
  bool checks = std::getenv("MDRT_CHECK_KEPT_TUPLES") != nullptr;
  std::vector<bool> changed;
  for (size_t k = 0; k != values.size(); ++k)
    changed.push_back(values[k] != tunableValues[k]);
  if (checks || (tuned->arrays && !tuned->checkedChanges.count(changed))) {
    HostMark checking("rebuild.check");
    ++tuned->comparisons;
    auto anew = buildAnew(values);
    std::string difference;
    if (anew && program)
      difference = describeDifference(*program, *anew);
    else if (anew || program)
      difference = anew ? "only the model of the compile gives a program"
                        : "only the kept model gives a program";
    // A refusal by both compares nothing: the set is still unchecked.
    if (anew)
      tuned->checkedChanges.insert(changed);
    if (!difference.empty()) {
      tuned->differs = true;
      tuned->arrays.reset();
      std::string message = "the program built from what the simulation "
                            "keeps for its updates differs from the one "
                            "built from a copy of the model of the compile "
                            "(" + difference + "); this is a defect of mdir";
      if (checks) {
        if (!anew)
          llvm::consumeError(anew.takeError());
        if (!program)
          llvm::consumeError(program.takeError());
        return simulationError(message);
      }
      llvm::errs() << "mdir: warning: " << message
                   << "; the simulation builds every program from a copy "
                      "of the model of the compile from now on\n";
      if (!program)
        llvm::consumeError(program.takeError());
      program = std::move(anew);
    } else if (!anew) {
      llvm::consumeError(anew.takeError());
    }
  }
  return program;
}

llvm::Expected<Program>
Simulation::rebuildTunables(const std::vector<std::vector<double>> &values) {
  // The values of the program, built from the model with the new values by
  // the code that compiled it: everything that depends on them, and the
  // same program, or the change is structural.
  HostProfile::Scope profiled(hostTimes);
  HostMark whole("rebuild");
  auto program = keepsModel ? buildTuned(values) : buildAnew(values);
  if (!program)
    return program.takeError();
  HostMark mark("rebuild.compare");
  if (program->module != compiled->program.module) {
    StringRef was = compiled->program.module, now = program->module;
    size_t at = 0;
    while (at < was.size() && at < now.size() && was[at] == now[at])
      ++at;
    size_t begin = was.rfind('\n', at);
    begin = begin == StringRef::npos ? 0 : begin + 1;
    StringRef line = was.substr(begin).split('\n').first.trim();
    return inputError("the new values of the tunables change the program, "
                      "not only its values (at '" + line + "'): compile it "
                      "with them (Tunable values=...)");
  }
  return std::move(*program);
}

llvm::Error Simulation::evaluatePart(bool committed) {
  // On the first call, the start of the run; on a later one, the forces of
  // the state given anew (%first_call 2), which only a program with
  // tunables takes without the half kick back of leapfrog.
  if (!committed && hasRun &&
      prepared.control.integrator == Integrator::Leapfrog &&
      !compiled->program.tunable)
    return unsupported("an evaluation without a step after the first run "
                       "takes velocity Verlet, or a program with tunable "
                       "parameters: leapfrog's velocities are half a step "
                       "behind the positions");
  bool refresh = hasRun;
  HostProfile::Scope profiled(hostTimes);
  HostMark whole("evaluate");
  // The evaluation begins an activation from the state of the host.
  {
    std::lock_guard<std::mutex> lock(getRunMutex());
    downloadState();
    endActivation(Ended::NotBegun);
  }
  refreshing = refresh;
  llvm::Error error = runPart(*compiled, Part());
  refreshing = false;
  if (error)
    return error;
  // Leapfrog's velocities are half a step behind the positions after the
  // first call: a row of energies would take them for those of the step.
  if (refresh && prepared.control.integrator == Integrator::Leapfrog)
    output->lastEnergies.step = -1;
  return llvm::Error::success();
}

llvm::Expected<Simulation::TunableGradient>
Simulation::evaluateTunableGradient() {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  if (llvm::Error error = checkLeases("an evaluation"))
    return std::move(error);
  if (failed)
    return simulationError("the simulation failed earlier; it keeps the "
                           "state of step " + llvm::Twine(step) +
                           " and runs no further");
  const model::TunableSet &set = prepared.tunables;
  if (set.empty())
    return inputError("the program of this simulation declares no tunable "
                      "parameters (System.tunables)");
  if (!prepared.control.tunableGradient)
    return inputError("the program of this simulation was compiled without "
                      "the derivative in the tunables: set "
                      "System.tunable_gradient = True and compile again");
  if (prepared.control.minimize)
    return inputError("this simulation minimizes: the derivative in the "
                      "tunables is evaluated by a simulation that takes "
                      "steps");
  // The evaluation of the state, whose entry takes the branch of the
  // derivative this once.
  HostProfile::Scope profiled(hostTimes);
  HostMark whole("gradient");
  output->tunableGradientWritten = false;
  output->tunableGradientFields.clear();
  gradientAsked = true;
  llvm::Error error = evaluatePart();
  gradientAsked = false;
  if (error)
    return std::move(error);
  return collectTunableGradient();
}

bool Simulation::keepsForcesInDouble() const {
  return compiled->program.force == Element::F64;
}

llvm::Error Simulation::checkFrame(
    const double *positions, const std::optional<std::array<double, 6>> &cell,
    bool strain, bool &changesCell) {
  if (llvm::Error error = checkLeases("an evaluation of a frame"))
    return error;
  if (failed)
    return simulationError("the simulation failed earlier; it keeps the "
                           "state of step " + llvm::Twine(step) +
                           " and runs no further");
  if (prepared.tunables.empty())
    return inputError("the program declares no tunable parameters "
                      "(System.tunables)");
  if (!prepared.control.tunableGradient)
    return inputError("the program was compiled without the derivative in "
                      "the tunables, whose potential gives the energy of a "
                      "frame: set System.tunable_gradient = True and compile "
                      "again");
  if (prepared.control.minimize)
    return inputError("this program minimizes: frames are evaluated by a "
                      "program that takes steps");
  // The virial of restraints to reference positions is taken about the
  // references (D124): it is the derivative of their energy when the
  // references deform with the cell, which those of a frame do not. With
  // them the virial tensor is not the derivative of the energy of the frame
  // in the strain (measured on the dipeptide with its heavy atoms
  // restrained: the diagonal differs from central differences of the energy
  // by up to 51 of 51,680 kJ/mol), and it is not returned as if it were.
  if (strain && !system.restraintConstants.empty())
    return unsupported("the gradient in the strain is not given for a "
                       "program with restraints to reference positions: "
                       "their virial is taken about the references, which is "
                       "not the derivative of the energy of a frame in the "
                       "strain; the gradient in the positions is given");
  // Everything is checked before anything changes.
  size_t count = system.getNumParticles();
  for (size_t i = 0; i != 3 * count; ++i)
    if (!std::isfinite(positions[i]))
      return inputError("the position of particle " + llvm::Twine(i / 3) +
                        " of the input is not finite");
  const std::array<double, 6> cellBefore = getCell();

  changesCell = false;
  if (cell) {
    if (!prepared.control.periodic)
      return inputError("the program has no periodic cell, and the frame "
                        "gives one");
    changesCell = std::memcmp(cell->data(), cellBefore.data(),
                              sizeof cellBefore) != 0;
    // What a commit asks of a cell (D238): tilts of a triclinic program
    // and none of an orthorhombic one, a diagonal of twice the cutoff, the
    // reduced form, the reach of the neighbor structures. The words are
    // those of a frame.
    if (changesCell)
      if (llvm::Error error = checkCommittedCell(*cell)) {
        std::string message = llvm::toString(std::move(error));
        for (auto [from, to] :
             {std::pair<const char *, const char *>{"; nothing is committed", ""},
              {" written for the cell", " of the cell"},
              {"the cell written", "the cell"},
              {"; write the reduced cell", "; give the reduced cell"}})
          for (size_t at = message.find(from); at != std::string::npos;
               at = message.find(from))
            message.replace(at, std::strlen(from), to);
        return inputError(message);
      }
  }
  return llvm::Error::success();
}

std::vector<std::string> Simulation::getFrameBatchAuxNames() const {
  std::vector<std::string> names;
  if (!compiled->control.dependentTerms) names.push_back("virial");
  names.push_back("volume");
  llvm::append_range(names, getObservableNames());
  return names;
}

llvm::Error Simulation::evaluateFrames(const FrameBatch &batch) {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  if (llvm::Error error = checkLeases("an evaluation of frames")) return error;
  if (!compiled->control.frames || compiled->control.frameProduct ||
      compiled->control.frameMode != Control::FrameMode::DeviceBatch ||
      compiled->control.target != Target::GPU)
    return simulationError("device frames require a device batch entry");
  if ((batch.rows || batch.jvp || batch.vjp) && !prepared.control.tunableGradient)
    return inputError("the program of this simulation was compiled without "
                      "the derivative in the tunables: set "
                      "System.tunable_gradient = True and compile again");
  int64_t parameters = 0;
  for (const auto &values : tunableValues) {
    if (values.size() > size_t(std::numeric_limits<int64_t>::max() - parameters))
      return inputError("the device parameter count overflows int64");
    parameters += values.size();
  }
  if (batch.frames < 0 || batch.frames > (std::numeric_limits<int64_t>::max() >> 16) ||
      batch.parameterCount != parameters || (parameters && !batch.parameters) ||
      (batch.frames && (!batch.positions || !batch.energies)))
    return inputError("invalid device frame buffers or dimensions");
  if ((batch.jvp && parameters && !batch.tangent) ||
      (batch.vjp && batch.frames && !batch.cotangent))
    return inputError("a device frame product requires its tangent or cotangent buffer");
  if (batch.cells && !prepared.control.periodic)
    return inputError("the program has no periodic cell, and the batch gives one");
  if (compiled->control.dependentTerms && (batch.positionGradient || batch.strain))
    return unsupported("the gradients in the positions and strain are not given by a dependent-term frame program");
  if (batch.strain && !system.restraintConstants.empty())
    return unsupported("the gradient in the strain is not given for a program with restraints to reference positions");
  size_t particles = system.getNumParticles();
  size_t width = getWidth(compiled->program.state);
  size_t auxColumns = getFrameBatchAuxNames().size();
  unsigned inputWidth = batch.positionWidth ? batch.positionWidth : width;
  bool acceptsF32 = compiled->program.state == Element::F64 &&
                    compiled->program.force == Element::F32;
  if (inputWidth != width && !(acceptsF32 && inputWidth == 4))
    return inputError("the positions have an unsupported physical width for this frame program");
  if (particles > size_t(std::numeric_limits<int64_t>::max()) / 3 / width ||
      uint64_t(batch.frames) > uint64_t(std::numeric_limits<int64_t>::max()) /
          std::max<size_t>(1, particles * 3 * width) ||
      uint64_t(batch.frames) > std::numeric_limits<size_t>::max() / (6 * sizeof(double)) ||
      uint64_t(auxColumns) > uint64_t(std::numeric_limits<int64_t>::max()) / 8 /
          std::max<int64_t>(1, batch.frames) ||
      uint64_t(parameters) > uint64_t(std::numeric_limits<int64_t>::max()) / 8 /
          std::max<int64_t>(1, batch.frames))
    return inputError("the device frame batch size overflows int64");
  struct Span {
    uintptr_t first, last;
    const char *name;
    bool output;
  };
  std::vector<Span> spans;
  auto span = [&](const char *name, const void *pointer, uint64_t bytes,
                  bool output) -> llvm::Error {
    if (!bytes) return llvm::Error::success();
    uintptr_t first = reinterpret_cast<uintptr_t>(pointer);
    if (!pointer || bytes > std::numeric_limits<uintptr_t>::max() - first)
      return inputError(llvm::Twine("invalid device frame memory range: ") + name);
    spans.push_back({first, first + bytes, name, output});
    return llvm::Error::success();
  };
  uint64_t positionBytes = uint64_t(batch.frames) * particles * 3 * inputWidth;
  uint64_t parameterBytes = uint64_t(parameters) * sizeof(double);
  uint64_t frameBytes = uint64_t(batch.frames) * sizeof(double);
  if (auto error = span("positions", batch.positions, positionBytes, false)) return error;
  if (auto error = span("theta", batch.parameters, parameterBytes, false)) return error;
  if (batch.cells && batch.cellsOnDevice)
    if (auto error = span("cells", batch.cells, frameBytes * 6, false)) return error;
  if (batch.jvp)
    if (auto error = span("tangent", batch.tangent, parameterBytes, false)) return error;
  if (batch.vjp)
    if (auto error = span("cotangent", batch.cotangent, frameBytes, false)) return error;
  if (auto error = span("energies", batch.energies, frameBytes, true)) return error;
  if (batch.positionGradient)
    if (auto error = span("position gradient", batch.positionGradient, positionBytes, true)) return error;
  if (batch.strain)
    if (auto error = span("strain", batch.strain, frameBytes * 9, true)) return error;
  if (batch.rows)
    if (auto error = span("rows", batch.rows, parameterBytes * batch.frames, true)) return error;
  if (batch.jvp)
    if (auto error = span("JVP", batch.jvp, frameBytes, true)) return error;
  if (batch.vjp)
    if (auto error = span("VJP", batch.vjp, parameterBytes, true)) return error;
  if (batch.aux)
    if (auto error = span("auxiliary outputs", batch.aux, frameBytes * auxColumns, true)) return error;
  for (size_t i = 0; i != spans.size(); ++i)
    for (size_t j = 0; j != i; ++j)
      if ((spans[i].output || spans[j].output) &&
          spans[i].first < spans[j].last && spans[j].first < spans[i].last)
        return inputError(llvm::Twine("device frame buffers overlap: ") +
                          spans[j].name + " and " + spans[i].name);
  std::lock_guard<std::mutex> lock(getRunMutex());
  auto ordinal = findRuntime<int32_t()>("mdrtDeviceOrdinal");
  auto use = findRuntime<void *(void *)>("mdrtUseStream");
  auto restore = findRuntime<void(void *)>("mdrtRestoreStream");
  auto copy = findRuntime<void(void *, const void *, uint64_t)>("mdrtDeviceCopyToHost");
  auto auditCopies = findRuntime<void *(void *)>("mdrtDeviceAuditCopies");
  if (!ordinal || !use || !restore || !copy || !auditCopies)
    return simulationError("the device batch runtime is unavailable");
  if (ordinal() != batch.device)
    return inputError("the frame buffers belong to another device");
  struct RestoreStream {
    void (*restore)(void *);
    void *previous;
    ~RestoreStream() { restore(previous); }
  } stream{restore, use(batch.stream)};
  const auto cellBefore = getCell();
  const auto masterBefore = output->checkpoint.masterCell;
  MdirDeviceCopyAudit copyAudit{};
  struct EndCopyAudit {
    void *(*restore)(void *);
    MdirDeviceCopyAudit &audit;
    std::array<uint64_t, 4> &report;
    void *previous = nullptr;
    bool enabled = false;
    ~EndCopyAudit() {
      if (enabled) {
        restore(previous);
        report = {audit.uploads, audit.downloads,
                  audit.metadataUploads, audit.metadataDownloads};
      }
    }
  } auditScope{auditCopies, copyAudit, frameBatchCopyBytes};
  frameBatchCopyBytes = {};
  std::vector<std::array<double, 6>> cells(batch.frames, cellBefore);
  if (batch.cells && batch.frames) {
    if (batch.cellsOnDevice)
      copy(cells.data(), batch.cells, cells.size() * sizeof(cells.front()));
    else
      std::memcpy(cells.data(), batch.cells, cells.size() * sizeof(cells.front()));
  }
  int64_t initialStatus = std::numeric_limits<int64_t>::max();
  std::string cellFailure;
  if (prepared.control.periodic) {
    for (auto &cell : cells)
      cell = effectiveCell(prepared.control, cell);
    for (auto [index, cell] : llvm::enumerate(cells))
      if (llvm::Error error = checkCommittedCell(cell)) {
        std::string message = llvm::toString(std::move(error));
        if (cellFailure.empty()) {
          initialStatus = (int64_t(index) << 16) | 8;
          cellFailure = std::move(message);
        }
        cells[index] = cellBefore;
      }
  }
  Output &out = *output;
  describeProgram(out, compiled->program);
  out.system = &system;
  out.endStep = out.quietStep = step;
  std::string failure;
  int64_t failureFrame = 0;
  bool evaluated = false;
  out.fail = [&](const std::string &message) {
    if (failure.empty()) {
      failure = message;
      failureFrame = activation ? activation->frameBatchCurrentFrame : 0;
    }
  };
  setOutput(&out);
  stopMessage.clear();
  auto error = activation ? llvm::Error::success() : startActivation(1);
  if (!error && failure.empty() && stopMessage.empty() && activation->atBoundary) {
    auto vector = [](auto pointer, int64_t count) {
      using Value = std::remove_const_t<std::remove_pointer_t<decltype(pointer)>>;
      StridedMemRefType<Value, 1> result{};
      result.basePtr = result.data = const_cast<Value *>(pointer);
      result.sizes[0] = count;
      result.strides[0] = 1;
      return result;
    };
    Activation &a = *activation;
    a.frameBatchInitialStatus = initialStatus;
    a.frameBatchCurrentFrame = 0;
    a.frameBatchFrame = [&](int64_t frame) { setCell(cells[frame]); };
    a.frameBatchPositionBytes = vector(static_cast<const char *>(batch.positions),
        batch.frames * particles * 3 * inputWidth);
    a.frameBatchPositionWidth = inputWidth;
    a.frameBatchTangent = vector(batch.tangent, batch.jvp ? parameters : 0);
    a.frameBatchCotangent = vector(batch.cotangent, batch.vjp ? batch.frames : 0);
    a.frameBatchJvp = vector(batch.jvp, batch.jvp ? batch.frames : 0);
    a.frameBatchVjp = vector(batch.vjp, batch.vjp ? parameters : 0);
    a.frameBatchAux = vector(reinterpret_cast<char *>(batch.aux),
        batch.aux ? batch.frames * auxColumns * 8 : 0);
    a.frameBatchParameters = vector(batch.parameters, parameters);
    a.frameBatchEnergies = vector(batch.energies, batch.frames);
    a.frameBatchRows = vector(reinterpret_cast<char *>(batch.rows),
        batch.rows ? batch.frames * parameters * 8 : 0);
    a.frameBatchGradients = vector(static_cast<char *>(batch.positionGradient),
        batch.positionGradient ? batch.frames * particles * 3 * inputWidth : 0);
    a.frameBatchCells = {reinterpret_cast<double *>(cells.data()),
        reinterpret_cast<double *>(cells.data()), 0, {batch.frames, 6}, {6, 1}};
    a.frameBatchStrain = {batch.strain, batch.strain, 0, {batch.frames, 9}, {9, 1}};
    a.frameAsks = {batch.positionGradient ? 1.0 : 0.0, batch.strain ? 1.0 : 0.0};
    for (const auto &span : spans) {
      assert(copyAudit.ranges < 16 && "device batch has at most sixteen buffers");
      unsigned i = copyAudit.ranges++;
      copyAudit.first[i] = span.first;
      copyAudit.last[i] = span.last;
    }
    auditScope.previous = auditCopies(&copyAudit);
    auditScope.enabled = true;
    evaluated = true;
    resumeActivation();
    a.frameBatchFrame = nullptr;
  }
  out.fail = nullptr;
  if (failure.empty()) failure = stopMessage;
  if (!error && failure.empty() && (activation->returned || !activation->atBoundary))
    failure = "the program did not reach the end of the frame batch";
  int64_t status = std::numeric_limits<int64_t>::max();
  if (evaluated && activation && activation->frameBatchStatus.data)
    copy(&status, activation->frameBatchStatus.data, sizeof(status));
  if (!error && status != std::numeric_limits<int64_t>::max() &&
      (failure.empty() || int64_t(uint64_t(status) >> 16) <= failureFrame)) {
    unsigned reason = status & 255;
    std::string message = reason == 9 ? "" :
        "frame " + std::to_string(uint64_t(status) >> 16) + ": ";
    if (reason == 1) message += "the positions contain a nonfinite value";
    else if (reason == 7) message += "theta is nonfinite or outside its domain";
    else if (reason == 8) message += cellFailure;
    else if (reason == 9) message += "the tangent contains a nonfinite value";
    else if (reason == 10) message += "the cotangent contains a nonfinite value";
    else message += "a device result is nonfinite (reason " + std::to_string(reason) + ")";
    if (reason == 1 || reason == 7 || reason == 8 || reason == 9 || reason == 10)
      error = inputError(message);
    else
      error = simulationError(message);
  }
  if (!error && !failure.empty()) error = simulationError(failure);
  if (error) {
    setCell(cellBefore);
    output->checkpoint.masterCell = masterBefore;
    endActivation(Ended::UndoneFrame);
    failed = false;
    ended = Ended::UndoneFrame;
    return error;
  }
  return llvm::Error::success();
}

llvm::Expected<Simulation::FrameEvaluation> Simulation::evaluateFrame(
    const double *positions, const std::optional<std::array<double, 6>> &cell,
    bool gradient, void *positionGradient, bool strain) {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  bool changesCell = false;
  if (llvm::Error error = checkFrame(positions, cell, strain, changesCell))
    return std::move(error);
  size_t count = system.getNumParticles();
  const std::array<double, 6> cellBefore = getCell();
  const auto masterBefore = output->checkpoint.masterCell;
  if (!compiled->control.frames || compiled->control.frameProduct)
    return simulationError("frames are evaluated by the simulation of a "
                           "frame evaluator; this is a defect of mdir");
  if (compiled->control.frameMode == Control::FrameMode::DeviceBatch)
    return simulationError("a device batch entry requires evaluateFrames");
  // The frame is evaluated in the activation that the last one left
  // waiting at its boundary (D251): the entry takes the
  // positions from the buffer of the host that it was given and the cell
  // from the six numbers, orders the particles, builds its neighbor
  // structures, and evaluates. The first frame, and the first after a
  // failure or an update of the tunables, begin an activation, whose start
  // copies everything but the positions to where the program keeps it. The
  // state of the host stays that of the program: only its cell is the
  // frame's.
  std::lock_guard<std::mutex> lock(getRunMutex());
  Output &out = *output;
  const Program &p = compiled->program;
  describeProgram(out, p);
  out.endStep = step;
  double systemBoxBefore[3] = {system.box[0], system.box[1], system.box[2]};
  std::string failure;
  auto fail = [&](const std::string &message) {
    if (failure.empty())
      failure = message;
  };
  out.fail = fail;
  out.system = &system;
  setOutput(&out);
  // The row of a frame goes to no reporter.
  out.quietStep = step;
  out.tunablesVersion = tunablesVersion;
  stopMessage.clear();
  hostCurrent = true;
  auto begin = [&]() -> llvm::Error {
    if (activation)
      return llvm::Error::success();
    gradientAsked = true;
    llvm::Error started = startActivation(1);
    gradientAsked = false;
    return started;
  };
  llvm::Error error = begin();
  if (!error && failure.empty() && stopMessage.empty() &&
      activation->atBoundary) {
    Activation &a = *activation;
    a.framePositions->assign(positions, 3 * count, p.state);
    if (changesCell)
      setCell(*cell);
    a.frameCell = getCell();
    // What is asked of this frame travels with it, so that a call that asks
    // and one that does not share an activation.
    a.frameAsks = {positionGradient ? 1.0 : 0.0, strain ? 1.0 : 0.0};
    out.frameGradient = positionGradient;
    out.frameGradientWritten = out.frameStrainWritten = false;
    out.tunableGradientWritten = false;
    out.tunableGradientFields.clear();
    out.lastEnergies.step = -1;
    resumeActivation();
  }
  out.fail = nullptr;
  out.frameGradient = nullptr;
  if (failure.empty())
    failure = stopMessage;
  if (!error && failure.empty() &&
      (activation->returned || !activation->atBoundary))
    failure = "the program did not reach the end of the frame; this is a "
              "defect of mdir";
  // What was asked and not handed over is a failure, not zeros.
  if (!error && failure.empty() &&
      ((positionGradient && !out.frameGradientWritten) ||
       (strain && !out.frameStrainWritten)))
    failure = "the program did not hand over the forces or the virial of the "
              "frame that were asked; this is a defect of mdir";
  // A sum that is not a number: two particles at one place, or a state
  // that is none.
  if (!error && failure.empty() &&
      (out.lastEnergies.step != step ||
       !std::isfinite(out.lastEnergies.potential) ||
       !std::isfinite(out.lastEnergies.virial)))
    failure = "the energy or the virial at the frame is not a number (a bad "
              "contact, or a defect of mdir)";
  if (!error && !failure.empty())
    error = simulationError("the simulation failed after step " +
                            llvm::Twine(step) + ": " + failure +
                            "; it keeps the state of step " +
                            llvm::Twine(step));
  llvm::Expected<TunableGradient> derivative =
      error ? llvm::Expected<TunableGradient>(std::move(error))
            : collectTunableGradient();
  if (!derivative) {
    // The activation is ended: what the frame left in it is not trusted,
    // and the next frame begins one. The cell is that of before.
    if (changesCell) {
      setCell(cellBefore);
      output->checkpoint.masterCell = masterBefore;
      for (int k = 0; k != 3; ++k)
        system.box[k] = systemBoxBefore[k];
    }
    endActivation(Ended::UndoneFrame);
    failed = false;
    ended = Ended::UndoneFrame;
    output->lastEnergies.step = -1;
    return simulationError(llvm::toString(derivative.takeError()) +
                           "; the evaluator keeps the state of before");
  }
  FrameEvaluation result;
  result.energy = derivative->energy;
  result.virial = output->lastEnergies.virial;
  result.volume = output->lastEnergies.volume;
  result.observables = output->lastObservables.values;
  if (gradient)
    result.gradient = std::move(derivative->values);
  if (strain)
    result.strain = output->getFrameStrain();
  return result;
}

llvm::Expected<std::vector<std::vector<double>>>
Simulation::evaluateFrameProduct(
    const double *positions, const std::optional<std::array<double, 6>> &cell,
    double energyCotangent, const double *positionCotangent,
    double *positionDerivative) {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  bool changesCell = false;
  if (llvm::Error error = checkFrame(positions, cell, false, changesCell))
    return std::move(error);
  size_t count = system.getNumParticles();
  if (!std::isfinite(energyCotangent))
    return inputError("the cotangent of the energy of the frame is not "
                      "finite");
  for (size_t i = 0; i != 3 * count; ++i)
    if (!std::isfinite(positionCotangent[i]))
      return inputError("the cotangent of the gradient in the position of "
                        "particle " + llvm::Twine(i / 3) +
                        " of the input is not finite");
  const std::array<double, 6> cellBefore = getCell();
  const auto masterBefore = output->checkpoint.masterCell;
  if (!compiled->control.frames || !compiled->control.frameProduct)
    return simulationError("the product of a frame is evaluated by the "
                           "product program of a frame evaluator; this is a "
                           "defect of mdir");
  if (positionDerivative && !compiled->control.frameProductPositions)
    return simulationError("the derivative of the product in the positions is "
                           "evaluated by the product program that gives it; "
                           "this is a defect of mdir");
  // As evaluateFrame: the frame and its cotangents go to the activation
  // that the last frame left waiting at its boundary, or to one that it
  // begins. The entry evaluates the derivatives in the values of the
  // program of the energy and of its tangent along the cotangent, and
  // hands them over as those of the energy are (D230): the scalars of
  // the slots, those of the energy first, and the fields, those of the
  // energy first.
  std::lock_guard<std::mutex> lock(getRunMutex());
  Output &out = *output;
  const Program &p = compiled->program;
  describeProgram(out, p);
  out.endStep = step;
  double systemBoxBefore[3] = {system.box[0], system.box[1], system.box[2]};
  std::string failure;
  auto fail = [&](const std::string &message) {
    if (failure.empty())
      failure = message;
  };
  out.fail = fail;
  out.system = &system;
  setOutput(&out);
  out.quietStep = step;
  out.tunablesVersion = tunablesVersion;
  stopMessage.clear();
  hostCurrent = true;
  auto begin = [&]() -> llvm::Error {
    if (activation)
      return llvm::Error::success();
    gradientAsked = true;
    llvm::Error started = startActivation(1);
    gradientAsked = false;
    return started;
  };
  llvm::Error error = begin();
  if (!error && failure.empty() && stopMessage.empty() &&
      activation->atBoundary) {
    Activation &a = *activation;
    a.framePositions->assign(positions, 3 * count, p.state);
    a.frameCotangent->assign(positionCotangent, 3 * count, p.state);
    a.frameEnergyCotangent = energyCotangent;
    if (changesCell)
      setCell(*cell);
    a.frameCell = getCell();
    out.tunableGradientWritten = false;
    out.tunableGradientFields.clear();
    out.frameProductForcesWritten = false;
    resumeActivation();
  }
  out.fail = nullptr;
  if (failure.empty())
    failure = stopMessage;
  if (!error && failure.empty() && compiled->control.frameProductPositions &&
      (!out.frameProductForcesWritten ||
       out.frameProductGradient.size() != 3 * count ||
       out.frameProductHessian.size() != 3 * count))
    failure = "the evaluation did not give the derivative of the product in the "
              "positions; this is a defect of mdir";
  if (!error && failure.empty() && positionDerivative)
    for (size_t i = 0; i != 3 * count; ++i) {
      positionDerivative[i] = energyCotangent * out.frameProductGradient[i] +
                              out.frameProductHessian[i];
      if (!std::isfinite(positionDerivative[i]))
        failure = "the derivative of the product in the position of particle " +
                  std::to_string(i / 3) + " is not finite at this frame";
    }
  if (!error && failure.empty() &&
      (activation->returned || !activation->atBoundary))
    failure = "the program did not reach the end of the frame; this is a "
              "defect of mdir";
  size_t slots = p.gradientSlots.size(), fields = p.gradientFields.size();
  if (!error && failure.empty() &&
      (!out.tunableGradientWritten || out.tunableGradient.size() < 2 * slots ||
       out.tunableGradientFields.size() < 2 * fields))
    failure = "the evaluation did not give the product in the tunables; "
              "this is a defect of mdir";
  std::vector<std::vector<double>> result;
  if (!error && failure.empty()) {
    // g times the derivative of the energy, with what the host adds to
    // it, and the derivative of the tangent, to which the host adds
    // nothing at a fixed cell.
    std::vector<double> energyScalars(out.tunableGradient.begin(),
                                      out.tunableGradient.begin() + slots);
    std::vector<double> tangentScalars(out.tunableGradient.begin() + slots,
                                       out.tunableGradient.begin() + 2 * slots);
    std::vector<std::vector<double>> energyFields(
        out.tunableGradientFields.begin(),
        out.tunableGradientFields.begin() + fields);
    std::vector<std::vector<double>> tangentFields(
        out.tunableGradientFields.begin() + fields,
        out.tunableGradientFields.begin() + 2 * fields);
    result = applyTunableChainRule(energyScalars, energyFields,
                                   out.tunableGradientVolume, 1.0);
    std::vector<std::vector<double>> tangent = applyTunableChainRule(
        tangentScalars, tangentFields, out.tunableGradientVolume, 0.0);
    for (auto [k, values] : llvm::enumerate(result))
      for (auto [m, value] : llvm::enumerate(values)) {
        value = energyCotangent * value + tangent[k][m];
        if (!std::isfinite(value))
          failure = "the product in the tunable '" +
                    prepared.tunables.tunables[k].name +
                    "' is not finite at this frame";
      }
  }
  if (!error && !failure.empty())
    error = simulationError("the simulation failed after step " +
                            llvm::Twine(step) + ": " + failure +
                            "; it keeps the state of step " +
                            llvm::Twine(step));
  if (error) {
    if (changesCell) {
      setCell(cellBefore);
      output->checkpoint.masterCell = masterBefore;
      for (int k = 0; k != 3; ++k)
        system.box[k] = systemBoxBefore[k];
    }
    endActivation(Ended::UndoneFrame);
    failed = false;
    ended = Ended::UndoneFrame;
    return simulationError(llvm::toString(std::move(error)) +
                           "; the evaluator keeps the state of before");
  }
  return result;
}

llvm::Expected<double> Simulation::evaluateFrameDirection(
    const double *positions, const std::optional<std::array<double, 6>> &cell,
    const std::vector<std::vector<double>> &tangent, double *gradientTangent) {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  bool changesCell = false;
  if (llvm::Error error = checkFrame(positions, cell, false, changesCell))
    return std::move(error);
  size_t count = system.getNumParticles();
  const model::TunableSet &set = prepared.tunables;
  if (tangent.size() != set.tunables.size())
    return inputError("expected a tangent of each tunable");
  for (auto [k, values] : llvm::enumerate(tangent)) {
    if (values.size() != set.tunables[k].entries)
      return inputError("expected a tangent of " +
                        llvm::Twine(set.tunables[k].entries) +
                        " entries of the tunable '" + set.tunables[k].name + "'");
    for (double value : values)
      if (!std::isfinite(value))
        return inputError("the tangent of the tunable '" + set.tunables[k].name +
                          "' is not finite");
  }
  const std::array<double, 6> cellBefore = getCell();
  const auto masterBefore = output->checkpoint.masterCell;
  if (!compiled->control.frames || !compiled->control.frameProduct ||
      !compiled->control.frameProductDirection)
    return simulationError("forward mode in the tunables is evaluated by the "
                           "product program that gives it; this is a defect "
                           "of mdir");
  std::lock_guard<std::mutex> lock(getRunMutex());
  Output &out = *output;
  const Program &p = compiled->program;
  describeProgram(out, p);
  out.endStep = step;
  double systemBoxBefore[3] = {system.box[0], system.box[1], system.box[2]};
  std::string failure;
  auto fail = [&](const std::string &message) {
    if (failure.empty())
      failure = message;
  };
  out.fail = fail;
  out.system = &system;
  setOutput(&out);
  out.quietStep = step;
  out.tunablesVersion = tunablesVersion;
  stopMessage.clear();
  hostCurrent = true;
  auto begin = [&]() -> llvm::Error {
    if (activation)
      return llvm::Error::success();
    gradientAsked = true;
    llvm::Error started = startActivation(1);
    gradientAsked = false;
    return started;
  };
  llvm::Error error = begin();
  if (!error && failure.empty() && stopMessage.empty() &&
      activation->atBoundary) {
    Activation &a = *activation;
    a.framePositions->assign(positions, 3 * count, p.state);
    // The boundary hands over a cotangent that this entry does not read.
    std::vector<double> zeros(3 * count, 0.0);
    a.frameCotangent->assign(zeros.data(), 3 * count, p.state);
    a.frameEnergyCotangent = 0.0;
    std::vector<double> scalars;
    std::vector<std::vector<double>> fields;
    transposeTunableChainRule(tangent, scalars, fields);
    a.frameDirectionSlots = scalars.size();
    a.frameDirections = std::move(scalars);
    for (const auto &field : fields)
      a.frameDirections.insert(a.frameDirections.end(), field.begin(), field.end());
    if (changesCell)
      setCell(*cell);
    a.frameCell = getCell();
    out.tunableGradientWritten = false;
    out.tunableGradientFields.clear();
    out.frameProductForcesWritten = false;
    resumeActivation();
  }
  out.fail = nullptr;
  if (failure.empty())
    failure = stopMessage;
  if (!error && failure.empty() &&
      (activation->returned || !activation->atBoundary))
    failure = "the program did not reach the end of the frame; this is a "
              "defect of mdir";
  if (!error && failure.empty() &&
      (!out.frameProductForcesWritten || out.frameProductGradient.size() != 3 * count ||
       !out.tunableGradientWritten || out.tunableGradient.size() != 1))
    failure = "the evaluation did not give forward mode in the tunables; this "
              "is a defect of mdir";
  double energy = 0.0;
  if (!error && failure.empty()) {
    // What the host adds to the energy, along the tangent: the chain rule
    // of its constants alone, at the volume of the frame.
    std::vector<std::vector<double>> zeroFields(p.gradientFields.size(),
                                                std::vector<double>(count, 0.0));
    std::vector<std::vector<double>> constants = applyTunableChainRule(
        std::vector<double>(p.gradientSlots.size(), 0.0), zeroFields,
        out.tunableGradientVolume, 1.0);
    energy = out.tunableGradient[0];
    for (auto [k, values] : llvm::enumerate(constants))
      for (auto [m, value] : llvm::enumerate(values))
        energy += value * tangent[k][m];
    if (!std::isfinite(energy))
      failure = "the tangent of the energy is not finite at this frame";
    for (size_t i = 0; i != 3 * count && failure.empty(); ++i) {
      gradientTangent[i] = out.frameProductGradient[i];
      if (!std::isfinite(gradientTangent[i]))
        failure = "the tangent of the gradient in the position of particle " +
                  std::to_string(i / 3) + " is not finite at this frame";
    }
  }
  if (!error && !failure.empty())
    error = simulationError("the simulation failed after step " +
                            llvm::Twine(step) + ": " + failure +
                            "; it keeps the state of step " +
                            llvm::Twine(step));
  if (error) {
    if (changesCell) {
      setCell(cellBefore);
      output->checkpoint.masterCell = masterBefore;
      for (int k = 0; k != 3; ++k)
        system.box[k] = systemBoxBefore[k];
    }
    endActivation(Ended::UndoneFrame);
    failed = false;
    ended = Ended::UndoneFrame;
    return simulationError(llvm::toString(std::move(error)) +
                           "; the evaluator keeps the state of before");
  }
  return energy;
}

void Simulation::transposeTunableChainRule(
    const std::vector<std::vector<double>> &tangent, std::vector<double> &scalars,
    std::vector<std::vector<double>> &fields) {
  const model::TunableSet &set = prepared.tunables;
  const Program &p = compiled->program;
  size_t count = system.getNumParticles();
  // Each line is the transpose of one of applyTunableChainRule: a slot takes
  // the tangent of the entry that its map names; a site of a field, that of
  // its entry at its particle; a row of a table, its scale times that of its
  // entry at every particle of its type.
  scalars.assign(p.gradientSlots.size(), 0.0);
  for (auto [i, slot] : llvm::enumerate(p.gradientSlots)) {
    int64_t at = set.tunables[slot.tunable].map[slot.site];
    if (at >= 0)
      scalars[i] = tangent[slot.tunable][at];
  }
  fields.assign(p.gradientFields.size(), std::vector<double>(count, 0.0));
  for (auto [c, field] : llvm::enumerate(p.gradientFields)) {
    const model::TunableSet::Entry &entry = set.tunables[field.tunable];
    for (auto [site, particle] : field.sites) {
      int64_t at = entry.map[site];
      if (at >= 0)
        fields[c][particle] += tangent[field.tunable][at];
    }
    if (field.rows.empty())
      continue;
    const std::vector<unsigned> &types = prepared.system.topology->types;
    for (size_t i = 0; i != types.size() && i != count; ++i) {
      if (types[i] >= field.rows.size())
        continue;
      const auto &row = field.rows[types[i]];
      int64_t at = row.site < 0 ? -1 : entry.map[row.site];
      if (at >= 0)
        fields[c][i] += row.scale * tangent[field.tunable][at];
    }
  }
}

std::vector<std::vector<double>> Simulation::applyTunableChainRule(
    const std::vector<double> &scalars,
    const std::vector<std::vector<double>> &fields, double volume,
    double constants) {
  const model::TunableSet &set = prepared.tunables;
  const Program &p = compiled->program;
  double scale = compiled->volume / volume;
  std::vector<std::vector<double>> values;
  for (const auto &entry : set.tunables)
    values.emplace_back(entry.entries, 0.0);
  // The chain rule from the sites to the entries: each site adds its
  // derivative to the entry that its map names. What the host adds to the
  // energy (the tails of pair terms) is proportional to 1 / V, but the part
  // of the estimate of the shift that does not depend on the volume
  // (#224).
  bool adds = constants != 0.0;
  for (auto [i, slot] : llvm::enumerate(p.gradientSlots)) {
    const model::TunableSet::Entry &entry = set.tunables[slot.tunable];
    int64_t at = entry.map[slot.site];
    if (at < 0)
      continue;
    values[slot.tunable][at] +=
        adds ? scalars[i] + constants * (slot.volumeConstant * scale) +
                   constants * slot.fixedConstant
             : scalars[i];
  }
  for (auto [c, field] : llvm::enumerate(p.gradientFields)) {
    const model::TunableSet::Entry &entry = set.tunables[field.tunable];
    const std::vector<double> &derivative = fields[c];
    for (auto [site, particle] : field.sites) {
      int64_t at = entry.map[site];
      if (at >= 0)
        values[field.tunable][at] += derivative[particle];
    }
    // The charges: what the host adds to the energy, the self term and
    // the background of a net charge.
    if (adds && !p.gradientChargeFixed.empty() &&
        entry.kind == model::TunableSet::Entry::Charge)
      for (size_t i = 0; i != p.gradientChargeFixed.size(); ++i)
        if (entry.map[i] >= 0)
          values[field.tunable][entry.map[i]] +=
              constants * (p.gradientChargeFixed[i] +
                           p.gradientChargeVolume[i] * scale);
    // A seed of a table: the sum over the particles of each type, and
    // what the host adds.
    if (field.rows.empty())
      continue;
    const std::vector<unsigned> &types = prepared.system.topology->types;
    std::vector<double> sums(field.rows.size(), 0.0);
    for (size_t i = 0; i != types.size(); ++i)
      sums[types[i]] += derivative[i];
    for (auto [type, row] : llvm::enumerate(field.rows)) {
      int64_t at = row.site < 0 ? -1 : entry.map[row.site];
      if (at >= 0)
        values[field.tunable][at] +=
            row.scale *
            (adds ? sums[type] + constants * (row.volumeConstant * scale) +
                        constants * row.fixedConstant
                  : sums[type]);
    }
  }
  return values;
}

llvm::Expected<Simulation::TunableGradient>
Simulation::collectTunableGradient() {
  const model::TunableSet &set = prepared.tunables;
  const Program &p = compiled->program;
  if (!output->tunableGradientWritten ||
      output->tunableGradient.size() < p.gradientSlots.size() + 1 ||
      output->tunableGradientFields.size() < p.gradientFields.size())
    return simulationError("the evaluation did not give the derivative in "
                           "the tunables");
  TunableGradient result;
  double scale = compiled->volume / output->tunableGradientVolume;
  result.energy = output->lastEnergies.potential +
                  output->tunableGradient[p.gradientSlots.size()] +
                  p.gradientShiftEnergy * scale + p.gradientShiftFixedEnergy;
  result.version = tunablesVersion;
  result.step = step;
  for (auto [k, entry] : llvm::enumerate(set.tunables))
    result.zero.push_back(k < p.gradientOutcomes.size() &&
                          p.gradientOutcomes[k] ==
                              Program::GradientOutcome::Zero);
  result.values = applyTunableChainRule(output->tunableGradient,
                                        output->tunableGradientFields,
                                        output->tunableGradientVolume, 1.0);
  for (auto [k, values] : llvm::enumerate(result.values))
    for (double value : values)
      if (!std::isfinite(value))
        return simulationError("the derivative of the energy in the tunable '" +
                               set.tunables[k].name +
                               "' is not finite at this state");
  return result;
}

llvm::Error Simulation::evaluate() {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  if (llvm::Error error = checkLeases("an evaluation"))
    return std::move(error);
  if (failed)
    return simulationError("the simulation failed earlier; it keeps the "
                           "state of step " + llvm::Twine(step) +
                           " and runs no further");
  if (prepared.control.minimize)
    return inputError("this simulation minimizes: minimize(0) evaluates "
                      "nothing; call minimize(steps)");
  return evaluatePart();
}

//===----------------------------------------------------------------------===//
// Checkpoints (D223, docs/python-checkpoints.md)
//===----------------------------------------------------------------------===//

namespace {
const char *getIntegratorName(const Control &control) {
  return control.minimize                             ? "MINIMIZATION"
         : control.integrator == Integrator::Leapfrog ? "LEAPFROG"
         : control.integrator == Integrator::Brownian ? "BROWNIAN"
                                                      : "VELOCITY_VERLET";
}

const char *getPrecisionName(Precision precision) {
  return precision == Precision::Single  ? "single"
         : precision == Precision::Mixed ? "mixed"
                                         : "double";
}

std::string hashText(StringRef text) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(text)),
                     /*LowerCase=*/true);
}

std::string describeChanges(const std::vector<FingerprintChange> &changes) {
  std::string text;
  for (const FingerprintChange &change : changes)
    text += "\n  " + change.name + ": " + change.before + " -> " +
            change.after;
  return text;
}
} // namespace

std::string Simulation::getReportPath(const std::string &path) const {
  if (path.empty() || outputsPart <= 0)
    return path;
  return getPartPath(path, outputsPart);
}

llvm::Error Simulation::saveCheckpoint(const std::string &path,
                                       const std::string &creatorVersion) {
  if (!hasCheckpointSupport())
    return unsupported("this build of MDIR has no HDF5, which checkpoints "
                       "need");
  if (path.empty())
    return inputError("save_checkpoint takes the name of a file");
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  // A checkpoint ends the activation, which frees the buffers that a view
  // and the tensors taken from it point to (D220, #207); under a writable
  // borrow the buffers hold values that are not a state.
  if (llvm::Error error = checkLeases("a checkpoint"))
    return error;
  if (failed)
    return simulationError("the simulation failed earlier; it keeps the "
                           "state of step " + llvm::Twine(step) +
                           " and writes no checkpoint");
  const Control &control = prepared.control;
  // A step begins with forces: a simulation that has not run evaluates
  // its start, as its first run would.
  if (!hasRun && !control.minimize)
    if (llvm::Error error = evaluatePart())
      return error;
  // The next part begins from the state written, as a simulation that
  // continues the checkpoint begins (and as `mdir run` builds its
  // structures anew at each checkpoint): with new neighbor structures, so
  // that a simulation that goes on and one that continues the file take the
  // same steps to the bit in the deterministic mode.
  {
    std::lock_guard<std::mutex> lock(getRunMutex());
    downloadState();
    endActivation(Ended::Checkpoint);
  }
  Checkpoint checkpoint;
  checkpoint.masterCell = output->checkpoint.masterCell;
  checkpoint.step = step;
  checkpoint.time = getTime();
  checkpoint.positions = system.positions;
  checkpoint.velocities = system.velocities;
  if (hasRun && forces.size() == system.positions.size())
    checkpoint.forces = forces;
  checkpoint.masses = system.masses;
  checkpoint.species.assign(system.types.begin(), system.types.end());
  for (int k = 0; k != 3; ++k) {
    checkpoint.box[k] = output->box[k];
    checkpoint.tilt[k] = system.tilt[k];
  }
  checkpoint.periodic = control.periodic;
  if (control.neighborStructure == NeighborStructure::Towers)
    checkpoint.towersCellHeight = control.towersSetup.launch.cellHeight;
  checkpoint.integrator = getIntegratorName(control);
  checkpoint.velocityOffset =
      hasRun && control.integrator == Integrator::Leapfrog && !control.minimize
          ? -0.5
          : 0.0;
  checkpoint.precision = getPrecisionName(control.precision);
  checkpoint.timestep = control.timestep;
  checkpoint.seed = control.seed;
  checkpoint.firstStep = runFirstStep;
  checkpoint.firstTime = runFirstTime;
  checkpoint.part = runPartNumber;
  checkpoint.outputsPart = outputsPart;
  if (output->hasTrajectory && output->trajectory) {
    checkpoint.trajectory =
        llvm::sys::path::filename(getReportPath(reports.trajectoryPath)).str();
    checkpoint.frames = output->trajectory->getNumFrames();
  }
  checkpoint.bath = output->bath;
  // The state of a Nose-Hoover chain (D163a), which `mdir run --continue`
  // and a simulation take (D249).
  checkpoint.thermostatState = output->chain;
  checkpoint.fingerprint = prepared.fingerprint;
  checkpoint.creatorVersion = creatorVersion;
  // The additional entries: the front end, the hashes of the model and of
  // the plan, and the tunables.
  checkpoint.frontEnd = "python";
  std::string model;
  for (const FingerprintEntry &entry : prepared.fingerprint)
    if (entry.group != "execution")
      model += entry.group + "\t" + entry.name + "\t" + entry.value + "\n";
  model += model::describeTunables(prepared.tunables);
  checkpoint.modelHash = hashText(model);
  const Program &program = compiled->program;
  std::string plan =
      std::string("target=") +
      (control.target == Target::GPU ? "gpu" : "cpu") +
      "\nprecision=" + getPrecisionName(control.precision) +
      "\ndeterministic=" + (control.deterministic ? "true" : "false") +
      "\nreorders=" + (program.reorders ? "true" : "false") +
      "\nunit_order=" + (program.unitOrder ? "true" : "false") +
      "\nentry=" + program.entry + "\nstate=" +
      (program.state == Element::F64 ? "float64" : "float32") +
      "\nforce=" + (program.force == Element::F64 ? "float64" : "float32") +
      "\npme=" + (program.pme ? "true" : "false") + "\npme_grid=" +
      std::to_string(program.pmeGrid[0]) + "," +
      std::to_string(program.pmeGrid[1]) + "," +
      std::to_string(program.pmeGrid[2]) + "\n" + program.module;
  checkpoint.planHash = hashText(plan);
  if (!prepared.tunables.empty()) {
    checkpoint.tunableDeclarations = model::describeTunables(prepared.tunables);
    for (size_t k = 0; k != prepared.tunables.tunables.size(); ++k)
      checkpoint.tunables.emplace_back(prepared.tunables.tunables[k].name,
                                       tunableValues[k]);
    checkpoint.tunablesVersion = tunablesVersion;
    checkpoint.tunablesHistory = tunablesHistory;
  }
  if (llvm::Error error = writeCheckpoint(path, checkpoint))
    return simulationError(llvm::toString(std::move(error)));
  return llvm::Error::success();
}

llvm::Expected<std::vector<std::string>>
Simulation::continueFrom(const Checkpoint &checkpoint, bool stage,
                         bool append) {
  if (busy.exchange(true))
    return simulationError("another operation is under way on this "
                           "simulation");
  struct Release {
    std::atomic<bool> &flag;
    ~Release() { flag = false; }
  } release{busy};
  if (hasRun || step != 0 || activation)
    return inputError("a simulation takes a checkpoint before its first run");
  const Control &control = prepared.control;
  std::vector<std::string> notes;
  size_t count = system.getNumParticles();
  if (checkpoint.getNumParticles() != count)
    return inputError("the checkpoint holds " +
                      llvm::Twine(checkpoint.getNumParticles()) +
                      " particles, and the program " + llvm::Twine(count));
  for (size_t i = 0; i != count; ++i)
    if (checkpoint.species[i] != static_cast<int32_t>(system.types[i]))
      return inputError("particle " + llvm::Twine(i + 1) +
                        " has another type in the checkpoint than in the "
                        "program");
  auto takeCell = [&] {
    system.setInitialCell(control, checkpoint.box, checkpoint.tilt);
    setCell({checkpoint.box[0], checkpoint.box[1], checkpoint.box[2],
             checkpoint.tilt[0], checkpoint.tilt[1], checkpoint.tilt[2]});
    if (!output->checkpoint.masterCell.empty() && !checkpoint.masterCell.empty())
      output->checkpoint.masterCell = checkpoint.masterCell;
  };
  // A minimization takes the positions and the cell of any checkpoint, and
  // a run of dynamics those of a minimization, and begins anew (as
  // `mdir run` does).
  if (control.minimize || checkpoint.integrator == "MINIMIZATION") {
    system.positions = checkpoint.positions;
    takeCell();
    notes.push_back("the simulation begins at the positions and the cell of "
                    "the checkpoint, at step 0");
    return notes;
  }
  std::string integrator = getIntegratorName(control);
  if (checkpoint.integrator != integrator)
    return inputError("the checkpoint was written with the integrator " +
                      checkpoint.integrator + ", and the program uses " +
                      integrator + "; the velocities of the two are not of "
                      "the same time");

  // What defined the run (D172): the same run continues only with the same
  // physics and coupling; a stage takes the forces only then.
  const Fingerprint &current = prepared.fingerprint;
  std::vector<FingerprintChange> changes =
      compareFingerprints(checkpoint.fingerprint, current, "physics");
  std::vector<FingerprintChange> coupling =
      compareFingerprints(checkpoint.fingerprint, current, "coupling");
  changes.insert(changes.end(), coupling.begin(), coupling.end());
  std::vector<FingerprintChange> execution =
      compareFingerprints(checkpoint.fingerprint, current, "execution");
  std::string declarations = model::describeTunables(prepared.tunables);
  bool sameTunables = checkpoint.tunableDeclarations == declarations;
  if (!stage) {
    if (!changes.empty())
      return inputError(
          "the checkpoint was written by a run of other physics or coupling, "
          "which a continuation of the same run does not change; begin a "
          "new stage from it (stage=True) instead. What differs (checkpoint "
          "-> program):" + describeChanges(changes));
    if (!sameTunables)
      return inputError("the checkpoint declares other tunable parameters "
                        "than the program; begin a new stage from it "
                        "(stage=True) instead");
    if (checkpoint.forces.empty())
      return inputError("the checkpoint holds no forces, which a step "
                        "begins with");
  }
  if (!execution.empty())
    notes.push_back("the run continues with other settings of its "
                    "execution, whose bits follow them (checkpoint -> "
                    "program):" + describeChanges(execution));
  bool takesForces = changes.empty() && !checkpoint.forces.empty();
  if (stage && !takesForces) {
    // The forces are evaluated at the first step without the half kick back
    // of leapfrog, whose velocities the checkpoint holds half a step behind.
    if (changes.empty())
      notes.push_back("the checkpoint holds no forces; the simulation "
                      "evaluates them at its first step");
    else
      notes.push_back("the checkpoint was written by a run of other physics "
                      "or coupling; the simulation evaluates the forces at "
                      "its first step (checkpoint -> program):" +
                      describeChanges(changes));
  }

  // The values of the tunables of the checkpoint, where it declares the
  // same; a continuation takes their version and history as well.
  if (!prepared.tunables.empty() && sameTunables &&
      !checkpoint.tunables.empty()) {
    std::vector<std::vector<double>> values = tunableValues;
    for (const auto &[name, given] : checkpoint.tunables) {
      int k = prepared.tunables.find(name);
      if (k < 0)
        return inputError("the checkpoint has values of the tunable '" +
                          name + "', which the program does not declare");
      values[k] = given;
    }
    if (llvm::Error error =
            model::checkTunableValues(prepared.tunables, values))
      return std::move(error);
    if (values != tunableValues) {
      auto program = rebuildTunables(values);
      if (!program)
        return program.takeError();
      std::swap(compiled->program, *program);
      tunableValues = std::move(values);
    }
    if (!stage) {
      tunablesVersion = checkpoint.tunablesVersion;
      tunablesHistory = checkpoint.tunablesHistory;
    } else {
      tunablesHistory = {{checkpoint.step, 0}};
    }
    output->tunablesVersion = tunablesVersion;
    publishTunables();
  }

  system.positions = checkpoint.positions;
  system.velocities = checkpoint.velocities;
  takeCell();
  StringRef height = control.neighborStructure == NeighborStructure::Towers
                         ? StringRef(control.towersSetup.launch.cellHeight)
                         : StringRef();
  if (height != checkpoint.towersCellHeight) {
    takesForces = false;
    notes.push_back("the tower geometry differs from the checkpoint; "
                    "the simulation evaluates the forces again at its first step");
  }
  if (llvm::any_of(system.boxRounding, [](double d) { return d != 0; })) {
    takesForces = false;
    notes.push_back("the checkpoint cell was rounded to binary32; "
                    "the simulation recomputes its forces and barostat state");
  }
  // The chain of a Nose-Hoover thermostat continues where the checkpoint
  // left it; that of another thermostat or ensemble is not this one's, and
  // the chain begins at rest, as in `mdir run` (D163a, D172).
  system.thermostatState = checkpoint.thermostatState;
  bool otherThermostat =
      llvm::any_of(coupling, [](const FingerprintChange &change) {
        return StringRef(change.name).starts_with("[thermostat]") ||
               StringRef(change.name).starts_with("[ensemble]");
      });
  if (otherThermostat && !system.thermostatState.empty()) {
    notes.push_back("the thermostat differs from that of the checkpoint; "
                    "its chain begins at rest");
    system.thermostatState.clear();
  }
  output->setChain(control, system);
  if (takesForces)
    forces = checkpoint.forces;
  else
    forces.assign(3 * count, 0.0);
  startRefresh = !takesForces;
  hasRun = true;
  ended = Ended::Continued;
  hostCurrent = true;
  step = checkpoint.step;
  // The time continues from that of the checkpoint, whose run may have
  // had another time step.
  output->firstStep = 0;
  output->firstTime =
      checkpoint.time - static_cast<double>(checkpoint.step) * control.timestep;
  if (!stage) {
    // The same run: its bath, the step it began at, its part, and its
    // files (D129, D130, D149).
    output->bath = checkpoint.bath;
    runFirstStep = checkpoint.firstStep;
    bool sameTimeOrigin =
        checkpoint.timestep == control.timestep &&
        checkpoint.firstTime +
                static_cast<double>(checkpoint.step - checkpoint.firstStep) *
                    checkpoint.timestep ==
            checkpoint.time;
    output->timeOriginStep =
        sameTimeOrigin ? checkpoint.firstStep : checkpoint.step;
    output->timeOrigin =
        sameTimeOrigin ? checkpoint.firstTime : checkpoint.time;
    runFirstTime = output->timeOrigin;
    runPartNumber = checkpoint.part + 1;
    outputsPart = append ? checkpoint.outputsPart : runPartNumber;
    if (append) {
      keepThrough = checkpoint.step;
      continuedTrajectory = checkpoint.trajectory;
      continuedFrames = checkpoint.frames;
    }
  } else {
    output->bath = 0.0;
    runFirstStep = checkpoint.step;
    runFirstTime = checkpoint.time;
    output->timeOriginStep = checkpoint.step;
    output->timeOrigin = checkpoint.time;
    runPartNumber = 1;
    outputsPart = 0;
  }
  return notes;
}
