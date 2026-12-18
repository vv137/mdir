// Shared lowering service for the CLI and embedded front ends.
#ifndef MDIR_COMPILER_COMPILE_H
#define MDIR_COMPILER_COMPILE_H
#include "llvm/Support/JSON.h"
#include "mdir/Compiler/CompileCache.h"
#include "mdir/Driver/Model.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/Target/TargetMachine.h"
#include <memory>
namespace llvm { class Module; class ThreadPoolInterface; }
namespace mdir { namespace compiler {
class CompileError : public llvm::ErrorInfo<CompileError> {
public:
  static char ID;
  explicit CompileError(std::string diagnostic) : diagnostic(std::move(diagnostic)) {}
  void log(llvm::raw_ostream &os) const override { os << diagnostic; }
  std::error_code convertToErrorCode() const override {
    return llvm::inconvertibleErrorCode();
  }
  std::string diagnostic;
};
/// Lower force-field expressions to precision-specialized pair regions.
std::string getPairRegionPipeline(const driver::Control &, const driver::Program &);
/// The pipeline of `program`. On a GPU, `gpuOptions` (getGpuOptions) are
/// the options of the serialization of its kernels; empty, they are PTX
/// for the default architecture (D214).
std::string getPipeline(const driver::Control &, const driver::Program &,
                        llvm::StringRef gpuOptions = {});
/// Where the loop over pairs prunes the inner lists of dual lists
/// (D284): "off" or "always" as MDIR_FUSED_PRUNE says, else
/// "default", from a number of groups that depends on the architecture.
llvm::StringRef getFusedPruningSetting();
/// The records of the choices that the driver passes to the passes of the
/// GPU pipeline as options (D[choice-planner-record]): `pme_fft` and
/// `fused_pruning`, and the thresholds of the scatter policy of the
/// architecture (`scatter_policy`) for the reasons of the strategies that
/// md-exec-choose-scatter takes. Empty on the CPU target.
llvm::json::Object getPipelineChoices(const driver::Control &,
                                      const driver::Program &,
                                      llvm::StringRef gpuOptions = {});
/// The CUDA toolkit whose libdevice the kernels of a GPU link: the one that
/// CUDA_ROOT, CUDA_HOME, or CUDA_PATH names; else the copy of libdevice
/// installed with mdir, <prefix>/share/mdir/cuda (a release build,
/// D177); else the toolkit of the build; empty if there is none.
std::string getCudaToolkitRoot();
/// Points CUDA_ROOT at the toolkit whose libdevice and ptxas the kernels of
/// a GPU take: the one the environment names (CUDA_ROOT, CUDA_HOME, or
/// CUDA_PATH); else the copy of libdevice carried with the module that holds
/// this code, `cuda` beside it (a wheel, D228) or
/// `../share/mdir/cuda` (an installed release, D177); else that of the
/// build.
void useCudaToolkit();
/// The directory of the shared object or executable that holds this code
/// (the Python extension, or `mdir`); empty if it cannot be told.
std::string getModuleDirectory();
/// The directory of MDIR's runtime libraries, where the plugin of learned
/// potentials is looked for beside them (D270).
std::string getRuntimeDirectory();
/// For a GPU program, the options of the serialization of its kernels for
/// the visible device `device` (mdir::getGpuPipelineOptions); else empty.
/// Without `cache`, the serialization bypasses the compile cache
/// (D217). Errors are CompileError.
llvm::Expected<std::string> getGpuOptions(const driver::Control &,
                                          int64_t device, bool cache = true);
struct CompiledProgram {
  driver::Program program;
  model::Execution execution;
  /// `loweredIR` is empty in the result of plan.
  std::string pipeline, loweredIR;
  /// The options of the serialization of the GPU modules (getGpuOptions).
  std::string gpuOptions;
  /// The TOWERS setup report, as in the run manifest.
  std::optional<llvm::json::Value> towersShapeReport;
};
/// Owns all returned data; initializes no runtime and creates no files.
/// Lower already-built IR; used by compiler integration and diagnostic tests.
/// Without `cache`, the lowering reads and writes no entry of the compile
/// cache (D217).
llvm::Expected<CompiledProgram> lower(const driver::Control &, driver::Program,
                                      const model::Execution &,
                                      bool cache = true);
llvm::Expected<CompiledProgram> compile(const model::PreparedModel &,
                                        bool cache = true);
/// Builds `prepared` and sets up its pipeline without running it, so that
/// `loweredIR` stays empty (D224): what `mdir.compile` does, for
/// a simulation lowers programs of its own. The errors of the build, of a
/// GPU program in a build without CUDA, and of the GPU options are those of
/// compile, and so is a derivative without a rule (checkDerivatives).
/// Resolves the TOWERS shape in `prepared.control` before either build.
/// Without `cache`, setup and lowering bypass the compile cache (D217).
llvm::Expected<CompiledProgram> plan(model::PreparedModel &,
                                     bool cache = true);
/// The control of the program that a simulation of a model with the control
/// `control` builds and lowers: the program of its segments (D196), which
/// takes no outputs of its own and whose loops run one coupling period.
driver::Control getSegmentsControl(driver::Control control);
/// Takes every derivative that `program` asks of its potentials
/// (`md-check-exchange` and `md-differentiate`, the first passes of the
/// lowering) in a context of its own, and lowers nothing: tens of
/// milliseconds. A derivative without a rule is an error of the input
/// (ModelError), with the diagnostics of the pass, which name the op and
/// the argument of the potential, and with the name of the tunable where
/// the argument is one of `@tunable` (D230, #256). plan runs it on the
/// program and on the program of the segments of a simulation, so that
/// `mdir.compile` makes no program whose first simulation fails for a
/// derivative.
llvm::Error checkDerivatives(const driver::Control &, const driver::Program &);
/// The text of the lowering of `compiled`, a result of plan, in a context of
/// its own. Errors are CompileError with diagnostics.
llvm::Expected<std::string> lowerToText(const driver::Control &,
                                        const CompiledProgram &compiled);
/// The dialects, extensions and translations of a lowering; registers the
/// passes once per process.
mlir::DialectRegistry getRegistry();
/// The threads that the MLIR contexts of the lowerings of a process share,
/// one pool for the process, so that no context keeps a pool of its own
/// (D211). A child forked after a lowering makes a
/// pool of its own; the threads of its parent's do not exist in it.
llvm::ThreadPoolInterface &getThreadPool();
/// Makes `context`, created with threading disabled, lower with the threads
/// of getThreadPool.
void shareThreadPool(mlir::MLIRContext &context);
/// Parses and lowers `program` in `context`, for a front end that runs the
/// result (D196). Errors are CompileError with diagnostics. What the
/// serialization of the GPU modules did is added to `stats`, if given
/// (D214).
llvm::Expected<mlir::OwningOpRef<mlir::ModuleOp>>
lowerModule(mlir::MLIRContext &context, const driver::Control &,
            const driver::Program &, CompileStats *stats = nullptr,
            llvm::StringRef gpuOptions = {});
/// The machine that compiles the host code of a program for the JIT, at the
/// one code-generation level of both front ends (#90).
llvm::Expected<std::unique_ptr<llvm::TargetMachine>> createHostMachine();
/// Checks `MDIR_HOST_CPU` (a 64-bit CPU that LLVM's X86 back end knows),
/// which the host code of every program reads, and for a program for the
/// CPU `MDIR_HOST_PAIRS` (scalar, lanes, or lanes:W with W a power of two
/// from 1 to 64), which a program for a GPU does not read
/// (D402); a CompileError names the value.
llvm::Error checkHostEnvironment(bool cpuProgram);
/// The level of LLVM's module pipeline that the host code of a program
/// takes before the code generator, in both front ends (D269): "O2"
/// or "O3". It is part of the key of the compile cache.
llvm::StringRef hostOptimization();
/// The shared codegen string for host-code reuse keys. The disk key also
/// records the scheduler in force when LLVM generates the host object.
std::string hostCodegen();
/// Runs LLVM's module pipeline at `hostOptimization()` on the host code of
/// a program, for `machine`.
void optimizeHostModule(llvm::Module &module, llvm::TargetMachine &machine);
} }
#endif
