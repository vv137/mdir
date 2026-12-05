// Find the physical exclusion correction of the direct pair region of each
// function and print what the TOWERS specialization takes from it (#1107).
#include "TowersSpecialization.h"
#include "mdir/Compiler/Compile.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mdir;

int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  MLIRContext context(compiler::getRegistry(), MLIRContext::Threading::DISABLED);
  context.loadAllAvailableDialects();
  auto module = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!module)
    return 1;
  for (auto function : module->getOps<func::FuncOp>()) {
    md_exec::PairForOp term;
    function.walk([&](md_exec::PairForOp op) {
      term = op;
      return WalkResult::interrupt();
    });
    if (!term)
      return 1;
    llvm::outs() << function.getSymName() << ": ";
    auto found = compiler::findTowersExclusionCorrection(term);
    if (!found)
      llvm::outs() << "refused: " << llvm::toString(found.takeError()) << "\n";
    else if (*found)
      llvm::outs() << "correction at " << found->getLoc() << "\n";
    else
      llvm::outs() << "zero correction\n";
  }
  return 0;
}
