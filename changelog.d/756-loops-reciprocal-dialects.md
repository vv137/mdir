### Fixed

- **Complete dependent dialects of `convert-md-exec-to-loops` and `%lower_loops_to_llvm` test pipeline** (#756). Declared `mlir::ub::UBDialect` alongside `mlir::LLVM::LLVMDialect` in `ConvertMDExecToLoops`'s `dependentDialects`, added `--convert-ub-to-llvm` to `%lower_loops_to_llvm` in `test/lit.cfg.py`, and removed the manual `llvm.func` declaration and extra `--convert-ub-to-llvm` workarounds from the CPU reciprocal-sum integration tests (`tangent-pme.test`, `direction-pme.test`, `reciprocal-grid-legacy.test`).
