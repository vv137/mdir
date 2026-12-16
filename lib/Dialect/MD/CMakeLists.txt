add_mlir_dialect_library(MDIRMD
  MDCoordinates.cpp
  MDDialect.cpp
  MDExchange.cpp
  MDOps.cpp
  MDStencils.cpp
  MDGrid.cpp
  MDKindPairs.cpp
  MDNoise.cpp
  MDSegmentWindow.cpp
  MDTypes.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/mdir/Dialect/MD

  DEPENDS
  MDIRMDIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRMathDialect
  MLIRVectorDialect
  MLIRControlFlowInterfaces
  MLIRFunctionInterfaces
  MLIRInferTypeOpInterface
  MLIRSideEffectInterfaces
  )
