// RUN: mdir-opt %s --mdir-towers-step-graph | FileCheck %s

// Regression test for #1095: when an ordinary barostat TOWERS chunk has no
// enclosing scf.for, the lazily allocated device cell mirror must be hoisted
// before the capture scf.if so it dominates both the capture body and the
// subsequent mdrtStepMirror call, and freed after the chunk.

// CHECK-LABEL: func.func @mdir_run(
// CHECK:         %[[MIRROR:.*]] = gpu.alloc () : memref<256xi64, 1>
// CHECK:         scf.if
// CHECK:           memref.load %[[MIRROR]]
// CHECK:         }
// CHECK:         memref.extract_aligned_pointer_as_index %[[MIRROR]]
// CHECK:         call @mdrtStepMirror(
// CHECK:         call @mdrtStepRun(
// CHECK:         %[[CAST:.*]] = memref.memory_space_cast %[[MIRROR]] : memref<256xi64, 1> to memref<256xi64>
// CHECK:         gpu.dealloc %[[CAST]] : memref<256xi64>
module attributes {gpu.container_module, mdir.towers_grid = array<i64: 4, 1, 1, 1, 1, 1, 1>, mdir.towers_dt = 0.002 : f64} {
  gpu.module @towers_site {
    gpu.func @towers_finish_dynamic(%a: memref<?xf32, 1>, %b: memref<?xf32, 1>, %c: memref<?xf32, 1>, %d: memref<?xf32, 1>, %e: memref<?xf32, 1>, %cert: memref<?xi32, 1>, %out: memref<?x3xf32, 1>) kernel {
      llvm.inline_asm has_side_effects "trap;", "" : () -> ()
      gpu.return
    }
  }
  func.func private @mdrtFlagStart(!llvm.ptr) -> i64
  func.func private @mdrtFlagFinish(i64) -> i32
  func.func private @mdrtStopConstraintFailure(i64, i64)
  func.func private @mdrt_gpu_pme_weights_p(memref<?x3xf64, 1>)
  func.func @mdir_run(%n: index, %flag: memref<1xi32>, %steps: memref<1xi64>, %builds: memref<1xi64>,
                      %cell: memref<6xf64>,
                      %x0: memref<?x3xf64, 1>, %x1: memref<?x3xf64, 1>, %f0: memref<?x3xf32, 1>,
                      %s: memref<?xf32, 1>, %cert: memref<?xi32, 1>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %one = arith.constant 1 : i64
    %zero = arith.constant 0 : i64
    memref.store %zero, %steps[%c0] : memref<1xi64>
    %lx = memref.load %cell[%c0] : memref<6xf64>
    %r:2 = scf.for %i = %c0 to %n step %c1 iter_args(%x = %x0, %y = %x1) -> (memref<?x3xf64, 1>, memref<?x3xf64, 1>) {
      gpu.launch blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
                 threads(%tx, %ty, %tz) in (%kx = %c1, %ky = %c1, %kz = %c1) {
        %v = memref.load %x[%c0, %c0] : memref<?x3xf64, 1>
        %u = arith.addf %v, %lx : f64
        memref.store %u, %y[%c0, %c0] : memref<?x3xf64, 1>
        gpu.terminator
      }
      %p = memref.extract_aligned_pointer_as_index %flag : memref<1xi32> -> index
      %pi = arith.index_cast %p : index to i64
      %ptr = llvm.inttoptr %pi : i64 to !llvm.ptr
      %t = func.call @mdrtFlagStart(%ptr) : (!llvm.ptr) -> i64
      %bad = arith.cmpi ne, %t, %zero : i64
      scf.if %bad {
        %set = arith.constant 0 : i64
        func.call @mdrtStopConstraintFailure(%zero, %set) : (i64, i64) -> ()
      }
      func.call @mdrt_gpu_pme_weights_p(%y) : (memref<?x3xf64, 1>) -> ()
      gpu.launch_func @towers_site::@towers_finish_dynamic blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%s : memref<?xf32, 1>, %s : memref<?xf32, 1>, %s : memref<?xf32, 1>, %s : memref<?xf32, 1>, %s : memref<?xf32, 1>, %cert : memref<?xi32, 1>, %f0 : memref<?x3xf32, 1>)
      %u = func.call @mdrtFlagFinish(%t) : (i64) -> i32
      %a = memref.load %steps[%c0] : memref<1xi64>
      %a1 = arith.addi %a, %one : i64
      memref.store %a1, %steps[%c0] : memref<1xi64>
      %b = memref.load %builds[%c0] : memref<1xi64>
      %b1 = arith.addi %b, %one : i64
      memref.store %b1, %builds[%c0] : memref<1xi64>
      scf.yield %y, %x : memref<?x3xf64, 1>, memref<?x3xf64, 1>
    }
    return
  }
}
