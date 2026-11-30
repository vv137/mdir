// RUN: env MDIR_COMPILE_CACHE=off MDIR_COMPILE_THREADS=1 mdir-opt %s --pass-pipeline='builtin.module(mdir-gpu-lower-to-nvvm{cubin-format=isa cubin-chip=sm_89 binary=ptx kernel-bare-ptr-calling-convention=true device-only=true})' > %t.t1.mlir
// RUN: env MDIR_COMPILE_CACHE=off MDIR_COMPILE_THREADS=4 mdir-opt %s --pass-pipeline='builtin.module(mdir-gpu-lower-to-nvvm{cubin-format=isa cubin-chip=sm_89 binary=ptx kernel-bare-ptr-calling-convention=true device-only=true})' > %t.t4.mlir
// RUN: diff -u %t.t1.mlir %t.t4.mlir
// RUN: FileCheck %s < %t.t4.mlir

// CHECK: gpu.binary @mod_a
// CHECK: .visible .entry kernel_a
// CHECK: gpu.binary @mod_b
// CHECK: .visible .entry kernel_b

module attributes {gpu.container_module} {
  gpu.module @mod_a {
    gpu.func @kernel_a(%x: i32, %out: memref<1xi32>) kernel {
      %c0 = arith.constant 0 : index
      %c = math.cttz %x : i32
      memref.store %c, %out[%c0] : memref<1xi32>
      gpu.return
    }
  }
  gpu.module @mod_b {
    gpu.func @kernel_b(%a: f32, %b: f32, %out: memref<1xf32>) kernel {
      %c0 = arith.constant 0 : index
      %s = arith.addf %a, %b : f32
      memref.store %s, %out[%c0] : memref<1xf32>
      gpu.return
    }
  }
}
