// RUN: mdir-opt %s --md-exec-assign-precision="mode=mixed" \
// RUN: | FileCheck %s --check-prefixes=CHECK,WIDE
// RUN: mdir-opt %s --md-exec-assign-precision="mode=single" \
// RUN: | FileCheck %s --check-prefixes=CHECK,SINGLE
// RUN: mdir-opt %s --md-exec-assign-precision="mode=double" \
// RUN: | FileCheck %s --check-prefixes=CHECK,WIDE

!vec = !md.field<@atoms, 3 x f64>

md.particle_set @atoms

// An operation of a kernel with `md.fixed_precision` keeps the types that
// the builder gave it (the normal deviates in binary32, D[noise-f32]): its
// operands, a constant captured from outside the kernel among them, are
// not converted, and its results keep their type. The conversion to the
// rest of the kernel takes the type of the kernel; where that is binary32
// (single precision) it is the identity and is dropped.

// CHECK-LABEL: func.func @deviate
// CHECK:         md_exec.particle_for
// CHECK-NEXT:    ^bb0(%[[V:.*]]: vector<3xf64>, %[[K:.*]]: i32):
// CHECK:           %[[U:.*]] = arith.uitofp %[[K]] {md.fixed_precision} : i32 to f32
// CHECK-NEXT:      %[[S:.*]] = arith.mulf %[[U]], %{{.*}} {md.fixed_precision} : f32
// CHECK-NEXT:      %[[L:.*]] = math.log %[[S]] {md.fixed_precision} : f32
// WIDE-NEXT:       %[[W:.*]] = arith.extf %[[L]] : f32 to f64
// WIDE-NEXT:       %[[B:.*]] = vector.broadcast %[[W]] : f64 to vector<3xf64>
// WIDE-NEXT:       %[[N:.*]] = arith.addf %[[V]], %[[B]] : vector<3xf64>
// SINGLE-NEXT:     %[[B:.*]] = vector.broadcast %[[L]] : f32 to vector<3xf32>
// SINGLE-NEXT:     %[[N:.*]] = arith.addf %{{.*}}, %[[B]] : vector<3xf32>
func.func @deviate(%velocities: memref<?x3xf64>, %ids: memref<?xi32>)
    -> memref<?x3xf64> {
  %v = mdrt.from_buffer %velocities : memref<?x3xf64> to !vec
  %k = mdrt.from_buffer %ids : memref<?xi32> to !md.field<@atoms, i32>
  %scale = arith.constant {md.fixed_precision} 2.32830644E-10 : f32
  %v0 = md_exec.empty : !vec
  %v1 = md_exec.particle_for ins(%v, %k : !vec, !md.field<@atoms, i32>)
      outs(%v0 : !vec) {
  ^bb0(%v_i: vector<3xf64>, %k_i: i32):
    %u = arith.uitofp %k_i {md.fixed_precision} : i32 to f32
    %s = arith.mulf %u, %scale {md.fixed_precision} : f32
    %l = math.log %s {md.fixed_precision} : f32
    %w = arith.extf %l : f32 to f64
    %b = vector.broadcast %w : f64 to vector<3xf64>
    %n = arith.addf %v_i, %b : vector<3xf64>
    md_exec.yield %n : vector<3xf64>
  } -> !vec
  %result = mdrt.to_buffer %v1 : !vec to memref<?x3xf64>
  return %result : memref<?x3xf64>
}
