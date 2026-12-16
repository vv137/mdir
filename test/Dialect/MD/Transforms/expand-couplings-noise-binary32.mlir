// RUN: mdir-opt %s --dyn-expand-couplings | FileCheck %s

// dyn.noise with `binary32` expands to the deviates that the driver draws
// in mixed and single precision (D[noise-f32]): each word k becomes
// RD((k + 1/2) 2^-32) in binary32, exactly (its bits below the 24 leading
// ones cleared, and 1/2 added below 2^23), and the Box-Muller transform is
// binary32; the three deviates are widened to binary64.

md.particle_set @atoms

dyn.program @step(%v: !md.field<@atoms, 3 x f64>, %m: !md.field<@atoms, f64>, %step: i64, %ids: !md.field<@atoms, i32>, %seed: i64) -> (!md.field<@atoms, 3 x f64>) attributes {provides = ["thermostatting"], requires = ["temperature"]} {
  %0 = dyn.noise %v, %m, %step, %ids, %seed {binary32, decay = 0.99501247919268231 : f64, spread = 0.12304325343822024 : f64} : !md.field<@atoms, 3 x f64>, !md.field<@atoms, i32>
  dyn.return %0 : !md.field<@atoms, 3 x f64>
}

// CHECK-LABEL: dyn.program @step
// CHECK: md.map_particles
// CHECK-DAG: %[[HALF:.*]] = arith.constant {md.fixed_precision} 5.000000e-01 : f32
// CHECK-DAG: %[[ZERO:.*]] = arith.constant {md.fixed_precision} 0.000000e+00 : f32
// CHECK-DAG: %[[SCALE:.*]] = arith.constant {md.fixed_precision} 2.32830644E-10 : f32
// CHECK-DAG: %[[EIGHT:.*]] = arith.constant 8 : i32
// CHECK-DAG: %[[EXACT:.*]] = arith.constant 8388608 : i32
// CHECK: %[[LEADING:.*]] = math.ctlz %[[WORD:[^ ]*]] : i32
// CHECK-NEXT: %[[EXCESS:.*]] = arith.subi %[[EIGHT]], %[[LEADING]] : i32
// CHECK-NEXT: %[[DROPPED:.*]] = arith.maxsi %[[EXCESS]], %{{.*}} : i32
// CHECK-NEXT: %[[HIGH:.*]] = arith.shrui %[[WORD]], %[[DROPPED]] : i32
// CHECK-NEXT: %[[TRUNCATED:.*]] = arith.shli %[[HIGH]], %[[DROPPED]] : i32
// CHECK-NEXT: %[[FLOAT:.*]] = arith.uitofp %[[TRUNCATED]] {md.fixed_precision} : i32 to f32
// CHECK-NEXT: %[[SMALL:.*]] = arith.cmpi ult, %[[WORD]], %[[EXACT]] : i32
// CHECK-NEXT: %[[OFFSET:.*]] = arith.select %[[SMALL]], %[[HALF]], %[[ZERO]] {md.fixed_precision} : f32
// CHECK-NEXT: %[[SUM:.*]] = arith.addf %[[FLOAT]], %[[OFFSET]] {md.fixed_precision} : f32
// CHECK-NEXT: %{{.*}} = arith.mulf %[[SUM]], %[[SCALE]] {md.fixed_precision} : f32
// CHECK: math.log %{{.*}} {md.fixed_precision} : f32
// CHECK: math.sqrt %{{.*}} {md.fixed_precision} : f32
// CHECK: math.cos %{{.*}} {md.fixed_precision} : f32
// CHECK: math.sin %{{.*}} {md.fixed_precision} : f32
// CHECK: math.log %{{.*}} {md.fixed_precision} : f32
// CHECK-COUNT-3: arith.extf %{{.*}} : f32 to f64
// CHECK: vector.from_elements %{{.*}} : vector<3xf64>
// CHECK-NOT: math.log %{{.*}} : f64
