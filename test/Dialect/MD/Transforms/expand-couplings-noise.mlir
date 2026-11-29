// RUN: mdir-opt %s --dyn-expand-couplings | FileCheck %s

// dyn.noise expands to the text that the driver writes for the O step of
// Langevin dynamics (lib/Driver/NoiseIR.cpp). The CHECK lines match the
// operation order of the step program for examples/argon/argon.toml under
// LANGEVIN with a friction of 1/ps.

md.particle_set @atoms
md.potential @energy(%x: !md.field<@atoms, 3 x f64>, %cell: !md.cell) -> f64 {
  %u = arith.constant 0.0 : f64
  md.return %u : f64
}

dyn.program @step(%arg0: !md.field<@atoms, 3 x f64>, %arg1: !md.field<@atoms, 3 x f64>, %arg2: !md.field<@atoms, 3 x f64>, %arg3: !md.field<@atoms, f64>, %arg4: !md.cell, %arg5: f64, %arg6: i64, %arg7: !md.field<@atoms, i32>, %arg8: i64) -> (!md.field<@atoms, 3 x f64>, !md.field<@atoms, 3 x f64>, !md.field<@atoms, 3 x f64>) attributes {provides = ["thermostatting"], requires = ["temperature"]} {
  %cst = arith.constant 5.000000e-01 : f64
  %0 = arith.mulf %cst, %arg5 : f64
  %1 = dyn.kick %arg1, %arg2, %arg3, %0 : !md.field<@atoms, 3 x f64>
  %2 = dyn.drift %arg0, %1, %0 : !md.field<@atoms, 3 x f64>
  %3 = dyn.noise %1, %arg3, %arg6, %arg7, %arg8 {decay = 0.99501247919268231 : f64, spread = 0.12304325343822024 : f64} : !md.field<@atoms, 3 x f64>, !md.field<@atoms, i32>
  %4 = dyn.drift %2, %3, %0 : !md.field<@atoms, 3 x f64>
  %5 = md.evaluate @energy(%4, %arg4) request [forces] : (!md.field<@atoms, 3 x f64>, !md.cell) -> !md.field<@atoms, 3 x f64>
  %6 = dyn.kick %3, %5, %arg3, %0 : !md.field<@atoms, 3 x f64>
  dyn.return %4, %6, %5 : !md.field<@atoms, 3 x f64>, !md.field<@atoms, 3 x f64>, !md.field<@atoms, 3 x f64>
}

// CHECK-LABEL: dyn.program @step(%arg0: !md.field<@atoms, 3 x f64>, %arg1: !md.field<@atoms, 3 x f64>, %arg2: !md.field<@atoms, 3 x f64>, %arg3: !md.field<@atoms, f64>, %arg4: !md.cell, %arg5: f64, %arg6: i64, %arg7: !md.field<@atoms, i32>, %arg8: i64) -> (!md.field<@atoms, 3 x f64>, !md.field<@atoms, 3 x f64>, !md.field<@atoms, 3 x f64>) attributes {provides = ["thermostatting"], requires = ["temperature"]} {
// CHECK-NEXT: %cst = arith.constant 5.000000e-01 : f64
// CHECK-NEXT: %0 = arith.mulf %cst, %arg5 : f64
// CHECK-NEXT: %1 = dyn.kick %arg1, %arg2, %arg3, %0 : !md.field<@atoms, 3 x f64>
// CHECK-NEXT: %2 = dyn.drift %arg0, %1, %0 : !md.field<@atoms, 3 x f64>
// CHECK-NEXT: %3 = md.map_particles gather(%1, %arg3, %arg7 : !md.field<@atoms, 3 x f64>, !md.field<@atoms, f64>, !md.field<@atoms, i32>) {
// CHECK-NEXT: ^bb0(%[[VELOCITY:[^ ,:]+]]: vector<3xf64>, %[[MASS:[^ ,:]+]]: f64, %[[ID:[^ ,:]+]]: i32):
// CHECK-NEXT: %[[BITS:[^ ,:]+]] = arith.constant 32 : i64
// CHECK-NEXT: %[[HIGH_STEP:[^ ,:]+]] = arith.shrui %arg6, %[[BITS]] : i64
// CHECK-NEXT: %[[STEP_LO:[^ ,:]+]] = arith.trunci %arg6 : i64 to i32
// CHECK-NEXT: %[[STEP_HI:[^ ,:]+]] = arith.trunci %[[HIGH_STEP]] : i64 to i32
// CHECK-NEXT: %[[STREAM:[^ ,:]+]] = arith.constant 33554432 : i32
// CHECK-NEXT: %[[MUL_A:[^ ,:]+]] = arith.constant -766435501 : i32
// CHECK-NEXT: %[[MUL_B:[^ ,:]+]] = arith.constant -845247145 : i32
// CHECK-NEXT: %[[HIGH_SEED:[^ ,:]+]] = arith.shrui %arg8, %[[BITS]] : i64
// CHECK-NEXT: %[[KEY_LO0:[^ ,:]+]] = arith.trunci %arg8 : i64 to i32
// CHECK-NEXT: %[[KEY_HI0:[^ ,:]+]] = arith.trunci %[[HIGH_SEED]] : i64 to i32
// CHECK-NEXT: %[[A_LO0:[^ ,:]+]], %[[A_HI0:[^ ,:]+]] = arith.mului_extended %[[MUL_A]], %[[STEP_LO]] : i32
// CHECK-NEXT: %[[B_LO0:[^ ,:]+]], %[[B_HI0:[^ ,:]+]] = arith.mului_extended %[[MUL_B]], %[[ID]] : i32
// CHECK-NEXT: %[[XOR_B0:[^ ,:]+]] = arith.xori %[[B_HI0]], %[[STEP_HI]] : i32
// CHECK-NEXT: %[[C0_0:[^ ,:]+]] = arith.xori %[[XOR_B0]], %[[KEY_LO0]] : i32
// CHECK-NEXT: %[[XOR_A0:[^ ,:]+]] = arith.xori %[[A_HI0]], %[[STREAM]] : i32
// CHECK-NEXT: %[[C2_0:[^ ,:]+]] = arith.xori %[[XOR_A0]], %[[KEY_HI0]] : i32
// CHECK-NEXT: %[[BUMP_LO1:[^ ,:]+]] = arith.constant -1640531527 : i32
// CHECK-NEXT: %[[KEY_LO1:[^ ,:]+]] = arith.addi %[[KEY_LO0]], %[[BUMP_LO1]] : i32
// CHECK-NEXT: %[[BUMP_HI1:[^ ,:]+]] = arith.constant -1150833019 : i32
// CHECK-NEXT: %[[KEY_HI1:[^ ,:]+]] = arith.addi %[[KEY_HI0]], %[[BUMP_HI1]] : i32
// CHECK-NEXT: %[[A_LO1:[^ ,:]+]], %[[A_HI1:[^ ,:]+]] = arith.mului_extended %[[MUL_A]], %[[C0_0]] : i32
// CHECK-NEXT: %[[B_LO1:[^ ,:]+]], %[[B_HI1:[^ ,:]+]] = arith.mului_extended %[[MUL_B]], %[[C2_0]] : i32
// CHECK-NEXT: %[[XOR_B1:[^ ,:]+]] = arith.xori %[[B_HI1]], %[[B_LO0]] : i32
// CHECK-NEXT: %[[C0_1:[^ ,:]+]] = arith.xori %[[XOR_B1]], %[[KEY_LO1]] : i32
// CHECK-NEXT: %[[XOR_A1:[^ ,:]+]] = arith.xori %[[A_HI1]], %[[A_LO0]] : i32
// CHECK-NEXT: %[[C2_1:[^ ,:]+]] = arith.xori %[[XOR_A1]], %[[KEY_HI1]] : i32
// CHECK-NEXT: %[[BUMP_LO2:[^ ,:]+]] = arith.constant -1640531527 : i32
// CHECK-NEXT: %[[KEY_LO2:[^ ,:]+]] = arith.addi %[[KEY_LO1]], %[[BUMP_LO2]] : i32
// CHECK-NEXT: %[[BUMP_HI2:[^ ,:]+]] = arith.constant -1150833019 : i32
// CHECK-NEXT: %[[KEY_HI2:[^ ,:]+]] = arith.addi %[[KEY_HI1]], %[[BUMP_HI2]] : i32
// CHECK-NEXT: %[[A_LO2:[^ ,:]+]], %[[A_HI2:[^ ,:]+]] = arith.mului_extended %[[MUL_A]], %[[C0_1]] : i32
// CHECK-NEXT: %[[B_LO2:[^ ,:]+]], %[[B_HI2:[^ ,:]+]] = arith.mului_extended %[[MUL_B]], %[[C2_1]] : i32
// CHECK-NEXT: %[[XOR_B2:[^ ,:]+]] = arith.xori %[[B_HI2]], %[[B_LO1]] : i32
// CHECK-NEXT: %[[C0_2:[^ ,:]+]] = arith.xori %[[XOR_B2]], %[[KEY_LO2]] : i32
// CHECK-NEXT: %[[XOR_A2:[^ ,:]+]] = arith.xori %[[A_HI2]], %[[A_LO1]] : i32
// CHECK-NEXT: %[[C2_2:[^ ,:]+]] = arith.xori %[[XOR_A2]], %[[KEY_HI2]] : i32
// CHECK-NEXT: %[[BUMP_LO3:[^ ,:]+]] = arith.constant -1640531527 : i32
// CHECK-NEXT: %[[KEY_LO3:[^ ,:]+]] = arith.addi %[[KEY_LO2]], %[[BUMP_LO3]] : i32
// CHECK-NEXT: %[[BUMP_HI3:[^ ,:]+]] = arith.constant -1150833019 : i32
// CHECK-NEXT: %[[KEY_HI3:[^ ,:]+]] = arith.addi %[[KEY_HI2]], %[[BUMP_HI3]] : i32
// CHECK-NEXT: %[[A_LO3:[^ ,:]+]], %[[A_HI3:[^ ,:]+]] = arith.mului_extended %[[MUL_A]], %[[C0_2]] : i32
// CHECK-NEXT: %[[B_LO3:[^ ,:]+]], %[[B_HI3:[^ ,:]+]] = arith.mului_extended %[[MUL_B]], %[[C2_2]] : i32
// CHECK-NEXT: %[[XOR_B3:[^ ,:]+]] = arith.xori %[[B_HI3]], %[[B_LO2]] : i32
// CHECK-NEXT: %[[C0_3:[^ ,:]+]] = arith.xori %[[XOR_B3]], %[[KEY_LO3]] : i32
// CHECK-NEXT: %[[XOR_A3:[^ ,:]+]] = arith.xori %[[A_HI3]], %[[A_LO2]] : i32
// CHECK-NEXT: %[[C2_3:[^ ,:]+]] = arith.xori %[[XOR_A3]], %[[KEY_HI3]] : i32
// CHECK-NEXT: %[[BUMP_LO4:[^ ,:]+]] = arith.constant -1640531527 : i32
// CHECK-NEXT: %[[KEY_LO4:[^ ,:]+]] = arith.addi %[[KEY_LO3]], %[[BUMP_LO4]] : i32
// CHECK-NEXT: %[[BUMP_HI4:[^ ,:]+]] = arith.constant -1150833019 : i32
// CHECK-NEXT: %[[KEY_HI4:[^ ,:]+]] = arith.addi %[[KEY_HI3]], %[[BUMP_HI4]] : i32
// CHECK-NEXT: %[[A_LO4:[^ ,:]+]], %[[A_HI4:[^ ,:]+]] = arith.mului_extended %[[MUL_A]], %[[C0_3]] : i32
// CHECK-NEXT: %[[B_LO4:[^ ,:]+]], %[[B_HI4:[^ ,:]+]] = arith.mului_extended %[[MUL_B]], %[[C2_3]] : i32
// CHECK-NEXT: %[[XOR_B4:[^ ,:]+]] = arith.xori %[[B_HI4]], %[[B_LO3]] : i32
// CHECK-NEXT: %[[C0_4:[^ ,:]+]] = arith.xori %[[XOR_B4]], %[[KEY_LO4]] : i32
// CHECK-NEXT: %[[XOR_A4:[^ ,:]+]] = arith.xori %[[A_HI4]], %[[A_LO3]] : i32
// CHECK-NEXT: %[[C2_4:[^ ,:]+]] = arith.xori %[[XOR_A4]], %[[KEY_HI4]] : i32
// CHECK-NEXT: %[[BUMP_LO5:[^ ,:]+]] = arith.constant -1640531527 : i32
// CHECK-NEXT: %[[KEY_LO5:[^ ,:]+]] = arith.addi %[[KEY_LO4]], %[[BUMP_LO5]] : i32
// CHECK-NEXT: %[[BUMP_HI5:[^ ,:]+]] = arith.constant -1150833019 : i32
// CHECK-NEXT: %[[KEY_HI5:[^ ,:]+]] = arith.addi %[[KEY_HI4]], %[[BUMP_HI5]] : i32
// CHECK-NEXT: %[[A_LO5:[^ ,:]+]], %[[A_HI5:[^ ,:]+]] = arith.mului_extended %[[MUL_A]], %[[C0_4]] : i32
// CHECK-NEXT: %[[B_LO5:[^ ,:]+]], %[[B_HI5:[^ ,:]+]] = arith.mului_extended %[[MUL_B]], %[[C2_4]] : i32
// CHECK-NEXT: %[[XOR_B5:[^ ,:]+]] = arith.xori %[[B_HI5]], %[[B_LO4]] : i32
// CHECK-NEXT: %[[C0_5:[^ ,:]+]] = arith.xori %[[XOR_B5]], %[[KEY_LO5]] : i32
// CHECK-NEXT: %[[XOR_A5:[^ ,:]+]] = arith.xori %[[A_HI5]], %[[A_LO4]] : i32
// CHECK-NEXT: %[[C2_5:[^ ,:]+]] = arith.xori %[[XOR_A5]], %[[KEY_HI5]] : i32
// CHECK-NEXT: %[[BUMP_LO6:[^ ,:]+]] = arith.constant -1640531527 : i32
// CHECK-NEXT: %[[KEY_LO6:[^ ,:]+]] = arith.addi %[[KEY_LO5]], %[[BUMP_LO6]] : i32
// CHECK-NEXT: %[[BUMP_HI6:[^ ,:]+]] = arith.constant -1150833019 : i32
// CHECK-NEXT: %[[KEY_HI6:[^ ,:]+]] = arith.addi %[[KEY_HI5]], %[[BUMP_HI6]] : i32
// CHECK-NEXT: %[[A_LO6:[^ ,:]+]], %[[A_HI6:[^ ,:]+]] = arith.mului_extended %[[MUL_A]], %[[C0_5]] : i32
// CHECK-NEXT: %[[B_LO6:[^ ,:]+]], %[[B_HI6:[^ ,:]+]] = arith.mului_extended %[[MUL_B]], %[[C2_5]] : i32
// CHECK-NEXT: %[[XOR_B6:[^ ,:]+]] = arith.xori %[[B_HI6]], %[[B_LO5]] : i32
// CHECK-NEXT: %[[C0_6:[^ ,:]+]] = arith.xori %[[XOR_B6]], %[[KEY_LO6]] : i32
// CHECK-NEXT: %[[XOR_A6:[^ ,:]+]] = arith.xori %[[A_HI6]], %[[A_LO5]] : i32
// CHECK-NEXT: %[[C2_6:[^ ,:]+]] = arith.xori %[[XOR_A6]], %[[KEY_HI6]] : i32
// CHECK-NEXT: %[[BUMP_LO7:[^ ,:]+]] = arith.constant -1640531527 : i32
// CHECK-NEXT: %[[KEY_LO7:[^ ,:]+]] = arith.addi %[[KEY_LO6]], %[[BUMP_LO7]] : i32
// CHECK-NEXT: %[[BUMP_HI7:[^ ,:]+]] = arith.constant -1150833019 : i32
// CHECK-NEXT: %[[KEY_HI7:[^ ,:]+]] = arith.addi %[[KEY_HI6]], %[[BUMP_HI7]] : i32
// CHECK-NEXT: %[[A_LO7:[^ ,:]+]], %[[A_HI7:[^ ,:]+]] = arith.mului_extended %[[MUL_A]], %[[C0_6]] : i32
// CHECK-NEXT: %[[B_LO7:[^ ,:]+]], %[[B_HI7:[^ ,:]+]] = arith.mului_extended %[[MUL_B]], %[[C2_6]] : i32
// CHECK-NEXT: %[[XOR_B7:[^ ,:]+]] = arith.xori %[[B_HI7]], %[[B_LO6]] : i32
// CHECK-NEXT: %[[C0_7:[^ ,:]+]] = arith.xori %[[XOR_B7]], %[[KEY_LO7]] : i32
// CHECK-NEXT: %[[XOR_A7:[^ ,:]+]] = arith.xori %[[A_HI7]], %[[A_LO6]] : i32
// CHECK-NEXT: %[[C2_7:[^ ,:]+]] = arith.xori %[[XOR_A7]], %[[KEY_HI7]] : i32
// CHECK-NEXT: %[[BUMP_LO8:[^ ,:]+]] = arith.constant -1640531527 : i32
// CHECK-NEXT: %[[KEY_LO8:[^ ,:]+]] = arith.addi %[[KEY_LO7]], %[[BUMP_LO8]] : i32
// CHECK-NEXT: %[[BUMP_HI8:[^ ,:]+]] = arith.constant -1150833019 : i32
// CHECK-NEXT: %[[KEY_HI8:[^ ,:]+]] = arith.addi %[[KEY_HI7]], %[[BUMP_HI8]] : i32
// CHECK-NEXT: %[[A_LO8:[^ ,:]+]], %[[A_HI8:[^ ,:]+]] = arith.mului_extended %[[MUL_A]], %[[C0_7]] : i32
// CHECK-NEXT: %[[B_LO8:[^ ,:]+]], %[[B_HI8:[^ ,:]+]] = arith.mului_extended %[[MUL_B]], %[[C2_7]] : i32
// CHECK-NEXT: %[[XOR_B8:[^ ,:]+]] = arith.xori %[[B_HI8]], %[[B_LO7]] : i32
// CHECK-NEXT: %[[C0_8:[^ ,:]+]] = arith.xori %[[XOR_B8]], %[[KEY_LO8]] : i32
// CHECK-NEXT: %[[XOR_A8:[^ ,:]+]] = arith.xori %[[A_HI8]], %[[A_LO7]] : i32
// CHECK-NEXT: %[[C2_8:[^ ,:]+]] = arith.xori %[[XOR_A8]], %[[KEY_HI8]] : i32
// CHECK-NEXT: %[[BUMP_LO9:[^ ,:]+]] = arith.constant -1640531527 : i32
// CHECK-NEXT: %[[KEY_LO9:[^ ,:]+]] = arith.addi %[[KEY_LO8]], %[[BUMP_LO9]] : i32
// CHECK-NEXT: %[[BUMP_HI9:[^ ,:]+]] = arith.constant -1150833019 : i32
// CHECK-NEXT: %[[KEY_HI9:[^ ,:]+]] = arith.addi %[[KEY_HI8]], %[[BUMP_HI9]] : i32
// CHECK-NEXT: %[[A_LO9:[^ ,:]+]], %[[A_HI9:[^ ,:]+]] = arith.mului_extended %[[MUL_A]], %[[C0_8]] : i32
// CHECK-NEXT: %[[B_LO9:[^ ,:]+]], %[[B_HI9:[^ ,:]+]] = arith.mului_extended %[[MUL_B]], %[[C2_8]] : i32
// CHECK-NEXT: %[[XOR_B9:[^ ,:]+]] = arith.xori %[[B_HI9]], %[[B_LO8]] : i32
// CHECK-NEXT: %[[C0_9:[^ ,:]+]] = arith.xori %[[XOR_B9]], %[[KEY_LO9]] : i32
// CHECK-NEXT: %[[XOR_A9:[^ ,:]+]] = arith.xori %[[A_HI9]], %[[A_LO8]] : i32
// CHECK-NEXT: %[[C2_9:[^ ,:]+]] = arith.xori %[[XOR_A9]], %[[KEY_HI9]] : i32
// CHECK-NEXT: %[[HALF:[^ ,:]+]] = arith.constant 5.000000e-01 : f64
// CHECK-NEXT: %[[UNIT:[^ ,:]+]] = arith.constant 2.3283064365386963E-10 : f64
// CHECK-NEXT: %[[MINUS_TWO:[^ ,:]+]] = arith.constant -2.000000e+00 : f64
// CHECK-NEXT: %[[TWO_PI:[^ ,:]+]] = arith.constant 6.2831853071795862 : f64
// CHECK-NEXT: %[[FLOAT0:[^ ,:]+]] = arith.uitofp %[[C0_9]] : i32 to f64
// CHECK-NEXT: %[[CENTER0:[^ ,:]+]] = arith.addf %[[FLOAT0]], %[[HALF]] : f64
// CHECK-NEXT: %[[UNIFORM0:[^ ,:]+]] = arith.mulf %[[CENTER0]], %[[UNIT]] : f64
// CHECK-NEXT: %[[FLOAT1:[^ ,:]+]] = arith.uitofp %[[B_LO9]] : i32 to f64
// CHECK-NEXT: %[[CENTER1:[^ ,:]+]] = arith.addf %[[FLOAT1]], %[[HALF]] : f64
// CHECK-NEXT: %[[UNIFORM1:[^ ,:]+]] = arith.mulf %[[CENTER1]], %[[UNIT]] : f64
// CHECK-NEXT: %[[FLOAT2:[^ ,:]+]] = arith.uitofp %[[C2_9]] : i32 to f64
// CHECK-NEXT: %[[CENTER2:[^ ,:]+]] = arith.addf %[[FLOAT2]], %[[HALF]] : f64
// CHECK-NEXT: %[[UNIFORM2:[^ ,:]+]] = arith.mulf %[[CENTER2]], %[[UNIT]] : f64
// CHECK-NEXT: %[[FLOAT3:[^ ,:]+]] = arith.uitofp %[[A_LO9]] : i32 to f64
// CHECK-NEXT: %[[CENTER3:[^ ,:]+]] = arith.addf %[[FLOAT3]], %[[HALF]] : f64
// CHECK-NEXT: %[[UNIFORM3:[^ ,:]+]] = arith.mulf %[[CENTER3]], %[[UNIT]] : f64
// CHECK-NEXT: %[[LOG0:[^ ,:]+]] = math.log %[[UNIFORM0]] : f64
// CHECK-NEXT: %[[SQUARE0:[^ ,:]+]] = arith.mulf %[[MINUS_TWO]], %[[LOG0]] : f64
// CHECK-NEXT: %[[RADIUS0:[^ ,:]+]] = math.sqrt %[[SQUARE0]] : f64
// CHECK-NEXT: %[[THETA0:[^ ,:]+]] = arith.mulf %[[TWO_PI]], %[[UNIFORM1]] : f64
// CHECK-NEXT: %[[COS0:[^ ,:]+]] = math.cos %[[THETA0]] : f64
// CHECK-NEXT: %[[NORMAL0:[^ ,:]+]] = arith.mulf %[[RADIUS0]], %[[COS0]] : f64
// CHECK-NEXT: %[[SIN0:[^ ,:]+]] = math.sin %[[THETA0]] : f64
// CHECK-NEXT: %[[NORMAL1:[^ ,:]+]] = arith.mulf %[[RADIUS0]], %[[SIN0]] : f64
// CHECK-NEXT: %[[LOG1:[^ ,:]+]] = math.log %[[UNIFORM2]] : f64
// CHECK-NEXT: %[[SQUARE1:[^ ,:]+]] = arith.mulf %[[MINUS_TWO]], %[[LOG1]] : f64
// CHECK-NEXT: %[[RADIUS1:[^ ,:]+]] = math.sqrt %[[SQUARE1]] : f64
// CHECK-NEXT: %[[THETA1:[^ ,:]+]] = arith.mulf %[[TWO_PI]], %[[UNIFORM3]] : f64
// CHECK-NEXT: %[[COS1:[^ ,:]+]] = math.cos %[[THETA1]] : f64
// CHECK-NEXT: %[[NORMAL2:[^ ,:]+]] = arith.mulf %[[RADIUS1]], %[[COS1]] : f64
// CHECK-NEXT: %[[NOISE:[^ ,:]+]] = vector.from_elements %[[NORMAL0]], %[[NORMAL1]], %[[NORMAL2]] : vector<3xf64>
// CHECK-NEXT: %[[ZERO:[^ ,:]+]] = arith.constant 0.000000e+00 : f64
// CHECK-NEXT: %[[MASSIVE:[^ ,:]+]] = arith.cmpf ogt, %[[MASS]], %[[ZERO]] : f64
// CHECK-NEXT: %[[ONE:[^ ,:]+]] = arith.constant 1.000000e+00 : f64
// CHECK-NEXT: %[[SAFE_MASS:[^ ,:]+]] = arith.select %[[MASSIVE]], %[[MASS]], %[[ONE]] : f64
// CHECK-NEXT: %[[SPREAD:[^ ,:]+]] = arith.constant 0.12304325343822024 : f64
// CHECK-NEXT: %[[ROOT:[^ ,:]+]] = math.sqrt %[[SAFE_MASS]] : f64
// CHECK-NEXT: %[[SIGMA:[^ ,:]+]] = arith.divf %[[SPREAD]], %[[ROOT]] : f64
// CHECK-NEXT: %[[BROADCAST:[^ ,:]+]] = vector.broadcast %[[SIGMA]] : f64 to vector<3xf64>
// CHECK-NEXT: %[[KICK:[^ ,:]+]] = arith.mulf %[[BROADCAST]], %[[NOISE]] : vector<3xf64>
// CHECK-NEXT: %[[DAMPING:[^ ,:]+]] = arith.constant dense<0.99501247919268231> : vector<3xf64>
// CHECK-NEXT: %[[DAMPED:[^ ,:]+]] = arith.mulf %[[DAMPING]], %[[VELOCITY]] : vector<3xf64>
// CHECK-NEXT: %[[UPDATED:[^ ,:]+]] = arith.addf %[[DAMPED]], %[[KICK]] : vector<3xf64>
// CHECK-NEXT: %[[RESULT:[^ ,:]+]] = arith.select %[[MASSIVE]], %[[UPDATED]], %[[VELOCITY]] : vector<3xf64>
// CHECK-NEXT: md.yield %[[RESULT]] : vector<3xf64>
// CHECK-NEXT: } : !md.field<@atoms, 3 x f64>
// CHECK-NEXT: %4 = dyn.drift %2, %3, %0 : !md.field<@atoms, 3 x f64>
// CHECK-NEXT: %5 = md.evaluate @energy(%4, %arg4) request [forces] : (!md.field<@atoms, 3 x f64>, !md.cell) -> !md.field<@atoms, 3 x f64>
// CHECK-NEXT: %6 = dyn.kick %3, %5, %arg3, %0 : !md.field<@atoms, 3 x f64>
// CHECK-NEXT: dyn.return %4, %6, %5 : !md.field<@atoms, 3 x f64>, !md.field<@atoms, 3 x f64>, !md.field<@atoms, 3 x f64>
// CHECK-NEXT: }
