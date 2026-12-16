// RUN: mdir-opt %s -split-input-file -verify-diagnostics
// md.fixed_precision marks an op whose type md-exec-assign-precision keeps
// (D[noise-f32]); the dialect accepts it as a unit attribute only.

func.func @unit(%x: f32) -> f32 {
  %y = math.log %x {md.fixed_precision} : f32
  return %y : f32
}

// -----

func.func @wrong_type(%x: f32) -> f32 {
  // expected-error@+1 {{expects 'md.fixed_precision' as a unit attribute}}
  %y = math.log %x {md.fixed_precision = true} : f32
  return %y : f32
}
