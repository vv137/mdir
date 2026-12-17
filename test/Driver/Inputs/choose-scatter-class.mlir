// Two reciprocal sums in f32 for device-policy.test: the grids of TYK2
// (70^3 = 343,000 points) and of JAC (54^3 = 157,464 points) at the default
// spacing (D[pme-tile-points-rtx4090]).
!vec = !md.field<@atoms, 3 x f32>
!real = !md.field<@atoms, f32>
!grid = !md.table<2, f32>
md.particle_set @atoms

func.func @tyk2(%x: !vec, %cell: !md.cell, %q: !real, %moduli: !grid)
    -> (f64, !vec) {
  %u, %w, %f = md_exec.reciprocal %x, %q, %cell, %moduli
      grid([70, 70, 70]) order(4) beta(3.0) coulomb(138.9)
      : !vec, !real, !grid -> f64, vector<9xf64>, !vec
  return %u, %f : f64, !vec
}

func.func @jac(%x: !vec, %cell: !md.cell, %q: !real, %moduli: !grid)
    -> (f64, !vec) {
  %u, %w, %f = md_exec.reciprocal %x, %q, %cell, %moduli
      grid([54, 54, 54]) order(4) beta(3.0) coulomb(138.9)
      : !vec, !real, !grid -> f64, vector<9xf64>, !vec
  return %u, %f : f64, !vec
}
