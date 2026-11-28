!nl = !mdrt.neighbors<@atoms, directed, minimum, masked, stable(owner, search)>
memref.global "private" constant @spring : memref<1x1xf32> = dense<1.0>

func.func private @pair(%nl: !nl, %x: memref<?x3xf64>, %box: !md.cell,
                        %q_host: memref<64xf32>, %q: memref<64xf32, 1>,
                        %f: memref<?x3xf32>) {
  gpu.memcpy %q, %q_host : memref<64xf32, 1>, memref<64xf32>
  %q_field = memref.cast %q : memref<64xf32, 1> to memref<?xf32, 1>
  %table = memref.get_global @spring : memref<1x1xf32>
  %built = md_exec.refresh_neighbors %nl, %x, %box cutoff(1.0) skin(0.0) cell_width(1.0) policy(always) : !nl, memref<?x3xf64>
  %zero = arith.constant dense<0.0> : vector<9xf64>
  %virial = md_exec.pair_for %built, %x, %box ins(%q_field : memref<?xf32, 1>)
      outs(%f : memref<?x3xf32>) reduce(%zero : vector<9xf64>)
      cutoff(1.0) weights [0.5] exchange [antisymmetric, symmetric] policy(directed, owner_only) {
  ^bb0(%r2: f32, %d: vector<3xf32>, %qa: f32, %qb: f32):
    %i = arith.constant 0 : index
    %k = memref.load %table[%i, %i] : memref<1x1xf32>
    %qq = arith.mulf %qa, %qb : f32
    %s = arith.mulf %qq, %k : f32
    %scale = vector.broadcast %s : f32 to vector<3xf32>
    %force = arith.mulf %d, %scale : vector<3xf32>
    %tensor = arith.constant dense<0.0> : vector<9xf64>
    md_exec.yield %force, %tensor : vector<3xf32>, vector<9xf64>
  } : !nl, memref<?x3xf64> -> vector<9xf64>
  return
}
