// The md dialect: particles, fields, relations, and potentials.
//
// See docs/ops.md for the specification.

#ifndef MDIR_DIALECT_MD_MDDIALECT_TD
#define MDIR_DIALECT_MD_MDDIALECT_TD

include "mlir/IR/OpBase.td"

def MD_Dialect : Dialect {
  let name = "md";
  let summary = "Particles, fields, relations, and potentials.";
  let description = [{
    The `md` dialect expresses what is computed in a molecular dynamics
    simulation. It has a generic relational core (particle sets, per-particle
    fields, relations, and reductions over them) and functions built from
    that core, of which a potential energy function is one kind.

    All ops are pure. Nothing in this dialect says how or where a computation
    is carried out.

    The transient `md.stage_rows` attribute on a batched function retains
    its checked leading row count after the function's tensors become
    buffers (D351).
    The transient `md.stage_body` unit attribute on a function records that
    its batched tensor body was checked before device buffer lowering. The
    dialect verifies the attribute's type and carrier.
    The `md.fixed_precision` unit attribute on an arithmetic or math op
    keeps its floating-point type through `md-exec-assign-precision`: the
    binary32 normal deviates of the noise in mixed precision (D[noise-f32]).
    The dialect verifies that it is a unit attribute.
  }];
  let cppNamespace = "::mdir::md";

  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 1;
  let hasOperationAttrVerify = 1;
  let extraClassDeclaration = [{
    void registerTypes();
    void registerAttributes();
  }];
}

class MD_Op<string mnemonic, list<Trait> traits = []>
    : Op<MD_Dialect, mnemonic, traits>;

#endif // MDIR_DIALECT_MD_MDDIALECT_TD
