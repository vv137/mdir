// The O step of Langevin dynamics and the drift of Brownian dynamics; the
// normal deviates are those of mdir/Dialect/MD/MDNoise.h.
#include "NoiseIR.h"
#include "mdir/Dialect/MD/MDNoise.h"
#include "mdir/Dialect/MD/MDOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "llvm/ADT/SmallVector.h"

using namespace mlir;
using namespace mdir::driver::builder;

Value mdir::driver::builder::buildNormals(OpBuilder &builder,
                                          const NoiseIRInputs &in,
                                          bool binary32) {
  auto loc = builder.getUnknownLoc();
  auto map = mdir::md::MapParticlesOp::create(
      builder, loc, in.velocities.getType(), ValueRange{in.ids});
  OpBuilder::InsertionGuard guard(builder);
  auto args = builder.createBlock(&map.getKernel(), {},
                                  {builder.getI32Type()}, {loc})->getArguments();
  Value normal = mdir::md::buildNormalDeviates(builder, loc, in.step, in.seed,
                                               args[0], binary32);
  mdir::md::YieldOp::create(builder, loc, ValueRange{normal});
  return map.getResult();
}

Value mdir::driver::builder::buildNoise(OpBuilder &builder,
                                        const NoiseIRInputs &in,
                                        const NoiseIRConfig &config,
                                        Value normals) {
  auto loc = builder.getUnknownLoc();
  auto f64 = builder.getF64Type();
  auto vec = VectorType::get({3}, f64);
  SmallVector<Value, 3> operands{in.velocities, in.masses,
                                 normals ? normals : in.ids};
  auto map = mdir::md::MapParticlesOp::create(
      builder, loc, in.velocities.getType(), operands);
  {
    OpBuilder::InsertionGuard guard(builder);
    Type third = normals ? Type(vec) : Type(builder.getI32Type());
    auto args = builder.createBlock(&map.getKernel(), {},
                                      {vec, f64, third},
                                      {loc, loc, loc})->getArguments();
    auto real = [&](double value) -> Value {
      return arith::ConstantOp::create(builder, loc, builder.getF64FloatAttr(value));
    };
    auto mul = [&](Value a, Value b) -> Value {
      return arith::MulFOp::create(builder, loc, a, b);
    };
    auto add = [&](Value a, Value b) -> Value {
      return arith::AddFOp::create(builder, loc, a, b);
    };
    Value noise = normals ? args[2]
                          : mdir::md::buildNormalDeviates(
                                builder, loc, in.step, in.seed, args[2],
                                config.binary32);
    Value zero = real(0.0);
    Value massive = arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::OGT,
                                          args[1], zero);
    Value one = real(1.0);
    Value safe = arith::SelectOp::create(builder, loc, massive, args[1], one);
    Value spread = real(config.spread);
    Value root = math::SqrtOp::create(builder, loc, safe);
    Value sigma = arith::DivFOp::create(builder, loc, spread, root);
    Value broadcast = vector::BroadcastOp::create(builder, loc, vec, sigma);
    Value kick = mul(broadcast, noise);
    Value damping = arith::ConstantOp::create(
        builder, loc, DenseElementsAttr::get(vec, config.damping));
    Value damped = mul(damping, args[0]);
    Value updated = add(damped, kick);
    Value result = arith::SelectOp::create(builder, loc, massive, updated, args[0]);
    mdir::md::YieldOp::create(builder, loc, ValueRange{result});
  }
  return map.getResult();
}

Value mdir::driver::builder::buildBrownianDrift(
    OpBuilder &builder, Value forces, Value masses, double gamma) {
  auto loc = builder.getUnknownLoc();
  auto f64 = builder.getF64Type();
  auto vec = VectorType::get({3}, f64);
  auto map = mdir::md::MapParticlesOp::create(
      builder, loc, forces.getType(), ValueRange{forces, masses});
  {
    OpBuilder::InsertionGuard guard(builder);
    auto args = builder.createBlock(&map.getKernel(), {}, {vec, f64},
                                      {loc, loc})->getArguments();
    auto real = [&](double value) -> Value {
      return arith::ConstantOp::create(builder, loc, builder.getF64FloatAttr(value));
    };
    Value zero = real(0.0);
    Value massive = arith::CmpFOp::create(builder, loc, arith::CmpFPredicate::OGT,
                                          args[1], zero);
    Value one = real(1.0);
    Value safe = arith::SelectOp::create(builder, loc, massive, args[1], one);
    Value friction = real(gamma);
    Value mass = arith::MulFOp::create(builder, loc, safe, friction);
    Value broadcast = vector::BroadcastOp::create(builder, loc, vec, mass);
    Value drift = arith::DivFOp::create(builder, loc, args[0], broadcast);
    Value still = arith::ConstantOp::create(builder, loc, DenseElementsAttr::get(vec, 0.0));
    Value result = arith::SelectOp::create(builder, loc, massive, drift, still);
    mdir::md::YieldOp::create(builder, loc, ValueRange{result});
  }
  return map.getResult();
}
