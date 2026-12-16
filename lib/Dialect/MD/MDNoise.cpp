// The normal deviates of the noise: Philox4x32-10 [Salmon2011] and the
// Box-Muller transform [BoxMuller1958], in binary64 or binary32
// (D[noise-f32]).

#include "mdir/Dialect/MD/MDNoise.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include <array>
#include <cstdint>

using namespace mlir;

namespace {

/// The four words of Philox4x32-10 on the counter (step, id, 2 << 24) and
/// the key `seed`, in the order of the rounds of [Salmon2011].
std::array<Value, 4> buildPhiloxWords(OpBuilder &builder, Location loc,
                                      Value step, Value seed, Value id) {
  auto integer = [&](uint32_t value) -> Value {
    return arith::ConstantIntOp::create(builder, loc,
                                        static_cast<int32_t>(value), 32);
  };
  Value bits = arith::ConstantIntOp::create(builder, loc, 32, 64);
  Value shifted = arith::ShRUIOp::create(builder, loc, step, bits);
  Value c0 = arith::TruncIOp::create(builder, loc, builder.getI32Type(), step);
  Value c1 =
      arith::TruncIOp::create(builder, loc, builder.getI32Type(), shifted);
  Value c3 = integer(2u << 24);
  Value ma = integer(0xD2511F53u), mb = integer(0xCD9E8D57u);
  // Capture the runtime key alongside the step when the kernel is outlined.
  Value highSeed = arith::ShRUIOp::create(builder, loc, seed, bits);
  Value key0 = arith::TruncIOp::create(builder, loc, builder.getI32Type(), seed);
  Value key1 =
      arith::TruncIOp::create(builder, loc, builder.getI32Type(), highSeed);
  Value c2 = id;
  for (int round = 0; round != 10; ++round) {
    if (round != 0) {
      key0 = arith::AddIOp::create(builder, loc, key0, integer(0x9E3779B9u));
      key1 = arith::AddIOp::create(builder, loc, key1, integer(0xBB67AE85u));
    }
    auto first = arith::MulUIExtendedOp::create(builder, loc, ma, c0);
    auto second = arith::MulUIExtendedOp::create(builder, loc, mb, c2);
    Value a = arith::XOrIOp::create(builder, loc, second.getHigh(), c1);
    Value b = arith::XOrIOp::create(builder, loc, a, key0);
    Value c = arith::XOrIOp::create(builder, loc, first.getHigh(), c3);
    Value d = arith::XOrIOp::create(builder, loc, c, key1);
    c0 = b;
    c1 = second.getLow();
    c2 = d;
    c3 = first.getLow();
  }
  return {c0, c1, c2, c3};
}

/// The Box-Muller transform in binary64 of the uniforms (k + 1/2) 2^-32.
Value buildDeviates64(OpBuilder &builder, Location loc,
                      const std::array<Value, 4> &words) {
  auto f64 = builder.getF64Type();
  auto vec = VectorType::get({3}, f64);
  auto real = [&](double value) -> Value {
    return arith::ConstantOp::create(builder, loc,
                                     builder.getF64FloatAttr(value));
  };
  auto mul = [&](Value a, Value b) -> Value {
    return arith::MulFOp::create(builder, loc, a, b);
  };
  auto add = [&](Value a, Value b) -> Value {
    return arith::AddFOp::create(builder, loc, a, b);
  };
  Value half = real(0.5), scale = real(0x1.0p-32), minusTwo = real(-2.0),
        twoPi = real(6.283185307179586);
  std::array<Value, 4> uniform;
  for (int word = 0; word != 4; ++word) {
    Value floating = arith::UIToFPOp::create(builder, loc, f64, words[word]);
    Value centered = add(floating, half);
    uniform[word] = mul(centered, scale);
  }
  std::array<Value, 2> cosines;
  Value sine;
  for (int pair = 0; pair != 2; ++pair) {
    Value logarithm = math::LogOp::create(builder, loc, uniform[2 * pair]);
    Value square = mul(minusTwo, logarithm);
    Value radius = math::SqrtOp::create(builder, loc, square);
    Value theta = mul(twoPi, uniform[2 * pair + 1]);
    Value cosine = math::CosOp::create(builder, loc, theta);
    cosines[pair] = mul(radius, cosine);
    if (pair == 0) {
      Value value = math::SinOp::create(builder, loc, theta);
      sine = mul(radius, value);
    }
  }
  return vector::FromElementsOp::create(
      builder, loc, vec, ValueRange{cosines[0], sine, cosines[1]});
}

/// The Box-Muller transform in binary32 (D[noise-f32]). A word k becomes
/// u = RD((k + 1/2) 2^-32), the binary64 uniform rounded toward zero to
/// binary32, computed exactly: below 2^23, (k + 1/2) has at most 24
/// significant bits; above, its rounding toward zero is k with all but its
/// 24 leading bits cleared. So 2^-33 <= u <= 1 - 2^-24: the smallest
/// uniform, and with it the largest radius, is that of binary64, and no
/// uniform rounds to 1. The floating-point operations keep their binary32
/// types through md-exec-assign-precision (kFixedPrecisionAttrName).
Value buildDeviates32(OpBuilder &builder, Location loc,
                      const std::array<Value, 4> &words) {
  auto f32 = builder.getF32Type();
  auto fixed = [&](Value value) {
    value.getDefiningOp()->setAttr(mdir::md::kFixedPrecisionAttrName,
                                   builder.getUnitAttr());
    return value;
  };
  auto real = [&](float value) -> Value {
    return fixed(arith::ConstantOp::create(builder, loc,
                                           builder.getF32FloatAttr(value)));
  };
  auto integer = [&](int32_t value) -> Value {
    return arith::ConstantIntOp::create(builder, loc, value, 32);
  };
  auto mul = [&](Value a, Value b) -> Value {
    return fixed(arith::MulFOp::create(builder, loc, a, b));
  };
  auto add = [&](Value a, Value b) -> Value {
    return fixed(arith::AddFOp::create(builder, loc, a, b));
  };
  Value half = real(0.5f), zero = real(0.0f), scale = real(0x1.0p-32f),
        minusTwo = real(-2.0f), twoPi = real(6.283185307179586f);
  Value eight = integer(8), none = integer(0), exact = integer(1 << 23);
  std::array<Value, 4> uniform;
  for (int word = 0; word != 4; ++word) {
    Value k = words[word];
    // The bits below the 24 leading ones: 8 - clz(k), if positive.
    Value leading = math::CountLeadingZerosOp::create(builder, loc, k);
    Value excess = arith::SubIOp::create(builder, loc, eight, leading);
    Value dropped = arith::MaxSIOp::create(builder, loc, excess, none);
    Value high = arith::ShRUIOp::create(builder, loc, k, dropped);
    Value truncated = arith::ShLIOp::create(builder, loc, high, dropped);
    Value floating =
        fixed(arith::UIToFPOp::create(builder, loc, f32, truncated));
    Value small = arith::CmpIOp::create(builder, loc,
                                        arith::CmpIPredicate::ult, k, exact);
    Value offset =
        fixed(arith::SelectOp::create(builder, loc, small, half, zero));
    uniform[word] = mul(add(floating, offset), scale);
  }
  std::array<Value, 2> cosines;
  Value sine;
  for (int pair = 0; pair != 2; ++pair) {
    Value logarithm =
        fixed(math::LogOp::create(builder, loc, uniform[2 * pair]));
    Value square = mul(minusTwo, logarithm);
    Value radius = fixed(math::SqrtOp::create(builder, loc, square));
    Value theta = mul(twoPi, uniform[2 * pair + 1]);
    Value cosine = fixed(math::CosOp::create(builder, loc, theta));
    cosines[pair] = mul(radius, cosine);
    if (pair == 0) {
      Value value = fixed(math::SinOp::create(builder, loc, theta));
      sine = mul(radius, value);
    }
  }
  // Widened exactly to the type of the kernel, which then multiplies them
  // by the width of the noise.
  auto f64 = builder.getF64Type();
  SmallVector<Value, 3> deviates;
  for (Value value : {cosines[0], sine, cosines[1]})
    deviates.push_back(arith::ExtFOp::create(builder, loc, f64, value));
  return vector::FromElementsOp::create(
      builder, loc, VectorType::get({3}, f64), deviates);
}

} // namespace

Value mdir::md::buildNormalDeviates(OpBuilder &builder, Location loc,
                                    Value step, Value seed, Value id,
                                    bool binary32) {
  std::array<Value, 4> words = buildPhiloxWords(builder, loc, step, seed, id);
  return binary32 ? buildDeviates32(builder, loc, words)
                  : buildDeviates64(builder, loc, words);
}
