//===- LowerLinalg.cpp - linalg on DRAM -> tiled npu code --------*- C++ -*-===//
#include "npu/NpuOps.h"
#include "npu/Passes.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"

namespace mlir::npu {
#define GEN_PASS_DEF_NPULOWERLINALG
#include "npu/Passes.h.inc"
} // namespace mlir::npu

using namespace mlir;
using namespace mlir::npu;

namespace {

/// Largest divisor of `dim` that is <= `want`.
int64_t pickTile(int64_t dim, int64_t want) {
  for (int64_t t = std::min(want, dim); t > 1; --t)
    if (dim % t == 0)
      return t;
  return 1;
}

int64_t elemBytes(Type t) {
  return (t.getIntOrFloatBitWidth() + 7) / 8;
}

bool isDramStatic(Value v) {
  auto t = dyn_cast<MemRefType>(v.getType());
  return t && !isSram(t) && t.hasStaticShape();
}

/// Small helper that owns the builder and emits npu building blocks.
struct Emitter {
  OpBuilder &b;
  Location loc;

  Value idx(int64_t v) { return arith::ConstantIndexOp::create(b, loc, v); }

  Value sram(ArrayRef<int64_t> shape, Type elem) {
    auto type = MemRefType::get(shape, elem, MemRefLayoutAttrInterface{},
                                b.getI64IntegerAttr(kSramMemorySpace));
    return memref::AllocOp::create(b, loc, type);
  }

  /// subview of `src` at `offsets` (one per dim) with `sizes`, unit strides.
  Value sub(Value src, ArrayRef<OpFoldResult> offsets, ArrayRef<int64_t> sizes) {
    SmallVector<OpFoldResult> sz, st;
    for (int64_t s : sizes) {
      sz.push_back(b.getIndexAttr(s));
      st.push_back(b.getIndexAttr(1));
    }
    return memref::SubViewOp::create(b, loc, src, offsets, sz, st);
  }

  Value dma(Value src, Value dst) {
    return DmaStartOp::create(b, loc, npu::TokenType::get(b.getContext()), src, dst)
        .getToken();
  }
  void wait(ValueRange tokens) { WaitOp::create(b, loc, tokens); }

  void matmul(Value a, Value bb, Value acc) {
    auto op = MatmulOp::create(b, loc, a, bb, acc);
    op.setAccumulate(true);
  }

  /// npu.ewise that fills `buf` with the scalar `value` (defined outside).
  void fill(Value buf, Value value) {
    auto type = cast<MemRefType>(buf.getType());
    auto map = AffineMap::getMultiDimIdentityMap(type.getRank(), b.getContext());
    auto ew = EwiseOp::create(b, loc, ValueRange{}, ValueRange{buf},
                              b.getAffineMapArrayAttr({map}));
    OpBuilder::InsertionGuard guard(b);
    Block *blk = b.createBlock(&ew.getBody(), {}, {type.getElementType()}, {loc});
    b.setInsertionPointToStart(blk);
    YieldOp::create(b, loc, ValueRange{value});
  }
};

class NpuLowerLinalg : public npu::impl::NpuLowerLinalgBase<NpuLowerLinalg> {
public:
  using Base::Base;
  void runOnOperation() override;

private:
  int counter = 0;
  std::string nameOf(Operation *op, StringRef kind) {
    if (auto n = op->getAttrOfType<StringAttr>("npu.name"))
      return n.str();
    return (kind + "_" + Twine(counter++)).str();
  }
  LogicalResult lowerMatmul(linalg::MatmulOp op);
  LogicalResult lowerElementwise(Operation *op, ValueRange ins, ValueRange outs,
                                 ArrayRef<AffineMap> maps, Region *body,
                                 Value fillValue);
};

LogicalResult NpuLowerLinalg::lowerMatmul(linalg::MatmulOp op) {
  Value A = op.getDpsInputs()[0], B = op.getDpsInputs()[1];
  Value C = op.getDpsInits()[0];
  if (!isDramStatic(A) || !isDramStatic(B) || !isDramStatic(C))
    return op.emitError("npu: matmul operands must be static DRAM memrefs");
  MLIRContext *ctx = op.getContext();
  AffineExpr m, n, k;
  bindDims(ctx, m, n, k);
  auto maps = op.getIndexingMapsArray();
  if (maps.size() != 3 || maps[0] != AffineMap::get(3, 0, {m, k}, ctx) ||
      maps[1] != AffineMap::get(3, 0, {k, n}, ctx) ||
      maps[2] != AffineMap::get(3, 0, {m, n}, ctx))
    return op.emitError("npu: only plain (non-transposed) linalg.matmul");

  auto aT = cast<MemRefType>(A.getType()), bT = cast<MemRefType>(B.getType()),
       cT = cast<MemRefType>(C.getType());
  int64_t M = aT.getDimSize(0), K = aT.getDimSize(1), N = bT.getDimSize(1);
  int64_t tm = pickTile(M, tileM), tn = pickTile(N, tileN), tk = pickTile(K, tileK);
  int64_t nk = K / tk;
  std::string name = nameOf(op, "matmul");

  // A zero fill of C right before the matmul -> zero the SRAM accumulator.
  bool zeroInit = false;
  if (auto fill = dyn_cast_or_null<linalg::FillOp>(op->getPrevNode()))
    if (fill.getDpsInits()[0] == C &&
        (matchPattern(fill.getDpsInputs()[0], m_AnyZeroFloat()) ||
         matchPattern(fill.getDpsInputs()[0], m_Zero()))) {
      zeroInit = true;
      fill.erase();
    }

  OpBuilder b(op);
  Emitter e{b, op.getLoc()};
  Location loc = op.getLoc();
  Value acc = e.sram({tm, tn}, cT.getElementType());
  int nbuf = (doubleBuffer && nk >= 2) ? 2 : 1;
  SmallVector<Value> aBuf, bBuf;
  for (int i = 0; i < nbuf; ++i) {
    aBuf.push_back(e.sram({tm, tk}, aT.getElementType()));
    bBuf.push_back(e.sram({tk, tn}, bT.getElementType()));
  }
  Value zeroScalar;
  if (zeroInit)
    zeroScalar = arith::ConstantOp::create(
        b, loc, cast<TypedAttr>(b.getZeroAttr(cT.getElementType())));

  Value c0 = e.idx(0), cTk = e.idx(tk);
  Value mEnd = e.idx(fault == "tile-bound" ? M - tm : M);
  scf::ForOp::create(
      b, loc, c0, mEnd, e.idx(tm), ValueRange{},
      [&](OpBuilder &b, Location loc, Value mi, ValueRange) {
        scf::ForOp::create(
            b, loc, c0, e.idx(N), e.idx(tn), ValueRange{},
            [&](OpBuilder &b, Location loc, Value ni, ValueRange) {
              Emitter e{b, loc};
              Value cSub = e.sub(C, {mi, ni}, {tm, tn});
              if (zeroInit) {
                e.fill(acc, zeroScalar);
              } else {
                e.wait(e.dma(cSub, acc));
              }
              auto aSub = [&](Value ki) { return e.sub(A, {mi, ki}, {tm, tk}); };
              auto bSub = [&](Value ki) { return e.sub(B, {ki, ni}, {tk, tn}); };

              if (nbuf == 1) {
                scf::ForOp::create(
                    b, loc, c0, e.idx(K), cTk, ValueRange{},
                    [&](OpBuilder &b, Location loc, Value ki, ValueRange) {
                      Emitter e{b, loc};
                      Value ta = e.dma(aSub(ki), aBuf[0]);
                      Value tb = e.dma(bSub(ki), bBuf[0]);
                      e.wait({ta, tb});
                      e.matmul(aBuf[0], bBuf[0], acc);
                      scf::YieldOp::create(b, loc);
                    });
              } else {
                // Prologue: fetch K-tile 0 into buffer 0.
                Value ta0 = e.dma(aSub(c0), aBuf[0]);
                Value tb0 = e.dma(bSub(c0), bBuf[0]);
                // Steady state over tiles 0..nk-2: prefetch tile k+1 into the
                // other buffer, then wait for tile k and multiply it.
                auto loop = scf::ForOp::create(
                    b, loc, c0, e.idx(K - tk), cTk, ValueRange{ta0, tb0},
                    [&](OpBuilder &b, Location loc, Value ki, ValueRange iter) {
                      Emitter e{b, loc};
                      Value tile = arith::DivUIOp::create(b, loc, ki, cTk);
                      Value parity = arith::RemUIOp::create(b, loc, tile, e.idx(2));
                      Value even = arith::CmpIOp::create(
                          b, loc, arith::CmpIPredicate::eq, parity, e.idx(0));
                      auto pick = [&](Value x, Value y) {
                        return arith::SelectOp::create(b, loc, even, x, y);
                      };
                      Value aCur = pick(aBuf[0], aBuf[1]), aNxt = pick(aBuf[1], aBuf[0]);
                      Value bCur = pick(bBuf[0], bBuf[1]), bNxt = pick(bBuf[1], bBuf[0]);
                      Value kn = arith::AddIOp::create(b, loc, ki, cTk);
                      Value tan = e.dma(aSub(kn), aNxt);
                      Value tbn = e.dma(bSub(kn), bNxt);
                      if (fault != "drop-wait")
                        e.wait({iter[0], iter[1]});
                      e.matmul(aCur, bCur, acc);
                      scf::YieldOp::create(b, loc, ValueRange{tan, tbn});
                    });
                // Epilogue: the last tile, nk-1, sits in buffer (nk-1) % 2.
                e.wait({loop.getResult(0), loop.getResult(1)});
                int last = (nk - 1) % 2;
                e.matmul(aBuf[last], bBuf[last], acc);
              }
              e.wait(e.dma(acc, cSub));
              scf::YieldOp::create(b, loc);
            });
        scf::YieldOp::create(b, loc);
      });
  ProbeOp::create(b, loc, b.getStringAttr(name), C);
  op.erase();
  return success();
}

LogicalResult NpuLowerLinalg::lowerElementwise(Operation *op, ValueRange ins,
                                               ValueRange outs,
                                               ArrayRef<AffineMap> maps,
                                               Region *body, Value fillValue) {
  SmallVector<Value> operands(ins.begin(), ins.end());
  operands.append(outs.begin(), outs.end());
  for (Value v : operands)
    if (!isDramStatic(v))
      return op->emitError("npu: elementwise operands must be static DRAM memrefs");
  auto outT = cast<MemRefType>(outs[0].getType());
  int64_t D0 = outT.getDimSize(0);
  std::string name = nameOf(op, "ewise");

  // Bytes of each operand's tile for a given row-tile size t0.
  auto tileShape = [&](Value v, AffineMap map, int64_t t0) {
    SmallVector<int64_t> shape;
    auto t = cast<MemRefType>(v.getType());
    for (auto [r, expr] : llvm::enumerate(map.getResults()))
      shape.push_back(cast<AffineDimExpr>(expr).getPosition() == 0 ? t0
                                                                   : t.getDimSize(r));
    return shape;
  };
  auto usesD0 = [](AffineMap map) {
    return llvm::any_of(map.getResults(), [](AffineExpr e) {
      return cast<AffineDimExpr>(e).getPosition() == 0;
    });
  };
  auto bytesFor = [&](int64_t t0) {
    int64_t total = 0;
    for (auto [v, map] : llvm::zip(operands, maps)) {
      int64_t n = 1;
      for (int64_t s : tileShape(v, map, t0))
        n *= s;
      total += n * elemBytes(cast<MemRefType>(v.getType()).getElementType());
    }
    return total;
  };
  int64_t t0 = 0;
  for (int64_t t = D0; t >= 1; --t)
    if (D0 % t == 0 && bytesFor(t) <= ewiseBudget) {
      t0 = t;
      break;
    }
  if (t0 == 0)
    return op->emitError("npu: one row of this elementwise op needs ")
           << bytesFor(1) << " bytes of SRAM, over the ewise-budget of "
           << static_cast<int64_t>(ewiseBudget);

  // Outputs only need to be loaded if the body reads their current value.
  SmallVector<bool> outRead;
  unsigned nIn = ins.size();
  for (unsigned i = 0; i < outs.size(); ++i)
    outRead.push_back(body && !body->front().getArgument(nIn + i).use_empty());

  OpBuilder b(op);
  Location loc = op->getLoc();
  Emitter e{b, loc};
  SmallVector<Value> bufs;
  for (auto [v, map] : llvm::zip(operands, maps))
    bufs.push_back(e.sram(tileShape(v, map, t0),
                          cast<MemRefType>(v.getType()).getElementType()));
  Value c0 = e.idx(0);
  auto subAt = [&](Emitter &e, unsigned i, Value row) {
    SmallVector<OpFoldResult> offs;
    for (AffineExpr expr : maps[i].getResults())
      offs.push_back(cast<AffineDimExpr>(expr).getPosition() == 0
                         ? OpFoldResult(row)
                         : OpFoldResult(b.getIndexAttr(0)));
    return e.sub(operands[i], offs, tileShape(operands[i], maps[i], t0));
  };

  // Loop-invariant inputs (e.g. per-channel scales): load once.
  SmallVector<Value> hoisted;
  for (unsigned i = 0; i < nIn; ++i)
    if (!usesD0(maps[i]))
      hoisted.push_back(e.dma(subAt(e, i, c0), bufs[i]));
  if (!hoisted.empty())
    e.wait(hoisted);

  scf::ForOp::create(
      b, loc, c0, e.idx(D0), e.idx(t0), ValueRange{},
      [&](OpBuilder &b, Location loc, Value row, ValueRange) {
        Emitter e{b, loc};
        SmallVector<Value> tokens;
        for (unsigned i = 0; i < nIn; ++i)
          if (usesD0(maps[i]))
            tokens.push_back(e.dma(subAt(e, i, row), bufs[i]));
        for (unsigned i = 0; i < outs.size(); ++i)
          if (outRead[i])
            tokens.push_back(e.dma(subAt(e, nIn + i, row), bufs[nIn + i]));
        if (!tokens.empty())
          e.wait(tokens);

        ValueRange inBufs = ValueRange(bufs).take_front(nIn);
        ValueRange outBufs = ValueRange(bufs).drop_front(nIn);
        if (body) {
          auto ew = EwiseOp::create(b, loc, inBufs, outBufs,
                                    b.getAffineMapArrayAttr(maps));
          IRMapping mapping;
          body->cloneInto(&ew.getBody(), mapping);
          Operation *term = ew.getBody().front().getTerminator();
          OpBuilder tb(term);
          YieldOp::create(tb, term->getLoc(), term->getOperands());
          term->erase();
        } else {
          e.fill(outBufs[0], fillValue);
        }
        SmallVector<Value> stores;
        for (unsigned i = 0; i < outs.size(); ++i)
          stores.push_back(e.dma(outBufs[i], subAt(e, nIn + i, row)));
        e.wait(stores);
        scf::YieldOp::create(b, loc);
      });
  for (auto [i, out] : llvm::enumerate(outs))
    ProbeOp::create(b, loc,
                    b.getStringAttr(outs.size() == 1 ? name
                                                     : name + "." + std::to_string(i)),
                    out);
  op->erase();
  return success();
}

void NpuLowerLinalg::runOnOperation() {
  if (!fault.empty() && fault != "drop-wait" && fault != "tile-bound") {
    getOperation().emitError("unknown fault '") << fault << "'";
    return signalPassFailure();
  }
  SmallVector<Operation *> work;
  getOperation().walk([&](linalg::LinalgOp op) { work.push_back(op); });

  // Program order; a zero fill feeding the next matmul is skipped here and
  // erased by lowerMatmul, which always comes later in `work`.
  for (Operation *op : work) {
    LogicalResult result = failure();
    if (auto mm = dyn_cast<linalg::MatmulOp>(op)) {
      result = lowerMatmul(mm);
    } else if (auto fill = dyn_cast<linalg::FillOp>(op)) {
      // A zero fill consumed by the next matmul is handled there.
      if (auto next = dyn_cast_or_null<linalg::MatmulOp>(op->getNextNode()))
        if (next.getDpsInits()[0] == fill.getDpsInits()[0])
          continue;
      auto t = cast<MemRefType>(fill.getDpsInits()[0].getType());
      result = lowerElementwise(
          op, {}, fill.getDpsInits(),
          {AffineMap::getMultiDimIdentityMap(t.getRank(), op->getContext())},
          nullptr, fill.getDpsInputs()[0]);
    } else if (auto gen = dyn_cast<linalg::GenericOp>(op)) {
      bool ok = llvm::all_of(gen.getIteratorTypesArray(), [](auto it) {
        return it == utils::IteratorType::parallel;
      });
      ok = ok && !gen.hasIndexSemantics() && gen.getNumDpsInits() >= 1;
      auto maps = gen.getIndexingMapsArray();
      for (auto [i, map] : llvm::enumerate(maps))
        ok = ok && map.isProjectedPermutation() &&
             (i < (size_t)gen.getNumDpsInputs() || map.isIdentity());
      if (!ok) {
        op->emitError("npu: only all-parallel linalg.generic with projected-"
                      "permutation input maps and identity output maps");
        return signalPassFailure();
      }
      result = lowerElementwise(op, gen.getDpsInputs(), gen.getDpsInits(), maps,
                                &gen.getRegion(), Value());
    } else {
      op->emitError("npu: no lowering for this linalg op");
      return signalPassFailure();
    }
    if (failed(result))
      return signalPassFailure();
  }
}

} // namespace
