//===- PlanSram.cpp - static SRAM placement ---------------------*- C++ -*-===//
//
// Live-range analysis + greedy-by-size best-fit placement of SRAM buffers.
// See the pass description in Passes.td for the rules.
//
//===----------------------------------------------------------------------===//
#include "npu/NpuOps.h"
#include "npu/Passes.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/MathExtras.h"

namespace mlir::npu {
#define GEN_PASS_DEF_NPUPLANSRAM
#include "npu/Passes.h.inc"
} // namespace mlir::npu

using namespace mlir;
using namespace mlir::npu;

namespace {

struct Buffer {
  memref::AllocOp alloc;
  int64_t size = 0;  // bytes
  int64_t start = 0; // first program point (inclusive)
  int64_t end = 0;   // last program point (inclusive)
  int64_t offset = -1;
};

/// Pre-order numbering of every op; `last[op]` is the number of the last op
/// nested inside it (== its own number for ops without regions).
struct ProgramOrder {
  llvm::DenseMap<Operation *, int64_t> first, last;
  int64_t counter = 0;

  void number(Operation *op) {
    first[op] = counter++;
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (Operation &nested : block)
          number(&nested);
    last[op] = counter - 1;
  }
};

class NpuPlanSram : public npu::impl::NpuPlanSramBase<NpuPlanSram> {
public:
  using Base::Base;
  void runOnOperation() override;

private:
  LogicalResult computeLiveRange(Buffer &buf, const ProgramOrder &order);
};

/// Extend `buf.end` so that it covers `user`, seen from the alloc's block.
static LogicalResult extendTo(Buffer &buf, Operation *user,
                              const ProgramOrder &order, StringRef what) {
  Block *home = buf.alloc->getBlock();
  Operation *anchor = home->findAncestorOpInBlock(*user);
  if (!anchor) {
    InFlightDiagnostic diag = user->emitError()
                              << what << " outlives the scope of an SRAM buffer";
    diag.attachNote(buf.alloc.getLoc()) << "buffer allocated here";
    return failure();
  }
  buf.end = std::max(buf.end, order.last.lookup(anchor));
  return success();
}

/// Every op that consumes `token`, following it through scf.for iter_args /
/// results and scf.yield of scf.for / scf.if, so that a wait in a later
/// iteration or after the loop is found.
static SmallVector<Operation *> collectTokenUsers(Value token) {
  SmallVector<Operation *> users;
  SmallVector<Value> worklist{token};
  llvm::SmallPtrSet<Value, 8> seen;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      users.push_back(user);
      unsigned no = use.getOperandNumber();
      if (auto yield = dyn_cast<scf::YieldOp>(user)) {
        Operation *parent = yield->getParentOp();
        if (auto loop = dyn_cast<scf::ForOp>(parent)) {
          worklist.push_back(loop.getResult(no));
          worklist.push_back(loop.getRegionIterArgs()[no]);
        } else if (auto ifOp = dyn_cast<scf::IfOp>(parent)) {
          worklist.push_back(ifOp.getResult(no));
        }
      } else if (auto loop = dyn_cast<scf::ForOp>(user)) {
        if (no >= loop.getNumControlOperands()) {
          unsigned idx = no - loop.getNumControlOperands();
          worklist.push_back(loop.getResult(idx));
          worklist.push_back(loop.getRegionIterArgs()[idx]);
        }
      }
    }
  }
  return users;
}

LogicalResult NpuPlanSram::computeLiveRange(Buffer &buf,
                                            const ProgramOrder &order) {
  buf.start = buf.end = order.first.lookup(buf.alloc);

  // Follow the buffer through every op that hands back a memref derived from
  // it: views (subview, cast, ...) and also e.g. arith.select between
  // ping/pong buffers.
  SmallVector<Value> worklist{buf.alloc.getResult()};
  llvm::SmallPtrSet<Value, 8> seen;
  while (!worklist.empty()) {
    Value v = worklist.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    for (OpOperand &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (isa<memref::DeallocOp>(user))
        continue; // the planner decides lifetimes; deallocs are dropped
      for (Value r : user->getResults())
        if (isa<BaseMemRefType>(r.getType()))
          worklist.push_back(r);
      if (failed(extendTo(buf, user, order, "use")))
        return failure();

      // An async DMA keeps touching the buffer until its token is waited on.
      if (auto dma = dyn_cast<DmaStartOp>(user)) {
        for (Operation *tokUser : dma.getToken().getUsers()) {
          // Token forwarded out of a loop iteration while the buffer is
          // re-allocated every iteration: the next iteration would reuse the
          // bytes while the DMA may still be writing them.
          if (tokUser->hasTrait<OpTrait::IsTerminator>() &&
              tokUser->getBlock() == buf.alloc->getBlock() &&
              isa<LoopLikeOpInterface>(tokUser->getParentOp())) {
            InFlightDiagnostic diag =
                tokUser->emitError()
                << "DMA token escapes the loop iteration that owns its "
                   "SRAM buffer (the next iteration would race with the DMA)";
            diag.attachNote(buf.alloc.getLoc()) << "buffer allocated here";
            diag.attachNote(dma.getLoc()) << "DMA started here";
            return failure();
          }
        }
        for (Operation *tokUser : collectTokenUsers(dma.getToken()))
          if (failed(extendTo(buf, tokUser, order, "wait on a DMA token")))
            return failure();
      }
    }
  }
  return success();
}

void NpuPlanSram::runOnOperation() {
  func::FuncOp func = getOperation();

  SmallVector<Buffer> buffers;
  bool hadError = false;
  func.walk([&](memref::AllocOp alloc) {
    MemRefType type = alloc.getType();
    if (!isSram(type))
      return;
    std::optional<int64_t> size = getStaticByteSize(type);
    if (!size || !type.getLayout().isIdentity()) {
      alloc.emitError("SRAM buffers must have a static shape and identity layout");
      hadError = true;
      return;
    }
    Buffer buf;
    buf.alloc = alloc;
    buf.size = *size;
    buffers.push_back(buf);
  });
  if (hadError)
    return signalPassFailure();
  if (buffers.empty())
    return;

  ProgramOrder order;
  order.number(func);
  for (Buffer &buf : buffers)
    if (failed(computeLiveRange(buf, order)))
      return signalPassFailure();

  auto overlaps = [](const Buffer &a, const Buffer &b) {
    return a.start <= b.end && b.start <= a.end;
  };

  // Lower bound: max over program points of the bytes that are live there.
  // Only interval starts can be maxima.
  int64_t liveMax = 0, liveMaxPoint = 0;
  for (const Buffer &at : buffers) {
    int64_t live = 0;
    for (const Buffer &b : buffers)
      if (b.start <= at.start && at.start <= b.end)
        live += b.size;
    if (live > liveMax) {
      liveMax = live;
      liveMaxPoint = at.start;
    }
  }

  // Greedy by size, best fit. Ties broken by program order for determinism.
  SmallVector<Buffer *> bySize;
  for (Buffer &b : buffers)
    bySize.push_back(&b);
  llvm::stable_sort(bySize, [](const Buffer *a, const Buffer *b) {
    return a->size != b->size ? a->size > b->size : a->start < b->start;
  });

  SmallVector<Buffer *> placed;
  int64_t peak = 0;
  for (Buffer *buf : bySize) {
    SmallVector<Buffer *> conflicts;
    for (Buffer *p : placed)
      if (overlaps(*buf, *p))
        conflicts.push_back(p);
    llvm::sort(conflicts, [](const Buffer *a, const Buffer *b) {
      return a->offset < b->offset;
    });

    int64_t best = -1, bestGap = INT64_MAX, cursor = 0;
    for (Buffer *c : conflicts) {
      int64_t gapStart = llvm::alignTo(cursor, static_cast<uint64_t>(alignment));
      if (c->offset >= gapStart + buf->size) {
        int64_t gap = c->offset - gapStart;
        if (gap < bestGap) {
          bestGap = gap;
          best = gapStart;
        }
      }
      cursor = std::max(cursor, c->offset + c->size);
    }
    if (best < 0)
      best = llvm::alignTo(cursor, static_cast<uint64_t>(alignment));
    buf->offset = best;
    peak = std::max(peak, best + buf->size);
    placed.push_back(buf);
  }

  Builder b(func.getContext());
  func->setAttr("npu.sram_peak", b.getI64IntegerAttr(peak));
  func->setAttr("npu.sram_live_max", b.getI64IntegerAttr(liveMax));

  if (peak > sramSize) {
    InFlightDiagnostic diag = func.emitError()
                              << "SRAM placement needs " << peak
                              << " bytes but the SRAM has " << static_cast<int64_t>(sramSize)
                              << " (live bytes at the worst point: " << liveMax
                              << ")";
    for (Buffer &buf : buffers)
      if (buf.start <= liveMaxPoint && liveMaxPoint <= buf.end)
        diag.attachNote(buf.alloc.getLoc())
            << "live at the worst point: " << buf.size << " bytes";
    return signalPassFailure();
  }

  // Rewrite allocs into placed views; drop their deallocs.
  for (Buffer &buf : buffers) {
    OpBuilder builder(buf.alloc);
    auto view = SramViewOp::create(builder, buf.alloc.getLoc(),
                                   buf.alloc.getType(), buf.offset);
    for (Operation *user : llvm::make_early_inc_range(buf.alloc->getUsers()))
      if (isa<memref::DeallocOp>(user))
        user->erase();
    buf.alloc.replaceAllUsesWith(view.getResult());
    buf.alloc.erase();
  }
}

} // namespace
