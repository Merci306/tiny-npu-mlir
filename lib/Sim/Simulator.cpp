//===- Simulator.cpp - functional + cycle + energy simulator ----*- C++ -*-===//
#include "npu/Sim/Simulator.h"
#include "npu/NpuOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>

using namespace mlir;
using namespace mlir::npu;
using namespace mlir::npu::sim;

//===----------------------------------------------------------------------===//
// Config / stats JSON
//===----------------------------------------------------------------------===//

#define NPU_HW_FIELDS(X)                                                       \
  X(freqGHz) X(sramBytes) X(dmaBytesPerCycle) X(dmaLatency) X(issueCycles)     \
  X(macsPerCycleInt8) X(macsPerCycleF16) X(macsPerCycleF32) X(macFillCycles)   \
  X(vectorLanes) X(pjMacInt8) X(pjMacF16) X(pjMacF32) X(pjVecOp)               \
  X(pjSramByte) X(pjDramByte)

llvm::Expected<HwConfig> HwConfig::fromJson(const llvm::json::Value &v) {
  HwConfig c;
  const llvm::json::Object *o = v.getAsObject();
  if (!o)
    return llvm::createStringError("hardware config must be a JSON object");
  for (const auto &kv : *o) {
    bool known = false;
    auto num = kv.second.getAsNumber();
#define X(f)                                                                   \
  if (kv.first == #f) {                                                        \
    if (!num)                                                                  \
      return llvm::createStringError("config field '" #f "' must be a number"); \
    c.f = static_cast<decltype(c.f)>(*num);                                    \
    known = true;                                                              \
  }
    NPU_HW_FIELDS(X)
#undef X
    if (!known)
      return llvm::createStringError("unknown config field '" +
                                     kv.first.str() + "'");
  }
  return c;
}

llvm::json::Value HwConfig::toJson() const {
  llvm::json::Object o;
#define X(f) o[#f] = f;
  NPU_HW_FIELDS(X)
#undef X
  return o;
}

llvm::json::Value Stats::toJson(const HwConfig &cfg) const {
  double energy = eMac + eVec + eSram + eDram;
  llvm::json::Object o{
      {"cycles", cycles},
      {"time_us", cycles / (cfg.freqGHz * 1e3)},
      {"util",
       llvm::json::Object{{"dma", cycles ? dmaBusy / cycles : 0.0},
                          {"mac", cycles ? macBusy / cycles : 0.0},
                          {"vec", cycles ? vecBusy / cycles : 0.0}}},
      {"dma_count", dmaCount},
      {"dram_bytes", dramBytes},
      {"sram_read_bytes", sramReadBytes},
      {"sram_write_bytes", sramWriteBytes},
      {"macs", macs},
      {"vec_ops", vecOps},
      {"energy_pj",
       llvm::json::Object{{"mac", eMac},
                          {"vec", eVec},
                          {"sram", eSram},
                          {"dram", eDram},
                          {"total", energy}}},
      {"race_count", raceCount},
      {"stale_reads", staleReads},
      {"unwaited_dmas", unwaitedDmas},
      {"races", [&] { llvm::json::Array a; for (const auto &r : races) a.push_back(r); return a; }()},
      {"hw", cfg.toJson()},
  };
  return o;
}

std::string mlir::npu::sim::dtypeName(Type t) {
  std::string s;
  llvm::raw_string_ostream os(s);
  t.print(os);
  return s;
}

namespace {

//===----------------------------------------------------------------------===//
// Values, views, element access
//===----------------------------------------------------------------------===//

struct Buf {
  std::vector<uint8_t> data;
  bool sram = false;
  int id = 0;
};

struct View {
  Buf *buf = nullptr;
  int64_t byteBase = 0; // byte address of element offset 0
  int64_t offset = 0;   // in elements
  SmallVector<int64_t, 4> sizes, strides;
  Type elem;
  int64_t eb = 0;

  int64_t numElements() const {
    int64_t n = 1;
    for (int64_t s : sizes)
      n *= s;
    return n;
  }
  int64_t byteAt(ArrayRef<int64_t> idx) const {
    int64_t o = offset;
    for (size_t i = 0; i < idx.size(); ++i)
      o += idx[i] * strides[i];
    return byteBase + o * eb;
  }
};

struct Val {
  enum Kind { None, Int, Float, Mem, Token } kind = None;
  int64_t i = 0;
  double f = 0;
  View v;
  int tok = -1;
  static Val ofInt(int64_t x) { Val r; r.kind = Int; r.i = x; return r; }
  static Val ofFloat(double x) { Val r; r.kind = Float; r.f = x; return r; }
};

/// Calls `fn(idx)` for every multi-index of `shape` in row-major order.
template <typename Fn>
void forEachIndex(ArrayRef<int64_t> shape, Fn fn) {
  SmallVector<int64_t, 4> idx(shape.size(), 0);
  for (int64_t s : shape)
    if (s == 0)
      return;
  while (true) {
    fn(ArrayRef<int64_t>(idx));
    int d = static_cast<int>(shape.size()) - 1;
    for (; d >= 0; --d) {
      if (++idx[d] < shape[d])
        break;
      idx[d] = 0;
    }
    if (d < 0)
      return;
  }
}

unsigned widthOf(Type t) {
  return isa<IndexType>(t) ? 64 : t.getIntOrFloatBitWidth();
}

int64_t wrapInt(Type t, int64_t x) {
  unsigned w = widthOf(t);
  if (w >= 64)
    return x;
  if (w == 1)
    return x & 1;
  uint64_t mask = (uint64_t(1) << w) - 1;
  uint64_t u = uint64_t(x) & mask;
  if (u >> (w - 1))
    u |= ~mask;
  return int64_t(u);
}

double roundFloat(Type t, double x) {
  auto ft = cast<FloatType>(t);
  if (ft.isF64())
    return x;
  if (ft.isF32())
    return double(float(x));
  llvm::APFloat a(x);
  bool loses;
  a.convert(ft.getFloatSemantics(), llvm::APFloat::rmNearestTiesToEven, &loses);
  a.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven,
            &loses);
  return a.convertToDouble();
}

Val loadElem(const uint8_t *p, Type t) {
  unsigned w = t.getIntOrFloatBitWidth();
  uint64_t bits = 0;
  std::memcpy(&bits, p, (w + 7) / 8);
  if (auto ft = dyn_cast<FloatType>(t)) {
    if (ft.isF32()) {
      float f;
      std::memcpy(&f, p, 4);
      return Val::ofFloat(f);
    }
    if (ft.isF64()) {
      double d;
      std::memcpy(&d, p, 8);
      return Val::ofFloat(d);
    }
    llvm::APFloat a(ft.getFloatSemantics(), llvm::APInt(w, bits));
    bool loses;
    a.convert(llvm::APFloat::IEEEdouble(), llvm::APFloat::rmNearestTiesToEven,
              &loses);
    return Val::ofFloat(a.convertToDouble());
  }
  return Val::ofInt(wrapInt(t, int64_t(bits)));
}

void storeElem(uint8_t *p, Type t, const Val &v) {
  unsigned w = t.getIntOrFloatBitWidth();
  if (auto ft = dyn_cast<FloatType>(t)) {
    double x = v.kind == Val::Float ? v.f : double(v.i);
    if (ft.isF32()) {
      float f = float(x);
      std::memcpy(p, &f, 4);
      return;
    }
    if (ft.isF64()) {
      std::memcpy(p, &x, 8);
      return;
    }
    llvm::APFloat a(x);
    bool loses;
    a.convert(ft.getFloatSemantics(), llvm::APFloat::rmNearestTiesToEven, &loses);
    uint64_t bits = a.bitcastToAPInt().getZExtValue();
    std::memcpy(p, &bits, (w + 7) / 8);
    return;
  }
  uint64_t bits = uint64_t(v.kind == Val::Int ? v.i : int64_t(v.f));
  std::memcpy(p, &bits, (w + 7) / 8);
}

//===----------------------------------------------------------------------===//
// Byte regions for the race detector
//===----------------------------------------------------------------------===//

struct ByteRegion {
  int buf = -1;
  std::vector<std::pair<int64_t, int64_t>> iv; // sorted, merged [lo, hi)
};

ByteRegion regionOf(const View &v) {
  ByteRegion r;
  r.buf = v.buf->id;
  if (v.sizes.empty()) {
    int64_t b = v.byteAt({});
    r.iv.push_back({b, b + v.eb});
    return r;
  }
  ArrayRef<int64_t> lead = ArrayRef<int64_t>(v.sizes).drop_back();
  int64_t last = v.sizes.back(), lastStride = v.strides.back();
  SmallVector<int64_t, 4> full;
  forEachIndex(lead, [&](ArrayRef<int64_t> idx) {
    full.assign(idx.begin(), idx.end());
    full.push_back(0);
    int64_t lo = v.byteAt(full);
    if (lastStride == 1) {
      r.iv.push_back({lo, lo + last * v.eb});
    } else {
      for (int64_t j = 0; j < last; ++j)
        r.iv.push_back({lo + j * lastStride * v.eb,
                        lo + j * lastStride * v.eb + v.eb});
    }
  });
  llvm::sort(r.iv);
  std::vector<std::pair<int64_t, int64_t>> merged;
  for (auto &p : r.iv) {
    if (!merged.empty() && p.first <= merged.back().second)
      merged.back().second = std::max(merged.back().second, p.second);
    else
      merged.push_back(p);
  }
  r.iv = std::move(merged);
  return r;
}

/// First overlapping byte range, or {-1,-1}.
std::pair<int64_t, int64_t> overlap(const ByteRegion &a, const ByteRegion &b) {
  if (a.buf != b.buf)
    return {-1, -1};
  size_t i = 0, j = 0;
  while (i < a.iv.size() && j < b.iv.size()) {
    int64_t lo = std::max(a.iv[i].first, b.iv[j].first);
    int64_t hi = std::min(a.iv[i].second, b.iv[j].second);
    if (lo < hi)
      return {lo, hi};
    if (a.iv[i].second < b.iv[j].second)
      ++i;
    else
      ++j;
  }
  return {-1, -1};
}

//===----------------------------------------------------------------------===//
// The machine
//===----------------------------------------------------------------------===//

struct Dma {
  int id;
  View src, dst;
  ByteRegion srcR, dstR;
  double start, end;
  bool applied = false, waited = false;
  Operation *op;
};

class Machine {
public:
  Machine(const HwConfig &cfg, RunResult &out, bool probes, StringRef only)
      : cfg(cfg), out(out), wantProbes(probes), probeOnly(only.str()) {}

  LogicalResult run(func::FuncOp fn, std::vector<std::vector<uint8_t>> &args);

private:
  const HwConfig &cfg;
  RunResult &out;
  bool wantProbes;
  std::string probeOnly;
  bool trace = std::getenv("NPU_SIM_TRACE") != nullptr;
  std::deque<Buf> bufs;
  Buf *sram = nullptr;
  llvm::DenseMap<Value, Val> env;
  std::vector<Dma> dmas;
  double now = 0, dmaFree = 0;
  Stats &st() { return out.stats; }

  Buf *newBuf(int64_t bytes, bool isSram, uint8_t fill) {
    bufs.emplace_back();
    Buf &b = bufs.back();
    b.data.assign(bytes, fill);
    b.sram = isSram;
    b.id = static_cast<int>(bufs.size()) - 1;
    return &b;
  }
  View contiguous(Buf *b, int64_t byteBase, MemRefType t) {
    View v;
    v.buf = b;
    v.byteBase = byteBase;
    v.elem = t.getElementType();
    v.eb = (t.getElementTypeBitWidth() + 7) / 8;
    v.sizes.assign(t.getShape().begin(), t.getShape().end());
    v.strides.resize(v.sizes.size());
    int64_t s = 1;
    for (int i = static_cast<int>(v.sizes.size()) - 1; i >= 0; --i) {
      v.strides[i] = s;
      s *= v.sizes[i];
    }
    return v;
  }

  Val &get(Value v) { return env[v]; }
  int64_t intOf(Value v) { return env[v].i; }

  void race(Operation *op, const std::string &what, const Dma &d,
            std::pair<int64_t, int64_t> bytes, bool stale) {
    ++st().raceCount;
    if (stale)
      ++st().staleReads;
    if (st().races.size() >= 20)
      return;
    std::string loc;
    llvm::raw_string_ostream os(loc);
    op->getLoc().print(os);
    std::string dloc;
    llvm::raw_string_ostream dos(dloc);
    d.op->getLoc().print(dos);
    st().races.push_back(llvm::formatv(
        "{0} {1} at {2}: {3} bytes [{4}, {5}) of {6} overlap DMA #{7} ({8}) "
        "that was not waited on{9}",
        op->getName().getStringRef(), what, loc,
        bytes.second - bytes.first, bytes.first, bytes.second,
        d.dst.buf->sram || d.src.buf->sram ? "SRAM/DRAM buffer" : "buffer",
        d.id, dloc, stale ? " (data had not arrived: stale read)" : "").str());
  }

  /// Make every DMA that completed by time `t` visible, in completion order.
  void applyDue(double t) {
    std::vector<Dma *> due;
    for (Dma &d : dmas)
      if (!d.applied && d.end <= t)
        due.push_back(&d);
    llvm::sort(due, [](Dma *a, Dma *b) {
      return a->end != b->end ? a->end < b->end : a->id < b->id;
    });
    for (Dma *d : due) {
      forEachIndex(d->src.sizes, [&](ArrayRef<int64_t> idx) {
        std::memcpy(&d->dst.buf->data[d->dst.byteAt(idx)],
                    &d->src.buf->data[d->src.byteAt(idx)], d->src.eb);
      });
      d->applied = true;
      if (trace)
        llvm::errs() << "  apply dma#" << d->id << " at t=" << t << " (end " << d->end << ")\n";
    }
  }

  /// Race check for a compute op (or probe) touching `reads` / `writes`.
  void checkAccess(Operation *op, ArrayRef<View> reads, ArrayRef<View> writes) {
    SmallVector<ByteRegion> rr, wr;
    for (const View &v : reads)
      rr.push_back(regionOf(v));
    for (const View &v : writes)
      wr.push_back(regionOf(v));
    for (Dma &d : dmas) {
      if (d.waited)
        continue;
      for (const ByteRegion &r : rr) {
        auto o = overlap(r, d.dstR);
        if (o.first >= 0)
          race(op, "reads", d, o, /*stale=*/!d.applied);
      }
      for (const ByteRegion &w : wr) {
        auto o = overlap(w, d.dstR);
        if (o.first < 0)
          o = overlap(w, d.srcR);
        if (o.first >= 0)
          race(op, "writes", d, o, /*stale=*/false);
      }
    }
  }

  FailureOr<Val> evalScalar(Operation &op);
  LogicalResult execBlock(Block &block, SmallVectorImpl<Val> *yielded);
  LogicalResult execOp(Operation &op, SmallVectorImpl<Val> *yielded);
  LogicalResult execDma(DmaStartOp op);
  LogicalResult execMatmul(MatmulOp op);
  LogicalResult execEwise(EwiseOp op);
  LogicalResult execProbe(ProbeOp op);
  Tensor capture(const View &v, std::string name);
};

FailureOr<Val> Machine::evalScalar(Operation &op) {
  auto in = [&](unsigned i) -> Val & { return env[op.getOperand(i)]; };
  Type rt = op.getNumResults() ? op.getResult(0).getType() : Type();
  auto F = [&](double x) { return Val::ofFloat(roundFloat(rt, x)); };
  auto I = [&](int64_t x) { return Val::ofInt(wrapInt(rt, x)); };
  auto f = [&](unsigned i) { return in(i).f; };
  auto i = [&](unsigned k) { return in(k).i; };
  auto u = [&](unsigned k) {
    unsigned w = widthOf(op.getOperand(k).getType());
    uint64_t x = uint64_t(in(k).i);
    return w >= 64 ? x : x & ((uint64_t(1) << w) - 1);
  };

  if (auto c = dyn_cast<arith::ConstantOp>(op)) {
    if (auto fa = dyn_cast<FloatAttr>(c.getValue()))
      return Val::ofFloat(fa.getValueAsDouble());
    if (auto ia = dyn_cast<IntegerAttr>(c.getValue()))
      return Val::ofInt(isa<IndexType>(ia.getType()) ? ia.getInt()
                                                     : wrapInt(ia.getType(), ia.getValue().getSExtValue()));
    return failure();
  }
  StringRef n = op.getName().getStringRef();
  // float binary / unary
  if (n == "arith.addf") return F(f(0) + f(1));
  if (n == "arith.subf") return F(f(0) - f(1));
  if (n == "arith.mulf") return F(f(0) * f(1));
  if (n == "arith.divf") return F(f(0) / f(1));
  if (n == "arith.remf") return F(std::fmod(f(0), f(1)));
  if (n == "arith.negf") return F(-f(0));
  if (n == "arith.maximumf" || n == "arith.maxnumf") return F(std::fmax(f(0), f(1)));
  if (n == "arith.minimumf" || n == "arith.minnumf") return F(std::fmin(f(0), f(1)));
  if (n == "math.exp") return F(std::exp(f(0)));
  if (n == "math.log") return F(std::log(f(0)));
  if (n == "math.tanh") return F(std::tanh(f(0)));
  if (n == "math.sqrt") return F(std::sqrt(f(0)));
  if (n == "math.rsqrt") return F(1.0 / std::sqrt(f(0)));
  if (n == "math.absf") return F(std::fabs(f(0)));
  if (n == "math.erf") return F(std::erf(f(0)));
  if (n == "math.powf") return F(std::pow(f(0), f(1)));
  if (n == "math.floor") return F(std::floor(f(0)));
  if (n == "math.ceil") return F(std::ceil(f(0)));
  if (n == "math.round") return F(std::round(f(0)));
  if (n == "math.roundeven") return F(std::nearbyint(f(0)));
  // integer
  if (n == "arith.addi") return I(i(0) + i(1));
  if (n == "arith.subi") return I(i(0) - i(1));
  if (n == "arith.muli") return I(i(0) * i(1));
  if (n == "arith.divsi") { if (!i(1)) return failure(); return I(i(0) / i(1)); }
  if (n == "arith.remsi") { if (!i(1)) return failure(); return I(i(0) % i(1)); }
  if (n == "arith.divui") { if (!u(1)) return failure(); return I(int64_t(u(0) / u(1))); }
  if (n == "arith.remui") { if (!u(1)) return failure(); return I(int64_t(u(0) % u(1))); }
  if (n == "arith.maxsi") return I(std::max(i(0), i(1)));
  if (n == "arith.minsi") return I(std::min(i(0), i(1)));
  if (n == "arith.andi") return I(i(0) & i(1));
  if (n == "arith.ori") return I(i(0) | i(1));
  if (n == "arith.xori") return I(i(0) ^ i(1));
  if (n == "arith.shli") return I(int64_t(uint64_t(i(0)) << u(1)));
  if (n == "arith.shrsi") return I(i(0) >> u(1));
  if (n == "arith.shrui") return I(int64_t(u(0) >> u(1)));
  // casts
  if (n == "arith.extf" || n == "arith.truncf") return F(f(0));
  if (n == "arith.sitofp") return F(double(i(0)));
  if (n == "arith.uitofp") return F(double(u(0)));
  // Out-of-range float->int conversions wrap modulo 2^w (LLVM calls this
  // poison; the simulator picks the truncating behaviour of many NPUs so
  // that a missing clamp shows up as a large error).
  if (n == "arith.fptosi" || n == "arith.fptoui")
    return std::isfinite(f(0)) ? I(int64_t(std::trunc(f(0)))) : I(0);
  if (n == "arith.extsi" || n == "arith.trunci" || n == "arith.index_cast")
    return I(i(0));
  if (n == "arith.extui") return I(int64_t(u(0)));
  if (auto c = dyn_cast<arith::CmpIOp>(op)) {
    int64_t a = i(0), b = i(1);
    uint64_t ua = u(0), ub = u(1);
    using P = arith::CmpIPredicate;
    bool r = false;
    switch (c.getPredicate()) {
    case P::eq: r = a == b; break;
    case P::ne: r = a != b; break;
    case P::slt: r = a < b; break;
    case P::sle: r = a <= b; break;
    case P::sgt: r = a > b; break;
    case P::sge: r = a >= b; break;
    case P::ult: r = ua < ub; break;
    case P::ule: r = ua <= ub; break;
    case P::ugt: r = ua > ub; break;
    case P::uge: r = ua >= ub; break;
    }
    return Val::ofInt(r);
  }
  if (auto c = dyn_cast<arith::CmpFOp>(op)) {
    double a = f(0), b = f(1);
    bool unord = std::isnan(a) || std::isnan(b);
    using P = arith::CmpFPredicate;
    bool r = false;
    switch (c.getPredicate()) {
    case P::AlwaysFalse: r = false; break;
    case P::OEQ: r = !unord && a == b; break;
    case P::OGT: r = !unord && a > b; break;
    case P::OGE: r = !unord && a >= b; break;
    case P::OLT: r = !unord && a < b; break;
    case P::OLE: r = !unord && a <= b; break;
    case P::ONE: r = !unord && a != b; break;
    case P::ORD: r = !unord; break;
    case P::UEQ: r = unord || a == b; break;
    case P::UGT: r = unord || a > b; break;
    case P::UGE: r = unord || a >= b; break;
    case P::ULT: r = unord || a < b; break;
    case P::ULE: r = unord || a <= b; break;
    case P::UNE: r = unord || a != b; break;
    case P::UNO: r = unord; break;
    case P::AlwaysTrue: r = true; break;
    }
    return Val::ofInt(r);
  }
  if (isa<arith::SelectOp>(op))
    return in(0).i ? in(1) : in(2);
  return failure();
}

LogicalResult Machine::execBlock(Block &block, SmallVectorImpl<Val> *yielded) {
  for (Operation &op : block)
    if (failed(execOp(op, yielded)))
      return failure();
  return success();
}

LogicalResult Machine::execOp(Operation &op, SmallVectorImpl<Val> *yielded) {
  if (auto y = dyn_cast<scf::YieldOp>(op)) {
    yielded->clear();
    for (Value v : y.getOperands())
      yielded->push_back(env[v]);
    return success();
  }
  if (auto loop = dyn_cast<scf::ForOp>(op)) {
    int64_t lb = intOf(loop.getLowerBound()), ub = intOf(loop.getUpperBound()),
            step = intOf(loop.getStep());
    SmallVector<Val> vals;
    for (Value v : loop.getInitArgs())
      vals.push_back(env[v]);
    for (int64_t iv = lb; iv < ub; iv += step) {
      env[loop.getInductionVar()] = Val::ofInt(iv);
      for (auto [arg, v] : llvm::zip(loop.getRegionIterArgs(), vals))
        env[arg] = v;
      SmallVector<Val> next;
      if (failed(execBlock(*loop.getBody(), &next)))
        return failure();
      vals = next;
    }
    for (auto [res, v] : llvm::zip(loop.getResults(), vals))
      env[res] = v;
    return success();
  }
  if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
    SmallVector<Val> vals;
    Region &r = intOf(ifOp.getCondition()) ? ifOp.getThenRegion()
                                           : ifOp.getElseRegion();
    if (!r.empty() && failed(execBlock(r.front(), &vals)))
      return failure();
    for (auto [res, v] : llvm::zip(ifOp.getResults(), vals))
      env[res] = v;
    return success();
  }
  if (auto sv = dyn_cast<memref::SubViewOp>(op)) {
    View src = env[sv.getSource()].v;
    auto value = [&](OpFoldResult r) -> int64_t {
      if (auto a = dyn_cast<Attribute>(r))
        return cast<IntegerAttr>(a).getInt();
      return intOf(cast<Value>(r));
    };
    auto offs = sv.getMixedOffsets(), sizes = sv.getMixedSizes(),
         strides = sv.getMixedStrides();
    View v = src;
    v.sizes.clear();
    v.strides.clear();
    for (size_t d = 0; d < offs.size(); ++d) {
      v.offset += value(offs[d]) * src.strides[d];
      v.sizes.push_back(value(sizes[d]));
      v.strides.push_back(src.strides[d] * value(strides[d]));
    }
    llvm::SmallBitVector dropped = sv.getDroppedDims();
    for (int d = static_cast<int>(offs.size()) - 1; d >= 0; --d)
      if (dropped.test(d)) {
        v.sizes.erase(v.sizes.begin() + d);
        v.strides.erase(v.strides.begin() + d);
      }
    // Bounds check against the source.
    for (size_t d = 0; d < offs.size(); ++d)
      if (value(offs[d]) < 0 ||
          value(offs[d]) + (value(sizes[d]) - 1) * value(strides[d]) >= src.sizes[d])
        return sv.emitError("npu-sim: subview out of bounds in dim ") << d;
    Val r;
    r.kind = Val::Mem;
    r.v = v;
    env[sv.getResult()] = r;
    return success();
  }
  if (auto c = dyn_cast<memref::CastOp>(op)) {
    // Copy first: inserting the result key may rehash the map and
    // invalidate a reference to the source entry.
    Val v = env[c.getSource()];
    env[c.getResult()] = v;
    return success();
  }
  if (auto a = dyn_cast<memref::AllocOp>(op)) {
    MemRefType t = a.getType();
    if (isSram(t))
      return a.emitError("npu-sim: SRAM alloc left in the program; run "
                         "-npu-plan-sram first");
    if (!t.hasStaticShape())
      return a.emitError("npu-sim: dynamic DRAM alloc");
    // Uninitialized DRAM is poisoned (0xFF: NaN for floats) so that reading
    // it shows up in a numeric comparison.
    Buf *b = newBuf(*getStaticByteSize(t), false, 0xFF);
    Val r;
    r.kind = Val::Mem;
    r.v = contiguous(b, 0, t);
    env[a.getResult()] = r;
    return success();
  }
  if (isa<memref::DeallocOp>(op))
    return success();
  if (auto view = dyn_cast<SramViewOp>(op)) {
    MemRefType t = view.getType();
    int64_t off = view.getOffsetAttr().getInt();
    if (off + *getStaticByteSize(t) > cfg.sramBytes)
      return view.emitError("npu-sim: sram_view [")
             << off << ", " << off + *getStaticByteSize(t)
             << ") exceeds the configured SRAM of " << cfg.sramBytes << " bytes";
    Val r;
    r.kind = Val::Mem;
    r.v = contiguous(sram, off, t);
    env[view.getResult()] = r;
    return success();
  }
  if (auto sel = dyn_cast<arith::SelectOp>(op)) {
    if (!sel.getType().isIntOrIndexOrFloat()) {
      Val v = intOf(sel.getCondition()) ? env[sel.getTrueValue()]
                                        : env[sel.getFalseValue()];
      env[sel.getResult()] = v;
      return success();
    }
  }
  if (auto dma = dyn_cast<DmaStartOp>(op))
    return execDma(dma);
  if (auto w = dyn_cast<WaitOp>(op)) {
    if (trace) {
      llvm::errs() << "t=" << now << " wait";
      for (Value t : w.getTokens())
        llvm::errs() << " #" << env[t].tok;
      llvm::errs() << "\n";
    }
    for (Value t : w.getTokens())
      now = std::max(now, dmas[env[t].tok].end);
    applyDue(now);
    for (Value t : w.getTokens())
      dmas[env[t].tok].waited = true;
    now += cfg.issueCycles;
    return success();
  }
  if (auto mm = dyn_cast<MatmulOp>(op))
    return execMatmul(mm);
  if (auto ew = dyn_cast<EwiseOp>(op))
    return execEwise(ew);
  if (auto p = dyn_cast<ProbeOp>(op))
    return execProbe(p);
  if (auto ret = dyn_cast<func::ReturnOp>(op)) {
    applyDue(1e300);
    for (Value v : ret.getOperands())
      if (env[v].kind == Val::Mem)
        out.returns.push_back(capture(env[v].v, "ret"));
    return success();
  }
  if (op.getNumResults() == 1 && op.getNumRegions() == 0 &&
      op.getResult(0).getType().isIntOrIndexOrFloat()) {
    FailureOr<Val> v = evalScalar(op);
    if (succeeded(v)) {
      env[op.getResult(0)] = *v;
      return success();
    }
  }
  return op.emitError("npu-sim: cannot execute this op");
}

LogicalResult Machine::execDma(DmaStartOp op) {
  Dma d;
  d.id = static_cast<int>(dmas.size());
  d.src = env[op.getSrc()].v;
  d.dst = env[op.getDst()].v;
  if (!d.src.buf || !d.dst.buf || d.src.sizes != d.dst.sizes)
    return op.emitError("npu-sim: internal error: DMA operands do not match "
                        "(source and destination views differ in shape)");
  d.srcR = regionOf(d.src);
  d.dstR = regionOf(d.dst);
  d.op = op;
  // Conflicts with DMAs that are still in flight from the program's view.
  for (Dma &o : dmas) {
    if (o.waited)
      continue;
    auto c = overlap(d.dstR, o.dstR);
    if (c.first < 0)
      c = overlap(d.dstR, o.srcR);
    if (c.first >= 0) {
      race(op, "writes", o, c, false);
      continue;
    }
    c = overlap(d.srcR, o.dstR);
    if (c.first >= 0)
      race(op, "reads", o, c, !o.applied && o.end > now);
  }
  int64_t bytes = d.src.numElements() * d.src.eb;
  double xfer = double(bytes) / cfg.dmaBytesPerCycle;
  d.start = std::max(now, dmaFree);
  d.end = d.start + cfg.dmaLatency + xfer;
  dmaFree = d.start + xfer;
  st().dmaBusy += xfer;
  ++st().dmaCount;
  st().dramBytes += bytes;
  if (d.dst.buf->sram)
    st().sramWriteBytes += bytes;
  else
    st().sramReadBytes += bytes;
  st().eDram += bytes * cfg.pjDramByte;
  st().eSram += bytes * cfg.pjSramByte;
  if (trace)
    llvm::errs() << "t=" << now << " dma#" << d.id << " buf" << d.src.buf->id << "+" << d.srcR.iv.front().first << " -> buf" << d.dst.buf->id << "+" << d.dstR.iv.front().first << " bytes=" << bytes << " end=" << d.end << "\n";
  dmas.push_back(d);
  Val t;
  t.kind = Val::Token;
  t.tok = d.id;
  env[op.getToken()] = t;
  now += cfg.issueCycles;
  return success();
}

LogicalResult Machine::execMatmul(MatmulOp op) {
  applyDue(now);
  View a = env[op.getLhs()].v, b = env[op.getRhs()].v, c = env[op.getAcc()].v;
  checkAccess(op, {a, b, c}, {c});
  int64_t M = a.sizes[0], K = a.sizes[1], N = b.sizes[1];
  if (trace) {
    uint64_t ha = 0, hb = 0;
    forEachIndex(a.sizes, [&](ArrayRef<int64_t> i) { ha = ha * 31 + a.buf->data[a.byteAt(i)]; });
    forEachIndex(b.sizes, [&](ArrayRef<int64_t> i) { hb = hb * 31 + b.buf->data[b.byteAt(i)]; });
    llvm::errs() << "t=" << now << " matmul A@" << a.byteBase << " hash " << ha << " B@" << b.byteBase << " hash " << hb << "\n";
  }
  bool isInt = isa<IntegerType>(a.elem) && isa<IntegerType>(c.elem);
  std::vector<double> A(M * K), B(K * N), C(M * N, 0.0);
  std::vector<int64_t> Ai, Bi, Ci;
  if (isInt) {
    Ai.resize(M * K);
    Bi.resize(K * N);
    Ci.assign(M * N, 0);
  }
  auto ld = [&](const View &v, int64_t r, int64_t col) {
    int64_t idx[2] = {r, col};
    return loadElem(&v.buf->data[v.byteAt(idx)], v.elem);
  };
  for (int64_t r = 0; r < M; ++r)
    for (int64_t k = 0; k < K; ++k) {
      Val x = ld(a, r, k);
      if (isInt) Ai[r * K + k] = x.i; else A[r * K + k] = x.kind == Val::Float ? x.f : double(x.i);
    }
  for (int64_t k = 0; k < K; ++k)
    for (int64_t col = 0; col < N; ++col) {
      Val x = ld(b, k, col);
      if (isInt) Bi[k * N + col] = x.i; else B[k * N + col] = x.kind == Val::Float ? x.f : double(x.i);
    }
  if (op.getAccumulate())
    for (int64_t r = 0; r < M; ++r)
      for (int64_t col = 0; col < N; ++col) {
        Val x = ld(c, r, col);
        if (isInt) Ci[r * N + col] = x.i; else C[r * N + col] = x.kind == Val::Float ? x.f : double(x.i);
      }
  for (int64_t r = 0; r < M; ++r)
    for (int64_t k = 0; k < K; ++k) {
      if (isInt) {
        int64_t x = Ai[r * K + k];
        for (int64_t col = 0; col < N; ++col)
          Ci[r * N + col] += x * Bi[k * N + col];
      } else {
        double x = A[r * K + k];
        for (int64_t col = 0; col < N; ++col)
          C[r * N + col] += x * B[k * N + col];
      }
    }
  for (int64_t r = 0; r < M; ++r)
    for (int64_t col = 0; col < N; ++col) {
      int64_t idx[2] = {r, col};
      Val v = isInt ? Val::ofInt(wrapInt(c.elem, Ci[r * N + col]))
                    : Val::ofFloat(C[r * N + col]);
      storeElem(&c.buf->data[c.byteAt(idx)], c.elem, v);
    }

  unsigned w = a.elem.getIntOrFloatBitWidth();
  int64_t rate = isa<IntegerType>(a.elem) && w <= 8 ? cfg.macsPerCycleInt8
                 : w <= 16                          ? cfg.macsPerCycleF16
                                                    : cfg.macsPerCycleF32;
  double pj = isa<IntegerType>(a.elem) && w <= 8 ? cfg.pjMacInt8
              : w <= 16                          ? cfg.pjMacF16
                                                 : cfg.pjMacF32;
  int64_t macs = M * N * K;
  double cyc = double((macs + rate - 1) / rate + cfg.macFillCycles);
  st().macs += macs;
  st().macBusy += cyc;
  st().eMac += macs * pj;
  int64_t sramBytes = (M * K * a.eb) + (K * N * b.eb) + 2 * (M * N * c.eb);
  st().sramReadBytes += sramBytes;
  st().eSram += sramBytes * cfg.pjSramByte;
  now += cfg.issueCycles + cyc;
  return success();
}

LogicalResult Machine::execEwise(EwiseOp op) {
  applyDue(now);
  SmallVector<View> ins, outs;
  for (Value v : op.getInputs())
    ins.push_back(env[v].v);
  for (Value v : op.getOutputs())
    outs.push_back(env[v].v);
  Block &body = op.getBody().front();
  SmallVector<View> reads(ins.begin(), ins.end());
  for (unsigned i = 0; i < outs.size(); ++i)
    if (!body.getArgument(ins.size() + i).use_empty())
      reads.push_back(outs[i]);
  checkAccess(op, reads, outs);

  auto maps = op.getIndexingMapsArray();
  int64_t bodyOps = 0;
  for (Operation &o : body.without_terminator())
    if (!isa<arith::ConstantOp>(o))
      ++bodyOps;
  auto yield = cast<YieldOp>(body.getTerminator());
  int64_t points = outs[0].numElements();
  SmallVector<int64_t, 4> sub;
  LogicalResult status = success();
  forEachIndex(outs[0].sizes, [&](ArrayRef<int64_t> idx) {
    if (failed(status))
      return;
    for (unsigned i = 0; i < ins.size() + outs.size(); ++i) {
      const View &v = i < ins.size() ? ins[i] : outs[i - ins.size()];
      sub.clear();
      for (AffineExpr e : maps[i].getResults())
        sub.push_back(idx[cast<AffineDimExpr>(e).getPosition()]);
      env[body.getArgument(i)] = loadElem(&v.buf->data[v.byteAt(sub)], v.elem);
    }
    for (Operation &o : body.without_terminator()) {
      FailureOr<Val> r = evalScalar(o);
      if (failed(r)) {
        status = o.emitError("npu-sim: unsupported op in npu.ewise body");
        return;
      }
      env[o.getResult(0)] = *r;
    }
    for (auto [i, y] : llvm::enumerate(yield.getValues()))
      storeElem(&outs[i].buf->data[outs[i].byteAt(idx)], outs[i].elem, env[y]);
  });
  if (failed(status))
    return failure();

  double cyc = double((points + cfg.vectorLanes - 1) / cfg.vectorLanes *
                      std::max<int64_t>(1, bodyOps));
  st().vecOps += points * std::max<int64_t>(1, bodyOps);
  st().vecBusy += cyc;
  st().eVec += points * std::max<int64_t>(1, bodyOps) * cfg.pjVecOp;
  int64_t bytes = 0;
  for (const View &v : reads)
    bytes += v.numElements() * v.eb;
  st().sramReadBytes += bytes;
  int64_t wbytes = 0;
  for (const View &v : outs)
    wbytes += v.numElements() * v.eb;
  st().sramWriteBytes += wbytes;
  st().eSram += (bytes + wbytes) * cfg.pjSramByte;
  now += cfg.issueCycles + cyc;
  return success();
}

Tensor Machine::capture(const View &v, std::string name) {
  Tensor t;
  t.name = std::move(name);
  t.shape.assign(v.sizes.begin(), v.sizes.end());
  t.dtype = dtypeName(v.elem);
  t.cycle = now;
  t.bytes.reserve(v.numElements() * v.eb);
  forEachIndex(v.sizes, [&](ArrayRef<int64_t> idx) {
    const uint8_t *p = &v.buf->data[v.byteAt(idx)];
    t.bytes.insert(t.bytes.end(), p, p + v.eb);
  });
  return t;
}

LogicalResult Machine::execProbe(ProbeOp op) {
  applyDue(now);
  View v = env[op.getBuffer()].v;
  checkAccess(op, {v}, {});
  if (wantProbes && (probeOnly.empty() || probeOnly == op.getTag()))
    out.probes.push_back(capture(v, op.getTag().str()));
  return success();
}

LogicalResult Machine::run(func::FuncOp fn,
                           std::vector<std::vector<uint8_t>> &args) {
  sram = newBuf(cfg.sramBytes, true, 0xFF);
  auto fnType = fn.getFunctionType();
  if (args.size() != fnType.getNumInputs())
    return fn.emitError("npu-sim: expected ")
           << fnType.getNumInputs() << " argument buffers, got " << args.size();
  std::vector<Buf *> argBufs;
  for (auto [i, t] : llvm::enumerate(fnType.getInputs())) {
    auto mt = dyn_cast<MemRefType>(t);
    if (!mt || !mt.hasStaticShape() || !mt.getLayout().isIdentity() || isSram(mt))
      return fn.emitError("npu-sim: argument #")
             << i << " must be a static, identity-layout DRAM memref";
    int64_t bytes = *getStaticByteSize(mt);
    if (static_cast<int64_t>(args[i].size()) != bytes)
      return fn.emitError("npu-sim: argument #")
             << i << " needs " << bytes << " bytes, got " << args[i].size();
    Buf *b = newBuf(0, false, 0);
    b->data = args[i];
    argBufs.push_back(b);
    Val v;
    v.kind = Val::Mem;
    v.v = contiguous(b, 0, mt);
    env[fn.getArgument(i)] = v;
  }
  SmallVector<Val> ignored;
  if (failed(execBlock(fn.getBody().front(), &ignored)))
    return failure();
  applyDue(1e300);
  double end = now;
  for (Dma &d : dmas) {
    end = std::max(end, d.end);
    if (!d.waited)
      ++st().unwaitedDmas;
  }
  st().cycles = end;
  for (size_t i = 0; i < args.size(); ++i)
    args[i] = argBufs[i]->data;
  return success();
}

} // namespace

LogicalResult mlir::npu::sim::simulate(func::FuncOp fn, const HwConfig &cfg,
                                       std::vector<std::vector<uint8_t>> &args,
                                       RunResult &out, bool collectProbes,
                                       StringRef probeOnly) {
  Machine m(cfg, out, collectProbes, probeOnly);
  return m.run(fn, args);
}
