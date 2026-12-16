//===- Simulator.h - functional + cycle + energy simulator -----*- C++ -*-===//
//
// Executes a function produced by -npu-lower-linalg / -npu-plan-sram:
//   * functional: real data in DRAM / SRAM byte arrays, element types via
//     APFloat (f32, f16, bf16, f8...) and wrapped two's complement integers
//   * timing: in-order issue; one DMA engine (bandwidth + latency) running
//     asynchronously; MAC array and vector unit block the issuing thread
//   * DMA data lands at its *completion time*, not at issue: a compute op that
//     runs before an un-waited DMA finished reads stale bytes, exactly like a
//     missing barrier on hardware
//   * race detector: any SRAM/DRAM access overlapping a DMA that has not been
//     waited on is reported (even if the timing happened to be benign)
//
//===----------------------------------------------------------------------===//
#ifndef NPU_SIM_SIMULATOR_H
#define NPU_SIM_SIMULATOR_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/JSON.h"

#include <string>
#include <vector>

namespace mlir::npu::sim {

struct HwConfig {
  double freqGHz = 1.0;
  int64_t sramBytes = 2 << 20;
  double dmaBytesPerCycle = 32.0; // 32 GB/s at 1 GHz
  int64_t dmaLatency = 200;       // cycles from issue to first byte
  int64_t issueCycles = 1;        // control cost per npu op
  int64_t macsPerCycleInt8 = 1024; // 32x32 array
  int64_t macsPerCycleF16 = 256;
  int64_t macsPerCycleF32 = 64;
  int64_t macFillCycles = 64; // array fill/drain per matmul call
  int64_t vectorLanes = 64;
  // Energy in pJ. Defaults follow Horowitz, ISSCC 2014 (45 nm): 8b mult 0.2 +
  // 8b add 0.03; fp16 mult 1.1 + add 0.4; fp32 mult 3.7 + add 0.9; 32 KB SRAM
  // 64b read 20 pJ (= 2.5 pJ/B); DRAM 1.3 nJ per 64b (~160 pJ/B). These are
  // order-of-magnitude placeholders; override them with --config.
  double pjMacInt8 = 0.23, pjMacF16 = 1.5, pjMacF32 = 4.6;
  double pjVecOp = 0.9;
  double pjSramByte = 2.5;
  double pjDramByte = 160.0;

  static llvm::Expected<HwConfig> fromJson(const llvm::json::Value &v);
  llvm::json::Value toJson() const;
};

struct Tensor {
  std::string name;
  std::vector<int64_t> shape;
  std::string dtype;
  std::vector<uint8_t> bytes; // row-major, contiguous
  double cycle = 0;           // simulated time it was captured (probes)
};

struct Stats {
  double cycles = 0;
  double dmaBusy = 0, macBusy = 0, vecBusy = 0;
  int64_t dmaCount = 0, dramBytes = 0, sramReadBytes = 0, sramWriteBytes = 0;
  int64_t macs = 0, vecOps = 0;
  double eMac = 0, eVec = 0, eSram = 0, eDram = 0;
  int64_t raceCount = 0, staleReads = 0, unwaitedDmas = 0;
  std::vector<std::string> races; // first few, human readable
  llvm::json::Value toJson(const HwConfig &cfg) const;
};

struct RunResult {
  Stats stats;
  std::vector<Tensor> probes;  // in execution order
  std::vector<Tensor> returns; // memref results of the function
};

/// Run `fn`. `args[i]` holds the bytes of argument i (row-major, identity
/// layout) and is updated in place (outputs are written through arguments).
LogicalResult simulate(func::FuncOp fn, const HwConfig &cfg,
                       std::vector<std::vector<uint8_t>> &args, RunResult &out,
                       bool collectProbes, llvm::StringRef probeOnly = "");

/// "f32", "i8", "bf16", ... for numpy-side decoding.
std::string dtypeName(Type t);

} // namespace mlir::npu::sim

#endif // NPU_SIM_SIMULATOR_H
