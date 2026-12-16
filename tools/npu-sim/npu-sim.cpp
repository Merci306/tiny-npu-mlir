//===- npu-sim.cpp - run a planned npu program ------------------*- C++ -*-===//
//
//   npu-sim prog.mlir --entry=f --inputs=in/ --outputs=out/ [--probes=p/]
//           [--config=hw.json] [--stats-file=stats.json] [--fail-on-race]
//
// Argument i is read from <inputs>/arg<i>.bin (raw little-endian, row-major;
// zero-filled if absent) and written back to <outputs>/arg<i>.bin; memref
// results go to <outputs>/ret<i>.bin. Probes go to <probes>/<tag>.bin with an
// index in <probes>/probes.json (execution order, shape, dtype, cycle).
//
//===----------------------------------------------------------------------===//
#include "npu/NpuDialect.h"
#include "npu/Sim/Simulator.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include "npu/NpuOps.h"

#include <cstring>

using namespace mlir;
namespace cl = llvm::cl;

static cl::opt<std::string> inputFile(cl::Positional, cl::desc("<input .mlir>"),
                                      cl::init("-"));
static cl::opt<std::string> entry("entry", cl::desc("Function to run"),
                                  cl::init(""));
static cl::opt<std::string> inDir("inputs", cl::desc("Directory with arg<i>.bin"),
                                  cl::init(""));
static cl::opt<std::string> outDir("outputs", cl::desc("Directory for results"),
                                   cl::init(""));
static cl::opt<std::string> probeDir("probes", cl::desc("Directory for probe dumps"),
                                     cl::init(""));
static cl::opt<std::string> configPath("config", cl::desc("Hardware config JSON"),
                                       cl::init(""));
static cl::opt<std::string> statsPath("stats-file",
                                      cl::desc("Write stats JSON here (default: stdout)"),
                                      cl::init(""));
static cl::opt<std::string> probeOnly("probe-only",
                                      cl::desc("Only dump the probe with this tag"),
                                      cl::init(""));
static cl::opt<bool> failOnRace("fail-on-race",
                                cl::desc("Exit with 2 if a DMA race was seen"),
                                cl::init(false));

static int fail(const llvm::Twine &msg) {
  llvm::errs() << "npu-sim: " << msg << "\n";
  return 1;
}

static bool writeFile(const std::string &path, const std::vector<uint8_t> &bytes) {
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec);
  if (ec)
    return false;
  os.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
  return true;
}

static llvm::json::Value tensorIndex(const npu::sim::Tensor &t) {
  return llvm::json::Object{{"name", t.name},
                            {"shape", [&] { llvm::json::Array a; for (int64_t s : t.shape) a.push_back(s); return a; }()},
                            {"dtype", t.dtype},
                            {"cycle", t.cycle}};
}

int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "tiny NPU simulator\n");

  DialectRegistry registry;
  registry.insert<npu::NpuDialect, func::FuncDialect, arith::ArithDialect,
                  math::MathDialect, memref::MemRefDialect, scf::SCFDialect>();
  MLIRContext ctx(registry);
  llvm::SourceMgr sm;
  auto file = llvm::MemoryBuffer::getFileOrSTDIN(inputFile);
  if (!file)
    return fail("cannot read " + inputFile);
  sm.AddNewSourceBuffer(std::move(*file), llvm::SMLoc());
  SourceMgrDiagnosticHandler diag(sm, &ctx);
  OwningOpRef<ModuleOp> module = parseSourceFile<ModuleOp>(sm, &ctx);
  if (!module)
    return 1;

  func::FuncOp fn;
  for (auto f : module->getOps<func::FuncOp>())
    if (!f.isExternal() && (entry.empty() || f.getSymName() == entry)) {
      fn = f;
      break;
    }
  if (!fn)
    return fail("no function '" + entry + "' with a body");

  npu::sim::HwConfig cfg;
  if (!configPath.empty()) {
    auto buf = llvm::MemoryBuffer::getFile(configPath);
    if (!buf)
      return fail("cannot read " + configPath);
    auto json = llvm::json::parse((*buf)->getBuffer());
    if (!json)
      return fail(llvm::toString(json.takeError()));
    auto parsed = npu::sim::HwConfig::fromJson(*json);
    if (!parsed)
      return fail(llvm::toString(parsed.takeError()));
    cfg = *parsed;
  }

  std::vector<std::vector<uint8_t>> args;
  for (auto [i, t] : llvm::enumerate(fn.getFunctionType().getInputs())) {
    auto mt = dyn_cast<MemRefType>(t);
    if (!mt || !mt.hasStaticShape())
      return fail("argument #" + llvm::Twine(i) + " is not a static memref");
    int64_t bytes = *npu::getStaticByteSize(mt);
    std::vector<uint8_t> data(bytes, 0);
    if (!inDir.empty()) {
      llvm::SmallString<256> p(inDir);
      llvm::sys::path::append(p, "arg" + std::to_string(i) + ".bin");
      if (llvm::sys::fs::exists(p)) {
        auto buf = llvm::MemoryBuffer::getFile(p);
        if (!buf)
          return fail("cannot read " + p);
        if (static_cast<int64_t>((*buf)->getBufferSize()) != bytes)
          return fail(p + " has " + llvm::Twine((*buf)->getBufferSize()) +
                      " bytes, expected " + llvm::Twine(bytes));
        std::memcpy(data.data(), (*buf)->getBufferStart(), bytes);
      }
    }
    args.push_back(std::move(data));
  }

  npu::sim::RunResult result;
  if (failed(npu::sim::simulate(fn, cfg, args, result, !probeDir.empty(), probeOnly)))
    return 1;

  if (!outDir.empty()) {
    llvm::sys::fs::create_directories(outDir);
    for (size_t i = 0; i < args.size(); ++i) {
      llvm::SmallString<256> p(outDir);
      llvm::sys::path::append(p, "arg" + std::to_string(i) + ".bin");
      if (!writeFile(std::string(p), args[i]))
        return fail("cannot write " + p);
    }
    for (size_t i = 0; i < result.returns.size(); ++i) {
      llvm::SmallString<256> p(outDir);
      llvm::sys::path::append(p, "ret" + std::to_string(i) + ".bin");
      if (!writeFile(std::string(p), result.returns[i].bytes))
        return fail("cannot write " + p);
    }
  }
  if (!probeDir.empty()) {
    llvm::sys::fs::create_directories(probeDir);
    llvm::json::Array index;
    for (const auto &t : result.probes) {
      llvm::SmallString<256> p(probeDir);
      llvm::sys::path::append(p, t.name + ".bin");
      if (!writeFile(std::string(p), t.bytes))
        return fail("cannot write " + p);
      index.push_back(tensorIndex(t));
    }
    llvm::SmallString<256> p(probeDir);
    llvm::sys::path::append(p, "probes.json");
    std::error_code ec;
    llvm::raw_fd_ostream os(p, ec);
    if (ec)
      return fail("cannot write " + p);
    os << llvm::formatv("{0:2}", llvm::json::Value(std::move(index))) << "\n";
  }

  llvm::json::Value stats = result.stats.toJson(cfg);
  if (statsPath.empty()) {
    llvm::outs() << llvm::formatv("{0:2}", stats) << "\n";
  } else {
    std::error_code ec;
    llvm::raw_fd_ostream os(statsPath, ec);
    if (ec)
      return fail("cannot write " + statsPath);
    os << llvm::formatv("{0:2}", stats) << "\n";
  }
  if (result.stats.raceCount) {
    llvm::errs() << "npu-sim: " << result.stats.raceCount
                 << " DMA race(s) detected:\n";
    for (const auto &r : result.stats.races)
      llvm::errs() << "  " << r << "\n";
    if (failOnRace)
      return 2;
  }
  return 0;
}
