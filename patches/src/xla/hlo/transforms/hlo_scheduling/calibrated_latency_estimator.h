/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_HLO_TRANSFORMS_HLO_SCHEDULING_CALIBRATED_LATENCY_ESTIMATOR_H_
#define XLA_HLO_TRANSFORMS_HLO_SCHEDULING_CALIBRATED_LATENCY_ESTIMATOR_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/hlo_scheduling/hlo_schedule_graph.h"
#include "xla/hlo/transforms/hlo_scheduling/latency_estimator.h"
#include "xla/shape.h"

namespace xla {

// Latency estimator whose async-collective latencies come from measured link
// parameters, one alpha-beta model per collective kind and group size:
//
//   latency_us = alpha_us + wire_bytes / bus_bandwidth
//
// wire_bytes uses the ring factors of nccl-tests: (n-1)/n of the per-device
// buffer for all-gather, reduce-scatter and all-to-all, 2(n-1)/n for
// all-reduce and 1 for collective-permute. The per-device buffer is the
// gathered output for all-gather and the operand size otherwise.
//
// Everything else (node costs, pairs of uncalibrated kinds, non-async edges)
// is delegated to `fallback`. Latencies are expressed in the fallback's cycles
// (latency_us * fallback->CyclesPerMicrosecond()), so the scheduler compares
// them with node costs of the same unit.
//
// Motivation: the T-shirt-size estimator used on GPUs without an analytical
// model gives every collective the same latency (kHighLatency), whatever its
// size and whatever the interconnect, so a 64 KiB and a 64 MiB all-to-all get
// the same overlap window.
class CalibratedLatencyEstimator : public LatencyEstimator {
 public:
  struct LinkParams {
    double alpha_us = 0.0;
    double bus_bandwidth_gb_per_s = 0.0;
  };
  // Group size -> parameters; group size 0 matches any group size.
  using KindTable = absl::flat_hash_map<int64_t, LinkParams>;
  using LinkTable = absl::flat_hash_map<HloOpcode, KindTable>;
  using ShapeSizeFunction = std::function<int64_t(const Shape&)>;

  static constexpr absl::string_view kName = "calibrated";

  CalibratedLatencyEstimator(
      LinkTable table, std::unique_ptr<LatencyEstimator> fallback,
      ShapeSizeFunction shape_size,
      GetCanonicalAsyncOpFunc func = DefaultGetCanonicalAsyncOp);

  // Parses "kind:n:alpha_us:busbw_GBps;..." where kind is an HLO opcode name
  // (all-gather, all-reduce, reduce-scatter, all-to-all, collective-permute)
  // and n == 0 matches any group size, e.g.
  // "all-to-all:2:25.3:3.93;all-gather:0:32.5:3.18".
  static absl::StatusOr<LinkTable> ParseLinkTable(absl::string_view spec);

  // Fraction of the per-device buffer each device sends in a ring algorithm.
  static double WireFactor(HloOpcode kind, int64_t group_size);

  // Number of devices in each group of `collective` (2 for permutes).
  static int64_t GroupSize(const HloInstruction& collective);

  // Per-device payload of `collective` in bytes (nccl-tests convention).
  int64_t PayloadBytes(const HloInstruction& collective, HloOpcode kind,
                       int64_t group_size) const;

  // Calibrated latency in microseconds of the async collective started by
  // `start` (an async-start or a *-start op), or nullopt if its kind and
  // group size are not in the table.
  std::optional<double> CollectiveLatencyUs(const HloInstruction& start) const;

  TimeCost GetLatencyBetween(const HloGraphNode& from,
                             const HloGraphNode& target) const override;
  TimeCost NodeCost(const HloInstruction* instr) const override;
  int CyclesPerMicrosecond() const override;

 private:
  LinkTable table_;
  std::unique_ptr<LatencyEstimator> fallback_;
  ShapeSizeFunction shape_size_;
};

}  // namespace xla

#endif  // XLA_HLO_TRANSFORMS_HLO_SCHEDULING_CALIBRATED_LATENCY_ESTIMATOR_H_
