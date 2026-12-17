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

#include "xla/hlo/transforms/hlo_scheduling/calibrated_latency_estimator.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/transforms/hlo_scheduling/hlo_schedule_graph.h"
#include "xla/hlo/transforms/hlo_scheduling/latency_estimator.h"

namespace xla {

CalibratedLatencyEstimator::CalibratedLatencyEstimator(
    LinkTable table, std::unique_ptr<LatencyEstimator> fallback,
    ShapeSizeFunction shape_size, GetCanonicalAsyncOpFunc func)
    : LatencyEstimator(std::move(func)),
      table_(std::move(table)),
      fallback_(std::move(fallback)),
      shape_size_(std::move(shape_size)) {}

absl::StatusOr<CalibratedLatencyEstimator::LinkTable>
CalibratedLatencyEstimator::ParseLinkTable(absl::string_view spec) {
  LinkTable table;
  for (absl::string_view entry :
       absl::StrSplit(spec, ';', absl::SkipWhitespace())) {
    std::vector<absl::string_view> fields = absl::StrSplit(entry, ':');
    if (fields.size() != 4) {
      return absl::InvalidArgumentError(absl::StrCat(
          "expected kind:n:alpha_us:busbw_GBps, got '", entry, "'"));
    }
    for (absl::string_view& field : fields) {
      field = absl::StripAsciiWhitespace(field);
    }
    absl::StatusOr<HloOpcode> kind = StringToHloOpcode(fields[0]);
    if (!kind.ok()) {
      return kind.status();
    }
    int64_t group_size = 0;
    double alpha_us = 0.0;
    double busbw = 0.0;
    if (!absl::SimpleAtoi(fields[1], &group_size) || group_size < 0 ||
        !absl::SimpleAtod(fields[2], &alpha_us) || alpha_us < 0.0 ||
        !absl::SimpleAtod(fields[3], &busbw) || busbw <= 0.0) {
      return absl::InvalidArgumentError(
          absl::StrCat("bad numbers in link table entry '", entry, "'"));
    }
    table[*kind][group_size] = LinkParams{alpha_us, busbw};
  }
  return table;
}

double CalibratedLatencyEstimator::WireFactor(HloOpcode kind,
                                              int64_t group_size) {
  if (group_size <= 1) {
    return 0.0;
  }
  const double n = static_cast<double>(group_size);
  switch (kind) {
    case HloOpcode::kAllGather:
    case HloOpcode::kReduceScatter:
    case HloOpcode::kAllToAll:
    case HloOpcode::kRaggedAllToAll:
      return (n - 1.0) / n;
    case HloOpcode::kAllReduce:
      return 2.0 * (n - 1.0) / n;
    default:
      return 1.0;
  }
}

int64_t CalibratedLatencyEstimator::GroupSize(const HloInstruction& collective) {
  if (const auto* coll = DynCast<HloCollectiveInstruction>(&collective)) {
    if (!coll->replica_groups().empty()) {
      return coll->replica_groups()[0].replica_ids_size();
    }
    // Empty replica groups: every participant of the program.
    const HloModule* module = collective.GetModule();
    if (module != nullptr) {
      return module->config().num_partitions() *
             module->config().replica_count();
    }
    return 1;
  }
  switch (collective.opcode()) {
    case HloOpcode::kCollectivePermute:
    case HloOpcode::kCollectivePermuteStart:
    case HloOpcode::kSend:
    case HloOpcode::kRecv:
      return 2;
    default:
      return 1;
  }
}

int64_t CalibratedLatencyEstimator::PayloadBytes(
    const HloInstruction& collective, HloOpcode kind,
    int64_t group_size) const {
  int64_t bytes = 0;
  for (const HloInstruction* operand : collective.operands()) {
    bytes += shape_size_(operand->shape());
  }
  return kind == HloOpcode::kAllGather ? bytes * group_size : bytes;
}

std::optional<double> CalibratedLatencyEstimator::CollectiveLatencyUs(
    const HloInstruction& start) const {
  const CanonicalAsyncOp op = GetCanonicalAsyncOp(start);
  if (op.outer != HloOpcode::kAsyncStart) {
    return std::nullopt;
  }
  auto kind_it = table_.find(op.inner);
  if (kind_it == table_.end()) {
    return std::nullopt;
  }
  const HloInstruction* collective = start.opcode() == HloOpcode::kAsyncStart
                                         ? start.async_wrapped_instruction()
                                         : &start;
  const int64_t n = GroupSize(*collective);
  auto params = kind_it->second.find(n);
  if (params == kind_it->second.end()) {
    params = kind_it->second.find(0);
  }
  if (params == kind_it->second.end()) {
    return std::nullopt;
  }
  const double wire_bytes =
      static_cast<double>(PayloadBytes(*collective, op.inner, n)) *
      WireFactor(op.inner, n);
  // 1 GB/s == 1e3 bytes per microsecond.
  return params->second.alpha_us +
         wire_bytes / (params->second.bus_bandwidth_gb_per_s * 1e3);
}

LatencyEstimator::TimeCost CalibratedLatencyEstimator::GetLatencyBetween(
    const HloGraphNode& from, const HloGraphNode& target) const {
  if (IsAsyncPair(from, target)) {
    if (std::optional<double> us = CollectiveLatencyUs(from.GetInstr())) {
      return *us * CyclesPerMicrosecond();
    }
  }
  return fallback_->GetLatencyBetween(from, target);
}

LatencyEstimator::TimeCost CalibratedLatencyEstimator::NodeCost(
    const HloInstruction* instr) const {
  return fallback_->NodeCost(instr);
}

int CalibratedLatencyEstimator::CyclesPerMicrosecond() const {
  return fallback_->CyclesPerMicrosecond();
}

}  // namespace xla
