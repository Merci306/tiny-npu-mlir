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

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/log/check.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/hlo_scheduling/approximate_latency_estimator.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace xla {
namespace {

int64_t ShapeSizeBytes(const Shape& shape) {
  if (shape.IsTuple()) {
    int64_t total = 0;
    for (const Shape& s : shape.tuple_shapes()) {
      total += ShapeSizeBytes(s);
    }
    return total;
  }
  return shape.IsArray() ? ShapeUtil::ByteSizeOfElements(shape) : 0;
}

std::unique_ptr<CalibratedLatencyEstimator> MakeEstimator(
    absl::string_view spec) {
  auto table = CalibratedLatencyEstimator::ParseLinkTable(spec);
  CHECK_OK(table.status());
  return std::make_unique<CalibratedLatencyEstimator>(
      *table, std::make_unique<ApproximateLatencyEstimator>(), ShapeSizeBytes);
}

class CalibratedLatencyEstimatorTest : public HloHardwareIndependentTestBase {
 protected:
  auto Parse(absl::string_view text) {
    return ParseAndReturnVerifiedModule(text, GetModuleConfigForTest());
  }
};

TEST(CalibratedLatencyEstimatorParseTest, ParsesEntries) {
  auto table = CalibratedLatencyEstimator::ParseLinkTable(
      "all-gather:2:32.5:3.18; all-to-all:0:25:4");
  ASSERT_OK(table.status());
  EXPECT_DOUBLE_EQ((*table)[HloOpcode::kAllGather][2].alpha_us, 32.5);
  EXPECT_DOUBLE_EQ((*table)[HloOpcode::kAllGather][2].bus_bandwidth_gb_per_s,
                   3.18);
  EXPECT_DOUBLE_EQ((*table)[HloOpcode::kAllToAll][0].alpha_us, 25.0);
}

TEST(CalibratedLatencyEstimatorParseTest, RejectsBadEntries) {
  EXPECT_FALSE(CalibratedLatencyEstimator::ParseLinkTable("all-gather:2:1").ok());
  EXPECT_FALSE(
      CalibratedLatencyEstimator::ParseLinkTable("not-an-op:2:1:1").ok());
  EXPECT_FALSE(
      CalibratedLatencyEstimator::ParseLinkTable("all-gather:2:1:0").ok());
}

TEST(CalibratedLatencyEstimatorParseTest, WireFactors) {
  EXPECT_DOUBLE_EQ(
      CalibratedLatencyEstimator::WireFactor(HloOpcode::kAllGather, 4), 0.75);
  EXPECT_DOUBLE_EQ(
      CalibratedLatencyEstimator::WireFactor(HloOpcode::kAllReduce, 4), 1.5);
  EXPECT_DOUBLE_EQ(CalibratedLatencyEstimator::WireFactor(
                       HloOpcode::kCollectivePermute, 4),
                   1.0);
  EXPECT_DOUBLE_EQ(
      CalibratedLatencyEstimator::WireFactor(HloOpcode::kAllToAll, 1), 0.0);
}

constexpr absl::string_view kAllGatherModule = R"(
HloModule module, is_scheduled=true

add {
  x = f32[] parameter(0)
  y = f32[] parameter(1)
  ROOT s = f32[] add(x, y)
}

ENTRY entry {
  p0 = f32[8,256,256] parameter(0)
  p1 = f32[16,256,256] parameter(1)
  ag-small = (f32[8,256,256], f32[16,256,256]) all-gather-start(p0),
    replica_groups={{0,1}}, dimensions={0}
  ag-small-done = f32[16,256,256] all-gather-done(ag-small)
  ag-big = (f32[16,256,256], f32[32,256,256]) all-gather-start(p1),
    replica_groups={{0,1}}, dimensions={0}
  ag-big-done = f32[32,256,256] all-gather-done(ag-big)
  ar = f32[8,256,256] all-reduce-start(p0), replica_groups={{0,1}},
    to_apply=add
  ar-done = f32[8,256,256] all-reduce-done(ar)
  ROOT t = (f32[16,256,256], f32[32,256,256], f32[8,256,256])
    tuple(ag-small-done, ag-big-done, ar-done)
}
)";

TEST_F(CalibratedLatencyEstimatorTest, AllGatherLatencyFollowsBytes) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       Parse(kAllGatherModule));
  auto estimator = MakeEstimator("all-gather:2:30:3");
  // 2 MiB operand gathered over 2 devices: 4 MiB per device, half of it on
  // the wire -> 2097152 B / (3 GB/s) = 699.05 us, plus alpha.
  std::optional<double> small =
      estimator->CollectiveLatencyUs(*FindInstruction(module.get(), "ag-small"));
  std::optional<double> big =
      estimator->CollectiveLatencyUs(*FindInstruction(module.get(), "ag-big"));
  ASSERT_TRUE(small.has_value());
  ASSERT_TRUE(big.has_value());
  EXPECT_NEAR(*small, 30.0 + 2097152.0 / 3000.0, 1e-6);
  EXPECT_NEAR(*big, 30.0 + 2.0 * 2097152.0 / 3000.0, 1e-6);
}

TEST_F(CalibratedLatencyEstimatorTest, UncalibratedKindsFallBack) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       Parse(kAllGatherModule));
  auto estimator = MakeEstimator("all-gather:2:30:3");
  EXPECT_FALSE(
      estimator->CollectiveLatencyUs(*FindInstruction(module.get(), "ar"))
          .has_value());
  // Group size 4 is not calibrated and there is no wildcard entry.
  auto only4 = MakeEstimator("all-gather:4:30:3");
  EXPECT_FALSE(
      only4->CollectiveLatencyUs(*FindInstruction(module.get(), "ag-big"))
          .has_value());
  // ... but a wildcard matches.
  auto any = MakeEstimator("all-gather:0:30:3");
  EXPECT_TRUE(any->CollectiveLatencyUs(*FindInstruction(module.get(), "ag-big"))
                  .has_value());
}

TEST_F(CalibratedLatencyEstimatorTest, AllReduceUsesTwiceTheWireFactor) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       Parse(kAllGatherModule));
  auto estimator = MakeEstimator("all-reduce:2:10:2");
  // 2 MiB all-reduce over 2 devices: 2 * (1/2) * 2 MiB on the wire.
  std::optional<double> ar =
      estimator->CollectiveLatencyUs(*FindInstruction(module.get(), "ar"));
  ASSERT_TRUE(ar.has_value());
  EXPECT_NEAR(*ar, 10.0 + 2097152.0 / 2000.0, 1e-6);
}

TEST_F(CalibratedLatencyEstimatorTest, NodeCostIsDelegated) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       Parse(kAllGatherModule));
  auto estimator = MakeEstimator("all-gather:2:30:3");
  ApproximateLatencyEstimator approx;
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(estimator->NodeCost(root), approx.NodeCost(root));
  EXPECT_EQ(estimator->CyclesPerMicrosecond(), approx.CyclesPerMicrosecond());
}

}  // namespace
}  // namespace xla
