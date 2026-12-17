
// The T-shirt-size estimator gives every async collective the same latency
// (kHighLatency), so nothing tells the scheduler that a 4-MiB all-gather needs
// more overlap than a 32-byte one; with this graph it even puts most of the
// convolutions in the small gather's window. A link-calibrated estimator
// (alpha-beta per collective kind and group size, e.g. fitted to nccl-tests)
// makes the big gather's window large enough to cover its latency.
TEST_F(LatencyHidingSchedulerTest, CalibratedEstimatorSizesWindowsByBytes) {
  constexpr absl::string_view kHlo = R"(
HloModule module, is_scheduled=true

ENTRY entry {
  p0 = f32[16,64,256]{2,1,0} parameter(0)
  p1 = f32[16,64,256]{2,1,0} parameter(1)
  p2 = f32[4]{0} parameter(2)
  p3 = f32[8,256,256]{2,1,0} parameter(3)
  ag-small = (f32[4]{0}, f32[8]{0}) all-gather-start(p2),
    replica_groups={{0,1}}, dimensions={0}
  ag-small-done = f32[8]{0} all-gather-done(ag-small)
  ag-big = (f32[8,256,256]{2,1,0}, f32[16,256,256]{2,1,0})
    all-gather-start(p3), replica_groups={{0,1}}, dimensions={0}
  ag-big-done = f32[16,256,256]{2,1,0} all-gather-done(ag-big)
  c0 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c1 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c2 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c3 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c4 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  c5 = f32[16,256,256]{2,1,0} convolution(p0, p1),
    window={size=16 stride=15 lhs_dilate=16}, dim_labels=0fb_0io->0fb
  ROOT t = (f32[8]{0}, f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0},
    f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0},
    f32[16,256,256]{2,1,0}, f32[16,256,256]{2,1,0})
    tuple(ag-small-done, ag-big-done, c0, c1, c2, c3, c4, c5)
}
)";
  auto convolutions_between = [](absl::Span<HloInstruction* const> sequence,
                                 absl::string_view start,
                                 absl::string_view done) {
    const int begin = GetIndex(sequence, start);
    const int end = GetIndex(sequence, done);
    int count = 0;
    for (int i = std::min(begin, end) + 1; i < std::max(begin, end); ++i) {
      count += sequence[i]->opcode() == HloOpcode::kConvolution;
    }
    return count;
  };
  // Returns {convolutions in the small window, in the big window}.
  auto schedule = [&](std::unique_ptr<LatencyEstimator> estimator)
      -> absl::StatusOr<std::pair<int, int>> {
    ABSL_ASSIGN_OR_RETURN(auto module, ParseHloText(kHlo));
    ABSL_RETURN_IF_ERROR(
        RunScheduler(module.get(), GetDefaultSchedConfig(),
                     std::move(estimator))
            .status());
    const std::vector<HloInstruction*>& sequence =
        module->schedule().sequence(module->entry_computation()).instructions();
    return std::make_pair(
        convolutions_between(sequence, "ag-small", "ag-small-done"),
        convolutions_between(sequence, "ag-big", "ag-big-done"));
  };

  ASSERT_OK_AND_ASSIGN(auto tshirt,
                       schedule(std::make_unique<ApproximateLatencyEstimator>()));
  // 0.2 GB/s bus bandwidth: 10.1 us for the 32-byte gather, 10.5 ms (about
  // two 5000-cycle convolutions) for the 4-MiB one.
  ASSERT_OK_AND_ASSIGN(auto table, CalibratedLatencyEstimator::ParseLinkTable(
                                       "all-gather:2:10:0.2"));
  ASSERT_OK_AND_ASSIGN(
      auto calibrated,
      schedule(std::make_unique<CalibratedLatencyEstimator>(
          table, std::make_unique<ApproximateLatencyEstimator>(),
          ShapeSizeBytes)));
  SCOPED_TRACE(absl::StrCat("convolutions in windows (small, big): T-shirt (",
                            tshirt.first, ", ", tshirt.second,
                            "), calibrated (", calibrated.first, ", ",
                            calibrated.second, ")"));
  // T-shirt sizes: the 32-byte gather gets more compute than the 4-MiB one.
  EXPECT_LT(tshirt.second, tshirt.first);
  // Calibrated: at least the two convolutions that cover 10.5 ms of
  // latency go into the big gather's window, and it is no smaller than the
  // small gather's.
  EXPECT_GE(calibrated.second, 2);
  EXPECT_GT(calibrated.second, tshirt.second);
  EXPECT_GE(calibrated.second, calibrated.first);
}
