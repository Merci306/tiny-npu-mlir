#!/usr/bin/env python3
"""Apply the calibrated latency estimator sources to an openxla/xla checkout.

    python patches/apply_to_xla.py /path/to/xla

Copies calibrated_latency_estimator.{h,cc,_test.cc}, adds the two Bazel
targets, makes latency_hiding_scheduler_test depend on the new library and
appends the CalibratedEstimatorSizesWindowsByBytes test case. Idempotent.
The committed patch (patches/0001-calibrated-latency-estimator.patch) is the
`git format-patch` of exactly this change.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
PKG = os.path.join("xla", "hlo", "transforms", "hlo_scheduling")

BUILD_RULES = '''
cc_library(
    name = "calibrated_latency_estimator",
    srcs = ["calibrated_latency_estimator.cc"],
    hdrs = ["calibrated_latency_estimator.h"],
    deps = [
        ":hlo_schedule_graph",
        ":latency_estimator",
        "//xla:shape_util",
        "//xla/hlo/ir:hlo",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

xla_cc_test(
    name = "calibrated_latency_estimator_test",
    srcs = ["calibrated_latency_estimator_test.cc"],
    deps = [
        ":approximate_latency_estimator",
        ":calibrated_latency_estimator",
        "//xla:shape_util",
        "//xla/hlo/ir:hlo",
        "//xla/hlo/testlib:hlo_hardware_independent_test_base",
        "//xla/tests:xla_internal_test_main",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
    ],
)
'''


def main() -> int:
    xla = sys.argv[1]
    pkg = os.path.join(xla, PKG)
    for name in ("calibrated_latency_estimator.h", "calibrated_latency_estimator.cc",
                 "calibrated_latency_estimator_test.cc"):
        shutil.copy(os.path.join(SRC, PKG, name), os.path.join(pkg, name))

    build = os.path.join(pkg, "BUILD")
    text = open(build).read()
    if 'name = "calibrated_latency_estimator"' not in text:
        anchor = 'cc_library(\n    name = "async_tracker",'
        assert anchor in text, "BUILD layout changed"
        text = text.replace(anchor, BUILD_RULES.lstrip("\n") + "\n" + anchor, 1)
        test_anchor = 'name = "latency_hiding_scheduler_test",\n    srcs = ["latency_hiding_scheduler_test.cc"],\n    deps = [\n'
        assert test_anchor in text, "latency_hiding_scheduler_test rule changed"
        text = text.replace(test_anchor, test_anchor + '        ":approximate_latency_estimator",\n'
                            '        ":calibrated_latency_estimator",\n', 1)
        open(build, "w").write(text)

    test = os.path.join(pkg, "latency_hiding_scheduler_test.cc")
    src = open(test).read()
    if "CalibratedEstimatorSizesWindowsByBytes" not in src:
        anchor = '#include "xla/hlo/transforms/legalize_scheduling_annotations.h"\n'
        assert anchor in src
        new_includes = ('#include "xla/hlo/transforms/hlo_scheduling/approximate_latency_estimator.h"\n'
                        '#include "xla/hlo/transforms/hlo_scheduling/calibrated_latency_estimator.h"\n')
        if '/approximate_latency_estimator.h"' in src:
            new_includes = new_includes.split("\n", 1)[1]
        src = src.replace(anchor, new_includes + anchor, 1)
        tail = "}  // namespace\n}  // namespace xla\n"
        assert src.endswith(tail), "test file tail changed"
        case = open(os.path.join(SRC, "lhs_test_case.cc.inc")).read()
        src = src[: -len(tail)] + case + "\n" + tail
        open(test, "w").write(src)
    print("applied to", pkg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
