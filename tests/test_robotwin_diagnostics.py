# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from examples.robotwin.diagnostics import HammerSample, make_task_diagnostics


def test_hammer_diagnostics_separate_alignment_and_contact():
    diagnostic = make_task_diagnostics("beat_block_hammer")
    diagnostic.samples.extend([
        HammerSample(0, 0.8, 0.1, False),
        HammerSample(2, 0.84, 0.06, True),
        HammerSample(4, 0.85, 0.01, False),
    ])
    result = diagnostic.summary()
    assert result["observed_stage"] == "alignment_without_aligned_contact"
    assert result["first_lift_step"] == 2
    assert result["first_contact_step"] == 2
    assert result["first_alignment_step"] == 4
    assert result["first_aligned_contact_step"] is None

    diagnostic.samples.append(HammerSample(5, 0.82, 0.005, True))
    result = diagnostic.summary()
    assert result["observed_stage"] == "aligned_contact"
    assert result["closest_alignment_step"] == 5
    assert result["first_aligned_contact_step"] == 5
