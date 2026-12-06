# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task observations for analyzing RoboTwin rollouts at action boundaries."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HammerSample:
    step: int
    head_height_m: float
    xy_error_m: float
    hits_block: bool


class BeatBlockHammerDiagnostics:
    # RoboTwin's task oracle compares each XY component to 2 cm. Raising the
    # hammer head by 2 cm is a separate diagnostic milestone, not a grasp test.
    alignment_tolerance_m = 0.02
    lift_threshold_m = 0.02

    def __init__(self) -> None:
        self.samples: list[HammerSample] = []

    def observe(self, env, step: int) -> None:
        hammer = env.hammer.get_functional_point(0, "pose").p
        block = env.block.get_functional_point(1, "pose").p
        error = float(max(abs(hammer[:2] - block[:2])))
        contact = env.check_actors_contact(env.hammer.get_name(), env.block.get_name())
        self.samples.append(HammerSample(step, float(hammer[2]), error, bool(contact)))

    def summary(self) -> dict:
        if not self.samples:
            return {}

        start, last = self.samples[0], self.samples[-1]
        lifted = next((sample for sample in self.samples
                       if sample.head_height_m - start.head_height_m >= self.lift_threshold_m), None)
        aligned = next((sample for sample in self.samples
                        if sample.xy_error_m < self.alignment_tolerance_m), None)
        contact = next((sample for sample in self.samples if sample.hits_block), None)
        hit = next((sample for sample in self.samples
                    if sample.hits_block and sample.xy_error_m < self.alignment_tolerance_m), None)
        closest = min(self.samples, key=lambda sample: sample.xy_error_m)
        if hit:
            observed_stage = "aligned_contact"
        elif aligned:
            observed_stage = "alignment_without_aligned_contact"
        elif lifted:
            observed_stage = "lift_without_alignment"
        else:
            observed_stage = "no_lift_or_alignment_observed"

        return {
            "observed_stage": observed_stage,
            "observed_through_step": last.step,
            "first_lift_step": lifted.step if lifted else None,
            "first_alignment_step": aligned.step if aligned else None,
            "first_contact_step": contact.step if contact else None,
            "first_aligned_contact_step": hit.step if hit else None,
            "closest_alignment_step": closest.step,
            "closest_xy_error_m": closest.xy_error_m,
            "final_xy_error_m": last.xy_error_m,
            "max_head_rise_m": max(sample.head_height_m for sample in self.samples) - start.head_height_m,
            "alignment_tolerance_m": self.alignment_tolerance_m,
            "lift_threshold_m": self.lift_threshold_m,
        }


def make_task_diagnostics(task_name: str) -> BeatBlockHammerDiagnostics | None:
    if task_name == "beat_block_hammer":
        return BeatBlockHammerDiagnostics()
    return None
