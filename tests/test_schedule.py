"""r(t) and rho(t) arithmetic, and the guards around degenerate configurations."""

from __future__ import annotations

import unittest

from models.masking.schedule import LearnedFraction, Schedule


class TestSchedule(unittest.TestCase):
    def test_hold_then_linear_decay_reaching_final_at_the_last_epoch(self):
        schedule = Schedule(start=1.0, final=0.5, warmup_epochs=3, total_epochs=10)
        self.assertEqual([schedule.at(e) for e in range(4)], [1.0] * 4)
        self.assertAlmostEqual(schedule.at(9), 0.5)
        # Monotone through the decay, with no jump at the hand-off.
        values = [schedule.at(e) for e in range(10)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_clamps_outside_the_run(self):
        schedule = Schedule(start=0.9, final=0.4, warmup_epochs=2, total_epochs=8)
        self.assertEqual(schedule.at(-5), 0.9)
        self.assertEqual(schedule.at(500), 0.4)

    def test_constant_schedule(self):
        schedule = Schedule.constant(0.75, 10)
        self.assertEqual({schedule.at(e) for e in range(10)}, {0.75})

    def test_num_masked_keeps_one_patch_visible_and_one_masked(self):
        """A decay schedule that touches 0 or 1 would make the objective
        undefined -- nothing to reconstruct, or nothing to reconstruct from."""
        schedule = Schedule(start=1.0, final=0.0, warmup_epochs=0, total_epochs=10)
        for epoch in range(10):
            k = schedule.num_masked(epoch, 196)
            self.assertGreaterEqual(k, 1)
            self.assertLessEqual(k, 195)

    def test_deliberate_degenerate_constant_is_still_reachable(self):
        """An explicitly constant 0.0 or 1.0 is a configuration someone may want
        to run and observe; only an accidental endpoint of a decay is clamped."""
        self.assertEqual(Schedule.constant(1.0, 10).num_masked(0, 196), 196)
        self.assertEqual(Schedule.constant(0.0, 10).num_masked(0, 196), 0)

    def test_rejects_a_warmup_that_swallows_the_decay(self):
        with self.assertRaises(ValueError):
            Schedule(start=1.0, final=0.5, warmup_epochs=50, total_epochs=10)

    def test_rejects_out_of_range_values(self):
        with self.assertRaises(ValueError):
            Schedule(start=1.5, final=0.5, warmup_epochs=0, total_epochs=10)

    def test_end_epoch_ramps_then_holds(self):
        """Ramp over the first half of a run, then hold: the curriculum's alpha."""
        schedule = Schedule(start=0.0, final=0.5, warmup_epochs=0, end_epoch=249,
                            total_epochs=500)
        self.assertEqual(schedule.at(0), 0.0)
        self.assertAlmostEqual(schedule.at(124), 0.5 * 124 / 249)
        self.assertAlmostEqual(schedule.at(249), 0.5)
        self.assertEqual({schedule.at(e) for e in range(249, 500)}, {0.5})
        values = [schedule.at(e) for e in range(500)]
        self.assertEqual(values, sorted(values))

    def test_hold_then_ramp_over_the_second_half(self):
        """Unset end_epoch keeps the old behaviour: final at the last epoch."""
        schedule = Schedule(start=0.0, final=0.5, warmup_epochs=250, total_epochs=500)
        self.assertEqual({schedule.at(e) for e in range(251)}, {0.0})
        self.assertAlmostEqual(schedule.at(499), 0.5)
        self.assertGreater(schedule.at(251), 0.0)

    def test_rejects_an_end_epoch_outside_the_ramp(self):
        for end in (0, 5, 10):   # at the hold, before it, past the last epoch
            with self.assertRaises(ValueError):
                Schedule(start=0.0, final=0.5, warmup_epochs=5, end_epoch=end,
                         total_epochs=10)

    def test_from_config_reads_end_epoch(self):
        schedule = Schedule.from_config(
            {"start": 0.0, "final": 0.5, "warmup_epochs": 0, "end_epoch": 4},
            total_epochs=10)
        self.assertAlmostEqual(schedule.at(4), 0.5)
        self.assertAlmostEqual(schedule.at(9), 0.5)
        self.assertIsNone(Schedule.from_config({}, total_epochs=10).end_epoch)

    def test_from_config_defaults_to_a_constant_mae_ratio(self):
        schedule = Schedule.from_config({}, total_epochs=10)
        self.assertEqual(schedule.start, 0.75)
        self.assertEqual(schedule.final, 0.75)


class TestLearnedFraction(unittest.TestCase):
    def test_default_is_fully_learned_from_epoch_zero(self):
        fraction = LearnedFraction.default(10)
        self.assertEqual({fraction.at(e) for e in range(10)}, {1.0})

    def test_maskvlm_curriculum_starts_fully_random(self):
        """The predecessor's config ramped random_ratio 1.0 -> 0.5 with a
        25-epoch hold, i.e. rho 0.0 -> 0.5: the learned scorer was bypassed
        entirely for 25 of 50 epochs and never chose more than half the budget."""
        fraction = LearnedFraction.maskvlm_curriculum(50)
        self.assertEqual(fraction.at(0), 0.0)
        self.assertEqual(fraction.at(25), 0.0)
        self.assertAlmostEqual(fraction.at(49), 0.5)

    def test_num_learned_never_exceeds_the_budget(self):
        fraction = LearnedFraction.constant(1.0, 10, name="learned_fraction")
        for k in (0, 1, 98, 196):
            self.assertLessEqual(fraction.num_learned(0, k), k)
            self.assertGreaterEqual(fraction.num_learned(0, k), 0)


class TestMaskVLMLiteral(unittest.TestCase):
    def test_literal_ratio_ramp_is_available_and_documented_as_degenerate(self):
        """The brief's literal 1.0 -> 0.5 mask-ratio ramp is expressible.

        It masks every patch for the hold period, which leaves the encoder with
        no visible tokens and gives the scorer no gradient that distinguishes
        patches. Kept reachable for reproduction, not as a default.
        """
        schedule = Schedule.maskvlm_literal(total_epochs=50)
        self.assertEqual(schedule.num_masked(0, 196), 195)   # clamped off 196
        self.assertEqual(schedule.at(25), 1.0)
        self.assertAlmostEqual(schedule.at(49), 0.5)


if __name__ == "__main__":
    unittest.main()
