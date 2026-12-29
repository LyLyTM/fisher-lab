import unittest
from fractions import Fraction

from fisher_lab.core import (
    mild_tradeoff,
    implied_accuracy_ladder,
    harmful_gap,
    excess_ratio,
    seed_sign_evidence,
    wilson,
    kl_drift,
    ifeval_recovery,
    rounding_intervals,
)


class TestMildTradeoff(unittest.TestCase):
    def test_exchange_ratio(self):
        t = mild_tradeoff()
        self.assertEqual(t["gain_sacrificed"], Fraction(1, 4))
        self.assertEqual(t["rise_residual"], Fraction(1, 5))
        self.assertEqual(t["exchange_ratio"], Fraction(16, 5))


class TestAccuracyLadder(unittest.TestCase):
    def test_baseline_and_full(self):
        a = implied_accuracy_ladder()
        self.assertEqual(a["baseline"], Fraction(232, 5))       # 46,4
        self.assertEqual(a["full_finetune"], Fraction(103, 2))  # 51,5

    def test_mild_accuracy(self):
        a = implied_accuracy_ladder()
        self.assertEqual(a["mild_kept_points"], Fraction(153, 40))   # 3,825
        self.assertEqual(a["mild_accuracy"], Fraction(2009, 40))     # 50,225

    def test_strong_fraction(self):
        a = implied_accuracy_ladder()
        self.assertEqual(a["strong_kept_fraction"], Fraction(8, 51))
        self.assertEqual(a["strong_sacrificed_fraction"], Fraction(43, 51))


class TestHarmfulGap(unittest.TestCase):
    def test_diff_and_relative(self):
        h = harmful_gap()
        self.assertEqual(h["diff_points"], Fraction(25, 2))
        self.assertEqual(h["relative_cut"], Fraction(125, 461))
        self.assertEqual(h["ratio"], Fraction(336, 461))

    def test_per_distance(self):
        h = harmful_gap()
        self.assertEqual(h["per_distance_ratio"], Fraction(112, 461))
        self.assertEqual(h["per_distance_advantage"], Fraction(461, 112))

    def test_excess_depends_on_baseline(self):
        self.assertEqual(excess_ratio(30), Fraction(36, 161))
        self.assertEqual(excess_ratio(33), Fraction(6, 131))
        self.assertGreater(excess_ratio(30), 4 * excess_ratio(33))


class TestSeeds(unittest.TestCase):
    def test_sign(self):
        s = seed_sign_evidence()
        self.assertEqual(s["sign_p_one_sided"], Fraction(1, 32))
        self.assertEqual(s["total_diff_points"], Fraction(125, 2))

    def test_extreme_split_sums(self):
        s = seed_sign_evidence()
        small, big = s["extreme_split_example"]
        self.assertEqual(4 * small + big, s["total_diff_points"])

    def test_wilson_five_of_five(self):
        lo, hi = wilson(5, 5)
        self.assertAlmostEqual(lo, 0.5655, places=3)
        self.assertAlmostEqual(hi, 1.0, places=9)


class TestKlDrift(unittest.TestCase):
    def test_bounds(self):
        k = kl_drift()
        self.assertEqual(k["cfp_share_ceiling"], Fraction(1, 7))
        self.assertEqual(k["reduction_floor"], Fraction(6, 7))

    def test_per_epoch_factor(self):
        self.assertAlmostEqual(kl_drift()["per_epoch_factor_toy"], 1.4758, places=3)


class TestIfeval(unittest.TestCase):
    def test_gain(self):
        r = ifeval_recovery()
        self.assertEqual(r["gain_points"], Fraction(313, 10))
        self.assertEqual(r["ratio"], Fraction(433, 120))
        self.assertEqual(r["error_cut"], Fraction(313, 880))
        self.assertEqual(r["countdown_sacrificed"], Fraction(18, 100))

    def test_recovery_fraction_toy(self):
        r = ifeval_recovery(original_ifeval=80)
        self.assertEqual(r["recovery_fraction_toy"], Fraction(313, 680))


class TestRounding(unittest.TestCase):
    def test_intervals(self):
        r = rounding_intervals()
        self.assertEqual(r["harm_diff_interval"], (Fraction(62, 5), Fraction(63, 5)))
        lo, hi = r["strong_kept_interval"]
        self.assertAlmostEqual(float(lo), 0.1456, places=3)
        self.assertAlmostEqual(float(hi), 0.1683, places=3)
        self.assertEqual(
            r["countdown_retained_interval"],
            (Fraction(163, 200), Fraction(33, 40)),
        )


if __name__ == "__main__":
    unittest.main()
