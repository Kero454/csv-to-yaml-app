import os
import random
import sys
import unittest
from dataclasses import replace
from datetime import datetime, time, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.update_policies import PolicyConfig, UpdateState, should_update  # noqa: E402

NOW = datetime(2026, 1, 1, 12, 0)
GOOD = UpdateState(now=NOW, last_update=NOW - timedelta(hours=2), current_error=1.0,
                   candidate_error=0.9, cpu_percent=20, memory_percent=30)


class UpdatePoliciesTest(unittest.TestCase):
    def check(self, policy, expected, cfg=None, **changes):
        self.assertEqual(should_update(policy, replace(GOOD, **changes), cfg)[0], expected)

    def test_always_and_never(self):
        self.check('always', True, cpu_percent=99, candidate_error=5.0)
        self.check('never', False)

    def test_random_is_repeatable_and_near_half(self):
        def draws():
            rng = random.Random(1)
            return [should_update('random', GOOD, rng=rng)[0] for _ in range(1000)]
        self.assertEqual(draws(), draws())
        self.assertTrue(400 < sum(draws()) < 600)

    def test_periodic(self):
        self.check('periodic', True)
        self.check('periodic', False, last_update=NOW - timedelta(minutes=59))

    def test_accuracy_threshold(self):
        self.check('accuracy_threshold', True)
        self.check('accuracy_threshold', False, candidate_error=0.99)
        self.check('accuracy_threshold', False, candidate_error=1.1)
        self.check('accuracy_threshold', False, candidate_error=None)

    def test_load_aware(self):
        self.check('load_aware', True)
        self.check('load_aware', False, cpu_percent=90)
        self.check('load_aware', False, memory_percent=90)
        self.check('load_aware', False, cpu_percent=None)

    def test_combined_needs_both(self):
        self.check('combined', True)
        self.check('combined', False, cpu_percent=90)
        self.check('combined', False, candidate_error=1.0)

    def test_maintenance_window(self):
        self.check('maintenance_window', False)
        self.check('maintenance_window', True, now=datetime(2026, 1, 1, 2, 0))
        overnight = PolicyConfig(window_start=time(22, 0), window_end=time(4, 0))
        self.check('maintenance_window', True, overnight, now=datetime(2026, 1, 1, 23, 0))
        self.check('maintenance_window', True, overnight, now=datetime(2026, 1, 1, 3, 0))
        self.check('maintenance_window', False, overnight)


if __name__ == '__main__':
    unittest.main()
