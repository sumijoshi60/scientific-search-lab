"""Offline checks for the full-study spending and retry bounds."""
from decimal import Decimal
import unittest
from run_minilm_haiku_full import reserve, RESERVE, CAP


class BudgetTests(unittest.TestCase):
    def test_all_possible_attempts_stay_under_total_cap(self):
        rows=[];pilot=Decimal('0.0056857')
        for i in range(90):
            amount=reserve(12000,rows,pilot)
            self.assertEqual(Decimal(amount),RESERVE)
            rows.append({'maximum_reserved_usd':amount})
        self.assertLess(pilot+90*RESERVE,CAP)
        with self.assertRaises(ValueError):reserve(12000,rows,pilot)

    def test_input_and_resume_reservations_checked(self):
        for value in [0,40001,-1,None,'12000']:
            with self.assertRaises(ValueError):reserve(value,[],Decimal(0))
        with self.assertRaises(ValueError):reserve(1000,[{'maximum_reserved_usd':'0.60'}],Decimal(0))


if __name__=='__main__':unittest.main()
