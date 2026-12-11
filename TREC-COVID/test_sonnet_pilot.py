"""Offline checks of Sonnet-specific spending bounds and reuse of validation."""
from decimal import Decimal
import unittest
from sonnet_pilot_support import Budget,usage_cost,CAP


class SonnetPilotChecks(unittest.TestCase):
    def test_five_queries_and_all_five_retries_fit(self):
        b=Budget()
        for _ in range(10):b.authorize(15000)
        self.assertLessEqual(b.reserved,CAP)
        self.assertEqual(b.reserved,Decimal('0.60240'))
        with self.assertRaises(ValueError):b.authorize(15000)
        for v in [0,20001,None,'10000']:
            with self.assertRaises(ValueError):Budget().authorize(v)

    def test_usage_cost_includes_output_and_rejects_unreserved_usage(self):
        self.assertEqual(usage_cost({'input_tokens':10000,'output_tokens':200}),Decimal('.022'))
        for u in [{'input_tokens':25001,'output_tokens':100},{'input_tokens':1000,'output_tokens':1025},
                  {'input_tokens':1000,'output_tokens':100,'cache_read_input_tokens':1}]:
            with self.assertRaises(ValueError):usage_cost(u)


if __name__=='__main__':unittest.main()
