from decimal import Decimal
import unittest
from run_minilm_fusion_haiku_full import reserve,RESERVE,CAP


class SpendingBounds(unittest.TestCase):
    def test_all_fifty_queries_and_retries_reserved(self):
        for calls in range(100):self.assertEqual(Decimal(reserve(12000,calls)),RESERVE)
        self.assertLessEqual(100*RESERVE,CAP)
        for count,calls in [(40001,0),(0,0),(12000,100),(12000,-1)]:
            with self.assertRaises(ValueError):reserve(count,calls)


if __name__=='__main__':unittest.main()
