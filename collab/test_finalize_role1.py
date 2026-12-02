"""Guard the final report against stale or misleading bucket exports."""
import unittest

from .finalize_role1 import verify_rows


class FinalReportAuditTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(method="aa", seed=0, partition="common_neighbors", bucket="1",
                        size=4, hits=3, share=.25, hits50=.75, threshold=1.5)

    def test_csv_strings_and_row_order_are_accepted(self):
        other = dict(self.row, bucket="2-4")
        csv_rows = [{key: str(value) for key, value in row.items()} for row in (other, self.row)]
        verify_rows(csv_rows, [self.row, other])

    def test_missing_duplicate_and_wrong_cohort_are_rejected(self):
        for rows in ([], [self.row, self.row], [dict(self.row, bucket="0")]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                verify_rows(rows, [self.row])

    def test_stale_counts_metrics_and_thresholds_are_rejected(self):
        for field in ("size", "hits", "share", "hits50", "threshold"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_rows([dict(self.row, **{field: self.row[field] + .1})], [self.row])

    def test_empty_bucket_is_na_instead_of_zero_performance(self):
        empty = dict(self.row, size=0, hits=0, share=0, hits50=None)
        verify_rows([dict(empty, hits50="")], [empty])
        with self.assertRaises(ValueError):
            verify_rows([dict(empty, hits50=0)], [empty])


if __name__ == "__main__":
    unittest.main()
