"""Checks for success-rate denominators and complete histogram coverage."""
import unittest
from util.evals.report import selection_success, error_histogram


class ReportingTests(unittest.TestCase):
    def test_only_manually_annotated_blades_count(self):
        rows = [dict(automatic_status='ok', manual_status='annotated'),
                dict(automatic_status='failed', manual_status='annotated'),
                dict(automatic_status='failed', manual_status='unobservable'),
                dict(automatic_status='ok', manual_status='unobservable'),
                dict(automatic_status='pending', manual_status='annotated')]
        result = selection_success(rows)
        self.assertEqual(result['total_instances'], 3)
        self.assertEqual(result['succeeded'], 1)
        self.assertEqual(result['failed'], 1)
        self.assertEqual(result['pending'], 1)
        self.assertEqual(result['attempted'], 2)
        self.assertAlmostEqual(result['success_rate'], 1/3)

    def test_no_annotations_has_no_success_rate(self):
        self.assertIsNone(selection_success([])['success_rate'])
        self.assertIsNone(selection_success([dict(automatic_status='ok', manual_status='unobservable')])['success_rate'])

    def test_histogram_includes_zero_maximum_and_outlier(self):
        result = error_histogram([0, 1, 1, 2, 1000])
        self.assertEqual(len(result['frequencies']), 10)
        self.assertEqual(len(result['bin_edges_px']), 11)
        self.assertEqual(sum(result['frequencies']), 5)
        self.assertEqual(result['bin_edges_px'][0], 0)
        self.assertEqual(result['bin_edges_px'][-1], 1000)
        self.assertEqual(result['frequencies'][-1], 1)

    def test_zero_and_empty_distributions(self):
        for values in ([], [0, 0], [5, 5]):
            with self.subTest(values=values):
                result = error_histogram(values)
                self.assertEqual(sum(result['frequencies']), len(values))
                self.assertEqual(len(result['frequencies']), 10)
                self.assertTrue(all(b>a for a,b in zip(result['bin_edges_px'],result['bin_edges_px'][1:])))


if __name__ == '__main__':
    unittest.main()
