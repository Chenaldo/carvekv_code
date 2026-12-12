import unittest

import numpy as np

from experiments.decode_eviction import diagnostics as d


class NumericalDiagnosticsTests(unittest.TestCase):
    def test_rank_agreement_and_ties(self):
        x = np.array([1., 2., 2., 4.])
        np.testing.assert_allclose(d.average_ranks(x), [0, 1.5, 1.5, 3])
        self.assertAlmostEqual(d.spearman(x, x), 1.)
        self.assertAlmostEqual(d.spearman(x, -x), -1.)
        self.assertIsNone(d.spearman(np.ones(4), x))
        self.assertEqual(d.topk_jaccard(x, x, 2), 1.)
        self.assertEqual(d.topk_jaccard(np.arange(4), -np.arange(4), 2), 0.)
        np.testing.assert_array_equal(d.top_indices(np.ones(4), 2), [0, 1])

    def test_committee_matches_rank_coverage(self):
        scores = np.array([[1., 2., 3.], [3., 2., 1.], [1., 3., 2.]])
        ranks = np.array([[0., .5, 1.], [1., .5, 0.], [0., 1., .5]])
        expected = .5 * ranks.mean(0) + .5 * np.sort(ranks, axis=0)[-2:].mean(0)
        np.testing.assert_allclose(d.rank_coverage(scores), expected)

    def test_predictors_cannot_see_future(self):
        trace = np.array([[[.9, .1]], [[.1, .9]], [[.2, .8]], [[.3, .7]]])
        changed = trace.copy()
        changed[2:] = changed[2:, :, ::-1]
        np.testing.assert_allclose(d.causal_ema(trace, .5)[:2], d.causal_ema(changed, .5)[:2])
        row = d.forecast_rows(trace, [1], keep_ratio=.5, decay=.5)[0]
        self.assertEqual(row['step'], 0)
        self.assertEqual(row['predictor'], 'single_ema:0')
        self.assertAlmostEqual(row['kept_future_mass'], .1)
        self.assertAlmostEqual(row['offline_oracle_kept_future_mass'], .9)

    def test_future_horizon_never_truncates_silently(self):
        trace = np.array([[[.9, .1]], [[.1, .9]], [[.2, .8]], [[.3, .7]]])
        rows = d.forecast_rows(trace, [2, 4], keep_ratio=.5, decay=.5)
        self.assertEqual({r['step'] for r in rows}, {0, 1})
        self.assertEqual({r['horizon'] for r in rows}, {2})
        first = rows[0]
        self.assertEqual(first['future_steps'], 2)
        self.assertAlmostEqual(first['kept_future_mass'], .15)

    def test_prompt_bins_and_lag_drift(self):
        trace = np.array([[[.9, .1, .8, .2], [.9, .1, .8, .2]],
                          [[.1, .9, .2, .8], [.1, .9, .2, .8]]])
        report = d.analyze_trace(trace, layers=[3, 7], horizons=[1, 2], lags=[1],
                                 keep_ratio=.5, decay=.5, position_bins=2)
        self.assertEqual(report['cohort_tokens'], 4)
        self.assertEqual(report['forecast_horizons'][1]['valid_origins'], 0)
        self.assertAlmostEqual(report['cross_layer'][0]['spearman'], 1.)
        self.assertEqual(report['temporal_drift'][0]['jaccard'], 0.)
        self.assertEqual(len(report['position_bins']), 2)

    def test_real_tiny_full_cache_attention_trace(self):
        import tempfile
        from pathlib import Path
        from experiments.decision_grade.tests.test_decode_eviction import tiny_model
        model = tiny_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'attention.npy'
            trace = d.collect_trace(model, [1, 2, 3, 4], [5, 6, 7], layers=[0, 2],
                                    device='cpu', destination=path)
            self.assertEqual(trace.shape, (3, 2, 4))
            self.assertTrue(np.isfinite(trace).all())
            self.assertTrue((trace >= 0).all())
            self.assertTrue((trace.sum(-1) <= 1.0001).all())
            np.testing.assert_array_equal(np.load(path), trace)
            del trace


if __name__ == '__main__':
    unittest.main()
