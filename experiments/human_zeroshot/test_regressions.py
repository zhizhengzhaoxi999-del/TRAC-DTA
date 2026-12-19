"""Regression checks for metric, source-freezing, and S4PRED integration fixes."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import common
import secondary_structure as secondary
import train_trac_kiba as trac


class RegressionTests(unittest.TestCase):
    def test_rm2_uses_pearson_squared_and_origin_constrained_fit(self):
        y = np.array([1., 2., 3., 5., 8.])
        p = np.array([3., 4., 6., 7., 11.])
        r_squared = np.corrcoef(y, p)[0, 1] ** 2
        k = np.dot(y, p) / np.dot(p, p)
        r0_squared = 1 - np.sum((y-k*p)**2) / np.sum((y-y.mean())**2)
        expected = r_squared * (1-np.sqrt(abs(r_squared-r0_squared)))
        self.assertAlmostEqual(trac.calculate_rm2(y, p), expected, places=13)
        self.assertTrue(np.isnan(trac.calculate_rm2(y, np.ones_like(y))))

    def test_exact_ci_matches_all_pairs_including_both_kinds_of_tie(self):
        rng = np.random.default_rng(430)
        for _ in range(12):
            y, p = rng.integers(0, 7, (2, 80))
            a, b = np.triu_indices(len(y), 1)
            valid = y[a] != y[b]
            dy, dp = y[a][valid]-y[b][valid], p[a][valid]-p[b][valid]
            expected = np.mean((dy*dp > 0) + 0.5*(dp == 0))
            self.assertAlmostEqual(trac.fast_concordance_index_vectorized(y, p), expected, places=14)
        self.assertEqual(trac.fast_concordance_index_vectorized([1, 1], [2, 3]), 0.)
        with self.assertRaises(ValueError):
            trac.fast_concordance_index_vectorized([1, 2], [1, np.nan])

    def test_source_split_cannot_change_before_source_only_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'work').mkdir()
            p = root/'work/source.npz'
            np.savez(p, train=np.array([1, 2]))
            (root/'work/preparation.json').write_text(json.dumps(dict(source_npz_sha256=common.sha(p))))
            with patch.object(common, 'ROOT', root):
                np.testing.assert_equal(common.source_data()['train'], [1, 2])
                np.savez(p, train=np.array([3, 4]))
                with self.assertRaisesRegex(RuntimeError, 'Frozen source'):
                    common.source_data()

    def test_s4pred_actual_identifier_normalization_matches_output_lookup(self):
        utility = Path(__file__).parent/'vendor/s4pred/utilities.py'
        spec = importlib.util.spec_from_file_location('author_s4pred_utilities', utility)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'work').mkdir()
            output = root/'structures.json'
            def fake_inference(command, check):
                # Use the author's real FASTA reader, including uppercasing IDs.
                records = module.loadfasta(command[-1])
                folder = Path(command[command.index('--outdir')+1])
                for name, _, sequence in records:
                    (folder/(name+'.fas')).write_text('>'+name+'\n'+sequence+'\n'+'C'*len(sequence)+'\n')
            with patch.object(secondary, 'ROOT', root), \
                 patch.object(secondary, 'setup', return_value={}), \
                 patch.object(secondary, 'source_data', return_value=dict(sequences=np.array(['ACD']))), \
                 patch.object(secondary, 'checked_human', return_value=[dict(sequence='ACE')]), \
                 patch.object(secondary.subprocess, 'run', side_effect=fake_inference):
                secondary.generate(root/'s4pred', output)
            self.assertEqual(json.loads(output.read_text())['by_sequence'], {'ACD':'CCC','ACE':'CCC'})

    def test_incompatible_s4pred_weights_are_rejected_before_gpu_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'weights').mkdir()
            (root/'network.py').write_bytes((Path(__file__).parent/'vendor/s4pred/network.py').read_bytes())
            torch.save({'wrong_parameter':torch.zeros(1)}, root/'weights/weights_1.pt')
            with self.assertRaisesRegex(RuntimeError, 'Invalid S4PRED weights'):
                secondary.validate_weights(root)


if __name__ == '__main__':
    unittest.main(verbosity=2)
