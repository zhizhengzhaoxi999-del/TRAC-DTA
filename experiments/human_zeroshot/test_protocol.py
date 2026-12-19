"""CPU checks of leakage controls, real model forwards and export compatibility."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import common
from baselines import DeepDTA, entity_tensors
from secondary_structure import parse_prediction
from smff_model import SMFFDTA

torch.set_num_threads(1)


class ProtocolTests(unittest.TestCase):
    def test_split_matches_uploaded_shuffle_and_is_complete(self):
        train, val, test = common.fixed_split(117210)
        order = np.arange(117210)
        np.random.seed(430)
        np.random.shuffle(order)
        np.testing.assert_equal(train, order[23442:])
        np.testing.assert_equal(val, order[11721:23442])
        np.testing.assert_equal(test, order[:11721])
        np.testing.assert_equal(np.sort(np.concatenate((train, val, test))), np.arange(117210))

    def test_human_source_overlap_duplicates_and_conflicts(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / 'human.txt'
            p.write_text('CC AAA 1\nCN AAA 0\nCO CCC 0\nCO CCC 1\nCCC CCC 1\nCCC CCC 1\nN CCC 0\n')
            source = dict(canonical_smiles=np.asarray(['CC', 'CN']), sequences=np.asarray(['AAA']),
                          drug_indices=np.asarray([0, 1]), protein_indices=np.asarray([0, 0]))
            rows, excluded = common.clean_human(p, source)
            self.assertEqual([(r['smiles'], r['label']) for r in rows], [('CCC', 1), ('N', 0)])
            self.assertEqual(sum(r['reason'] == 'pair_present_in_KIBA_any_split' for r in excluded), 2)
            self.assertEqual(sum(r['reason'] == 'conflicting_duplicate_labels' for r in excluded), 2)
            self.assertEqual(sum(r['reason'] == 'duplicate_pair' for r in excluded), 1)

    def test_binary_metrics_are_ranking_metrics_and_do_not_flip_scores(self):
        labels = [0, 1, 0, 1]
        good = common.binary_metrics(labels, [10, 14, 11, 13])
        self.assertEqual(good['AUROC'], 1)
        self.assertEqual(good['AUPRC_AP'], 1)
        self.assertEqual(common.binary_metrics(labels, [-10, -14, -11, -13])['AUROC'], 0)
        self.assertEqual(common.binary_metrics(labels, [12] * 4)['AUPRC_AP'], .5)
        self.assertIsNone(common.binary_metrics([1], [12])['AUROC'])

    def test_sse_alignment_and_missing_structure_stop(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / 'result.fas'
            p.write_text('>test\nACD\nHCE\n')
            self.assertEqual(parse_prediction(p, 'ACD', 'test'), 'HCE')
            with self.assertRaises(ValueError):
                parse_prediction(p, 'ACE', 'test')
            with self.assertRaisesRegex(RuntimeError, 'real SSE'):
                entity_tensors('smff', ['CC'], ['ACD'], Path(t) / 'missing.json')

    def test_source_labels_are_not_converted_and_order_is_checked(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)
            (p / 'drug_smiles.json').write_text(json.dumps({'2': 'CC', '1': 'CN', '3': 'CO', '4': 'CCC'}))
            (p / 'protein_seq.json').write_text(json.dumps({'b': 'AAA', 'a': 'CCC', 'c': 'DDD'}))
            y = np.arange(12).reshape(4, 3) / 10 + 11
            np.savetxt(p / 'Y.txt', y)
            data = common.load_source(p)
            np.testing.assert_allclose(data['affinities'], y.flatten())
            self.assertEqual(data['drug_ids'].tolist(), ['1', '2', '3', '4'])
            np.savez_compressed(p / 'source.npz', **data)
            common.verify_source_split(p, **data)
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                common.verify_source_split(p, train=data['test'])

    def test_real_baseline_models_forward_and_source_gradient(self):
        d = torch.randint(0, 65, (2, 100))
        p = torch.randint(0, 26, (2, 1000))
        model = DeepDTA()
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        before = model.head[-1].weight.detach().clone()
        pred = model(d, p)
        loss = torch.nn.functional.mse_loss(pred, torch.tensor([11., 13.]))
        loss.backward()
        opt.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(torch.equal(before, model.head[-1].weight))
        model = SMFFDTA().eval()
        with torch.no_grad():
            pred = model(d, torch.zeros(2, 1024, dtype=torch.long), torch.zeros(2, 100, 38),
                         torch.randint(0, 26, (2, 1200)), torch.zeros(2, 1200, dtype=torch.long),
                         torch.zeros(2, 1200, dtype=torch.long))
        self.assertEqual(tuple(pred.shape), (2, 1))
        self.assertTrue(torch.isfinite(pred).all())

    def test_real_smff_features_include_atoms_fingerprints_and_sse(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / 'sse.json'
            p.write_text(json.dumps(dict(method='synthetic aligned SSE for feature-path test only', source='test', by_sequence={'ACD': 'HCE'})))
            f = entity_tensors('smff', ['CC(=O)O'], ['ACD'], p)
            self.assertEqual(tuple(f['atom'].shape), (1, 100, 38))
            self.assertGreater(int(f['fp'].sum()), 0)
            self.assertGreater(float(f['atom'].sum()), 0)
            self.assertEqual(f['sse'][0, :3].tolist(), [1, 0, 2])

    def test_trac_final_no_reference_and_train_only_bank_indices(self):
        import train_trac_kiba as m
        model = m.TRAC_DTA_Model().eval()
        b = 2
        inp = dict(d_plm=torch.randn(b, 6, 768), d_mask=torch.ones(b, 6),
                   p_plm=torch.randn(b, 8, 2560), p_mask=torch.ones(b, 8))
        for prefix, n, dim in [('d', 3, 78), ('p', 5, 21)]:
            inp[prefix + 'x'] = torch.randn(b, n, dim)
            inp[prefix + 'adj_norm'] = torch.eye(n).repeat(b, 1, 1)
            inp[prefix + 'adj_bool'] = torch.eye(n, dtype=torch.bool).repeat(b, 1, 1)
            inp[prefix + 'node_mask'] = torch.ones(b, n)
        with torch.no_grad():
            no_ref = model(**inp, ref_valid=torch.zeros(b, 4, dtype=torch.bool), external_ref_z=torch.zeros(b, 4, 512))
            has_ref = model(**inp, ref_valid=torch.ones(b, 4, dtype=torch.bool), external_ref_z=torch.randn(b, 4, 512))
        torch.testing.assert_close(no_ref[0], no_ref[1], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(has_ref[0]).all())
        pi = np.repeat(np.arange(3), 10)
        train, val, test = common.fixed_split(len(pi))
        refs, mask = m.select_fixed_train_references(train, pi, 3, 4, 430)
        m.validate_split_references(len(pi), pi, train, val, test, refs, mask)
        refs[mask] = test[0]
        with self.assertRaises(ValueError):
            m.validate_split_references(len(pi), pi, train, val, test, refs, mask)


if __name__ == '__main__':
    unittest.main(verbosity=2)
