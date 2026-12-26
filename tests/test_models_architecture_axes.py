"""Behavioral checks for M18–M20. All inputs are generated locally."""
import unittest
import numpy as np
from labs.models.core import softmax, rms_norm
from labs.models.loop_depth import LoopDecoder, dual_read, schedule
from labs.models.msa2 import pool, select, read, main_qkv, lookahead_input
from labs.models.architecture_axes import (
    depth_routes, suffix_read, prediction_rows, auxiliary_step, fill_step,
)


class LoopTests(unittest.TestCase):
    def test_schedule(self):
        ids = schedule(26, 28, 24, 2)
        self.assertEqual((len(set(ids)), len(ids)), (78, 106))
        self.assertEqual(ids[26:54], ids[54:82])
        self.assertEqual(ids[82], 54)
        for args in [(1, 0, 1, 2), (-1, 1, 1, 1), (1, 1, 1, 0)]:
            with self.assertRaises(ValueError):
                schedule(*args)

    def test_all_logits_for_each_depth(self):
        ids = [2, 3, 1, 2, 0, 5]
        for depth in (1, 2, 3):
            model = LoopDecoder(depth)
            ref = model.expanded()
            if depth > 1:
                self.assertIs(ref.blocks[1], ref.blocks[3])
            state, rows = None, []
            for t in ids:
                row, state, _ = model.step(t, state)
                rows.append(row)
            np.testing.assert_allclose(rows, ref.forward(ids), atol=1e-12, rtol=1e-12)
            if depth > 1:
                self.assertFalse(np.allclose(state.visits[1][0], state.visits[3][0]))

    def test_local_evict_absolute_positions_and_reuse(self):
        model = LoopDecoder(hybrid=True, window=2, budget=3)
        state = None
        for i in range(8):
            _, state, trace = model.step(i, state)
            self.assertEqual(len(trace[3][2]), min(i + 1, 3) + min(i + 1, 2))
            self.assertEqual(trace[3][2][:min(i + 1, 3)], trace[1][2])
            self.assertEqual(trace[3][2][-1], (2, i))
            self.assertTrue(0 < trace[1][1] < 1)
        self.assertEqual([p[0].shape[1] for p in state.visits], [8, 8, 8, 2, 2, 8])
        state.visits.pop()
        with self.assertRaises(ValueError):
            model.step(0, state)

    def test_two_versions_per_position(self):
        zero = np.zeros((1, 1, 1))
        y, p = dual_read(zero, (zero, zero + 2), (zero, zero + 8), [0])
        np.testing.assert_allclose(y, 5)
        np.testing.assert_allclose(p, [[[.5, .5]]])

    def test_shared_gradient(self):
        loss = lambda w: (w * w * 2 - 1) ** 2 / 2
        w, eps = 3., 1e-5
        self.assertAlmostEqual((loss(w + eps) - loss(w - eps)) / (2 * eps), 204., places=6)


class SparseTests(unittest.TestCase):
    def test_read_matches_mask_oracle_including_tail(self):
        rng = np.random.default_rng(73)
        c, qs = rng.normal(size=(27, 8)), rng.normal(size=(5, 8))
        ik, iq = rng.normal(size=(27, 4)), rng.normal(size=(2, 4))
        for i in range(len(c)):
            ids, blocks, _ = select(iq, ik, np.ones(4), i, 4, 2, 3)
            self.assertTrue({0, i // 4}.issubset(blocks))
            self.assertEqual(len(blocks), min(i // 4 + 1, 3))
            q, k, v = main_qkv(qs, c, i, 2)
            logits = q @ k.T / np.sqrt(8)
            allowed = np.array([j // 4 in blocks for j in range(i + 1)])
            expected = softmax(np.where(allowed, logits, -np.inf)) @ v
            np.testing.assert_allclose(read(q, k, v, ids), expected, atol=1e-12)

    def test_future_cannot_change_selection_or_values(self):
        rng = np.random.default_rng(31)
        inputs = rng.normal(size=(23, 4))
        def result(c):
            ids, _, scores = select(np.eye(4), c, np.ones(4), 16, 4, 2, 3)
            return ids, scores, read(*main_qkv(np.eye(4), c, 16, 2), ids)
        first = result(inputs)
        inputs[17:] = 10000
        for left, right in zip(first, result(inputs)):
            np.testing.assert_array_equal(left, right)

    def test_pooling_and_multihead_max(self):
        keys = np.array([[1.], [5.], [-9.], [-7.], [3.], [7.], [2.]])
        self.assertEqual(pool(keys[:2], np.zeros(1)).item(), 3.)
        self.assertGreater(pool(keys[:2], np.ones(1)).item(), 4.)
        ids, blocks, scores = select(np.array([[1.], [-1.]]), keys, np.zeros(1), 6, 2, 2, 3)
        np.testing.assert_array_equal(scores, [3, 8, 5, 2])
        self.assertEqual(blocks, [0, 1, 3])
        self.assertEqual(list(ids), [0, 1, 2, 3, 6])

    def test_boundary_policy(self):
        zeros = np.zeros((8, 1))
        args = (zeros[:1], zeros, np.zeros(1), 7, 2, 1)
        self.assertEqual(select(*args, 3)[1], [0, 1, 3])
        with self.assertRaises(ValueError):
            select(*args, 1)
        with self.assertRaises(ValueError):
            read(zeros, zeros, zeros, [-1])
        with self.assertRaises(ValueError):
            read(zeros, zeros, zeros, [1, 1])

    def test_partial_rotation_and_lookahead(self):
        c = np.tile([1., 0., 7., 8.], (4, 1))
        q, k, v = main_qkv(c[:1], c, 2, 2)
        np.testing.assert_allclose(q[0], k[2])
        self.assertFalse(np.allclose(k[0], k[2]))
        np.testing.assert_array_equal(v, c[:3, 2:])
        inputs, after = c[:2], c[:, ::-1]
        gains = np.arange(1., 5.)[:, None]
        for i in range(4):
            ref = inputs[i] if i < 2 else after[i - 2]
            np.testing.assert_allclose(lookahead_input(i, inputs, after, gains), rms_norm(ref) * (i + 1))


class AxisTests(unittest.TestCase):
    def test_prefix_causal_but_capacity_changes(self):
        a, b = [2, 1, 0], [2, 1, 9]
        self.assertNotEqual(depth_routes(a, 1, causal=False)[0], depth_routes(b, 1, causal=False)[0])
        online = depth_routes(b, 1, causal=True)
        self.assertEqual(online[:2], depth_routes(a, 1, causal=True)[:2])
        self.assertEqual(sum(online), 2)

    def test_suffix_collision_and_context(self):
        h = np.zeros((4, 1))
        y, slots = suffix_read([2, 4, 1, 3], h, np.arange(5.)[:, None])
        self.assertEqual(slots, [None, 1, 0, 4])
        np.testing.assert_allclose(y[:, 0], [0., .5, 0., 2.])
        y, slots = suffix_read([2, 4, 2], np.array([[0.], [0.], [1.]]), np.arange(5.)[:, None])
        self.assertEqual(slots[1], slots[2])
        self.assertGreater(y[2, 0] - 1, y[1, 0])

    def test_no_label_as_input(self):
        ids = [2, 4, 1, 3]
        self.assertEqual(prediction_rows(ids, 1), [(0, [4], 1), (1, [1], 3)])
        self.assertEqual(prediction_rows(ids[:2], 1), [])
        args = (np.eye(5), np.eye(7), np.eye(7, 5))
        a, target = auxiliary_step(np.zeros((4, 2)), ids, *args)
        b, _ = auxiliary_step(np.zeros((4, 2)), [2, 4, 0, 3], *args)
        np.testing.assert_array_equal(target, [1, 3])
        np.testing.assert_array_equal(a[0], b[0])
        self.assertFalse(np.allclose(a[1], b[1]))

    def test_reveal_only_masked_and_confidence_not_raw_score(self):
        self.assertEqual(fill_step([1, -1, -1], [[99, 0], [100, 101], [3, 0]]), [1, -1, 0])
        self.assertEqual(fill_step([0, 1], [[0, 1], [1, 0]]), [0, 1])
