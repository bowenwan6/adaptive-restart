import copy
import math
import unittest

from adaptive_restart.features import FEATURE_NAMES, chunk_statistics, online_features
from adaptive_restart.fake import FakeTokenizer

from tests.helpers import make_traj, small_protocol


class FeatureTests(unittest.TestCase):
    def test_chunk_statistics(self):
        tok = FakeTokenizer()
        ids = tok.encode("Let me think. Wait, no. Hmm, fine." * 3)
        top = [[-0.1, -2.5]] * len(ids)
        stats = chunk_statistics(ids, [-0.2] * len(ids), top, 40, tok.decode, top_k=2)
        self.assertEqual(sum(s["n"] for s in stats), len(ids))
        self.assertEqual(sum(s["waits"] for s in stats), 6)
        expected_entropy = -(math.exp(-0.1) * -0.1 + math.exp(-2.5) * -2.5)
        self.assertAlmostEqual(stats[0]["mean_entropy"], expected_entropy)
        self.assertAlmostEqual(stats[0]["mean_logprob"], -0.2)

    def test_no_lookahead(self):
        protocol = small_protocol()
        traj = make_traj(protocol, think_len=4096, ended=False, correct_from=2000)
        before = online_features(traj, 1536, protocol)
        future = copy.deepcopy(traj)
        for stat in future.chunk_stats:
            if stat["start"] >= 1536:
                stat.update(mean_logprob=-9.0, mean_entropy=9.0, waits=99)
        for probe in future.probes:
            if probe.position > 1536:
                for s in probe.samples:
                    s.extracted, s.mean_logprob = "changed", -7.0
        self.assertEqual(online_features(future, 1536, protocol), before)
        self.assertEqual(len(before), len(FEATURE_NAMES))

    def test_answer_stability_and_switches(self):
        protocol = small_protocol()
        answers = {512: "3", 1024: "5", 1536: "5", 2048: "5"}
        traj = make_traj(protocol, think_len=4096, ended=False, correct_from=10**9, answers=answers)
        f = dict(zip(FEATURE_NAMES, online_features(traj, 2048, protocol)))
        self.assertAlmostEqual(f["stable_run"], 3 / 8)
        self.assertAlmostEqual(f["switch_rate"], 1 / 3)
        self.assertEqual(f["probe_has_answer"], 1.0)
        off = dict(zip(FEATURE_NAMES, online_features(traj, 2048, protocol, use_probes=False)))
        self.assertEqual((off["stable_run"], off["switch_rate"], off["probe_logprob"]), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
