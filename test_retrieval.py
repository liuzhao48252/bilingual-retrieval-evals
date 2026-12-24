import io
import unittest

from retrieval import ROOT, fixtures, load_scores, measure, summarize


class Replay(unittest.TestCase):
    def test_source(self):
        main, a, b = fixtures()
        self.assertEqual({v["language"] for v in main.values()}, {"en", "zh-Hans"})
        for k in main:
            self.assertEqual(
                len({(g[k]["pair_id"], g[k]["language"]) for g in (main, a, b)}), 1
            )
        with (ROOT / "margins.csv").open(encoding="utf-8") as f:
            ref = load_scores(f, main)
        x, y = [summarize(ref[n]) for n in ("reference", "chrome")]
        self.assertEqual((x["main_wins"], y["main_wins"]), (10, 10))
        self.assertEqual((x["moved"], y["moved"]), (19, 18))
        self.assertEqual((x["both_correct"], y["both_correct"]), (4, 5))
        self.assertEqual(len(set(x["both_ids"]) & set(y["both_ids"])), 2)

    def test_direction_and_ties(self):
        r = summarize({"i": (0, -1, 1.25), "j": (1, 0, 1), "k": (-1, 1, -1)})
        self.assertEqual((r["main_wins"], r["moved"], r["both_correct"]), (1, 2, 0))

    def test_reject(self):
        for s in ["", "i,0,0,0\ni,0,1,1", "i,0,nan,0", "j,0,1,0", "i,3,1,1"]:
            with self.assertRaises(ValueError):
                load_scores(io.StringIO("id,x_main,x_a,x_b\n" + s), {"i"})

    def test_driver(self):
        class V:
            def __matmul__(self, other):
                return 1

        calls = []

        def embed(s):
            calls.append(s)
            return V()

        rows = list(measure(fixtures(), embed))
        self.assertEqual(len(rows), 20)
        self.assertEqual(
            sum(t.startswith("task: search result | query: ") for t in calls), 60
        )
        self.assertEqual(sum(t.startswith("title: none | text: ") for t in calls), 120)
        self.assertTrue(all(r[1:] == [0, 0, 0] for r in rows))
