"""What the text similarity condition compares, an empty text is a text too"""
import unittest

from changedetectionio.conditions.plugins.levenshtein_plugin import levenshtein_ratio_recent_history

OLD = "The quick brown fox at dawn"
NEW = "The quick brown fox at dusk"


class FakeWatch:
    def __init__(self, *snapshots):
        self.history = {str(1700000000 + i): text for i, text in enumerate(snapshots)}

    def get_history_snapshot(self, timestamp):
        return self.history[timestamp]


class TestLevenshteinRecentHistory(unittest.TestCase):
    def test_empty_text_is_not_similar_to_the_last_snapshot(self):
        # It was compared with the timestamp of the snapshot before it
        for watch in (FakeWatch(OLD, NEW), FakeWatch(NEW)):
            result = levenshtein_ratio_recent_history(watch, incoming_text="")
            self.assertEqual(result, {'distance': len(NEW), 'ratio': 0.0, 'percent_similar': 0.0})

    def test_empty_snapshot_still_gives_a_result(self):
        self.assertEqual(levenshtein_ratio_recent_history(FakeWatch(""), incoming_text=NEW)['percent_similar'], 0)
        self.assertEqual(levenshtein_ratio_recent_history(FakeWatch(""), incoming_text="")['percent_similar'], 100)

    def test_text_is_compared_with_the_last_snapshot(self):
        result = levenshtein_ratio_recent_history(FakeWatch(OLD, NEW), incoming_text=NEW)
        self.assertEqual(result['percent_similar'], 100)

    def test_no_text_given_compares_the_last_two_snapshots(self):
        result = levenshtein_ratio_recent_history(FakeWatch(OLD, NEW))
        self.assertTrue(80 < result['percent_similar'] < 100)

    def test_no_history(self):
        self.assertEqual(levenshtein_ratio_recent_history(FakeWatch(), incoming_text=NEW), '')


if __name__ == '__main__':
    unittest.main()
