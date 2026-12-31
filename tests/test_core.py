"""Core unit tests. Run with:  python -m unittest discover -s tests -v
No FFmpeg, network or model downloads needed (numpy only)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import core


def make_segments():
    texts = [
        "Welcome back to the show today we talk about markets and money and power.",
        "The secret nobody tells you is that money always moves before the headlines.",
        "Why does everyone make the same mistake when governments fight for control?",
        "Here is the truth. The biggest problem is who controls access and fees.",
        "Most people never check the plumbing, and that is where winners get paid.",
        "Imagine a system where only three gatekeepers decide who moves a billion.",
        "That is not a theory, that happened this year and nobody noticed the change.",
        "So stop asking who wins, start asking where the money moves and who pays.",
    ]
    segs, t = [], 0.0
    for txt in texts * 2:
        segs.append({"start": t, "end": t + 5.0, "text": txt, "words": []})
        t += 5.0
    return core.ensure_words(segs)


class TestHelpers(unittest.TestCase):
    def test_fmt_and_parse_ts(self):
        self.assertEqual(core.fmt_ts(83), "01:23")
        self.assertEqual(core.fmt_ts(3723), "1:02:03")
        self.assertEqual(core.parse_ts("1:23.5"), 83.5)
        self.assertEqual(core.parse_ts("83"), 83.0)

    def test_slug(self):
        self.assertEqual(core.slug("Hello, World!"), "Hello_World")
        self.assertEqual(core.slug("!!!"), "clip")

    def test_unique_path_stays_in_folder(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = core.unique_path(Path(d), "../../evil.mp4")
            self.assertEqual(p.parent, Path(d))
            self.assertEqual(p.name, "evil.mp4")


class TestTranscript(unittest.TestCase):
    def test_parse_srt(self):
        segs = core.parse_srt(
            "1\n00:00:01,000 --> 00:00:03,500\nHello <b>world</b> again\n\n"
            "2\n00:00:04.000 --> 00:00:06.000\nSecond line here\n")
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0]["text"], "Hello world again")
        self.assertTrue(segs[0]["words"])
        self.assertEqual(segs[1]["start"], 4.0)

    def test_words_in_range(self):
        words = core.words_in_range(make_segments(), 5, 15)
        self.assertTrue(words)
        self.assertTrue(all(5 - 0.05 <= w["start"] and w["end"] <= 15 + 0.05 for w in words))


class TestScoringAndCaptions(unittest.TestCase):
    def test_find_clips(self):
        clips = core.find_clips(make_segments(), 80.0, None, min_len=15, max_len=40, top_n=5)
        self.assertTrue(clips)
        for c in clips:
            self.assertTrue(0 <= c["score"] <= 100)
            self.assertTrue(c["title"])
        # The hook segment should win.
        self.assertIn("secret", clips[0]["title"].lower())

    def test_build_ass_highlight_and_hook(self):
        words = core.words_in_range(make_segments(), 5, 20)
        ass = core.build_ass(words, 5, 20, 1080, 1920,
                             {"mode": "highlight", "words_per_line": 3},
                             hook_title="THE SECRET", hook_secs=3)
        self.assertIn("THE SECRET", ass)
        self.assertIn(r"\c&H", ass)  # word highlight colour override
        plain = core.build_ass(words, 5, 20, 1080, 1920, {"mode": "plain"})
        self.assertIn("Dialogue:", plain)


class TestFramingMath(unittest.TestCase):
    def test_window_frac(self):
        ww, wh = core.window_frac(1280, 720, 1080, 1920)
        self.assertAlmostEqual(ww, 0.316, places=2)
        self.assertAlmostEqual(wh, 1.0)

    def test_keys_expr(self):
        expr = core.keys_expr([(0.0, 0.3), (10.0, 0.7)], 0.316)
        self.assertIn("if(lt(t,", expr)


if __name__ == "__main__":
    unittest.main()
