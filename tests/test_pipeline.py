import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import src
from demo import ARTICLES, replay, synthetic_response
from evaluate import compute_stats
from src.agent import (_calculate_signal_score, _decide_action, _generate_briefing,
                       process_batch, run_agent_cycle, valid_analysis)


class RoutingTests(unittest.TestCase):
    def test_offline_replay(self):
        demo = replay()
        self.assertEqual(demo["screening"], dict(received=7, invalid=1, duplicate=1,
                         skipped=1, recorded=1, deferred=0, attempted=3, rejected=1, accepted=2))
        self.assertEqual(demo["statistics"], dict(total_analyzed=2, bullish=1, bearish=1, neutral=0))
        self.assertEqual(demo["overall_sentiment"], "无单一占优情绪")

    def test_word_boundaries(self):
        score, signals = _calculate_signal_score({"title": "Reward downtown section", "description": None})
        self.assertEqual((score, signals), (0, []))  # avoid war, dow and sec inside words
        self.assertEqual(_calculate_signal_score({"title": "SEC: Fed, Fed."})[0], 4)

    def test_thresholds(self):
        self.assertEqual([_decide_action(x)[0] for x in [-1, 0, 2, 3, 5, 6]],
                         ["SKIP", "RECORD_ONLY", "RECORD_ONLY", "ANALYZE", "ANALYZE", "HIGH_PRIORITY"])

    def test_order_budget_and_retry(self):
        seen = set()
        analyze = Mock(side_effect=synthetic_response)
        accepted, recorded, counts = process_batch(ARTICLES[::-1][:5] + ARTICLES[:1], analyze, seen, 1)
        self.assertEqual([r["article"]["url"] for r in accepted], [ARTICLES[0]["url"]])
        self.assertEqual(len(recorded), 1)
        self.assertEqual(counts["deferred"], 2)
        analyze.assert_called_once()
        _, _, next_counts = process_batch(ARTICLES, analyze, seen)
        self.assertEqual(next_counts["duplicate"], 3)
        self.assertEqual(next_counts["accepted"], 1)
        self.assertNotIn(ARTICLES[2]["url"], seen)

    def test_failed_attempt_consumes_budget(self):
        seen = set()
        analyze = Mock(return_value=None)
        results, _, counts = process_batch(ARTICLES, analyze, seen, 1)
        analyze.assert_called_once()
        self.assertEqual(results, [])
        self.assertEqual(counts["rejected"], 1)
        self.assertEqual(counts["deferred"], 2)
        self.assertNotIn(ARTICLES[0]["url"], seen)

    def test_invalid_outputs(self):
        valid = synthetic_response(ARTICLES[0])
        self.assertTrue(valid_analysis(valid))
        for obj in [None, [], {"raw_text": "x"}, dict(valid, sentiment="uncertain"),
                    dict(valid, impact={}), dict(valid, key_assets="X"), dict(valid, summary=" ")]:
            with self.subTest(obj=obj):
                self.assertFalse(valid_analysis(obj))

    def test_empty_and_invalid(self):
        analyze = Mock()
        for batch in [[], [None, {}, {"title": None, "url": "a"}], [ARTICLES[5]]]:
            accepted, recorded, _ = process_batch(batch, analyze)
            self.assertEqual(accepted + recorded, [])
        analyze.assert_not_called()
        self.assertEqual(_generate_briefing([])["statistics"]["total_analyzed"], 0)

    def test_briefing_rejects_legacy_title_only_records(self):
        rows = [{"analysis": {"summary": "title only"}}, {"analysis": {"raw_text": "??"}},
                {"analysis": None}, {"analysis": synthetic_response(ARTICLES[0])}]
        self.assertEqual(_generate_briefing(rows)["statistics"],
                         dict(total_analyzed=1, bullish=1, bearish=0, neutral=0))

    def test_live_entrypoint_with_fake_providers(self):
        # Exercise persistence and review counts without importing network libraries.
        analyzer, market, news = Mock(), Mock(), Mock()
        news.fetch_financial_news.return_value = ARTICLES
        market.format_market_data_for_prompt.return_value = "offline"
        analyzer.analyze_single_news.side_effect = lambda a, **kw: synthetic_response(a)
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory(dir=cwd) as folder, redirect_stdout(io.StringIO()), \
                patch.multiple(src, create=True, news_analyzer=analyzer, market_data=market, news_fetcher=news):
            try:
                os.chdir(folder)
                accepted, seen, briefing = run_agent_cycle(1)
                self.assertEqual(len(accepted), 2)
                self.assertEqual(briefing["screening"]["recorded"], 1)
                self.assertEqual(run_agent_cycle(2, seen)[0], [])
                self.assertEqual(analyzer.analyze_single_news.call_count, 4)
                daily = json.loads(next(Path("data/daily").glob("*.json")).read_text(encoding="utf-8"))
                review = json.loads(next(Path("data/review").glob("*.json")).read_text(encoding="utf-8"))
                self.assertEqual((daily["total_analyzed"], review["unchecked"]), (2, 2))
                self.assertEqual(compute_stats([(review["date"], review)])["total_checked"], 0)
            finally:
                os.chdir(cwd)
