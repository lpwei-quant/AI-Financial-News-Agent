"""Offline replay of hand-written articles and model responses. No network or .env."""

import json

from src.agent import _generate_briefing, process_batch

ARTICLES = [
    {"title": "Fed weighs rate cut as inflation slows", "url": "https://example.com/rates"},
    {"title": "Fed update", "url": "https://example.com/rates"},
    {"title": "Bond yield climbs", "url": "https://example.com/yield"},
    {"title": "Oil futures fall", "url": "https://example.com/oil", "description": None},
    {"title": "New shop opens downtown", "url": "https://example.com/shop"},
    {"title": "Sports weekend", "url": "https://example.com/sports"},
    {"title": "Missing source URL", "url": ""},
]


def synthetic_response(article):
    """Deliberately fail one call so the replay exercises rejection."""
    topic = article["url"].rsplit("/", 1)[-1]
    if topic == "yield":
        return {"summary": "字段缺失的模拟输出"}
    summary, label, asset = {
        "rates": ("模拟事件甲", "bullish", "DEMO-A"),
        "oil": ("模拟事件乙", "bearish", "DEMO-B"),
    }[topic]
    return {
        "summary": summary,
        "importance": "仅用于演示输入输出结构",
        "macro_logic": "人工构造的回放样本",
        "impact": {k: "模拟占位" for k in ("stocks", "bonds", "forex", "gold")},
        "key_assets": [asset],
        "sentiment": label,
    }


def replay():
    accepted, recorded, counts = process_batch(ARTICLES, synthetic_response)
    briefing = _generate_briefing(accepted)
    return {
        "mode": "synthetic-offline",
        "screening": counts,
        "statistics": briefing["statistics"],
        "overall_sentiment": briefing["overall_sentiment"],
        "accepted": [{"title": r["article"]["title"], "score": r["score"],
                      "keywords": r["keywords"], "sentiment": r["analysis"]["sentiment"]}
                     for r in accepted],
        "recorded_titles": recorded,
    }


if __name__ == "__main__":
    print(json.dumps(replay(), ensure_ascii=False, indent=2))
