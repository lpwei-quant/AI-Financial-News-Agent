"""
AI 金融新闻 Agent - 阶段7
功能：把流水线升级为真正的 Agent（观察→判断→决策→行动）
"""

import json
import os
import re
from datetime import datetime

from src import report_saver


# ============================================================
# 第1步：定义"信号词库"——快速判断新闻是否值得关注
# ============================================================

# 这是 Agent 的"直觉系统"——不需要调用 AI，靠关键词就能快速初筛
# 为什么要有这个？
#   1. 节省 API 费用（不用每条都送给 AI 分析）
#   2. 本地计算，无需网络往返
#   3. 可以根据自己的关注点定制

HIGH_SIGNAL_KEYWORDS = [
    # 宏观
    "fed", "federal reserve", "rate hike", "rate cut", "interest rate",
    "inflation", "cpi", "ppi", "gdp", "recession",
    "jobs report", "nonfarm", "unemployment",

    # 地缘政治
    "war", "sanction", "tariff", "trade war", "geopolitical",
    "iran", "china", "russia", "north korea",

    # 市场
    "stock market", "dow", "s&p 500", "nasdaq", "futures",
    "bull", "bear", "crash", "rally", "sell-off", "plunge", "surge",

    # 资产
    "oil", "crude", "gold", "bitcoin", "crypto", "treasury", "bond",
    "dollar", "forex", "yield",

    # 科技/芯片
    "nvidia", "amd", "intel", "chip", "semiconductor", "ai chip",
    "tsmc", "apple", "microsoft", "google", "amazon", "meta",
    "tesla", "openai",

    # 金融事件
    "ipo", "merger", "acquisition", "layoff", "earnings", "bankruptcy",
    "regulation", "sec", "doj",
]

# 低信号词：通常不重要的新闻
LOW_SIGNAL_KEYWORDS = [
    "celebrity", "entertainment", "sports", "weather",
    "recipe", "lifestyle", "fashion",
]


# ============================================================
# 第2步：快速筛选——判断新闻是否和金融相关
# ============================================================

def _calculate_signal_score(article):
    """
    根据关键词计算一条新闻的"信号分数"

    这是一个简单的规则引擎（Rule Engine）：
      - 匹配到高信号词 → 加分
      - 匹配到低信号词 → 减分
      - 分数越高 → 越值得分析

    参数:
        article: 新闻 dict

    返回:
        (分数, 匹配到的高信号词列表)
    """

    # 把标题和摘要合并成一段文字（统一转小写）
    title = article.get("title", "").lower()
    description = (article.get("description") or "").lower()
    text = title + " " + description

    score = 0
    matched_keywords = []

    # 匹配高信号词
    for keyword in HIGH_SIGNAL_KEYWORDS:
        if re.search(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", text):
            score += 2                    # 每个高信号词 +2 分
            matched_keywords.append(keyword)

    # 匹配低信号词（扣分）
    for keyword in LOW_SIGNAL_KEYWORDS:
        if re.search(r"(?<!\w)" + re.escape(keyword) + r"(?!\w)", text):
            score -= 3                    # 每个低信号词 -3 分

    # 来源加分：知名金融媒体更有价值
    source_name = (article.get("source", {}).get("name") or "").lower()
    premium_sources = ["bloomberg", "cnbc", "reuters", "wsj", "financial times",
                       "barrons", "investor's business daily"]
    if any(src in source_name for src in premium_sources):
        score += 1

    return score, matched_keywords


def _decide_action(score):
    """
    根据信号分数，决定采取什么行动

    这是 Agent 的"决策模块"——类似 if/else 但更有层次

    返回:
        (行动类型, 优先级)
    """

    if score >= 6:
        return "HIGH_PRIORITY", 1       # 高优先级：必须深度分析
    elif score >= 3:
        return "ANALYZE", 2             # 正常分析
    elif score >= 0:
        return "RECORD_ONLY", 3         # 只记录标题，不调用 AI
    else:
        return "SKIP", 4                # 跳过


# ============================================================
# 第3步：按预算分流，校验结构化输出
# ============================================================

def valid_analysis(data):
    """Validate all fields that flow into reporting and human review."""
    def present(value):
        return isinstance(value, str) and bool(value.strip())

    if not isinstance(data, dict) or "raw_text" in data:
        return False
    impact, assets = data.get("impact"), data.get("key_assets")
    return (
        data.get("sentiment") in ("bullish", "bearish", "neutral")
        and all(present(data.get(k)) for k in ("summary", "importance", "macro_logic"))
        and isinstance(impact, dict)
        and all(present(impact.get(k)) for k in ("stocks", "bonds", "forex", "gold"))
        and isinstance(assets, list) and all(present(k) for k in assets)
    )


def process_batch(articles, analyze, analyzed_urls=None, max_calls=5):
    """Use the same screening, budget and validation for live and offline runs.

    analyze(article) returns a dict or None. Only successful calls and titles
    recorded without inference are remembered between runs in this process.
    """
    if not isinstance(max_calls, int) or max_calls < 0:
        raise ValueError("max_calls must be a non-negative integer")
    if analyzed_urls is None:
        analyzed_urls = set()
    counts = dict(received=len(articles), invalid=0, duplicate=0, skipped=0,
                  recorded=0, deferred=0, attempted=0, rejected=0, accepted=0)
    pending, accepted, recorded = [], [], []
    seen = set(analyzed_urls)
    for article in articles:
        if (not isinstance(article, dict)
                or any(not isinstance(article.get(k), str) or not article[k].strip()
                       for k in ("url", "title"))):
            counts["invalid"] += 1
            continue
        url = article["url"].strip()
        if url in seen:
            counts["duplicate"] += 1
            continue
        seen.add(url)
        source, description = article.get("source"), article.get("description")
        if not isinstance(source, dict) or not isinstance(source.get("name"), str):
            source = {}
        clean = dict(article, url=url, source=source,
                     description=description if isinstance(description, str) else "")
        score, keywords = _calculate_signal_score(clean)
        action, priority = _decide_action(score)
        pending.append(dict(article=clean, score=score, keywords=keywords,
                            action=action, priority=priority))

    for item in sorted(pending, key=lambda x: -x["score"]):
        article = item["article"]
        if item["action"] == "SKIP":
            counts["skipped"] += 1
            continue
        if item["action"] == "RECORD_ONLY":
            recorded.append({"title": article["title"], "url": article["url"]})
            counts["recorded"] += 1
        elif counts["attempted"] >= max_calls:
            counts["deferred"] += 1
            continue
        else:
            counts["attempted"] += 1
            data = analyze(article)
            if not valid_analysis(data):
                counts["rejected"] += 1
                continue
            accepted.append(dict(item, analysis=data))
            counts["accepted"] += 1
        analyzed_urls.add(article["url"])
    return accepted, recorded, counts


def _generate_briefing(all_results, market_data_text=""):
    """
    汇总本轮通过校验的结果

    这是 Agent 的最终输出——不只是一堆 JSON，
    而是有逻辑、有层次的总结报告

    参数:
        all_results: 本轮有效分析列表
        market_data_text: 市场行情文本

    返回:
        简报 dict
    """

    # 非主流程调用也遵守相同的统计口径。
    all_results = [r for r in all_results if valid_analysis(r.get("analysis"))]
    total = len(all_results)
    bullish_count = 0
    bearish_count = 0
    neutral_count = 0
    all_key_assets = []
    high_priority = []

    for item in all_results:
        analysis = item.get("analysis", {})
        if isinstance(analysis, dict):
            sentiment = analysis.get("sentiment", "neutral")
            if sentiment == "bullish":
                bullish_count += 1
            elif sentiment == "bearish":
                bearish_count += 1
            else:
                neutral_count += 1

            # 收集关键资产
            assets = analysis.get("key_assets", [])
            all_key_assets.extend(assets)

            # 高优先级新闻
            if item.get("priority") == 1:
                high_priority.append({
                    "title": item.get("article", {}).get("title", ""),
                    "summary": analysis.get("summary", ""),
                    "sentiment": sentiment,
                })

    # 去重关键资产
    unique_assets = sorted(set(all_key_assets))

    # 判断整体市场情绪
    if not total:
        overall_sentiment = "无有效分析"
    elif bullish_count > bearish_count and bullish_count > neutral_count:
        overall_sentiment = "偏多 (Bullish)"
    elif bearish_count > bullish_count and bearish_count > neutral_count:
        overall_sentiment = "偏空 (Bearish)"
    elif neutral_count > max(bullish_count, bearish_count):
        overall_sentiment = "中性 (Neutral)"
    else:
        overall_sentiment = "无单一占优情绪"

    briefing = {
        "date": datetime.now().strftime("%Y-%m-%d"),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "overall_sentiment": overall_sentiment,
        "statistics": {
            "total_analyzed": total,
            "bullish": bullish_count,
            "bearish": bearish_count,
            "neutral": neutral_count,
        },
        "key_assets_today": unique_assets,
        "high_priority_news": high_priority,
        "market_snapshot": market_data_text,
    }

    return briefing


# ============================================================
# 第5步：保存简报
# ============================================================

def _save_briefing(briefing):
    """保存每日简报到 data/briefings/ 目录"""

    brief_dir = "data/briefings"
    os.makedirs(brief_dir, exist_ok=True)

    date_str = briefing["date"]
    filepath = os.path.join(brief_dir, f"briefing_{date_str}.json")

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(briefing, f, ensure_ascii=False, indent=2)

    print(f"📋 每日简报已保存: {filepath}")
    return filepath


# ============================================================
# 第6步：打印简报（给人看的）
# ============================================================

def _print_briefing(briefing):
    """打印每日简报摘要"""

    print(f"\n{'='*60}")
    print(f"📋 本轮金融简报 - {briefing['date']}")
    print(f"{'='*60}")

    stats = briefing["statistics"]
    print(f"\n📊 本轮统计:")
    print(f"   分析新闻数: {stats['total_analyzed']}")
    print(f"   偏多: {stats['bullish']}  偏空: {stats['bearish']}  中性: {stats['neutral']}")
    print(f"   整体情绪: {briefing['overall_sentiment']}")

    if briefing["key_assets_today"]:
        print(f"\n🎯 本轮关键资产: {', '.join(briefing['key_assets_today'][:10])}")

    if briefing["high_priority_news"]:
        print(f"\n⚠️  高优先级新闻 ({len(briefing['high_priority_news'])} 条):")
        for item in briefing["high_priority_news"]:
            print(f"   • [{item['sentiment'].upper()}] {item['summary'][:60]}")

    print(f"{'='*60}")


# ============================================================
# 第7步：Agent 主循环（核心！）
# ============================================================

def run_agent_cycle(run_number, analyzed_urls=None):
    """Read remote inputs only at the live entrypoint."""
    from src import market_data, news_analyzer, news_fetcher

    if analyzed_urls is None:
        analyzed_urls = set()
    print(f"Agent #{run_number}")
    articles = news_fetcher.fetch_financial_news()
    if not articles:
        return [], analyzed_urls, None
    market_text = market_data.format_market_data_for_prompt(market_data.fetch_all_market_data())
    client = news_analyzer._create_client()
    if client is None:
        return [], analyzed_urls, None

    def analyze(article):
        return news_analyzer.analyze_single_news(
            article, client=client, market_data_text=market_text
        )

    results, recorded, counts = process_batch(articles, analyze, analyzed_urls)
    print(counts)
    if not results and not recorded:
        return [], analyzed_urls, None

    briefing = _generate_briefing(results, market_text)
    briefing["screening"] = counts
    briefing["recorded_titles"] = recorded
    _save_briefing(briefing)
    _print_briefing(briefing)
    if results:
        report_saver.save_daily_report(results, news_count=len(articles))
        _generate_review_file(results)
    return results, analyzed_urls, briefing


def _generate_review_file(results):
    """
    从本轮分析结果生成 data/review/review_YYYY-MM-DD.json

    每条 AI 分析记录都带上 human_check / human_note / checked_at 字段，
    初始值为 null，等 review.py 来填写。

    参数:
        results: 本轮分析结果列表
    """

    # 只保留有实际 AI 分析的结果（跳过 RECORD_ONLY）
    valid_results = [r for r in results if valid_analysis(r.get("analysis"))]

    if not valid_results:
        return

    date_str = datetime.now().strftime("%Y-%m-%d")
    review_path = os.path.join("data", "review", f"review_{date_str}.json")

    # 读取已有的审核文件（如果今天多次运行，要合并）
    existing_items = []
    if os.path.exists(review_path):
        try:
            with open(review_path, "r", encoding="utf-8") as f:
                old_review = json.load(f)
                existing_items = old_review.get("items", [])
            print(f"[DEBUG] 合并已有审核文件: {len(existing_items)} 条旧记录")
        except (json.JSONDecodeError, FileNotFoundError):
            pass

    # 已存在的 URL 集合（避免重复添加）
    existing_urls = {item["url"] for item in existing_items if item.get("url")}

    # 把本轮结果转成审核记录格式
    new_items = []
    for r in valid_results:
        article = r.get("article", {})
        analysis = r.get("analysis", {})

        url = article.get("url", "")
        if url in existing_urls:
            continue  # 跳过已存在的

        # 组装审核记录（每一条都要人工打分）
        review_item = {
            "title": article.get("title", ""),
            "url": url,
            "summary": analysis.get("summary", ""),
            "importance": analysis.get("importance", ""),
            "affected_assets": analysis.get("key_assets", []),
            "market_impact": analysis.get("impact", {}),
            "sentiment": analysis.get("sentiment", "neutral"),
            "reasoning": analysis.get("macro_logic", ""),
            # 人工检查字段（初始为空，等用户填写）
            "human_check": None,       # null=未检查, "correct", "questionable", "wrong"
            "human_note": "",          # 人工备注
            "checked_at": None,        # 检查时间
        }
        existing_urls.add(url)
        new_items.append(review_item)

    if not new_items:
        print("[DEBUG] 没有新增的待审核记录")
        return

    # 合并旧+新
    all_items = existing_items + new_items

    review_data = {
        "date": date_str,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total": len(all_items),
        "checked": sum(1 for i in all_items if i["human_check"] is not None),
        "unchecked": sum(1 for i in all_items if i["human_check"] is None),
        "items": all_items,
    }

    # 确保目录存在
    os.makedirs(os.path.join("data", "review"), exist_ok=True)

    with open(review_path, "w", encoding="utf-8") as f:
        json.dump(review_data, f, ensure_ascii=False, indent=2)

    print(f"📝 待审核文件已生成: {review_path}")
    print(f"   共 {len(all_items)} 条，其中 {review_data['unchecked']} 条待检查")
