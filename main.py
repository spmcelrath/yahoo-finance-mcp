#!/usr/bin/env python3
"""
Yahoo Finance MCP — Read-only MCP server for surfacing financial markets data.

Tickers are configured via tickers.yaml with analyst_tags for flexible filtering.
The LLM uses list_tickers / get_watchlist_updates as the primary interface, with
direct-access tools available for any ticker by symbol.
"""

import os
import sys
import json
import asyncio
import logging
from datetime import datetime, timezone
from enum import Enum
from typing import List, Dict, Optional, Union, Any
from functools import wraps
from pathlib import Path

import yaml
import nest_asyncio
import yfinance as yf
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

mcp = FastMCP("yahoo-finance-mcp")

# ---------------------------------------------------------------------------
# Logging (console-only)
# ---------------------------------------------------------------------------

logger = logging.getLogger("yahoo_finance_mcp")
logger.setLevel(logging.ERROR)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.ERROR)
console_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s"))
logger.addHandler(console_handler)

# ---------------------------------------------------------------------------
# Ticker config (YAML)
# ---------------------------------------------------------------------------

_script_dir = os.path.dirname(os.path.abspath(__file__))
_config_path = os.getenv("YAHOO_TICKERS_CONFIG", os.path.join(_script_dir, "tickers.yaml"))

TICKER_TARGETS: List[dict] = []


def _load_ticker_config() -> None:
    global TICKER_TARGETS
    if not os.path.exists(_config_path):
        print(
            f"WARNING: Ticker config not found at {_config_path}. "
            "Tag-based tools will return empty results.",
            file=sys.stderr,
        )
        TICKER_TARGETS = []
        return
    with open(_config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    TICKER_TARGETS = raw.get("targets", [])


def _get_enabled_targets() -> List[dict]:
    return [t for t in TICKER_TARGETS if t.get("enabled", True)]


def _get_all_tags() -> List[str]:
    tags: set[str] = set()
    for t in _get_enabled_targets():
        for tag in t.get("analyst_tags", []):
            tags.add(tag)
    return sorted(tags)


def _match_targets_by_tags(tags: List[str]) -> List[tuple[dict, int]]:
    """Return (target, match_count) pairs for enabled targets matching at least one tag.

    Sorted by match_count descending (best matches first).
    """
    tag_set = set(tags)
    matches = []
    for target in _get_enabled_targets():
        target_tags = set(target.get("analyst_tags", []))
        overlap = len(tag_set & target_tags)
        if overlap > 0:
            matches.append((target, overlap))
    matches.sort(key=lambda x: x[1], reverse=True)
    return matches


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class ErrorCategory(str, Enum):
    TICKER = "TICKER"
    PRICE = "PRICE"
    FINANCIAL = "FINANCIAL"
    OPTION = "OPTION"
    AUTH = "AUTH"


def json_serializer(obj):
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def log_and_format_error(
    function_name: str,
    error: Exception,
    prefix: Optional[Union[ErrorCategory, str]] = None,
    user_message: str = None,
    **kwargs,
) -> str:
    if prefix is None:
        for category in ErrorCategory:
            if category.name.lower() in function_name.lower():
                prefix = category
                break
    prefix_str = prefix.value if isinstance(prefix, ErrorCategory) else (prefix or "GEN")
    error_code = f"{prefix_str}-ERR-{abs(hash(function_name)) % 1000:03d}"

    context = ", ".join(f"{k}={v}" for k, v in kwargs.items())
    logger.error(f"Error in {function_name} ({context}) - Code: {error_code}", exc_info=True)

    if user_message:
        return user_message
    return f"An error occurred (code: {error_code}). Check logs for details."


def _format_number(value, decimals: int = 2, is_currency: bool = False) -> str:
    """Format a number for display with optional currency prefix."""
    if value is None:
        return "N/A"
    try:
        num = float(value)
        if abs(num) >= 1_000_000_000_000:
            formatted = f"{num / 1_000_000_000_000:.{decimals}f}T"
        elif abs(num) >= 1_000_000_000:
            formatted = f"{num / 1_000_000_000:.{decimals}f}B"
        elif abs(num) >= 1_000_000:
            formatted = f"{num / 1_000_000:.{decimals}f}M"
        elif abs(num) >= 1_000:
            formatted = f"{num:,.{decimals}f}"
        else:
            formatted = f"{num:.{decimals}f}"
        return f"${formatted}" if is_currency else formatted
    except (ValueError, TypeError):
        return str(value)


def _format_pct(value) -> str:
    """Format a value as percentage."""
    if value is None:
        return "N/A"
    try:
        return f"{float(value) * 100:.2f}%"
    except (ValueError, TypeError):
        return str(value)


def _safe_get(info: dict, key: str, default="N/A"):
    """Safely get a value from a dict, returning default if missing or None."""
    val = info.get(key)
    return val if val is not None else default


def _df_to_text(df, max_rows: int = 50) -> str:
    """Convert a pandas DataFrame to a readable text table."""
    if df is None or df.empty:
        return "(no data)"
    df = df.head(max_rows)
    # Format the index (dates) if it's a DatetimeIndex
    if hasattr(df.index, "strftime"):
        df = df.copy()
        df.index = df.index.strftime("%Y-%m-%d")
    return df.to_string()


# ---------------------------------------------------------------------------
# Tag-based tools (primary interface)
# ---------------------------------------------------------------------------


@mcp.tool(annotations=ToolAnnotations(title="List Tickers", readOnlyHint=True))
async def list_tickers() -> str:
    """
    List all configured ticker watchlist targets with their aliases, tags, and symbols.
    Use this to discover available tags before calling get_watchlist_updates.

    Returns each enabled ticker's alias, symbol, and analyst_tags.
    Also lists all unique tags across all tickers for easy reference.
    """
    enabled = _get_enabled_targets()
    if not enabled:
        return "No enabled tickers configured. Add targets to tickers.yaml."

    all_tags = _get_all_tags()
    lines = [f"Available tags: {', '.join(all_tags)}", ""]

    for t in enabled:
        alias = t.get("alias", "unnamed")
        ticker = t.get("ticker", "?")
        tags = ", ".join(t.get("analyst_tags", []))
        lines.append(f"{alias} ({ticker}) | tags: [{tags}]")

    return "\n".join(lines)


@mcp.tool(annotations=ToolAnnotations(title="Get Watchlist Updates", readOnlyHint=True))
async def get_watchlist_updates(
    tags: List[str],
    period: str = "5d",
    include_premarket: bool = False,
) -> str:
    """
    Get price summaries for watchlist tickers matching the given tags.

    Tickers are weighted by tag relevance — a ticker matching 3 of your tags is
    listed before one matching only 1.

    Args:
        tags: List of analyst tags to filter by (e.g. ["macro", "crypto"]).
              Tickers matching more tags are prioritized.
        period: Price history period for the sparkline context.
                Valid: 1d, 5d, 1mo, 3mo, 6mo, 1y. Default: 5d.
        include_premarket: Include pre/post market price if available.
    """
    if not tags:
        return "Provide at least one tag. Use list_tickers to see available tags."

    matches = _match_targets_by_tags(tags)
    if not matches:
        available = ", ".join(_get_all_tags())
        return f"No enabled tickers match tags {tags}. Available tags: {available}"

    lines = []
    errors = []

    for target, relevance in matches:
        alias = target.get("alias", "unnamed")
        symbol = target.get("ticker")
        if not symbol:
            errors.append(f"{alias}: no ticker configured")
            continue
        try:
            tk = yf.Ticker(symbol)
            info = tk.fast_info

            price = getattr(info, "last_price", None)
            prev_close = getattr(info, "previous_close", None)
            day_high = getattr(info, "day_high", None)
            day_low = getattr(info, "day_low", None)
            market_cap = getattr(info, "market_cap", None)

            # Calculate change
            change_str = ""
            if price is not None and prev_close is not None and prev_close != 0:
                change = price - prev_close
                change_pct = (change / prev_close) * 100
                sign = "+" if change >= 0 else ""
                change_str = f" | {sign}{change:.2f} ({sign}{change_pct:.2f}%)"

            # Period high/low from history
            period_context = ""
            try:
                hist = tk.history(period=period)
                if not hist.empty:
                    p_high = hist["High"].max()
                    p_low = hist["Low"].min()
                    period_context = f" | {period} range: {p_low:.2f}–{p_high:.2f}"
            except Exception:
                pass

            price_str = _format_number(price, decimals=2, is_currency=True)
            cap_str = f" | MCap: {_format_number(market_cap, is_currency=True)}" if market_cap else ""
            range_str = f" | Day: {day_low:.2f}–{day_high:.2f}" if day_low and day_high else ""

            lines.append(
                f"[{alias}] {symbol}: {price_str}{change_str}{range_str}{cap_str}{period_context}"
            )

        except Exception as e:
            errors.append(f"{alias} ({symbol}): {e}")

    result = "\n".join(lines)
    if errors:
        result += "\n\n--- Errors ---\n" + "\n".join(errors)
    return result


# ---------------------------------------------------------------------------
# Direct access tools — Price & Quote
# ---------------------------------------------------------------------------


@mcp.tool(annotations=ToolAnnotations(title="Get Stock Quote", readOnlyHint=True))
async def get_quote(ticker: str) -> str:
    """
    Get a detailed quote for a single ticker including price, volume, market cap,
    52-week range, and key valuation metrics.

    Args:
        ticker: Yahoo Finance ticker symbol (e.g. AAPL, BTC-USD, ^GSPC, GC=F).
    """
    try:
        tk = yf.Ticker(ticker)
        info = tk.info

        lines = [
            f"=== {_safe_get(info, 'shortName', ticker)} ({ticker}) ===",
            f"Price: {_format_number(_safe_get(info, 'currentPrice'), is_currency=True)}",
            f"Previous Close: {_format_number(_safe_get(info, 'previousClose'), is_currency=True)}",
            f"Open: {_format_number(_safe_get(info, 'open'), is_currency=True)}",
            f"Day Range: {_safe_get(info, 'dayLow')} – {_safe_get(info, 'dayHigh')}",
            f"52w Range: {_safe_get(info, 'fiftyTwoWeekLow')} – {_safe_get(info, 'fiftyTwoWeekHigh')}",
            f"Volume: {_format_number(_safe_get(info, 'volume'))}",
            f"Avg Volume: {_format_number(_safe_get(info, 'averageVolume'))}",
            f"Market Cap: {_format_number(_safe_get(info, 'marketCap'), is_currency=True)}",
        ]

        # Valuation metrics (equities only)
        pe = _safe_get(info, "trailingPE")
        fwd_pe = _safe_get(info, "forwardPE")
        pb = _safe_get(info, "priceToBook")
        if pe != "N/A" or fwd_pe != "N/A":
            lines.append("")
            lines.append("--- Valuation ---")
            lines.append(f"P/E (TTM): {pe}")
            lines.append(f"P/E (Fwd): {fwd_pe}")
            lines.append(f"P/B: {pb}")
            lines.append(f"PEG: {_safe_get(info, 'pegRatio')}")
            lines.append(f"EPS (TTM): {_safe_get(info, 'trailingEps')}")
            lines.append(f"EPS (Fwd): {_safe_get(info, 'forwardEps')}")

        # Dividend info
        div_yield = info.get("dividendYield")
        if div_yield is not None:
            lines.append("")
            lines.append("--- Dividends ---")
            # yfinance dividendYield is already in % form (0.41 = 0.41%), not a ratio
            lines.append(f"Yield: {div_yield:.2f}%")
            lines.append(f"Annual Rate: {_format_number(_safe_get(info, 'dividendRate'), is_currency=True)}")
            lines.append(f"Ex-Date: {_safe_get(info, 'exDividendDate')}")

        # Sector / Industry
        sector = info.get("sector")
        if sector:
            lines.append("")
            lines.append(f"Sector: {sector}")
            lines.append(f"Industry: {_safe_get(info, 'industry')}")

        # Summary
        summary = info.get("longBusinessSummary")
        if summary:
            lines.append("")
            lines.append(f"About: {summary[:300]}{'...' if len(summary) > 300 else ''}")

        return "\n".join(lines)
    except Exception as e:
        return log_and_format_error("get_quote", e, prefix=ErrorCategory.TICKER, ticker=ticker)


@mcp.tool(annotations=ToolAnnotations(title="Get Historical Prices", readOnlyHint=True))
async def get_historical_prices(
    ticker: str,
    period: str = "1mo",
    interval: str = "1d",
) -> str:
    """
    Get historical OHLCV price data for a ticker.

    Args:
        ticker: Yahoo Finance ticker symbol.
        period: Data period. Valid: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max.
        interval: Data interval. Valid: 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo.
                  Intraday intervals (< 1d) only available for periods <= 60 days.
    """
    try:
        tk = yf.Ticker(ticker)
        hist = tk.history(period=period, interval=interval)
        if hist.empty:
            return f"No historical data for {ticker} with period={period}, interval={interval}."

        # Summary stats
        latest = hist.iloc[-1]
        earliest = hist.iloc[0]
        pct_change = ((latest["Close"] - earliest["Close"]) / earliest["Close"]) * 100

        lines = [
            f"=== {ticker} — {period} @ {interval} ({len(hist)} bars) ===",
            f"Period Return: {pct_change:+.2f}%",
            f"High: {hist['High'].max():.2f} | Low: {hist['Low'].min():.2f}",
            f"Avg Volume: {hist['Volume'].mean():,.0f}",
            "",
        ]
        lines.append(_df_to_text(hist[["Open", "High", "Low", "Close", "Volume"]]))

        return "\n".join(lines)
    except Exception as e:
        return log_and_format_error("get_historical_prices", e, prefix=ErrorCategory.PRICE, ticker=ticker)


# ---------------------------------------------------------------------------
# Direct access tools — Fundamentals
# ---------------------------------------------------------------------------


@mcp.tool(annotations=ToolAnnotations(title="Get Financial Statements", readOnlyHint=True))
async def get_financials(
    ticker: str,
    statement: str = "income",
    quarterly: bool = False,
) -> str:
    """
    Get financial statements for a company.

    Args:
        ticker: Yahoo Finance ticker symbol.
        statement: One of: income, balance, cashflow.
        quarterly: If true, return quarterly data instead of annual.
    """
    try:
        tk = yf.Ticker(ticker)
        freq = "quarterly" if quarterly else "annual"

        statement_map = {
            "income": (tk.quarterly_income_stmt if quarterly else tk.income_stmt, "Income Statement"),
            "balance": (tk.quarterly_balance_sheet if quarterly else tk.balance_sheet, "Balance Sheet"),
            "cashflow": (tk.quarterly_cashflow if quarterly else tk.cashflow, "Cash Flow"),
        }

        if statement not in statement_map:
            return f"Invalid statement type '{statement}'. Choose: income, balance, cashflow."

        df, label = statement_map[statement]
        if df is None or df.empty:
            return f"No {label} data available for {ticker}."

        lines = [f"=== {ticker} — {label} ({freq}) ===", ""]
        lines.append(_df_to_text(df, max_rows=60))

        return "\n".join(lines)
    except Exception as e:
        return log_and_format_error("get_financials", e, prefix=ErrorCategory.FINANCIAL, ticker=ticker)


@mcp.tool(annotations=ToolAnnotations(title="Get Key Metrics", readOnlyHint=True))
async def get_key_metrics(ticker: str) -> str:
    """
    Get key financial metrics and ratios for a company: profitability, growth,
    leverage, and efficiency metrics.

    Args:
        ticker: Yahoo Finance ticker symbol.
    """
    try:
        tk = yf.Ticker(ticker)
        info = tk.info

        lines = [f"=== {ticker} — Key Metrics ==="]

        # Profitability
        lines.append("")
        lines.append("--- Profitability ---")
        lines.append(f"Gross Margin: {_format_pct(_safe_get(info, 'grossMargins'))}")
        lines.append(f"Operating Margin: {_format_pct(_safe_get(info, 'operatingMargins'))}")
        lines.append(f"Profit Margin: {_format_pct(_safe_get(info, 'profitMargins'))}")
        lines.append(f"ROE: {_format_pct(_safe_get(info, 'returnOnEquity'))}")
        lines.append(f"ROA: {_format_pct(_safe_get(info, 'returnOnAssets'))}")

        # Growth
        lines.append("")
        lines.append("--- Growth ---")
        lines.append(f"Revenue Growth (QoQ): {_format_pct(_safe_get(info, 'revenueGrowth'))}")
        lines.append(f"Earnings Growth (QoQ): {_format_pct(_safe_get(info, 'earningsGrowth'))}")

        # Leverage
        lines.append("")
        lines.append("--- Leverage ---")
        lines.append(f"Debt/Equity: {_safe_get(info, 'debtToEquity')}")
        lines.append(f"Current Ratio: {_safe_get(info, 'currentRatio')}")
        lines.append(f"Quick Ratio: {_safe_get(info, 'quickRatio')}")

        # Cash
        lines.append("")
        lines.append("--- Cash & Revenue ---")
        lines.append(f"Total Cash: {_format_number(_safe_get(info, 'totalCash'), is_currency=True)}")
        lines.append(f"Total Debt: {_format_number(_safe_get(info, 'totalDebt'), is_currency=True)}")
        lines.append(f"Total Revenue: {_format_number(_safe_get(info, 'totalRevenue'), is_currency=True)}")
        lines.append(f"Free Cash Flow: {_format_number(_safe_get(info, 'freeCashflow'), is_currency=True)}")
        lines.append(f"Operating Cash Flow: {_format_number(_safe_get(info, 'operatingCashflow'), is_currency=True)}")

        return "\n".join(lines)
    except Exception as e:
        return log_and_format_error("get_key_metrics", e, prefix=ErrorCategory.FINANCIAL, ticker=ticker)


# ---------------------------------------------------------------------------
# Direct access tools — Holders & Recommendations
# ---------------------------------------------------------------------------


@mcp.tool(annotations=ToolAnnotations(title="Get Holders", readOnlyHint=True))
async def get_holders(ticker: str) -> str:
    """
    Get institutional and mutual fund holders for a stock, plus insider transactions.

    Args:
        ticker: Yahoo Finance ticker symbol.
    """
    try:
        tk = yf.Ticker(ticker)
        lines = [f"=== {ticker} — Holders ==="]

        # Major holders
        try:
            major = tk.major_holders
            if major is not None and not major.empty:
                lines.append("")
                lines.append("--- Major Holders ---")
                lines.append(_df_to_text(major))
        except Exception:
            pass

        # Top institutional
        try:
            inst = tk.institutional_holders
            if inst is not None and not inst.empty:
                lines.append("")
                lines.append("--- Top Institutional Holders ---")
                lines.append(_df_to_text(inst.head(15)))
        except Exception:
            pass

        # Top mutual fund
        try:
            mf = tk.mutualfund_holders
            if mf is not None and not mf.empty:
                lines.append("")
                lines.append("--- Top Mutual Fund Holders ---")
                lines.append(_df_to_text(mf.head(15)))
        except Exception:
            pass

        # Insider transactions
        try:
            insider = tk.insider_transactions
            if insider is not None and not insider.empty:
                lines.append("")
                lines.append("--- Recent Insider Transactions ---")
                lines.append(_df_to_text(insider.head(15)))
        except Exception:
            pass

        if len(lines) == 1:
            return f"No holder data available for {ticker}."

        return "\n".join(lines)
    except Exception as e:
        return log_and_format_error("get_holders", e, prefix=ErrorCategory.TICKER, ticker=ticker)


@mcp.tool(annotations=ToolAnnotations(title="Get Recommendations", readOnlyHint=True))
async def get_recommendations(ticker: str) -> str:
    """
    Get analyst recommendations and price targets for a stock.

    Args:
        ticker: Yahoo Finance ticker symbol.
    """
    try:
        tk = yf.Ticker(ticker)
        info = tk.info
        lines = [f"=== {ticker} — Analyst Ratings ==="]

        # Price targets
        target_high = info.get("targetHighPrice")
        target_low = info.get("targetLowPrice")
        target_mean = info.get("targetMeanPrice")
        target_median = info.get("targetMedianPrice")
        current = info.get("currentPrice")

        if target_mean is not None:
            lines.append("")
            lines.append("--- Price Targets ---")
            lines.append(f"Current: {_format_number(current, is_currency=True)}")
            lines.append(f"Target Mean: {_format_number(target_mean, is_currency=True)}")
            lines.append(f"Target Median: {_format_number(target_median, is_currency=True)}")
            lines.append(f"Target Low: {_format_number(target_low, is_currency=True)}")
            lines.append(f"Target High: {_format_number(target_high, is_currency=True)}")
            if current and target_mean:
                upside = ((target_mean - current) / current) * 100
                lines.append(f"Implied Upside: {upside:+.1f}%")

        lines.append(f"Recommendation: {_safe_get(info, 'recommendationKey', 'N/A').upper()}")
        lines.append(f"Number of Analysts: {_safe_get(info, 'numberOfAnalystOpinions')}")

        # Recommendations history
        try:
            recs = tk.recommendations
            if recs is not None and not recs.empty:
                lines.append("")
                lines.append("--- Recent Recommendations ---")
                lines.append(_df_to_text(recs.tail(20)))
        except Exception:
            pass

        # Upgrades/downgrades
        try:
            upgrades = tk.upgrades_downgrades
            if upgrades is not None and not upgrades.empty:
                lines.append("")
                lines.append("--- Recent Upgrades/Downgrades ---")
                lines.append(_df_to_text(upgrades.tail(15)))
        except Exception:
            pass

        return "\n".join(lines)
    except Exception as e:
        return log_and_format_error("get_recommendations", e, prefix=ErrorCategory.TICKER, ticker=ticker)


# ---------------------------------------------------------------------------
# Direct access tools — Options
# ---------------------------------------------------------------------------


@mcp.tool(annotations=ToolAnnotations(title="Get Options Chain", readOnlyHint=True))
async def get_options(
    ticker: str,
    expiration: Optional[str] = None,
    option_type: str = "both",
) -> str:
    """
    Get options chain data for a ticker.

    Args:
        ticker: Yahoo Finance ticker symbol.
        expiration: Expiration date string (YYYY-MM-DD). If not provided, lists
                    available expiration dates instead.
        option_type: One of: calls, puts, both. Default: both.
    """
    try:
        tk = yf.Ticker(ticker)
        expirations = tk.options

        if not expirations:
            return f"No options data available for {ticker}."

        if expiration is None:
            lines = [
                f"=== {ticker} — Options Expirations ===",
                f"Available dates ({len(expirations)}):",
                "",
            ]
            for exp in expirations:
                lines.append(f"  {exp}")
            lines.append("")
            lines.append("Call get_options again with an expiration date to see the chain.")
            return "\n".join(lines)

        chain = tk.option_chain(expiration)
        lines = [f"=== {ticker} — Options Chain ({expiration}) ==="]

        if option_type in ("calls", "both"):
            lines.append("")
            lines.append(f"--- Calls ({len(chain.calls)} contracts) ---")
            cols = ["strike", "lastPrice", "bid", "ask", "volume", "openInterest", "impliedVolatility"]
            available_cols = [c for c in cols if c in chain.calls.columns]
            lines.append(_df_to_text(chain.calls[available_cols]))

        if option_type in ("puts", "both"):
            lines.append("")
            lines.append(f"--- Puts ({len(chain.puts)} contracts) ---")
            cols = ["strike", "lastPrice", "bid", "ask", "volume", "openInterest", "impliedVolatility"]
            available_cols = [c for c in cols if c in chain.puts.columns]
            lines.append(_df_to_text(chain.puts[available_cols]))

        return "\n".join(lines)
    except Exception as e:
        return log_and_format_error("get_options", e, prefix=ErrorCategory.OPTION, ticker=ticker)


# ---------------------------------------------------------------------------
# Direct access tools — News & Actions
# ---------------------------------------------------------------------------


@mcp.tool(annotations=ToolAnnotations(title="Get News", readOnlyHint=True))
async def get_news(ticker: str) -> str:
    """
    Get recent news articles for a ticker from Yahoo Finance.

    Args:
        ticker: Yahoo Finance ticker symbol.
    """
    try:
        tk = yf.Ticker(ticker)
        news = tk.news

        if not news:
            return f"No recent news for {ticker}."

        lines = [f"=== {ticker} — Recent News ===", ""]

        for article in news[:15]:
            content = article.get("content", {})
            title = content.get("title", article.get("title", "Untitled"))
            publisher = content.get("provider", {}).get("displayName", "Unknown")

            pub_date = ""
            pub_time = content.get("pubDate", "")
            if pub_time:
                pub_date = f" | {pub_time[:10]}"

            url = content.get("canonicalUrl", {}).get("url", "")
            url_str = f"\n  {url}" if url else ""

            lines.append(f"• {title}")
            lines.append(f"  {publisher}{pub_date}{url_str}")
            lines.append("")

        return "\n".join(lines)
    except Exception as e:
        return log_and_format_error("get_news", e, prefix=ErrorCategory.TICKER, ticker=ticker)


@mcp.tool(annotations=ToolAnnotations(title="Get Dividends & Splits", readOnlyHint=True))
async def get_actions(ticker: str) -> str:
    """
    Get historical dividend payments and stock split data.

    Args:
        ticker: Yahoo Finance ticker symbol.
    """
    try:
        tk = yf.Ticker(ticker)
        lines = [f"=== {ticker} — Corporate Actions ==="]

        # Dividends
        divs = tk.dividends
        if divs is not None and not divs.empty:
            lines.append("")
            lines.append(f"--- Dividends (last 20) ---")
            recent = divs.tail(20)
            for date, amount in recent.items():
                lines.append(f"  {date.strftime('%Y-%m-%d')}: ${amount:.4f}")
        else:
            lines.append("\nNo dividend history.")

        # Splits
        splits = tk.splits
        if splits is not None and not splits.empty:
            lines.append("")
            lines.append("--- Stock Splits ---")
            for date, ratio in splits.items():
                lines.append(f"  {date.strftime('%Y-%m-%d')}: {ratio}")
        else:
            lines.append("\nNo split history.")

        return "\n".join(lines)
    except Exception as e:
        return log_and_format_error("get_actions", e, prefix=ErrorCategory.TICKER, ticker=ticker)


# ---------------------------------------------------------------------------
# Screening / Multi-ticker tools
# ---------------------------------------------------------------------------


@mcp.tool(annotations=ToolAnnotations(title="Compare Tickers", readOnlyHint=True))
async def compare_tickers(
    tickers: List[str],
    period: str = "1mo",
) -> str:
    """
    Compare price performance across multiple tickers over a given period.

    Args:
        tickers: List of Yahoo Finance ticker symbols (e.g. ["AAPL", "MSFT", "GOOGL"]).
        period: Comparison period. Valid: 1d, 5d, 1mo, 3mo, 6mo, 1y, ytd.
    """
    try:
        if len(tickers) > 20:
            return "Maximum 20 tickers for comparison."

        lines = [f"=== Performance Comparison — {period} ===", ""]

        results = []
        for symbol in tickers:
            try:
                tk = yf.Ticker(symbol)
                hist = tk.history(period=period)
                if hist.empty:
                    results.append((symbol, None, None, None, None))
                    continue

                start_price = hist["Close"].iloc[0]
                end_price = hist["Close"].iloc[-1]
                pct_return = ((end_price - start_price) / start_price) * 100
                high = hist["High"].max()
                low = hist["Low"].min()
                results.append((symbol, end_price, pct_return, high, low))
            except Exception as e:
                results.append((symbol, None, None, None, None))

        # Sort by return descending
        results.sort(key=lambda x: x[2] if x[2] is not None else float("-inf"), reverse=True)

        header = f"{'Ticker':<10} {'Price':>10} {'Return':>10} {'High':>10} {'Low':>10}"
        lines.append(header)
        lines.append("-" * len(header))

        for symbol, price, ret, high, low in results:
            if price is None:
                lines.append(f"{symbol:<10} {'N/A':>10} {'N/A':>10} {'N/A':>10} {'N/A':>10}")
            else:
                lines.append(
                    f"{symbol:<10} {price:>10.2f} {ret:>+9.2f}% {high:>10.2f} {low:>10.2f}"
                )

        return "\n".join(lines)
    except Exception as e:
        return log_and_format_error("compare_tickers", e, prefix=ErrorCategory.PRICE, tickers=tickers)


@mcp.tool(annotations=ToolAnnotations(title="Search Tickers", readOnlyHint=True))
async def search_tickers(query: str) -> str:
    """
    Search for ticker symbols by company name or keyword using Yahoo Finance.

    Args:
        query: Search term (e.g. "apple", "bitcoin etf", "semiconductor").
    """
    try:
        import yfinance as yf

        results = yf.Search(query)
        quotes = results.quotes if hasattr(results, "quotes") else []
        news = results.news if hasattr(results, "news") else []

        if not quotes and not news:
            return f"No results found for '{query}'."

        lines = [f"=== Search Results: '{query}' ==="]

        if quotes:
            lines.append("")
            lines.append("--- Matching Tickers ---")
            for q in quotes[:15]:
                symbol = q.get("symbol", "?")
                name = q.get("shortname") or q.get("longname", "")
                exchange = q.get("exchange", "")
                qtype = q.get("quoteType", "")
                lines.append(f"  {symbol:<12} {name} ({exchange}, {qtype})")

        if news:
            lines.append("")
            lines.append("--- Related News ---")
            for n in news[:5]:
                title = n.get("title", "Untitled")
                lines.append(f"  • {title}")

        return "\n".join(lines)
    except Exception as e:
        return log_and_format_error("search_tickers", e, prefix=ErrorCategory.TICKER, query=query)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


async def _main() -> None:
    _load_ticker_config()

    enabled = _get_enabled_targets()
    all_tags = _get_all_tags()

    print(f"Loaded {len(enabled)} enabled tickers with tags: {', '.join(all_tags)}", file=sys.stderr)
    print("Yahoo Finance MCP running (read-only).", file=sys.stderr)

    await mcp.run_stdio_async()


def main() -> None:
    nest_asyncio.apply()
    asyncio.run(_main())


if __name__ == "__main__":
    main()
