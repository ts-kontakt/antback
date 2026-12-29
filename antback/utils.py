#!/usr/bin/python
# coding=utf-8
import datetime as dtm
import math
import re
from collections import defaultdict, deque
from html import escape
from pprint import pprint

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

try:
    from .comnt import write_from_template
except ImportError:
    from comnt import write_from_template

__all__ = [
    "get_drawdown",
    "pct_diff",
    "pct_dist",
    "datetime_to_str",
    "RollingList",
    "NamedRollingLists",
    "PerTickerRollingStore",
    "RollingArray",
    "NamedRollingArrays",
    "PerTickerNamedRollingArrays",
    "Candle",
    "new_cross_func_np",
    "new_cross_func",
    "new_wait_n_bars",
    "new_multi_ticker_wait",
    "get_monthly_points",
    "get_weekly_points",
    "new_atr_func",
    "new_atr_stop_func",
    "create_multi_atr_func",
    "create_sma_func",
    "get_pre_dates_for_targets",
    "get_orders",
    "calculate_annual_growth_rate",
    "summary",
    "remove_outliers",
    "calculate_avg_duration",
    "find_longest_streaks_vectorized",
    "analyze_trades",
    "get_year_stats_p",
    "get_year_stats",
    "format_spans",
    "render_year_table",
    "html_report",
    "excel_report",
]


def get_drawdown(prices):
    """Vectorized calculation of maximum drawdown for a numpy array of prices."""
    if len(prices) == 0:
        return {"max_dd": 0.0, "index": 0, "start": 0}
    assert np.all(prices >= 0), "All prices must be non-negative"

    peaks = np.maximum.accumulate(prices)
    drawdowns = 100 * (peaks - prices) / peaks
    max_dd_idx = np.argmax(drawdowns)
    max_dd = drawdowns[max_dd_idx]
    peak_at_max_dd = peaks[max_dd_idx]

    start_idx = np.where(prices[: max_dd_idx + 1] == peak_at_max_dd)[0][-1]

    return {"max_dd": max_dd * -1, "index": max_dd_idx, "start": start_idx}


def pct_diff(prev, today):
    if prev == 0 or math.isnan(prev):
        return float("nan")
    return (today - prev) / prev * 100


class RollingList:
    __slots__ = ("_buffer",)
    """Maintain a fixed-length list using deque."""

    def __init__(self, maxlen):
        self._buffer = deque(maxlen=maxlen)

    def append(self, value):
        """Append a value to the list."""
        self._buffer.append(value)

    def values(self):
        """Return list of current values."""
        return list(self._buffer)


class NamedRollingLists:
    __slots__ = ("_data", "_maxlen")
    """Store multiple RollingLists keyed by name."""

    def __init__(self, maxlen=10):
        self._data = {}
        self._maxlen = maxlen

    def append(self, key, value):
        """Append a value to the list for a given key."""
        if key not in self._data:
            self._data[key] = RollingList(self._maxlen)
        self._data[key].append(value)

    def get(self, key):
        """Return list of values for a given key."""
        return self._data.get(key, RollingList(self._maxlen)).values()

    def get_keys(self):
        """Return list of stored keys."""
        return list(self._data.keys())

    def __repr__(self):
        return str({k: v.values() for k, v in self._data.items()})


class PerTickerRollingStore:
    __slots__ = ("_store", "_array_size")
    """Store multiple named rolling lists per key."""

    def __init__(self, array_size=10):
        self._store = defaultdict(dict)
        self._array_size = array_size

    def append(self, key, series_name, value):
        """Append a value to the series for a key."""
        if series_name not in self._store[key]:
            self._store[key][series_name] = RollingList(self._array_size)
        self._store[key][series_name].append(value)

    def get(self, key, series_name):
        """Return list of values for a given key and series."""
        series = self._store.get(key, {})
        rolling_list = series.get(series_name)
        return rolling_list.values() if rolling_list else None

    def __repr__(self):
        return str(
            {
                key: {name: arr.values() for name, arr in series.items()}
                for key, series in self._store.items()
            }
        )


class RollingArray:
    """Fixed-length window backed by a numpy array with O(1) amortised append.

    values() is a zero-copy, read-only view whose length grows 0..size during
    warm-up (never zero-padded), so `len(values()) >= N` is a correct readiness
    test. The buffer is 4x oversized, so compaction happens only once per
    ~3*size appends and the live window stays one contiguous slice.
    """

    __slots__ = ("_b", "_size", "_cap", "_pos", "_n")

    def __init__(self, size, dtype=float):
        if size < 1:
            raise ValueError("size must be >= 1")
        self._size = size
        self._cap = 4 * size
        self._b = np.zeros(self._cap, dtype=dtype)
        self._pos = 0
        self._n = 0

    def append(self, value):
        if self._pos == self._cap:
            # End of buffer: move the newest `size` values to the front, then
            # continue writing after them. Compaction only fires when the
            # window is already full (it needs >= 4*size appends), so this
            # never interacts with warm-up.
            self._b[:self._size] = self._b[self._cap - self._size:]
            self._pos = self._size
        self._b[self._pos] = value
        self._pos += 1
        if self._n < self._size:
            self._n += 1

    def __len__(self):
        return self._n

    def values(self):
        """Chronological, zero-copy, read-only view of the current window."""
        view = self._b[self._pos - self._n:self._pos]
        view.setflags(write=False)
        return view


class NamedRollingArrays:
    __slots__ = ("_buffers", "_buffer_size")
    """Store multiple RollingArrays keyed by name."""

    def __init__(self, array_size=10):
        self._buffers = {}
        self._buffer_size = array_size

    def append(self, key, value):
        """Append a value to the array for a key."""
        if key not in self._buffers:
            self._buffers[key] = RollingArray(self._buffer_size)
        self._buffers[key].append(value)

    def get(self, key):
        """Return array values for a given key."""
        buffer = self._buffers.get(key)
        return buffer.values() if buffer else None

    def __repr__(self):
        return str({k: v.values() for k, v in self._buffers.items()})


class PerTickerNamedRollingArrays:
    __slots__ = ("_store", "_array_size")
    """Store multiple named rolling arrays per key."""

    def __init__(self, array_size=10):
        self._store = defaultdict(dict)
        self._array_size = array_size

    def append(self, key, series_name, value):
        """Append a value to the series for a key."""
        if series_name not in self._store[key]:
            self._store[key][series_name] = RollingArray(self._array_size)
        self._store[key][series_name].append(value)

    def get(self, key, series_name):
        """Return array values for a given key and series."""
        series = self._store.get(key, {})
        rolling_array = series.get(series_name)
        return rolling_array.values() if rolling_array else None

    def __repr__(self):
        return str(
            {
                key: {name: arr.values() for name, arr in series.items()}
                for key, series in self._store.items()
            }
        )


def pct_dist(prev, today):
    """Return absolute percentage difference between two values."""
    distance = math.sqrt((prev - today) ** 2)
    try:
        return abs((distance / max(prev, today)) * 100.0)
    except ZeroDivisionError:
        return 0


class Candle:
    """Represent a candlestick with OHLC values."""

    __slots__ = (
        "op",
        "hi",
        "lo",
        "cl",
        "half",
        "opcldist_prc",
        "is_white",
        "is_black",
        "is_equal",
        "is_doji_std",
        "is_doji_grave",
        "is_doji_fly",
        "ibs",
    )

    def __init__(self, op, hi, lo, cl):
        op, hi, lo, cl = float(op), float(hi), float(lo), float(cl)
        if not (hi >= lo and hi >= max(op, cl) and lo <= min(op, cl)):
            raise ValueError("Invalid candle values")

        self.op = op
        self.hi = hi
        self.lo = lo
        self.cl = cl
        self.half = (op + cl) / 2.0
        self.opcldist_prc = pct_dist(op, cl)

        self.is_white = op < cl
        self.is_black = op > cl
        self.is_equal = op == cl

        self.is_doji_std = False
        self.is_doji_grave = False
        self.is_doji_fly = False

        if self.is_equal:
            if hi > lo and hi > cl and lo < cl:
                self.is_doji_std = True
            elif hi > cl and lo == cl:
                self.is_doji_grave = True
            elif hi == cl and lo < cl:
                self.is_doji_fly = True

        try:
            self.ibs = (cl - lo) / (hi - lo) if (hi - lo) != 0 else 0
        except ZeroDivisionError:
            self.ibs = 0


def new_cross_func_np():
    """Returns a stateful function that detects series crosses."""
    # Last non-zero relation: -1 below, 1 above, None initial/invalid.
    # Equality keeps this state, so a cross passing through equality
    # (below -> equal -> above) is not lost.
    last_side = None

    def cross(active, passive):
        nonlocal last_side
        if np.isnan(active) or np.isnan(passive) or passive == 0:
            last_side = None
            return None

        diff = active - passive
        if diff == 0:
            return None
        cur = 1 if diff > 0 else -1

        prev = last_side
        last_side = cur

        if prev is None or cur == prev:
            return None
        return "up" if cur > prev else "down"

    return cross


def new_cross_func():
    """
    Returns a stateful function that detects series crosses.
    """
    # State representation:
    # -1: active series is below passive series
    #  1: active series is above passive series
    # None: the state is invalid/initial
    # Equality keeps the last non-zero state, so a cross passing through
    # equality (below -> equal -> above) is not lost.
    last_state = None

    def cross(active, passive):
        nonlocal last_state
        #  Reset state for invalid inputs. The check `val != val` is a
        #    fast, standard way to detect if a value is NaN (Not a Number).
        if active is None or passive is None or (active != active) or (passive != passive) or passive == 0:
            last_state = None
            return None

        if active == passive:
            return None
        current_state = 1 if active > passive else -1

        prev_state = last_state
        last_state = current_state

        # A cross occurs only if the previous state is known and differs
        # from the current one.
        if prev_state is None or current_state == prev_state:
            return None

        # If current_state > prev_state, it must be 1 > -1, meaning a cross "up".
        # Otherwise, it must be -1 < 1, meaning a cross "down".
        return "up" if current_state > prev_state else "down"

    return cross


def new_wait_n_bars(n):
    """Wait for n unique bars before returning True."""
    assert n >= 1, "n must be at least 1"

    def _inner(bar=None, start=False):
        nonlocal n, start_flag, store, prev_bar

        if start:
            if bar is not None:
                raise AssertionError("Start should be called without bar argument")
            if start_flag:
                raise ValueError(
                    "! WARNING: Starting new count while previous count is still active."
                )
            start_flag = True
            store.clear()
            prev_bar = None
            return 0

        if bar is None:
            raise AssertionError("Must provide either bar argument or start=True")

        assert isinstance(bar, (dtm.date, dtm.datetime)), "bar must be a datetime object"

        if prev_bar is not None:
            assert bar > prev_bar, "New bar must be greater than previous bar"
        prev_bar = bar

        if start_flag and bar not in store:
            store[bar] = 1
            if len(store) >= n:
                store.clear()
                start_flag = False
                return True
            return False
        return None

    start_flag = False
    store = {}
    prev_bar = None
    return _inner


def new_multi_ticker_wait(n):
    """Create a multi-ticker wait function."""
    assert n >= 1, "n must be at least 1"

    def inner_waitfun(ticker, bar=None, start=False):
        nonlocal all_func

        if ticker not in all_func:
            all_func[ticker] = new_wait_n_bars(n)

        wait_res = all_func[ticker](bar=bar, start=start)
        return ticker, wait_res

    all_func = {}
    return inner_waitfun


def get_monthly_points(df, near_start_day=3, near_end_day=3):
    """Calculate key monthly points with configurable near_start/near_end days."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex")

    result = {"start": [], "near_start": [], "mid": [], "near_end": [], "end": []}

    grouped = df.groupby([df.index.year, df.index.month])

    for (_, _), group in grouped:
        dates = group.index.sort_values()
        count = len(dates)

        if count == 0:
            continue

        result["start"].append(dates[0])
        result["end"].append(dates[-1])
        result["mid"].append(dates[count // 2])

        if count > near_start_day:
            result["near_start"].append(dates[near_start_day])

        if count > near_end_day:
            result["near_end"].append(dates[-near_end_day])

    return result


def get_weekly_points(df, near_start_day=1, near_end_day=1):
    """
    Calculate key weekly points with configurable near_start/near_end days.

    Defaults are set to 1 (the 2nd day and 2nd-to-last day) to accommodate
    shorter weekly periods (5-7 days).
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex")

    result = {"start": [], "near_start": [], "mid": [], "near_end": [], "end": []}

    # Group by ISO Year and ISO Week to handle year boundaries correctly
    grouped = df.groupby([df.index.isocalendar().year, df.index.isocalendar().week])

    for (year, week), group in grouped:
        dates = group.index.sort_values()
        count = len(dates)

        if count == 0:
            continue

        # Standard points
        result["start"].append(dates[0])
        result["end"].append(dates[-1])
        result["mid"].append(dates[count // 2])

        # Configurable points
        # Note: dates[1] is the 2nd day; dates[-2] is the 2nd to last day
        if count > near_start_day:
            result["near_start"].append(dates[near_start_day])

        # We ensure the near_end doesn't overlap simply by checking count size
        # but logically it usually targets the day before the end.
        if count > near_end_day:
            result["near_end"].append(dates[-near_end_day])

    return result


def new_atr_func(period=14):
    period = int(period)
    tr_values = []
    prev_close = None
    atr = None

    def _atr(high, low, close):
        nonlocal tr_values, prev_close, atr
        if prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))

        prev_close = close

        if atr is None:
            tr_values.append(tr)
            if len(tr_values) < period:
                return None
            atr = sum(tr_values) / period
            return atr

        atr = (atr * (period - 1) + tr) / period
        return atr

    return _atr


def new_atr_stop_func(n=14, atr_multiplier=3):
    """Create an ATR-based stop function with persistent state."""
    assert atr_multiplier <= 20

    # Initialize state variables in the outer scope
    atr_function = new_atr_func(n)
    first_days = n
    max_stop_line = -(10**10)

    def atr_stop(high, low, close):
        nonlocal atr_function, first_days, max_stop_line
        atr_value = atr_function(high, low, close)
        if atr_value:
            stop_line = round(close - (atr_value * atr_multiplier), 3)
        else:
            stop_line = close
        max_stop_line = max(max_stop_line, stop_line)
        if first_days <= 0:
            if max_stop_line >= close:
                state = "below"
                max_stop_line = high
            else:
                state = "above"
        else:
            first_days -= 1
            state = "above"
        return state, max_stop_line

    return atr_stop


def create_multi_atr_func(atr_period=14, multiplier=3):
    """Create a function that manages ATR stops for multiple tickers."""
    all_functions = {}

    def compute_atr(
        ticker,
        high,
        low,
        close,
        atr_period=atr_period,
        multiplier=multiplier,
        reset=False,
    ):
        if reset:
            del all_functions[ticker]

        if ticker not in all_functions:
            all_functions[ticker] = new_atr_stop_func(atr_period, multiplier)

        stop_signal = all_functions[ticker](high, low, close)
        state, stop_line = stop_signal
        return state, stop_line

    return compute_atr



def create_sma_func(period):
    """
    Version using a counter to track data points instead of length checks.
    """
    data_window = deque(maxlen=period)
    current_sum = 0.0
    last_sma = None
    count = 0  # Track number of data points

    def calculate_sma(new_value):
        nonlocal current_sum, last_sma, count

        if new_value != new_value:  # NaN check
            return last_sma

        # Remove oldest value if window is full
        if count == period:
            oldest_value = data_window[0]
            current_sum -= oldest_value
        else:
            count += 1

        # Add new value
        data_window.append(new_value)
        current_sum += new_value

        if count == period:
            current_sma = current_sum / period
            last_sma = current_sma
            return current_sma

        return None

    return calculate_sma


def get_pre_dates_for_targets(df, target_dates, days_before=1):
    """Get dates that are days_before trading days before given target dates."""
    pre_dates = []
    idates = df.index.sort_values()
    for target_date in target_dates:
        if not isinstance(target_date, pd.Timestamp):
            target_date = pd.Timestamp(target_date)

        if df.index.tz is not None and target_date.tz is None:
            target_date = target_date.tz_localize(df.index.tz)
        elif df.index.tz is None and target_date.tz is not None:
            target_date = target_date.tz_localize(None)

        closest_idx = np.searchsorted(idates, target_date, side="left")
        target_idx = closest_idx - days_before

        if target_idx >= 0 and closest_idx > 0:
            pre_dates.append(idates[target_idx])

    return sorted(list(set(pre_dates)))


def datetime_to_str(dt, fmt="%Y-%m-%d %H:%M:%S"):
    """Convert datetime/date to string with smart formatting."""
    if isinstance(dt, np.datetime64):
        dt = pd.to_datetime(dt)

    if pd.isna(dt):
        return "NaT"

    if isinstance(dt, dtm.date) and not isinstance(dt, dtm.datetime):
        return dt.strftime("%Y-%m-%d")

    if isinstance(dt, dtm.datetime):
        if dt.hour == 0 and dt.minute == 0 and dt.second == 0:
            return dt.strftime("%Y-%m-%d")
        return dt.strftime(fmt)

    return repr(dt)


def get_orders(port):
    """Get orders from portfolio."""
    tradelist = port.get_tradelist()
    orders = pd.Series(name="signals")
    for ticker, values in port.positions.items():
        open_date, quantity, buy_price, last_date, last_price = values
        orders[open_date] = quantity
    for row in port.trades:
        orders[row.open_date] = row.quantity
        orders[row.close_date] = -row.quantity
    return orders.fillna(False)


def calculate_annual_growth_rate(portfolio):
    """
    Calculate the annualized growth rate percentage using compound annual growth rate (CAGR).
    Args:
        portfolio: An object with attributes:
                   - pos_history (dict[date, float]): historical positions by date
                   - starting_capital (float): initial investment
                   - max_date (date): end date of the period
                   current_value() -> float: method returning current portfolio value

    Returns:
        float: Annualized growth rate as a percentage (e.g., 5.0 for 5%).

    Raises:
        ValueError: If inputs are invalid or calculation fails due to logical issues.
    """
    if not hasattr(portfolio, "pos_history") or not portfolio.pos_history:
        raise ValueError("Portfolio must have non-empty pos_history")

    if not hasattr(portfolio, "starting_capital"):
        raise ValueError("Portfolio missing starting_capital")
    if not callable(getattr(portfolio, "current_value", None)):
        raise ValueError("Portfolio must have current_value() method")

    history_dates = portfolio.pos_history.keys()
    start_date = min(history_dates)
    # end_date = max(history_dates)
    end_date = portfolio.max_date

    if not isinstance(start_date, (dtm.date, dtm.datetime)) or not isinstance(
        end_date, (dtm.date, dtm.datetime)
    ):
        raise ValueError(
            "Dates in pos_history and max_date must be date or datetime objects"
        )

    if start_date >= end_date:
        raise ValueError("Start date must be before end date")

    # Calculate total time in years using days for accuracy
    delta_days = (end_date - start_date).days
    if delta_days <= 0:
        raise ValueError("Time period must be greater than zero days")

    total_years = delta_days / 365.25  # Accounts for leap years

    start_value = float(portfolio.starting_capital)
    end_value = float(portfolio.current_value())

    if start_value < 0:
        raise ValueError("Starting value cannot be negative")
    if start_value == 0:
        raise ValueError("Starting value cannot be zero (division by zero)")

    if end_value < 0:
        raise ValueError("Ending value cannot be negative")

    if end_value == start_value:
        return 0.0

    # CAGR formula
    growth_factor = end_value / start_value
    annual_growth_rate = (growth_factor ** (1 / total_years) - 1) * 100

    return annual_growth_rate


def summary(portfolio, show=False):
    """Generate portfolio summary statistics."""
    # ── Guard: no position history at all ───────────────────────────────
    if not portfolio.pos_history:
        msg = "No position history available — did you call process()?"
        if show:
            print(msg)
        raise ValueError(msg)

    # ── Show rejected orders (if any) ───────────────────────────────────
    rejected = getattr(portfolio, "rejections", [])
    if rejected:
        print(f"\n!  {len(rejected)} rejected order(s):")
        if len(rejected) <= 20:
            for r in rejected:
                print(f"   {r.date}  {r.action:>4}  {r.ticker:>6}  reason={r.reason}")
        else:
            for r in rejected[:10]:
                print(f"   {r.date}  {r.action:>4}  {r.ticker:>6}  reason={r.reason}")
            print(f"   ... ({len(rejected) - 15} more) ...")
            for r in rejected[-5:]:
                print(f"   {r.date}  {r.action:>4}  {r.ticker:>6}  reason={r.reason}")

        # Group by reason
        from collections import Counter

        reason_counts = Counter(r.reason for r in rejected)
        print("   By reason:", dict(reason_counts))
        print()

    # ── Guard: zero trades ──────────────────────────────────────────────
    if not portfolio.trades:
        print("No trades executed (no closed positions).")
        # Portfolio stores a dict of tickers; CFDAccount holds a single
        # position list -- support both instead of crashing with AttributeError.
        open_positions = getattr(portfolio, "positions", None)
        if open_positions:
            print(f"Currently holding: {list(open_positions.keys())}")
        elif getattr(portfolio, "position", None):
            print(f"Currently holding: {portfolio.position[0]}")
        if show:
            end_equity = portfolio.current_value()
            net_profit_prc = pct_diff(portfolio.starting_capital, end_equity)
            print(f"Starting Capital:  {portfolio.starting_capital:,.2f}")
            print(f"Current Value:    {end_equity:,.2f}")
            print(f"Unrealized P&L:   {net_profit_prc:+.2f}%")
        return []

    # ── Normal summary path (unchanged from here down) ──────────────────
    start_date = min(portfolio.pos_history.keys())
    end_date = portfolio.max_date

    difference = relativedelta(end_date, start_date)
    # months = difference.months + (difference.years * 12)
    # years = max(difference.years + (months / 12.0), 1 / 12.0)

    end_equity = portfolio.current_value()

    net_profit = end_equity - portfolio.starting_capital
    net_profit_prc = pct_diff(portfolio.starting_capital, end_equity)
    all_trades = portfolio.get_tradelist()
    trades_num = len(all_trades)

    if trades_num == 0:
        if show:
            print("No trades executed")
        return None

    profitable = all_trades[all_trades["net_profit"] > 0]
    prc_profitable = len(profitable) / float(trades_num) * 100

    dates, capital_line = portfolio.equity_line()

    drawdown = get_drawdown(np.array(capital_line))
    drawdown_val = drawdown["max_dd"]
    drawdown_start = dates[drawdown["start"]]

    summ_list = [
        [
            "Date range:",
            f" {datetime_to_str(start_date)} : {datetime_to_str(end_date)}",
        ],
        # [
        # "Start date:",
        # f" {datetime_to_str(start_date)}",
        # ],
        # [
        # "End date:",
        # f" {datetime_to_str(end_date)}",
        # ],
        ["Total Return (%):", f"{net_profit_prc:+.2f}%"],
        ["Ann. Ret. (%):", f"{calculate_annual_growth_rate(portfolio):.2f}%"],
        ["Max Drawdown:", f"{drawdown_val:.1f}%"],
        ["Winning Ratio (%):", f"{prc_profitable:.2f}%"],
        ["Max. Drawdown Start:", f"{datetime_to_str(drawdown_start)}"],
        ["Net Profit:", f"{net_profit:,.2f}"],
        ["Total fees Paid:", f"{portfolio.total_fees_paid:,.2f}"],
        ["Starting Capital:", f"{portfolio.starting_capital:,.2f}"],
        ["Ending Capital:", f"{end_equity:,.2f}"],
        ["Number of Trades:", f"{trades_num:,}"],
        ["Fees Rate (%):", f"{portfolio.fees * 100:.2f}%"],
    ]

    if hasattr(portfolio, "leverage"):
        summ_list.append(["Leverage:", f"{portfolio.leverage}"])
    if hasattr(portfolio, "single"):
        summ_list.append(["Single Mode Enabled:", f"{portfolio.single}"])

    try:
        summ_list.extend(
            [
                ["Rejected Orders:", f"{len(portfolio.rejections):,}"],
            ]
        )
    except AttributeError:
        pass

    if show:
        pprint(summ_list)

    return summ_list


def remove_outliers(series: pd.Series, threshold: float = 2.0):
    """Remove outliers using Median Absolute Deviation."""
    deviations = np.abs(series - np.median(series))
    med_dev = np.median(deviations)
    if med_dev == 0:
        return series
    scaled = deviations / med_dev
    return series[scaled < threshold]


def calculate_avg_duration(open_dates: pd.Series, close_dates: pd.Series):
    """Calculate and format the average trade duration."""
    durations = (close_dates - open_dates).dt.total_seconds()
    avg_seconds = durations.mean()

    if pd.isna(avg_seconds):
        return "N/A"

    minutes, seconds = divmod(avg_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)

    parts = []
    if days >= 1:
        parts.append(f"{int(days)}d")
    if hours >= 1:
        parts.append(f"{int(hours)}h")
    if minutes >= 1:
        parts.append(f"{int(minutes)}m")
    if seconds >= 1 and days < 1:
        parts.append(f"{int(seconds)}s")

    return " ".join(parts) if parts else "<1s"


def find_longest_streaks_vectorized(df: pd.DataFrame, col: str):
    """Find longest consecutive profit/loss streaks without manual loops."""
    sign = np.sign(df[col])  # 1 for profit, -1 for loss, 0 for breakeven
    sign_groups = (sign != sign.shift()).cumsum()

    streaks = df.groupby(sign_groups).agg(
        sign_val=(col, lambda x: np.sign(x.iloc[0])), length=(col, "size")
    )

    longest_profit = streaks.loc[streaks["sign_val"] > 0, "length"].max()
    longest_loss = streaks.loc[streaks["sign_val"] < 0, "length"].max()

    return [
        f"Longest profit streak: {
            int(longest_profit) if pd.notna(longest_profit) else 0
        }",
        f"Longest loss streak: {int(longest_loss) if pd.notna(longest_loss) else 0}",
    ]


def analyze_trades(trades: pd.DataFrame, show: bool = True):
    """Analyze trading statistics from a trades DataFrame."""
    if trades.empty:
        return pd.DataFrame([["No trades to analyze"]], columns=["Trading Statistics"])
    df = trades.copy()
    df["open_date"] = pd.to_datetime(df["open_date"])
    df["close_date"] = pd.to_datetime(df["close_date"])
    # get_tradelist() returns a DISPLAY order (open positions first, newest ->
    # oldest). The streak stats below walk the rows in order (find_longest_
    # streaks_vectorized groups consecutive signs), so restore the chronological
    # close_date order the old ascending tradelist used to provide. Stable sort
    # keeps the tie order (same close date) of the incoming frame.
    df = df.sort_values("close_date", kind="mergesort")
    df["date"] = df["open_date"].dt.normalize()
    df.set_index("date", inplace=True)

    # Basic stats
    profits = df.loc[df["net_profit"] > 0, "net_profit"]
    losses = df.loc[df["net_profit"] < 0, "net_profit"]

    # Calculate profit factor
    gross_profit = profits.sum() if not profits.empty else 0
    gross_loss = abs(losses.sum()) if not losses.empty else 0
    profit_factor = (
        gross_profit / gross_loss
        if gross_loss > 0
        else float("inf")
        if gross_profit > 0
        else 0
    )

    # Daily stats
    daily = df.groupby(df.index).agg(
        count=("net_profit", "size"), profit=("net_profit", "sum")
    )
    all_days = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    trading_days = daily.index.nunique()
    total_days = len(all_days)

    results = [
        f"Total days: {total_days}<br/>Trading days: {trading_days} ({
            trading_days / total_days * 100:.0f}%)",
    ]

    results.extend(
        [
            f"Avg profit: {profits.mean():.1f}<br/> Avg loss: {losses.mean():.1f}",
            f"Avg trade duration: {
                calculate_avg_duration(df['open_date'], df['close_date'])
            }",
        ]
    )

    # Streaks
    results.extend(find_longest_streaks_vectorized(df, "net_profit"))

    # Weekly stats
    full_daily = daily.reindex(all_days, fill_value=0)
    full_daily["week"] = full_daily.index.map(
        lambda x: f"{x.isocalendar()[0]}_{x.isocalendar()[1]}"
    )
    weekly_counts = full_daily.groupby("week")["count"].sum()
    weekly_clean = remove_outliers(weekly_counts)
    results.extend(
        [
            f"Max trades/day: {daily['count'].max():.0f}",
            f"Max trades/week: {weekly_counts.max():.0f}",
            f"Avg trades/week: {weekly_clean.mean():.1f}",
        ]
    )

    # Yearly stats
    full_daily["year"] = full_daily.index.year
    yearly_trades = full_daily.groupby("year")["count"].sum()
    yearly_profit = full_daily.groupby("year")["profit"].sum()
    results.extend(
        [
            f"Avg trades/year: {yearly_trades.mean():.1f}",
            f"Avg profit/year: {yearly_profit.mean():.1f}",
            f"Profit Factor: {profit_factor:.2f}",
        ]
    )

    # Group stats by position type
    if "position_type" in df.columns:
        total = len(df)
        long_count = (df["position_type"] == "long").sum()
        short_count = (df["position_type"] == "short").sum()
        long_pct = (long_count / total) * 100 if total else 0
        short_pct = (short_count / total) * 100 if total else 0
        results.append(f"Long trades: {long_count} ({long_pct:.1f}%)")
        results.append(f"Short trades: {short_count} ({short_pct:.1f}%)")

        grouped = df.groupby("position_type")
        for pos_type, group in grouped:
            # Calculate profit factor for each position type
            pos_profits = group.loc[group["net_profit"] > 0, "net_profit"]
            pos_losses = group.loc[group["net_profit"] < 0, "net_profit"]
            pos_gross_profit = pos_profits.sum() if not pos_profits.empty else 0
            pos_gross_loss = abs(pos_losses.sum()) if not pos_losses.empty else 0
            pos_profit_factor = (
                pos_gross_profit / pos_gross_loss
                if pos_gross_loss > 0
                else float("inf")
                if pos_gross_profit > 0
                else 0
            )

            avg_win = pos_profits.mean()
            avg_loss = pos_losses.mean()
            results.append(
                f"{pos_type.capitalize()}: PF: {pos_profit_factor:.2f},<br/> Avg win: {
                    avg_win:.2f}, Avg loss: {avg_loss:.2f}"
            )

    if show:
        pprint(results)
    return pd.DataFrame(results, columns=["Trading Statistics"])


def _period_capital_stats(cleaned_equity_data, starting_capital, freq_setting, date_fmt):
    """Build [label, return %, net_return] rows from the equity `capital` curve.

    Each period is measured from the PREVIOUS period's closing capital
    (starting_capital for the first period), so the change between the last
    sample of one period and the first sample of the next is not lost and the
    rows sum up to capital_end - starting_capital. Unrealized profit of open
    positions is included through the mark-to-market capital.
    """
    period_end = cleaned_equity_data.capital.resample(freq_setting).last()
    if period_end.empty:
        return []

    prev_capital = period_end.shift(1)
    prev_capital.iloc[0] = starting_capital

    period_net_returns = (period_end - prev_capital).round(2)
    period_returns = ((period_end / prev_capital - 1) * 100).round(2)

    rows = []
    for date_index, capital_return, net_return in zip(
        period_end.index, period_returns.values, period_net_returns.values
    ):
        # The trailing " " in labels is retained from the original code.
        rows.append([date_index.strftime(date_fmt) + " ", capital_return, net_return])
    return rows


def get_year_stats_p(portfolio):
    """Generate yearly statistics (always yearly periods, even under 1 year)."""
    equity_data = portfolio.get_equity()
    equity_data.index = pd.to_datetime(equity_data.index)
    cleaned_equity_data = equity_data.drop(["date_obj"], axis=1, errors="ignore")

    combined_yearly_stats = _period_capital_stats(
        cleaned_equity_data, portfolio.starting_capital, "YE", "%Y"
    )
    return pd.DataFrame(combined_yearly_stats, columns=["year", "return", "net_return"])


def get_year_stats(portfolio):
    """
    Generate statistics. Returns Monthly stats if period < 1 year,
    otherwise returns Yearly stats.
    """
    # 1. Get Equity Data
    equity_data = portfolio.get_equity()
    # Ensure index is datetime (crucial for time calculations)
    equity_data.index = pd.to_datetime(equity_data.index)

    cleaned_equity_data = equity_data.drop(["date_obj"], axis=1, errors="ignore")

    # 2. Determine Duration and Frequency
    start_date = cleaned_equity_data.index.min()
    end_date = cleaned_equity_data.index.max()
    duration_days = (end_date - start_date).days

    if duration_days < 365:
        freq_setting = "ME"  # Month End
        date_fmt = "%Y-%m"  # Format: 2023-01
        col_name = "month"
    else:
        freq_setting = "YE"  # Year End
        date_fmt = "%Y"  # Format: 2023
        col_name = "year"

    # 3. Period returns (dynamic frequency), measured from the previous
    # period's closing capital -- see _period_capital_stats.
    combined_stats = _period_capital_stats(
        cleaned_equity_data, portfolio.starting_capital, freq_setting, date_fmt
    )

    # 4. Return Result
    return pd.DataFrame(combined_stats, columns=[col_name, "return", "net_return"])


def format_spans(value_str):
    value_str = str(value_str)
    """Apply color formatting to positive/negative values."""
    if value_str.startswith("+"):
        return f'<span class="positive">{value_str}</span>'
    if value_str.startswith("-"):
        return f'<span class="negative">{value_str}</span>'
    return value_str


def render_year_table(portfolio, last_n=20):
    """
    Render the year/month performance table as HTML, with periods (years or
    months, as returned by get_year_stats) laid out as columns and the
    metrics (return, net_return) as rows. Only the most recent `last_n`
    periods are shown.
    """
    year_df = get_year_stats(portfolio).tail(last_n).copy()

    year_df["return"] = year_df["return"].map(format_spans)
    year_df["net_return"] = year_df["net_return"].astype(int).map(format_spans)

    period_col = year_df.columns[
        0
    ]  # "year" or "month", set dynamically by get_year_stats
    pivoted = year_df.set_index(period_col).T
    h4 = "<h4>Returns</h4>"
    return h4 + pivoted.to_html(classes=["pure-table-right"], escape=False, border=0)


# ── Top cards (Metric / Trading statistics) ─────────────────────────────
# The report's top row is styled after report_mockup.html: labels lose the
# trailing ':' and the ' (%)' unit hint and their mid-label capitals are
# lowered, 'Max DD start' keeps only the date, 'Avg trade duration' drops
# the minutes, and the Date range row moves into the chart-card header.
_MID_LABEL_CAPITAL = re.compile(r"(?!^)\b([A-Z])(?=[a-z])")
_PCT_UNIT = re.compile(r"\s*\(%\)")
_DURATION_MINUTES = re.compile(r"\s*\d+m\b.*$")
_CLOCK_SUFFIX = re.compile(r" \d\d:\d\d(:\d\d)?")
_STATS_BREAK = re.compile(r"<br\s*/?>")
# A comma followed by another 'label:' starts a new pair on the same line
# ('Avg win: 5180.40, Avg loss: -8627.72' -> two rows). Thousands separators
# ('1,234.56') have no colon after the comma and stay untouched.
_STATS_PAIR = re.compile(r",\s*(?=[A-Za-z][A-Za-z /]*:)")
PERIOD_SEP = " \u2013 "   # en dash, matches the mockup's ' – '


def _card_label(text):
    """Top-card label: no trailing ':', no ' (%)', mid-label words lowered
    ('Total Return (%)' -> 'Total return', 'Max. Drawdown Start:' ->
    'Max. Drawdown start')."""
    label = _PCT_UNIT.sub("", str(text).strip().rstrip(":"))
    return _MID_LABEL_CAPITAL.sub(lambda m: m.group(1).lower(), label)


def _card_row(label, value):
    """One top-card row with the mockup's precision tweaks:
    - the drawdown-start row becomes 'Max DD start' and shows the DATE only
      ('2021-12-09', no HH:MM:SS);
    - 'Avg trade duration' loses the minutes part when days/hours lead
      ('46d 11h 45m' -> '46d 11h'); sub-hour durations keep their minutes.
    """
    label = _card_label(label)
    value = str(value)
    if re.search(r"drawdown start", label, re.IGNORECASE):
        return "Max DD start", _CLOCK_SUFFIX.sub("", value, count=1)
    if re.search(r"trade duration", label, re.IGNORECASE):
        shortened = _DURATION_MINUTES.sub("", value)
        return label, shortened or value
    return label, value


def _metric_rows(base_stats):
    """basic_report pairs -> (metric rows, period).

    Values keep the report formatting (format_spans colours and the
    zero-fee marker); the Date range row is lifted into the chart-card
    header as 'YYYY-MM-DD – YYYY-MM-DD' and dropped from the table.
    """
    rows = []
    period = ""
    for metric, val in base_stats:
        val = format_spans(str(val))
        if "fees" in metric.lower():
            if pd.to_numeric(val.replace("%", "").replace(",", "")) == 0:
                val = '<span class="negative">0.0</span> '
        if str(metric).strip().lower().startswith("date range"):
            dates = re.findall(r"\d{4}-\d\d-\d\d", str(val))
            period = PERIOD_SEP.join(dates)
            continue
        rows.append(_card_row(metric, val))
    return rows, period


def _stats_rows(stats_df):
    """stats_trades() frame -> (label, value) rows.

    analyze_trades packs entries like 'Total days: 393<br/>Trading days:
    45 (11%)' into one cell and puts several pairs on one line for the
    position-type stats ('Avg win: 5180.40, Avg loss: -8627.72'); the card
    gives every 'label: value' pair its own row, exactly like the mockup did
    in the browser. A nested label ('Long: PF: 1.20') folds into
    'Long PF' so the value column stays a plain number and the rows stay
    narrow enough for the fixed-width card.
    """
    rows = []
    for cell in stats_df.iloc[:, 0].astype(str):
        for chunk in _STATS_BREAK.split(cell):
            for piece in _STATS_PAIR.split(chunk):
                piece = piece.strip().rstrip(",").strip()
                name, sep, value = piece.partition(":")
                if sep and name.strip():
                    name = name.strip()
                    value = value.strip()
                    if ":" in value:
                        inner_name, _, inner_value = value.partition(":")
                        name = f"{name} {inner_name.strip()}".strip()
                        value = inner_value.strip()
                    rows.append(_card_row(name, value))
    return rows


def _card_table_html(rows):
    """A top-card table (label th + value td per row).

    The wrapper lets the Trading statistics card scroll inside a height
    capped to the Metric card (see .stats-scroll-card in antreport_templ.htm)
    without changing the table markup itself.
    """
    body = "".join(
        f'<tr><th scope="row">{label}</th><td>{value}</td></tr>'
        for label, value in rows
    )
    return (
        f'<div class="stats-table-wrap"><table><tbody>{body}</tbody></table></div>'
    )


def html_report(portfolio, outfile="portfolio-report.html", title="Account report",
                strategy_descr=None):
    import json
    import os
    import sys

    """Generate HTML report of portfolio performance and trades."""
    if strategy_descr is not None and not isinstance(strategy_descr, str):
        raise TypeError("strategy_descr must be a string or None")

    description_html = ""
    if strategy_descr:
        description_html = (
            '\n<details class="strategy-details">\n'
            '    <summary>Strategy description</summary>\n'
            f'    <pre class="strategy-description">{escape(strategy_descr)}</pre>\n'
            '</details>'
        )

    try:
        import df2tables as df2t
    except ModuleNotFoundError:
        print("\nError: df2tables module not found")
        print('Install with: "pip install df2tables" to generate full HTML report')
        print("Showing basic report only:")
        portfolio.basic_report()
        return

    def to_js_timestamps(dt_index):
        """Convert DatetimeIndex to JavaScript timestamps (milliseconds since Unix epoch)."""
        return dt_index.astype("datetime64[ms]").astype("int64").tolist()

    def open_file(filename):
        import subprocess

        if sys.platform.startswith("win"):
            os.startfile(filename)
        else:
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.call([opener, filename])

    # Generate basic metrics
    base_stats = portfolio.basic_report(show=False)
    if not base_stats:
        base_stats = []

    # Top cards (report_mockup.html): cleaned labels, the Date range lifted
    # into the chart-card header and the Trading Statistics column split
    # into one label/value row per chunk.
    metric_rows, period = _metric_rows(base_stats)
    stats_rows = _stats_rows(portfolio.stats_trades())
    # Prepare trades data
    trades_df = portfolio.get_tradelist()
    trades_df["open_date"] = trades_df["open_date"].map(datetime_to_str)
    trades_df["close_date"] = trades_df["close_date"].map(datetime_to_str)
    # Open trades: trade_result(opened=True) marks the row with log_msg
    # '*opened' and its close_date is only the LAST VALUATION date, not a real
    # exit. Two report markers ride in the cells: span.antback-open-date
    # around the close date (the stylesheet greys that cell out - disabled
    # look) and span.antback-open-badge around the '*opened' label (teal tag
    # background). The row-scoped CSS (teal ticker cell) keys off the date
    # marker with :has() because df2tables has no row-class hook. HTML in a
    # cell is rendered as markup by DataTables (same mechanism the
    # format_negatives spans rely on); copy/export strips the tags.
    open_mask = trades_df["log_msg"] == "*opened"
    trades_df.loc[open_mask, "close_date"] = trades_df.loc[
        open_mask, "close_date"
    ].map(lambda value: f'<span class="antback-open-date">{value}</span>')
    trades_df.loc[open_mask, "log_msg"] = (
        '<span class="antback-open-badge">*opened</span>'
    )

    # Prepare chart data
    equity_data = portfolio.get_equity().capital
    chart_x = to_js_timestamps(equity_data.index)
    chart_y = equity_data.round(3).values.tolist()

    custom_config_opts = {
        "paging": True,
        "pageLength": 10,
        "fixedColumns": {"start": 1},
        "scrollX": True,
    }
    # Generate trades table (single call). df2tables injects its own
    # current-version DataTables assets via add_scripts=True -- the
    # template carries no DataTables bundle of its own.
    if trades_df.empty:
        trades_table = "<p>No trades executed</p>"
    else:
        trades_table = df2t.render_inline(
            trades_df,
            format_negatives=["net_profit", "profit_pct", "gross_profit"],
            js_opts=custom_config_opts,
            render_opts={"table_theme": "narrow"},
            add_scripts=True,
        )

    # Template data
    data = {
        "basic_report": _card_table_html(metric_rows),
        "trades": trades_table,
        "trades_stats": _card_table_html(stats_rows),
        "period": period,
        "real_dates": json.dumps(chart_x),
        "real_values": json.dumps(chart_y),
        "report_title": title,
        "strategy_description": description_html,
        "generate_jsdata": "// generate_jsdata function",
    }

    data["years_tbl"] = render_year_table(portfolio)

    template_file = "antreport_templ.htm"
    try:
        # Python 3.9+
        from importlib import resources

        template_path = str(resources.files("antback").joinpath(template_file))
    except (ImportError, AttributeError):
        # Fallback for older versions
        template_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), template_file
        )

    write_from_template(template_path, outfile, data)
    open_file(outfile)



def excel_report(portfolio, outfile="portfolio-report.xlsx", title="Portfolio report"):
    """Generate Excel report of portfolio."""

    try:
        import xlreport as xl
    except ModuleNotFoundError:
        print("\nError: xlreport module not found")
        print('Install with: "pip install xlreport" to generate Excel report')
        print("Showing basic report only:")
        portfolio.basic_report()
        return
    excel_file = xl.Exfile(outfile)
    excel_file.write(
        portfolio.basic_report(show=False), title=title, worksheet_name="Basic"
    )
    excel_file.write(
        get_year_stats(portfolio).reset_index(drop=True),
        title="Yearly Performance",
        worksheet_name="Years",
    )

    trades_df = portfolio.get_tradelist()
    trades_df["open_date"] = trades_df["open_date"].map(datetime_to_str)
    trades_df["close_date"] = trades_df["close_date"].map(datetime_to_str)
    excel_file.write(trades_df, title="Trade List", worksheet_name="Trades")

    excel_file.write(
        portfolio.get_equity(), title="Equity Curve", worksheet_name="Equity"
    )

    excel_file.write(
        portfolio.stats_trades(), title="Trade Statistics", worksheet_name="Stats"
    )

    excel_file.add_links()
    excel_file.save(start=True)


def test_drawdown_zero_value():
    prices = np.array([100, 120, 60, 0])
    result = get_drawdown(prices)
    print(result)
    assert result["max_dd"] == -100
    assert result["index"] == 3


if __name__ == "__main__":
    print(datetime_to_str("None"))
    test_drawdown_zero_value()
