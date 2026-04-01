"""
ORB + Daily MA 전략 백테스트 헬퍼
=================================
일봉 50MA 방향 필터 + 5분 ORB + 1분봉 눌림 진입 전략의 백테스트 로직.

사용법:
    python backtest_orb_ma.py --symbol SPY --start 2024-01-01 --end 2024-12-31

데이터 소스: yfinance 또는 CSV 파일
"""

import argparse
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time
from enum import Enum
from typing import Optional

import pandas as pd

try:
    import yfinance as yf
    HAS_YFINANCE = True
except ImportError:
    HAS_YFINANCE = False


class Bias(Enum):
    LONG = 1
    SHORT = -1
    NEUTRAL = 0


class PullbackMethod(Enum):
    ORB_RETEST = "orb_retest"
    EMA_RETEST = "ema_retest"
    CANDLE_PATTERN = "candle_pattern"


@dataclass
class StrategyConfig:
    ma_length: int = 50
    ma_source: str = "close"  # "close" or "open"
    dead_zone_pct: float = 0.5
    orb_start: dt_time = field(default_factory=lambda: dt_time(9, 30))
    orb_duration_min: int = 5
    market_close: dt_time = field(default_factory=lambda: dt_time(16, 0))
    pullback_method: PullbackMethod = PullbackMethod.ORB_RETEST
    pullback_ema_len: int = 9
    use_atr_filter: bool = True
    atr_length: int = 14
    atr_mult_low: float = 0.3
    atr_mult_high: float = 2.0


@dataclass
class Trade:
    entry_time: datetime
    direction: Bias
    entry_price: float
    stop_loss: float
    tp1: float
    tp2: float
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    pnl: Optional[float] = None
    exit_reason: str = ""


def compute_daily_bias(daily_df: pd.DataFrame, config: StrategyConfig) -> pd.Series:
    """일봉 데이터에서 MA 기반 방향(bias) 계산."""
    src = daily_df["Close"] if config.ma_source == "close" else daily_df["Open"]
    ma = src.rolling(window=config.ma_length).mean()
    dead_zone = ma * config.dead_zone_pct / 100

    bias = pd.Series(Bias.NEUTRAL, index=daily_df.index)
    bias[daily_df["Close"] > ma + dead_zone] = Bias.LONG
    bias[daily_df["Close"] < ma - dead_zone] = Bias.SHORT

    # 전일 기준으로 시프트 (당일 장중에는 전일 종가 기준으로 판단)
    return bias.shift(1), ma


def find_orb_levels(intraday_df: pd.DataFrame, config: StrategyConfig) -> dict:
    """5분봉 또는 1분봉 데이터에서 각 거래일의 ORB 고가/저가 계산.

    Returns:
        dict: {date: {"high": float, "low": float, "range": float}}
    """
    orb_end_min = config.orb_start.hour * 60 + config.orb_start.minute + config.orb_duration_min
    orb_end = dt_time(orb_end_min // 60, orb_end_min % 60)

    orb_levels = {}
    for date, group in intraday_df.groupby(intraday_df.index.date):
        orb_bars = group.between_time(config.orb_start, orb_end, inclusive="left")
        if orb_bars.empty:
            continue
        h = orb_bars["High"].max()
        l = orb_bars["Low"].min()
        orb_levels[date] = {"high": h, "low": l, "range": h - l}

    return orb_levels


def run_backtest(
    daily_df: pd.DataFrame,
    minute_df: pd.DataFrame,
    config: StrategyConfig,
) -> list[Trade]:
    """1분봉 데이터를 순회하며 전략 신호 생성 및 트레이드 기록.

    Args:
        daily_df: 일봉 데이터 (OHLCV, DatetimeIndex)
        minute_df: 1분봉 데이터 (OHLCV, DatetimeIndex, NY timezone)
        config: 전략 설정

    Returns:
        list[Trade]: 체결된 트레이드 목록
    """
    # 일봉 방향 계산
    bias_series, ma_series = compute_daily_bias(daily_df, config)
    bias_by_date = {d.date() if hasattr(d, "date") else d: b for d, b in bias_series.items()}

    # ORB 레벨 계산
    orb_levels = find_orb_levels(minute_df, config)

    # ATR (5분봉 기반, 일봉 대체 가능)
    daily_atr = daily_df["Close"].diff().abs().rolling(config.atr_length).mean()
    atr_by_date = {d.date() if hasattr(d, "date") else d: v for d, v in daily_atr.items()}

    # EMA for pullback
    if config.pullback_method == PullbackMethod.EMA_RETEST:
        minute_df = minute_df.copy()
        minute_df["EMA"] = minute_df["Close"].ewm(span=config.pullback_ema_len).mean()

    trades: list[Trade] = []
    current_trade: Optional[Trade] = None

    prev_date = None
    broke_above = False
    broke_below = False

    for idx, row in minute_df.iterrows():
        current_date = idx.date()
        current_time = idx.time()

        # 새 거래일
        if current_date != prev_date:
            broke_above = False
            broke_below = False
            prev_date = current_date

            # 기존 포지션 장 마감 청산
            if current_trade is not None and current_trade.exit_time is None:
                current_trade.exit_time = idx
                current_trade.exit_price = row["Close"]
                direction_mult = 1 if current_trade.direction == Bias.LONG else -1
                current_trade.pnl = (current_trade.exit_price - current_trade.entry_price) * direction_mult
                current_trade.exit_reason = "market_close"
                current_trade = None

        # ORB 레벨 확인
        orb = orb_levels.get(current_date)
        if orb is None:
            continue

        # 장 시간 확인
        if current_time < config.orb_start or current_time >= config.market_close:
            continue

        # ORB 확정 전이면 스킵
        orb_end_min = config.orb_start.hour * 60 + config.orb_start.minute + config.orb_duration_min
        if current_time < dt_time(orb_end_min // 60, orb_end_min % 60):
            continue

        # ATR 필터
        if config.use_atr_filter:
            atr_val = atr_by_date.get(current_date, None)
            if atr_val and (orb["range"] < atr_val * config.atr_mult_low or
                            orb["range"] > atr_val * config.atr_mult_high):
                continue

        # 일봉 방향
        bias = bias_by_date.get(current_date, Bias.NEUTRAL)

        # 기존 포지션 관리 (손절/익절)
        if current_trade is not None and current_trade.exit_time is None:
            direction_mult = 1 if current_trade.direction == Bias.LONG else -1

            if current_trade.direction == Bias.LONG:
                if row["Low"] <= current_trade.stop_loss:
                    current_trade.exit_time = idx
                    current_trade.exit_price = current_trade.stop_loss
                    current_trade.pnl = (current_trade.exit_price - current_trade.entry_price)
                    current_trade.exit_reason = "stop_loss"
                    current_trade = None
                elif row["High"] >= current_trade.tp1:
                    current_trade.exit_time = idx
                    current_trade.exit_price = current_trade.tp1
                    current_trade.pnl = (current_trade.exit_price - current_trade.entry_price)
                    current_trade.exit_reason = "tp1"
                    current_trade = None
            else:
                if row["High"] >= current_trade.stop_loss:
                    current_trade.exit_time = idx
                    current_trade.exit_price = current_trade.stop_loss
                    current_trade.pnl = (current_trade.entry_price - current_trade.exit_price)
                    current_trade.exit_reason = "stop_loss"
                    current_trade = None
                elif row["Low"] <= current_trade.tp1:
                    current_trade.exit_time = idx
                    current_trade.exit_price = current_trade.tp1
                    current_trade.pnl = (current_trade.entry_price - current_trade.exit_price)
                    current_trade.exit_reason = "tp1"
                    current_trade = None

        # 신규 진입 (포지션 없을 때만)
        if current_trade is not None:
            continue

        # 돌파 추적
        if row["Close"] > orb["high"]:
            broke_above = True
        if row["Close"] < orb["low"]:
            broke_below = True

        # 눌림 감지
        long_pullback = False
        short_pullback = False

        if config.pullback_method == PullbackMethod.ORB_RETEST:
            long_pullback = (broke_above and row["Low"] <= orb["high"] * 1.001
                             and row["Close"] > orb["high"] and row["Close"] > row["Open"])
            short_pullback = (broke_below and row["High"] >= orb["low"] * 0.999
                              and row["Close"] < orb["low"] and row["Close"] < row["Open"])

        elif config.pullback_method == PullbackMethod.EMA_RETEST:
            ema_val = minute_df.loc[idx, "EMA"] if "EMA" in minute_df.columns else None
            if ema_val:
                long_pullback = (broke_above and row["Low"] <= ema_val
                                 and row["Close"] > ema_val and row["Close"] > orb["high"])
                short_pullback = (broke_below and row["High"] >= ema_val
                                  and row["Close"] < ema_val and row["Close"] < orb["low"])

        # 매수 진입
        if long_pullback and bias == Bias.LONG:
            trade = Trade(
                entry_time=idx,
                direction=Bias.LONG,
                entry_price=row["Close"],
                stop_loss=orb["low"],
                tp1=orb["high"] + orb["range"],
                tp2=orb["high"] + orb["range"] * 2,
            )
            trades.append(trade)
            current_trade = trade

        # 매도(숏) 진입
        elif short_pullback and bias == Bias.SHORT:
            trade = Trade(
                entry_time=idx,
                direction=Bias.SHORT,
                entry_price=row["Close"],
                stop_loss=orb["high"],
                tp1=orb["low"] - orb["range"],
                tp2=orb["low"] - orb["range"] * 2,
            )
            trades.append(trade)
            current_trade = trade

    # 마지막 포지션 처리
    if current_trade is not None and current_trade.exit_time is None:
        last_row = minute_df.iloc[-1]
        current_trade.exit_time = minute_df.index[-1]
        current_trade.exit_price = last_row["Close"]
        direction_mult = 1 if current_trade.direction == Bias.LONG else -1
        current_trade.pnl = (current_trade.exit_price - current_trade.entry_price) * direction_mult
        current_trade.exit_reason = "end_of_data"

    return trades


def generate_report(trades: list[Trade]) -> str:
    """트레이드 결과 요약 리포트 생성."""
    if not trades:
        return "거래 없음."

    total = len(trades)
    winners = [t for t in trades if t.pnl and t.pnl > 0]
    losers = [t for t in trades if t.pnl and t.pnl < 0]

    win_rate = len(winners) / total * 100 if total > 0 else 0
    total_pnl = sum(t.pnl for t in trades if t.pnl)
    avg_win = sum(t.pnl for t in winners) / len(winners) if winners else 0
    avg_loss = sum(t.pnl for t in losers) / len(losers) if losers else 0
    profit_factor = abs(sum(t.pnl for t in winners) / sum(t.pnl for t in losers)) if losers else float("inf")

    longs = [t for t in trades if t.direction == Bias.LONG]
    shorts = [t for t in trades if t.direction == Bias.SHORT]

    report = f"""
========================================
  ORB + Daily MA 전략 백테스트 결과
========================================

총 거래 수:        {total}
  - 매수(Long):    {len(longs)}
  - 매도(Short):   {len(shorts)}

승률:              {win_rate:.1f}%
  - 승리:          {len(winners)}
  - 패배:          {len(losers)}

총 손익:           {total_pnl:+.2f}
평균 수익 (승):    {avg_win:+.2f}
평균 손실 (패):    {avg_loss:+.2f}
Profit Factor:     {profit_factor:.2f}

종료 사유:
  - 손절(SL):      {sum(1 for t in trades if t.exit_reason == 'stop_loss')}
  - 익절(TP1):     {sum(1 for t in trades if t.exit_reason == 'tp1')}
  - 장마감:        {sum(1 for t in trades if t.exit_reason == 'market_close')}
  - 데이터 종료:   {sum(1 for t in trades if t.exit_reason == 'end_of_data')}
========================================
"""
    return report


def main():
    parser = argparse.ArgumentParser(description="ORB + Daily MA 전략 백테스트")
    parser.add_argument("--symbol", type=str, default="SPY", help="티커 심볼")
    parser.add_argument("--start", type=str, default="2024-01-01", help="시작일 (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default="2024-12-31", help="종료일 (YYYY-MM-DD)")
    parser.add_argument("--ma-length", type=int, default=50, help="MA 기간")
    parser.add_argument("--pullback", type=str, default="orb_retest",
                        choices=["orb_retest", "ema_retest", "candle_pattern"])
    parser.add_argument("--csv-daily", type=str, help="일봉 CSV 파일 경로 (yfinance 대신)")
    parser.add_argument("--csv-minute", type=str, help="1분봉 CSV 파일 경로 (yfinance 대신)")
    args = parser.parse_args()

    config = StrategyConfig(
        ma_length=args.ma_length,
        pullback_method=PullbackMethod(args.pullback),
    )

    # 데이터 로드
    if args.csv_daily and args.csv_minute:
        daily_df = pd.read_csv(args.csv_daily, index_col=0, parse_dates=True)
        minute_df = pd.read_csv(args.csv_minute, index_col=0, parse_dates=True)
    elif HAS_YFINANCE:
        print(f"yfinance로 {args.symbol} 데이터 다운로드 중...")
        daily_df = yf.download(args.symbol, start=args.start, end=args.end, interval="1d")
        minute_df = yf.download(args.symbol, start=args.start, end=args.end, interval="1m")
        if minute_df.empty:
            print("주의: yfinance 1분봉은 최근 7일만 제공됩니다. CSV 파일 사용을 권장합니다.")
            return
    else:
        print("yfinance가 설치되지 않았습니다. --csv-daily 와 --csv-minute 옵션을 사용하세요.")
        print("  pip install yfinance")
        return

    # 백테스트 실행
    trades = run_backtest(daily_df, minute_df, config)
    report = generate_report(trades)
    print(report)

    # 트레이드 상세 CSV 저장
    if trades:
        trade_records = []
        for t in trades:
            trade_records.append({
                "entry_time": t.entry_time,
                "direction": t.direction.name,
                "entry_price": t.entry_price,
                "stop_loss": t.stop_loss,
                "tp1": t.tp1,
                "exit_time": t.exit_time,
                "exit_price": t.exit_price,
                "pnl": t.pnl,
                "exit_reason": t.exit_reason,
            })
        pd.DataFrame(trade_records).to_csv(f"trades_{args.symbol}.csv", index=False)
        print(f"트레이드 상세: trades_{args.symbol}.csv 저장 완료")


if __name__ == "__main__":
    main()
