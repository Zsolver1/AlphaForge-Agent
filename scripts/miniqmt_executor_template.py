"""Windows MiniQMT (`xtquant`) Local Execution Bridge Template for AlphaForge Swing Desk.

Architecture ("Brain-Hand Separation"):
  [Brain] Linux Cloud Server (https://81.71.102.194/desk)
     -> Admin approves or auto-queues swing orders into `/api/v1/desk/executor/pending`
  [Hand]  This script running on your Windows PC alongside broker MiniQMT (极简模式)
     -> Enforces 6 INDEPENDENT LOCAL HARD CIRCUIT BREAKERS before calling `xtquant`:
        1. Local SQLite idempotency guard (`order_id` executed at most ONCE ever)
        2. Single-order notional RMB cap (`--max-single-rmb`, default 20,000)
        3. Daily order count cap (`--max-daily-orders`, default 10)
        4. Daily cumulative notional RMB cap (`--max-daily-rmb`, default 60,000)
        5. Strict 100-share board-lot & limit-price-only (`FIX_PRICE`, zero blind market sweeps)
        6. Safe dry-run by default — requires explicit `--live` flag to transmit real orders

Usage (Dry-Run verification first!):
  python scripts/miniqmt_executor_template.py \
      --server https://81.71.102.194 \
      --token YOUR_ALPHAFORGE_API_TOKEN

Usage (Real MiniQMT after testing on QMT simulation account for 30 days):
  python scripts/miniqmt_executor_template.py \
      --server https://81.71.102.194 \
      --token YOUR_ALPHAFORGE_API_TOKEN \
      --qmt-path "D:\\BrokerQMT\\userdata_mini" \
      --account 88888888 \
      --live
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import time
import urllib.request
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


class LocalRiskGuard:
    """Independent local SQLite idempotency & daily-cap guard (never trusts remote brain blindly)."""

    def __init__(self, db_path: Path, *, max_single_rmb: float, max_daily_rmb: float, max_daily_orders: int) -> None:
        self.db_path = db_path
        self.max_single_rmb = max_single_rmb
        self.max_daily_rmb = max_daily_rmb
        self.max_daily_orders = max_daily_orders
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS executed_orders (
                    order_id TEXT PRIMARY KEY,
                    trade_day TEXT NOT NULL,
                    ts_code TEXT NOT NULL,
                    side TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    notional REAL NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def check_and_claim(self, order: Dict[str, Any]) -> str:
        """Return empty string if SAFE to execute (and atomically claims order_id), else rejection reason."""
        oid = str(order.get("order_id") or "")
        code = str(order.get("ts_code") or "").upper()
        name = str(order.get("name") or "")
        side = str(order.get("side") or "").upper()
        shares = int(order.get("shares") or 0)
        price = float(order.get("limit_price") or 0.0)
        notional = shares * price
        today = datetime.now().strftime("%Y%m%d")

        if not oid or not code or side not in ("BUY", "SELL"):
            return "指令字段不完整"
        if "ST" in name.upper():
            return f"本地硬熔断：禁止交易 ST 标的 ({name})"
        if price <= 0 or shares < 100 or (side == "BUY" and shares % 100 != 0):
            return f"非法价格或股数 ({shares} @ {price})"
        if side == "BUY" and notional > self.max_single_rmb:
            return f"触发单笔金额上限：¥{notional:,.0f} > ¥{self.max_single_rmb:,.0f}"

        with closing(sqlite3.connect(str(self.db_path))) as conn:
            if conn.execute("SELECT 1 FROM executed_orders WHERE order_id=?", (oid,)).fetchone():
                return "重复 order_id（已幂等拦截）"
            row = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(notional), 0) FROM executed_orders WHERE trade_day=? AND status='submitted'",
                (today,),
            ).fetchone()
            cnt, day_rmb = int(row[0]), float(row[1])
            if cnt >= self.max_daily_orders:
                return f"触发单日委托笔数上限 ({cnt}/{self.max_daily_orders})"
            if side == "BUY" and (day_rmb + notional) > self.max_daily_rmb:
                return f"触发单日总买入金额上限：¥{day_rmb + notional:,.0f} > ¥{self.max_daily_rmb:,.0f}"
            conn.execute(
                "INSERT INTO executed_orders VALUES (?, ?, ?, ?, ?, ?, 'submitted', ?)",
                (oid, today, code, side, shares, notional, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            conn.commit()
        return ""


def _api_request(server: str, token: str, path: str, payload: Dict[str, Any] | None = None) -> Dict[str, Any]:
    url = server.rstrip("/") + path
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=12) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_loop(args: argparse.Namespace) -> None:
    guard = LocalRiskGuard(
        Path(args.guard_db),
        max_single_rmb=args.max_single_rmb,
        max_daily_rmb=args.max_daily_rmb,
        max_daily_orders=args.max_daily_orders,
    )

    trader = None
    acc = None
    xtconstant = None
    if args.live:
        from xtquant import xtconstant as _xtc  # type: ignore[import-not-found]
        from xtquant.xttrader import XtQuantTrader  # type: ignore[import-not-found]
        from xtquant.xttype import StockAccount  # type: ignore[import-not-found]

        xtconstant = _xtc
        session_id = int(time.time()) % 1000000
        trader = XtQuantTrader(args.qmt_path, session_id)
        trader.start()
        if trader.connect() != 0:
            raise RuntimeError("连接本地 MiniQMT 失败，请确认券商极简版 QMT 已登录！")
        acc = StockAccount(args.account, "STOCK")
        if trader.subscribe(acc) != 0:
            raise RuntimeError("订阅资金账号回调失败！")
        print(f"[LIVE] 已连接本地 MiniQMT 账号 {args.account}，6 重硬风控已启用。", flush=True)
    else:
        print("[DRY-RUN] 演练模式运行中（不会发送真实券商委托，加 --live 才会接入 MiniQMT）。", flush=True)

    while True:
        try:
            res = _api_request(args.server, args.token, "/api/v1/desk/executor/pending")
            if res.get("kill_switch"):
                time.sleep(args.interval)
                continue
            orders: List[Dict[str, Any]] = res.get("orders") or []
            for o in orders:
                oid = o["order_id"]
                reject_reason = guard.check_and_claim(o)
                if reject_reason:
                    print(f"[BLOCKED] {oid}: {reject_reason}", flush=True)
                    _api_request(
                        args.server,
                        args.token,
                        "/api/v1/desk/executor/ack",
                        {"order_id": oid, "status": "failed", "broker_note": reject_reason},
                    )
                    continue

                if not args.live:
                    print(
                        f"[DRY-RUN FILL] {oid} {o['side']} {o['ts_code']} {o['shares']}股 @ {o['limit_price']}",
                        flush=True,
                    )
                    _api_request(
                        args.server,
                        args.token,
                        "/api/v1/desk/executor/ack",
                        {
                            "order_id": oid,
                            "status": "filled",
                            "filled_price": float(o["limit_price"]),
                            "broker_order_id": f"DRY-{oid[-6:]}",
                            "broker_note": "本地执行器演练模式模拟成交",
                        },
                    )
                else:
                    assert trader is not None and acc is not None and xtconstant is not None
                    order_type = xtconstant.STOCK_BUY if o["side"] == "BUY" else xtconstant.STOCK_SELL
                    broker_oid = trader.order_stock(
                        acc,
                        o["ts_code"],
                        order_type,
                        int(o["shares"]),
                        xtconstant.FIX_PRICE,
                        float(o["limit_price"]),
                        "AlphaForgeSwing",
                        oid,
                    )
                    ok = int(broker_oid) > 0
                    print(f"[QMT] {oid} -> broker_order_id={broker_oid}", flush=True)
                    _api_request(
                        args.server,
                        args.token,
                        "/api/v1/desk/executor/ack",
                        {
                            "order_id": oid,
                            "status": "filled" if ok else "failed",
                            "filled_price": float(o["limit_price"]),
                            "broker_order_id": str(broker_oid),
                            "broker_note": "MiniQMT 已报单" if ok else f"MiniQMT 报单返回异常 ({broker_oid})",
                        },
                    )
        except Exception as exc:
            print(f"[WARN] 轮询异常（稍后重试）: {exc}", flush=True)
        time.sleep(args.interval)


def main() -> None:
    p = argparse.ArgumentParser(description="AlphaForge Windows MiniQMT Local Executor Bridge")
    p.add_argument("--server", required=True, help="如 https://81.71.102.194")
    p.add_argument("--token", required=True, help="服务端 ALPHAFORGE_API_TOKEN")
    p.add_argument("--qmt-path", default="", help="券商 MiniQMT userdata_mini 目录")
    p.add_argument("--account", default="", help="资金账号")
    p.add_argument("--interval", type=float, default=5.0, help="轮询间隔秒数")
    p.add_argument("--max-single-rmb", type=float, default=20000.0, help="单笔最大买入金额(元)")
    p.add_argument("--max-daily-rmb", type=float, default=60000.0, help="单日累计最大买入金额(元)")
    p.add_argument("--max-daily-orders", type=int, default=10, help="单日最多委托笔数")
    p.add_argument("--guard-db", default="miniqmt_local_guard.db", help="本地幂等防重数据库")
    p.add_argument("--live", action="store_true", help="显式开启实盘 MiniQMT 报单（默认演练模式）")
    args = p.parse_args()
    if args.live and (not args.qmt_path or not args.account):
        raise SystemExit("实盘模式 (--live) 必须指定 --qmt-path 与 --account。")
    run_loop(args)


if __name__ == "__main__":
    main()
