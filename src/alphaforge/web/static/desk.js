(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const state = {
    overview: null,
    selectedCode: "",
    assetDetail: null,
    klineChart: null,
    klineSeries: null,
    priceLines: [],
    klineRo: null,
    eqChart: null,
    eqRo: null,
    btMode: "single",
    btBasket: [],
    lastBtResult: null,
    btChanChart: null,
    btChanRo: null,
    btEqChart: null,
    btEqRo: null,
    pollTimer: null,
  };

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtMoney(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
    return "¥" + Number(v).toLocaleString("zh-CN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }

  function fmtPx(v, dec = 2) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
    return Number(v).toFixed(dec);
  }

  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
    const n = Number(v);
    return `${n >= 0 ? "+" : ""}${n.toFixed(2)}%`;
  }

  function pctCls(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "";
    return Number(v) > 0 ? "up" : Number(v) < 0 ? "down" : "";
  }

  let toastTimer = null;
  function toast(msg) {
    const el = $("#d-toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    if (res.status === 401 || res.status === 403) {
      toast("需要管理员权限，正在返回首页…");
      setTimeout(() => { window.location.href = "/"; }, 900);
      throw new Error("无权访问管理员交易台");
    }
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `请求失败 (${res.status})`);
    }
    return data;
  }

  /* ---------------- Overview, KPIs & Pending Approvals ---------------- */
  async function loadOverview() {
    const d = await api("/api/v1/desk/overview");
    state.overview = d;
    renderTopbarAndKpis(d);
    renderPendingApprovals(d.pending_orders || []);
    renderPlaybookList(d.playbooks || []);
    renderEtfDrawer(d.etf_catalog || []);
    renderPositionsTable(d.positions || []);
    renderOrdersTable(d.recent_orders || []);
    renderJournalAndEquity(d.journal || [], d.equity_curve || []);
    if (!state.btBasket.length && d.default_basket && d.default_basket.length) {
      state.btBasket = d.default_basket.map((x) => ({ ...x }));
      renderBasketRows();
    }
    if (!state.selectedCode) {
      const firstCode = (d.playbooks && d.playbooks.length && d.playbooks[0].ts_code)
        || (d.positions && d.positions.length && d.positions[0].ts_code)
        || "512890.SH";
      await selectAsset(firstCode);
    }
  }

  function renderTopbarAndKpis(d) {
    const cfg = d.settings;
    const k = d.kpis;
    const sessTxt = d.is_trading_session ? "🟢 盘中15秒自动盯盘中" : "⏸ 非交易时段（收盘后可手动扫描/演练）";
    const wxTxt = d.push_configured ? "微信推送已接通" : "微信推送未配置（可在家享诊股管理页配）";
    $("#d-status-sub").textContent = `历史 ${d.panel_date_min || ""} ~ ${d.as_of_date} (${d.panel_n_days || 0}日) · ${sessTxt} · ${wxTxt}`;

    $$("#d-mode-seg .mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === cfg.execution_mode);
    });

    const killBtn = $("#btn-d-kill");
    killBtn.classList.toggle("armed", Boolean(cfg.kill_switch));
    killBtn.textContent = cfg.kill_switch ? "🛑 急停：已开启（点解除）" : "🛡️ 急停：关";

    const banner = $("#d-risk-banner");
    const alerts = [];
    if (cfg.kill_switch) alerts.push("🛑 全局急停总闸已开启：全部自动触发与新买入已被冻结（保护性卖出不受影响）。");
    if (k.dd_halted_buys) alerts.push(`⚠️ 账户回撤 ${k.drawdown_pct}% 已触及月度熔断线 ${cfg.monthly_dd_limit_pct}%：系统已自动暂停新开仓！`);
    if (alerts.length) {
      banner.textContent = alerts.join("  ");
      banner.classList.remove("hidden");
    } else {
      banner.classList.add("hidden");
    }

    $("#kpi-equity").textContent = fmtMoney(k.total_equity);
    $("#kpi-ret").innerHTML = `累计 <b class="${pctCls(k.total_return_pct)}">${fmtPct(k.total_return_pct)}</b>`;
    $("#kpi-pos-pct").textContent = `${k.position_ratio_pct}% / 上限 ${cfg.max_total_pct}%`;
    $("#kpi-cash").textContent = `现金 ${fmtMoney(k.cash)}`;

    const uEl = $("#kpi-unrl");
    uEl.textContent = fmtMoney(k.unrealized_pnl);
    uEl.className = `kpi-val ${pctCls(k.unrealized_pnl)}`;
    $("#kpi-real").innerHTML = `已实现 <b class="${pctCls(k.realized_pnl)}">${fmtMoney(k.realized_pnl)}</b>`;

    const ddEl = $("#kpi-dd");
    ddEl.textContent = `-${Number(k.drawdown_pct || 0).toFixed(2)}%`;
    ddEl.className = `kpi-val ${k.dd_halted_buys ? "up" : ""}`;
    $("#kpi-dd-lim").textContent = `回撤熔断线 -${cfg.monthly_dd_limit_pct}%`;

    $("#kpi-win").textContent = k.win_rate_pct !== null && k.win_rate_pct !== undefined
      ? `${k.win_rate_pct}% / ${k.profit_loss_ratio || "--"}:1`
      : "暂无平仓";
    $("#kpi-trades").textContent = `已平仓 ${k.closed_trades} 笔 · 队列 ${k.queued_live_count} 条`;

    $("#cnt-pos").textContent = String((d.positions || []).length);
    $("#cnt-ord").textContent = String((d.recent_orders || []).length);
    $("#cnt-jrn").textContent = String((d.journal || []).length);
  }

  function renderPendingApprovals(list) {
    const strip = $("#d-pending-strip");
    const box = $("#d-pending-list");
    $("#d-pending-cnt").textContent = String(list.length);
    if (!list.length) {
      strip.classList.add("hidden");
      box.innerHTML = "";
      return;
    }
    strip.classList.remove("hidden");
    box.innerHTML = list
      .map((o) => {
        const sideTag = o.side === "BUY"
          ? `<span class="d-badge d-badge-red">买入 BUY</span>`
          : `<span class="d-badge d-badge-green">卖出 SELL</span>`;
        return `
          <div class="pend-row">
            <div>
              <div>${sideTag} <b>${esc(o.name)}</b> (${esc(o.ts_code)}) · <b>${o.shares}</b> 股 @ <b>${o.limit_price}</b></div>
              <div class="d-muted">${esc(o.reason_text)} · ${esc(o.created_at)}</div>
            </div>
            <div class="pend-actions">
              <button class="d-btn d-btn-primary" data-approve="${esc(o.order_id)}">✅ 批准成交</button>
              <button class="d-btn d-btn-outline" data-reject="${esc(o.order_id)}">❌ 忽略</button>
            </div>
          </div>
        `;
      })
      .join("");
    box.querySelectorAll("[data-approve]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          const r = await api(`/api/v1/desk/orders/${encodeURIComponent(b.dataset.approve)}/approve`, { method: "POST" });
          toast(`已批准执行：${r.order.name} ${r.order.side} ${r.order.shares}股`);
          await loadOverview();
          if (state.selectedCode) await selectAsset(state.selectedCode, false);
        } catch (err) {
          toast(err.message);
        }
      });
    });
    box.querySelectorAll("[data-reject]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await api(`/api/v1/desk/orders/${encodeURIComponent(b.dataset.reject)}/reject`, { method: "POST" });
          toast("已忽略该触发单");
          await loadOverview();
        } catch (err) {
          toast(err.message);
        }
      });
    });
  }

  function renderPlaybookList(pbs) {
    $("#d-pb-count").textContent = `${pbs.length} 个剧本`;
    const box = $("#d-pb-list");
    if (!pbs.length) {
      box.innerHTML = `<div class="d-empty">暂无波段剧本，搜一只股票或点上方 ETF 立即建第一套剧本</div>`;
      return;
    }
    box.innerHTML = pbs
      .map((p) => {
        const dec = p.asset_type === "etf" ? 3 : 2;
        const posBadge = p.position ? `<span class="d-badge d-badge-red">持 ${p.position.shares}股</span>` : "";
        const actBadge = p.active
          ? `<span class="d-badge d-badge-green">盯盘中</span>`
          : `<span class="d-badge">暂停</span>`;
        const entryTxt = p.entry_high > 0
          ? (p.entry_mode === "breakout" ? `突破≥${fmtPx(p.entry_high, dec)}` : `低吸[${fmtPx(p.entry_low, dec)}~${fmtPx(p.entry_high, dec)}]`)
          : "未设买点";
        return `
          <div class="pb-item ${p.ts_code === state.selectedCode ? "selected" : ""}" data-pb-code="${esc(p.ts_code)}">
            <div class="pb-item-top">
              <span class="pb-item-name">${esc(p.name)}</span>
              <span style="font-weight:700;">${p.current_price ? fmtPx(p.current_price, dec) : "--"}</span>
            </div>
            <div class="pb-item-meta">${esc(p.ts_code)} · ${p.asset_type === "etf" ? "ETF" : "A股"} ${actBadge} ${posBadge}</div>
            <div class="pb-item-levels">
              <span>买:${entryTxt}</span>
              ${p.stop_loss > 0 ? `<span style="color:#EA580C;">损:${fmtPx(p.stop_loss, dec)}</span>` : ""}
              ${p.tp1_price > 0 ? `<span class="up">盈:${fmtPx(p.tp1_price, dec)}</span>` : ""}
            </div>
          </div>
        `;
      })
      .join("");
    box.querySelectorAll("[data-pb-code]").forEach((row) => {
      row.addEventListener("click", () => {
        selectAsset(row.dataset.pbCode);
        setMobilePane("chart");
      });
    });
  }

  function renderEtfDrawer(etfs) {
    const box = $("#d-etf-drawer");
    box.innerHTML = etfs
      .map(
        (e) => `
        <button class="etf-mini" data-etf-pick="${esc(e.ts_code)}">
          <div style="font-weight:700;font-size:12px;">${esc(e.name)}</div>
          <div class="d-muted">${esc(e.ts_code)} · ${esc(e.category)}${e.is_t0 ? " · T+0" : ""}</div>
        </button>
      `
      )
      .join("");
    box.querySelectorAll("[data-etf-pick]").forEach((b) => {
      b.addEventListener("click", () => {
        box.classList.add("hidden");
        selectAsset(b.dataset.etfPick);
        setMobilePane("chart");
      });
    });
  }

  /* ---------------- Selected Asset, Visual Playbook K-Line & Form ---------------- */
  async function selectAsset(code, forceRefresh = false) {
    if (!code) return;
    state.selectedCode = code;
    $$("#d-pb-list .pb-item").forEach((el) => el.classList.toggle("selected", el.dataset.pbCode === code));
    $("#d-ai-critique-out").classList.add("hidden");
    try {
      const d = await api(`/api/v1/desk/asset/${encodeURIComponent(code)}?count=140${forceRefresh ? "&refresh=1" : ""}`);
      state.assetDetail = d;
      renderAssetDetail(d);
      fillPlaybookForm(d);
      renderKlineWithPlaybookLines(d);
      await runSizeCalc(false);
    } catch (err) {
      toast(err.message);
    }
  }

  function renderAssetDetail(d) {
    const a = d.asset;
    const t = d.technicals;
    const dec = a.decimals || 2;
    $("#a-name").textContent = a.name;
    $("#a-type-badge").textContent = a.asset_type === "etf" ? `ETF · ${a.category}` : `A股 · ${a.category}`;
    $("#a-t0-badge").classList.toggle("hidden", !a.is_t0);
    $("#a-meta").textContent = `${a.ts_code} · ${a.is_live ? `🟢 实时(${a.live_source} ${a.quote_time || ""})` : "收盘日K"}` +
      (d.position ? ` · 当前持仓 ${d.position.shares}股（可卖 ${d.position.available_shares}股，均价 ${fmtPx(d.position.avg_cost, dec)}）` : "");

    const pEl = $("#a-price");
    pEl.textContent = fmtPx(t.latest_price, dec);
    pEl.className = `asset-price ${pctCls(t.pct_chg)}`;
    const pctEl = $("#a-pct");
    pctEl.textContent = fmtPct(t.pct_chg);
    pctEl.className = `asset-pct ${pctCls(t.pct_chg)}`;

    $("#t-trend").textContent = t.trend_tag || "--";
    $("#t-mas").textContent = `${fmtPx(t.ma20, dec)} / ${fmtPx(t.ma60, dec)}`;
    $("#t-atr").textContent = t.atr14 ? `${fmtPx(t.atr14, dec)} (${t.atr14_pct}%)` : "--";
    $("#t-rsi").textContent = t.rsi14 !== null && t.rsi14 !== undefined ? String(t.rsi14) : "--";
    $("#t-box").textContent = `${fmtPx(t.support_20, dec)} / ${fmtPx(t.resistance_20, dec)}`;
    $("#t-volr").textContent = t.vol_ratio_5 !== null && t.vol_ratio_5 !== undefined ? `${t.vol_ratio_5}x` : "--";
  }

  function fillPlaybookForm(d) {
    const pb = d.playbook;
    const sug = (d.technicals && d.technicals.suggested_plan) || {};
    $("#pb-thesis").value = pb ? pb.thesis : "";
    $("#pb-invalid").value = pb ? pb.invalidation : "";
    $("#pb-entry-mode").value = pb ? pb.entry_mode : "pullback";
    $("#pb-tranches").value = String(pb ? pb.tranches : 2);
    $("#pb-entry-low").value = pb && pb.entry_low > 0 ? pb.entry_low : (sug.entry_low || "");
    $("#pb-entry-high").value = pb && pb.entry_high > 0 ? pb.entry_high : (sug.entry_high || "");
    $("#pb-stop-loss").value = pb && pb.stop_loss > 0 ? pb.stop_loss : (sug.stop_loss || "");
    $("#pb-shares").value = pb && pb.planned_shares > 0 ? pb.planned_shares : "";
    $("#pb-confirm-close").checked = pb ? Boolean(pb.confirm_close_stop) : true;
    $("#pb-tp1").value = pb && pb.tp1_price > 0 ? pb.tp1_price : (sug.tp1_price || "");
    $("#pb-tp1-pct").value = pb ? pb.tp1_sell_pct : 50;
    $("#pb-tp2").value = pb && pb.tp2_price > 0 ? pb.tp2_price : (sug.tp2_price || "");
    $("#pb-tr-act").value = pb ? pb.trailing_activate_pct : 10;
    $("#pb-tr-pb").value = pb ? pb.trailing_pullback_pct : 4;
    $("#pb-active").checked = pb ? Boolean(pb.active) : true;
  }

  function renderKlineWithPlaybookLines(d) {
    const container = $("#d-kline-chart");
    if (state.klineRo) { state.klineRo.disconnect(); state.klineRo = null; }
    if (state.klineChart) { state.klineChart.remove(); state.klineChart = null; }
    state.klineSeries = null;
    state.priceLines = [];
    container.innerHTML = "";

    const bars = (d.technicals && d.technicals.bars) || [];
    if (!bars.length || !window.LightweightCharts) {
      container.innerHTML = `<div class="d-empty">暂无历史 K 线数据</div>`;
      return;
    }

    const dec = d.asset.decimals || 2;
    const chart = window.LightweightCharts.createChart(container, {
      width: container.clientWidth || 560,
      height: container.clientHeight || 340,
      layout: { background: { color: "#FFFFFF" }, textColor: "#475569", fontSize: 11.5 },
      grid: { vertLines: { color: "#F1F5F9" }, horzLines: { color: "#F1F5F9" } },
      rightPriceScale: { borderColor: "#E2E8F0" },
      timeScale: { borderColor: "#E2E8F0", rightOffset: 8 },
      crosshair: { mode: 0 },
    });

    const candle = chart.addCandlestickSeries({
      upColor: "#DC2626", downColor: "#059669",
      borderUpColor: "#DC2626", borderDownColor: "#059669",
      wickUpColor: "#DC2626", wickDownColor: "#059669",
      priceFormat: { type: "price", precision: dec, minMove: dec === 3 ? 0.001 : 0.01 },
    });
    candle.setData(bars.map((b) => ({ time: b.time, open: b.open, high: b.high, low: b.low, close: b.close })));

    const addMa = (key, color) => {
      const pts = bars.filter((b) => b[key] !== null && b[key] !== undefined).map((b) => ({ time: b.time, value: b[key] }));
      if (!pts.length) return;
      const s = chart.addLineSeries({ color, lineWidth: 1.4, priceLineVisible: false, lastValueVisible: false });
      s.setData(pts);
    };
    addMa("ma5", "#F59E0B");
    addMa("ma20", "#2563EB");
    addMa("ma60", "#7C3AED");

    // Plot filled order markers on the K-line!
    const validTimes = new Set(bars.map((b) => b.time));
    const markers = (d.orders || [])
      .filter((o) => o.status === "filled")
      .map((o) => {
        const dt = o.trade_date && o.trade_date.length === 8
          ? `${o.trade_date.slice(0, 4)}-${o.trade_date.slice(4, 6)}-${o.trade_date.slice(6, 8)}`
          : "";
        return { o, dt };
      })
      .filter((x) => validTimes.has(x.dt))
      .sort((a, b) => a.dt.localeCompare(b.dt))
      .map(({ o, dt }) => ({
        time: dt,
        position: o.side === "BUY" ? "belowBar" : "aboveBar",
        color: o.side === "BUY" ? "#DC2626" : "#059669",
        shape: o.side === "BUY" ? "arrowUp" : "arrowDown",
        text: `${o.side === "BUY" ? "买" : "卖"} ${o.shares}`,
      }));
    if (markers.length) candle.setMarkers(markers);

    chart.timeScale().fitContent();
    state.klineChart = chart;
    state.klineSeries = candle;
    syncPlaybookPriceLines();

    state.klineRo = new ResizeObserver(() => {
      if (state.klineChart && container.clientWidth > 0) {
        state.klineChart.applyOptions({ width: container.clientWidth });
      }
    });
    state.klineRo.observe(container);
  }

  function syncPlaybookPriceLines() {
    if (!state.klineSeries) return;
    state.priceLines.forEach((pl) => {
      try { state.klineSeries.removePriceLine(pl); } catch { /* ignore */ }
    });
    state.priceLines = [];

    const addLine = (val, color, title, style = 2) => {
      const p = Number(val);
      if (!p || p <= 0 || Number.isNaN(p)) return;
      const pl = state.klineSeries.createPriceLine({
        price: p, color, lineWidth: 1.5, lineStyle: style, axisLabelVisible: true, title,
      });
      state.priceLines.push(pl);
    };

    addLine($("#pb-entry-low").value, "#0284C7", "买点下沿", 2);
    addLine($("#pb-entry-high").value, "#0284C7", $("#pb-entry-mode").value === "breakout" ? "突破买点" : "买点上沿", 2);
    addLine($("#pb-stop-loss").value, "#EA580C", "硬止损", 0);
    addLine($("#pb-tp1").value, "#DC2626", "止盈TP1", 2);
    addLine($("#pb-tp2").value, "#991B1B", "止盈TP2", 3);

    // Show live trailing stop line when holding and trailing activated
    const pos = state.assetDetail && state.assetDetail.position;
    if (pos && pos.peak_price > 0) {
      const act = Number($("#pb-tr-act").value || 0);
      const pb = Number($("#pb-tr-pb").value || 0);
      if (act > 0 && pb > 0 && ((pos.peak_price / pos.avg_cost - 1) * 100 >= act)) {
        addLine(pos.peak_price * (1 - pb / 100), "#7C3AED", "移动止盈线", 1);
      }
    }
  }

  /* ---------------- R-Multiple Position Sizer ---------------- */
  async function runSizeCalc(applyToInput = false) {
    const out = $("#d-sizer-out");
    const entry = Number($("#pb-entry-high").value || $("#pb-entry-low").value || (state.assetDetail && state.assetDetail.technicals.latest_price) || 0);
    const stop = Number($("#pb-stop-loss").value || 0);
    const tp1 = Number($("#pb-tp1").value || 0);
    if (!entry || !stop || stop >= entry) {
      out.textContent = "请确保「硬止损价 < 计划买入价」，系统即可自动按单笔风控比例计算股数。";
      return;
    }
    try {
      const res = await api("/api/v1/desk/size-calc", {
        method: "POST",
        body: JSON.stringify({
          entry_price: entry,
          stop_loss: stop,
          tp1_price: tp1 > entry ? tp1 : null,
        }),
      });
      if (!res.valid) {
        out.textContent = res.message;
        return;
      }
      out.innerHTML = `建议总仓：<b>${res.recommended_shares} 股</b>（约 <b>${fmtMoney(res.planned_amount)}</b> · 占总权益 <b>${res.position_pct}%</b>）<br/>若触发止损预计最大亏损：<b>${fmtMoney(res.max_loss_rmb)}</b> · ${esc(res.message)}`;
      if (applyToInput && res.recommended_shares > 0) {
        $("#pb-shares").value = String(res.recommended_shares);
        toast(`已按以损定仓填入 ${res.recommended_shares} 股`);
      }
    } catch (err) {
      out.textContent = err.message;
    }
  }

  /* ---------------- Ledger Tables & Equity Curve ---------------- */
  function renderPositionsTable(rows) {
    const box = $("#d-pos-table");
    if (!rows.length) {
      box.innerHTML = `<div class="d-empty">当前空仓（等待剧本触发或点上方「手动买」建立波段模拟仓）</div>`;
      return;
    }
    box.innerHTML = `
      <table class="d-tbl">
        <thead>
          <tr><th>标的</th><th>持仓/可卖(T+1)</th><th>成本价</th><th>现价</th><th>市值(占比)</th><th>浮盈亏</th><th>操作</th></tr>
        </thead>
        <tbody>
          ${rows.map((p) => {
            const dec = p.asset_type === "etf" ? 3 : 2;
            const lockTxt = p.locked_shares > 0 ? `<span class="d-badge d-badge-amber">锁${p.locked_shares}</span>` : "";
            return `
              <tr>
                <td><a href="#" data-jump-code="${esc(p.ts_code)}" style="font-weight:700;color:var(--text);text-decoration:none;">${esc(p.name)}</a><br/><span class="d-muted">${esc(p.ts_code)}</span></td>
                <td><b>${p.shares}</b> / ${p.available_shares} ${lockTxt}</td>
                <td>${fmtPx(p.avg_cost, dec)}</td>
                <td>${fmtPx(p.current_price, dec)}</td>
                <td>${fmtMoney(p.market_value)} (${p.weight_pct}%)</td>
                <td class="${pctCls(p.unrealized_pnl)}"><b>${fmtMoney(p.unrealized_pnl)}</b><br/>${fmtPct(p.unrealized_pnl_pct)}</td>
                <td><button class="d-mini-btn d-mini-sell" data-quick-sell="${esc(p.ts_code)}" data-qavail="${p.available_shares}">卖出</button></td>
              </tr>
            `;
          }).join("")}
        </tbody>
      </table>
    `;
    box.querySelectorAll("[data-jump-code]").forEach((a) => {
      a.addEventListener("click", (e) => { e.preventDefault(); selectAsset(a.dataset.jumpCode); });
    });
    box.querySelectorAll("[data-quick-sell]").forEach((b) => {
      b.addEventListener("click", () => openManualModal("SELL", b.dataset.quickSell, Number(b.dataset.qavail || 0)));
    });
  }

  function renderOrdersTable(rows) {
    const box = $("#d-ord-table");
    if (!rows.length) {
      box.innerHTML = `<div class="d-empty">暂无委托记录</div>`;
      return;
    }
    const statusMap = {
      pending_approval: ["待审批", "d-badge-amber"],
      queued_live: ["QMT队列中", "d-badge-blue"],
      filled: ["已成交", "d-badge-green"],
      rejected: ["已忽略", ""],
      failed: ["失败", "d-badge-red"],
      cancelled: ["已撤", ""],
    };
    box.innerHTML = `
      <table class="d-tbl">
        <thead>
          <tr><th>时间</th><th>标的</th><th>方向/股数</th><th>价格</th><th>状态</th><th>触发理由/备注</th></tr>
        </thead>
        <tbody>
          ${rows.map((o) => {
            const [stTxt, stCls] = statusMap[o.status] || [o.status, ""];
            const px = o.status === "filled" ? o.filled_price : o.limit_price;
            return `
              <tr>
                <td class="d-muted">${esc((o.created_at || "").slice(5, 16))}</td>
                <td><b>${esc(o.name)}</b><br/><span class="d-muted">${esc(o.ts_code)}</span></td>
                <td><span class="${o.side === "BUY" ? "up" : "down"}" style="font-weight:700;">${o.side === "BUY" ? "买" : "卖"} ${o.shares}</span></td>
                <td>${px}</td>
                <td><span class="d-badge ${stCls}">${stTxt}</span></td>
                <td style="white-space:normal;min-width:180px;">${esc(o.reason_text)}${o.realized_pnl ? ` · <b class="${pctCls(o.realized_pnl)}">盈亏 ${fmtMoney(o.realized_pnl)}</b>` : ""}</td>
              </tr>
            `;
          }).join("")}
        </tbody>
      </table>
    `;
  }

  function renderJournalAndEquity(journal, curve) {
    const jBox = $("#d-jrn-list");
    if (!journal.length) {
      jBox.innerHTML = `<div class="d-empty">完成首次平仓后，这里会自动生成波段复盘卡（含最大浮盈 MFE% 与纪律自查）</div>`;
    } else {
      jBox.innerHTML = journal
        .map((j) => `
          <div class="jrn-card">
            <div class="jrn-top">
              <div><b>${esc(j.name)}</b> (${esc(j.ts_code)}) · 平仓 ${j.shares} 股 · <span class="d-badge">${esc(j.reason_code)}</span></div>
              <div class="${pctCls(j.realized_pnl)}" style="font-weight:800;">${fmtMoney(j.realized_pnl)} (${fmtPct(j.realized_pnl_pct)})</div>
            </div>
            <div class="jrn-meta">
              买均价 ${j.entry_price} → 卖价 ${j.exit_price} · 持仓期最高浮盈(MFE)：<b>${fmtPct(j.mfe_pct)}</b> · ${esc(j.closed_at)}
              ${j.thesis ? `<br/>原逻辑：${esc(j.thesis)}` : ""}
            </div>
            <div class="jrn-note-row">
              <input type="text" class="d-input" data-jrn-input="${j.id}" value="${esc(j.review_note || "")}" placeholder="写一句这次波段的复盘感悟…" />
              <button class="d-mini-btn" data-jrn-save="${j.id}">存笔记</button>
            </div>
          </div>
        `)
        .join("");
      jBox.querySelectorAll("[data-jrn-save]").forEach((b) => {
        b.addEventListener("click", async () => {
          const id = b.dataset.jrnSave;
          const inp = jBox.querySelector(`[data-jrn-input="${id}"]`);
          try {
            await api(`/api/v1/desk/journal/${id}`, {
              method: "PATCH",
              body: JSON.stringify({ review_note: inp ? inp.value : "" }),
            });
            toast("复盘笔记已保存");
          } catch (err) {
            toast(err.message);
          }
        });
      });
    }

    const eqWrap = $("#d-eq-chart");
    if (state.eqRo) { state.eqRo.disconnect(); state.eqRo = null; }
    if (state.eqChart) { state.eqChart.remove(); state.eqChart = null; }
    eqWrap.innerHTML = "";
    if (!curve.length || !window.LightweightCharts) return;

    const chart = window.LightweightCharts.createChart(eqWrap, {
      width: eqWrap.clientWidth || 500,
      height: 175,
      layout: { background: { color: "#FFFFFF" }, textColor: "#64748B", fontSize: 11 },
      grid: { vertLines: { color: "#F8FAFC" }, horzLines: { color: "#F1F5F9" } },
      rightPriceScale: { borderColor: "#E2E8F0" },
      timeScale: { borderColor: "#E2E8F0" },
    });
    const area = chart.addAreaSeries({
      lineColor: "#2563EB", topColor: "rgba(37, 99, 235, 0.22)", bottomColor: "rgba(37, 99, 235, 0.02)", lineWidth: 2,
    });
    area.setData(
      curve.map((c) => ({
        time: c.trade_date.length === 8 ? `${c.trade_date.slice(0, 4)}-${c.trade_date.slice(4, 6)}-${c.trade_date.slice(6, 8)}` : c.trade_date,
        value: Number(c.total_equity),
      }))
    );
    chart.timeScale().fitContent();
    state.eqChart = chart;
    state.eqRo = new ResizeObserver(() => {
      if (state.eqChart && eqWrap.clientWidth > 0) state.eqChart.applyOptions({ width: eqWrap.clientWidth });
    });
    state.eqRo.observe(eqWrap);
  }

  /* ---------------- Modals & Actions ---------------- */
  function openModal(sel) {
    $("#d-backdrop").classList.remove("hidden");
    $$( ".d-modal").forEach((m) => m.classList.add("hidden"));
    $(sel).classList.remove("hidden");
  }
  function closeModals() {
    $("#d-backdrop").classList.add("hidden");
    $$(".d-modal").forEach((m) => m.classList.add("hidden"));
  }

  function openManualModal(side, codeOverride = "", availShares = 0) {
    const code = codeOverride || state.selectedCode;
    if (!code) return;
    $("#man-title").textContent = `${side === "BUY" ? "🟢 手动买入" : "🔴 手动卖出"} · ${code}`;
    const curPx = (state.assetDetail && state.assetDetail.asset.ts_code === code && state.assetDetail.technicals.latest_price) || "";
    $("#man-sub").textContent = `当前执行通道：${state.overview ? state.overview.settings.execution_mode : "approval"}（买入需 100 股整数倍；A股严格遵守 T+1）`;
    $("#man-side").value = side;
    $("#man-shares").value = side === "SELL" && availShares >= 100 ? String(availShares) : (Number($("#pb-shares").value) || 500);
    $("#man-price").value = curPx;
    $("#man-note").value = "";
    $("#modal-manual").dataset.code = code;
    openModal("#modal-manual");
  }

  function setMobilePane(pane) {
    $(".d-workspace").dataset.activePane = pane;
    $$("#d-mobile-tabs .dm-tab").forEach((b) => b.classList.toggle("active", b.dataset.pane === pane));
    if (pane === "chart" && state.klineChart) {
      setTimeout(() => {
        const c = $("#d-kline-chart");
        if (c.clientWidth > 0) state.klineChart.applyOptions({ width: c.clientWidth });
      }, 40);
    }
  }

  /* ---------------- 7-Year Strict A-Share Swing Backtest & DeepSeek Q&A ---------------- */
  function renderBasketRows() {
    const tbody = $("#bt-basket-tbody");
    if (!tbody) return;
    if (!state.btBasket.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="d-empty">票池为空，点上方「✨ 载入6只低波互补ETF示范池」或「＋ 加入当前选中标的」</td></tr>`;
      return;
    }
    const etfNames = {};
    ((state.overview && state.overview.etf_catalog) || []).forEach((e) => { etfNames[e.ts_code] = e.name; });
    ((state.overview && state.overview.playbooks) || []).forEach((p) => { etfNames[p.ts_code] = p.name; });
    tbody.innerHTML = state.btBasket
      .map((item, idx) => `
        <tr>
          <td><b>${esc(item.name || etfNames[item.ts_code] || item.ts_code)}</b><br/><span class="d-muted">${esc(item.ts_code)}</span></td>
          <td><input class="bt-basket-inp" type="number" data-bi="${idx}" data-bk="ma_window" value="${item.ma_window || 20}" /></td>
          <td><input class="bt-basket-inp" type="number" step="0.2" data-bi="${idx}" data-bk="lower_val" value="${item.lower_val || 3.0}" /></td>
          <td><input class="bt-basket-inp" type="number" step="0.2" data-bi="${idx}" data-bk="upper_val" value="${item.upper_val || 3.5}" /></td>
          <td><input class="bt-basket-inp" type="number" step="1" data-bi="${idx}" data-bk="stop_loss_pct" value="${item.stop_loss_pct ?? 8.0}" /></td>
          <td><input class="bt-basket-inp" type="number" step="1" data-bi="${idx}" data-bk="max_weight_pct" value="${item.max_weight_pct || 18}" /></td>
          <td><button class="d-mini-btn" data-bdel="${idx}">✕</button></td>
        </tr>
      `)
      .join("");
    tbody.querySelectorAll("[data-bi]").forEach((inp) => {
      inp.addEventListener("change", () => {
        const i = Number(inp.dataset.bi);
        const k = inp.dataset.bk;
        if (state.btBasket[i]) state.btBasket[i][k] = Number(inp.value);
      });
    });
    tbody.querySelectorAll("[data-bdel]").forEach((b) => {
      b.addEventListener("click", () => {
        state.btBasket.splice(Number(b.dataset.bdel), 1);
        renderBasketRows();
      });
    });
  }

  async function runSwingBacktest() {
    const btn = $("#btn-run-swing-bt");
    btn.disabled = true;
    btn.textContent = "⏳ 正在按真实 A 股费率逐日回测…";
    $("#bt-ai-reply").classList.add("hidden");
    try {
      const payload = {
        mode: state.btMode,
        ts_code: state.selectedCode || "512890.SH",
        period: $("#bt-period").value,
        initial_cash: Number($("#bt-init-cash").value || 200000),
        rule_type: $("#bt-rule").value,
        ma_window: Number($("#bt-ma").value || 20),
        band_mode: $("#bt-band-mode").value,
        lower_val: Number($("#bt-lower").value || 2.5),
        upper_val: Number($("#bt-upper").value || 3.0),
        tranches: Number($("#bt-tranches").value || 2),
        stop_loss_pct: Number($("#bt-stop").value || 0),
        min_hold_days: Number($("#bt-min-hold").value || 2),
        trend_filter_ma120: $("#bt-ma120-filter").checked,
        commission_stock_bps: Number($("#bt-comm-stk").value || 1.5),
        commission_stock_min: Number($("#bt-comm-stk-min").value || 5.0),
        commission_etf_bps: Number($("#bt-comm-etf").value || 0.5),
        slippage_bps: Number($("#bt-slip-bps").value || 8.0),
        basket: state.btMode === "basket" ? state.btBasket : [],
      };
      const res = await api("/api/v1/desk/backtest", { method: "POST", body: JSON.stringify(payload) });
      state.lastBtResult = res;
      renderBacktestOutput(res);
      toast(`回测完成：${res.period_start} ~ ${res.period_end}（${res.n_bars} 个交易日）`);
    } catch (err) {
      toast(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "▶ 运行严格 A 股实盘历史回测";
    }
  }

  function renderBacktestOutput(res) {
    $("#bt-output").classList.remove("hidden");
    const s = res.summary;
    const f = res.fee_breakdown;
    const titlePrefix = res.mode === "basket" ? `组合回测 (${res.n_assets} 只互补标的)` : `${res.name} (${res.ts_code})`;
    $("#bt-out-meta").innerHTML = `<b>${esc(titlePrefix)}</b> · 区间 <b>${esc(res.period_start)} ~ ${esc(res.period_end)}</b>（${res.n_bars} 交易日）<br/>${esc(res.fee_schedule_text)}`;

    $("#bt-out-kpis").innerHTML = `
      <div class="bt-kpi"><div class="k-l">严扣费净收益</div><div class="k-v ${pctCls(s.net_return_pct)}">${fmtPct(s.net_return_pct)}</div><div class="k-s">期末 ${fmtMoney(s.final_equity)}</div></div>
      <div class="bt-kpi"><div class="k-l">扣费前毛收益 / 一直拿着</div><div class="k-v">${fmtPct(s.gross_return_pct)} / <span class="${pctCls(s.buy_hold_return_pct)}">${fmtPct(s.buy_hold_return_pct)}</span></div><div class="k-s">费用+滑点拖累 ${fmtPct(-s.fee_drag_pct)}</div></div>
      <div class="bt-kpi"><div class="k-l">年化收益 / 夏普</div><div class="k-v ${pctCls(s.ann_return_pct)}">${fmtPct(s.ann_return_pct)} / ${s.sharpe}</div><div class="k-s">最大回撤 -${s.max_drawdown_pct}%</div></div>
      <div class="bt-kpi"><div class="k-l">胜率 / 盈亏比</div><div class="k-v">${s.win_rate_pct !== null ? s.win_rate_pct + "%" : "--"} / ${s.profit_loss_ratio || "--"}:1</div><div class="k-s">平均持仓 ${s.avg_hold_days} 天</div></div>
      <div class="bt-kpi"><div class="k-l">交易频率（低频检查）</div><div class="k-v">${s.trades_per_week} 次/周</div><div class="k-s">累计成交 ${s.trade_count} 笔</div></div>
      <div class="bt-kpi"><div class="k-l">A股涨跌停/T+1 拦截</div><div class="k-v">${s.blocked_buys} 买 / ${s.blocked_sells} 卖</div><div class="k-s">严格按次日开盘撮合</div></div>
    `;

    $("#bt-out-fees").innerHTML = `
      <span><b>累计总成本：${fmtMoney(f.total_fees)}</b></span>
      <span>佣金：${fmtMoney(f.commission)}</span>
      <span>过户费：${fmtMoney(f.transfer_fee)}</span>
      <span>卖出印花税：${fmtMoney(f.stamp_duty)}</span>
      <span>滑点估算：${fmtMoney(f.slippage)}</span>
    `;

    // Single-asset Red/Blue/Green Channel Overlay Chart (just like WeChat sketch!)
    const chanWrap = $("#bt-channel-wrap");
    if (state.btChanRo) { state.btChanRo.disconnect(); state.btChanRo = null; }
    if (state.btChanChart) { state.btChanChart.remove(); state.btChanChart = null; }
    if (res.mode === "single" && res.channel_overlay && res.channel_overlay.length && window.LightweightCharts) {
      chanWrap.classList.remove("hidden");
      const box = $("#bt-channel-chart");
      box.innerHTML = "";
      const dec = res.decimals || 2;
      const ch = window.LightweightCharts.createChart(box, {
        width: box.clientWidth || 540, height: 275,
        layout: { background: { color: "#FFFFFF" }, textColor: "#475569", fontSize: 11 },
        grid: { vertLines: { color: "#F1F5F9" }, horzLines: { color: "#F1F5F9" } },
        rightPriceScale: { borderColor: "#E2E8F0" }, timeScale: { borderColor: "#E2E8F0" },
      });
      const cs = ch.addCandlestickSeries({
        upColor: "#DC2626", downColor: "#059669", borderUpColor: "#DC2626", borderDownColor: "#059669",
        wickUpColor: "#DC2626", wickDownColor: "#059669",
        priceFormat: { type: "price", precision: dec, minMove: dec === 3 ? 0.001 : 0.01 },
      });
      const ov = res.channel_overlay;
      cs.setData(ov.map((b) => ({ time: b.time, open: b.open, high: b.high, low: b.low, close: b.close })));
      const addEnv = (key, color, style) => {
        const pts = ov.filter((b) => b[key] !== null && b[key] !== undefined).map((b) => ({ time: b.time, value: b[key] }));
        if (!pts.length) return;
        const l = ch.addLineSeries({ color, lineWidth: style === 0 ? 1.8 : 1.5, lineStyle: style, priceLineVisible: false, lastValueVisible: false });
        l.setData(pts);
      };
      addEnv("upper", "#DC2626", 2);  // Red upper sell band
      addEnv("mid", "#2563EB", 0);    // Blue mid MA
      addEnv("lower", "#059669", 2);  // Green lower buy band

      const validT = new Set(ov.map((b) => b.time));
      const mk = (res.trades || [])
        .filter((t) => validT.has(t.date))
        .sort((a, b) => a.date.localeCompare(b.date))
        .map((t) => ({
          time: t.date,
          position: t.side === "BUY" ? "belowBar" : "aboveBar",
          color: t.side === "BUY" ? "#DC2626" : "#059669",
          shape: t.side === "BUY" ? "arrowUp" : "arrowDown",
          text: t.side === "BUY" ? "买" : "卖",
        }));
      if (mk.length) cs.setMarkers(mk);
      ch.timeScale().fitContent();
      state.btChanChart = ch;
      state.btChanRo = new ResizeObserver(() => { if (state.btChanChart && box.clientWidth > 0) state.btChanChart.applyOptions({ width: box.clientWidth }); });
      state.btChanRo.observe(box);
    } else {
      chanWrap.classList.add("hidden");
    }

    // Equity comparison curve
    const eqBox = $("#bt-eq-chart");
    if (state.btEqRo) { state.btEqRo.disconnect(); state.btEqRo = null; }
    if (state.btEqChart) { state.btEqChart.remove(); state.btEqChart = null; }
    eqBox.innerHTML = "";
    if (res.equity_curve && res.equity_curve.length && window.LightweightCharts) {
      const ec = window.LightweightCharts.createChart(eqBox, {
        width: eqBox.clientWidth || 540, height: 205,
        layout: { background: { color: "#FFFFFF" }, textColor: "#64748B", fontSize: 11 },
        grid: { vertLines: { color: "#F8FAFC" }, horzLines: { color: "#F1F5F9" } },
        rightPriceScale: { borderColor: "#E2E8F0" }, timeScale: { borderColor: "#E2E8F0" },
      });
      const sNet = ec.addLineSeries({ color: "#2563EB", lineWidth: 2.2, title: "策略净值(扣费)" });
      const sBh = ec.addLineSeries({ color: "#94A3B8", lineWidth: 1.5, lineStyle: 2, title: "一直拿着不动" });
      sNet.setData(res.equity_curve.map((p) => ({ time: p.time, value: p.net_equity })));
      sBh.setData(res.equity_curve.map((p) => ({ time: p.time, value: p.buy_hold_equity })));
      ec.timeScale().fitContent();
      state.btEqChart = ec;
      state.btEqRo = new ResizeObserver(() => { if (state.btEqChart && eqBox.clientWidth > 0) state.btEqChart.applyOptions({ width: eqBox.clientWidth }); });
      state.btEqRo.observe(eqBox);
    }

    // Per-asset table (basket mode)
    const paWrap = $("#bt-per-asset-wrap");
    if (res.mode === "basket" && res.per_asset && res.per_asset.length) {
      paWrap.classList.remove("hidden");
      $("#bt-per-asset-tbl").innerHTML = `
        <table class="d-tbl">
          <thead><tr><th>标的</th><th>规则</th><th>成交笔数</th><th>胜率</th><th>已实现盈亏</th><th>费用+滑点</th><th>均持仓</th></tr></thead>
          <tbody>
            ${res.per_asset.map((a) => `
              <tr>
                <td><b>${esc(a.name)}</b> <span class="d-muted">${esc(a.ts_code)}</span></td>
                <td>${esc(a.rule_text)}</td>
                <td>${a.trade_count}</td>
                <td>${a.win_rate_pct !== null ? a.win_rate_pct + "%" : "--"}</td>
                <td class="${pctCls(a.realized_pnl)}"><b>${fmtMoney(a.realized_pnl)}</b></td>
                <td>${fmtMoney(a.fees_paid)}</td>
                <td>${a.avg_hold_days}天</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;
    } else {
      paWrap.classList.add("hidden");
    }

    // Trade ledger
    const tBox = $("#bt-trades-tbl");
    const trs = res.trades || [];
    if (!trs.length) {
      tBox.innerHTML = `<div class="d-empty">该参数区间内未触发任何买卖（可适当收窄上下限 % 后重测）</div>`;
    } else {
      tBox.innerHTML = `
        <table class="d-tbl">
          <thead><tr><th>日期</th><th>标的/方向</th><th>股数@价</th><th>佣金/过户/印花</th><th>净盈亏</th><th>触发原因</th></tr></thead>
          <tbody>
            ${trs.slice().reverse().map((t) => `
              <tr>
                <td class="d-muted">${esc(t.date)}</td>
                <td>${t.name ? esc(t.name) + " " : ""}<b class="${t.side === "BUY" ? "up" : "down"}">${t.side === "BUY" ? "买" : "卖"}</b></td>
                <td>${t.shares} @ ${t.price}</td>
                <td class="d-muted">${t.commission}/${t.transfer_fee}/${t.stamp_duty}</td>
                <td class="${t.side === "SELL" ? pctCls(t.net_pnl) : ""}">${t.side === "SELL" ? `${fmtMoney(t.net_pnl)} (${fmtPct(t.net_pnl_pct)})` : "--"}</td>
                <td>${esc(t.reason)}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;
    }
  }

  async function askBacktestAI(questionText) {
    if (!state.lastBtResult) {
      toast("请先运行一次历史回测，再向 DeepSeek 提问原因");
      return;
    }
    const q = (questionText || $("#bt-ai-input").value || "").trim();
    if (!q) return;
    const out = $("#bt-ai-reply");
    out.classList.remove("hidden");
    out.textContent = "DeepSeek 正在核对你的回测数据、费用损耗与亏损交易，生成归因分析…";
    const btn = $("#btn-bt-ai-ask");
    btn.disabled = true;
    try {
      const res = await api("/api/v1/desk/ai/backtest-qa", {
        method: "POST",
        body: JSON.stringify({ question: q, backtest_context: state.lastBtResult }),
      });
      out.textContent = res.answer;
      $("#bt-ai-input").value = "";
    } catch (err) {
      out.textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  }

  function bindEvents() {
    $("#d-backdrop").addEventListener("click", closeModals);
    $$("[data-close-modal]").forEach((b) => b.addEventListener("click", closeModals));

    $$("#d-mobile-tabs .dm-tab").forEach((b) => {
      b.addEventListener("click", () => setMobilePane(b.dataset.pane));
    });

    $$("#d-ledger-tabs .d-subtab").forEach((b) => {
      b.addEventListener("click", () => {
        $$("#d-ledger-tabs .d-subtab").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        $$(".ltab-pane").forEach((p) => p.classList.add("hidden"));
        $(`#ltab-${b.dataset.ltab}`).classList.remove("hidden");
        if (b.dataset.ltab === "journal" && state.eqChart) {
          const w = $("#d-eq-chart").clientWidth;
          if (w > 0) state.eqChart.applyOptions({ width: w });
        }
      });
    });

    // Mode switch
    $$("#d-mode-seg .mode-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await api("/api/v1/desk/settings", { method: "PATCH", body: JSON.stringify({ execution_mode: b.dataset.mode }) });
          toast(`执行通道已切至：${b.textContent}`);
          await loadOverview();
        } catch (err) {
          toast(err.message);
        }
      });
    });

    // Kill Switch toggle
    $("#btn-d-kill").addEventListener("click", async () => {
      if (!state.overview) return;
      const next = !state.overview.settings.kill_switch;
      try {
        await api("/api/v1/desk/settings", { method: "PATCH", body: JSON.stringify({ kill_switch: next }) });
        toast(next ? "🛑 全局急停总闸已开启，新买入已冻结" : "🛡️ 急停总闸已解除");
        await loadOverview();
      } catch (err) {
        toast(err.message);
      }
    });

    // Immediate trigger scan
    $("#btn-d-eval").addEventListener("click", async () => {
      const btn = $("#btn-d-eval");
      btn.disabled = true;
      try {
        const res = await api("/api/v1/desk/evaluate?use_live=1", { method: "POST" });
        toast(`扫描完成（${res.scanned} 个活跃剧本），触发 ${res.triggered_count} 条条件单`);
        await loadOverview();
        if (state.selectedCode) await selectAsset(state.selectedCode, false);
      } catch (err) {
        toast(err.message);
      } finally {
        btn.disabled = false;
      }
    });

    // Portfolio Rebalance Diff preview
    $("#btn-d-rebal").addEventListener("click", async () => {
      openModal("#modal-rebal");
      const body = $("#rebal-body");
      body.innerHTML = `<div class="d-empty">正在检查单票上限、单行业 ≤25% 与保守 60 分缓冲区…</div>`;
      try {
        const r = await api("/api/v1/desk/rebalance-preview");
        const secHtml = (r.sector_weights || []).length
          ? r.sector_weights.map((s) => `<span class="d-badge ${s.weight_pct > 25 ? "d-badge-red" : "d-badge-blue"}" style="margin:2px;">${esc(s.sector)} ${s.weight_pct}%</span>`).join("")
          : `<span class="d-muted">当前空仓</span>`;
        const warnHtml = (r.warnings || []).length
          ? r.warnings.map((w) => `<div class="d-alert-banner" style="margin-bottom:6px;">⚠️ ${esc(w)}</div>`).join("")
          : `<div style="background:#ECFDF5;color:#065F46;padding:8px 10px;border-radius:8px;margin-bottom:8px;font-weight:600;">✅ 行业分散、总仓位与回撤指标全部绿灯！</div>`;
        const actHtml = (r.actions || []).length
          ? r.actions.map((a) => `<div class="jrn-card" style="margin-bottom:6px;"><b>${esc(a.name)} (${esc(a.ts_code)})</b> · <span class="d-badge d-badge-amber">${esc(a.action)} ${a.shares}股</span><div class="d-muted" style="margin-top:3px;">${esc(a.reason)}</div></div>`).join("")
          : `<div class="d-muted">当前持仓均在健康缓冲区内，无需机械调仓。</div>`;
        body.innerHTML = `${warnHtml}<div class="f-lbl">行业/类别暴露分布</div><div style="margin-bottom:10px;">${secHtml}</div><div class="f-lbl">精确到 100 股的调仓建议</div>${actHtml}`;
      } catch (err) {
        body.innerHTML = `<div class="d-alert-banner">${esc(err.message)}</div>`;
      }
    });

    // Settings modal
    $("#btn-d-settings").addEventListener("click", () => {
      if (!state.overview) return;
      const c = state.overview.settings;
      $("#set-risk-pct").value = c.risk_per_trade_pct;
      $("#set-max-single").value = c.max_single_pct;
      $("#set-max-total").value = c.max_total_pct;
      $("#set-max-day-buy").value = c.max_daily_buy_pct;
      $("#set-max-day-ord").value = c.max_daily_orders;
      $("#set-dd-lim").value = c.monthly_dd_limit_pct;
      $("#set-notify-wx").checked = Boolean(c.notify_wechat);
      openModal("#modal-settings");
    });

    $("#btn-set-save").addEventListener("click", async () => {
      try {
        await api("/api/v1/desk/settings", {
          method: "PATCH",
          body: JSON.stringify({
            risk_per_trade_pct: Number($("#set-risk-pct").value),
            max_single_pct: Number($("#set-max-single").value),
            max_total_pct: Number($("#set-max-total").value),
            max_daily_buy_pct: Number($("#set-max-day-buy").value),
            max_daily_orders: Number($("#set-max-day-ord").value),
            monthly_dd_limit_pct: Number($("#set-dd-lim").value),
            notify_wechat: $("#set-notify-wx").checked,
          }),
        });
        closeModals();
        toast("风控参数已保存");
        await loadOverview();
        await runSizeCalc(false);
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-set-reset").addEventListener("click", async () => {
      const cap = Number($("#set-reset-cash").value || 200000);
      if (!window.confirm(`确定清空当前模拟持仓与委托，并将模拟本金重置为 ¥${cap.toLocaleString()} 吗？（波段观察池剧本会保留）`)) return;
      try {
        await api("/api/v1/desk/reset", { method: "POST", body: JSON.stringify({ initial_cash: cap }) });
        closeModals();
        toast("模拟资金账本已重置");
        await loadOverview();
        if (state.selectedCode) await selectAsset(state.selectedCode, false);
      } catch (err) {
        toast(err.message);
      }
    });

    // Search & quick ETFs
    let srTimer = null;
    $("#d-search-input").addEventListener("input", () => {
      clearTimeout(srTimer);
      const q = $("#d-search-input").value.trim();
      const drop = $("#d-search-drop");
      if (!q) { drop.classList.add("hidden"); return; }
      srTimer = setTimeout(async () => {
        try {
          const res = await api(`/api/v1/desk/search?q=${encodeURIComponent(q)}&limit=14`);
          const items = res.items || [];
          if (!items.length) {
            drop.innerHTML = `<div class="d-empty">未找到匹配标的</div>`;
          } else {
            drop.innerHTML = items
              .map((it) => `
                <div class="sr-item" data-pick="${esc(it.ts_code)}">
                  <div><b>${esc(it.name)}</b> <span class="d-muted">${esc(it.ts_code)}</span></div>
                  <span class="d-badge ${it.asset_type === "etf" ? "d-badge-blue" : ""}">${esc(it.industry)}</span>
                </div>
              `)
              .join("");
            drop.querySelectorAll("[data-pick]").forEach((row) => {
              row.addEventListener("click", () => {
                drop.classList.add("hidden");
                $("#d-search-input").value = "";
                selectAsset(row.dataset.pick);
                setMobilePane("chart");
              });
            });
          }
          drop.classList.remove("hidden");
        } catch {
          drop.classList.add("hidden");
        }
      }, 180);
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".d-search-wrap")) $("#d-search-drop").classList.add("hidden");
    });

    $$("#d-etf-quick [data-quick-code]").forEach((b) => {
      b.addEventListener("click", () => { selectAsset(b.dataset.quickCode); setMobilePane("chart"); });
    });
    $("#d-etf-quick [data-quick-etf]").addEventListener("click", () => {
      $("#d-etf-drawer").classList.toggle("hidden");
    });

    // Asset buttons
    $("#btn-a-refresh").addEventListener("click", () => { if (state.selectedCode) selectAsset(state.selectedCode, true); });
    $("#btn-a-buy").addEventListener("click", () => openManualModal("BUY"));
    $("#btn-a-sell").addEventListener("click", () => {
      const av = (state.assetDetail && state.assetDetail.position && state.assetDetail.position.available_shares) || 0;
      openManualModal("SELL", state.selectedCode, av);
    });

    $("#btn-man-submit").addEventListener("click", async () => {
      const code = $("#modal-manual").dataset.code;
      try {
        const res = await api("/api/v1/desk/orders/manual", {
          method: "POST",
          body: JSON.stringify({
            ts_code: code,
            side: $("#man-side").value,
            shares: Number($("#man-shares").value),
            limit_price: Number($("#man-price").value || 0),
            note: $("#man-note").value.trim(),
          }),
        });
        closeModals();
        toast(`订单已提交（${res.order.status}）：${res.order.name} ${res.order.side} ${res.order.shares}股`);
        await loadOverview();
        await selectAsset(code, false);
      } catch (err) {
        toast(err.message);
      }
    });

    // Playbook price inputs live-update K-line lines!
    ["#pb-entry-low", "#pb-entry-high", "#pb-entry-mode", "#pb-stop-loss", "#pb-tp1", "#pb-tp2", "#pb-tr-act", "#pb-tr-pb"].forEach((sel) => {
      $(sel).addEventListener("input", () => {
        syncPlaybookPriceLines();
      });
    });

    $("#btn-fill-suggest").addEventListener("click", () => {
      if (!state.assetDetail || !state.assetDetail.technicals.suggested_plan) return;
      const s = state.assetDetail.technicals.suggested_plan;
      $("#pb-entry-low").value = s.entry_low || "";
      $("#pb-entry-high").value = s.entry_high || "";
      $("#pb-stop-loss").value = s.stop_loss || "";
      $("#pb-tp1").value = s.tp1_price || "";
      $("#pb-tp2").value = s.tp2_price || "";
      $("#pb-tr-act").value = s.trailing_activate_pct || 10;
      $("#pb-tr-pb").value = s.trailing_pullback_pct || 4;
      syncPlaybookPriceLines();
      runSizeCalc(true);
    });

    $("#btn-calc-size").addEventListener("click", () => runSizeCalc(true));

    $("#btn-pb-save").addEventListener("click", async () => {
      if (!state.selectedCode) return;
      try {
        await api("/api/v1/desk/playbooks", {
          method: "POST",
          body: JSON.stringify({
            ts_code: state.selectedCode,
            name: (state.assetDetail && state.assetDetail.asset.name) || state.selectedCode,
            thesis: $("#pb-thesis").value.trim(),
            invalidation: $("#pb-invalid").value.trim(),
            active: $("#pb-active").checked,
            entry_mode: $("#pb-entry-mode").value,
            entry_low: Number($("#pb-entry-low").value || 0),
            entry_high: Number($("#pb-entry-high").value || 0),
            tranches: Number($("#pb-tranches").value || 2),
            planned_shares: Number($("#pb-shares").value || 0),
            stop_loss: Number($("#pb-stop-loss").value || 0),
            confirm_close_stop: $("#pb-confirm-close").checked,
            tp1_price: Number($("#pb-tp1").value || 0),
            tp1_sell_pct: Number($("#pb-tp1-pct").value || 50),
            tp2_price: Number($("#pb-tp2").value || 0),
            trailing_activate_pct: Number($("#pb-tr-act").value || 10),
            trailing_pullback_pct: Number($("#pb-tr-pb").value || 4),
          }),
        });
        toast("波段剧本已保存并同步到后台盯盘");
        await loadOverview();
        syncPlaybookPriceLines();
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-pb-del").addEventListener("click", async () => {
      if (!state.selectedCode) return;
      if (!window.confirm(`确认从波段观察池移除 ${state.selectedCode} 的剧本吗？`)) return;
      try {
        await api(`/api/v1/desk/playbooks/${encodeURIComponent(state.selectedCode)}`, { method: "DELETE" });
        toast("已移出波段池");
        await loadOverview();
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-ai-critique").addEventListener("click", async () => {
      if (!state.selectedCode) return;
      const out = $("#d-ai-critique-out");
      out.classList.remove("hidden");
      out.textContent = "DeepSeek 正在以反方风控视角审视你的逻辑与止损空间…";
      const btn = $("#btn-ai-critique");
      btn.disabled = true;
      try {
        const res = await api("/api/v1/desk/ai/critique", {
          method: "POST",
          body: JSON.stringify({
            ts_code: state.selectedCode,
            thesis: $("#pb-thesis").value.trim(),
            invalidation: $("#pb-invalid").value.trim(),
            entry_price: Number($("#pb-entry-high").value || $("#pb-entry-low").value || 0),
            stop_loss: Number($("#pb-stop-loss").value || 0),
            tp1_price: Number($("#pb-tp1").value || 0),
          }),
        });
        out.textContent = res.answer;
      } catch (err) {
        out.textContent = err.message;
      } finally {
        btn.disabled = false;
      }
    });

    // 7-Year Backtest UI bindings
    $$("#bt-mode-seg .mode-btn").forEach((b) => {
      b.addEventListener("click", () => {
        $$("#bt-mode-seg .mode-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.btMode = b.dataset.btmode;
        $("#bt-single-cfg").classList.toggle("hidden", state.btMode !== "single");
        $("#bt-basket-cfg").classList.toggle("hidden", state.btMode !== "basket");
      });
    });
    $("#btn-bt-load-default-basket").addEventListener("click", () => {
      const def = (state.overview && state.overview.default_basket) || [];
      state.btBasket = def.map((x) => ({ ...x }));
      renderBasketRows();
      toast(`已载入 ${state.btBasket.length} 只低波互补 ETF 示范池`);
    });
    $("#btn-bt-load-playbooks").addEventListener("click", () => {
      const pbs = (state.overview && state.overview.playbooks) || [];
      if (!pbs.length) { toast("左侧波段池暂无剧本"); return; }
      state.btBasket = pbs.slice(0, 12).map((p) => ({
        ts_code: p.ts_code, name: p.name, ma_window: 20, band_mode: "pct", lower_val: 3.0, upper_val: 3.5, stop_loss_pct: 8.0, max_weight_pct: Math.round(100 / Math.max(1, Math.min(pbs.length, 10))),
      }));
      renderBasketRows();
      toast(`已从波段池导入 ${state.btBasket.length} 只标的`);
    });
    $("#btn-bt-add-current").addEventListener("click", () => {
      if (!state.selectedCode) return;
      if (state.btBasket.some((x) => x.ts_code === state.selectedCode)) {
        toast(`${state.selectedCode} 已在组合回测票池中`);
        return;
      }
      state.btBasket.push({
        ts_code: state.selectedCode,
        name: (state.assetDetail && state.assetDetail.asset.name) || state.selectedCode,
        ma_window: Number($("#bt-ma").value || 20),
        band_mode: "pct",
        lower_val: Number($("#bt-lower").value || 3.0),
        upper_val: Number($("#bt-upper").value || 3.5),
        stop_loss_pct: Number($("#bt-stop").value || 8.0),
        max_weight_pct: 18,
      });
      renderBasketRows();
    });
    $("#btn-run-swing-bt").addEventListener("click", runSwingBacktest);
    $$("#bt-ai-chips .d-chip").forEach((b) => {
      b.addEventListener("click", () => askBacktestAI(b.dataset.btq));
    });
    $("#btn-bt-ai-ask").addEventListener("click", () => askBacktestAI());
    $("#bt-ai-input").addEventListener("keydown", (e) => { if (e.key === "Enter") askBacktestAI(); });
  }

  function startDeskPoll() {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      if (document.visibilityState !== "visible") return;
      if (!state.overview || !state.overview.is_trading_session) return;
      try {
        await loadOverview();
      } catch { /* silent */ }
    }, 15000);
  }

  document.addEventListener("DOMContentLoaded", async () => {
    bindEvents();
    try {
      await loadOverview();
      startDeskPoll();
    } catch (err) {
      toast(err.message);
    }
  });
})();
