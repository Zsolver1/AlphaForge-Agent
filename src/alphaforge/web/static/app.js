/* AlphaForge-Agent Modern Fintech SPA — Zero-Build, Native TradingView K-Line, Light/Dark Tokens */

(() => {
  "use strict";

  const state = {
    bootstrap: null,
    asOf: "",
    revealH: 10,
    lookback: 60,
    selectedCode: "",
    style: "defensive_value",
    topK: 5,
    crowd: 0.15,
    mmr: 0.72,
    anchor: "",
    improveDim: "auto",
    watchlist: [],
    lastDetail: null,
    lastRec: null,
    lastDigest: null,
    poolState: null,
    poolRevision: 1,
    nBuiltinActive: 6,
    nCustomActive: 0,
    lastPreview: null,
    replays: [],
    activeTab: "workspace",
    loadedTabs: { workspace: true, backtest: false, experience: false, replay: false },
    theme: localStorage.getItem("af_theme") || "light",
    llm: loadLlmConfig(),
    authToken: sessionStorage.getItem("af_auth_token") || "",
    klineChart: null,
    klineResizeObserver: null,
  };

  function loadLlmConfig() {
    try {
      const saved = JSON.parse(localStorage.getItem("af_llm_cfg") || "{}");
      // Migrate any legacy apiKey out of localStorage into ephemeral sessionStorage
      if (saved.apiKey) {
        if (!sessionStorage.getItem("af_llm_key")) {
          sessionStorage.setItem("af_llm_key", String(saved.apiKey));
        }
        delete saved.apiKey;
        localStorage.setItem("af_llm_cfg", JSON.stringify(saved));
      }
      return {
        enabled: Boolean(saved.enabled),
        apiMode: saved.apiMode || "auto",
        baseUrl: saved.baseUrl || "http://127.0.0.1:8000/v1",
        model: saved.model || "Qwen/Qwen3.5-4B",
        apiKey: sessionStorage.getItem("af_llm_key") || "",
      };
    } catch {
      return { enabled: false, apiMode: "auto", baseUrl: "http://127.0.0.1:8000/v1", model: "Qwen/Qwen3.5-4B", apiKey: "" };
    }
  }

  function saveLlmConfig() {
    // Never persist raw API keys in localStorage; keep secrets in sessionStorage only
    const nonSecret = {
      enabled: state.llm.enabled,
      apiMode: state.llm.apiMode,
      baseUrl: state.llm.baseUrl,
      model: state.llm.model,
    };
    localStorage.setItem("af_llm_cfg", JSON.stringify(nonSecret));
    if (state.llm.apiKey) {
      sessionStorage.setItem("af_llm_key", state.llm.apiKey);
    } else {
      sessionStorage.removeItem("af_llm_key");
    }
    if (state.authToken) {
      sessionStorage.setItem("af_auth_token", state.authToken);
    } else {
      sessionStorage.removeItem("af_auth_token");
    }
    const dot = $("#ai-status-dot");
    dot.classList.toggle("on", state.llm.enabled);
    dot.classList.toggle("off", !state.llm.enabled);
  }

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtDate(d) {
    const s = String(d || "");
    return s.length === 8 ? `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6)}` : s;
  }

  function fmtNum(v, digits = 2, suffix = "") {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
    return `${Number(v).toFixed(digits)}${suffix}`;
  }

  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
    const n = Number(v);
    return `${n >= 0 ? "+" : ""}${n.toFixed(2)}%`;
  }

  function pctClass(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "flat";
    const n = Number(v);
    return n > 0.005 ? "up" : n < -0.005 ? "down" : "flat";
  }

  function fmtAmountK(val) {
    if (val === null || val === undefined || val <= 0) return "--";
    if (val >= 1e5) return `${(val / 1e5).toFixed(2)}亿`;
    return `${Math.round(val / 10).toLocaleString()}万`;
  }

  function fmtMvWan(val) {
    if (val === null || val === undefined || val <= 0) return "--";
    const yi = val / 1e4;
    if (yi >= 1000) return `${Math.round(yi).toLocaleString()}亿`;
    if (yi >= 1) return `${yi.toFixed(1)}亿`;
    return `${Math.round(val).toLocaleString()}万`;
  }

  function fmtPe(val) {
    if (val === null || val === undefined) return "--";
    if (val < 0) return "亏损";
    if (val > 999) return ">999";
    return Number(val).toFixed(1);
  }

  let toastTimer = null;
  function showToast(msg) {
    const el = $("#toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 2400);
  }

  async function api(url, opts = {}) {
    const headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
    if (state.authToken) {
      headers.Authorization = `Bearer ${state.authToken}`;
    }
    const res = await fetch(url, {
      credentials: "same-origin",
      ...opts,
      headers,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(data.detail || `请求失败 (${res.status})`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function updatePoolBadges(rev, nBuiltin, nCustom) {
    if (rev !== undefined && rev !== null) state.poolRevision = Number(rev);
    if (nBuiltin !== undefined && nBuiltin !== null) state.nBuiltinActive = Number(nBuiltin);
    if (nCustom !== undefined && nCustom !== null) state.nCustomActive = Number(nCustom);
    const total = state.nBuiltinActive + state.nCustomActive;
    const detailTxt =
      state.nCustomActive > 0
        ? `策略池 v${state.poolRevision} · ${state.nBuiltinActive}基础+${state.nCustomActive}自定义`
        : `策略池 v${state.poolRevision} · ${total}基础因子`;
    const shortTxt =
      state.nCustomActive > 0
        ? `v${state.poolRevision} · ${state.nBuiltinActive}+${state.nCustomActive}`
        : `v${state.poolRevision} · ${total}因子`;
    const elDiag = $("#diag-pool-badge");
    if (elDiag) elDiag.textContent = detailTxt;
    const elRec = $("#rec-pool-badge");
    if (elRec) elRec.textContent = shortTxt;
    const elBt = $("#bt-pool-rev-pill");
    if (elBt) elBt.textContent = `策略池 v${state.poolRevision} · ${total} 活跃（${state.nBuiltinActive} 基础 + ${state.nCustomActive} 自定义）`;
  }

  function jumpToFactorPool() {
    document.querySelector('.nav-btn[data-tab="backtest"]').click();
    loadFactors();
    setTimeout(() => {
      const el = $("#factor-pool-panel");
      if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 80);
  }

  /* ---------------- Theme Management ---------------- */
  function applyTheme(theme) {
    state.theme = theme === "dark" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", state.theme);
    localStorage.setItem("af_theme", state.theme);
    $("#icon-sun").classList.toggle("hidden", state.theme === "dark");
    $("#icon-moon").classList.toggle("hidden", state.theme !== "dark");
    if (state.lastDetail) renderKlineChart(state.lastDetail.bars);
  }

  /* ---------------- Topbar, Popovers, Drawers, Modals ---------------- */
  function closeAllPopovers() {
    $$(".popover-panel").forEach((p) => p.classList.add("hidden"));
  }

  function openDrawer(id) {
    closeAllPopovers();
    $("#drawer-backdrop").classList.remove("hidden");
    $$(".drawer").forEach((d) => d.classList.add("hidden"));
    $(id).classList.remove("hidden");
  }

  function closeDrawers() {
    $("#drawer-backdrop").classList.add("hidden");
    $$(".drawer").forEach((d) => d.classList.add("hidden"));
    $("#right-rail").classList.remove("open");
  }

  function openModal(id) {
    closeAllPopovers();
    $(id).classList.remove("hidden");
  }

  function closeModals() {
    $$(".modal").forEach((m) => m.classList.add("hidden"));
  }

  function updateDateButtonLabel() {
    const shortD = state.asOf.length === 8 ? `${state.asOf.slice(4, 6)}-${state.asOf.slice(6)}` : state.asOf;
    const revTxt = state.revealH > 0 ? ` · 验${state.revealH}日` : " · 盲测";
    $("#date-btn-label").textContent = `${shortD}${revTxt}`;
  }

  /* ---------------- Market Pulse & Sector Movers ---------------- */
  async function loadMarketOverview() {
    const data = await api(`/api/v1/market/overview?as_of=${encodeURIComponent(state.asOf)}`);
    const total = Math.max(1, data.n_up + data.n_flat + data.n_down);
    const upW = (data.n_up / total) * 100;
    const flatW = (data.n_flat / total) * 100;
    const downW = Math.max(0, 100 - upW - flatW);

    $("#market-breadth").innerHTML = `
      <span class="muted">${esc(data.as_of_formatted)} 盘面</span>
      <span><b class="up">涨 ${data.n_up}</b> <span class="flat">平 ${data.n_flat}</span> <b class="down">跌 ${data.n_down}</b></span>
      <span class="breadth-track">
        <span style="width:${upW.toFixed(1)}%;background:var(--up);"></span>
        <span style="width:${flatW.toFixed(1)}%;background:var(--border);"></span>
        <span style="width:${downW.toFixed(1)}%;background:var(--down);"></span>
      </span>
      <span>中位 <b class="${pctClass(data.median_pct)}">${fmtPct(data.median_pct)}</b></span>
      <span class="muted">涨停 ${data.n_limit_up} · 跌停 ${data.n_limit_down}</span>
    `;

    const topChips = (data.top_sectors || [])
      .slice(0, 3)
      .map(
        (s) =>
          `<button class="sector-chip up-chip" data-leader="${esc(s.leader_code)}" title="领涨龙头：${esc(s.leader_name)} (${fmtPct(s.leader_pct)}) · 点击查看龙头">领涨 ${esc(s.industry)} ${fmtPct(s.avg_pct)}</button>`
      )
      .join("");
    const botChips = (data.bottom_sectors || [])
      .slice(0, 2)
      .map(
        (s) =>
          `<button class="sector-chip down-chip" data-leader="${esc(s.leader_code)}" title="板块较强股：${esc(s.leader_name)} (${fmtPct(s.leader_pct)}) · 点击查看">领跌 ${esc(s.industry)} ${fmtPct(s.avg_pct)}</button>`
      )
      .join("");
    $("#sector-strip").innerHTML = topChips + botChips;
    $$("#sector-strip .sector-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const code = btn.dataset.leader;
        if (code) {
          selectStock(code);
          showToast(`已切换至该板块代表股 ${code}`);
        }
      });
    });
  }

  /* ---------------- Watchlist & Pinyin Search ---------------- */
  async function loadWatchlist() {
    const data = await api(`/api/v1/watchlist?as_of=${encodeURIComponent(state.asOf)}`);
    state.watchlist = data.items || [];
    if (!state.selectedCode && state.watchlist.length) {
      state.selectedCode = state.watchlist[0].ts_code;
    }
    renderWatchlist();
  }

  function renderWatchlist() {
    const box = $("#watchlist-list");
    if (!state.watchlist.length) {
      box.innerHTML = `<div class="muted" style="padding:14px;text-align:center;">暂无自选股，可搜索或批量导入</div>`;
      return;
    }
    box.innerHTML = state.watchlist
      .map((item) => {
        const active = item.ts_code === state.selectedCode ? "active" : "";
        const cls = pctClass(item.pct_chg);
        return `
          <div class="wl-row ${active}" data-code="${esc(item.ts_code)}">
            <div>
              <div class="wl-name">${esc(item.name)}</div>
              <div class="wl-code">${esc(item.ts_code)}</div>
            </div>
            <div class="wl-right-group">
              <div class="wl-right">
                <div class="wl-price">${fmtNum(item.close)}</div>
                <div class="wl-pct ${cls}">${fmtPct(item.pct_chg)}</div>
              </div>
              <button class="wl-del" data-del="${esc(item.ts_code)}" title="移出自选">×</button>
            </div>
          </div>
        `;
      })
      .join("");

    $$("#watchlist-list .wl-row").forEach((row) => {
      row.addEventListener("click", (e) => {
        if (e.target.closest(".wl-del")) return;
        selectStock(row.dataset.code);
      });
    });
    $$("#watchlist-list .wl-del").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const code = btn.dataset.del;
        const res = await api(`/api/v1/watchlist/${encodeURIComponent(code)}?as_of=${encodeURIComponent(state.asOf)}`, {
          method: "DELETE",
        });
        state.watchlist = res.items || [];
        renderWatchlist();
        syncStarButton();
        showToast(`已将 ${code} 移出自选`);
      });
    });
  }

  function syncStarButton() {
    const inWl = state.watchlist.some((w) => w.ts_code === state.selectedCode);
    const btn = $("#btn-star-current");
    btn.textContent = inWl ? "★ 已自选" : "☆ 加自选";
    btn.classList.toggle("btn-starred", inWl);
    btn.classList.toggle("btn-secondary", !inWl);
    btn.classList.remove("btn-primary");
  }

  async function toggleWatchlist(code) {
    const res = await api(`/api/v1/watchlist/toggle?as_of=${encodeURIComponent(state.asOf)}`, {
      method: "POST",
      body: JSON.stringify({ ts_code: code }),
    });
    state.watchlist = res.items || [];
    renderWatchlist();
    syncStarButton();
    if (state.lastRec) renderRecommendations(state.lastRec);
    showToast(res.in_watchlist ? `已加入自选：${res.ts_code}` : `已移出自选：${res.ts_code}`);
  }

  let searchDebounce = null;
  function bindLiveSearch(inputEl, dropdownEl, onPick) {
    inputEl.addEventListener("input", () => {
      clearTimeout(searchDebounce);
      const q = inputEl.value.trim();
      if (!q && dropdownEl.id === "rail-search-dropdown") {
        dropdownEl.classList.add("hidden");
        return;
      }
      searchDebounce = setTimeout(async () => {
        const res = await api(`/api/v1/stocks/search?q=${encodeURIComponent(q)}&as_of=${encodeURIComponent(state.asOf)}&limit=10`);
        const items = res.items || [];
        if (!items.length) {
          dropdownEl.innerHTML = `<div class="muted" style="padding:10px;text-align:center;font-size:12px;">未匹配到股票，可尝试代码、中文名或拼音首字母（如 gzmt）</div>`;
        } else {
          dropdownEl.innerHTML = items
            .map(
              (it) => `
              <div class="search-item" data-code="${esc(it.ts_code)}">
                <div>
                  <b>${esc(it.name)}</b> <span class="muted" style="font-size:11.5px;">${esc(it.ts_code)}</span>
                  <span class="pill pill-slate" style="margin-left:4px;">${esc(it.industry)}</span>
                </div>
                <div style="display:flex;align-items:center;gap:8px;">
                  <span class="${pctClass(it.pct_chg)}" style="font-weight:600;font-size:12px;">${fmtNum(it.close)} (${fmtPct(it.pct_chg)})</span>
                  <button class="micro-btn" data-add-wl="${esc(it.ts_code)}" title="加入自选">+</button>
                </div>
              </div>
            `
            )
            .join("");
        }
        dropdownEl.classList.remove("hidden");
        dropdownEl.querySelectorAll(".search-item").forEach((el) => {
          el.addEventListener("click", (ev) => {
            if (ev.target.closest("[data-add-wl]")) return;
            onPick(el.dataset.code);
          });
        });
        dropdownEl.querySelectorAll("[data-add-wl]").forEach((btn) => {
          btn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            toggleWatchlist(btn.dataset.addWl);
          });
        });
      }, 120);
    });
  }

  /* ---------------- Stock Detail, K-Line & Discipline Checklist ---------------- */
  async function selectStock(code) {
    if (!code) return;
    state.selectedCode = code;
    renderWatchlist();
    if (state.lastRec) renderRecommendations(state.lastRec);

    try {
      const detail = await api(
        `/api/v1/stocks/${encodeURIComponent(code)}/detail?as_of=${encodeURIComponent(state.asOf)}&reveal_h=${state.revealH}&lookback=${state.lookback}`
      );
      state.lastDetail = detail;
      updatePoolBadges(detail.pool_revision, detail.n_builtin_active, detail.n_custom_active);
      renderStockDetail(detail);
    } catch (err) {
      showToast(err.message);
    }
  }

  function renderStockDetail(detail) {
    const q = detail.quote;
    const d = detail.diagnosis;
    $("#q-name").textContent = q.name;
    $("#q-code").textContent = q.ts_code;
    $("#q-industry").textContent = q.industry;

    const gradeEl = $("#q-grade-badge");
    const gradeCls =
      d.grade_code === "strong" ? "pill-up" : d.grade_code === "good" ? "pill-warn" : d.grade_code === "weak" ? "pill-down" : "pill-slate";
    gradeEl.className = `pill ${gradeCls}`;
    gradeEl.textContent = `${d.grade_label} · ${d.score}分`;

    $("#q-risk-badges").innerHTML = (d.risk_flags || [])
      .map((rf) => `<span class="pill pill-warn" title="${esc(rf.tip)}">⚠ ${esc(rf.label)}</span>`)
      .join("");

    syncStarButton();

    const cls = pctClass(q.pct_chg);
    $("#q-close").className = `price-big ${cls}`;
    $("#q-close").textContent = fmtNum(q.close);
    $("#q-delta").className = `price-delta ${cls}`;
    const chgSign = q.change !== null && q.change >= 0 ? "+" : "";
    $("#q-delta").textContent = `${q.change !== null ? chgSign + Number(q.change).toFixed(2) : "--"}  ${fmtPct(q.pct_chg)}`;

    const metrics = [
      { l: "今开", v: fmtNum(q.open), c: "" },
      { l: "最高", v: fmtNum(q.high), c: "up" },
      { l: "最低", v: fmtNum(q.low), c: "down" },
      { l: "成交额", v: fmtAmountK(q.amount_k), c: "" },
      { l: "换手率", v: fmtNum(q.turnover, 2, "%"), c: "" },
      { l: "市盈率 PE", v: fmtPe(q.pe_ttm), c: "" },
      { l: "股息率", v: fmtNum(q.dv_ttm, 2, "%"), c: "" },
      { l: "总市值", v: fmtMvWan(q.total_mv_wan), c: "" },
    ];
    $("#q-metrics-grid").innerHTML = metrics
      .map((m) => `<div><div class="qm-lbl">${m.l}</div><div class="qm-val ${m.c}">${m.v}</div></div>`)
      .join("");

    renderKlineChart(detail.bars);
    renderChecklist(detail.checklist);
    renderDiagnosis(q, d);
  }

  function renderKlineChart(bars) {
    const container = $("#kline-chart");
    if (state.klineResizeObserver) {
      state.klineResizeObserver.disconnect();
      state.klineResizeObserver = null;
    }
    if (state.klineChart) {
      state.klineChart.remove();
      state.klineChart = null;
    }
    container.innerHTML = "";

    if (!bars || !bars.length) {
      container.innerHTML = `<div class="muted" style="padding:32px;text-align:center;">暂无 K 线行情数据</div>`;
      return;
    }

    const cs = getComputedStyle(document.documentElement);
    const bg = cs.getPropertyValue("--bg-surface").trim();
    const text = cs.getPropertyValue("--text-muted").trim();
    const grid = cs.getPropertyValue("--border-subtle").trim();
    const border = cs.getPropertyValue("--border").trim();
    const upColor = cs.getPropertyValue("--up").trim();
    const downColor = cs.getPropertyValue("--down").trim();

    const updateReadout = (b) => {
      if (!b) return;
      $("#chart-readout").innerHTML = `
        <span><b>${esc(b.time)}</b></span>
        <span>开 <b>${fmtNum(b.open)}</b></span>
        <span>高 <b class="up">${fmtNum(b.high)}</b></span>
        <span>低 <b class="down">${fmtNum(b.low)}</b></span>
        <span>收 <b>${fmtNum(b.close)}</b></span>
        <span style="color:#F59E0B;">MA5 ${fmtNum(b.ma5)}</span>
        <span style="color:#8B5CF6;">MA10 ${fmtNum(b.ma10)}</span>
        <span style="color:#2563EB;">MA20 ${fmtNum(b.ma20)}</span>
      `;
    };
    updateReadout(bars[bars.length - 1]);

    if (!window.LightweightCharts) {
      container.innerHTML = `<div class="muted" style="padding:32px;text-align:center;">K 线组件加载中，请刷新重试</div>`;
      return;
    }

    const chart = window.LightweightCharts.createChart(container, {
      width: container.clientWidth || 680,
      height: 310,
      layout: { background: { color: bg }, textColor: text, fontSize: 11 },
      grid: { vertLines: { visible: false }, horzLines: { color: grid } },
      rightPriceScale: { borderColor: border, scaleMargins: { top: 0.09, bottom: 0.24 } },
      timeScale: { borderColor: border, timeVisible: false, fixLeftEdge: true, fixRightEdge: true, rightOffset: 2 },
      crosshair: { mode: window.LightweightCharts.CrosshairMode.Normal },
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor,
      downColor,
      borderUpColor: upColor,
      borderDownColor: downColor,
      wickUpColor: upColor,
      wickDownColor: downColor,
    });
    candleSeries.setData(bars.map((b) => ({ time: b.time, open: b.open, high: b.high, low: b.low, close: b.close })));

    const volSeries = chart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "",
    });
    volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.78, bottom: 0 } });
    volSeries.setData(
      bars.map((b) => ({
        time: b.time,
        value: b.volume,
        color: b.close >= b.open ? "rgba(229,57,53,0.34)" : "rgba(0,168,84,0.34)",
      }))
    );

    const addMa = (key, color) => {
      const s = chart.addLineSeries({ color, lineWidth: 1.4, priceLineVisible: false, lastValueVisible: false });
      s.setData(bars.filter((b) => b[key] !== null).map((b) => ({ time: b.time, value: b[key] })));
    };
    addMa("ma5", "#F59E0B");
    addMa("ma10", "#8B5CF6");
    addMa("ma20", "#2563EB");

    chart.timeScale().fitContent();

    const barByTime = new Map(bars.map((b) => [b.time, b]));
    chart.subscribeCrosshairMove((param) => {
      if (!param || !param.time) {
        updateReadout(bars[bars.length - 1]);
        return;
      }
      const key = typeof param.time === "string" ? param.time : `${param.time.year}-${String(param.time.month).padStart(2, "0")}-${String(param.time.day).padStart(2, "0")}`;
      const match = barByTime.get(key);
      if (match) updateReadout(match);
    });

    state.klineChart = chart;
    state.klineResizeObserver = new ResizeObserver(() => {
      if (state.klineChart && container.clientWidth > 0) {
        state.klineChart.applyOptions({ width: container.clientWidth });
      }
    });
    state.klineResizeObserver.observe(container);
  }

  function renderChecklist(items) {
    const passCount = (items || []).filter((i) => i.status === "pass").length;
    const failCount = (items || []).filter((i) => i.status === "fail").length;
    const pill = $("#checklist-summary-pill");
    pill.textContent = `满足 ${passCount} / ${(items || []).length}${failCount > 0 ? ` · 警惕 ${failCount}` : ""}`;
    pill.className = `pill ${failCount > 0 ? "pill-warn" : "pill-down"}`;

    $("#checklist-grid").innerHTML = (items || [])
      .map((it) => {
        const icon = it.status === "pass" ? "✓" : it.status === "fail" ? "✕" : it.status === "warn" ? "!" : "–";
        return `
          <div class="chk-tile" title="判断基准：${esc(it.threshold)}">
            <div class="chk-top">
              <span class="chk-name">${esc(it.name)}</span>
              <span class="chk-badge chk-${esc(it.status)}">${icon} ${esc(it.status_label)}</span>
            </div>
            <div class="chk-obs">${esc(it.observed)}</div>
            <div class="chk-note">${esc(it.note)}</div>
          </div>
        `;
      })
      .join("");
  }

  function renderDiagnosis(q, d) {
    $("#diag-score").textContent = Number(d.score).toFixed(1);
    $("#diag-rank-line").textContent = `全市场排名前 ${d.market_top_pct}% · ${q.industry}行业 第 ${d.industry_rank}/${d.industry_total} 名 · 可信区间 ${d.score_band[0]}~${d.score_band[1]} 分`;

    const left = Math.max(0, d.score_band[0]);
    const width = Math.max(2, Math.min(100, d.score_band[1]) - left);
    $("#diag-meter-band").style.left = `${left}%`;
    $("#diag-meter-band").style.width = `${width}%`;
    $("#diag-meter-dot").style.left = `${Math.max(2, Math.min(98, d.score))}%`;

    const tmEl = $("#diag-tm-banner");
    if (d.time_machine) {
      const tm = d.time_machine;
      tmEl.classList.remove("hidden", "tm-pos", "tm-neg");
      tmEl.classList.add(tm.excess_vs_market_pct >= 0 ? "tm-pos" : "tm-neg");
      tmEl.innerHTML = `
        <span><b>事后盲测（后 ${tm.horizon_days} 个交易日）</b> ${esc(tm.entry_date)} → ${esc(tm.exit_date)}</span>
        <span>个股 <b class="${pctClass(tm.stock_return_pct)}">${fmtPct(tm.stock_return_pct)}</b> · 相对大盘 <b class="${pctClass(tm.excess_vs_market_pct)}">${fmtPct(tm.excess_vs_market_pct)}</b> · 相对行业 <b class="${pctClass(tm.excess_vs_industry_pct)}">${fmtPct(tm.excess_vs_industry_pct)}</b></span>
      `;
    } else {
      tmEl.classList.add("hidden");
    }

    const pos = (d.contributions || []).filter((c) => c.signed_points > 0).slice(0, 3);
    const neg = (d.contributions || []).filter((c) => c.signed_points < 0).sort((a, b) => a.signed_points - b.signed_points).slice(0, 3);

    $("#diag-pos-list").innerHTML = pos.length
      ? pos.map((c) => `<div class="diag-item"><b class="up">+${c.signed_points.toFixed(1)}分 · ${esc(c.display_name)}</b><br><span class="muted">${esc(c.plain_note)}</span></div>`).join("")
      : `<div class="muted" style="font-size:12px;">暂无明显加分项</div>`;
    $("#diag-neg-list").innerHTML = neg.length
      ? neg.map((c) => `<div class="diag-item"><b class="down">${c.signed_points.toFixed(1)}分 · ${esc(c.display_name)}</b><br><span class="muted">${esc(c.plain_note)}</span></div>`).join("")
      : `<div class="muted" style="font-size:12px;">暂无明显扣分短板</div>`;

    const maxAbs = Math.max(5, ...(d.contributions || []).map((c) => Math.abs(c.signed_points)));
    $("#diag-factor-bars").innerHTML = (d.contributions || [])
      .map((c) => {
        const pts = Number(c.signed_points);
        const w = Math.min(48, (Math.abs(pts) / maxAbs) * 48);
        const barStyle =
          pts >= 0
            ? `left:50%;width:${w.toFixed(1)}%;background:var(--up);`
            : `left:${(50 - w).toFixed(1)}%;width:${w.toFixed(1)}%;background:var(--down);`;
        return `
          <div class="fbar-row">
            <span>${esc(c.display_name)}</span>
            <div class="fbar-track"><div class="fbar-center"></div><div class="fbar-fill" style="${barStyle}"></div></div>
            <span class="${pts >= 0 ? "up" : "down"}" style="text-align:right;font-weight:600;">${pts >= 0 ? "+" : ""}${pts.toFixed(1)}分</span>
          </div>
        `;
      })
      .join("");

    const btnUp = $("#btn-cgir-upgrade");
    btnUp.textContent = `找和「${q.name}」风格相近、但「${d.weak_dim_short}」更优的替代股 →`;
    btnUp.dataset.code = q.ts_code;
    btnUp.dataset.dim = d.weak_dim;
  }

  /* ---------------- Right Rail: Recommendations & Counterfactuals ---------------- */
  function buildRecPayload() {
    return {
      as_of_date: state.asOf,
      style: state.style,
      top_k: state.topK,
      crowding_penalty_alpha: state.crowd,
      mmr_lambda: state.mmr,
      anchor_symbol: state.anchor || null,
      improve_dim: state.improveDim || "auto",
      reveal_horizon: state.revealH,
    };
  }

  async function loadRecommendations() {
    try {
      const data = await api("/api/v1/recommendations", {
        method: "POST",
        body: JSON.stringify(buildRecPayload()),
      });
      state.lastRec = data;
      updatePoolBadges(data.pool_revision, data.n_builtin_active, data.n_custom_active);
      renderRecommendations(data);
    } catch (err) {
      showToast(err.message);
    }
  }

  function renderRecommendations(rec) {
    const exBadge =
      rec.portfolio_excess_return_pct !== null && rec.portfolio_excess_return_pct !== undefined
        ? `<span class="pill ${rec.portfolio_excess_return_pct >= 0 ? "pill-up" : "pill-down"}">后${state.revealH}日超额 ${fmtPct(rec.portfolio_excess_return_pct)}</span>`
        : "";
    $("#rec-health-row").innerHTML = `
      <span>${esc(rec.style_desc)}</span>
      <span style="display:flex;gap:5px;align-items:center;">
        <span class="pill pill-slate">${rec.industry_diversity}行业 · ${esc(rec.corr_health)} (${Number(rec.avg_pairwise_corr).toFixed(2)})</span>
        ${exBadge}
      </span>
    `;

    const ancBanner = $("#anchor-banner");
    if (rec.anchor_symbol) {
      ancBanner.classList.remove("hidden");
      $("#anchor-banner-text").innerHTML = `<b>同类升级</b>：参考 ${esc(rec.anchor_symbol)} · 补齐「${esc(rec.improve_dim_short)}」`;
    } else {
      ancBanner.classList.add("hidden");
    }

    const wlSet = new Set(state.watchlist.map((w) => w.ts_code));
    $("#rec-list").innerHTML = (rec.recommendations || [])
      .map((item) => {
        const isSel = item.ts_code === state.selectedCode;
        const rkCls = item.rank <= 3 ? `rank-num rank-${item.rank}` : "rank-num";
        const inWl = wlSet.has(item.ts_code);
        const cgirBadge =
          item.cgir_gain !== null && item.cgir_gain !== undefined
            ? `<span class="pill pill-blue">${esc(rec.improve_dim_short)} ${item.cgir_gain >= 0 ? "+" : ""}${Number(item.cgir_gain).toFixed(1)}%</span>`
            : "";
        const tmBadge =
          state.revealH > 0 && item.realized_excess_pct !== null && item.realized_excess_pct !== undefined
            ? `<span class="pill ${item.realized_excess_pct >= 0 ? "pill-up" : "pill-down"}">后${state.revealH}日 ${fmtPct(item.realized_excess_pct)}</span>`
            : "";
        const reasons = (item.reasons_cn || []).slice(0, 2).join(" · ") || "综合评分领先";
        const crowdDiff = Number(item.raw_score) - Number(item.debiased_score);
        const crowdNote = crowdDiff >= 0.3 ? `（高换手降温 -${crowdDiff.toFixed(1)}）` : "";

        return `
          <div class="rec-card ${isSel ? "active" : ""}" data-code="${esc(item.ts_code)}">
            <div class="rec-card-top">
              <div class="rec-left">
                <span class="${rkCls}">${item.rank}</span>
                <span class="rec-name">${esc(item.name)}</span>
                <span class="rec-code">${esc(item.ts_code)}</span>
                <span class="pill pill-slate">${esc(item.industry)}</span>
              </div>
              <div class="rec-right">
                <span style="font-weight:700;">¥${fmtNum(item.close_price)}</span>
                <span class="${pctClass(item.pct_chg)}" style="font-size:11.5px;font-weight:600;">${fmtPct(item.pct_chg)}</span>
                <span class="rec-score">${Number(item.debiased_score).toFixed(1)}分</span>
              </div>
            </div>
            <div class="rec-reasons">${esc(reasons)}${esc(crowdNote)}</div>
            <div class="rec-card-foot">
              <div style="display:flex;gap:4px;flex-wrap:wrap;">${cgirBadge}${tmBadge}${isSel ? '<span class="pill pill-blue">左侧正在查看</span>' : ""}</div>
              <div class="rec-foot-actions">
                <button class="micro-btn" data-anchor-code="${esc(item.ts_code)}">找替代</button>
                <button class="micro-btn" data-star-code="${esc(item.ts_code)}">${inWl ? "★" : "☆"}</button>
              </div>
            </div>
          </div>
        `;
      })
      .join("");

    $$("#rec-list .rec-card").forEach((card) => {
      card.addEventListener("click", (e) => {
        if (e.target.closest("button")) return;
        selectStock(card.dataset.code);
      });
    });
    $$("#rec-list [data-anchor-code]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.anchor = btn.dataset.anchorCode;
        state.improveDim = "auto";
        $("#select-improve-dim").value = "auto";
        loadRecommendations();
      });
    });
    $$("#rec-list [data-star-code]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleWatchlist(btn.dataset.starCode);
      });
    });

    // Channel audit table + grounded pitch
    const audits = rec.channel_audits || [];
    $("#channel-audit-wrap").innerHTML = audits.length
      ? `<table class="data-table"><thead><tr><th>通道</th><th>计划</th><th>填入</th><th>独有</th><th>进榜</th></tr></thead><tbody>${audits
          .map((a) => `<tr><td>${esc(a.channel_cn)}</td><td>${a.target_quota}</td><td>${a.filled}</td><td>${a.unique}</td><td><b>${a.in_final_topk}</b></td></tr>`)
          .join("")}</tbody></table>`
      : "";
    $("#grounded-pitch-pre").textContent = rec.grounded_pitch || "";
  }

  /* ---------------- Clean Zero-Dependency SVG Charts (Backtest / Bench / Replay) ---------------- */
  function renderLineSvg(container, dates, seriesList) {
    const w = Math.max(540, container.clientWidth || 760);
    const h = 270;
    const pad = { l: 50, r: 44, t: 30, b: 30 };
    const allY = seriesList.flatMap((s) => s.values.filter((v) => v !== null));
    const minY = Math.min(1.0, ...allY);
    const maxY = Math.max(1.0, ...allY);
    const spanY = Math.max(0.01, maxY - minY);
    const plotW = w - pad.l - pad.r;
    const plotH = h - pad.t - pad.b;
    const xOf = (i) => pad.l + (i / Math.max(1, dates.length - 1)) * plotW;
    const yOf = (v) => pad.t + plotH - ((v - minY) / spanY) * plotH;

    let gridSvg = "";
    for (let g = 0; g <= 4; g++) {
      const val = minY + (spanY * g) / 4;
      const y = yOf(val);
      gridSvg += `<line x1="${pad.l}" y1="${y}" x2="${w - pad.r}" y2="${y}" stroke="var(--border-subtle)" stroke-width="1"/>`;
      gridSvg += `<text x="${pad.l - 6}" y="${y + 4}" text-anchor="end" fill="var(--text-muted)" font-size="10.5">${val.toFixed(2)}</text>`;
    }
    const baseY = yOf(1.0);
    gridSvg += `<line x1="${pad.l}" y1="${baseY}" x2="${w - pad.r}" y2="${baseY}" stroke="var(--border)" stroke-dasharray="4 3"/>`;

    const paths = seriesList
      .map((s) => {
        const pts = s.values.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
        return `<polyline fill="none" stroke="${s.color}" stroke-width="2" points="${pts}" />`;
      })
      .join("");

    const legend = seriesList
      .map(
        (s, i) =>
          `<g transform="translate(${pad.l + i * 210}, 12)"><rect width="12" height="3" y="-4" fill="${s.color}" rx="1.5"/><text x="17" y="0" fill="var(--text-secondary)" font-size="11.5">${esc(s.name)}</text></g>`
      )
      .join("");

    const tickIndices = [0, Math.floor(dates.length / 2), dates.length - 1].filter((v, i, a) => a.indexOf(v) === i && dates[v]);
    const xTicks = tickIndices
      .map((idx, pos) => {
        const anchor = pos === 0 ? "start" : pos === tickIndices.length - 1 ? "end" : "middle";
        return `<text x="${xOf(idx)}" y="${h - 8}" text-anchor="${anchor}" fill="var(--text-muted)" font-size="10.5">${esc(dates[idx])}</text>`;
      })
      .join("");

    container.innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${legend}${gridSvg}${paths}${xTicks}</svg>`;
  }

  function renderGroupedBarSvg(container, title, labels, seriesList, ySuffix = "") {
    const w = Math.max(440, container.clientWidth || 540);
    const h = 250;
    const pad = { l: 44, r: 14, t: 38, b: 48 };
    const allY = seriesList.flatMap((s) => s.values.map((v) => Number(v || 0)));
    const minY = Math.min(0, ...allY);
    const maxY = Math.max(1, ...allY) * 1.12;
    const spanY = Math.max(1, maxY - minY);
    const plotW = w - pad.l - pad.r;
    const plotH = h - pad.t - pad.b;
    const yOf = (v) => pad.t + plotH - ((v - minY) / spanY) * plotH;
    const zeroY = yOf(0);

    let gridSvg = "";
    for (let g = 0; g <= 4; g++) {
      const val = minY + (spanY * g) / 4;
      const y = yOf(val);
      gridSvg += `<line x1="${pad.l}" y1="${y}" x2="${w - pad.r}" y2="${y}" stroke="var(--border-subtle)"/>`;
      gridSvg += `<text x="${pad.l - 5}" y="${y + 4}" text-anchor="end" fill="var(--text-muted)" font-size="10">${val.toFixed(Math.abs(maxY) < 10 ? 1 : 0)}${ySuffix}</text>`;
    }

    const nGroups = Math.max(1, labels.length);
    const groupW = plotW / nGroups;
    const nS = seriesList.length;
    const barW = Math.min(26, (groupW * 0.72) / nS);

    let barsSvg = "";
    labels.forEach((lbl, gi) => {
      const gx = pad.l + gi * groupW + (groupW - barW * nS) / 2;
      seriesList.forEach((s, si) => {
        const val = Number(s.values[gi] || 0);
        const x = gx + si * barW;
        const y = val >= 0 ? yOf(val) : zeroY;
        const bh = Math.max(1, Math.abs(yOf(val) - zeroY));
        barsSvg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${(barW - 2).toFixed(1)}" height="${bh.toFixed(1)}" rx="3" fill="${s.color}"><title>${esc(lbl)} · ${esc(s.name)}: ${val.toFixed(2)}${ySuffix}</title></rect>`;
      });
      const shortLbl = lbl.length > 13 ? lbl.slice(0, 12) + "…" : lbl;
      barsSvg += `<text x="${(pad.l + (gi + 0.5) * groupW).toFixed(1)}" y="${h - 16}" text-anchor="middle" fill="var(--text-secondary)" font-size="10.5">${esc(shortLbl)}</text>`;
    });

    const legend = seriesList
      .map(
        (s, i) =>
          `<g transform="translate(${pad.l + i * 135}, 24)"><rect width="10" height="8" y="-7" rx="2" fill="${s.color}"/><text x="14" y="0" fill="var(--text-secondary)" font-size="10.5">${esc(s.name)}</text></g>`
      )
      .join("");

    container.innerHTML = `
      <div class="chart-section-title">${esc(title)}</div>
      <svg viewBox="0 0 ${w} ${h}" width="100%" height="${h}">${legend}${gridSvg}${barsSvg}<line x1="${pad.l}" y1="${zeroY}" x2="${w - pad.r}" y2="${zeroY}" stroke="var(--border)"/></svg>
    `;
  }

  /* ---------------- Tab 2: Backtest, Impact Preview & Active Factor Pool ---------------- */
  const CAT_LABELS = {
    price_volume: "量价结构",
    reversal: "短线反转",
    volatility: "低波防御",
    liquidity: "筹码冷静",
    value: "估值红利",
    momentum: "趋势动量",
    custom: "自定义",
  };

  function inferPresetCategory(presetId) {
    if (presetId === "value_pv") return "value";
    if (presetId === "turnover_cool") return "liquidity";
    if (presetId === "overnight_gap" || presetId === "smooth_rev_lowvol") return "reversal";
    return "custom";
  }

  function initBacktestTab() {
    const presets = state.bootstrap.strategy_presets || [];
    const grid = $("#preset-grid");
    grid.innerHTML = presets
      .map(
        (p, i) => `
        <button class="preset-btn ${i === 0 ? "active" : ""}" data-preset-idx="${i}">
          <div class="preset-btn-t">${esc(p.title)}</div>
        </button>
      `
      )
      .join("");
    if (presets[0]) {
      $("#bt-name").value = presets[0].title;
      $("#bt-category").value = inferPresetCategory(presets[0].id);
      $("#bt-expr").value = presets[0].expr;
      $("#bt-peer").value = presets[0].peer;
      $("#preset-tagline").textContent = `策略思路：${presets[0].tagline}`;
    }
    $$("#preset-grid .preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#preset-grid .preset-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const p = presets[Number(btn.dataset.presetIdx)];
        $("#bt-name").value = p.title;
        $("#bt-category").value = inferPresetCategory(p.id);
        $("#bt-expr").value = p.expr;
        $("#bt-peer").value = p.peer;
        $("#preset-tagline").textContent = `策略思路：${p.tagline}`;
      });
    });
  }

  async function loadFactors() {
    try {
      const data = await api("/api/v1/factors");
      state.poolState = data;
      updatePoolBadges(data.pool_revision, data.n_builtin_active, data.n_custom_active);
      renderFactorPool(data);
    } catch (err) {
      $("#factor-pool-table-wrap").innerHTML = `<div class="muted" style="padding:12px;">策略池加载失败：${esc(err.message)}</div>`;
    }
  }

  function renderFactorPool(data) {
    const revs = data.revisions || [];
    const sel = $("#select-rollback-rev");
    sel.innerHTML = revs
      .map(
        (r) =>
          `<option value="${r.revision}" ${Number(r.revision) === Number(data.pool_revision) ? "selected" : ""}>v${r.revision} · ${esc(r.reason)}</option>`
      )
      .join("");

    $("#pool-summary-sub").textContent = `当前版本 v${data.pool_revision} · 共 ${data.n_active} 个活跃因子（${data.n_builtin_active} 基础 + ${data.n_custom_active} 自定义），实时驱动首页诊股、智选榜与盘后日报`;

    const statusMap = {
      active: { lbl: "活跃 Active", cls: "pill-down" },
      shadow: { lbl: "影子 Shadow", cls: "pill-warn" },
      retired: { lbl: "停用 Retired", cls: "pill-slate" },
    };

    const rows = data.factors || [];
    $("#factor-pool-table-wrap").innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>因子名称 / 类别</th>
            <th>表达式</th>
            <th>权重</th>
            <th>历史 RankIC / 最大相关</th>
            <th>状态</th>
            <th>管理操作</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((f) => {
              const st = statusMap[f.status] || { lbl: f.status, cls: "pill-slate" };
              const isBi = Number(f.is_builtin) === 1;
              const ric = f.historical_rank_ic !== null && f.historical_rank_ic !== undefined ? fmtPct(Number(f.historical_rank_ic) * 100) : "--";
              const mc = f.max_corr !== null && f.max_corr !== undefined ? Number(f.max_corr).toFixed(3) : "--";
              const acts = [];
              if (f.status !== "active") {
                acts.push(`<button class="micro-btn" data-pool-act="active" data-fid="${esc(f.factor_id)}">激活</button>`);
              }
              if (f.status !== "shadow") {
                acts.push(`<button class="micro-btn" data-pool-act="shadow" data-fid="${esc(f.factor_id)}">影子</button>`);
              }
              if (f.status !== "retired") {
                acts.push(`<button class="micro-btn" data-pool-act="retired" data-fid="${esc(f.factor_id)}">停用</button>`);
              }
              if (!isBi) {
                acts.push(`<button class="micro-btn danger" data-pool-act="delete" data-fid="${esc(f.factor_id)}">删除</button>`);
              }
              return `
                <tr>
                  <td>
                    <b>${esc(f.name)}</b>
                    <span class="pill ${isBi ? "pill-slate" : "pill-blue"}" style="margin-left:4px;">${isBi ? "内置" : "自定义"}</span>
                    <div class="muted" style="font-size:11px;">${esc(CAT_LABELS[f.category] || f.category)}</div>
                  </td>
                  <td><div class="pool-expr-cell" title="${esc(f.expression)}">${esc(f.expression)}</div></td>
                  <td><b>${Number(f.weight).toFixed(2)}</b></td>
                  <td>${ric} <span class="muted">/ |r|=${mc}</span></td>
                  <td><span class="pill ${st.cls}">${st.lbl}</span></td>
                  <td><div class="pool-actions">${acts.join("")}</div></td>
                </tr>
              `;
            })
            .join("")}
        </tbody>
      </table>
    `;

    $$("#factor-pool-table-wrap [data-pool-act]").forEach((btn) => {
      btn.addEventListener("click", () => patchFactorStatus(btn.dataset.fid, btn.dataset.poolAct));
    });
  }

  async function syncWorkspaceAfterPoolChange(toastMsg) {
    await loadFactors();
    await Promise.all([selectStock(state.selectedCode), loadRecommendations()]);
    if (toastMsg) showToast(toastMsg);
  }

  async function runPreviewImpact() {
    const errEl = $("#bt-error");
    errEl.classList.add("hidden");
    const btn = $("#btn-preview-impact");
    btn.disabled = true;
    btn.textContent = "正在推演入池影响…";
    try {
      const payload = {
        expression: $("#bt-expr").value,
        name: $("#bt-name").value.trim(),
        category: $("#bt-category").value,
        as_of_date: state.asOf,
        style: state.style,
        top_k: state.topK,
        crowding_penalty_alpha: state.crowd,
        mmr_lambda: state.mmr,
        reveal_horizon: state.revealH,
        selected_code: state.selectedCode || null,
      };
      const res = await api("/api/v1/factors/preview-impact", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      state.lastPreview = res;
      renderImpactPreview(res);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "🔍 预览入池对当前智选榜的影响";
    }
  }

  function renderImpactPreview(res) {
    const panel = $("#impact-preview-panel");
    panel.classList.remove("hidden");
    const ev = res.evaluation;
    const eligible = Boolean(ev.eligible_for_active);

    $("#impact-preview-sub").textContent = `基准版本 v${res.pool_revision} · 截断日期 ${fmtDate(res.as_of_date)}（严格零前视） · 对比风格「${res.style_label}」`;
    const gatePill = $("#impact-gate-pill");
    gatePill.className = `pill ${eligible ? "pill-down" : "pill-up"}`;
    gatePill.textContent = eligible ? `✓ 通过 0.70 相关性墙 (|r|=${Number(ev.max_abs_corr).toFixed(3)})` : `✕ 撞墙 (|r|=${Number(ev.max_abs_corr).toFixed(3)} ≥ 0.70)`;

    const sel = res.selected_stock_delta;
    const selHtml = sel
      ? `<div class="kpi-val ${sel.score_delta >= 0 ? "up" : "down"}">${sel.score_before} → ${sel.score_after} (${sel.score_delta >= 0 ? "+" : ""}${sel.score_delta})</div><div class="kpi-sub">${esc(sel.name)} · 新因子贡献 ${sel.candidate_points >= 0 ? "+" : ""}${sel.candidate_points}分</div>`
      : `<div class="kpi-val">--</div><div class="kpi-sub">未选中个股</div>`;

    const bs = res.before_summary;
    const as = res.after_summary;
    $("#impact-kpi-grid").innerHTML = `
      <div class="kpi-card"><div class="kpi-lbl">IS 选股准度 &amp; 自动权重</div><div class="kpi-val ${ev.summary.rank_ic >= 0 ? "up" : "down"}">${fmtPct(ev.summary.rank_ic * 100)}</div><div class="kpi-sub">ICIR ${Number(ev.summary.icir).toFixed(2)} · 权重 <b>${Number(ev.weight).toFixed(2)}</b></div></div>
      <div class="kpi-card"><div class="kpi-lbl">活跃池最大 |相关性|</div><div class="kpi-val ${eligible ? "down" : "up"}">${Number(ev.max_abs_corr).toFixed(3)}</div><div class="kpi-sub">最相近：${esc(ev.conflict_peer_name || "无")}</div></div>
      <div class="kpi-card"><div class="kpi-lbl">当前诊股得分变化</div>${selHtml}</div>
      <div class="kpi-card"><div class="kpi-lbl">智选榜分散度变化</div><div class="kpi-val">${Number(bs.avg_pairwise_corr).toFixed(2)} → ${Number(as.avg_pairwise_corr).toFixed(2)}</div><div class="kpi-sub">行业数 ${bs.industry_diversity} → ${as.industry_diversity} · ${esc(as.corr_health)}</div></div>
    `;

    const enteredHtml = (res.entered || []).length
      ? res.entered.map((x) => `<div class="impact-item"><span><span class="pill pill-up">新进 #${x.new_rank}</span> <b>${esc(x.name)}</b> <span class="muted">${esc(x.ts_code)} · ${esc(x.industry)}</span></span><b>${x.score}分</b></div>`).join("")
      : `<div class="muted" style="font-size:12px;">本次 Top-K 名单无新进标的</div>`;
    const droppedHtml = (res.dropped || []).length
      ? res.dropped.map((x) => `<div class="impact-item"><span><span class="pill pill-slate">移出 #${x.old_rank}</span> <b>${esc(x.name)}</b> <span class="muted">${esc(x.ts_code)} · ${esc(x.industry)}</span></span><span class="muted">${x.score}分</span></div>`).join("")
      : `<div class="muted" style="font-size:12px;">本次 Top-K 名单无移出标的</div>`;
    const afterListHtml = (res.after_recommendations || [])
      .map((x) => `<div class="impact-item"><span><b>#${x.rank} ${esc(x.name)}</b> <span class="muted">${esc(x.ts_code)} · ${esc(x.industry)}</span></span><b style="color:var(--accent);">${Number(x.debiased_score).toFixed(1)}分</b></div>`)
      .join("");

    $("#impact-diff-grid").innerHTML = `
      <div class="impact-box">
        <div class="impact-box-title">榜单变动（新进 ${(res.entered || []).length} / 移出 ${(res.dropped || []).length}）</div>
        ${enteredHtml}
        <div class="pop-divider" style="margin:8px 0;"></div>
        ${droppedHtml}
      </div>
      <div class="impact-box">
        <div class="impact-box-title">入池后预测 Top-${(res.after_recommendations || []).length}（与正式入池结果严格一致）</div>
        ${afterListHtml}
      </div>
    `;

    const btnActive = $("#btn-admit-active");
    btnActive.disabled = !eligible;
    btnActive.title = eligible ? "正式激活并实时更新首页诊股与智选榜" : ev.gate_message;
    $("#impact-admit-hint").textContent = ev.gate_message;
    panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function admitFactor(targetStatus) {
    const errEl = $("#bt-error");
    errEl.classList.add("hidden");
    const expectedRev = state.lastPreview ? state.lastPreview.pool_revision : state.poolRevision;
    try {
      const res = await api("/api/v1/factors/admit", {
        method: "POST",
        body: JSON.stringify({
          expression: $("#bt-expr").value,
          name: $("#bt-name").value.trim(),
          category: $("#bt-category").value,
          as_of_date: state.asOf,
          target_status: targetStatus,
          expected_revision: expectedRev,
        }),
      });
      state.lastPreview = null;
      await syncWorkspaceAfterPoolChange(
        targetStatus === "active"
          ? `✓ 已正式入池（策略池升级至 v${res.pool_revision}），首页诊股与智选榜已实时刷新`
          : `✓ 已存入影子池观察（策略池 v${res.pool_revision}）`
      );
      $("#impact-preview-panel").classList.add("hidden");
    } catch (err) {
      if (err.status === 409) {
        await loadFactors();
      }
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
      showToast(err.message);
    }
  }

  async function patchFactorStatus(factorId, newStatus) {
    const errEl = $("#bt-error");
    errEl.classList.add("hidden");
    try {
      const res = await api(`/api/v1/factors/${encodeURIComponent(factorId)}`, {
        method: "PATCH",
        body: JSON.stringify({
          status: newStatus,
          as_of_date: state.asOf,
          expected_revision: state.poolRevision,
        }),
      });
      await syncWorkspaceAfterPoolChange(`策略池已更新至 v${res.pool_revision}，首页评分与榜单已同步`);
    } catch (err) {
      if (err.status === 409) await loadFactors();
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
      showToast(err.message);
    }
  }

  async function rollbackPool() {
    const targetRev = Number($("#select-rollback-rev").value);
    if (!targetRev) return;
    const errEl = $("#bt-error");
    errEl.classList.add("hidden");
    try {
      const res = await api("/api/v1/factors/rollback", {
        method: "POST",
        body: JSON.stringify({
          target_revision: targetRev,
          expected_revision: state.poolRevision,
        }),
      });
      await syncWorkspaceAfterPoolChange(`↩ 已回滚至历史快照 v${targetRev}（生成新版本 v${res.pool_revision}）`);
    } catch (err) {
      if (err.status === 409) await loadFactors();
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
      showToast(err.message);
    }
  }

  async function runBacktest() {
    const errEl = $("#bt-error");
    errEl.classList.add("hidden");
    const btn = $("#btn-run-bt");
    btn.disabled = true;
    btn.textContent = "回测计算中…";
    try {
      const data = await api("/api/v1/backtests", {
        method: "POST",
        body: JSON.stringify({ expression: $("#bt-expr").value }),
      });
      const s = data.summary;
      $("#bt-result-panel").classList.remove("hidden");
      $("#bt-period-sub").textContent = `回测区间：${data.dates[0]} 至 ${data.dates[data.dates.length - 1]}（已扣除买卖手续费与涨跌停成交拦截）`;
      $("#bt-kpi-grid").innerHTML = `
        <div class="kpi-card"><div class="kpi-lbl">选股预测准度 (RankIC)</div><div class="kpi-val ${s.rank_ic >= 0 ? "up" : "down"}">${fmtPct(s.rank_ic * 100)}</div><div class="kpi-sub">稳定度 ICIR = ${Number(s.icir).toFixed(2)}</div></div>
        <div class="kpi-card"><div class="kpi-lbl">扣费收益性价比 (夏普)</div><div class="kpi-val" style="color:var(--accent);">${Number(s.ls_sharpe).toFixed(2)}</div><div class="kpi-sub">年化 ${fmtPct(s.ls_ann_return * 100)} · 回撤 ${(s.ls_max_dd * 100).toFixed(1)}%</div></div>
        <div class="kpi-card"><div class="kpi-lbl">精选 30 只跑赢大盘</div><div class="kpi-val ${s.excess_ann_return >= 0 ? "up" : "down"}">${fmtPct(s.excess_ann_return * 100)}</div><div class="kpi-sub">年化超额 · 超额夏普 ${Number(s.excess_sharpe).toFixed(2)}</div></div>
        <div class="kpi-card"><div class="kpi-lbl">日换手与风控拦截</div><div class="kpi-val">${(s.turnover * 100).toFixed(1)}% / 日</div><div class="kpi-sub">拦涨停买 ${Math.round(s.blocked_buys)} · 拦跌停卖 ${Math.round(s.blocked_sells)}</div></div>
      `;
      renderLineSvg($("#bt-equity-chart"), data.dates, [
        { name: "多空策略净值（扣除手续费）", values: data.equity_ls, color: "#2563EB" },
        { name: "精选 30 只相对大盘超额净值", values: data.equity_excess, color: "#E53935" },
      ]);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "▶ 运行 A 股实盘约束回测";
    }
  }

  async function runRepair() {
    const errEl = $("#bt-error");
    errEl.classList.add("hidden");
    const btn = $("#btn-run-repair");
    btn.disabled = true;
    btn.textContent = "去重扫描中…";
    try {
      const data = await api("/api/v1/backtests/repair", {
        method: "POST",
        body: JSON.stringify({ expression: $("#bt-expr").value, peer_expression: $("#bt-peer").value }),
      });
      const rows = data.sweep || [];
      $("#repair-result-panel").classList.remove("hidden");
      const corrOf = (r) => Number(r.max_corr_to_pool ?? r.max_corr ?? 0);
      const passOf = (r) => Boolean(r.qualified ?? r.rescued);
      renderGroupedBarSvg(
        $("#repair-chart"),
        "剥离比例扫描：信号稳定度 (|ICIR|) vs 与旧策略相似度",
        rows.map((r) => `剥离 ${Math.round(r.w * 100)}%`),
        [
          { name: "|ICIR|", values: rows.map((r) => Math.abs(r.icir)), color: "#2563EB" },
          { name: "与旧策略相似度", values: rows.map((r) => corrOf(r)), color: "#E53935" },
        ]
      );
      $("#repair-table").innerHTML = `
        <table class="data-table">
          <thead><tr><th>剥离比例</th><th>RankIC</th><th>ICIR</th><th>扣费夏普</th><th>日换手</th><th>旧策略相似度</th><th>是否过墙 (&lt;0.70)</th><th>快捷应用</th></tr></thead>
          <tbody>${rows
            .map(
              (r, idx) =>
                `<tr><td>${Math.round(r.w * 100)}%</td><td>${fmtPct(r.rank_ic * 100)}</td><td>${Number(r.icir).toFixed(2)}</td><td>${Number(r.ls_sharpe).toFixed(2)}</td><td>${r.turnover !== null && r.turnover !== undefined ? `${(Number(r.turnover) * 100).toFixed(1)}%` : "--"}</td><td><b>${corrOf(r).toFixed(3)}</b></td><td>${passOf(r) ? '<span class="pill pill-down">✓ 通过</span>' : '<span class="pill pill-slate">未通过</span>'}</td><td>${r.expression ? `<button class="micro-btn" data-apply-repair="${idx}">选用去重公式</button>` : "--"}</td></tr>`
            )
            .join("")}</tbody>
        </table>
      `;
      $$("#repair-table [data-apply-repair]").forEach((b) => {
        b.addEventListener("click", () => {
          const row = rows[Number(b.dataset.applyRepair)];
          if (row && row.expression) {
            $("#bt-expr").value = row.expression;
            showToast(`已填入剥离 ${Math.round(row.w * 100)}% 后的去重公式，可点击「预览入池影响」验证`);
          }
        });
      });
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "⚖️ 策略查重与自动去重优化 (0.70 相关性墙)";
    }
  }

  /* ---------------- Tab 3: Experience & Benchmarks ---------------- */
  async function loadExperienceTab() {
    if (state.loadedTabs.experience) return;
    state.loadedTabs.experience = true;
    const [skRes, bRes] = await Promise.all([api("/api/v1/skills"), api("/api/v1/benchmarks")]);

    const items = skRes.items || [];
    $("#skills-title").textContent = `AI 实战经验库（v${skRes.version} · 共 ${items.length} 条）`;
    $("#skills-grid").innerHTML = items
      .map(
        (s) => `
        <div class="skill-card ${s.is_evolved ? "evolved" : ""}">
          <div class="skill-head">
            <span class="skill-title">${esc(s.title)}</span>
            <span class="pill ${s.is_evolved ? "pill-down" : "pill-slate"}">${s.is_evolved ? "实战自主进化" : "内置基础规则"}</span>
          </div>
          <div class="skill-meta">适用场景：<b>${esc(s.task_label)}</b> · 可靠度 <b>${Math.round(s.reliability * 100)}%</b>${s.uses > 0 ? ` (${s.successes}/${s.uses} 次有效)` : ""}</div>
          <div class="skill-body"><b>何时触发：</b>${esc(s.trigger)}<br><b>执行要点：</b>${esc(s.guidance)}</div>
          ${s.example_dsl ? `<div class="skill-dsl">${esc(s.example_dsl)}</div>` : ""}
        </div>
      `
      )
      .join("");

    const grid = $("#bench-charts-grid");
    grid.innerHTML = `<div id="b-chart-1"></div><div id="b-chart-2"></div>`;
    const hb = bRes.hard_benchmark;
    if (hb && hb.table1_hard_agent_oos18) {
      const t1 = hb.table1_hard_agent_oos18;
      renderGroupedBarSvg(
        $("#b-chart-1"),
        "复杂诊股与防陷阱测试（越高越好）",
        t1.map((r) => r.method),
        [
          { name: "一次通过率", values: t1.map((r) => r.pass_at_1_pct), color: "#2563EB" },
          { name: "3次全对率", values: t1.map((r) => r.pass_hat_3_pct), color: "#60A5FA" },
          { name: "数字真实度", values: t1.map((r) => r.factscore_f1_pct), color: "#00A854" },
        ],
        "%"
      );
    }
    if (hb && hb.table2_crowded_pool_oos10) {
      const t2 = hb.table2_crowded_pool_oos10;
      renderGroupedBarSvg(
        $("#b-chart-2"),
        "拥挤策略池实盘收益对比（样本外真实检验）",
        t2.map((r) => r.method),
        [
          { name: "OOS RankIC%", values: t2.map((r) => r.oos_rank_ic_pct), color: "#E53935" },
          { name: "OOS 扣费夏普", values: t2.map((r) => r.oos_net_sharpe), color: "#F59E0B" },
        ]
      );
    }
    if (bRes.retrieval_6way && bRes.retrieval_6way.rows) {
      const cfgMap = {
        "1_FullMarket_DefaultSort": "1.全市场默认",
        "2_FullMarket_IntentExact": "2.全市场偏好",
        "3_SingleChannel_Composite": "3.单通道精选",
        "4_6Channel_StaticQuota": "4.6路静态配额",
        "5_6Channel_DynamicBackfill_MMR": "5.动态补位+MMR",
        "6_6Channel_CGIR_I2I_DynamicMMR": "6.完整版CGIR+MMR",
      };
      const rows = bRes.retrieval_6way.rows;
      renderGroupedBarSvg(
        $("#retrieval-6way-wrap"),
        "6 组选股架构对比：相关性大幅下降 (0.37 → 0.15) 同时排序精准度提升",
        rows.map((r) => cfgMap[r.config] || r.config),
        [
          { name: "走势相关性 (越低越分散)", values: rows.map((r) => r.avg_pairwise_corr), color: "#E53935" },
          { name: "全市场NDCG@5 (×10)", values: rows.map((r) => r.mean_ndcg_at_k * 10), color: "#2563EB" },
        ]
      );
    }
  }

  /* ---------------- Tab 4: Replay & Poisoning Self-Healing ---------------- */
  async function loadReplayTab() {
    if (state.loadedTabs.replay) return;
    state.loadedTabs.replay = true;
    const [repRes, bRes] = await Promise.all([api("/api/v1/replays"), api("/api/v1/benchmarks")]);
    state.replays = repRes.items || [];
    const sel = $("#select-replay-case");
    sel.innerHTML = state.replays.map((r, i) => `<option value="${i}">${esc(r.label_cn)}</option>`).join("");
    if (state.replays.length) renderReplayCase(0);

    const rig = bRes.rigorous_eval;
    const scen = rig && rig.memory_poisoning_recovery && rig.memory_poisoning_recovery.scenarios;
    if (scen && scen.poison_20pct) {
      $("#poison-panel").classList.remove("hidden");
      const rows = scen.poison_20pct;
      renderGroupedBarSvg(
        $("#poison-chart"),
        "20% 错误经验注入下的任务成功率 vs 误用毒丸率对比",
        rows.map((r) => r.method),
        [
          { name: "任务成功率 (%)", values: rows.map((r) => r.task_success_rate_pct), color: "#2563EB" },
          { name: "毒丸误用率 (%) ↓", values: rows.map((r) => r.bad_skill_reuse_pct), color: "#E53935" },
        ],
        "%"
      );
    }
  }

  function renderReplayCase(idx) {
    const tr = state.replays[idx];
    if (!tr) return;
    $("#replay-kpi-grid").innerHTML = `
      <div class="kpi-card"><div class="kpi-lbl">执行状态</div><div class="kpi-val" style="color:var(--accent);">${tr.success ? "全部通过 ✓" : "失败"}</div></div>
      <div class="kpi-card"><div class="kpi-lbl">工具调用次数</div><div class="kpi-val">${tr.tool_calls_count || 0} 次</div></div>
      <div class="kpi-card"><div class="kpi-lbl">思考总步骤</div><div class="kpi-val">${(tr.turns || []).length} 步</div></div>
      <div class="kpi-card"><div class="kpi-lbl">匹配经验数</div><div class="kpi-val">${(tr.skill_ids || []).length} 条</div></div>
    `;
    $("#replay-query").innerHTML = `<b>用户提问：</b>${esc(tr.user_query)}`;
    $("#replay-timeline").innerHTML = (tr.turns || [])
      .map((t) => {
        const cls = t.is_rejected ? "rejected" : !t.tool_name ? "final" : "";
        const badge = t.is_rejected
          ? `<span class="pill pill-up">已安全拦截</span>`
          : !t.tool_name
          ? `<span class="pill pill-down">生成最终答复</span>`
          : `<span class="pill pill-blue">成功 · ${Number(t.latency_ms || 0).toFixed(1)}ms</span>`;
        const hint = t.is_rejected
          ? "检测到不合规操作（如试图偷看未来价格），已当场拦截并提示 AI 修正。"
          : !t.tool_name
          ? "所有数字按真实工具证据编号自动回填，避免凭空捏造。"
          : `调用参数：${esc(JSON.stringify((t.parsed_action && t.parsed_action.args) || {}))}`;
        return `
          <div class="t-step ${cls}">
            <div class="t-step-head"><b>${esc(t.title_cn)}</b>${badge}</div>
            <div class="muted" style="font-size:12px;">${hint}</div>
            <details class="clean-details" style="margin-top:6px;padding-top:5px;">
              <summary>查看原始接口报文</summary>
              <pre class="pitch-pre" style="margin-top:6px;">${esc(t.tool_observation || JSON.stringify(t.parsed_action || {}, null, 2))}</pre>
            </details>
          </div>
        `;
      })
      .join("");
    $("#replay-final").innerHTML = `<b>最终呈现给用户的回答：</b>\n${esc(tr.final_answer || "")}`;
  }

  /* ---------------- Daily Digest Drawer ---------------- */
  async function generateDigest() {
    $("#digest-preview").textContent = "正在汇总盘面情绪、自选体检与今日智选…";
    try {
      const data = await api("/api/v1/digests", {
        method: "POST",
        body: JSON.stringify({ as_of_date: state.asOf, style: state.style, top_k: state.topK }),
      });
      state.lastDigest = data;
      $("#digest-preview").textContent = data.markdown;
    } catch (err) {
      $("#digest-preview").textContent = `生成失败：${err.message}`;
    }
  }

  /* ---------------- Global Event Bindings ---------------- */
  function bindEvents() {
    // Navigation tabs
    $$(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.tab;
        state.activeTab = tab;
        $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
        $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${tab}`));
        if (tab === "backtest") loadFactors();
        if (tab === "experience") loadExperienceTab();
        if (tab === "replay") loadReplayTab();
      });
    });

    $("#diag-pool-badge").addEventListener("click", jumpToFactorPool);
    $("#rec-pool-badge").addEventListener("click", jumpToFactorPool);

    $("#brand-home").addEventListener("click", () => {
      document.querySelector('.nav-btn[data-tab="workspace"]').click();
    });

    // Theme toggle
    $("#btn-toggle-theme").addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark");
    });

    // Popovers
    $("#btn-date-popover").addEventListener("click", (e) => {
      e.stopPropagation();
      const pop = $("#date-popover");
      const wasHidden = pop.classList.contains("hidden");
      closeAllPopovers();
      if (wasHidden) pop.classList.remove("hidden");
    });
    $("#btn-rec-filter").addEventListener("click", (e) => {
      e.stopPropagation();
      const pop = $("#rec-filter-popover");
      const wasHidden = pop.classList.contains("hidden");
      closeAllPopovers();
      if (wasHidden) pop.classList.remove("hidden");
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".popover-anchor")) closeAllPopovers();
      if (!e.target.closest(".search-wrap")) $("#rail-search-dropdown").classList.add("hidden");
    });

    // Date & Reveal changes (propagate immutable as_of everywhere!)
    $("#select-as-of").addEventListener("change", async (e) => {
      state.asOf = e.target.value;
      updateDateButtonLabel();
      closeAllPopovers();
      await Promise.all([loadMarketOverview(), loadWatchlist(), selectStock(state.selectedCode), loadRecommendations()]);
      showToast(`已切换至历史交易日 ${fmtDate(state.asOf)}（严格零前视）`);
    });
    $("#select-reveal").addEventListener("change", async (e) => {
      state.revealH = Number(e.target.value);
      updateDateButtonLabel();
      closeAllPopovers();
      await Promise.all([selectStock(state.selectedCode), loadRecommendations()]);
    });

    // K-line period switch
    $$("#kline-period-group .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#kline-period-group .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.lookback = Number(btn.dataset.days);
        selectStock(state.selectedCode);
      });
    });

    // Star current stock
    $("#btn-star-current").addEventListener("click", () => {
      if (state.selectedCode) toggleWatchlist(state.selectedCode);
    });

    // CGIR upgrade button from diagnosis
    $("#btn-cgir-upgrade").addEventListener("click", (e) => {
      const code = e.currentTarget.dataset.code;
      const dim = e.currentTarget.dataset.dim || "auto";
      if (!code) return;
      state.anchor = code;
      state.improveDim = dim;
      $("#select-improve-dim").value = dim;
      loadRecommendations();
      showToast("已在右侧启动同类扬长补短替代推荐");
    });

    $("#btn-clear-anchor").addEventListener("click", () => {
      state.anchor = "";
      state.improveDim = "auto";
      $("#select-improve-dim").value = "auto";
      loadRecommendations();
    });

    // Filter sliders
    $("#range-topk").addEventListener("input", (e) => { $("#lbl-topk").textContent = e.target.value; });
    $("#range-topk").addEventListener("change", (e) => { state.topK = Number(e.target.value); loadRecommendations(); });
    $("#range-crowd").addEventListener("input", (e) => { $("#lbl-crowd").textContent = Number(e.target.value).toFixed(2); });
    $("#range-crowd").addEventListener("change", (e) => { state.crowd = Number(e.target.value); loadRecommendations(); });
    $("#range-mmr").addEventListener("input", (e) => { $("#lbl-mmr").textContent = Number(e.target.value).toFixed(2); });
    $("#range-mmr").addEventListener("change", (e) => { state.mmr = Number(e.target.value); loadRecommendations(); });
    $("#select-improve-dim").addEventListener("change", (e) => { state.improveDim = e.target.value; loadRecommendations(); });

    // Counterfactual Q&A (never mutates original recommendations!)
    $("#btn-cf-why1").addEventListener("click", () => {
      const rec = state.lastRec;
      if (!rec || !rec.recommendations || !rec.recommendations.length) return;
      const top1 = rec.recommendations[0];
      const box = $("#cf-result-box");
      box.classList.remove("hidden");
      box.innerHTML = `
        <b>第 1 名 ${esc(top1.name)}（${esc(top1.ts_code)}）领跑根因</b><br>
        • 原始分 <b>${Number(top1.raw_score).toFixed(1)}</b> → 防过热调整后 <b>${Number(top1.debiased_score).toFixed(1)} 分</b><br>
        • 命中通道：${esc((top1.channels_cn || []).join("、"))}<br>
        • 核心优势：${esc((top1.reasons_cn || []).join("、"))}
      `;
    });

    $("#btn-cf-reweight").addEventListener("click", async () => {
      const box = $("#cf-result-box");
      box.classList.remove("hidden");
      box.textContent = "正在按「低波防守」偏好现场重算…";
      try {
        const res = await api("/api/v1/counterfactuals/reweight", {
          method: "POST",
          body: JSON.stringify({ ...buildRecPayload(), new_style: "low_vol" }),
        });
        box.innerHTML = `
          <b>假设切换为「低波防守」实时重算（原榜单保持不变）：</b><br>
          • 新入选 (${res.entered.length} 只)：${esc(res.entered.join("、") || "无变化")}<br>
          • 被替换 (${res.dropped.length} 只)：${esc(res.dropped.join("、") || "无变化")}<br>
          • 组合走势相关性：<b>${Number(res.old_avg_corr).toFixed(2)}</b> → <b>${Number(res.new_avg_corr).toFixed(2)}</b>
        `;
      } catch (err) {
        box.textContent = err.message;
      }
    });

    $("#btn-cf-whynot").addEventListener("click", async () => {
      const q = $("#cf-whynot-input").value.trim();
      if (!q) {
        showToast("请先输入股票名称或代码，如 贵州茅台");
        return;
      }
      const box = $("#cf-result-box");
      box.classList.remove("hidden");
      box.textContent = "正在现场核查落选原因…";
      try {
        const res = await api("/api/v1/counterfactuals/why-not", {
          method: "POST",
          body: JSON.stringify({ ...buildRecPayload(), other_symbol: q }),
        });
        if (res.already_recommended) {
          box.innerHTML = `<b>${esc(res.summary)}</b>`;
        } else {
          box.innerHTML = `
            <b>${esc(res.name)}（${esc(res.ts_code)}）未入选原因：</b><br>
            ${(res.reasons || []).map((r) => `• ${esc(r)}`).join("<br>")}
            <div class="muted" style="margin-top:4px;">调整分 ${Number(res.debiased_score).toFixed(1)} vs 本次入选门槛 ${Number(res.topk_cutoff_score).toFixed(1)}</div>
          `;
        }
      } catch (err) {
        box.textContent = err.message;
      }
    });

    // Copy grounded pitch
    $("#btn-copy-pitch").addEventListener("click", async () => {
      await navigator.clipboard.writeText($("#grounded-pitch-pre").textContent || "");
      showToast("已复制确定性选股话术");
    });

    // AI inline ask
    $("#btn-ai-ask").addEventListener("click", async () => {
      if (!state.llm.enabled) {
        openDrawer("#drawer-settings");
        showToast("请先在右侧设置中开启并填写大模型 API");
        return;
      }
      const qTxt = $("#ai-ask-input").value.trim() || `用大白话评估截至 ${fmtDate(state.asOf)} ${state.lastDetail.quote.name}（${state.selectedCode}）的优势、短板与风险。`;
      const ansBox = $("#ai-answer-box");
      ansBox.classList.remove("hidden");
      ansBox.textContent = "AI 正在调用真实行情工具并核验数据…";
      try {
        const useServerKey = !state.llm.apiKey && Boolean(state.bootstrap && state.bootstrap.default_llm && state.bootstrap.default_llm.has_env_key);
        const res = await api("/api/v1/ai/ask", {
          method: "POST",
          body: JSON.stringify({
            question: qTxt,
            task_type: "ask_stock",
            as_of_date: state.asOf,
            base_url: useServerKey ? "" : state.llm.baseUrl,
            model: state.llm.model,
            api_key: state.llm.apiKey,
            api_mode: state.llm.apiMode || "auto",
          }),
        });
        ansBox.textContent = res.answer || "未返回内容";
      } catch (err) {
        ansBox.textContent = `调用失败：${err.message}`;
      }
    });

    // Left rail search & Ctrl+K Command Palette
    bindLiveSearch($("#rail-search-input"), $("#rail-search-dropdown"), (code) => {
      $("#rail-search-input").value = "";
      $("#rail-search-dropdown").classList.add("hidden");
      selectStock(code);
    });
    bindLiveSearch($("#cmd-search-input"), $("#cmd-results"), (code) => {
      closeModals();
      selectStock(code);
    });

    $("#btn-open-cmd").addEventListener("click", () => {
      openModal("#modal-cmd");
      const inp = $("#cmd-search-input");
      inp.value = "";
      inp.focus();
      inp.dispatchEvent(new Event("input"));
    });

    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        $("#btn-open-cmd").click();
      } else if (e.key === "Escape") {
        closeModals();
        closeDrawers();
        closeAllPopovers();
      }
    });

    // Drawers & Modals
    $("#drawer-backdrop").addEventListener("click", closeDrawers);
    $$("[data-close-drawer]").forEach((b) => b.addEventListener("click", closeDrawers));
    $$("[data-close-modal]").forEach((b) => b.addEventListener("click", closeModals));
    $$(".modal").forEach((m) => {
      m.addEventListener("click", (e) => {
        if (e.target === m) closeModals();
      });
    });

    $("#btn-toggle-right-rail").addEventListener("click", () => {
      $("#drawer-backdrop").classList.remove("hidden");
      $("#right-rail").classList.toggle("open");
    });

    // Digest drawer
    $("#btn-open-digest").addEventListener("click", () => {
      openDrawer("#drawer-digest");
      generateDigest();
    });
    $("#btn-gen-digest").addEventListener("click", generateDigest);
    $("#btn-copy-digest-md").addEventListener("click", async () => {
      if (!state.lastDigest) return;
      await navigator.clipboard.writeText(state.lastDigest.markdown);
      showToast("已复制 Markdown 日报");
    });
    $("#btn-copy-digest-txt").addEventListener("click", async () => {
      if (!state.lastDigest) return;
      await navigator.clipboard.writeText(state.lastDigest.plain_text);
      showToast("已复制纯文本日报");
    });
    $("#btn-push-digest").addEventListener("click", async () => {
      const url = $("#digest-webhook-url").value.trim();
      if (!url || !state.lastDigest) {
        showToast("请先输入 Webhook 地址");
        return;
      }
      $("#digest-push-status").textContent = "正在推送…";
      try {
        const res = await api("/api/v1/digests/push", {
          method: "POST",
          body: JSON.stringify({ digest_id: state.lastDigest.digest_id, webhook_url: url }),
        });
        $("#digest-push-status").textContent = res.ok ? `✓ 推送成功 (${res.channel})` : `推送返回状态 ${res.status}`;
      } catch (err) {
        $("#digest-push-status").textContent = `✕ ${err.message}`;
      }
    });

    // Settings drawer
    $("#btn-open-settings").addEventListener("click", () => {
      $("#cfg-use-llm").checked = state.llm.enabled;
      $("#cfg-api-mode").value = state.llm.apiMode || "auto";
      $("#cfg-base-url").value = state.llm.baseUrl;
      $("#cfg-model").value = state.llm.model;
      $("#cfg-api-key").value = state.llm.apiKey;
      $("#cfg-auth-token").value = state.authToken;
      openDrawer("#drawer-settings");
    });
    $("#btn-save-settings").addEventListener("click", () => {
      state.llm = {
        enabled: $("#cfg-use-llm").checked,
        apiMode: $("#cfg-api-mode").value || "auto",
        baseUrl: $("#cfg-base-url").value.trim() || "http://127.0.0.1:8000/v1",
        model: $("#cfg-model").value.trim() || "Qwen/Qwen3.5-4B",
        apiKey: $("#cfg-api-key").value.trim(),
      };
      state.authToken = $("#cfg-auth-token").value.trim();
      saveLlmConfig();
      closeDrawers();
      showToast(state.llm.enabled ? "AI 助手配置已保存（密钥仅存当前会话）" : "已保存（AI 追问未开启）");
    });

    // Batch import modal
    $("#btn-open-import").addEventListener("click", () => {
      $("#import-feedback").classList.add("hidden");
      openModal("#modal-import");
      $("#import-textarea").focus();
    });
    $("#btn-submit-import").addEventListener("click", async () => {
      const raw = $("#import-textarea").value;
      const mode = document.querySelector('input[name="import-mode"]:checked').value;
      try {
        const res = await api(`/api/v1/watchlist/import?as_of=${encodeURIComponent(state.asOf)}`, {
          method: "POST",
          body: JSON.stringify({ raw_text: raw, mode }),
        });
        state.watchlist = res.items || [];
        renderWatchlist();
        syncStarButton();
        const fb = $("#import-feedback");
        fb.classList.remove("hidden");
        const unres = (res.unresolved || []).length ? `；未识别：${res.unresolved.join("、")}` : "";
        fb.textContent = `成功识别并导入 ${res.added_count} 只股票${unres}`;
        if (!res.unresolved.length && res.added_count > 0) {
          setTimeout(closeModals, 650);
          showToast(`已导入 ${res.added_count} 只自选股`);
        }
      } catch (err) {
        showToast(err.message);
      }
    });

    // Backtest, Impact Preview, Active Pool & Replay
    $("#btn-run-bt").addEventListener("click", runBacktest);
    $("#btn-preview-impact").addEventListener("click", runPreviewImpact);
    $("#btn-admit-active").addEventListener("click", () => admitFactor("active"));
    $("#btn-admit-shadow").addEventListener("click", () => admitFactor("shadow"));
    $("#btn-rollback-pool").addEventListener("click", rollbackPool);
    $("#btn-run-repair").addEventListener("click", runRepair);
    $("#select-replay-case").addEventListener("change", (e) => renderReplayCase(Number(e.target.value)));
  }

  /* ---------------- Pro Cookie Auth Gate & Bootstrap ---------------- */
  async function syncProAuthUi() {
    let auth = { authenticated: false, require_login: false, user: null };
    try {
      auth = await api("/api/v1/auth/me");
    } catch {
      /* fallback when auth endpoint unavailable */
    }
    state.auth = auth;
    const locked = Boolean(auth.require_login && !auth.authenticated);
    const gate = $("#pro-login-gate");
    if (gate) gate.classList.toggle("hidden", !locked);
    const btnDesk = $("#btn-pro-desk");
    if (btnDesk) {
      const isAdmin = Boolean(auth.user && auth.user.role === "admin");
      btnDesk.classList.toggle("hidden", !isAdmin);
    }
    const btnLogout = $("#btn-pro-logout");
    if (btnLogout) {
      if (auth.authenticated && auth.user) {
        btnLogout.textContent = `${auth.user.display_name || auth.user.username} · 退出`;
        btnLogout.classList.remove("hidden");
      } else {
        btnLogout.classList.add("hidden");
      }
    }
    return locked;
  }

  async function doProLogin() {
    const errEl = $("#pro-login-err");
    errEl.classList.add("hidden");
    const username = ($("#pro-login-user").value || "").trim();
    const password = $("#pro-login-pass").value || "";
    if (!username || !password) {
      errEl.textContent = "请输入账号和密码。";
      errEl.classList.remove("hidden");
      return;
    }
    const btn = $("#btn-pro-do-login");
    btn.disabled = true;
    btn.textContent = "验证登录中…";
    try {
      await api("/api/v1/auth/login", {
        method: "POST",
        body: JSON.stringify({ username, password, remember_days: 30 }),
      });
      $("#pro-login-pass").value = "";
      const locked = await syncProAuthUi();
      if (!locked) {
        await loadProWorkspace();
        showToast("登录成功，欢迎进入量化回测开发台");
      }
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "登录进入工作台";
    }
  }

  async function doProLogout() {
    try {
      await api("/api/v1/auth/logout", { method: "POST" });
    } catch { /* ignore */ }
    await syncProAuthUi();
    showToast("已安全退出");
  }

  async function loadProWorkspace() {
    const boot = await api("/api/v1/bootstrap");
    state.bootstrap = boot;
    state.asOf = boot.default_as_of;
    state.revealH = boot.default_reveal_h;
    updatePoolBadges(boot.pool_revision, boot.n_builtin_active, boot.n_custom_active);

    $("#data-source-badge").innerHTML = boot.is_demo
      ? `<span class="live-dot demo"></span>仿真演示 · ${boot.n_stocks}只`
      : `<span class="live-dot"></span>A股真实行情 · ${boot.n_stocks}只`;

    $("#settings-data-info").innerHTML = `
      <b>当前数据源：</b><code>${esc(boot.data_path)}</code><br>
      <b>覆盖范围：</b>${esc(boot.date_min)} ~ ${esc(boot.date_max)}（${boot.n_days} 交易日 · ${boot.n_stocks} 只标的）<br>
      <b>活跃策略池：</b>v${boot.pool_revision}（${boot.n_builtin_active} 基础 + ${boot.n_custom_active} 自定义）<br>
      <b>服务端接口鉴权：</b>${boot.auth_required ? "已开启 (需填写 Bearer Token)" : "Cookie 会话鉴权 / 本机模式"}<br>
      <b>经验库版本：</b>v${boot.skills_version}（${boot.skills_count} 条规则）
    `;

    // Populate date & improve-dim selects
    $("#select-as-of").innerHTML = (boot.dates || [])
      .map((d) => `<option value="${esc(d)}" ${d === state.asOf ? "selected" : ""}>${fmtDate(d)}</option>`)
      .join("");
    $("#select-reveal").value = String(state.revealH);
    updateDateButtonLabel();

    $("#select-improve-dim").innerHTML = (boot.dims || [])
      .map((d) => `<option value="${esc(d.key)}">${esc(d.label)}</option>`)
      .join("");

    // Render style pills
    $("#style-pills").innerHTML = (boot.styles || [])
      .map((s) => `<button class="style-pill ${s.key === state.style ? "active" : ""}" data-style="${esc(s.key)}">${esc(s.short)}</button>`)
      .join("");
    $$("#style-pills .style-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        $$("#style-pills .style-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.style = btn.dataset.style;
        loadRecommendations();
      });
    });

    initBacktestTab();

    // Load live workspace data in parallel
    await Promise.all([loadMarketOverview(), loadWatchlist()]);
    await Promise.all([selectStock(state.selectedCode), loadRecommendations()]);
  }

  async function init() {
    applyTheme(state.theme);
    saveLlmConfig();
    bindEvents();
    const btnProLogin = $("#btn-pro-do-login");
    if (btnProLogin) btnProLogin.addEventListener("click", doProLogin);
    const passIn = $("#pro-login-pass");
    if (passIn) passIn.addEventListener("keydown", (e) => { if (e.key === "Enter") doProLogin(); });
    const btnLogout = $("#btn-pro-logout");
    if (btnLogout) btnLogout.addEventListener("click", doProLogout);

    const locked = await syncProAuthUi();
    if (locked) {
      const uIn = $("#pro-login-user");
      if (uIn) uIn.focus();
      return;
    }
    await loadProWorkspace();
  }

  document.addEventListener("DOMContentLoaded", () => {
    init().catch((err) => showToast(`初始化失败：${err.message}`));
  });
})();
