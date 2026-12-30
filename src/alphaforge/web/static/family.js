/* AlphaForge Family Mobile Edition — Zero-Config Parents Stock Check & DeepSeek Quota Client */

(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const state = {
    boot: null,
    auth: null,
    asOf: "",
    lookback: 60,
    selectedCode: "",
    style: "defensive_value",
    watchlist: [],
    lastDetail: null,
    lastReview: null,
    holdingEditCode: "",
    chart: null,
    chartRo: null,
    fontLarge: localStorage.getItem("af_family_large_font") === "1",
  };

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(v, d = 2, suf = "") {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
    return `${Number(v).toFixed(d)}${suf}`;
  }

  function fmtPct(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
    const n = Number(v);
    return `${n >= 0 ? "+" : ""}${n.toFixed(2)}%`;
  }

  function pctCls(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "flat";
    const n = Number(v);
    return n > 0.005 ? "up" : n < -0.005 ? "down" : "flat";
  }

  function fmtPe(v) {
    if (v === null || v === undefined) return "--";
    if (v < 0) return "亏损";
    if (v > 999) return ">999";
    return Number(v).toFixed(1);
  }

  function fmtMvWan(v) {
    if (v === null || v === undefined || v <= 0) return "--";
    const yi = v / 1e4;
    return yi >= 100 ? `${Math.round(yi).toLocaleString()}亿` : `${yi.toFixed(1)}亿`;
  }

  let toastTimer = null;
  function toast(msg) {
    const el = $("#m-toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 2500);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(data.detail || `请求失败 (${res.status})`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function applyFontMode() {
    document.documentElement.setAttribute("data-font", state.fontLarge ? "large" : "normal");
    localStorage.setItem("af_family_large_font", state.fontLarge ? "1" : "0");
    const btn = $("#btn-font-toggle");
    btn.classList.toggle("active", state.fontLarge);
    btn.textContent = state.fontLarge ? "标准字" : "大字";
  }

  /* ---------------- Sheets & Navigation ---------------- */
  function openSheet(id) {
    $("#sheet-backdrop").classList.remove("hidden");
    $$(".sheet").forEach((s) => s.classList.add("hidden"));
    $(id).classList.remove("hidden");
  }

  function closeSheets() {
    $("#sheet-backdrop").classList.add("hidden");
    $$(".sheet").forEach((s) => s.classList.add("hidden"));
  }

  function switchTab(tabName) {
    $$(".m-tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${tabName}`));
    $$(".bnav-btn").forEach((b) => b.classList.toggle("active", b.dataset.mtab === tabName));
    window.scrollTo({ top: 0, behavior: "instant" });
    if (tabName === "review") loadDailyReview();
    if (tabName === "picks") loadPicks();
    if (tabName === "watchlist") {
      renderWatchlistTab();
      loadHoldingsHealth();
    }
  }

  /* ---------------- Auth & DeepSeek Quota Status ---------------- */
  async function loadAuth() {
    state.auth = await api("/api/v1/auth/me");
    renderAuthUi();
  }

  function renderAuthUi() {
    const a = state.auth || {};
    const u = a.user;
    const btnAuth = $("#btn-auth-open");
    const btnAdmin = $("#btn-admin-open");
    const aiBadge = $("#f-ai-quota-badge");
    const aiSub = $("#f-ai-status");

    if (a.app_mode === "pro") {
      $("#pro-link-wrap").classList.remove("hidden");
    } else {
      $("#pro-link-wrap").classList.add("hidden");
    }

    if (u) {
      btnAuth.textContent = u.display_name || u.username;
      btnAuth.classList.remove("pill-primary");
      btnAuth.classList.add("active");
      btnAdmin.classList.toggle("hidden", u.role !== "admin");
      const btnDesk = $("#btn-desk-open");
      if (btnDesk) btnDesk.classList.toggle("hidden", u.role !== "admin");

      const rem = Number(u.ai_remaining_today ?? 0);
      const lim = Number(u.daily_ai_limit ?? 0);
      aiBadge.textContent = `今日剩 ${rem}/${lim} 次`;
      aiBadge.className = `badge ${rem > 0 ? "badge-blue" : "badge-warn"}`;
      aiSub.textContent = a.ai_configured
        ? `已连接 ${a.ai_provider || "AI"} 顾问（服务端已配好，直接提问即可）`
        : "基础体检已开启；管理员暂未在服务端配置 AI 密钥";

      $("#f-wl-title").textContent = `${u.display_name}的自选股`;
      $("#f-wl-desc").textContent = "已云端保存，手机电脑换设备也不丢";
      $("#btn-wl-login-hint").classList.add("hidden");
    } else {
      btnAuth.textContent = "登录";
      btnAuth.classList.remove("active");
      btnAuth.classList.add("pill-primary");
      btnAdmin.classList.add("hidden");
      const btnDesk = $("#btn-desk-open");
      if (btnDesk) btnDesk.classList.add("hidden");

      aiBadge.textContent = "登录后可用";
      aiBadge.className = "badge badge-slate";
      aiSub.textContent = "使用家人给您的账号登录即可提问，无需配置 API";

      $("#f-wl-title").textContent = "常用参考自选";
      $("#f-wl-desc").textContent = "登录专属账号后，可保存您自己的自选股";
      $("#btn-wl-login-hint").classList.remove("hidden");
    }
  }

  function openLoginSheet() {
    $("#login-error").classList.add("hidden");
    const u = state.auth && state.auth.user;
    if (u) {
      $("#login-sheet-title").textContent = `当前账号：${u.display_name}`;
      $("#login-sheet-sub").textContent = "您的专属账号已登录，浏览器会自动记住 30 天";
      $("#login-form-area").classList.add("hidden");
      $("#account-info-area").classList.remove("hidden");
      $("#acct-summary-box").innerHTML = `
        <b>登录名：</b>${esc(u.username)}<br>
        <b>身份：</b>${u.role === "admin" ? "管理员（可建号与调额度）" : "家庭成员"}<br>
        <b>今日 AI 顾问额度：</b>已用 ${u.ai_used_today} 次 · 剩余 <b>${u.ai_remaining_today} / ${u.daily_ai_limit}</b> 次
      `;
    } else {
      $("#login-sheet-title").textContent = "登录家人专属账号";
      $("#login-sheet-sub").textContent = "登录一次可保持 30 天，直接用 AI 顾问与个人自选，不用填任何 API";
      $("#login-form-area").classList.remove("hidden");
      $("#account-info-area").classList.add("hidden");
    }
    openSheet("#sheet-login");
  }

  async function doLogin() {
    const errEl = $("#login-error");
    errEl.classList.add("hidden");
    const username = $("#login-username").value.trim();
    const password = $("#login-password").value;
    if (!username || !password) {
      errEl.textContent = "请输入账号名称和密码。";
      errEl.classList.remove("hidden");
      return;
    }
    const btn = $("#btn-do-login");
    btn.disabled = true;
    btn.textContent = "登录中…";
    try {
      await api("/api/v1/auth/login", {
        method: "POST",
        body: JSON.stringify({ username, password, remember_days: 30 }),
      });
      $("#login-password").value = "";
      await loadAuth();
      await loadWatchlist();
      syncStarButton();
      closeSheets();
      toast(`欢迎回来，${state.auth.user.display_name}`);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "确认登录";
    }
  }

  function syncLoginGate() {
    const locked = Boolean(state.auth && state.auth.require_login && !state.auth.authenticated);
    $("#login-gate").classList.toggle("hidden", !locked);
    return locked;
  }

  async function doGateLogin() {
    const errEl = $("#gate-error");
    errEl.classList.add("hidden");
    const username = $("#gate-username").value.trim();
    const password = $("#gate-password").value;
    if (!username || !password) {
      errEl.textContent = "请输入专属账号和密码。";
      errEl.classList.remove("hidden");
      return;
    }
    const btn = $("#btn-gate-login");
    btn.disabled = true;
    btn.textContent = "验证登录中…";
    try {
      await api("/api/v1/auth/login", {
        method: "POST",
        body: JSON.stringify({ username, password, remember_days: 30 }),
      });
      $("#gate-password").value = "";
      await loadAuth();
      syncLoginGate();
      await initData();
      startForegroundFastPoll();
      toast(`欢迎回来，${state.auth.user.display_name}`);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
      btn.textContent = "进入家享诊股";
    }
  }

  async function doLogout() {
    await api("/api/v1/auth/logout", { method: "POST" });
    await loadAuth();
    closeSheets();
    if (syncLoginGate()) {
      toast("已安全退出账号");
      return;
    }
    await loadWatchlist();
    syncStarButton();
    toast("已安全退出账号");
  }

  /* ---------------- Watchlist & Search ---------------- */
  async function loadWatchlist() {
    const res = await api(`/api/v1/watchlist?as_of=${encodeURIComponent(state.asOf)}`);
    state.watchlist = res.items || [];
    if (!state.selectedCode && state.watchlist.length) {
      state.selectedCode = state.watchlist[0].ts_code;
    }
    renderQuickChips();
    renderWatchlistTab();
  }

  function renderQuickChips() {
    const wrap = $("#m-quick-chips");
    if (!state.watchlist.length) {
      wrap.innerHTML = "";
      wrap.classList.add("hidden");
      return;
    }
    wrap.classList.remove("hidden");
    wrap.innerHTML = state.watchlist
      .slice(0, 8)
      .map(
        (w) =>
          `<button class="q-chip ${w.ts_code === state.selectedCode ? "active" : ""}" data-code="${esc(w.ts_code)}">${esc(w.name)}</button>`
      )
      .join("");
    $$("#m-quick-chips .q-chip").forEach((b) => {
      b.addEventListener("click", () => selectStock(b.dataset.code));
    });
  }

  function renderWatchlistTab() {
    const box = $("#f-wl-list");
    const loggedIn = Boolean(state.auth && state.auth.user);
    const clearBtn = $("#btn-wl-clear");
    if (clearBtn) {
      clearBtn.classList.toggle("hidden", !loggedIn || !state.watchlist.length);
    }
    if (!state.watchlist.length) {
      box.innerHTML = `<div class="card-desc" style="text-align:center;padding:28px 0;">还没有添加自选股<br/>在「查股体检」搜股票后，点右上角 <b>☆ 加自选</b> 即可收藏</div>`;
      return;
    }
    box.innerHTML = state.watchlist
      .map(
        (w) => {
          const hTxt = w.holding && w.holding.shares > 0
            ? ` · 持 ${Math.round(w.holding.shares)}股 (成本${fmtNum(w.holding.cost_price)})`
            : "";
          const liveTag = w.is_live ? `<span class="live-pill">实时</span>` : "";
          return `
        <div class="wl-item" data-code="${esc(w.ts_code)}">
          <div>
            <div class="pick-name">${esc(w.name)}${liveTag}</div>
            <div class="pick-meta">${esc(w.ts_code)} · ${esc(w.industry)}${esc(hTxt)}</div>
          </div>
          <div style="display:flex;align-items:center;gap:8px;">
            <div style="text-align:right;">
              <div style="font-size:16.5px;font-weight:700;">${fmtNum(w.close)}</div>
              <div class="${pctCls(w.pct_chg)}" style="font-size:13px;font-weight:600;">${fmtPct(w.pct_chg)}</div>
            </div>
            ${loggedIn ? `<button class="wl-hold-btn" data-hold="${esc(w.ts_code)}" data-hname="${esc(w.name)}">${w.holding ? "改持仓" : "记持仓"}</button><button class="wl-del-btn" data-rm="${esc(w.ts_code)}">移出</button>` : ""}
          </div>
        </div>
      `;
        }
      )
      .join("");

    $$("#f-wl-list .wl-item").forEach((row) => {
      row.addEventListener("click", (e) => {
        if (e.target.closest("[data-rm]") || e.target.closest("[data-hold]")) return;
        selectStock(row.dataset.code);
        switchTab("check");
      });
    });
    $$("#f-wl-list [data-hold]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        openHoldingSheet(btn.dataset.hold, btn.dataset.hname);
      });
    });
    $$("#f-wl-list [data-rm]").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        await toggleStar(btn.dataset.rm);
      });
    });
  }

  function openHoldingSheet(code, name) {
    state.holdingEditCode = code;
    const found = state.watchlist.find((x) => x.ts_code === code);
    const h = found && found.holding ? found.holding : null;
    $("#hold-sheet-sub").textContent = `${name}（${code}）· 仅保存在您个人账号，填 0 可清空`;
    $("#hold-cost-input").value = h ? String(h.cost_price) : "";
    $("#hold-shares-input").value = h ? String(Math.round(h.shares)) : "";
    openSheet("#sheet-holding");
  }

  async function saveHolding(clearMode = false) {
    if (!state.holdingEditCode) return;
    const cost = clearMode ? 0 : Number($("#hold-cost-input").value || 0);
    const shares = clearMode ? 0 : Number($("#hold-shares-input").value || 0);
    try {
      const res = await api(`/api/v1/family/holdings?as_of=${encodeURIComponent(state.asOf)}`, {
        method: "POST",
        body: JSON.stringify({ ts_code: state.holdingEditCode, cost_price: cost, shares }),
      });
      closeSheets();
      await loadWatchlist();
      renderHoldingsHealth(res.health);
      toast(clearMode || shares <= 0 ? "已清除该股持仓记录" : "持仓已保存，风控体检已更新");
    } catch (err) {
      toast(err.message);
    }
  }

  async function loadHoldingsHealth() {
    if (!state.auth || !state.auth.user || !state.asOf) {
      $("#f-holdings-card").classList.add("hidden");
      return;
    }
    try {
      const res = await api(`/api/v1/family/holdings/health?as_of=${encodeURIComponent(state.asOf)}`);
      renderHoldingsHealth(res);
    } catch {
      $("#f-holdings-card").classList.add("hidden");
    }
  }

  function renderHoldingsHealth(h) {
    const card = $("#f-holdings-card");
    if (!h || !h.has_holdings) {
      card.classList.add("hidden");
      return;
    }
    card.classList.remove("hidden");
    $("#f-hold-count-badge").textContent = `${h.count} 只持仓`;
    const pnlCls = pctCls(h.total_pnl_rmb);
    const pnlSign = Number(h.total_pnl_rmb) >= 0 ? "+" : "";
    $("#f-hold-kpis").innerHTML = `
      <div class="hold-kpi"><span>总市值(元)</span><b>${Math.round(h.total_market_value).toLocaleString()}</b></div>
      <div class="hold-kpi"><span>累计盈亏</span><b class="${pnlCls}">${pnlSign}${Math.round(h.total_pnl_rmb).toLocaleString()}</b></div>
      <div class="hold-kpi"><span>总收益率</span><b class="${pnlCls}">${fmtPct(h.total_pnl_pct)}</b></div>
    `;
    $("#f-hold-checks").innerHTML = (h.checks || [])
      .map((c) => {
        const icon = c.status === "pass" ? "🟢" : c.status === "fail" ? "🔴" : "🟡";
        return `<div class="hold-chk-row ${esc(c.status)}">${icon} <b>${esc(c.name)}</b>：${esc(c.note)}</div>`;
      })
      .join("");
  }

  function syncStarButton() {
    const inWl = state.watchlist.some((w) => w.ts_code === state.selectedCode);
    const btn = $("#btn-f-star");
    btn.textContent = inWl ? "★ 已自选" : "☆ 加自选";
    btn.classList.toggle("starred", inWl);
  }

  async function toggleStar(code) {
    if (!state.auth || !state.auth.user) {
      openLoginSheet();
      toast("请先登录专属账号，即可保存您的自选股");
      return;
    }
    try {
      const res = await api(`/api/v1/family/watchlist/toggle?as_of=${encodeURIComponent(state.asOf)}`, {
        method: "POST",
        body: JSON.stringify({ ts_code: code }),
      });
      state.watchlist = res.items || [];
      renderQuickChips();
      renderWatchlistTab();
      syncStarButton();
      toast(res.in_watchlist ? "已加入您的自选股" : "已移出自选股");
    } catch (err) {
      if (err.status === 401) openLoginSheet();
      toast(err.message);
    }
  }

  let searchTimer = null;
  function bindSearch() {
    const inp = $("#m-search-input");
    const clr = $("#btn-search-clear");
    const box = $("#m-search-results");

    inp.addEventListener("input", () => {
      const q = inp.value.trim();
      clr.classList.toggle("hidden", !q);
      clearTimeout(searchTimer);
      if (!q) {
        box.classList.add("hidden");
        return;
      }
      searchTimer = setTimeout(async () => {
        try {
          const res = await api(`/api/v1/stocks/search?q=${encodeURIComponent(q)}&as_of=${encodeURIComponent(state.asOf)}&limit=8`);
          const items = res.items || [];
          if (!items.length) {
            box.innerHTML = `<div class="card-desc" style="padding:12px;text-align:center;">没找到这只股票，试试中文名或代码（如 600519）</div>`;
          } else {
            box.innerHTML = items
              .map(
                (it) => `
                <div class="sr-row" data-code="${esc(it.ts_code)}">
                  <div><span class="sr-name">${esc(it.name)}</span><span class="sr-sub">${esc(it.ts_code)} · ${esc(it.industry)}</span></div>
                  <div class="${pctCls(it.pct_chg)}" style="font-weight:700;">${fmtNum(it.close)} (${fmtPct(it.pct_chg)})</div>
                </div>
              `
              )
              .join("");
          }
          box.classList.remove("hidden");
          $$("#m-search-results .sr-row").forEach((r) => {
            r.addEventListener("click", () => {
              inp.value = "";
              clr.classList.add("hidden");
              box.classList.add("hidden");
              selectStock(r.dataset.code);
            });
          });
        } catch (err) {
          toast(err.message);
        }
      }, 150);
    });

    clr.addEventListener("click", () => {
      inp.value = "";
      clr.classList.add("hidden");
      box.classList.add("hidden");
      inp.focus();
    });
  }

  /* ---------------- Stock Health Detail & Signal Cards ---------------- */
  async function selectStock(code, forceRefresh = false, silent = false) {
    if (!code) return;
    const isSame = code === state.selectedCode;
    state.selectedCode = code;
    if (!silent) {
      renderQuickChips();
      syncStarButton();
      $("#f-ai-reply").classList.add("hidden");
    }
    try {
      const detail = await api(
        `/api/v1/family/stocks/${encodeURIComponent(code)}?as_of=${encodeURIComponent(state.asOf)}&lookback=${state.lookback}${forceRefresh ? "&refresh=1" : ""}`
      );
      if (state.selectedCode !== code) return;
      state.lastDetail = detail;
      renderDetail(detail, silent && isSame);
      if (!silent) {
        loadAnnouncements(detail.quote.ts_code);
      }
    } catch (err) {
      if (!silent) toast(err.message);
    }
  }

  async function loadAnnouncements(code) {
    const box = $("#f-ann-list");
    const badge = $("#f-ann-badge");
    if (!box) return;
    badge.className = "badge badge-slate";
    badge.textContent = "扫描中";
    box.innerHTML = `<div class="card-desc">正在检查最新官方公告…</div>`;
    try {
      const res = await api(`/api/v1/family/stocks/${encodeURIComponent(code)}/announcements?limit=5`);
      const items = res.items || [];
      if (!items.length) {
        badge.textContent = "暂无公告";
        box.innerHTML = `<div class="card-desc">近期未拉取到公开公告（不影响核心行情体检）。</div>`;
        return;
      }
      if (res.risk_count > 0) {
        badge.className = "badge badge-fail";
        badge.textContent = `⚠ 发现 ${res.risk_count} 条警示`;
      } else {
        badge.className = "badge badge-pass";
        badge.textContent = "近期无雷区关键词";
      }
      box.innerHTML = items
        .map((it) => {
          const bCls = it.level === "risk" ? "badge-fail" : it.level === "good" ? "badge-pass" : "badge-slate";
          return `
            <div class="ann-row ann-${esc(it.level)}">
              <div class="ann-top">
                <span class="ann-date">${esc(it.date)}</span>
                <span class="badge ${bCls}">${esc(it.tag)}</span>
              </div>
              <div class="ann-title">${esc(it.title)}</div>
              <div class="ann-actions">
                <button class="ann-ai-btn" data-ann-q="${esc(it.title)}">🤖 翻译人话</button>
                ${it.url ? `<a class="text-link" style="font-size:12.5px;" href="${esc(it.url)}" target="_blank" rel="noopener">看原文 →</a>` : ""}
              </div>
            </div>
          `;
        })
        .join("");
      box.querySelectorAll("[data-ann-q]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const q = `请用大白话给股票小白解释一下这条最新公告意味着什么、是利好还是需要防备的风险：「${btn.dataset.annQ.slice(0, 120)}」`;
          $("#f-ai-reply").scrollIntoView({ behavior: "smooth", block: "center" });
          askFamilyAI(q);
        });
      });
    } catch {
      badge.textContent = "暂不可用";
      box.innerHTML = `<div class="card-desc">公告接口暂时繁忙，稍后可重试。</div>`;
    }
  }

  /* ---------------- Two-Stock PK Comparison Sheet ---------------- */
  function openCompareSheet() {
    if (!state.lastDetail) return;
    const qa = state.lastDetail.quote;
    $("#cmp-a-label").textContent = `${qa.name}（${qa.ts_code} · ${qa.industry}）`;
    $("#cmp-search-input").value = "";
    $("#cmp-search-results").classList.add("hidden");
    $("#cmp-result-box").innerHTML = `<div class="card-desc" style="text-align:center;padding:18px 0;">点上面同行股票或搜索任意股票，立即生成偏保守 PK 对比表</div>`;

    const peers = state.lastDetail.peers || [];
    const chips = $("#cmp-peer-chips");
    chips.innerHTML = peers
      .map((p) => `<button class="q-chip" data-cmp-b="${esc(p.ts_code)}">vs ${esc(p.name)}</button>`)
      .join("");
    chips.querySelectorAll("[data-cmp-b]").forEach((b) => {
      b.addEventListener("click", () => runCompare(qa.ts_code, b.dataset.cmpB));
    });
    openSheet("#sheet-compare");
  }

  async function runCompare(codeA, codeB) {
    const box = $("#cmp-result-box");
    box.innerHTML = `<div class="card-desc">正在按两层五维模型对比中…</div>`;
    $("#cmp-search-results").classList.add("hidden");
    try {
      const d = await api(
        `/api/v1/family/compare?code_a=${encodeURIComponent(codeA)}&code_b=${encodeURIComponent(codeB)}&as_of=${encodeURIComponent(state.asOf)}`
      );
      const warnCls = d.overall_winner === "none" ? " cmp-warn" : "";
      const rowsHtml = (d.rows || [])
        .map(
          (r) => `
          <tr>
            <td>${esc(r.label)}</td>
            <td class="${r.winner === "a" ? "cmp-win" : ""}">${esc(r.a_text)}</td>
            <td class="${r.winner === "b" ? "cmp-win" : ""}">${esc(r.b_text)}</td>
          </tr>
        `
        )
        .join("");
      box.innerHTML = `
        <div class="cmp-summary${warnCls}">${esc(d.summary)}</div>
        <table class="cmp-table">
          <thead>
            <tr>
              <th>对比维度</th>
              <th>${esc(d.a.quote.name)}<br/><span style="font-size:11.5px;color:var(--muted);">${esc(d.a.health.grade_label)}</span></th>
              <th>${esc(d.b.quote.name)}<br/><span style="font-size:11.5px;color:var(--muted);">${esc(d.b.health.grade_label)}</span></th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      `;
    } catch (err) {
      box.innerHTML = `<div class="err-txt">${esc(err.message)}</div>`;
    }
  }

  function renderDetail(detail, silentUpdate = false) {
    const q = detail.quote;
    const h = detail.health;
    const items = detail.rules || [];

    $("#f-name").textContent = q.name;
    const statusLabel = q.is_live
      ? `<span class="live-pill">🟢 盘中实时 ${esc(q.quote_time || "")} · 10秒自动刷</span>`
      : `截至 ${esc(q.as_of_formatted)} 收盘`;
    $("#f-code").innerHTML = `${esc(q.ts_code)} · ${statusLabel}`;
    $("#f-industry").textContent = q.industry;
    const aiHint = $("#f-ai-target-hint");
    if (aiHint) {
      aiHint.textContent = `📌 当前提问针对上方搜索/查看的股票：${q.name}（${q.ts_code}）`;
    }
    const aiInput = $("#f-ai-input");
    if (aiInput) {
      aiInput.placeholder = `直接针对「${q.name}」提问，如：现在能买吗？`;
    }
    syncStarButton();

    const cls = pctCls(q.pct_chg);
    $("#f-close").className = `hero-price ${cls}`;
    $("#f-close").textContent = fmtNum(q.close);
    $("#f-delta").className = `hero-delta ${cls}`;
    const chgSign = q.change !== null && q.change >= 0 ? "+" : "";
    $("#f-delta").textContent = `${q.change !== null ? chgSign + Number(q.change).toFixed(2) : "--"}  (${fmtPct(q.pct_chg)})`;

    // Circular health score ring (5 conservative tiers)
    const score = Math.max(0, Math.min(100, Number(h.score || 0)));
    $("#f-score").textContent = Math.round(score);
    const ring = $("#f-ring-fg");
    ring.style.strokeDashoffset = (226.2 * (1 - score / 100)).toFixed(1);
    const ringColorMap = {
      good: "#059669",
      warn: "#D97706",
      caution: "#EA580C",
      bad: "#DC2626",
    };
    ring.style.stroke = ringColorMap[h.grade_code] || "#2563EB";

    const passCnt = Number(h.pass_count || 0);
    const failCnt = Number(h.fail_count || 0);
    const verdictEl = $("#f-verdict-banner");
    verdictEl.className = `verdict-banner v-${h.grade_code}`;
    verdictEl.textContent = `${h.verdict}`;

    $("#f-position-cap").textContent = h.position_cap || "--";
    $("#f-action-guide").textContent = h.action_guide || "--";

    const rfs = h.risk_flags || [];
    const riskRow = $("#f-risk-row");
    if (rfs.length) {
      riskRow.classList.remove("hidden");
      riskRow.innerHTML = rfs.map((rf) => `<span class="badge badge-fail">⚠ ${esc(rf.label)}</span>`).join("");
    } else {
      riskRow.classList.add("hidden");
    }

    const capAlert = $("#f-cap-alert");
    const hCaps = h.hard_caps || [];
    if (capAlert) {
      if (hCaps.length) {
        capAlert.classList.remove("hidden");
        capAlert.innerHTML = `🛡️ <b>第一层硬风控门禁已触发（总分封顶 ≤ ${Math.round(h.hard_cap)} 分）</b>：<br/>` +
          hCaps.map((c) => `• ${esc(c.label)}：${esc(c.tip)}`).join("<br/>");
      } else {
        capAlert.classList.add("hidden");
      }
    }

    const dvLabel = q.dv_ttm !== null && q.dv_ttm !== undefined
      ? (q.payout_ratio !== null && q.payout_ratio !== undefined ? `${fmtNum(q.dv_ttm, 2, "%")} / ${Math.round(q.payout_ratio)}%` : fmtNum(q.dv_ttm, 2, "%"))
      : "--";
    $("#f-mini-stats").innerHTML = [
      { l: "市盈率 PE", v: fmtPe(q.pe_ttm) },
      { l: "隐含 ROE", v: q.implied_roe !== null && q.implied_roe !== undefined ? `${fmtNum(q.implied_roe, 1, "%")}` : (q.pe_ttm !== null && q.pe_ttm <= 0 ? "亏损" : "--") },
      { l: "股息 / 支付率", v: dvLabel },
      { l: "120日最大回撤", v: q.max_dd_120 !== null && q.max_dd_120 !== undefined ? `${fmtNum(q.max_dd_120, 1, "%")}` : "--" },
    ]
      .map((x) => `<div class="ms-item"><div class="ms-lbl">${x.l}</div><div class="ms-val">${x.v}</div></div>`)
      .join("");

    // Two-Layer Five-Dimension continuous progress bars
    const sumBadge = $("#f-chk-summary");
    sumBadge.className = `badge ${hCaps.length > 0 || failCnt > 0 ? "badge-fail" : passCnt >= 3 ? "badge-pass" : "badge-warn"}`;
    sumBadge.textContent = hCaps.length > 0 ? `硬封顶 ≤${Math.round(h.hard_cap)}分` : `${passCnt}/${items.length} 维优秀`;

    $("#f-signal-list").innerHTML = items
      .map((it) => {
        const ico = it.status === "pass" ? "✓" : it.status === "fail" ? "!" : it.status === "warn" ? "注" : "–";
        const bCls = it.status === "pass" ? "badge-pass" : it.status === "fail" ? "badge-fail" : "badge-warn";
        const pctW = it.score_100 !== null && it.score_100 !== undefined ? Math.max(4, Math.min(100, Number(it.score_100))) : 50;
        const ptsTxt = it.points !== null && it.points !== undefined ? `${Number(it.points).toFixed(1)}/${it.weight}分` : `--/${it.weight}分`;
        return `
          <div class="sig-item sig-${esc(it.status)}">
            <div class="sig-dot">${ico}</div>
            <div class="sig-body">
              <div class="sig-top">
                <span class="sig-name">${esc(it.name)}</span>
                <span class="dim-pts">${ptsTxt}</span>
                <span class="badge ${bCls}">${esc(it.status_label)}</span>
              </div>
              <div class="dim-bar-track"><div class="dim-bar-fill ${esc(it.status)}" style="width:${pctW}%"></div></div>
              <div class="sig-obs">${esc(it.observed)}</div>
              <div class="sig-note">${esc(it.note)}</div>
            </div>
          </div>
        `;
      })
      .join("");

    // Plain pros & cons
    $("#f-rank-desc").textContent = `${q.industry}行业 · 两层五维连续保守评分（总分 ${score.toFixed(1)} / 100）`;
    const pos = h.pros || [];
    const neg = h.cons || [];
    $("#f-pros-list").innerHTML = pos.length
      ? pos.map((c) => `<div class="plain-line">• <b>${esc(c.title)}</b>：${esc(c.note)}</div>`).join("")
      : `<div class="plain-line">各项表现较均衡，暂无特别突出项。</div>`;
    $("#f-cons-list").innerHTML = neg.length
      ? neg.map((c) => `<div class="plain-line">• <b>${esc(c.title)}</b>：${esc(c.note)}</div>`).join("")
      : `<div class="plain-line">未发现明显硬伤，但仍需留意大盘整体波动，不建议单股重仓。</div>`;

    if (!silentUpdate || !state.chart) {
      renderKline(detail.bars || []);
    } else if (detail.bars && detail.bars.length) {
      const last = detail.bars[detail.bars.length - 1];
      $("#f-kline-readout").textContent = `${last.time} 收 ${fmtNum(last.close)} · 5日均 ${fmtNum(last.ma5)} · 20日均 ${fmtNum(last.ma20)}`;
    }
  }

  function renderKline(bars) {
    const container = $("#f-kline-chart");
    if (state.chartRo) { state.chartRo.disconnect(); state.chartRo = null; }
    if (state.chart) { state.chart.remove(); state.chart = null; }
    container.innerHTML = "";
    if (!bars.length || !window.LightweightCharts) return;

    const last = bars[bars.length - 1];
    $("#f-kline-readout").textContent = `${last.time} 收 ${fmtNum(last.close)} · 5日均 ${fmtNum(last.ma5)} · 20日均 ${fmtNum(last.ma20)}`;

    const chart = window.LightweightCharts.createChart(container, {
      width: container.clientWidth || 340,
      height: 220,
      layout: { background: { color: "#FFFFFF" }, textColor: "#7B8597", fontSize: 11 },
      grid: { vertLines: { visible: false }, horzLines: { color: "#F1F5F9" } },
      rightPriceScale: { borderColor: "#E8ECF2", scaleMargins: { top: 0.08, bottom: 0.16 } },
      timeScale: { borderColor: "#E8ECF2", timeVisible: false, fixLeftEdge: true, fixRightEdge: true },
    });
    const cs = chart.addCandlestickSeries({
      upColor: "#DC2626",
      downColor: "#059669",
      borderUpColor: "#DC2626",
      borderDownColor: "#059669",
      wickUpColor: "#DC2626",
      wickDownColor: "#059669",
    });
    cs.setData(bars.map((b) => ({ time: b.time, open: b.open, high: b.high, low: b.low, close: b.close })));
    const ma5 = chart.addLineSeries({ color: "#F59E0B", lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false });
    ma5.setData(bars.filter((b) => b.ma5 !== null).map((b) => ({ time: b.time, value: b.ma5 })));
    const ma20 = chart.addLineSeries({ color: "#2563EB", lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false });
    ma20.setData(bars.filter((b) => b.ma20 !== null).map((b) => ({ time: b.time, value: b.ma20 })));
    chart.timeScale().fitContent();

    state.chart = chart;
    state.chartRo = new ResizeObserver(() => {
      if (state.chart && container.clientWidth > 0) state.chart.applyOptions({ width: container.clientWidth });
    });
    state.chartRo.observe(container);
  }

  /* ---------------- Server-Funded DeepSeek AI Advisor ---------------- */
  async function askFamilyAI(questionText) {
    if (!state.auth || !state.auth.user) {
      openLoginSheet();
      toast("请先登录专属账号再使用 AI 顾问");
      return;
    }
    const q = (questionText || $("#f-ai-input").value || "").trim();
    const replyBox = $("#f-ai-reply");
    replyBox.classList.remove("hidden");
    replyBox.textContent = "AI 顾问正在核对行情数据并组织大白话解读，请稍候几秒…";
    const btn = $("#btn-f-ai-ask");
    btn.disabled = true;
    try {
      const res = await api("/api/v1/family/ai/ask", {
        method: "POST",
        body: JSON.stringify({
          ts_code: state.selectedCode,
          question: q,
          as_of_date: state.asOf,
        }),
      });
      replyBox.innerHTML = esc(res.answer).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
      $("#f-ai-input").value = "";
      if (state.auth && state.auth.user) {
        state.auth.user.ai_used_today = res.used_today;
        state.auth.user.ai_remaining_today = res.remaining_today;
        state.auth.user.daily_ai_limit = res.daily_limit;
        renderAuthUi();
      }
    } catch (err) {
      if (err.status === 401) openLoginSheet();
      replyBox.textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  }

  /* ---------------- Tab: Daily Market Review ---------------- */
  async function loadDailyReview() {
    if (!state.asOf) return;
    try {
      const d = await api(`/api/v1/family/daily-review?as_of=${encodeURIComponent(state.asOf)}`);
      state.lastReview = d;
      $("#rev-date-sub").textContent = `${d.as_of_formatted} 收盘大盘回顾 · 共统计 ${d.breadth.active_count} 只 A 股`;

      const moodBadge = $("#rev-mood-badge");
      moodBadge.textContent = d.mood_label;
      const moodCls =
        d.mood_code === "hot" || d.mood_code === "warm"
          ? "badge-up"
          : d.mood_code === "cold" || d.mood_code === "cool"
            ? "badge-down"
            : "badge-warn";
      moodBadge.className = `badge ${moodCls}`;

      const hl = $("#rev-headline");
      hl.textContent = d.headline;
      hl.className = `verdict-banner ${
        d.mood_code === "hot" || d.mood_code === "warm"
          ? "good"
          : d.mood_code === "cold" || d.mood_code === "cool"
            ? "bad"
            : "warn"
      }`;

      const th = d.thermometer;
      if (th) {
        const sc = Math.max(0, Math.min(100, Number(th.score || 50)));
        $("#rev-thermo-val").textContent = `${sc.toFixed(0)}° · ${th.label}`;
        $("#rev-thermo-pin").style.left = `${sc}%`;
        const peBit = th.pe_median ? `全市场中位PE ${th.pe_median}倍` + (th.pe_hist_pct !== null ? `（历史 ${th.pe_hist_pct}% 分位）` : "") + "；" : "";
        $("#rev-thermo-advice").textContent = `${peBit}${th.position_advice || ""}`;
      }

      const idxWrap = $("#rev-indices");
      const idxs = d.indices || [];
      if (idxs.length) {
        idxWrap.classList.remove("hidden");
        idxWrap.innerHTML = idxs
          .map(
            (x) => `
            <div class="idx-tile">
              <div class="idx-name">${esc(x.name)}</div>
              <div class="idx-val ${pctCls(x.pct_chg)}">${fmtNum(x.close)}</div>
              <div class="idx-chg ${pctCls(x.pct_chg)}">${x.change !== null && x.change !== undefined ? (x.change >= 0 ? "+" : "") + fmtNum(x.change) : ""} (${fmtPct(x.pct_chg)})</div>
            </div>
          `
          )
          .join("");
      } else {
        idxWrap.classList.add("hidden");
        idxWrap.innerHTML = "";
      }

      const b = d.breadth;
      $("#rev-up-lbl").textContent = `🔴 涨 ${b.advancers} 家 (${b.up_ratio}%)`;
      $("#rev-flat-lbl").textContent = `平 ${b.unchanged}`;
      $("#rev-down-lbl").textContent = `🟢 跌 ${b.decliners} 家 (${b.down_ratio}%)`;
      $("#rev-bar-up").style.width = `${b.up_ratio}%`;
      $("#rev-bar-flat").style.width = `${b.flat_ratio}%`;
      $("#rev-bar-down").style.width = `${b.down_ratio}%`;

      const medEl = $("#rev-median");
      medEl.textContent = fmtPct(b.median_pct);
      medEl.className = pctCls(b.median_pct);
      $("#rev-limits").textContent = `${b.limit_up} / ${b.limit_down}`;
      $("#rev-amount").textContent = d.turnover.amount_text || "--";
      $("#rev-vol-trend").textContent = d.turnover.trend_label || "--";

      $("#rev-bullets").innerHTML = (d.bullets || []).map((t) => `<li>${esc(t)}</li>`).join("");
      $("#rev-tip").textContent = `💡 稳健提醒：${d.family_tip || ""}`;

      const renderSectors = (sel, rows) => {
        const el = $(sel);
        if (!rows || !rows.length) {
          el.innerHTML = `<div class="card-desc">暂无板块数据</div>`;
          return;
        }
        el.innerHTML = rows
          .map(
            (s) => `
            <div class="sector-row">
              <div>
                <div class="sector-name">${esc(s.industry)}</div>
                <div class="sector-sub">${s.up_count}/${s.total_count} 只上涨 · 领涨：${esc(s.leader_name)}</div>
              </div>
              <div class="sector-right">
                <button class="leader-btn" data-leader="${esc(s.leader_code)}">看龙头</button>
                <div class="sector-pct ${pctCls(s.median_pct)}">${fmtPct(s.median_pct)}</div>
              </div>
            </div>
          `
          )
          .join("");
        el.querySelectorAll("[data-leader]").forEach((btn) => {
          btn.addEventListener("click", () => {
            selectStock(btn.dataset.leader);
            switchTab("check");
          });
        });
      };
      renderSectors("#rev-top-sectors", d.top_sectors);
      renderSectors("#rev-bottom-sectors", d.bottom_sectors);
    } catch (err) {
      $("#rev-headline").textContent = `大盘回顾加载失败：${err.message}`;
    }
  }

  async function copyDailyReview() {
    const d = state.lastReview;
    if (!d) return;
    const idxLine = (d.indices || []).length
      ? (d.indices || []).map((x) => `${x.name} ${fmtNum(x.close)}(${fmtPct(x.pct_chg)})`).join(" | ") + "\n"
      : "";
    const txt = `【家享诊股 · A股每日回顾 (${d.as_of_formatted})】\n市场定调：${d.mood_label}\n${d.headline}\n${idxLine}\n${(d.bullets || []).map((t) => "• " + t).join("\n")}\n\n💡 ${d.family_tip}`;
    try {
      await navigator.clipboard.writeText(txt);
      toast("已复制大盘回顾，可直接发微信");
    } catch {
      toast("浏览器未授权剪贴板，请手动长按复制");
    }
  }

  /* ---------------- Tab 2: Steady Picks (Conservative Family Rules) ---------------- */
  async function loadPicks() {
    const box = $("#f-picks-list");
    box.innerHTML = `<div class="card-desc" style="padding:20px;text-align:center;">正在按稳健规则筛选今日名单…</div>`;
    try {
      const res = await api(
        `/api/v1/family/picks?as_of=${encodeURIComponent(state.asOf)}&mode=${encodeURIComponent(state.style)}&top_k=5`
      );
      const list = res.items || [];
      if (!list.length) {
        box.innerHTML = `<div class="card-desc" style="padding:20px;text-align:center;">今日暂未筛出同时满足低估、低波与非追高条件的标的，建议多看少动。</div>`;
        return;
      }
      box.innerHTML =
        `<div class="card-desc" style="margin-bottom:8px;">${esc(res.rules_summary || "")}</div>` +
        list
          .map(
            (it) => `
          <div class="pick-item" data-code="${esc(it.ts_code)}">
            <div class="pick-top">
              <div class="pick-left">
                <span class="rank-dot ${it.rank <= 3 ? `r${it.rank}` : ""}">${it.rank}</span>
                <div>
                  <div class="pick-name">${esc(it.name)}</div>
                  <div class="pick-meta">${esc(it.ts_code)} · ${esc(it.industry)}</div>
                </div>
              </div>
              <div style="text-align:right;">
                <div style="font-size:17px;font-weight:700;">¥${fmtNum(it.close_price)}</div>
                <div class="${pctCls(it.pct_chg)}" style="font-size:13px;font-weight:600;">${fmtPct(it.pct_chg)} · <span style="color:var(--down);">${Math.round(it.health_score)}分</span></div>
              </div>
            </div>
            <div class="pick-reason">${esc((it.reasons || []).join(" · "))}</div>
          </div>
        `
          )
          .join("");

      $$("#f-picks-list .pick-item").forEach((el) => {
        el.addEventListener("click", () => {
          selectStock(el.dataset.code);
          switchTab("check");
        });
      });
    } catch (err) {
      box.innerHTML = `<div class="err-txt">${esc(err.message)}</div>`;
    }
  }

  /* ---------------- Admin Account & Quota Panel ---------------- */
  async function loadAdminUsers() {
    const box = $("#admin-users-list");
    box.innerHTML = `<div class="card-desc">加载账号列表…</div>`;
    try {
      const res = await api("/api/v1/admin/users");
      $("#admin-quota-summary").textContent = `全站今日 AI 总调用：${res.global_used_today} / ${res.global_daily_limit} 次`;
      const sync = res.sync_status || {};
      const badge = $("#adm-sync-badge");
      if (badge) {
        const iv = Number(sync.intraday_interval_min || 0);
        badge.textContent = sync.auto_sync_enabled
          ? (sync.idle_sleep
              ? `盘中 ${iv} 分钟轮换（无人休眠中）`
              : (iv > 0 ? `三源轮换每 ${iv} 分钟 · 收盘落盘` : "每日 15:08 自动更新"))
          : "手动更新模式";
        badge.className = `badge ${sync.auto_sync_enabled ? "badge-blue" : "badge-slate"}`;
      }
      const infoEl = $("#adm-sync-info");
      if (infoEl) {
        const lastSyncLine = sync.last_sync_at
          ? `最近联网同步：${esc(sync.last_sync_at)}（${esc(sync.last_source || "腾讯行情")} · ${esc(sync.last_mode || "同步")}，更新 ${sync.last_matched || 0} 只）`
          : `尚未在本次运行中触发全市场同步（有人看盘时每 ${Number(sync.intraday_interval_min || 2)} 分钟三源轮换热更，10分钟无人自动休眠）`;
        const staleTag = res.is_stale ? ` <span class="up">（落后于 ${esc(res.expected_trade_date || "")}）</span>` : ` <span style="color:var(--down);">（已最新）</span>`;
        const storeLine = res.storage_label ? `<br/><b>数据存储：</b>${esc(res.storage_label)}` : "";
        const errLine = sync.last_error ? `<br/><span class="up">上次异常：${esc(sync.last_error)}</span>` : "";
        infoEl.innerHTML = `<b>当前盘面：</b>${esc(res.panel_date_max || "--")}${staleTag} · <b>${res.n_stocks || 0}</b> 只 A 股${storeLine}<br/>${lastSyncLine}${errLine}`;
      }
      loadAdminPushConfig();
      const users = res.users || [];
      box.innerHTML = users
        .map(
          (u) => `
          <div class="adm-user-row">
            <div>
              <b>${esc(u.display_name)}</b> <span class="pick-meta">(${esc(u.username)} · ${u.role === "admin" ? "管理员" : "成员"})</span>
              <div class="pick-meta">今日已用 <b>${u.ai_used_today} / ${u.daily_ai_limit}</b> 次 · ${u.enabled ? "正常" : "已停用"}</div>
            </div>
            <button class="wl-del-btn" data-toggle-u="${esc(u.username)}" data-en="${u.enabled ? "0" : "1"}">${u.enabled ? "停用" : "启用"}</button>
          </div>
        `
        )
        .join("");
      $$("#admin-users-list [data-toggle-u]").forEach((b) => {
        b.addEventListener("click", async () => {
          try {
            await api(`/api/v1/admin/users/${encodeURIComponent(b.dataset.toggleU)}`, {
              method: "PATCH",
              body: JSON.stringify({ enabled: b.dataset.en === "1" }),
            });
            await loadAdminUsers();
            toast("账号状态已更新");
          } catch (err) {
            toast(err.message);
          }
        });
      });
    } catch (err) {
      box.innerHTML = `<div class="err-txt">${esc(err.message)}</div>`;
    }
  }

  async function loadAdminPushConfig() {
    try {
      const p = await api("/api/v1/admin/push");
      const b = $("#adm-push-badge");
      if (b) {
        b.textContent = p.configured && p.enabled ? `已开启 (${p.channel})` : "未配置";
        b.className = `badge ${p.configured && p.enabled ? "badge-pass" : "badge-slate"}`;
      }
      if (p.channel) $("#adm-push-ch").value = p.channel;
      if (p.target_masked) $("#adm-push-tgt").placeholder = `已配置：${p.target_masked}（留空保持不变）`;
    } catch {
      /* ignore */
    }
  }

  async function saveAdminUser() {
    const errEl = $("#adm-err");
    errEl.classList.add("hidden");
    const username = $("#adm-u").value.trim();
    const display_name = $("#adm-name").value.trim();
    const password = $("#adm-pw").value;
    const daily_ai_limit = Number($("#adm-lim").value || 20);
    const role = $("#adm-role").value;
    if (!username) {
      errEl.textContent = "请填写账号名称（如 mama / baba）。";
      errEl.classList.remove("hidden");
      return;
    }
    try {
      await api("/api/v1/admin/users", {
        method: "POST",
        body: JSON.stringify({
          username,
          display_name,
          password: password || null,
          role,
          daily_ai_limit,
          enabled: true,
        }),
      });
      $("#adm-u").value = "";
      $("#adm-name").value = "";
      $("#adm-pw").value = "";
      await loadAdminUsers();
      toast(`账号 ${username} 已保存`);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    }
  }

  /* ---------------- Copy Plain Summary for WeChat ---------------- */
  async function copyWechatSummary() {
    if (!state.lastDetail) return;
    const q = state.lastDetail.quote;
    const h = state.lastDetail.health;
    const chks = (state.lastDetail.rules || [])
      .map((c) => `${c.status === "pass" ? "🟢" : c.status === "fail" ? "🔴" : "🟡"} ${c.name}（${c.points ?? "--"}/${c.weight}分）：${c.observed}`)
      .join("\n");
    const txt = `【家享诊股 · 两层五维保守体检 (${q.as_of_formatted})】\n${q.name}（${q.ts_code}）收盘 ${fmtNum(q.close)} 元（${fmtPct(q.pct_chg)}）\n综合评分：${Number(h.score).toFixed(1)} / 100（${h.grade_label}）\n仓位纪律：${h.position_cap || ""}\n操作参考：${h.action_guide || ""}\n\n${chks}\n\n温馨提示：基于历史公开行情客观计算，仅供参考，切勿盲目追高或满仓。`;
    try {
      await navigator.clipboard.writeText(txt);
      toast("已复制体检简报，可直接粘贴发微信");
    } catch {
      toast("浏览器未授权剪贴板，请手动长按复制");
    }
  }

  /* ---------------- Init & Events ---------------- */
  function bindEvents() {
    $("#btn-install-help").addEventListener("click", () => openSheet("#sheet-install"));
    $("#btn-font-toggle").addEventListener("click", () => {
      state.fontLarge = !state.fontLarge;
      applyFontMode();
    });
    $("#btn-auth-open").addEventListener("click", openLoginSheet);
    $("#btn-wl-login-hint").addEventListener("click", openLoginSheet);
    $("#btn-admin-open").addEventListener("click", () => {
      openSheet("#sheet-admin");
      loadAdminUsers();
    });
    $("#sheet-backdrop").addEventListener("click", closeSheets);
    $$("[data-close-sheet]").forEach((b) => b.addEventListener("click", closeSheets));

    $("#btn-do-login").addEventListener("click", doLogin);
    $("#login-password").addEventListener("keydown", (e) => { if (e.key === "Enter") doLogin(); });
    $("#btn-gate-login").addEventListener("click", doGateLogin);
    $("#gate-password").addEventListener("keydown", (e) => { if (e.key === "Enter") doGateLogin(); });
    $("#btn-do-logout").addEventListener("click", doLogout);

    $("#btn-stale-sync").addEventListener("click", async () => {
      const btn = $("#btn-stale-sync");
      btn.disabled = true;
      btn.textContent = "同步中…";
      try {
        const res = await api("/api/v1/market/sync", { method: "POST" });
        toast(`已联网更新至 ${res.date_max}（${res.matched} 只）`);
        await initData();
      } catch (err) {
        toast(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "立即更新";
      }
    });
    $("#btn-adm-save").addEventListener("click", saveAdminUser);
    $("#btn-adm-sync-live").addEventListener("click", async () => {
      const btn = $("#btn-adm-sync-live");
      const oldTxt = btn.textContent;
      btn.disabled = true;
      btn.textContent = "⏳ 正在联网同步全市场最新收盘…";
      try {
        const res = await api("/api/v1/market/sync", { method: "POST" });
        const act = res.action === "up_to_date" ? "已是最新" : `已更新 ${res.matched} 只`;
        toast(`同步成功：${res.date_max}（${act}，耗时 ${res.elapsed_sec}s）`);
        await loadAdminUsers();
        await initData();
      } catch (err) {
        toast(err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = oldTxt;
      }
    });
    $("#btn-adm-reload-data").addEventListener("click", async () => {
      try {
        const res = await api("/api/v1/market/reload", { method: "POST" });
        toast(`已重载磁盘盘面：${res.n_stocks} 只股票至 ${res.date_max}`);
        await loadAdminUsers();
        await initData();
      } catch (err) {
        toast(err.message);
      }
    });

    $("#btn-f-star").addEventListener("click", () => { if (state.selectedCode) toggleStar(state.selectedCode); });
    $("#btn-open-compare").addEventListener("click", openCompareSheet);
    $("#btn-refresh-quote").addEventListener("click", () => {
      if (state.selectedCode) {
        selectStock(state.selectedCode, true);
        toast("正在刷新最新实时行情…");
      }
    });
    $("#btn-hold-save").addEventListener("click", () => saveHolding(false));
    $("#btn-hold-clear").addEventListener("click", () => saveHolding(true));

    // Compare sheet Stock B live search
    let cmpTimer = null;
    $("#cmp-search-input").addEventListener("input", () => {
      clearTimeout(cmpTimer);
      const q = $("#cmp-search-input").value.trim();
      const box = $("#cmp-search-results");
      if (!q) { box.classList.add("hidden"); return; }
      cmpTimer = setTimeout(async () => {
        try {
          const res = await api(`/api/v1/stocks/search?q=${encodeURIComponent(q)}&as_of=${encodeURIComponent(state.asOf)}&limit=6`);
          const list = res.items || [];
          if (!list.length) { box.classList.add("hidden"); return; }
          box.classList.remove("hidden");
          box.innerHTML = list
            .map((it) => `<div class="sr-row" data-cb="${esc(it.ts_code)}"><div><span class="sr-name">${esc(it.name)}</span><span class="sr-sub">${esc(it.ts_code)}</span></div><span class="badge badge-slate">${esc(it.industry)}</span></div>`)
            .join("");
          box.querySelectorAll("[data-cb]").forEach((row) => {
            row.addEventListener("click", () => {
              if (state.lastDetail) runCompare(state.lastDetail.quote.ts_code, row.dataset.cb);
            });
          });
        } catch {
          box.classList.add("hidden");
        }
      }, 180);
    });

    $("#btn-adm-push-save").addEventListener("click", async () => {
      try {
        await api("/api/v1/admin/push", {
          method: "POST",
          body: JSON.stringify({
            channel: $("#adm-push-ch").value,
            target: $("#adm-push-tgt").value.trim(),
            enabled: Boolean($("#adm-push-ch").value),
          }),
        });
        $("#adm-push-tgt").value = "";
        await loadAdminPushConfig();
        toast("推送配置已保存");
      } catch (err) {
        toast(err.message);
      }
    });
    $("#btn-adm-push-test").addEventListener("click", async () => {
      try {
        const res = await api("/api/v1/admin/push/test", { method: "POST" });
        toast(res.message || "测试推送已发送，请查看微信");
      } catch (err) {
        toast(err.message);
      }
    });
    $("#btn-wl-clear").addEventListener("click", async () => {
      try {
        await api("/api/v1/family/watchlist/clear", { method: "POST" });
        state.watchlist = [];
        renderQuickChips();
        renderWatchlistTab();
        syncStarButton();
        toast("已清空自选股");
      } catch (err) {
        toast(err.message);
      }
    });
    $("#btn-copy-summary").addEventListener("click", copyWechatSummary);
    $("#btn-copy-review").addEventListener("click", copyDailyReview);

    $$("#f-ai-prompts .prompt-chip").forEach((b) => {
      b.addEventListener("click", () => askFamilyAI(b.dataset.q));
    });
    $("#btn-f-ai-ask").addEventListener("click", () => askFamilyAI());
    $("#f-ai-input").addEventListener("keydown", (e) => { if (e.key === "Enter") askFamilyAI(); });

    $$("#f-period-group .seg-mini-btn").forEach((b) => {
      b.addEventListener("click", () => {
        $$("#f-period-group .seg-mini-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.lookback = Number(b.dataset.days);
        selectStock(state.selectedCode);
      });
    });

    $$("#f-style-switch .style-sw-btn").forEach((b) => {
      b.addEventListener("click", () => {
        $$("#f-style-switch .style-sw-btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.style = b.dataset.style;
        loadPicks();
      });
    });

    $$(".bnav-btn").forEach((b) => {
      b.addEventListener("click", () => switchTab(b.dataset.mtab));
    });

    bindSearch();
  }

  async function initData() {
    state.boot = await api("/api/v1/bootstrap");
    // Always show the latest available trading day for parents (no confusing time-machine lag!)
    state.asOf = (state.boot.dates && state.boot.dates[0]) || state.boot.default_as_of;
    $("#m-date-sub").textContent = `${state.boot.date_max} · ${state.boot.n_stocks} 只 A 股`;

    // Stale-data explicit warning banner
    const staleBanner = $("#stale-banner");
    if (staleBanner) {
      if (state.boot.is_stale) {
        $("#stale-banner-text").textContent = `🟠 当前展示截至 ${state.boot.date_max} 收盘数据，暂未更新至最近交易日（${state.boot.expected_trade_date || ""}）`;
        staleBanner.classList.remove("hidden");
        const isAdmin = Boolean(state.auth && state.auth.user && state.auth.user.role === "admin");
        $("#btn-stale-sync").classList.toggle("hidden", !isAdmin);
      } else {
        staleBanner.classList.add("hidden");
      }
    }

    await loadWatchlist();
    if (!state.selectedCode) {
      // Display a default sample stock in the check screen WITHOUT adding it to the user's watchlist
      let sample = await api(`/api/v1/stocks/search?q=600519&as_of=${encodeURIComponent(state.asOf)}&limit=1`).catch(() => ({ items: [] }));
      if (!sample.items || !sample.items.length) {
        sample = await api(`/api/v1/stocks/search?q=&as_of=${encodeURIComponent(state.asOf)}&limit=1`).catch(() => ({ items: [] }));
      }
      if (sample.items && sample.items.length) {
        state.selectedCode = sample.items[0].ts_code;
      }
    }
    if (state.selectedCode) await selectStock(state.selectedCode);
  }

  /* ---------------- 10s Foreground Auto-Poll (Pauses Automatically on Lock / Background / Off-Hours) ---------------- */
  let fastPollTimer = null;
  let fastPollBusy = false;

  function isCnTradingWindowClient() {
    // Convert current UTC time to Beijing Time (UTC+8)
    const now = new Date();
    const utcMs = now.getTime() + now.getTimezoneOffset() * 60000;
    const cn = new Date(utcMs + 8 * 3600000);
    const day = cn.getDay(); // 0=Sun, 6=Sat
    if (day === 0 || day === 6) return false;
    const hm = cn.getHours() * 100 + cn.getMinutes();
    return (hm >= 925 && hm <= 1132) || (hm >= 1258 && hm <= 1506);
  }

  function hasBlockingSheetOpen() {
    return Array.from($$(".sheet")).some((el) => !el.classList.contains("hidden"));
  }

  async function runForegroundFastTick() {
    if (fastPollBusy) return;
    if (document.visibilityState !== "visible") return;
    if (!state.asOf || syncLoginGate() || hasBlockingSheetOpen()) return;
    if (!isCnTradingWindowClient()) return;

    fastPollBusy = true;
    try {
      const activeBtn = document.querySelector(".bnav-btn.active");
      const tab = activeBtn ? activeBtn.dataset.mtab : "check";
      if (tab === "check" && state.selectedCode) {
        await selectStock(state.selectedCode, false, true);
      } else if (tab === "watchlist") {
        await loadWatchlist();
        await loadHoldingsHealth();
      } else if (tab === "review") {
        await loadDailyReview();
      }
    } catch {
      /* silent background tick; never spam parents with transient toasts */
    } finally {
      fastPollBusy = false;
    }
  }

  function startForegroundFastPoll() {
    stopForegroundFastPoll();
    const intervalMs = Math.max(8000, Number((state.boot && state.boot.fast_poll_sec) || 10) * 1000);
    fastPollTimer = setInterval(runForegroundFastTick, intervalMs);
  }

  function stopForegroundFastPoll() {
    if (fastPollTimer) {
      clearInterval(fastPollTimer);
      fastPollTimer = null;
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
      startForegroundFastPoll();
      runForegroundFastTick();
    } else {
      stopForegroundFastPoll();
    }
  });

  async function init() {
    applyFontMode();
    bindEvents();
    await loadAuth();
    if (!syncLoginGate()) {
      await initData();
      startForegroundFastPoll();
    }
  }

  document.addEventListener("DOMContentLoaded", () => {
    init().catch((err) => toast(`加载失败：${err.message}`));
  });
})();
