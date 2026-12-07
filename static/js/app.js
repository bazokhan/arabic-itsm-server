// Shared shell, i18n, API helper and the ticket playground. No build step, no dependencies.

// ── i18n ─────────────────────────────────────────────────────────────────────
const STR = {
  en: {
    brand: "Arabic ITSM Classifier",
    nav_try: "Try it", nav_models: "Models", nav_docs: "API docs", nav_admin: "Admin",
    sign_in: "Sign in", account: "Account", sign_out: "Sign out",
    toggle_lang: "العربية", toggle_theme: "Switch light or dark theme", menu: "Menu",
    footer_note: "Research demo. Tickets you submit are stored to improve the models.",
    hf: "Models on Hugging Face", swagger: "OpenAPI explorer",
    // playground
    model: "Model", title: "Ticket title", title_hint: "Arabic, up to 300 characters",
    desc: "Description", desc_hint: "Optional. More detail usually means a better route.",
    examples: "Try an example", classify: "Route this ticket", classifying: "Routing…",
    empty: "Write or pick a ticket, and its route through the service catalog shows up here.",
    route: "Suggested route", category: "Category", subcategory: "Sub-category", issue: "Issue type",
    priority: "Priority", sentiment: "Sentiment", alternatives: "Other likely answers",
    confidence: "confidence", ms: "ms",
    was_right: "Was this route right?", yes: "Yes", no: "No", thanks: "Thanks, feedback saved.",
    warming: "Waking the model up. The first request after a quiet period loads it into memory; the first ever also downloads it.",
    warming_retry: "Retrying automatically…",
    quota_left: "{n} free requests left today from this network.",
    quota_user: "{n} requests left today on your account.",
    quota_admin: "Admin: no limits.",
    quota_more: "Need more? Create a free account and an API token.",
    rate_limited: "You've hit the request limit. Try again in {s} seconds, or sign in for a higher limit.",
    busy: "The server is busy with another request. Try again in a few seconds.",
    err_generic: "Something went wrong: {m}",
    status_ready: "In memory", status_loading: "Loading", status_idle: "Asleep", status_error: "Failed to load",
    // models
    best_for: "Best for", params: "Parameters", base: "Base model", open: "Open", default: "Default",
    unloads_in: "Sleeps in {m} min",
  },
  ar: {
    brand: "مصنّف تذاكر الدعم العربية",
    nav_try: "جرّب", nav_models: "النماذج", nav_docs: "توثيق الـ API", nav_admin: "الإدارة",
    sign_in: "تسجيل الدخول", account: "الحساب", sign_out: "تسجيل الخروج",
    toggle_lang: "English", toggle_theme: "تبديل الوضع الفاتح أو الداكن", menu: "القائمة",
    footer_note: "عرض بحثي. التذاكر المُرسلة تُحفظ لتحسين النماذج.",
    hf: "النماذج على Hugging Face", swagger: "مستكشف OpenAPI",
    model: "النموذج", title: "عنوان التذكرة", title_hint: "بالعربية، حتى 300 حرف",
    desc: "الوصف", desc_hint: "اختياري. التفاصيل الإضافية تحسّن النتيجة غالبًا.",
    examples: "جرّب مثالًا", classify: "وجّه هذه التذكرة", classifying: "جارٍ التوجيه…",
    empty: "اكتب تذكرة أو اختر مثالًا، وسيظهر هنا مسارها داخل كتالوج الخدمات.",
    route: "المسار المقترح", category: "الفئة", subcategory: "الفئة الفرعية", issue: "نوع المشكلة",
    priority: "الأولوية", sentiment: "المشاعر", alternatives: "إجابات محتملة أخرى",
    confidence: "ثقة", ms: "مللي ثانية",
    was_right: "هل كان المسار صحيحًا؟", yes: "نعم", no: "لا", thanks: "شكرًا، تم حفظ التقييم.",
    warming: "جارٍ تشغيل النموذج. أول طلب بعد فترة خمول يحمّله في الذاكرة، وأول طلب على الإطلاق ينزّله أيضًا.",
    warming_retry: "إعادة المحاولة تلقائيًا…",
    quota_left: "متبقٍ {n} طلبًا مجانيًا اليوم من هذه الشبكة.",
    quota_user: "متبقٍ {n} طلبًا اليوم على حسابك.",
    quota_admin: "مدير: بلا حدود.",
    quota_more: "تحتاج المزيد؟ أنشئ حسابًا مجانيًا ومفتاح API.",
    rate_limited: "وصلت إلى حد الطلبات. حاول بعد {s} ثانية، أو سجّل الدخول لحد أعلى.",
    busy: "الخادم مشغول بطلب آخر. حاول بعد ثوانٍ.",
    err_generic: "حدث خطأ: {m}",
    status_ready: "في الذاكرة", status_loading: "يُحمَّل", status_idle: "نائم", status_error: "فشل التحميل",
    best_for: "مناسب لـ", params: "المعاملات", base: "النموذج الأساسي", open: "فتح", default: "الافتراضي",
    unloads_in: "ينام بعد {m} دقيقة",
  },
};

export let LANG = localStorage.getItem("lang") || ((navigator.language || "").startsWith("ar") ? "ar" : "en");

export function addStrings(extra) {
  for (const l of ["en", "ar"]) Object.assign(STR[l], extra[l] || {});
}

export function t(key, vars = {}) {
  let s = STR[LANG][key] ?? STR.en[key] ?? key;
  for (const [k, v] of Object.entries(vars)) s = s.replaceAll(`{${k}}`, v);
  return s;
}

export function applyI18n(root = document) {
  root.querySelectorAll("[data-i18n]").forEach((el) => { el.textContent = t(el.dataset.i18n); });
  root.querySelectorAll("[data-i18n-ph]").forEach((el) => { el.placeholder = t(el.dataset.i18nPh); });
  root.querySelectorAll("[data-i18n-aria]").forEach((el) => { el.setAttribute("aria-label", t(el.dataset.i18nAria)); });
}

function setLang(lang) {
  LANG = lang;
  localStorage.setItem("lang", lang);
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  applyI18n();
  document.dispatchEvent(new CustomEvent("langchange"));
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem("theme", theme);
}

// ── utils ────────────────────────────────────────────────────────────────────
export const $ = (sel, root = document) => root.querySelector(sel);
export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
export function toast(msg, ms = 3500) {
  const el = document.createElement("div");
  el.className = "toast";
  el.setAttribute("role", "status");
  el.textContent = msg;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), ms);
}
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export function fmtDate(v) {
  if (v == null) return "—";
  const d = typeof v === "number" ? new Date(v * 1000) : new Date(String(v).replace(" ", "T") + (String(v).includes("Z") ? "" : "Z"));
  return d.toLocaleString(LANG === "ar" ? "ar-EG" : "en-GB", { dateStyle: "medium", timeStyle: "short" });
}

export class ApiError extends Error {
  constructor(status, detail, retryAfter) {
    super(typeof detail === "string" ? detail : detail?.message || `HTTP ${status}`);
    this.status = status;
    this.detail = detail;
    this.retryAfter = retryAfter;
  }
}

export async function api(path, { method = "GET", body, headers = {} } = {}) {
  const res = await fetch(path, {
    method,
    credentials: "same-origin",
    headers: body !== undefined ? { "Content-Type": "application/json", ...headers } : headers,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON */ }
  if (!res.ok) {
    let detail = data?.detail ?? res.statusText;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new ApiError(res.status, detail, Number(res.headers.get("Retry-After")) || null);
  }
  return data;
}

let _config;
export async function getConfig(fresh = false) {
  if (!_config || fresh) _config = await api("/api/config");
  return _config;
}

// ── Turnstile (only when the server has a site key) ──────────────────────────
export async function mountTurnstile(el) {
  const cfg = await getConfig();
  if (!cfg.turnstile_site_key) return () => null;
  if (!window.turnstile) {
    await new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
      s.onload = resolve; s.onerror = reject;
      document.head.appendChild(s);
    });
  }
  const id = window.turnstile.render(el, { sitekey: cfg.turnstile_site_key, language: LANG });
  return () => {
    const token = window.turnstile.getResponse(id);
    window.turnstile.reset(id);
    return token;
  };
}

// ── Shell ────────────────────────────────────────────────────────────────────
const ICON_SUN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';
const ICON_MENU = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16"/></svg>';

export async function initShell(active) {
  setTheme(localStorage.getItem("theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  document.documentElement.lang = LANG;
  document.documentElement.dir = LANG === "ar" ? "rtl" : "ltr";

  const header = document.createElement("header");
  header.className = "topbar";
  header.innerHTML = `
    <div class="wrap">
      <a class="brand" href="/"><span class="brand-mark" aria-hidden="true">ت</span><span data-i18n="brand"></span></a>
      <nav class="nav" id="nav">
        <a href="/" data-key="try" data-i18n="nav_try"></a>
        <a href="/models" data-key="models" data-i18n="nav_models"></a>
        <a href="/docs" data-key="docs" data-i18n="nav_docs"></a>
        <a href="/admin" data-key="admin" data-i18n="nav_admin" hidden></a>
        <a href="/login" class="nav-account" data-acct></a>
      </nav>
      <div class="tools">
        <button class="btn btn-ghost btn-sm" id="langBtn" type="button" data-i18n="toggle_lang"></button>
        <button class="btn btn-ghost icon-btn" id="themeBtn" type="button" data-i18n-aria="toggle_theme">${ICON_SUN}</button>
        <a class="btn btn-sm account-link" href="/login" data-acct></a>
        <button class="btn btn-ghost icon-btn menu-btn" id="menuBtn" type="button" aria-expanded="false" aria-controls="nav" data-i18n-aria="menu">${ICON_MENU}</button>
      </div>
    </div>`;
  document.body.prepend(header);

  const footer = document.createElement("footer");
  footer.className = "footer";
  footer.innerHTML = `<div class="wrap">
      <span data-i18n="footer_note"></span><span class="spacer"></span>
      <a href="https://huggingface.co/albaz2000" target="_blank" rel="noopener" data-i18n="hf"></a>
      <a href="/swagger" data-i18n="swagger"></a>
      <span>© Mo-Baz</span></div>`;
  document.body.appendChild(footer);

  header.querySelectorAll(".nav a[data-key]").forEach((a) => { if (a.dataset.key === active) a.setAttribute("aria-current", "page"); });
  $("#langBtn").onclick = () => setLang(LANG === "ar" ? "en" : "ar");
  $("#themeBtn").onclick = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
  $("#menuBtn").onclick = (e) => {
    const open = $("#nav").classList.toggle("open");
    e.currentTarget.setAttribute("aria-expanded", String(open));
  };

  const renderAccount = (cfg) => {
    header.querySelectorAll("[data-acct]").forEach((a) => {
      a.href = cfg?.user ? "/account" : "/login";
      a.textContent = t(cfg?.user ? "account" : "sign_in");
    });
    header.querySelector('[data-key="admin"]').hidden = cfg?.tier !== "admin";
  };
  applyI18n();
  let cfg = null;
  try { cfg = await getConfig(); } catch { /* offline: render anonymous */ }
  renderAccount(cfg);
  document.addEventListener("langchange", () => renderAccount(cfg));
  return cfg;
}

// ── Model metadata (presentation only; the server is the source of truth for ids) ──
export const MODEL_META = {
  "marbert-arabic-itsm-l3-categories": {
    title: "MARBERTv2 · L3",
    summary: { en: "Fine-grained issue-type routing built on MARBERTv2, which was pre-trained on a billion Arabic tweets and handles dialect well.", ar: "توجيه دقيق لنوع المشكلة مبني على MARBERTv2 المُدرَّب على مليار تغريدة عربية، ويتعامل جيدًا مع اللهجات." },
    bestFor: { en: "Dialectal tickets and detailed categories", ar: "التذاكر باللهجات والتصنيفات التفصيلية" },
    params: "163M", base: "UBC-NLP/MARBERTv2", image: "/assets/arabic-itsm-l3-hero.png",
    hf: "https://huggingface.co/albaz2000/marbert-arabic-itsm-l3-categories",
  },
  "arabert-arabic-itsm-l3-categories": {
    title: "AraBERT v0.2 · L3",
    summary: { en: "AraBERT checkpoint fine-tuned for the same 48 issue types. Strong on Modern Standard Arabic phrasing.", ar: "نموذج AraBERT مضبوط على نفس أنواع المشاكل الـ48. قوي مع صياغة العربية الفصحى." },
    bestFor: { en: "Formal, MSA-style tickets", ar: "التذاكر الرسمية بالفصحى" },
    params: "136M", base: "aubmindlab/bert-base-arabertv02", image: "/assets/arabert-itsm-l3-hero.jpg",
    hf: "https://huggingface.co/albaz2000/arabert-arabic-itsm-l3-categories",
  },
  "byt5-arabic-itsm-l3-categories": {
    title: "ByT5 · L3",
    summary: { en: "Character-level ByT5 encoder. Tolerant of typos, mixed Arabic and English, and odd formatting.", ar: "مُرمِّز ByT5 على مستوى الحروف. يتحمّل الأخطاء الإملائية والمزج بين العربية والإنجليزية." },
    bestFor: { en: "Noisy, mixed-script text", ar: "النصوص المشوشة والمختلطة" },
    params: "≈300M", base: "google/byt5", image: "/assets/byt5-itsm-l3-hero.png",
    hf: "https://huggingface.co/albaz2000/byt5-arabic-itsm-l3-categories",
  },
  "egybert-arabic-itsm-l3-categories": {
    title: "EgyBERT · L3",
    summary: { en: "EgyBERT checkpoint tuned for Egyptian-dialect tickets across the 48 issue types.", ar: "نموذج EgyBERT مضبوط لتذاكر اللهجة المصرية عبر أنواع المشاكل الـ48." },
    bestFor: { en: "Egyptian Arabic tickets", ar: "التذاكر باللهجة المصرية" },
    params: "—", base: "EgyBERT", image: "/assets/egybert-itsm-l3-hero.jpg",
    hf: "https://huggingface.co/albaz2000/egybert-arabic-itsm-l3-categories",
  },
};
export function metaFor(id) {
  return MODEL_META[id] || {
    title: id, summary: { en: "Arabic ITSM ticket classifier checkpoint.", ar: "نموذج لتصنيف تذاكر الدعم العربية." },
    bestFor: { en: "General routing", ar: "توجيه عام" }, params: "—", base: "—", image: "", hf: "",
  };
}

export function statusBadge(status) {
  const cls = { ready: "badge-ready", loading: "badge-loading", error: "badge-error" }[status] || "";
  return `<span class="badge ${cls}">${esc(t("status_" + (status || "idle")))}</span>`;
}

// ── Playground ───────────────────────────────────────────────────────────────
const SAMPLES = [
  { title: "الـ VPN مش شغال", description: "اليوزر مش قادر يدخل على الشبكة الداخلية من البيت." },
  { title: "نسيت باسورد الإيميل", description: "محتاج reset لحساب Outlook بشكل عاجل." },
  { title: "الطابعة في الدور الثالث واقفة", description: "بتظهر رسالة paper jam ومش بتطبع أي مستند." },
  { title: "الجهاز بطيء جدا بعد آخر تحديث", description: "البرامج بتفتح ببطء والجهاز بيهنج بشكل متكرر." },
  { title: "وصلتني رسالة مشبوهة فيها رابط", description: "الرسالة تطلب تحديث بيانات الحساب البنكي من رابط خارجي." },
];

const LEVELS = [["l1", "category"], ["l2", "subcategory"], ["l3", "issue"]];

/**
 * Render the ticket composer + routing slip into `root`.
 * opts.modelId fixes the model (model detail page); otherwise a model picker is shown.
 */
export async function mountPlayground(root, opts = {}) {
  root.innerHTML = `
    <div class="play">
      <form class="panel" id="pgForm" novalidate>
        <div class="field" ${opts.modelId ? "hidden" : ""}>
          <label for="pgModel" data-i18n="model"></label>
          <select id="pgModel"></select>
          <span class="hint" id="pgModelStatus"></span>
        </div>
        <div class="field">
          <span class="hint" data-i18n="examples" style="margin-block-end:.4rem"></span>
          <div class="samples" id="pgSamples"></div>
        </div>
        <div class="field">
          <label for="pgTitle"><span data-i18n="title"></span> <span class="hint" data-i18n="title_hint"></span></label>
          <input type="text" id="pgTitle" dir="rtl" lang="ar" maxlength="300" required autocomplete="off">
        </div>
        <div class="field">
          <label for="pgDesc"><span data-i18n="desc"></span> <span class="hint" data-i18n="desc_hint"></span></label>
          <textarea id="pgDesc" dir="rtl" lang="ar" maxlength="2000" rows="4"></textarea>
          <div class="counter"><span id="pgCount">0</span> / 2000</div>
        </div>
        <div class="hp" aria-hidden="true"><label>Website<input type="text" id="pgWebsite" tabindex="-1" autocomplete="off"></label></div>
        <div class="row" style="margin-block-start:1.25rem">
          <button class="btn btn-primary" id="pgSubmit" type="submit" data-i18n="classify"></button>
          <span class="quota" id="pgQuota"></span>
        </div>
      </form>
      <div aria-live="polite" id="pgOut"></div>
    </div>`;
  applyI18n(root);

  const sel = $("#pgModel", root), out = $("#pgOut", root), btn = $("#pgSubmit", root);
  const title = $("#pgTitle", root), desc = $("#pgDesc", root);
  let cfg = null, models = [];

  $("#pgSamples", root).innerHTML = SAMPLES.map((s, i) => `<button type="button" class="chip" data-i="${i}">${esc(s.title)}</button>`).join("");
  $("#pgSamples", root).onclick = (e) => {
    const b = e.target.closest(".chip"); if (!b) return;
    const s = SAMPLES[+b.dataset.i]; title.value = s.title; desc.value = s.description; desc.dispatchEvent(new Event("input"));
  };
  desc.oninput = () => { $("#pgCount", root).textContent = desc.value.length; };

  const params = new URLSearchParams(location.search);
  if (params.get("prefill_title")) title.value = params.get("prefill_title");
  if (params.get("prefill_desc")) desc.value = params.get("prefill_desc");

  const renderQuota = () => {
    if (!cfg) return;
    const q = $("#pgQuota", root);
    if (cfg.tier === "admin") q.textContent = t("quota_admin");
    else if (cfg.tier === "anon") q.innerHTML = `${esc(t("quota_left", { n: cfg.remaining_today }))} <a href="/register">${esc(t("quota_more"))}</a>`;
    else q.textContent = t("quota_user", { n: cfg.remaining_today });
  };
  const renderModelStatus = () => {
    const m = models.find((x) => x.id === sel.value);
    $("#pgModelStatus", root).innerHTML = m ? statusBadge(m.status) : "";
  };
  const renderEmpty = () => {
    out.innerHTML = `<div class="slip"><div class="slip-empty"><div class="ghost-route"><span></span><span></span><span></span></div>${esc(t("empty"))}</div></div>`;
  };

  try {
    const [c, list] = await Promise.all([getConfig(true), api("/api/models")]);
    cfg = c; models = list.models;
    sel.innerHTML = models.map((m) => `<option value="${esc(m.id)}">${esc(metaFor(m.id).title)}</option>`).join("");
    sel.value = opts.modelId || params.get("model") || list.default_model_id;
  } catch (e) {
    out.innerHTML = `<div class="notice notice-error">${esc(t("err_generic", { m: e.message }))}</div>`;
    return;
  }
  sel.onchange = renderModelStatus;
  renderModelStatus(); renderQuota(); renderEmpty();
  let last = null;
  document.addEventListener("langchange", () => {
    renderModelStatus(); renderQuota();
    if (last) renderResult(out, ...last); else if (!out.querySelector(".notice")) renderEmpty();
  });

  const renderWarming = (progress) => {
    out.innerHTML = `<div class="slip"><div class="slip-body">
      <div class="notice notice-warn">${esc(t("warming"))}</div>
      <div class="progress"><div style="width:${Math.max(5, progress || 5)}%"></div></div>
      <span class="small muted">${esc(t("warming_retry"))}</span></div></div>`;
  };

  $("#pgForm", root).onsubmit = async (e) => {
    e.preventDefault();
    if (!title.value.trim()) { title.focus(); return; }
    btn.disabled = true; btn.textContent = t("classifying");
    const body = { title_ar: title.value.trim(), description_ar: desc.value.trim(), website: $("#pgWebsite", root).value || null };
    const modelId = sel.value;
    try {
      for (let attempt = 0; attempt < 120; attempt++) {
        try {
          const r = await api(`/api/classify?model_id=${encodeURIComponent(modelId)}`, { method: "POST", body });
          last = [r, body];
          renderResult(out, r, body);
          out.querySelector(".slip")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
          break;
        } catch (err) {
          if (err.status === 503 && err.detail && typeof err.detail === "object") {
            renderWarming(err.detail.progress);
            if (err.detail.status === "error") throw new Error(err.detail.error || "load failed");
            await sleep((err.retryAfter || 5) * 1000);
            continue;
          }
          throw err;
        }
      }
    } catch (err) {
      const msg = err.status === 429 ? t("rate_limited", { s: err.retryAfter || 60 })
        : err.status === 503 ? t("busy") : t("err_generic", { m: err.message });
      out.innerHTML = `<div class="notice ${err.status === 429 ? "notice-warn" : "notice-error"}">${esc(msg)}</div>`;
    } finally {
      btn.disabled = false; btn.textContent = t("classify");
      try {
        cfg = await getConfig(true); renderQuota();
        models = (await api("/api/models")).models; renderModelStatus();
      } catch { /* ignore */ }
    }
  };
}

function bars(task) {
  return (task.top3 || []).map((a) => `
    <div class="bar"><span>${esc(a.label)}</span><span>${Math.round(a.prob * 100)}%</span>
      <div class="track"><div class="fill" style="width:${(a.prob * 100).toFixed(1)}%"></div></div></div>`).join("");
}

export function renderResult(out, r, body) {
  const levels = LEVELS.filter(([k]) => r[k]);
  const extras = ["priority", "sentiment"].filter((k) => r[k]);
  out.innerHTML = `
    <article class="slip fresh">
      <div class="slip-head">
        <p class="ticket-title" dir="rtl" lang="ar">${esc(body.title_ar)}</p>
        <span class="small muted">${esc(metaFor(r.model_id).title)}</span>
      </div>
      <div class="slip-body">
        <h3 class="sr-only">${esc(t("route"))}</h3>
        <ol class="route">
          ${levels.map(([k, name]) => `<li><span class="lvl">${esc(t(name))}</span>
            <span class="lbl">${esc(r[k].label)}</span>
            <span class="conf">${Math.round(r[k].confidence * 100)}% ${esc(t("confidence"))}</span></li>`).join("")}
        </ol>
        ${extras.length ? `<div class="row" style="margin-block-end:1rem">${extras.map((k) => `<span class="badge">${esc(t(k))}: ${esc(r[k].label)}</span>`).join("")}</div>` : ""}
        <h4 class="small muted" style="margin:0 0 .6rem">${esc(t("alternatives"))}</h4>
        <div class="alts">${levels.map(([k, name]) => `<div class="alt"><h4>${esc(t(name))}</h4>${bars(r[k])}</div>`).join("")}</div>
      </div>
      <div class="slip-foot">
        <span>${esc(r.latency_ms)} ${esc(t("ms"))}</span>
        ${r.classification_id ? `<span class="row" id="fb"><span>${esc(t("was_right"))}</span>
          <button class="btn btn-sm" data-th="up" type="button">${esc(t("yes"))}</button>
          <button class="btn btn-sm" data-th="down" type="button">${esc(t("no"))}</button></span>` : ""}
      </div>
    </article>`;
  const fb = out.querySelector("#fb");
  if (fb) fb.onclick = async (e) => {
    const b = e.target.closest("button[data-th]"); if (!b) return;
    try {
      await api("/api/feedback", { method: "POST", body: { classification_id: r.classification_id, thumbs: b.dataset.th } });
      fb.textContent = t("thanks");
    } catch (err) { toast(err.message); }
  };
}
