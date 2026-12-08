const hasBrowserApi = typeof globalThis.browser !== "undefined";
const ext = hasBrowserApi ? globalThis.browser : globalThis.chrome;

const el = (id) => document.getElementById(id);
const pills = {
  p: el("p-p"),
  sid: el("p-sid"),
  nsid: el("p-nsid"),
  tok: el("p-tok"),
};

let currentBundle = null;

function setPill(node, state, title = "") {
  node.className = "pill " + (state || "");
  if (title) node.title = title;
}

function setStatus(text, cls = "") {
  const node = el("status");
  node.textContent = text;
  node.className = "status" + (cls ? " " + cls : "");
}

function callExt(ns, method, ...args) {
  const fn = ns?.[method];
  if (typeof fn !== "function") {
    return Promise.reject(new Error(`WebExtension API ${method} недоступен`));
  }
  if (hasBrowserApi) {
    // Firefox browser.* uses native Promises and rejects extra callback arguments.
    try {
      return Promise.resolve(fn.apply(ns, args));
    } catch (e) {
      return Promise.reject(e);
    }
  }
  return new Promise((resolve, reject) => {
    try {
      const maybe = fn.call(ns, ...args, (res) => {
        const err = ext?.runtime?.lastError;
        if (err) reject(new Error(err.message));
        else resolve(res);
      });
      if (maybe && typeof maybe.then === "function") {
        maybe.then(resolve, reject);
      }
    } catch (e) {
      reject(e);
    }
  });
}

async function cookiesGetAll(details) {
  return (await callExt(ext?.cookies, "getAll", details)) || [];
}

function storageGet(keys) {
  return callExt(ext?.storage?.local, "get", keys).then((res) => res || {}, () => ({}));
}

function storageSet(obj) {
  callExt(ext?.storage?.local, "set", obj).catch(() => {});
}

const PREGRANTED_ORIGINS = new Set([
  "https://test.dueattendant149.org",
  "https://music.dueattendant149.org",
]);

function withTimeout(promise, ms, msg) {
  let timer = null;
  return Promise.race([
    promise,
    new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error(msg)), ms);
    }),
  ]).finally(() => {
    if (timer !== null) clearTimeout(timer);
  });
}

async function fetchWithTimeout(url, options = {}, ms = 20000) {
  if (typeof AbortController === "undefined") return fetch(url, options);
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), ms);
  try {
    return await fetch(url, { ...options, signal: ctrl.signal });
  } catch (e) {
    if (e?.name === "AbortError") throw new Error(`Таймаут запроса (${Math.round(ms / 1000)}с): ${url}`);
    throw e;
  } finally {
    clearTimeout(timer);
  }
}

function requestOriginPermissionNow(origin) {
  if (!ext?.permissions?.request) return Promise.resolve(true);
  // Keep synchronous call before any await so Firefox/Chrome preserve the user gesture.
  return callExt(ext.permissions, "request", { origins: [`${origin}/*`] }).then(
    (ok) => !!ok,
    () => false
  );
}

async function queryVkTabs() {
  if (!ext?.tabs?.query) return [];
  try {
    const tabs = await callExt(ext.tabs, "query", {
      url: ["https://*.vk.ru/*", "https://*.vk.com/*"],
    });
    const list = Array.isArray(tabs) ? tabs : [];
    const score = (t) => {
      const u = String(t?.url || "").toLowerCase();
      const isLogin = u.includes("//login.vk.") || u.includes("//id.vk.") || u.includes("//oauth.vk.");
      const isRu = u.includes(".vk.ru");
      return (t?.active ? 100 : 0) + (isLogin ? -50 : 20) + (isRu ? 10 : 0);
    };
    return list.sort((a, b) => score(b) - score(a));
  } catch {
    return [];
  }
}

async function inPageGetWebToken() {
  const nowSec = Math.floor(Date.now() / 1000);
  try {
    const keys = [];
    if (localStorage.getItem("6287487:web_token:login:auth")) {
      keys.push("6287487:web_token:login:auth");
    }
    for (let i = 0; i < localStorage.length; i += 1) {
      const k = localStorage.key(i);
      if (k && k.endsWith(":web_token:login:auth") && !keys.includes(k)) keys.push(k);
    }
    for (const k of keys) {
      try {
        const raw = JSON.parse(localStorage.getItem(k) || "null");
        const item = raw?.data || raw;
        const tok = String(item?.access_token || "").trim();
        const exp = Number(item?.expires || 0) || null;
        const uid = Number(item?.user_id || 0) || null;
        if (tok && (!exp || exp > nowSec + 120)) {
          return { token: tok, expires: exp, userId: uid, via: "localStorage" };
        }
      } catch {}
    }
  } catch {}

  const host = String(location?.hostname || "").toLowerCase();
  const loginOrigin =
    host === "vk.com" || host.endsWith(".vk.com") ? "https://login.vk.com" : "https://login.vk.ru";
  const ctrl = typeof AbortController !== "undefined" ? new AbortController() : null;
  const timer = ctrl ? setTimeout(() => ctrl.abort(), 10000) : null;
  try {
    const body = new URLSearchParams({ version: "1", app_id: "6287487", access_token: "" });
    const resp = await fetch(`${loginOrigin}/?act=web_token`, {
      method: "POST",
      credentials: "include",
      headers: {
        "Content-Type": "application/x-www-form-urlencoded",
        "X-Requested-With": "XMLHttpRequest",
      },
      body,
      ...(ctrl ? { signal: ctrl.signal } : {}),
    });
    if (!resp.ok) return { error: `HTTP ${resp.status}` };
    const data = await resp.json();
    if (data?.type !== "okay" || !data?.data?.access_token) {
      return { error: String(data?.error_info || data?.type || "unauthorized") };
    }
    return {
      token: String(data.data.access_token),
      expires: Number(data.data.expires || 0) || null,
      userId: Number(data.data.user_id || 0) || null,
      via: "tab-fetch",
    };
  } catch (e) {
    return { error: e?.name === "AbortError" ? "таймаут web_token" : e?.message || String(e) };
  } finally {
    if (timer !== null) clearTimeout(timer);
  }
}

async function fetchWebTokenFromTabs(vkTabs) {
  if (!ext?.scripting?.executeScript || !vkTabs.length) return { token: null, err: "no_vk_tab" };
  let lastErr = "";
  const candidates = vkTabs.filter((t) => {
    if (!t?.id || t.discarded) return false;
    const u = String(t.url || "").toLowerCase();
    return u.startsWith("https://") && !u.includes("//login.vk.") && !u.includes("//oauth.vk.");
  });
  for (const tab of candidates.slice(0, 3)) {
    try {
      const results = await callExt(ext.scripting, "executeScript", {
        target: { tabId: tab.id },
        world: "MAIN",
        func: inPageGetWebToken,
      });
      const res = Array.isArray(results) ? results[0]?.result : null;
      if (res?.token) return { token: res, err: "" };
      if (res?.error) lastErr = res.error;
    } catch (e) {
      lastErr = e?.message || String(e);
    }
  }
  return { token: null, err: lastErr || "no_vk_tab" };
}

function normalizeCookie(c) {
  return {
    domain: c.domain,
    name: c.name,
    value: c.value,
    path: c.path || "/",
    httpOnly: !!c.httpOnly,
    secure: !!c.secure,
    ...(c.expirationDate ? { expirationDate: c.expirationDate } : {}),
  };
}

async function collectVkBundle() {
  el("btn-copy").disabled = true;
  el("btn-push").disabled = true;
  el("meta").textContent = "Читаю cookies vk.ru / vk.com…";
  for (const p of Object.values(pills)) setPill(p, "");

  const vkTabs = await queryVkTabs();
  const storeIds = [null];
  for (const t of vkTabs) {
    if (t?.cookieStoreId && !storeIds.includes(t.cookieStoreId)) storeIds.push(t.cookieStoreId);
  }

  const domains = ["vk.ru", "login.vk.ru", "id.vk.ru", "vk.com", "login.vk.com", "id.vk.com"];
  const queries = [];
  for (const storeId of storeIds) {
    for (const domain of domains) {
      const q = storeId ? { domain, storeId } : { domain };
      queries.push(cookiesGetAll(q).catch(() => []));
    }
  }
  const batches = await Promise.all(queries);

  const seen = new Map();
  const addBatch = (list) => {
    for (const c of list || []) {
      const key = `${c.domain}|${c.path || "/"}|${c.name}`;
      if (!seen.has(key) && c.value) seen.set(key, normalizeCookie(c));
    }
  };
  for (const list of batches) addBatch(list);

  // Fallback for Firefox Total Cookie Protection / CHIPS partitioned cookies.
  if (!Array.from(seen.values()).some((c) => c.name === "p")) {
    const partQueries = [];
    for (const storeId of storeIds) {
      for (const domain of ["login.vk.ru", "login.vk.com", "vk.ru", "vk.com"]) {
        const q = storeId ? { domain, storeId, partitionKey: {} } : { domain, partitionKey: {} };
        partQueries.push(cookiesGetAll(q).catch(() => []));
      }
    }
    const partBatches = await Promise.all(partQueries);
    for (const list of partBatches) addBatch(list);
  }

  const cookies = Array.from(seen.values());

  const hasCookie = (name, domainSubstr = "") =>
    cookies.find(
      (c) =>
        c.name === name &&
        (!domainSubstr || String(c.domain || "").toLowerCase().includes(domainSubstr))
    );

  const pCookie = hasCookie("p", "login.vk.ru") || hasCookie("p", "login.vk.com") || hasCookie("p");
  const sidCookie = hasCookie("remixsid", "vk.ru") || hasCookie("remixsid", "vk.com");
  const nsidCookie = hasCookie("remixnsid", "vk.ru") || hasCookie("remixnsid", "vk.com");

  setPill(pills.p, pCookie ? "ok" : "bad", pCookie ? `domain: ${pCookie.domain}` : "нет cookie p на login.vk.ru");
  setPill(pills.sid, sidCookie ? "ok" : "bad", sidCookie ? `domain: ${sidCookie.domain}` : "нет cookie remixsid на vk.ru");
  setPill(pills.nsid, nsidCookie ? "ok" : "warn", nsidCookie ? `domain: ${nsidCookie.domain}` : "опционально, но желательно");

  // Run inside open vk.ru/vk.com tab MAIN world so browser sends genuine Origin: https://vk.ru.
  const tabRes = await fetchWebTokenFromTabs(vkTabs);
  const webToken = tabRes.token;
  const tokenErr = tabRes.err;

  if (webToken?.token) {
    setPill(pills.tok, "ok", `user_id=${webToken.userId || "?"} (${webToken.via || "tab"})`);
  } else if (pCookie && tokenErr === "no_vk_tab") {
    setPill(pills.tok, "warn", "нет вкладки vk.ru — токен получит сервер по cookie p");
  } else if (pCookie) {
    setPill(pills.tok, "warn", `${tokenErr || "ошибка"} — сервер попробует получить по cookie p`);
  } else {
    setPill(pills.tok, "bad", tokenErr || "не получен web_token");
  }

  currentBundle = {
    format: "kwhale-vk-sync-v1",
    captured_at: Math.floor(Date.now() / 1000),
    user_id: webToken?.userId || null,
    token: webToken?.token || "",
    expires: webToken?.expires || null,
    cookies,
    components: {
      p: !!pCookie,
      remixsid: !!sidCookie,
      remixnsid: !!nsidCookie,
      web_token: !!webToken?.token,
    },
  };

  const parts = [];
  parts.push(`cookies: ${cookies.length}`);
  if (webToken?.userId) parts.push(`uid: ${webToken.userId}`);
  if (webToken?.expires) {
    const dt = new Date(webToken.expires * 1000);
    parts.push(`токен до ${dt.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`);
  } else if (pCookie && tokenErr === "no_vk_tab") {
    parts.push("web_token: по cookie p на сервере");
  } else if (tokenErr) {
    parts.push(`web_token: ${tokenErr}`);
  }
  el("meta").textContent = parts.join(" • ");

  const ready = cookies.length > 0 && (!!pCookie || !!sidCookie || !!nsidCookie || !!webToken?.token);
  el("btn-copy").disabled = !ready;
  el("btn-push").disabled = !ready;
  if (!pCookie) {
    setStatus("Откройте vk.ru в браузере и войдите в аккаунт (нужна httpOnly cookie p на login.vk.ru).", "err");
  } else if (!webToken?.token && tokenErr === "no_vk_tab") {
    setStatus("Готово: cookies (p + remixsid) собраны — жмите «Отправить в KWhale» (или откройте vk.ru).", "ok");
  } else if (!webToken?.token) {
    setStatus(`Cookies (p) собраны; на вкладке web_token не взят (${tokenErr}) — можно отправить в KWhale, сервер добудет сам.`, "ok");
  } else {
    setStatus("Готово: есть p, remixsid и web_token (6287487).", "ok");
  }
}

async function copyJson() {
  if (!currentBundle) return;
  const text = JSON.stringify(currentBundle);
  await navigator.clipboard.writeText(text);
  setStatus(`JSON скопирован (${text.length} симв.) — вставьте в /admin → ВКонтакте → cookies.`, "ok");
}

async function pushToKwhale() {
  if (!currentBundle) return;
  const rawUrl = el("server-url").value.trim().replace(/\/+$/, "");
  const email = el("username").value.trim();
  const password = el("password").value;
  if (!rawUrl) return setStatus("Укажите URL сервера KWhale.", "err");
  if (!email || !password) return setStatus("Введите email и пароль администратора KWhale.", "err");

  let origin;
  try {
    origin = new URL(rawUrl).origin;
  } catch {
    return setStatus("Некорректный URL сервера.", "err");
  }

  // Never call permissions.request for pre-granted origins (prevents Firefox popup focus stall).
  const permPromise = PREGRANTED_ORIGINS.has(origin)
    ? Promise.resolve(true)
    : withTimeout(
        requestOriginPermissionNow(origin),
        15000,
        `Таймаут запроса прав браузера для ${origin}`
      );

  storageSet({ serverUrl: origin, username: email });
  el("btn-push").disabled = true;
  setStatus("Авторизация в KWhale…");

  try {
    const granted = await permPromise;
    if (!granted) {
      setStatus("Браузер не выдал разрешение на доступ к " + origin, "err");
      return;
    }

    const loginRes = await fetchWithTimeout(
      `${origin}/v1/auth/login`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password }),
      },
      20000
    );
    const loginJson = await loginRes.json().catch(() => ({}));
    if (!loginRes.ok || !loginJson.accessToken) {
      throw new Error(loginJson.detail || `Ошибка входа HTTP ${loginRes.status}`);
    }

    setStatus("Сохраняю VK-сессию на сервер…");
    const fields = { cookies: JSON.stringify(currentBundle) };
    if (currentBundle.token) fields.token = currentBundle.token;

    const connOpts = {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${loginJson.accessToken}`,
      },
      body: JSON.stringify({ fields }),
    };
    let connRes = await fetchWithTimeout(`${origin}/ext/sources/vk/connect`, connOpts, 30000);
    if (connRes.status === 404) {
      connRes = await fetchWithTimeout(`${origin}/admin/api/sources/vk/connect`, connOpts, 30000);
    }
    const connJson = await connRes.json().catch(() => ({}));
    if (!connRes.ok || !connJson.ok) {
      throw new Error(connJson.detail || `Ошибка connect HTTP ${connRes.status}`);
    }
    el("password").value = "";
    const who =
      connJson.profile?.Имя ||
      connJson.profile?.name ||
      connJson.profile?.["User ID"] ||
      currentBundle.user_id ||
      "VK";
    setStatus(`Подключено к KWhale: ${who} (${connJson.status || "connected"}).`, "ok");
  } catch (e) {
    setStatus(e.message || String(e), "err");
  } finally {
    el("btn-push").disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  const saved = await storageGet(["serverUrl", "username"]);
  el("server-url").value = saved.serverUrl || "https://test.dueattendant149.org";
  el("username").value = saved.username || "";

  el("btn-scan").addEventListener("click", () => {
    collectVkBundle().catch((e) => setStatus(e.message || String(e), "err"));
  });
  el("btn-copy").addEventListener("click", () => {
    copyJson().catch((e) => setStatus(e.message || String(e), "err"));
  });
  el("btn-push").addEventListener("click", pushToKwhale);

  collectVkBundle().catch((e) => setStatus(e.message || String(e), "err"));
});
