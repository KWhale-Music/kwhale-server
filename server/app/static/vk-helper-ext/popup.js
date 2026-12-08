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

function requestOriginPermissionNow(origin) {
  if (!ext?.permissions?.request) return Promise.resolve(true);
  // Keep synchronous call before any await so Firefox/Chrome preserve the user gesture.
  return callExt(ext.permissions, "request", { origins: [`${origin}/*`] }).then(
    (ok) => !!ok,
    () => false
  );
}

async function fetchWebToken(loginHost = "https://login.vk.ru") {
  const body = new URLSearchParams({
    version: "1",
    app_id: "6287487",
    access_token: "",
  });
  const resp = await fetch(`${loginHost}/?act=web_token`, {
    method: "POST",
    credentials: "include",
    headers: {
      "Content-Type": "application/x-www-form-urlencoded",
      "X-Requested-With": "XMLHttpRequest",
    },
    body,
  });
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const data = await resp.json();
  if (data?.type !== "okay" || !data?.data?.access_token) {
    const err = data?.error_info || data?.type || "unauthorized";
    throw new Error(String(err));
  }
  return {
    token: String(data.data.access_token),
    expires: Number(data.data.expires || 0) || null,
    userId: Number(data.data.user_id || 0) || null,
  };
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

  const batches = await Promise.all([
    cookiesGetAll({ domain: "vk.ru" }),
    cookiesGetAll({ domain: "login.vk.ru" }),
    cookiesGetAll({ domain: "vk.com" }),
    cookiesGetAll({ domain: "login.vk.com" }),
  ]);

  const seen = new Map();
  // Priority: vk.ru domains first, then vk.com as fallback.
  for (const list of batches) {
    for (const c of list) {
      const key = `${c.domain}|${c.path || "/"}|${c.name}`;
      if (!seen.has(key) && c.value) seen.set(key, normalizeCookie(c));
    }
  }
  const cookies = Array.from(seen.values());

  const hasCookie = (name, domainSubstr = "") =>
    cookies.find(
      (c) =>
        c.name === name &&
        (!domainSubstr || String(c.domain || "").toLowerCase().includes(domainSubstr))
    );

  const pCookie = hasCookie("p", "login.vk.ru") || hasCookie("p", "login.vk.com");
  const sidCookie = hasCookie("remixsid", "vk.ru") || hasCookie("remixsid", "vk.com");
  const nsidCookie = hasCookie("remixnsid", "vk.ru") || hasCookie("remixnsid", "vk.com");

  setPill(pills.p, pCookie ? "ok" : "bad", pCookie ? `domain: ${pCookie.domain}` : "нет cookie p на login.vk.ru");
  setPill(pills.sid, sidCookie ? "ok" : "bad", sidCookie ? `domain: ${sidCookie.domain}` : "нет cookie remixsid на vk.ru");
  setPill(pills.nsid, nsidCookie ? "ok" : "warn", nsidCookie ? `domain: ${nsidCookie.domain}` : "опционально, но желательно");

  let webToken = null;
  let tokenErr = "";
  try {
    webToken = await fetchWebToken("https://login.vk.ru");
  } catch (e1) {
    tokenErr = e1.message || String(e1);
    try {
      webToken = await fetchWebToken("https://login.vk.com");
      tokenErr = "";
    } catch (e2) {
      tokenErr = `${tokenErr} / ${e2.message || e2}`;
    }
  }

  if (webToken?.token) {
    setPill(pills.tok, "ok", `user_id=${webToken.userId || "?"}`);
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
  } else if (tokenErr) {
    parts.push(`web_token: ${tokenErr}`);
  }
  el("meta").textContent = parts.join(" • ");

  const ready = cookies.length > 0 && (!!pCookie || !!sidCookie || !!nsidCookie || !!webToken?.token);
  el("btn-copy").disabled = !ready;
  el("btn-push").disabled = !ready;
  if (!pCookie) {
    setStatus("Откройте vk.ru в браузере и войдите в аккаунт (нужна httpOnly cookie p на login.vk.ru).", "err");
  } else if (!webToken?.token) {
    setStatus("Cookies собраны, но web_token не выдался — попробуйте обновить страницу vk.ru/audio.", "err");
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

  // Must fire synchronously before any await so Firefox/Chrome keep the click gesture.
  const permPromise =
    origin === "https://test.dueattendant149.org" && !hasBrowserApi
      ? Promise.resolve(true)
      : requestOriginPermissionNow(origin);

  storageSet({ serverUrl: origin, username: email });
  el("btn-push").disabled = true;
  setStatus("Авторизация в KWhale…");

  try {
    const granted = await permPromise;
    if (!granted) {
      setStatus("Браузер не выдал разрешение на доступ к " + origin, "err");
      return;
    }

    const loginRes = await fetch(`${origin}/v1/auth/login`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    });
    const loginJson = await loginRes.json().catch(() => ({}));
    if (!loginRes.ok || !loginJson.accessToken) {
      throw new Error(loginJson.detail || `Ошибка входа HTTP ${loginRes.status}`);
    }

    setStatus("Сохраняю VK-сессию на сервер…");
    const fields = { cookies: JSON.stringify(currentBundle) };
    if (currentBundle.token) fields.token = currentBundle.token;

    const connRes = await fetch(`${origin}/admin/api/sources/vk/connect`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${loginJson.accessToken}`,
      },
      body: JSON.stringify({ fields }),
    });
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
