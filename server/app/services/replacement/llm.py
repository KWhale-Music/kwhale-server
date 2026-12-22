"""TeamoRouter (DeepSeek 1214) vision/STT client, event verifier, and vote arbiter."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx

from ...config import settings
from .. import lossless

log = logging.getLogger("kwhale.replacement.llm")

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = (
    "Ты — эксперт по аудио-мастерингу и цензуре в музыке. Тебе дают:\n"
    "1) V1 — трек из библиотеки, который УЖЕ ПОМЕЧЕН пользователем как отцензуренный "
    "(это известно заранее; не надо это перепроверять или сомневаться в этом).\n"
    "2) Один или несколько кандидатов V2_i (i=1..k) из альтернативных источников "
    "(SoundCloud, VK, Soulseek).\n"
    "3) Готовый JSON NumPy-фич сравнения V1 против каждого V2_i: глобальный сдвиг lag_sec, "
    "дрейф темпа tempo_drift_sec, корреляции, статистики |diff|, список окон отличий "
    "с таймкодами start_s/end_s и признаками.\n"
    "4) Спектрограммы: overview.png (полосы V1, V2, V2−V1) и zoom_top.png "
    "(увеличенные кропы топ-6 окон ±1.5 с).\n\n"
    "Легенда нейтральная: синий — V2 тише V1; красный/жёлтый — V2 громче V1; "
    "V1 — известный проблемный/отцензуренный оригинал из библиотеки. Не инвертируй смысл цветов.\n\n"
    "Твоя задача: по готовым таймкодам и фичам (НЕ считывая таймкоды по пикселям) "
    "и визуальной проверке спектрограмм определить, какой кандидат является той же песней "
    "без цензуры, и какие окна подтверждают снятие цензуры.\n\n"
    "Типы событий (detected_events[].type), только из этого списка:\n"
    '- "mute" — в V1 провал/тишина, в V2 звук есть (вырезанное слово);\n'
    '- "reverse" — в V1 реверс/вывернутый фрагмент, в V2 нормальный вокал;\n'
    '- "bleep" — в V1 тональный бип/заглушка (узкополосный тон), в V2 вокал;\n'
    '- "filter_drop" — в V1 резкое падение ВЧ/полосы (filter), в V2 полный спектр;\n'
    '- "vocal_restored" — в V2 восстановлен вокал (рост вокальной полосы 300–3500 Гц относительно V1);\n'
    '- "codec_artifact" — отличие похоже на артефакт кодека/перекодирования, а не на цензуру.\n\n'
    "Вердикты (verdict), строго один из:\n"
    '- "all_identical" — все кандидаты идентичны V1 (цензура не снята / тот же файл);\n'
    '- "candidate_differs_likely_uncensored" — есть кандидат — та же песня с восстановленными фрагментами (наиболее вероятно без цензуры);\n'
    '- "different_master_or_version" — отличия объясняются другим мастерингом/версией (ремикс, slowed, live, extended и т.п.), а не снятием цензуры;\n'
    '- "uncertain" — данных недостаточно.\n\n'
    "Если tempo_or_structure_mismatch (дрейф > 0.15 с или большая разница длительностей) "
    'или кандидат по длительности/структуре не та же песня — это "different_master_or_version", '
    "не выбирай его как лучшего.\n\n"
    'best_candidate_id: id лучшего кандидата (например "c02") или null, если none подходит.\n'
    "detected_events: список подтверждённых окон из NumPy-фич; для батча указывай candidate_id, "
    "start_s, end_s, type, evidence (коротко, со ссылкой на фичи).\n"
    'confidence: "low" | "medium" | "high".\n'
    "reason: краткое обоснование на русском (1–3 предложения) со ссылкой на окна и фичи.\n\n"
    "Отвечай СТРОГО одним JSON-объектом без markdown-обёртки, с ключами:\n"
    '{"verdict": "...", "best_candidate_id": "c01"|null, '
    '"detected_events": [{"candidate_id":"c01","start_s":1.23,"end_s":2.34,"type":"mute","evidence":"..."}], '
    '"confidence": "low"|"medium"|"high", "reason": "..."}'
)

SYSTEM_PROMPT_STT = (
    "Ты — эксперт по аудио-мастерингу и цензуре в музыке. Тебе дают расшифровки "
    "(STT с пословными таймкодами, БЕЗ картинок — режим C1) двух версий трека:\n"
    "1) V1 — трек из библиотеки, который УЖЕ ПОМЕЧЕН пользователем как отцензуренный "
    "(это факт, не сомневайся в нём).\n"
    "2) Один или несколько кандидатов V2_i (i=1..k) из альтернативных источников "
    "(SoundCloud, VK, Soulseek).\n\n"
    "Как читать расшифровки: каждая строка — слово/фраза с таймкодом start–end в секундах. "
    "STT может ошибаться (омофоны, пунктуация, имена) — единичные расхождения слов не считаются цензурой. "
    "Признаки цензуры в тексте: в V1 в некотором временном окне пропущены/заменены несколько слов или целая строка, "
    "которые есть в V2 рядом с тем же временем; V2 содержит больше слов около позиции репорта; "
    "V1 обрывается/молчит там, где V2 поёт. Различия мастеринга/кодека не меняют текст.\n\n"
    "Вердикты (verdict) строго один из:\n"
    '- "all_identical" — расшифровки всех кандидатов совпадают с V1 (в пределах ошибок STT);\n'
    '- "candidate_differs_likely_uncensored" — есть кандидат, у которого восстановлены слова/строки, отсутствующие/заменённые в V1;\n'
    '- "different_master_or_version" — кандидат отличается по тексту как другая версия (другие слова/куплеты/структура), а не как снятие цензуры;\n'
    '- "uncertain" — данных недостаточно.\n\n'
    "best_candidate_id: id лучшего кандидата или null.\n"
    'detected_events: список подтверждённых событий: {"candidate_id","start_s","end_s","type","evidence"}.\n'
    'Типы: "vocal_restored" (в V2 восстановлены слова), "mute" (в V1 пропуск в расшифровке), '
    '"bleep", "filter_drop", "reverse", "codec_artifact".\n'
    "confidence: low | medium | high.\n"
    "reason: краткое обоснование на русском (1–3 предложения) со ссылками на таймкоды/слова.\n\n"
    'Отвечай СТРОГО одним JSON-объектом без markdown: '
    '{"verdict":"...","best_candidate_id":"c01"|null,"detected_events":[...],"confidence":"...","reason":"..."}'
)

_RE_FENCE_START = re.compile(r"^```(?:json)?\s*", re.IGNORECASE)
_RE_FENCE_END = re.compile(r"\s*```$")
_RETRY_HTTP = frozenset({429, 500, 502, 503, 504, 529})


def parse_json_answer(content: str) -> dict[str, Any] | None:
    s = (content or "").strip()
    if not s:
        return None
    s = _RE_FENCE_START.sub("", s)
    s = _RE_FENCE_END.sub("", s).strip()
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        pass
    i0 = s.find("{")
    i1 = s.rfind("}")
    if i0 != -1 and i1 > i0:
        try:
            parsed = json.loads(s[i0 : i1 + 1])
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            return None
    return None


def compact_profile_for_llm(profile: dict[str, Any], top_windows: int = 8) -> dict[str, Any]:
    """Compress NumPy profile to global + top-8 windows (saves reasoning tokens)."""
    g = dict(profile.get("global") or {})
    wins = list(profile.get("windows") or [])[:top_windows]
    return {"global": g, "windows": wins}


def image_content(path: str | Path) -> dict[str, Any]:
    """Encode PNG for vision LLM as compact JPEG (~250 KiB vs ~1.7 MiB PNG).

    Lossless PNG stays on disk for Admin UI; JPEG keeps HTTP POST bodies small
    enough to upload within write timeouts without losing spectrogram legibility.
    """
    raw: bytes
    mime = "image/png"
    try:
        import io

        from PIL import Image

        im = Image.open(path).convert("RGB")
        if max(im.size) > 1280:
            im.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85, optimize=True)
        raw = buf.getvalue()
        mime = "image/jpeg"
    except Exception:  # noqa: BLE001
        raw = Path(path).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}


def build_user_content(
    candidates: list[dict[str, Any]],
    track_meta: dict[str, Any],
    pass_name: str,
) -> list[dict[str, Any]]:
    meta_lines = []
    feat_parts = []
    for c in candidates:
        cid = c["candidate_id"]
        meta_lines.append(
            json.dumps(
                {
                    "candidate_id": cid,
                    "source": c.get("source"),
                    "external_id": c.get("external_ref"),
                    "title": c.get("title"),
                    "artists": c.get("artists"),
                    "duration_sec": c.get("duration_sec"),
                    "bitrate_kbps": c.get("bitrate_kbps"),
                    "file_sha256": c.get("sha256"),
                },
                ensure_ascii=False,
            )
        )
        compact = compact_profile_for_llm(c.get("profile") or {}, top_windows=8)
        feat_parts.append(f"--- {cid} ---\n{json.dumps(compact, ensure_ascii=False)}")

    header = (
        f"ПАСС: {pass_name}\n"
        f"ТРЕК: {track_meta.get('title')} — {', '.join(track_meta.get('artists') or [])} "
        f"(track_id={track_meta.get('track_id')})\n"
        f"V1 помечен пользователем как отцензуренный. Позиция репорта (ms): {track_meta.get('position_ms')}.\n"
        f"Кандидатов в запросе: {len(candidates)}.\n\n"
        "МЕТАДАННЫЕ КАНДИДАТОВ:\n"
        + "\n".join(meta_lines)
        + "\n\nNUMPY-ФИЧИ (global + top-8 окон):\n"
        + "\n".join(feat_parts)
        + "\n\nИЗОБРАЖЕНИЯ (для каждого кандидата overview.png, затем zoom_top.png если есть):"
    )
    parts: list[dict[str, Any]] = [{"type": "text", "text": header}]
    for c in candidates:
        cid = c["candidate_id"]
        ov = c.get("overview_path")
        if ov and Path(ov).is_file():
            parts.append({"type": "text", "text": f"overview.png — {cid}"})
            parts.append(image_content(ov))
        zt = c.get("zoom_path")
        if zt and Path(zt).is_file():
            parts.append({"type": "text", "text": f"zoom_top.png — {cid}"})
            parts.append(image_content(zt))
    parts.append({"type": "text", "text": "Верни строго JSON по схеме из системного сообщения."})
    return parts


def format_transcript_lines(tr: dict[str, Any], words_per_line: int = 12) -> str:
    lines: list[str] = []
    for seg in tr.get("segments") or []:
        words = seg.get("words") or []
        if words:
            for i in range(0, len(words), words_per_line):
                chunk = words[i : i + words_per_line]
                t0 = float(chunk[0].get("start") or 0.0)
                t1 = float(chunk[-1].get("end") or t0)
                text = " ".join(str(w.get("w") or "").strip() for w in chunk).strip()
                if text:
                    lines.append(f"[{t0:.2f}–{t1:.2f}] {text}")
        else:
            text = str(seg.get("text") or "").strip()
            if text:
                t0 = float(seg.get("start") or 0.0)
                t1 = float(seg.get("end") or t0)
                lines.append(f"[{t0:.2f}–{t1:.2f}] {text}")
    if not lines and tr.get("text"):
        lines.append(str(tr["text"]).strip())
    return "\n".join(lines)


def build_stt_user_content(
    v1_transcript: dict[str, Any],
    candidates: list[dict[str, Any]],
    track_meta: dict[str, Any],
) -> str:
    blocks = [
        "РЕЖИМ: C1 (только STT-расшифровки, без спектрограмм)",
        f"ТРЕК: {track_meta.get('title')} — {', '.join(track_meta.get('artists') or [])} "
        f"(track_id={track_meta.get('track_id')})",
        f"Позиция репорта (ms): {track_meta.get('position_ms')}",
        "",
    ]
    for c in candidates:
        blocks.append(
            f"=== {c['candidate_id']} | источник {c.get('source')} | {c.get('title')} | "
            f"{', '.join(c.get('artists') or [])} | {c.get('duration_sec')} с ==="
        )
        blocks.append("РАСШИФРОВКА V2:")
        blocks.append(format_transcript_lines(c.get("transcript") or {}))
        blocks.append("")
    blocks.append("=== V1 (отцензуренный) ===")
    blocks.append("РАСШИФРОВКА V1:")
    blocks.append(format_transcript_lines(v1_transcript))
    blocks.append("")
    blocks.append("Верни строго JSON по схеме из системного сообщения.")
    return "\n".join(blocks)


def _extract_tokens(raw: dict[str, Any]) -> dict[str, Any]:
    usage = raw.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "prompt": int(usage.get("prompt_tokens") or 0),
        "completion": int(usage.get("completion_tokens") or 0),
        "reasoning": int(details.get("reasoning_tokens") or 0),
        "total": int(usage.get("total_tokens") or 0),
        "cost_usd": float(usage.get("cost") or 0.0),
    }


async def call_teamorouter(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 16384,
    reasoning_effort: str = "high",
    retries: int = 1,
    deadline_s: float = 300.0,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Call configured TeamoRouter (DeepSeek 1214) endpoint with bounded time budget.

    Reasoning + vision calls legitimately take 50-115s, so read timeout is >=150s
    (or DEEPSEEK_TIMEOUT when larger), while connect/pool/write timeouts stay short.
    A hard overall `deadline_s` bounds retries plus the length retry together.
    """
    api_key = settings.deepseek_api_key
    base_url = settings.deepseek_base_url.rstrip("/")
    model = settings.deepseek_model
    read_timeout = max(float(settings.deepseek_timeout), 150.0)
    timeout_cfg = httpx.Timeout(connect=10.0, read=read_timeout, write=60.0, pool=10.0)
    if not api_key:
        return {"status": "error", "error": "DEEPSEEK_API_KEY is unset", "tokens": {}, "cost_usd": 0.0}

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=timeout_cfg)
    t0 = time.monotonic()

    async def _once(limit_tokens: int) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": limit_tokens,
            "reasoning": {"effort": reasoning_effort},
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        last_err = ""
        for attempt in range(max(0, retries) + 1):
            try:
                resp = await client.post(
                    f"{base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=timeout_cfg,
                )
            except httpx.ReadTimeout:
                # Model stalled past read timeout; an immediate duplicate waits
                # just as long. Return promptly within the overall deadline.
                last_err = "read_timeout"
                return {"status": "error", "error": last_err, "tokens": {}, "cost_usd": 0.0}
            except Exception as exc:  # noqa: BLE001
                last_err = f"request_error:{type(exc).__name__}"
                if attempt < retries:
                    await _sleep(min(3.0 * (attempt + 1), 6.0))
                    continue
                return {"status": "error", "error": last_err, "tokens": {}, "cost_usd": 0.0}
            if resp.status_code in _RETRY_HTTP and attempt < retries:
                last_err = f"http_{resp.status_code}"
                await _sleep(min(5.0 * (attempt + 1), 10.0))
                continue
            if resp.status_code >= 400:
                return {
                    "status": "error",
                    "error": f"http_{resp.status_code}:len={len(resp.text)}",
                    "tokens": {},
                    "cost_usd": 0.0,
                }
            try:
                raw = resp.json()
            except ValueError as exc:
                return {"status": "error", "error": f"bad_json:{exc}", "tokens": {}, "cost_usd": 0.0}
            choice = (raw.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            finish_reason = choice.get("finish_reason")
            tokens = _extract_tokens(raw)
            parsed = parse_json_answer(content)
            return {
                "status": "ok",
                "model": raw.get("model") or model,
                "finish_reason": finish_reason,
                "content": content,
                "parsed": parsed,
                "tokens": tokens,
                "cost_usd": float(tokens.get("cost_usd") or 0.0),
            }
        return {"status": "error", "error": last_err or "retries_exhausted", "tokens": {}, "cost_usd": 0.0}

    async def _run_with_length_retry() -> dict[str, Any]:
        res = await _once(max_tokens)
        if (
            res.get("status") == "ok"
            and res.get("parsed") is None
            and res.get("finish_reason") == "length"
            and max_tokens < 32768
        ):
            log.info("replacement llm hit length limit; retrying with max_tokens=32768")
            retry_res = await _once(32768)
            # Accumulate tokens/cost across both calls
            if retry_res.get("status") == "ok":
                prev_t = res.get("tokens") or {}
                cur_t = retry_res.get("tokens") or {}
                retry_res["tokens"] = {
                    k: (prev_t.get(k, 0) + cur_t.get(k, 0))
                    for k in ("prompt", "completion", "reasoning", "total", "cost_usd")
                }
                retry_res["cost_usd"] = float(res.get("cost_usd") or 0.0) + float(
                    retry_res.get("cost_usd") or 0.0
                )
            res = retry_res
        return res

    try:
        try:
            res = await asyncio.wait_for(_run_with_length_retry(), timeout=max(1.0, float(deadline_s)))
        except TimeoutError:
            # Uses CancelledError internally, so the broad except Exception inside
            # _once cannot swallow cancellation like it would with asyncio.timeout.
            res = {
                "status": "error",
                "error": f"llm_deadline_exceeded:{int(deadline_s)}s",
                "tokens": {},
                "cost_usd": 0.0,
            }
        res["elapsed_s"] = round(time.monotonic() - t0, 2)
        return res
    finally:
        if owns_client:
            await client.aclose()


async def _sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def call_llm_pass_ab(
    candidates: list[dict[str, Any]],
    track_meta: dict[str, Any],
    pass_name: str,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(candidates, track_meta, pass_name)},
    ]
    return await call_teamorouter(msgs, http_client=http_client)


async def call_llm_pass_c1(
    v1_transcript: dict[str, Any],
    candidates: list[dict[str, Any]],
    track_meta: dict[str, Any],
    *,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_STT},
        {"role": "user", "content": build_stt_user_content(v1_transcript, candidates, track_meta)},
    ]
    return await call_teamorouter(msgs, http_client=http_client)


def verify_llm_events(
    parsed: dict[str, Any] | None,
    candidates_by_id: dict[str, dict[str, Any]],
    *,
    tol_s: float = 1.5,
    max_median_abs_db: float = 2.5,
    require_numpy_windows: bool = True,
    windows_profile: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Verify LLM detected_events match real NumPy windows and mastering is close.

    `median_abs_db` (track mastering) is always checked on the candidate's main
    full-mix profile. Window timecodes are checked against `windows_profile`
    (e.g. vocal-stem profile for Pass B) when provided, else main profile.
    """
    if not parsed:
        return False, ["unparsed_response"]
    best_id = parsed.get("best_candidate_id")
    if not best_id or best_id not in candidates_by_id:
        return False, ["missing_or_unknown_best_candidate_id"]
    cand = candidates_by_id[best_id]
    prof = cand.get("profile") or {}
    g = prof.get("global") or {}
    reasons: list[str] = []

    med_db = float(g.get("median_abs_db") or 0.0)
    if med_db > max_median_abs_db:
        reasons.append(f"different_mastering_median_db={med_db:.2f}>{max_median_abs_db}")

    if require_numpy_windows:
        win_src = windows_profile if windows_profile is not None else prof
        wins = win_src.get("windows") or []
        events = [
            ev
            for ev in (parsed.get("detected_events") or [])
            if isinstance(ev, dict)
            and ev.get("candidate_id") in (None, best_id)
            and ev.get("type") != "codec_artifact"
        ]
        if events and wins:
            unmatched = 0
            for ev in events:
                raw_s = ev.get("start_s")
                if raw_s is None:
                    unmatched += 1
                    continue
                try:
                    ev_s = float(raw_s)
                    raw_e = ev.get("end_s")
                    ev_e = float(raw_e) if raw_e is not None else ev_s
                except (TypeError, ValueError):
                    unmatched += 1
                    continue
                hit = any(
                    ev_s <= float(w["end_s"]) + tol_s and ev_e >= float(w["start_s"]) - tol_s
                    for w in wins
                )
                if not hit:
                    unmatched += 1
            if unmatched == len(events):
                reasons.append("hallucinated_events_outside_numpy_windows")
        elif events and not wins:
            reasons.append("events_claimed_without_numpy_windows")

    return (len(reasons) == 0), reasons


def _canonical_vote_key(cid: str | None, candidates_by_id: dict[str, dict[str, Any]]) -> str | None:
    if not cid or cid not in candidates_by_id:
        return None
    sha = candidates_by_id[cid].get("sha256")
    return f"sha:{sha}" if sha else f"cid:{cid}"


def arbitrate_censored_votes(
    votes: dict[str, dict[str, Any]],
    candidates_by_id: dict[str, dict[str, Any]],
    *,
    ml_enabled: bool = True,
    profiles_by_pass: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Arbitrate Pass A / B / C1 decisions for a censored batch."""
    # Mode F1 (shadow / Pass A only)
    if not ml_enabled or set(votes.keys()) == {"A"}:
        a = votes.get("A") or {}
        verdict = a.get("verdict")
        best_id = a.get("best_candidate_id")
        conf = (a.get("confidence") or "low").lower()
        if verdict == "candidate_differs_likely_uncensored" and best_id in candidates_by_id:
            if conf == "low":
                return {"action": "review", "best_candidate_id": best_id, "reason": "pass_a_low_confidence"}
            ok, issues = verify_llm_events(a, candidates_by_id, require_numpy_windows=True)
            if ok:
                return {"action": "accept", "best_candidate_id": best_id, "reason": "pass_a_confirmed"}
            return {"action": "review", "best_candidate_id": best_id, "reason": ";".join(issues)}
        if verdict == "uncertain":
            return {"action": "review", "best_candidate_id": None, "reason": "pass_a_uncertain"}
        return {"action": "next_batch", "best_candidate_id": None, "reason": str(verdict or "no_verdict")}

    # Full mode (A, B, C1)
    positive_by_key: dict[str, list[tuple[str, str]]] = {}
    conflicts: set[str] = set()
    for stage in ("A", "B", "C1"):
        p = votes.get(stage)
        if not p:
            continue
        if p.get("verdict") == "candidate_differs_likely_uncensored":
            cid = p.get("best_candidate_id")
            vkey = _canonical_vote_key(cid, candidates_by_id)
            if vkey and cid:
                positive_by_key.setdefault(vkey, []).append((stage, cid))
                conflicts.add(vkey)

    # Distinct candidates picked by positive votes -> review
    if len(conflicts) > 1:
        return {"action": "review", "best_candidate_id": None, "reason": "votes_conflict_on_candidates"}

    if len(conflicts) == 1:
        vkey = next(iter(conflicts))
        supporters = positive_by_key[vkey]
        rep_stage, rep_cid = supporters[0]
        if len(supporters) >= 2:
            # Verify mastering & windows on the strongest visual vote (B preferred over A)
            supporter_stages = {st for st, _ in supporters}
            verify_stage = next((st for st in ("B", "A") if st in supporter_stages), rep_stage)
            win_prof = None
            if profiles_by_pass and verify_stage in profiles_by_pass:
                win_prof = profiles_by_pass[verify_stage].get(rep_cid)
            ok, issues = verify_llm_events(
                votes[verify_stage],
                candidates_by_id,
                require_numpy_windows=(verify_stage in ("A", "B")),
                windows_profile=win_prof,
            )
            confs = {(votes[st].get("confidence") or "low").lower() for st, _ in supporters}
            if ok and confs != {"low"}:
                return {
                    "action": "accept",
                    "best_candidate_id": rep_cid,
                    "reason": f"majority_votes:{','.join(st for st, _ in supporters)}",
                }
            return {
                "action": "review",
                "best_candidate_id": rep_cid,
                "reason": ";".join(issues) if issues else "majority_low_confidence",
            }

        # Case 35206 invariant: C1 high with restored words when A/B are all_identical
        if rep_stage == "C1":
            c1 = votes["C1"]
            c1_conf = (c1.get("confidence") or "low").lower()
            ab_verdicts = {
                (votes.get(st) or {}).get("verdict") for st in ("A", "B") if st in votes
            }
            if c1_conf == "high" and ab_verdicts <= {"all_identical", None}:
                ok, issues = verify_llm_events(c1, candidates_by_id, require_numpy_windows=False)
                if ok:
                    return {
                        "action": "accept",
                        "best_candidate_id": rep_cid,
                        "reason": "c1_high_restored_lyrics_case_35206",
                    }
                return {"action": "review", "best_candidate_id": rep_cid, "reason": ";".join(issues)}

        return {
            "action": "review",
            "best_candidate_id": rep_cid,
            "reason": f"single_vote_{rep_stage}",
        }

    # No positive votes
    if any((votes.get(st) or {}).get("verdict") == "uncertain" for st in ("A", "B", "C1")):
        return {"action": "review", "best_candidate_id": None, "reason": "uncertain_votes"}
    return {"action": "next_batch", "best_candidate_id": None, "reason": "all_identical_or_mismatch"}


def select_best_quality_winner(
    confirmed_candidates: list[dict[str, Any]],
    v1_lossless: lossless.LosslessAnalysis | None,
) -> tuple[dict[str, Any] | None, str]:
    """Apply quality policy (Guide §1 #9): verified_clean lossless > honest MP3 320 / AAC 256.

    Honest lossy (>=192 kbps, decode_ok, no cutoff <16 kHz) CAN auto-replace even a censored FLAC.
    """
    clean_lossless: list[tuple[tuple[int, int], dict[str, Any]]] = []
    honest_lossy: list[tuple[int, dict[str, Any]]] = []

    for c in confirmed_candidates:
        la: lossless.LosslessAnalysis | None = c.get("lossless")
        if la is None:
            continue
        eff, _why = lossless.compare_with_v1(la, v1_lossless, mode="censored")
        if eff == "verified_clean":
            clean_lossless.append(((int(la.sample_rate or 0), int(la.bitrate_kbps or 0)), c))
        elif eff == "honest_lossy":
            honest_lossy.append((int(la.bitrate_kbps or 0), c))

    if clean_lossless:
        clean_lossless.sort(key=lambda pair: pair[0], reverse=True)
        return clean_lossless[0][1], "verified_clean_lossless"
    if honest_lossy:
        honest_lossy.sort(key=lambda pair: pair[0], reverse=True)
        return honest_lossy[0][1], "honest_lossy"
    return None, "no_candidate_passed_quality_policy"
