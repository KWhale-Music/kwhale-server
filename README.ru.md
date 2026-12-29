<div align="center">

[English](README.md) | **Русский**

<br/>

<img src="docs/images/cover.png" alt="KWhale Server — self-hosted music streaming" width="100%"/>

# KWhale Server

**Self-hosted музыкальный бэкенд — свой каталог, свои правила.**

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-edition%202024-DEA584.svg)](https://www.rust-lang.org/)
[![Axum](https://img.shields.io/badge/Axum-0.8-24292F.svg)](https://github.com/tokio-rs/axum)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791.svg)](https://www.postgresql.org/)
[![Release](https://img.shields.io/github/v/release/KWhale-Music/kwhale-server?include_prereleases)](https://github.com/KWhale-Music/kwhale-server/releases)
[![CI](https://github.com/KWhale-Music/kwhale-server/actions/workflows/ci.yml/badge.svg)](https://github.com/KWhale-Music/kwhale-server/actions/workflows/ci.yml)

</div>

Бэкенд на Rust (Axum 0.8) + PostgreSQL 16 (`pgvector`) для вашей музыкальной библиотеки:
единый API `/v1`, каталог, плейлисты, стриминг, AI-рекомендации, шеринг, обновлённая
админ-панель `/admin`, Essentia DSP sidecar и CLI полного развёртывания `kwhale`.
Сервер рассчитан на self-hosted запуск в Docker и не зависит от внешних SaaS.

Часть семьи **KWhale**:
[kwhale-android](https://github.com/KWhale-Music/kwhale-android) ·
[kwhale-desktop](https://github.com/KWhale-Music/kwhale-desktop) ·
[kwhale-agent](https://github.com/KWhale-Music/kwhale-agent)

## Возможности

- **Единый API `/v1`** — обратно совместимый контракт (OpenAPI, ошибки RFC 7807 `application/problem+json`): auth, каталог, плейлисты, лайки, события, библиотека, загрузки, миксы, шеринг, скоринг, админка.
- **Каталог и локальная библиотека** — треки, альбомы, исполнители, плейлисты, избранное, история, загрузки, ISRC-дедупликация и неразрушающее слияние метаданных и соавторов.
- **Стриминг** — HTTP `Range` / `206`, транскодирование в Opus, LRU-кэш (кэшируются только полные тела), таймауты на чанк чтения и вычищение подписанных URL из логов.
- **AI-рекомендации** — вкусовая модель на событиях, 6 настроений (`morning`, `focus`, `evening_chill`, `party`, `night`, `drive` — «В дорогу»), Seeded Smart Shuffle (первые 10 треков вокруг выбранного трека с плавным переходом), миксы по промпту (`/v1/mixes/prompt`), «Новинки пятницы» и настраиваемые скоринг-профили.
- **Шеринг и embed** — канонические 7-дневные ссылки (`/share`, `/embed`) с серверным рендером OpenGraph-карточек.
- **Админ-панель (`/admin`)** — источники, инвайты, роли, сканирование/бэкфилл качества, контур `wrong_metadata` (с алиасом `bad_quality`) на базе Shazam/AcoustID и опциональный replacement-контур (`slskd` + Vulkan GigaAM).
- **`kwhale` L2 CLI и GHCR** — декларативный `kwhale.toml`, `init`/`adopt`/`apply`/`doctor`, бэкапы/восстановление, управление моделями и SemVer-обновления (`kwhale update` по каналам `stable`/`beta` с проверкой SHA-256 и синхронизацией Android APK).
- **Безопасность** — scrypt с прозрачным рехэшированием, JWT access + ротация refresh-токенов, AES-GCM envelope для учёток источников, fail-fast валидация секретов, seed-админ только создаёт, GC/fsck защищает данные из плейлистов.
- **Заточено под self-hosted** — готовые образы GHCR или сборка из исходников через `docker-compose.yml`, PostgreSQL 16 + `pgvector`, никаких внешних SaaS.

## Скриншоты

<div align="center">
<img src="docs/images/screens-share.png" alt="Публичная share-страница" width="34%"/>
</div>

<br/>

<img src="docs/images/screens-admin.png" alt="Админ-панель: источники и приоритет метаданных" width="100%"/>

## Быстрый старт

### Вариант A — готовые образы GHCR (рекомендуется)

Скачайте бинарь `kwhale-linux-x86_64` из [GitHub Releases](https://github.com/KWhale-Music/kwhale-server/releases) (с проверкой `SHA256SUMS`) или разверните стек напрямую через Docker Compose:

```bash
git clone https://github.com/KWhale-Music/kwhale-server.git
cd kwhale-server

cp .env.example .env
# сгенерируйте секреты и впишите их в .env:
#   JWT_SECRET=$(openssl rand -hex 32)
#   POSTGRES_PASSWORD=$(openssl rand -hex 16)
#   ACCOUNTS_ENC_KEY=$(openssl rand -hex 32)
#   SEED_PASSWORD=<сильный пароль первого админа>

KWHALE_IMAGE_TAG=beta docker compose pull
KWHALE_IMAGE_TAG=beta docker compose up -d

# Проверка здоровья: http://127.0.0.1:19001/v1/health
# Админ-панель:      http://127.0.0.1:19001/admin
```

Через CLI `kwhale` можно управлять всем жизненным циклом и SemVer-обновлениями:

```bash
kwhale init --dir /opt/kwhale      # интерактивный мастер -> kwhale.toml
kwhale apply --dir /opt/kwhale     # генерация .env (0600), compose, systemd-юнитов
kwhale up --dir /opt/kwhale
kwhale doctor --dir /opt/kwhale
kwhale update --check --channel beta
kwhale update --channel beta
```

### Вариант B — сборка из исходников

```bash
git clone https://github.com/KWhale-Music/kwhale-server.git
cd kwhale-server
cp .env.example .env
# заполните секреты в .env (chmod 600 .env)

docker compose up -d --build
```

### Тесты

Тесты всегда работают строго с изолированной БД `kwhale_test` (никогда — с боевой):

```bash
cd server-rs
KWHALE_TEST_DATABASE_URL=postgresql://kwhale:kwhale@127.0.0.1:5433/kwhale_test \
  cargo test --workspace -- --test-threads=1
```

Чёрноящичный контрактный сьют (HTTP + прямые проверки БД) находится в `tests-blackbox/` и прогоняется как против Rust-сервера, так и против замороженного Python-оракула.

## Конфигурация

Всё задаётся через переменные окружения (см. `.env.example`) или `kwhale.toml` при работе через CLI:

| Переменная | Назначение |
|---|---|
| `KWHALE_IMAGE_TAG` | тег образов GHCR (`beta`, `latest` или точный, например `v3.0.0-beta.2`) |
| `KWHALE_CONTAINER_USER` | `UID:GID` контейнеров (по умолчанию `10001:10001`; `0:0` при смешанных правах `./data`) |
| `DATABASE_URL` | DSN PostgreSQL |
| `POSTGRES_PASSWORD` | пароль PostgreSQL; сгенерируйте случайный |
| `JWT_SECRET` | секрет подписи access-токенов (`openssl rand -hex 32`). Смена инвалидирует все сессии |
| `ACCOUNTS_ENC_KEY` | ключ AES-GCM для учёток источников (`openssl rand -hex 32`). Смена делает старые учётки нечитаемыми |
| `SEED_USERNAME` / `SEED_PASSWORD` / `SEED_EMAIL` | bootstrap-админ (только создание, никогда не перезаписывает) |
| `WEBUI_DIR` / `CONNECTORS_DIR` | каталоги оверрайда веб-интерфейса и внешних drop-in JSON-RPC коннекторов |
| `GIGA_EMBEDDINGS_URL` | внешний сервис эмбеддингов для индексации и промпт-миксов |
| `DEEPSEEK_API_KEY` / `DEEPSEEK_MODEL` | опциональный LLM для тегирования и промпт-миксов (по умолчанию `deepseek-chat`) |
| `ACOUSTID_CLIENT` | опциональный ключ AcoustID для поиска по фингерпринту в `wrong_metadata` |
| `STREAM_CACHE_MAX_MB` / `STREAM_CACHE_TTL_HOURS` | бюджет кэша стримов |
| `PROXY_ENABLED`, `SOURCE_PROXY_DEFAULT`, `VPN_PROXY`, `SHAZAM_PROXY` | опциональный прокси-роутинг по источникам |

## Коннекторы

Публичная версия сервера **не содержит готовых коннекторов** к сторонним музыкальным
сервисам: они работают с внешними API на условиях этих сервисов.

- **Контракт и реестр:** `server-rs/crates/kwhale-connectors/`
- **Локальный компилируемый оверлей (gitignored):** `server-rs/crates/kwhale-connectors-local/` (сборка с `LOCAL_CONNECTORS=1`)
- **Внешние runtime-плагины:** drop-in JSON-RPC коннекторы в `CONNECTORS_DIR` (`./data/connectors.d`) — можно добавлять и заменять с перезапуском сервера без перекомпиляции.

Руководство по написанию коннектора — скилл
[`kwhale-connectors`](https://github.com/KWhale-Music/kwhale-agent/tree/main/skills/kwhale-connectors)
в KWhale Agent. Используйте сторонние API в соответствии с их условиями; авторы не несут
ответственности за ненадлежащее использование.

## Архитектура

```
server-rs/
├── crates/
│   ├── kwhale-core/              # конфиг, нормализация, ISRC-дедуп, ранжирование поиска, общие типы
│   ├── kwhale-db/                # пул sqlx + загрузчик схемы (вшивает server/app/schema.sql)
│   ├── kwhale-connectors/        # трейт Connector, реестр, HttpCore, DASH, загрузчик JSON-RPC плагинов
│   ├── kwhale-connectors-local/  # gitignored локальный оверлей источников (только приватные сборки)
│   ├── kwhale-media/             # стриминг, Opus-транскод, downloader, GC, обложки, share-карточки, repair
│   ├── kwhale-rec/               # индексатор, скоринг, миксы/промпты, Smart Shuffle, новинки недели
│   ├── kwhale-replacement/       # replacement v3, контур wrong_metadata, slskd, GigaAM FFI
│   ├── kwhale-api/               # роутеры Axum 0.8 (/v1, /admin, /share, /embed), ошибки RFC 7807
│   ├── kwhale-server/            # мультиролевой бинарь (api, indexer, downloader, replacement, задачи)
│   └── kwhale-cli/               # CLI `kwhale` (деплой, DR, модели, SemVer-обновления)
├── dsp/                          # контейнер-сайткар Essentia DSP (kwhale_dsp.py)
├── scripts/kwhale-shazam         # хелпер распознавания Shazam для wrong_metadata
└── docs/adr/                     # Architecture Decision Records
tests-blackbox/                   # чёрноящичный контрактный тест-сьют (HTTP + БД)
server/                           # замороженный legacy Python-оракул (хранит общий server/app/schema.sql)
CHANGELOG.md                      # история релизов
```

## Статус

**Rust v3 Beta (`v3.0.0-beta.2`)** — работает ежедневно в проде на живой многопользовательской
библиотеке; SemVer-релизы публикуются в GitHub Releases с готовыми GHCR-образами
(`:beta` / `:latest`) и бинарём `kwhale-linux-x86_64`. Миграции в `server/app/schema.sql`
развиваются аддитивно.

## Лицензия

[AGPL-3.0](LICENSE) — можно запускать, изменять и распространять сервер, но если
предлагаете его как сетевой сервис — обязаны выкладывать свои изменения под той же лицензией.

Исключение — шрифты: **Roboto** (Apache-2.0) и **DejaVu Sans** (Bitstream Vera / DejaVu)
остаются под своими лицензиями и не покрываются AGPL.
