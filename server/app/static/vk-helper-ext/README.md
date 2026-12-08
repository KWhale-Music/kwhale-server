# KWhale VK Sync (Manifest V3)

Мини-расширение для браузера, которое извлекает `HttpOnly` cookie `p` (`login.vk.ru`), `remixsid`/`remixnsid` (`vk.ru`) и свежий `web_token` (`app_id=6287487`) для коннектора ВКонтакте в KWhale.

## Установка (Chrome / Edge / Brave / Opera / Яндекс)
1. Скачайте и распакуйте ZIP из `/admin` → ВКонтакте → «Скачать расширение (.zip)».
2. Откройте `chrome://extensions` и включите **Режим разработчика** (Developer mode).
3. Нажмите **Загрузить распакованное расширение** (Load unpacked) и выберите распакованную папку.
4. Войдите в VK (`https://vk.ru`), откройте иконку **KWhale VK Sync** → нажмите **«Отправить в KWhale»** (или **«Скопировать JSON»** и вставьте в `/admin`).

## Установка (Firefox)
### Обычный Firefox Release (без подписи Mozilla AMO)
Обычный Firefox блокирует постоянную установку неподписанных `.xpi`, поэтому удобнее всего временная загрузка или Developer Edition:
1. Скачайте `.zip` (и распакуйте) или `.xpi` из `/admin` → ВКонтакте (или из `release/kwhale-vk-sync-firefox.xpi`).
2. Откройте `about:debugging#/runtime/this-firefox`.
3. Нажмите **Загрузить временное дополнение…** (Load Temporary Add-on…) и выберите `manifest.json` (из распакованного ZIP) или файл `kwhale-vk-sync-firefox.xpi`.
4. При первом использовании на сайте `test.dueattendant149.org` или `vk.ru` подтвердите доступ к сайту, если Firefox спросит.

### Firefox Developer Edition / Nightly / ESR (постоянная установка `.xpi`)
1. Откройте `about:config` → найдите `xpinstall.signatures.required` и переключите в `false`.
2. Откройте `about:addons` → шестерёнка ⚙ → **Установить дополнение из файла…** → выберите `kwhale-vk-sync-firefox.xpi` (либо перетащите `.xpi` в окно Firefox).
