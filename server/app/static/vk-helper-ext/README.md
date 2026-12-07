# KWhale VK Sync (Manifest V3)

Мини-расширение для браузера, которое извлекает `HttpOnly` cookie `p` (`login.vk.ru`), `remixsid`/`remixnsid` (`vk.ru`) и свежий `web_token` (`app_id=6287487`) для коннектора ВКонтакте в KWhale.

## Установка (Chrome / Edge / Brave / Opera / Яндекс)
1. Скачайте и распакуйте ZIP из `/admin` → ВКонтакте → «Скачать расширение (.zip)».
2. Откройте `chrome://extensions` и включите **Режим разработчика** (Developer mode).
3. Нажмите **Загрузить распакованное расширение** (Load unpacked) и выберите распакованную папку.
4. Войдите в VK (`https://vk.ru`), откройте иконку **KWhale VK Sync** → нажмите **«Отправить в KWhale»** (или **«Скопировать JSON»** и вставьте в `/admin`).

## Установка (Firefox)
1. Распакуйте ZIP, откройте `about:debugging#/runtime/this-firefox` → **Загрузить временное дополнение** → выберите `manifest.json`.
