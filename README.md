# Haystack Agent Telegram Bot

Умный Telegram-бот, построенный на базе **Aiogram 3** и **Haystack 2.0**. Бот использует архитектуру агентов (OpenAI Agent), обладает долгосрочной памятью на базе **Pinecone** и умеет динамически вызывать разнообразные инструменты.

## 🚀 Возможности

- **Долгосрочная память (RAG):** Сообщения пользователя сохраняются в векторную базу данных Pinecone (с помощью эмбеддингов OpenAI). Перед каждым ответом бот извлекает релевантный контекст общения из памяти.
- **Интегрированные инструменты (Tools):**
  - 🐶 **Факты о собаках:** Получает случайный факт через встроенный API (`get_dog_fact`).
  - 📸 **Определитель пород:** Достает случайное фото собаки по API и использует зрение OpenAI (`gpt-4o`) для её детального описания (`get_and_describe_dog_image`).
  - ⛅ **Текущая погода:** Запрашивает погоду для любого города через `wttr.in` (`get_weather`).
- **Мониторинг:** Развернутое и красивое логирование с помощью `loguru` (удобно для наблюдения за тем, как агент рассуждает и как дергает инструменты под капотом).

## 🛠 Стек технологий

- Python 3.10+
- [Aiogram 3.x](https://docs.aiogram.dev/en/latest/) 
- [Haystack 2.x](https://haystack.deepset.ai/) (`haystack-ai`, `pinecone-haystack`)
- [Pinecone](https://www.pinecone.io/) (Vector Database)
- [OpenAI API](https://openai.com/)
- [Loguru](https://loguru.readthedocs.io/en/stable/)

## ⚙️ Установка и запуск

1. **Клонируйте репозиторий:**
   ```bash
   git clone <URL_вашего_репозитория>
   cd haystack-bot
   ```

2. **Создайте и активируйте виртуальное окружение:**
   ```bash
   python -m venv .venv
   
   # Для Windows:
   .venv\Scripts\activate
   # Для Linux/macOS:
   source .venv/bin/activate
   ```

3. **Установите зависимости:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Настройка окружения:**
   Скопируйте пример файла конфигурации или создайте свой файл `.env`:
   ```bash
   cp .env.example .env
   ```
   В файле `.env` обязательно укажите следующие ключи:
   - `TELEGRAM_BOT_TOKEN` — токен вашего Telegram-бота (от @BotFather)
   - `OPENAI_API_KEY` — ключ API OpenAI
   - `PINECONE_API_KEY` — ключ API вашего проекта Pinecone
   - `PINECONE_INDEX` — название вашего индекса (по умолчанию, например, `haystack-base`)

5. **Запуск бота:**
   ```bash
   python bot.py
   ```

## 📝 Структура проекта

- `bot.py` — главный файл, содержит инициализацию Telegram-бота (aiogram) и логику создания Haystack Агента.
- `memory.py` — менеджер долгосрочной памяти; отвечает за векторизацию и коммуникацию с Pinecone Document Store.
- `tools.py` — набор кастомных Haystack компонентов (инструментов), доступных агенту.
- `requirements.txt` — чистые зависимости для запуска приложения.
