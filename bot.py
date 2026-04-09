import os
import asyncio
from loguru import logger
from dotenv import load_dotenv

from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import Command
from aiogram.utils.chat_action import ChatActionSender

from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage

# Загружаем переменные окружения из .env в текущей папке
load_dotenv()

# Наши модули
from memory import MemoryManager
from tools import fact_tool, describer_tool, weather_tool

# Токены и ключи
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not TELEGRAM_TOKEN or not OPENAI_API_KEY:
    raise ValueError("Убедитесь, что TELEGRAM_BOT_TOKEN и OPENAI_API_KEY заданы в окружении")

# Инициализация бота и памяти
bot = Bot(token=TELEGRAM_TOKEN)
dp = Dispatcher()

logger.info("Подключение к памяти Pinecone...")
pinecone_db = MemoryManager()


def create_agent() -> Agent:
    """Создает новый инстанс агента Haystack, чтобы контекст не смешивался при конкурентных вызовах."""
    # Создаем генератор с промптом
    chat_generator = OpenAIChatGenerator(
        model="gpt-4o-mini"
    )
    # Собираем агента
    agent = Agent(
        chat_generator=chat_generator,
        tools=[fact_tool, describer_tool, weather_tool]
    )
    return agent

@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    """Обработчик команды /start"""
    logger.info(f"Пользователь {message.from_user.id} начал диалог.")
    await message.answer(
        "Привет! Я ваш умный персональный помощник с долгосрочной памятью (Pinecone).\n"
        "Вы можете общаться со мной, а также просить случайные факты о собаках, картинки пород или узнать текущую погоду в любом городе!"
    )

@dp.message(F.text)
async def handle_user_message(message: types.Message):
    """Основной обработчик текстовых сообщений."""
    user_id = str(message.from_user.id)
    user_text = message.text
    
    logger.info(f"От [{user_id}]: {user_text}")

    # Показываем статус "печатает" пока бот думает
    async with ChatActionSender.typing(bot=bot, chat_id=message.chat.id):
        
        # 1. Извлекаем старый семантический контекст для персонального обращения
        logger.info("Извлечение контекста из Pinecone...")
        # Используем asyncio.to_thread, чтобы синхронные запросы (Haystack/Pinecone) не блокировали aiogram
        memory_context = await asyncio.to_thread(pinecone_db.get_context, user_id, user_text, top_k=5)
        
        # 2. Формируем System Prompt с вшитым контекстом собеседника
        sys_prompt = (
            "Ты — полезный, умный AI-ассистент в Телеграме. Общайся с пользователем дружелюбно.\n"
            "У тебя есть доступ к историческому контексту и памяти пользователя.\n"
        )
        if memory_context:
            sys_prompt += f"Вот воспоминания из прошлых диалогов пользователя, релевантные сейчас:\n{memory_context}\n"
        else:
            sys_prompt += "Память об этом пользователе пока пуста.\n"
            
        sys_prompt += (
            "Используй контекст только если он подходит для ответа. "
            "Вешаться на факт наличия памяти не нужно — просто веди естественный диалог. "
            "Также у тебя есть инструменты для работы с собаками (описание картинок и факты) и для получения текущей погоды в любом городе. "
            "Используй инструменты, если пользователь просит об этом!"
        )
        
        # 3. Вызываем агента
        agent = create_agent()
        logger.info("Модель и агент обрабатывают запрос + инструменты...")
        
        try:
            # Haystack Agent является синхронным, так что вызываем его через to_thread
            result = await asyncio.to_thread(
                agent.run,
                messages=[
                    ChatMessage.from_system(sys_prompt),
                    ChatMessage.from_user(user_text)
                ]
            )
            # Последнее сообщение - это ответ бота
            bot_reply = result["messages"][-1].text
        except Exception as e:
            logger.error(f"Ошибка при работе Агента: {e}")
            await message.answer("Произошла ошибка при выполнении запроса Агентом.")
            return

        # 4. Отправляем ответ пользователю, обрабатывая возможную картинку
        # Если инструмент описания картинки вернул <IMAGE_URL>...
        if bot_reply and "<IMAGE_URL>" in bot_reply:
            try:
                # Извлекаем URL
                parts = bot_reply.split("<IMAGE_URL>")
                before = parts[0]
                url_and_after = parts[1].split("</IMAGE_URL>")
                url = url_and_after[0].strip()
                after = url_and_after[1]
                
                # Формируем чистый текст
                clean_reply = (before + after).strip()
                
                # Отправляем фото
                await message.answer_photo(photo=url)
                bot_reply = clean_reply # Заменяем текст на очищенный для текстового сообщения
            except Exception as e:
                logger.error(f"Ошибка при извлечении и отправке изображения: {e}")
                
        # Отправляем текстовый ответ (или очищенное описание картинки)
        if bot_reply:
            await message.answer(bot_reply)

        # 5. Сохраняем диалог в долгосрочную память Pinecone (для будущего поиска)
        # По требованию задания сохраняем только сообщения пользователя
        logger.info("Сохранение нового контекста в память...")
        await asyncio.to_thread(pinecone_db.save_message, user_id, user_text, "user")
        # if bot_reply:
        #     await asyncio.to_thread(pinecone_db.save_message, user_id, bot_reply, "assistant")


async def main():
    """Точка входа."""
    logger.info("Запуск Telegram-бота с Haystack Agent...")
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Бот остановлен пользователем.")
