import os
from loguru import logger
from haystack import component
from haystack.tools.component_tool import ComponentTool

@component
class DogFactFetcher:
    """Инструмент для получения случайного факта о собаках из внешнего бесплатного API."""
    @component.output_types(fact=str)
    def run(self):
        logger.info("Вызван инструмент DogFactFetcher (поиск факта о собаке)")
        import requests
        try:
            response = requests.get("https://dogapi.dog/api/v2/facts", timeout=5)
            if response.status_code == 200:
                fact = response.json().get("data", [{"attributes": {"body": ""}}])[0]["attributes"]["body"]
                logger.info(f"Инструмент DogFactFetcher получил факт: {fact}")
                return {"fact": fact}
        except Exception as e:
            logger.error(f"Ошибка при вызове DogFactFetcher: {e}")
        return {"fact": "Не удалось получить факт о собаке."}

@component
class DogImageDescriberTool:
    """Инструмент для получения случайной картинки собаки и её описания через OpenAI." """
    @component.output_types(result=str)
    def run(self):
        logger.info("Вызван инструмент DogImageDescriberTool (поиск и описание породы собаки)")
        import requests
        from openai import OpenAI
        
        # 1. Получаем картинку
        try:
            img_resp = requests.get("https://dog.ceo/api/breeds/image/random", timeout=5)
            if img_resp.status_code != 200:
                logger.warning("DogImageDescriberTool: Не удалось получить картинку собаки с API.")
                return {"result": "Не удалось получить картинку собаки с API."}
            
            url = img_resp.json().get("message")
            logger.info(f"DogImageDescriberTool: Получен URL случайной фотографии {url}")
        except Exception as e:
            logger.error(f"DogImageDescriberTool: Ошибка сети при получении картинки: {e}")
            return {"result": f"Ошибка сети при получении картинки: {e}"}
        
        # 2. Описываем картинку с помощью OpenAI (Vision)
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return {"result": "Отсутствует OPENAI_API_KEY, не могу описать картинку."}
            
        client = OpenAI(api_key=api_key)
        try:
            response = client.chat.completions.create(
                model="gpt-4o", # Используем мощную модель для надежного vision (или gpt-4o-mini)
                messages=[
                    {
                        "role": "system", 
                        "content": "Отвечай строго на русском языке, как эксперт-кинолог."
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text", 
                                "text": "Посмотри на эту собаку. Что это за порода? Расскажи краткую предысторию о том, "
                                        "как получилась эта порода и приведи какой-то интересный факт о ней."
                            },
                            {
                                "type": "image_url", 
                                "image_url": {"url": url}
                            }
                        ]
                    }
                ],
                max_tokens=600
            )
            desc = response.choices[0].message.content
            logger.info("DogImageDescriberTool: Успешно сгенерировано описание картинки моделью gpt-4o")
            # Форматируем ответ специальным тегом, чтобы Telegram бот смог извлечь URL и отправить фото
            final_str = f"<IMAGE_URL>{url}</IMAGE_URL>\n{desc}"
            return {"result": final_str}
        except Exception as e:
            logger.error(f"DogImageDescriberTool: Ошибка при генерации описания OpenAI: {e}")
            return {"result": f"Картинка получена (<IMAGE_URL>{url}</IMAGE_URL>), но произошла ошибка при её описании: {e}"}

# Создаем объекты ComponentTool для Haystack Agent
fact_tool = ComponentTool(
    component=DogFactFetcher(),
    name="get_dog_fact",
    description="Полезно использовать, если пользователь просит случайный или интересный факт о собаках."
)

describer_tool = ComponentTool(
    component=DogImageDescriberTool(),
    name="get_and_describe_dog_image",
    description="Полезно использовать, если пользователь просит показать случайную картинку собаки, фотографию породы, или рассказать о случайной породе с картинкой."
)

@component
class WeatherFetcherTool:
    """Инструмент для получения текущей погоды в заданном городе."""
    @component.output_types(weather=str)
    def run(self, city: str):
        logger.info(f"Вызван инструмент WeatherFetcherTool (узнаем погоду для города: '{city}')")
        import requests
        try:
            resp = requests.get(f"https://wttr.in/{city}?format=j1", timeout=5)
            if resp.status_code == 200:
                data = resp.json()
                current = data['current_condition'][0]
                temp = current['temp_C']
                desc = current['weatherDesc'][0]['value']
                feels_like = current['FeelsLikeC']
                humidity = current['humidity']
                info = f"Текущая погода в {city}: {desc}, температура {temp}°C (ощущается как {feels_like}°C), влажность {humidity}%."
                logger.info(f"WeatherFetcherTool: Успешно получены данные: {info}")
                return {"weather": info}
            else:
                logger.warning(f"WeatherFetcherTool: wttr.in API вернул статус {resp.status_code}")
        except Exception as e:
            logger.error(f"WeatherFetcherTool: Ошибка при запросе: {e}")
        return {"weather": f"Не удалось получить погоду для города: {city}."}

weather_tool = ComponentTool(
    component=WeatherFetcherTool(),
    name="get_weather",
    description="Получает текущую погоду для заданного города. Требуется передать название города на английском или русском языке."
)

