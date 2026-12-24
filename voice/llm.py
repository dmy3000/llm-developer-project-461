"""Один запрос к OpenAI-совместимой модели для голосового ответа."""

from openai import AsyncOpenAI

from voice import config
from voice.normalize import display_text


async def answer(question: str, facts: dict[str, str]) -> tuple[str, int]:
    prompt = (
        f"Ты голосовой администратор клиники {facts['name']}. Сегодня {facts['today']}. "
        f"Режим работы: {facts['hours']}. "
        "Ответь по-русски одним или двумя короткими предложениями без списков и разметки. "
        "Используй только указанные сведения. Цен и расписания врачей у тебя нет. "
        "На вопрос о цене скажи, что стоимость нужно уточнить у администратора. "
        "Не называй суммы и не обещай запись. Никогда не ставь диагноз и не давай "
        "медицинских советов. Не оценивай, подходит ли пациенту конкретное лечение. "
        "На вопросы о здоровье, лечении и процедурах без цены ответь только в таком духе: "
        "«Этот вопрос лучше обсудить со стоматологом на приёме». "
        "Если спрашивают о записи, свободном времени врача или других сведениях "
        "о клинике, которых у тебя нет, ответь только: "
        "«Пожалуйста, уточните это у администратора клиники»."
    )
    async with AsyncOpenAI(
        base_url=config.LLM_BASE_URL,
        api_key=config.LLM_API_KEY,
        timeout=60,
        max_retries=0,
    ) as client:
        response = await client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": question},
            ],
            temperature=0,
            seed=42,
            reasoning_effort="none",
            max_tokens=512,
        )

    if not response.choices or response.choices[0].finish_reason != "stop":
        raise ValueError("Модель не завершила ответ")
    content = response.choices[0].message.content
    if not isinstance(content, str) or not (text := display_text(content)):
        raise ValueError("Модель не вернула текст ответа")
    tokens = response.usage.completion_tokens if response.usage else None
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("Модель не вернула корректное число токенов ответа")
    return text, tokens
