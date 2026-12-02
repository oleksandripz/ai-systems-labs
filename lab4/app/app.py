import json
import re
import time
import streamlit as st
from openai import OpenAI

st.set_page_config(
    page_title="Лабораторна №4 - Сушко Олександр (ІПЗ-23-1)",
    layout="wide",
)

OLLAMA_URL = "http://localhost:11434/v1"
client = OpenAI(base_url=OLLAMA_URL, api_key="ollama")

BASE_RULES = (
    "Ти помічник для навчання та програмування. "
    "Не використовуй емодзі та смайли у відповідях. "
    "Якщо запит стосується програмування, алгоритмів, баз даних, навчання або перекладу, "
    "одразу виконуй завдання без вступних фраз. "
    "Якщо запит зовсім не стосується навчання чи ІТ (наприклад, кулінарія, погода, спорт, фільми), "
    "відмов однією короткою фразою про те, що ти відповідаєш тільки на навчальні запити."
)

MODES = {
    "Рев'ю коду": {
        "info": "Перевірка коду на помилки, складність та поради щодо покращення.",
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 800,
        "prompt": (
            f"{BASE_RULES}\n"
            "Зроби рев'ю коду українською мовою без емодзі та декоративних заголовків. "
            "Коротко опиши знайдені помилки, вкажи складність алгоритму та наведи виправлений код."
        ),
        "hint": "Вставте код сюди...",
    },
    "Генератор тестів (JSON)": {
        "info": "Генерація 3 тестових питань по темі у форматі JSON.",
        "temperature": 0.3,
        "top_p": 0.9,
        "max_tokens": 900,
        "prompt": (
            f"{BASE_RULES}\n"
            "Склади 3 тестові питання українською мовою за темою запиту. "
            "Відповідь дай ТІЛЬКИ у вигляді чистого валідного JSON без ```json та зайвого тексту навколо. "
            "Формат:\n"
            '{"topic": "тема", "questions": [{"question": "питання", '
            '"options": ["варіант 1", "варіант 2", "варіант 3", "варіант 4"], '
            '"correct_index": 0, "explanation": "чому так"}]}'
        ),
        "hint": "Напишіть тему або вставте текст конспекту...",
    },
    "Стислий конспект": {
        "info": "Виділення головного змісту та основних термінів з тексту.",
        "temperature": 0.3,
        "top_p": 0.85,
        "max_tokens": 600,
        "prompt": (
            f"{BASE_RULES}\n"
            "Зроби короткий конспект тексту українською мовою без емодзі: випиши головну думку, "
            "основні тези та ключові терміни."
        ),
        "hint": "Вставте текст статті або лекції...",
    },
    "Технічний переклад (EN/UK)": {
        "info": "Переклад технічних текстів між англійською та українською мовами.",
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 800,
        "prompt": (
            "Ти технічний перекладач. Переклади текст мовою, вказаною у запиті, без емодзі. "
            "Зберігай технічні терміни та команди в коді без змін. Виведи тільки готовий переклад."
        ),
        "hint": "Вставте текст для перекладу...",
    },
}


def check_json(text):
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if clean.startswith("```"):
        clean = re.sub(r"^```(?:json)?\s*", "", clean)
        clean = re.sub(r"\s*```$", "", clean)

    try:
        obj = json.loads(clean)
    except Exception as err:
        return False, f"Невалідний JSON: {err}", None

    if not isinstance(obj, dict) or "questions" not in obj or not isinstance(obj["questions"], list):
        return False, "У JSON немає списку questions", obj

    fields = {"question", "options", "correct_index", "explanation"}
    for i, q in enumerate(obj["questions"], 1):
        if not isinstance(q, dict) or not fields.issubset(q.keys()):
            return False, f"У питанні №{i} не вистачає потрібних полів", obj
        if not isinstance(q["options"], list) or len(q["options"]) < 2:
            return False, f"У питанні №{i} некоректний список options", obj

    return True, f"JSON валідний (перевірено питань: {len(obj['questions'])})", obj


with st.sidebar:
    st.markdown("**Студент:** Сушко Олександр")
    st.markdown("**Група:** ІПЗ-23-1")
    st.divider()

    model = st.selectbox("Модель", ["qwen3:1.7b", "qwen3:4b"], index=0)
    mode = st.radio("Режим роботи", list(MODES.keys()))
    params = MODES[mode]

    st.divider()
    st.write("Параметри генерації:")
    st.text(f"temperature = {params['temperature']}")
    st.text(f"top_p       = {params['top_p']}")
    st.text(f"max_tokens  = {params['max_tokens']}")
    st.caption(params["info"])

st.title("Локальний AI-помічник")
st.caption(f"Сушко Олександр, ІПЗ-23-1 | Режим: {mode} | Модель: {model}")

query = st.text_area("Запит", height=170, placeholder=params["hint"])

if st.button("Запустити", type="primary"):
    if not query.strip():
        st.warning("Спочатку введіть текст запиту.")
    else:
        box = st.empty()
        result = ""
        ttft = None
        tokens_count = 0
        t0 = time.perf_counter()

        user_text = query
        if mode == "Технічний переклад (EN/UK)":
            if re.search(r"[а-яА-ЯіІїЇєЄґҐ]", query):
                user_text = f"Переклади цей технічний текст англійською мовою:\n\n{query}"
            else:
                user_text = f"Переклади цей технічний текст українською мовою:\n\n{query}"

        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": params["prompt"]},
                    {"role": "user", "content": user_text},
                ],
                temperature=params["temperature"],
                top_p=params["top_p"],
                max_tokens=params["max_tokens"],
                reasoning_effort="none",
                stream=True,
                stream_options={"include_usage": True},
            )

            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    part = chunk.choices[0].delta.content
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    result += part
                    visible_text = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL)
                    box.markdown(visible_text + "▌")

                if getattr(chunk, "usage", None) and chunk.usage.completion_tokens:
                    tokens_count = chunk.usage.completion_tokens

            total_sec = time.perf_counter() - t0
            if ttft is None:
                ttft = total_sec

            final_answer = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL).strip()
            box.markdown(final_answer)

            if tokens_count == 0:
                tokens_count = max(1, len(final_answer.split()))

            gen_sec = max(0.001, total_sec - ttft)
            speed = tokens_count / gen_sec

            st.divider()
            c1, c2, c3 = st.columns(3)
            c1.metric("TTFT", f"{ttft:.2f} с")
            c2.metric("Швидкість", f"{speed:.1f} tok/s")
            c3.metric("Час відповіді", f"{total_sec:.2f} с")

            if mode == "Генератор тестів (JSON)":
                st.write("**Перевірка JSON:**")
                ok, status_msg, parsed = check_json(final_answer)
                if ok:
                    st.success(status_msg)
                    st.json(parsed)
                else:
                    st.error(status_msg)

        except Exception as e:
            st.error(f"Не вдалося підключитися до Ollama ({OLLAMA_URL}): {e}")