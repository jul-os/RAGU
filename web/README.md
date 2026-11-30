# Оптимум — веб-интерфейс

Streamlit-интерфейс MVP для вопросов по учебникам методов оптимизации. Он
отделён от RAGU API: Render может обслуживать страницу как отдельный web service,
а `RAGU_API_URL` укажет на API, когда оно будет реализовано и опубликовано.

## Локальный запуск макета

```bash
python -m pip install -r web/requirements.txt
streamlit run web/app.py
```

По умолчанию включён явно обозначенный демо-режим. Он показывает оболочку,
пример ответа и карточку источника, но не выдаёт демо-ответ за результат RAGU.

## Подключение API

Передайте приложению переменные окружения:

- `RAGU_API_URL` — базовый адрес backend без завершающего `/`, например
  `https://optimum-ragu-api.onrender.com`;
- `DEMO_MODE=false` — переключить интерфейс на запросы к backend.

Интерфейс отправляет `POST /api/v1/ask` с JSON `session_id` и `query`, ожидает
`answer` и необязательный массив `sources` с полями `book`, `page`, `snippet`.
Запрос ограничен 1000 символами и 15 секундами. Текущая история хранится в
сессии Streamlit; постоянное хранение в SQLite должно быть добавлено backend-ом.

## Render

`render.yaml` создаёт отдельный Streamlit web service в демо-режиме. В настройках
сервиса Render задайте `RAGU_API_URL` и `DEMO_MODE=false`, когда backend станет
доступен. Ключи LLM в web service не нужны: они должны находиться только на
backend.
