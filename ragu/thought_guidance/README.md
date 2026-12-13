Интеграция Thought-guidance RAG из статьи "TG-RAG: A Retrieval-Augmented Framework for Reasoning Guidance in Specialized Domains".
Основная идея реализации: обычные вопросы обрарабатываются стандартным pipeline RAGU. Сложные вопросы обрабатываются thought-guidance модулем. Для retrieve используются уже существуюие retrieval RAGU
#TODO define "сложные вопросы", все необходимые термины

Стадии разработки:
- создан ветка

## Первый рабочий механизм

`ragu.thought_guidance` исполняет guidebook-процедуру в формате словарного
дерева, близком к исходному коду TG-RAG. Каждый узел `cot_guide` выполняется
отдельным вызовом `LLM.chat_completion`; завершение этого вызова является
границей между шагами. Поэтому для следующего шага можно выполнить новый
retrieval через callback `retrieve_context`.

Поддерживаются два типа переходов:

- `sequential` — выполнить дочерние узлы по порядку;
- `choices` — попросить LLM выбрать один из явно заданных дочерних узлов.

Пример ветвления:

```python
procedure = {
    "child_type": "sequential",
    "child": [
        {"cot_guide": {"words": "Проверь A.", "max_words": 256}},
        {
            "child_type": "choices",
            "child": [
                {
                    "choice_words": "A подтверждено",
                    "cot_guide": {"words": "Проверь B."},
                },
                {
                    "choice_words": "A не подтверждено",
                    "cot_guide": {"words": "Сформулируй вывод."},
                },
            ],
        },
    ],
}

results = await run_with_cot_tree(
    llm=llm,
    question=question,
    cot_tree=procedure,
    retrieve_context=retrieve_context,
)
```

`retrieve_context` получает строку запроса для текущей инструкции и должен
вернуть текст, найденный существующим поисковым движком RAGU. Если callback не
передан, процедура выполняется без retrieval-контекста. Если выбор ветви не
удался, по умолчанию вызывается ошибка; экспериментальный fallback с open
guidance включается только через `allow_open_guidance=True`.
