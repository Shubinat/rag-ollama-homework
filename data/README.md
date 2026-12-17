# База знаний

Датасет не заполняется вручную. После запуска Ollama в Docker команда из
корня проекта создаёт JSONL и файл с происхождением данных:

\`python3 generate_dataset.py --pull\`

Файлы имеют имена knowledge_base.jsonl и knowledge_base.meta.json.
