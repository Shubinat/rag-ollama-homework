"""Generate ten synthetic knowledge-base documents through Ollama."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from ollama_client import Ollama, OllamaError
from rag import DEFAULT_DATA, DEFAULT_MODEL, DEFAULT_URL, WORD

TOPICS = [
    ("KB01", "Гостевой пропуск", "Сотрудник оформляет гостевой пропуск за 24 часа до визита. Гость предъявляет удостоверение на стойке и носит временный бейдж."),
    ("KB02", "Бронирование переговорной", "Переговорную можно бронировать не дольше 90 минут. После 15 минут опоздания бронь автоматически отменяется."),
    ("KB03", "Бронирование рабочего места", "Рабочее место можно забронировать за 7 календарных дней. Бронь подтверждается QR-кодом у стола."),
    ("KB04", "Тихая зона", "В тихой зоне нельзя разговаривать по телефону. Для звонков предусмотрены звукоизолированные кабины без брони."),
    ("KB05", "Шкафчики и потерянные вещи", "Шкафчики освобождают в конце дня. Потерянные вещи хранят на стойке администратора 14 дней."),
    ("KB06", "Печать документов", "Чёрно-белый принтер находится на втором этаже. Для печати нужен код из личного кабинета; цветной печати нет."),
    ("KB07", "Оплата и возврат", "Полный возврат за дневной тариф возможен при отмене минимум за 12 часов до начала брони. Возврат на исходный способ оплаты."),
    ("KB08", "Парковка велосипедов", "Велопарковка находится у бокового входа. Нужно привезти собственный замок. Хранить велосипед внутри нельзя."),
    ("KB09", "Проектор и оборудование", "К переговорной можно запросить проектор через администратора. HDMI-кабель предоставляют, переходник USB-C нужно принести."),
    ("KB10", "Интернет и Wi-Fi", "Гостевая сеть называется Atlas-Guest. Пароль находится на стенде у стойки. Запасной роутер выдаёт администратор."),
]
SYSTEM = (
    "Ты пишешь абзац для справочного сайта вымышленного коворкинга «Атлас». "
    "Напиши цельный русский текст из коротких предложений, без списков и заголовка. "
    "Правила показаны только как фон: не пересказывай их и не добавляй новых правил. "
    "Расскажи своими словами, чем эта услуга удобна и почему объяснения помогают гостю. "
    "Не придумывай сроки, цены, исключения, этажи и другие подробности. Без чисел."
)


def serialize(value):
    return json.dumps(value, ensure_ascii=False)


def generate(client, output, force=False):
    output = Path(output)
    if output.exists() and not force:
        raise ValueError(f"{output} уже существует. Если точно нужно заменить, используй --force.")
    version = client.request("/api/version").get("version")
    listed = client.request("/api/tags").get("models", [])
    model_info = next((m for m in listed if m.get("name") == client.model), {})
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = output.with_name(".partial-" + output.stem + ".json")
    run_key = hashlib.sha256(serialize({
        "topics": TOPICS, "system": SYSTEM, "pipeline": 3, "model": client.model,
        "digest": model_info.get("digest"), "url": client.base_url, "version": version,
    }).encode()).hexdigest()
    accepted = []
    if checkpoint.exists() and not force and model_info.get("digest"):
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        if previous.get("run_key") == run_key:
            accepted = previous["accepted"]
    for number, (doc_id, title, facts) in enumerate(TOPICS, 1):
        if number <= len(accepted):
            continue
        angles = (
            "Как это помогает гостю спланировать рабочий день?",
            "Опиши простую бытовую ситуацию гостя своими словами, без условий обслуживания.",
            "Зачем вообще объяснять это новому посетителю?",
            "Как это помогает другим посетителям коворкинга?",
            "Как посетитель может заранее продумать свой визит?",
            "Какие бытовые неудобства помогает избежать эта информация?",
        )
        clean, prompts, seen = [], [], set()
        for attempt, angle in enumerate(angles):
            prompt = (f"Тема: {title}.\n{angle} Напиши примерно 35–45 слов: три коротких предложения. "
                      "Только обычные рассуждения, без регламентов и выдуманных деталей.")
            prompts.append(prompt)
            response = client.chat(
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                temperature=0.28 + attempt * .04, seed=103 + number * 8 + attempt,
                tokens=180, keep_alive="2m",
            )
            for part in re.findall(r"[^.!?]+[.!?]+(?=\s|$)", response):
                part = re.sub(r"^(?:Пояснение|Ответ|Объяснение|Пример):\s*", "", part.strip(), flags=re.I)
                if (len(WORD.findall(part)) < 5 or re.search(r"[0-9*#]", part) or re.search(
                    r"обязан|требуется|штраф|стоимост|должен|должна|нельзя|разрешается|запрещ|обязательно", part, re.I
                )):
                    continue
                key = " ".join(WORD.findall(part.lower()))
                if key not in seen and len(WORD.findall(facts + " " + " ".join(clean + [part]))) <= 134:
                    seen.add(key)
                    clean.append(part)
            commentary = " ".join(clean)
            text = f"Условия: {facts}\n\n{commentary}"
            size = len(WORD.findall(text))
            if 78 <= size <= 145 and len(WORD.findall(commentary)) >= 55:
                break
        else:
            raise ValueError(f"{doc_id}: модель не вернула пояснение подходящей длины ({size} слов).")
        accepted.append((
            {"id": doc_id, "title": title, "text": text},
            {"id": doc_id, "word_count": size, "prompts": prompts,
             "seed_facts": facts, "generated_word_count": len(WORD.findall(commentary))},
        ))
        pending = checkpoint.with_suffix(".tmp")
        pending.write_text(serialize({"run_key": run_key, "accepted": accepted}), encoding="utf-8")
        pending.replace(checkpoint)
        print(f"{doc_id} · {size} слов · {title}", flush=True)
    docs, meta = zip(*accepted)
    artifact = "".join(serialize(d) + "\n" for d in docs).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    temp.write_bytes(artifact)
    temp.replace(output)
    provenance = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "producer": "Ollama /api/chat",
        "method": "Each document pairs fixed seed facts with an Ollama-generated explanation.",
        "model": client.model,
        "model_digest": model_info.get("digest"),
        "ollama_version": version,
        "dataset_sha256": hashlib.sha256(artifact).hexdigest(),
        "system_prompt": SYSTEM, "documents": meta,
    }
    output.with_suffix(".meta.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    checkpoint.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", DEFAULT_URL))
    parser.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--pull", action="store_true", help="скачать модель в запущенный Ollama, если её ещё нет")
    args = parser.parse_args()
    try:
        if args.output.exists() and not args.force:
            raise ValueError(f"{args.output} уже существует. Для замены используй --force.")
        client = Ollama(args.ollama_url, args.model)
        if args.pull and not any(
            row.get("name") == args.model for row in client.request("/api/tags").get("models", [])
        ):
            print(f"Загружаю {args.model} в Ollama ({args.ollama_url})…", flush=True)
            result = Ollama(args.ollama_url, args.model, timeout=1200).request(
                "/api/pull", {"model": args.model, "stream": False}
            )
            if result.get("status") != "success":
                raise OllamaError(f"Модель не скачалась: {result}")
        generate(client, args.output, args.force)
    except (OSError, ValueError, OllamaError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
