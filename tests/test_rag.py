from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock
from tempfile import TemporaryDirectory

from rag import BM25, Document, NO_ANSWER, answer_question, load_documents


class RagTests(TestCase):
    def setUp(self):
        self.docs = [
            Document("P", "Возврат оплаты", "Возврат возможен при отмене за 12 часов."),
            Document("W", "Wi-Fi", "Пароль можно взять у администратора."),
        ]
        self.index = BM25(self.docs)

    def test_ranking(self):
        self.assertEqual(self.index.retrieve("Когда возможен возврат оплаты?", 1)[0][0].id, "P")

    def test_context_is_sent_to_generator(self):
        client = Mock()
        client.chat.return_value = "Не менее чем за 12 часов [P]."
        answer, hits = answer_question("Как оформить возврат?", self.index, client, top_k=1)
        self.assertIn("12 часов", answer)
        self.assertEqual([doc.id for doc, _ in hits], ["P"])
        prompt = client.chat.call_args.args[0][1]["content"]
        self.assertIn("[P] Возврат оплаты", prompt)
        self.assertIn(self.docs[0].text, prompt)
        self.assertNotIn(self.docs[1].text, prompt)

    def test_no_query_matches_skips_model(self):
        client = Mock()
        self.assertEqual(answer_question("Гравитационные волны?", self.index, client), (NO_ANSWER, []))
        client.chat.assert_not_called()

    def test_jsonl_validation(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "dataset.jsonl"
            line = '{"id":"doc","title":"Тема","text":"Текст"}\n'
            p.write_text(line, encoding="utf-8")
            self.assertEqual(load_documents(p), [Document("doc", "Тема", "Текст")])
            p.write_text(line * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "повторный"):
                load_documents(p)
