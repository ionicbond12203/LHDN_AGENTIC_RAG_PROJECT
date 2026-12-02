"""Conversation history checks through the Streamlit entry point."""

import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

import history
from config import ROOT
from history import read_history, save_turns


ANSWER = {
    "answer": "See the retrieved passage.",
    "sources": [{
        "title": "Public Ruling 5/2022",
        "url": "https://www.hasil.gov.my/example.pdf#page=22",
        "text": "Example source excerpt.",
    }],
    "calls": [{"tool": "search_tax_documents", "passages": 1, "id": "test-call"}],
    "model": "test-model",
}


class HistoryTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.database = Path(directory) / "data" / "chat_history.sqlite3"
        self.enterContext(patch("history.HISTORY_DB", self.database))
        self.enterContext(patch("lm_studio.catalog", return_value=[]))
        self.answer = self.enterContext(patch("agent.cloud_answer", return_value=ANSWER))

    def new_app(self):
        return AppTest.from_file(str(ROOT / "app.py"))

    def ask(self, app, question):
        app.chat_input[0].set_value(question).run()
        self.assertFalse(app.exception)

    def test_model_buttons_switch_backends_in_the_same_chat(self):
        app = self.new_app().run()
        with patch("rag.local_answer", return_value={**ANSWER, "model": "local-qwen"}) as local:
            app.main.button(key="model-True").click().run()
            self.ask(app, "First question")
            local.assert_called_once()
            self.answer.assert_not_called()
            chat_id = app.session_state.conversation_id
            app.main.button(key="model-False").click().run()
            self.ask(app, "Second question")
            self.answer.assert_called_once()
            self.assertEqual([turn["model"] for turn in read_history(chat_id)[1]], ["local-qwen", "test-model"])

    def test_disconnected_gemini_answers_same_question_from_local_labour_index(self):
        self.answer.side_effect = httpx.ConnectError("offline")
        local_result = {**ANSWER, "model": "local-qwen", "calls": []}
        with patch("rag.local_answer", return_value=local_result) as fallback:
            app = self.new_app().run()
            app.sidebar.radio(key="corpus-new").set_value("labour").run()
            question = "What are the working hours in Penang?"
            self.ask(app, question)
        fallback.assert_called_once()
        self.assertEqual(fallback.call_args.args, (question, False))
        self.assertEqual(fallback.call_args.kwargs["corpus"], "labour")
        saved = read_history(app.session_state.conversation_id)[1]
        self.assertEqual(len(saved), 1)
        self.assertEqual(saved[0]["model"], "local-qwen")

    def test_new_chat_keeps_old_transcript_and_reopens_with_its_context(self):
        first = "How does PR 5/2022 define aggregate income?"
        second = "Where does PR 3/2023 discuss the departure levy?"
        app = self.new_app().run()
        self.ask(app, first)
        first_id = app.session_state.conversation_id
        _, first_turns = read_history(first_id)
        self.assertEqual(first_turns, [{**ANSWER, "question": first, "strategy": "Baseline RAG"}])

        app.sidebar.button(key="new_chat").click().run()
        self.assertFalse(app.chat_message)
        self.assertEqual(read_history(None)[0], [(first_id, first)])
        self.ask(app, second)
        second_id = app.session_state.conversation_id
        self.assertNotEqual(first_id, second_id)
        self.assertEqual(self.answer.call_args.kwargs["history"], [])
        self.assertEqual(read_history(None)[0], [(second_id, second), (first_id, first)])

        reopened = self.new_app().run()
        reopened.sidebar.button(key=f"chat-{first_id}").click().run()
        self.assertFalse(reopened.exception)
        self.assertIn(first, [element.value for element in reopened.text])
        self.assertNotIn(second, [element.value for element in reopened.text])
        self.assertIn("Retrieved sources (1)", [expander.label for expander in reopened.expander])
        self.assertIn("Executed tools", [expander.label for expander in reopened.expander])
        follow_up = "Which page supports that?"
        self.ask(reopened, follow_up)
        self.assertEqual(self.answer.call_args.kwargs["history"], first_turns)
        self.assertEqual([turn["question"] for turn in read_history(first_id)[1]], [first, follow_up])
        self.assertEqual(read_history(None)[0], [(first_id, first), (second_id, second)])

    def test_delete_selected_chat(self):
        app = self.new_app().run()
        self.ask(app, "Keep me")
        keep = app.session_state.conversation_id
        app.sidebar.button(key="new_chat").click().run()
        self.ask(app, "Delete me")
        removed = app.session_state.conversation_id
        old_turns = read_history(removed)[1]
        app.sidebar.button(key=f"chat-{keep}").click().run()
        app.sidebar.button(key=f"request-delete-{removed}").click().run()
        app.button(key=f"delete-{removed}").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.conversation_id, keep)
        self.assertEqual(read_history(removed), ([(keep, "Keep me")], []))
        with self.assertRaises(sqlite3.IntegrityError):
            save_turns(removed, old_turns, create=False)
        reopened = self.new_app().run()
        reopened.sidebar.button(key=f"chat-{keep}").click().run()
        self.assertIn("Keep me", [element.value for element in reopened.text])

    def test_labour_chat_keeps_its_corpus_and_sources_when_reopened(self):
        self.answer.return_value = {**ANSWER, "sources": [{
            "title": "Employment Act 1955",
            "law_id": "ACT_265",
            "citation": "Act 265",
            "jurisdiction": "Peninsular Malaysia and Labuan",
            "version_as_of": "2023-08-01",
            "effective_from": "",
            "page": 52,
            "url": "https://lom.agc.gov.my/act.pdf#page=52",
            "text": "Example working-hours provision.",
        }]}
        app = self.new_app().run()
        app.sidebar.radio(key="corpus-new").set_value("labour").run()
        self.ask(app, "What is the ordinary workweek in Penang?")
        chat_id = app.session_state.conversation_id
        self.assertEqual(self.answer.call_args.kwargs["corpus"], "labour")
        self.assertEqual(read_history(chat_id)[1][0]["corpus"], "labour")

        reopened = self.new_app().run()
        self.assertEqual(reopened.sidebar.radio(key="corpus-new").value, "tax")
        reopened.sidebar.button(key=f"chat-{chat_id}").click().run()
        self.assertEqual(reopened.sidebar.radio(key=f"corpus-{chat_id}").value, "labour")
        self.assertTrue(reopened.sidebar.radio(key=f"corpus-{chat_id}").proto.disabled)
        self.assertIn("Act 265 · PDF page 52 · Peninsular Malaysia and Labuan · as at 2023-08-01",
                      [item.value for item in reopened.caption])
        self.ask(reopened, "Which section supports that?")
        self.assertEqual(self.answer.call_args.kwargs["corpus"], "labour")

    def test_rerun_upgrades_cached_history_and_preserves_open_chat(self):
        app = self.new_app().run()
        self.ask(app, "Original question")
        chat_id = app.session_state.conversation_id
        self.addCleanup(setattr, history, "delete_conversation", history.delete_conversation)
        del history.delete_conversation
        with patch("config.ROOT", self.database.parent.parent):
            app.run()
        self.assertFalse(app.exception)
        self.ask(app, "Follow-up")
        self.assertEqual([turn["question"] for turn in read_history(chat_id)[1]],
                         ["Original question", "Follow-up"])
        app.sidebar.button(key=f"request-delete-{chat_id}").click().run()
        app.button(key=f"delete-{chat_id}").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(read_history(chat_id), ([], []))

    def test_imports_a_transcript_still_in_a_pre_update_session_once(self):
        old_turn = {**ANSWER, "question": "之前的问题", "strategy": "Baseline RAG"}
        app = self.new_app()
        app.session_state["turns"] = [old_turn]
        app.run().run()
        self.assertFalse(app.exception)
        conversation_id = app.session_state.conversation_id
        self.assertEqual(read_history(conversation_id), ([(conversation_id, "之前的问题")], [old_turn]))
