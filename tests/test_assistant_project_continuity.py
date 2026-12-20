"""Real Assistant/SQLite/VoiceSession integration; no server or model required."""
import json
from pathlib import Path
import tempfile
import threading
import unittest

from jarvis.assistant import Assistant
from jarvis.private_session_journal import PrivateSessionJournal
from jarvis.projects import Projects
from jarvis.voice_session import VoiceSession


class NoModel:
    def ask(self, prompt):
        raise AssertionError("A local memory command must not reach the model")


class ProjectContinuityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "jarvis.db"
        self.assistant = Assistant(str(self.path), llm=NoModel())

    def tearDown(self):
        self.assistant.close()
        self.tmp.cleanup()

    def reopen(self):
        self.assistant.close()
        self.assistant = Assistant(str(self.path), llm=NoModel())

    def test_chat_mode_restores_selected_project_and_evidence(self):
        assistant = self.assistant
        assistant.respond("режим разговора")
        self.assertIn("Запомнил", assistant.respond("добавь проект JARVIS"))
        self.assertIn("записан", assistant.respond("проверить память"))
        self.assertIn("сохранена", assistant.respond(
            "контрольная точка: N2; Memory; running; проверить тесты; VPS offline; "
            "сохранён проект; local QA"))
        assistant.respond("отложи идею голос")
        assistant.respond("запиши решение только SQLite")
        assistant.respond("добавь проект LIZORIA")
        assistant.respond("проверить сайт")
        self.reopen()
        self.assistant.respond("режим разговора")
        summary = self.assistant.respond("на чём остановились?")
        for value in ("JARVIS", "N2", "Memory", "проверить тесты", "VPS offline", "local QA"):
            self.assertIn(value, summary)
        self.assertIn("голос", self.assistant.respond("список идей"))
        data = json.loads(self.assistant.respond("экспорт проекта JARVIS"))
        self.assertEqual(data["decisions"][0]["decision"], "только SQLite")
        self.assertIn("Подтверди", self.assistant.respond("выбери проект LIZORIA"))
        self.assertIn("Активный проект", self.assistant.respond("подтверждаю проект LIZORIA"))
        self.reopen()
        self.assertIn("проверить сайт", self.assistant.respond("продолжим проект"))

    def test_legacy_multi_project_requires_selection_and_stale_confirmation_fails(self):
        projects = self.assistant.dialogue.projects
        a = projects.add("A", "A step")
        b = projects.add("B", "B step")
        self.assertIn("Выбери проект", self.assistant.respond("продолжим проект"))
        self.assistant.respond("переключись на проект A")
        self.assistant.respond("отмена")
        self.assertIn("отменено", self.assistant.respond("подтверждаю проект A"))
        self.assertIsNone(projects.active_project())
        self.assistant.respond("выбери проект A")
        self.assistant.respond("подтверждаю проект A")
        projects.update(b, next_step="new B step")
        self.assertEqual(projects.active_project()["id"], a)
        projects.update(a, status="done")
        self.assertIsNone(projects.active_project())

    def test_pending_delete_cannot_survive_unrelated_commands_or_restart(self):
        projects = self.assistant.dialogue.projects
        pid = projects.add("JARVIS")
        for interruption in ("какие проекты", "на чём остановились", "стоп",
                             "режим беседы", "забудь наш разговор", "привет джарвис"):
            self.assistant.respond("удали проект JARVIS")
            self.assistant.respond(interruption)
            self.assertIn("Нет ожидающего", self.assistant.respond(
                "подтверждаю удаление проекта JARVIS"))
        self.assistant.respond("удали проект JARVIS")
        self.reopen()
        self.assertIn("Нет ожидающего", self.assistant.respond(
            "подтверждаю удаление проекта JARVIS"))
        self.assertEqual(self.assistant.dialogue.projects.list()[0]["id"], pid)

    def test_backup_restores_selection_and_private_data_remains_separate(self):
        projects = self.assistant.dialogue.projects
        pid = projects.add("A")
        projects.add("B")
        projects.select_project(pid)
        journal = PrivateSessionJournal(self.path)
        journal.append("owner", "user", "private fixture", consent=True)
        self.assertNotIn("private fixture", self.assistant.respond("экспорт проекта A"))
        snapshot = Path(self.tmp.name) / "backup.db"
        restored = Path(self.tmp.name) / "restored.db"
        projects.backup(snapshot)
        Projects.restore_backup(snapshot, restored)
        db = Projects(restored)
        try:
            self.assertEqual(db.active_project()["id"], pid)
            self.assertEqual(PrivateSessionJournal(restored).recent("owner")[0]["content"],
                             "private fixture")
        finally:
            db.close()
        self.assistant.respond("удали проект A")
        self.assertIn("удалён", self.assistant.respond("подтверждаю удаление проекта A"))
        self.assertIsNone(projects.active_project())
        self.assertEqual(journal.recent("owner")[0]["content"], "private fixture")

    def test_real_voice_coordinator_routes_checkpoint_and_stop(self):
        phrases = ["Привет, Джарвис", "режим разговора", "добавь проект JARVIS",
                   "проверить память", "контрольная точка: N2; test; running; next",
                   "на чём остановились", "стоп"]
        replies = []
        completed = threading.Semaphore(0)

        class Input:
            def listen(self, callback, stop_event, should_listen):
                for phrase in phrases:
                    if stop_event.is_set():
                        return
                    callback(phrase)
                    if not completed.acquire(timeout=3):
                        raise RuntimeError("Missing simulated answer")
                    while not stop_event.is_set() and not should_listen():
                        stop_event.wait(0.005)

        def on_event(kind, value):
            if kind == "answer":
                replies.append(value)
                completed.release()
            elif kind == "error":
                self.fail(value)

        session = VoiceSession(self.assistant, Input(), require_wake=True)
        session.run(on_event)
        self.assertEqual(len(replies), len(phrases))
        self.assertIn("сохранена", replies[4])
        self.assertIn("N2", replies[5])
        self.assertTrue(session.stop_event.is_set())
        self.reopen()
        self.assertIn("N2", self.assistant.respond("на чём остановились"))


if __name__ == "__main__":
    unittest.main()
