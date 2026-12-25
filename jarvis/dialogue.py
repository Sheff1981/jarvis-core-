"""A conservative conversational layer with short-lived project context."""
import re
from jarvis.projects import Projects
from jarvis.session import Session, Mode
from jarvis.local_model import LocalModelError
from jarvis.conversation_memory import ConversationMemory


class Dialogue:
    def __init__(self, db_path="jarvis.db", model=None):
        self.projects = Projects(db_path)
        self.pending_project_id = None
        self.awaiting_project_name = False
        self.pending_delete_project_id = None
        self.pending_selection_id = None
        self.session = Session()
        self.model = model
        self.conversation = ConversationMemory(db_path)

    def cancel_pending(self):
        self.pending_project_id = None
        self.awaiting_project_name = False
        self.pending_delete_project_id = None
        self.pending_selection_id = None

    @property
    def has_pending(self):
        return bool(self.pending_project_id or self.awaiting_project_name
                    or self.pending_delete_project_id or self.pending_selection_id)

    def _active(self):
        return self.projects.active_project()

    def _selection_help(self):
        if not self.projects.list():
            return "Сначала создай проект."
        return "Выбери проект: переключись на проект <название>."

    def respond_local(self, utterance):
        if not isinstance(utterance, str):
            raise TypeError("Utterance must be text")
        text = utterance.strip()
        normalized = text.casefold().rstrip("?.! ")
        if text:
            self.session.append('user', text)
        if self.pending_delete_project_id is not None and not re.fullmatch(
                r"подтверждаю удаление проекта\s+.+", text, flags=re.I):
            self.cancel_pending()
            if normalized not in ("отмена", "не запоминай", "джарвис отмена",
                                  "стоп", "джарвис стоп", "джарвис, стоп", "выход",
                                  "очисти историю разговора", "забудь наш разговор",
                                  "режим беседы", "разговорный режим", "давай просто поговорим",
                                  "рабочий режим", "режим работы", "работай"):
                return "Подтверждение не получено. Удаление отменено; при необходимости начни команду заново."
        if self.pending_selection_id is not None and not re.fullmatch(
                r"подтверждаю проект\s+.+", text, flags=re.I):
            self.cancel_pending()
        if normalized in ('режим беседы', 'разговорный режим', 'давай просто поговорим'):
            self.cancel_pending()
            self.session.switch(Mode.CONVERSATION)
            return 'Перешёл в разговорный режим. Действия с компьютером отключены.'
        if normalized in ('рабочий режим', 'режим работы', 'работай'):
            self.cancel_pending()
            self.session.switch(Mode.WORK)
            return 'Рабочий режим включён. Каждое действие потребует отдельного разрешения.'
        if not text:
            return "Я слушаю."
        if normalized in ("стоп", "джарвис стоп", "джарвис, стоп", "выход"):
            self.cancel_pending()
            self.session.clear()
            return "Останавливаюсь."
        if normalized in ("очисти историю разговора", "забудь наш разговор"):
            self.cancel_pending()
            self.conversation.clear()
            self.session.clear()
            return "История разговора удалена из локальной памяти."
        if normalized in ("отмена", "не запоминай", "джарвис отмена"):
            self.cancel_pending()
            return "Хорошо, ожидающее уточнение отменено."
        if re.fullmatch(
                r"(?:(?:джарвис|слушай джарвис)[,\s]+)?"
                r"(?:какие (?:у нас |мои )?проекты(?: у нас)?|покажи (?:мои |наши )?проекты|"
                r"перечисли (?:мои |наши )?проекты|список (?:(?:моих|наших) )?проектов|"
                r"что (?:у нас )?не закончено)", normalized):
            self.cancel_pending()
            projects = self.projects.list()
            if not projects:
                return "Незавершённых проектов в моей локальной памяти пока нет."
            return "Незавершённые проекты:\n" + "\n".join(
                f"{i}. {p['name']}. Следующий шаг: {p['next_step'] or 'не определён'}."
                for i, p in enumerate(projects, 1)
            )
        selection = re.fullmatch(r"(?:джарвис[, ]+)?(?:переключись на проект|выбери проект)\s+(.+)", text, flags=re.I)
        if selection:
            self.cancel_pending()
            matches = [p for p in self.projects.list()
                       if p["name"].casefold() == selection.group(1).strip().casefold()]
            if len(matches) != 1:
                return "Не найден ровно один незавершённый проект с таким названием."
            self.pending_selection_id = matches[0]["id"]
            return f"Подтверди переключение: подтверждаю проект {matches[0]['name']}."
        confirmation = re.fullmatch(r"подтверждаю проект\s+(.+)", text, flags=re.I)
        if confirmation:
            expected_id = self.pending_selection_id
            self.cancel_pending()
            expected = next((p for p in self.projects.list() if p["id"] == expected_id), None)
            if expected is None or expected["name"].casefold() != confirmation.group(1).strip().casefold():
                return "Нет подходящего подтверждения. Переключение отменено."
            self.projects.select_project(expected_id)
            return f"Активный проект: {expected['name']}."
        if normalized in ("продолжим проект", "на чём остановились", "на чем остановились"):
            self.cancel_pending()
            if not self.projects.list():
                return "Нет сохранённых незавершённых проектов."
            project = self._active()
            if project is None:
                return self._selection_help()
            checkpoint = self.projects.latest_checkpoint(project["id"])
            if checkpoint is None:
                return (f"Проект: {project['name']}. Следующий шаг: "
                        f"{project['next_step'] or 'не определён'}.")
            return (f"Проект: {project['name']}. Этап: {checkpoint['stage']}. "
                    f"Задача: {checkpoint['task']}. Статус: {checkpoint['status']}. "
                    f"Последнее действие: {checkpoint['last_action'] or 'не указано'}. "
                    f"Подтверждение: {checkpoint['evidence'] or 'нет'}. "
                    f"Блокеры: {checkpoint['blockers'] or 'нет'}. "
                    f"Следующий шаг: {checkpoint['next_step'] or 'не определён'}.")
        export_match = re.fullmatch(
            r"(?:джарвис[, ]+)?экспорт проекта\s+(.+)", text, flags=re.I)
        if export_match:
            self.cancel_pending()
            name = export_match.group(1).strip().casefold()
            matches = [p for p in self.projects.list(include_done=True)
                       if p["name"].casefold() == name]
            if len(matches) != 1:
                return "Не найден ровно один проект с таким названием."
            return self.projects.export_project(matches[0]["id"])
        delete_match = re.fullmatch(
            r"(?:джарвис[, ]+)?удали проект\s+(.+)", text, flags=re.I)
        if delete_match:
            self.cancel_pending()
            name = delete_match.group(1).strip().casefold()
            matches = [p for p in self.projects.list(include_done=True)
                       if p["name"].casefold() == name]
            if len(matches) != 1:
                return "Не найден ровно один проект с таким названием."
            self.pending_delete_project_id = matches[0]["id"]
            return (f"Удаление проекта «{matches[0]['name']}» затронет его контрольные точки, "
                    "решения и идеи. История разговоров останется. Для подтверждения скажи: "
                    f"подтверждаю удаление проекта {matches[0]['name']}.")
        confirm_delete = re.fullmatch(
            r"подтверждаю удаление проекта\s+(.+)", text, flags=re.I)
        if confirm_delete:
            if self.pending_delete_project_id is None:
                return "Нет ожидающего удаления проекта."
            expected_id = self.pending_delete_project_id
            expected = next((p for p in self.projects.list(include_done=True)
                             if p["id"] == expected_id), None)
            self.pending_delete_project_id = None
            if expected is None or expected["name"].casefold() != confirm_delete.group(1).strip().casefold():
                return "Подтверждение не совпало. Удаление отменено."
            self.projects.delete_project(expected_id, confirm=True)
            return f"Проект «{expected['name']}» удалён. История разговоров сохранена."
        if self.pending_delete_project_id is not None:
            self.pending_delete_project_id = None
            return "Подтверждение не получено. Удаление отменено; при необходимости начни команду заново."
        checkpoint_match = re.fullmatch(
            r"(?:джарвис[, ]+)?контрольная точка\s*:\s*(.+)",
            text, flags=re.I)
        if checkpoint_match:
            self.cancel_pending()
            project = self._active()
            if project is None:
                return self._selection_help()
            parts = [part.strip() for part in checkpoint_match.group(1).split(";")]
            if len(parts) not in (4, 5, 6, 7) or any(not part for part in parts[:4]):
                return ("Формат: контрольная точка: этап; задача; статус "
                        "(planned/running/blocked/done); следующий шаг; блокеры; последнее действие; доказательство (последние три поля необязательны).")
            stage, task, status, next_step = parts[:4]
            blockers, last_action, evidence = (parts[4:] + ["", "", ""])[:3]
            if status.casefold() not in ("planned", "running", "blocked", "done"):
                return "Неизвестный статус. Используй planned, running, blocked или done."
            try:
                self.projects.checkpoint(project["id"], stage=stage, task=task,
                    status=status.casefold(), last_action=last_action, evidence=evidence,
                    next_step=next_step, blockers=blockers)
            except ValueError:
                return "Некорректная контрольная точка: поля до 4096 символов."
            return f"Контрольная точка сохранена для проекта {project['name']}."
        idea_match = re.fullmatch(
            r"(?:джарвис[, ]+)?(?:идея на потом|отложи идею)\s+(.+)",
            text, flags=re.I)
        decision_match = re.fullmatch(
            r"(?:джарвис[, ]+)?(?:запиши решение|мы решили)\s+(.+)",
            text, flags=re.I)
        if idea_match or decision_match:
            self.cancel_pending()
            project = self._active()
            if project is None:
                return self._selection_help()
            try:
                if idea_match:
                    self.projects.queue_idea(project["id"], idea_match.group(1))
                    return (f"Идея сохранена для проекта {project['name']}. "
                            "Текущую задачу не меняю.")
                self.projects.record_decision(project["id"], decision_match.group(1))
                return f"Решение сохранено для проекта {project['name']}."
            except ValueError:
                return "Запись должна содержать от 1 до 4096 символов."
        if normalized in ("отложенные идеи", "список идей"):
            self.cancel_pending()
            project = self._active()
            if project is None:
                return self._selection_help()
            ideas = self.projects.ideas(project["id"])
            queued = [item["idea"] for item in ideas if item["status"] == "queued"]
            return ("Отложенные идеи: " + "; ".join(queued)
                    if queued else "Отложенных идей нет.")
        if re.fullmatch(r"(?:джарвис[, ]+)?(?:запомни проект|добавь проект)", text, flags=re.I):
            self.pending_project_id = None
            self.awaiting_project_name = True
            return "Назови проект."
        match = re.fullmatch(
            r"(?:джарвис[, ]+)?(?:запомни проект|добавь проект)\s+(.+)",
            text, flags=re.I
        )
        if match:
            name = match.group(1).strip()
            if not name:
                return "Назови проект."
            self.awaiting_project_name = False
            self._active()
            self.pending_project_id = self.projects.add(name)
            self._active()
            return f"Запомнил проект: {name}. Какой следующий шаг?"
        if self.awaiting_project_name:
            self.awaiting_project_name = False
            self._active()
            self.pending_project_id = self.projects.add(text)
            self._active()
            return f"Запомнил проект: {text}. Какой следующий шаг?"
        if self.pending_project_id is not None:
            project_id = self.pending_project_id
            self.pending_project_id = None
            self.projects.update(project_id, next_step=text)
            return f"Следующий шаг записан: {text}."
        if normalized in ("привет", "джарвис привет", "джарвис, привет"):
            return "Привет. Готов продолжать работу."
        return None

    def respond(self, utterance):
        answer = self.respond_local(utterance)
        if answer is not None:
            return answer
        text = utterance.strip()
        if self.model is not None:
            messages = [{"role": "system", "content": (
                "Ты JARVIS, локальный помощник. Отвечай по-русски. "
                "Сейчас пользователь общается через текстовый chat.py; "
                "голосовой модуль voice_chat.py существует отдельно и не запущен. "
                "Не утверждай, что у тебя есть доступ к интернету, микрофону, "
                "файлам или компьютерным действиям через этот канал. "
                "Не заявляй о выполнении действий без проверки. "
                "Если пользователь хочет голос, объясни, что для него есть "
                "отдельный модуль JARVIS, который требуется настроить и проверить.")}]
            messages.extend(self.conversation.recent(18))
            messages.append({"role": "user", "content": text})
            try:
                answer = self.model.reply(messages)
            except LocalModelError:
                return "Локальная модель недоступна. Команды памяти продолжают работать."
            self.session.append("assistant", answer)
            self.conversation.append("user", text)
            self.conversation.append("assistant", answer)
            return answer
        return "Пока не умею выполнять эту просьбу. Могу запомнить проект или перечислить незавершённые."

    def close(self):
        self.conversation.close()
        self.projects.close()
