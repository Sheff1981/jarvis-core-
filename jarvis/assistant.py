"""Route local project commands, explicit facts and archive searches before LLM."""
import re
import sqlite3

from jarvis.action_audit import ActionAudit
from jarvis.action_dialogue import ActionDialogue
from jarvis.windows_actions import WindowsActions
from jarvis.conversation_store import ConversationStore
from jarvis.conversation_core import JarvisConversation
from jarvis.code_scaffold import CodeDraftDialogue
from jarvis.dialogue import Dialogue
from jarvis.facts import FactStore
from jarvis.knowledge_search import KnowledgeAccess
from jarvis.local_llm import LocalLLM
from jarvis.modes import ModeController


FACT_SAVE = re.compile(r"^для проекта (.+?) запомни(?:,? что)? (.+)$", re.IGNORECASE)
FACT_LIST = re.compile(
    r"^(?:что ты помнишь|что помнишь) (?:о|про) проект(?:е)? (.+?)[?.!]*$",
    re.IGNORECASE,
)
FACT_DELETE = re.compile(r"^забудь факт (\d+)$", re.IGNORECASE)
MEMORY_SEARCH = re.compile(
    r"^(?:джарвис[,! ]+)?(?:найди(?: в (?:наших )?разговорах)?|"
    r"поищи(?: в (?:наших )?разговорах)?|"
    r"что мы обсуждали про)\s+(.+?)[?.!]*$", re.IGNORECASE
)


IDENTITY_QUESTION = re.compile(
    r"^(?:(?:ответь (?:мне )?на вопрос|скажи(?: мне)?)[, ]+)?"
    r"(?:кто ты(?: такой)?(?: и зачем)?|"
    r"кто ты и для чего (?:ты )?создан|"
    r"зачем (?:ты )?нужен|"
    r"для чего (?:я )?тебя (?:создал|создаю|конструирую)|"
    r"для чего (?:ты )?создан|"
    r"(?:(?:все|всё) )?для чего я тебе конструирует)"
    r"[?.! ]*$", re.IGNORECASE
)

IDENTITY_ANSWER = (
    "Я Джарвис, твой локальный ИИ-помощник. "
    "Ты создаёшь меня для голосовой работы с компьютером, "
    "памяти проектов и дальнейшего развития самостоятельных функций. "
    "Пока я выполняю только проверенные и разрешённые действия; "
    "полноценное самостоятельное обучение ещё разрабатывается."
)


MODEL_QUESTION = re.compile(
    r"^(?=.*(?:модель|нейросеть|квин|qwen))"
    r"(?=.*(?:какая|какой|работает|запущен|используешь|имею в виду|сейчас))"
    r".+$", re.IGNORECASE
)



class Assistant:
    def __init__(self, db_path="jarvis.db", model="qwen2.5:3b", llm=None, use_conversation_core=False, *, learning_db=None):
        self.modes = ModeController()
        self.dialogue = Dialogue(db_path)
        self.action_audit = ActionAudit(db_path)
        self.action_dialogue = ActionDialogue(WindowsActions(audit_store=self.action_audit))
        self.llm = llm if llm is not None else LocalLLM(model=model)
        self.conversations = ConversationStore(db_path)
        self.conversation_core = (JarvisConversation(backend=self.llm, model=model)
                                  if use_conversation_core else None)
        self.facts = FactStore(db_path)
        self.knowledge = KnowledgeAccess(db_path, learning_db=learning_db)
        self.code_dialogue = CodeDraftDialogue(db_path)
        turns = getattr(self.llm, "max_turns", None)
        if type(turns) is int and turns > 0 and hasattr(self.llm, "history"):
            self.llm.history = self.conversations.recent(turns)

    def cancel_pending(self):
        self.action_dialogue.close()
        self.code_dialogue.close()
        self.dialogue.cancel_pending()

    def respond(self, phrase):
        if not isinstance(phrase, str):
            raise TypeError("phrase must be text")
        phrase = phrase.strip()
        if not phrase:
            return "Я слушаю."
        if phrase.casefold().strip(" .,!?") == "привет джарвис":
            self.cancel_pending()
            return "Привет, Саня. Я заговорил!"
        if phrase.casefold() in ("очисти историю разговора", "забудь наш разговор"):
            self.clear_conversation()
            return "История разговора удалена из локальной памяти."
        if phrase.casefold().rstrip("?.! ") in ("стоп", "джарвис стоп", "джарвис, стоп", "выход",
                                               "отмена", "не запоминай", "джарвис отмена"):
            self.cancel_pending()
            return "Ожидающее действие отменено."
        mode_reply = self.modes.switch(phrase)
        if mode_reply is not None:
            self.cancel_pending()
            if hasattr(self.llm, 'mode'):
                self.llm.mode = self.modes.mode
            return mode_reply
        # A pending computer or code approval consumes the next turn. No
        # unrelated memory command can accidentally leave the approval live.
        if self.modes.mode == "work":
            if self.action_dialogue.pending is not None:
                return self.action_dialogue.respond(phrase)
            if self.code_dialogue.pending:
                return self.code_dialogue.respond(phrase)
        if self.dialogue.has_pending:
            return self.dialogue.respond_local(phrase) or "Ожидающее уточнение отменено."
        local_reply = self.dialogue.respond_local(phrase)
        if local_reply is not None:
            return local_reply
        if IDENTITY_QUESTION.fullmatch(phrase):
            return IDENTITY_ANSWER
        if MODEL_QUESTION.fullmatch(phrase):
            selected_model = getattr(self.llm, "model", None)
            if not isinstance(selected_model, str) or not selected_model.strip():
                return "Точная модель не указана в текущей конфигурации JARVIS."
            mode = "на процессоре" if getattr(self.llm, "cpu_only", False) else "через Ollama"
            return "Сейчас для ответов выбрана " + selected_model + ", " + mode + "."
        if self.modes.mode == "work":
            action_reply = self.action_dialogue.respond(phrase)
            if action_reply is not None:
                return action_reply
            code_reply = self.code_dialogue.respond(phrase)
            if code_reply is not None:
                return code_reply
        match = FACT_SAVE.fullmatch(phrase)
        if match:
            project, fact = match.groups()
            fact_id = self.facts.remember(project, fact, origin="explicit_user_command")
            return f"Запомнил для проекта {project}: {fact} (факт {fact_id})."
        match = FACT_LIST.fullmatch(phrase)
        if match:
            project = match.group(1).strip().rstrip("?.! ")
            facts = self.facts.list(project)
            if not facts:
                return f"Для проекта {project} фактов пока нет."
            return "Факты проекта " + project + ":\n" + "\n".join(
                f"{item['id']}. {item['fact']}" for item in facts[:20]
            )
        match = FACT_DELETE.fullmatch(phrase)
        if match:
            return ("Факт удалён." if self.facts.forget(int(match.group(1)))
                    else "Факт с таким номером не найден.")
        match = re.fullmatch(r"найди знания проекта (.+?) по запросу (.+)", phrase, re.I)
        if match:
            try:
                results = self.knowledge.search_project(*match.groups())
            except (ValueError, sqlite3.Error):
                return "Не удалось прочитать знания проекта."
            if not results:
                return "В знаниях указанного проекта ничего не найдено."
            return "Локальные записи (не независимая проверка):\n" + "\n".join(
                f"{item['store']} #{item['id']}: {item['label']} {item['text'][:350]} "
                f"[{item['origin']}]" for item in results)
        match = re.fullmatch(r"найди в базе знаний (.+)", phrase, re.I)
        if match:
            if self.knowledge.learning_db is None:
                return "Локальная учебная база не подключена."
            try:
                results = self.knowledge.search_documents(match.group(1))
            except (ValueError, sqlite3.Error):
                return "Не удалось прочитать учебную базу."
            if not results:
                return "В учебной базе ничего не найдено."
            return "Непроверенные выдержки из документации:\n" + "\n".join(
                item["excerpt"][:350] + " — " + item["source_url"] for item in results)
        match = MEMORY_SEARCH.fullmatch(phrase)
        if match:
            term = match.group(1).strip().rstrip("?.! ")
            if not term:
                return "Уточни, что искать в истории."
            found = self.conversations.search(term, limit=5)
            if not found:
                return "В сохранённых разговорах ничего не найдено."
            return "Нашёл в сохранённых разговорах:\n" + "\n".join(
                ("Вы: " if item["role"] == "user" else "JARVIS: ")
                + item["content"][:350] for item in found
            )
        try:
            reply = (self.conversation_core.ask(phrase)
                     if self.modes.mode == "chat" and self.conversation_core is not None
                     else self.llm.ask(phrase))
        except RuntimeError as exc:
            return str(exc)
        if reply:
            self.conversations.append_exchange(phrase, reply)
        return reply

    def clear_conversation(self):
        self.conversations.clear()
        self.dialogue.conversation.clear()
        self.dialogue.session.clear()
        self.cancel_pending()
        if self.conversation_core is not None:
            self.conversation_core.clear_all()
        if hasattr(self.llm, "clear_history"):
            self.llm.clear_history()

    def close(self):
        self.cancel_pending()
        self.action_audit.close()
        self.facts.close()
        self.conversations.close()
        self.dialogue.close()
