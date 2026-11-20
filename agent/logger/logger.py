import logging
from contextlib import closing

from colorama import Fore, Back, Style, init
from logger.log_store import database_path, get_store, query_records, canonical_bot_id
from logger.log_database import connect

init(autoreset=True)


_console_level = logging.NOTSET
_console_stream = None


def configure_console_logging(level, *, stream=None):
    """Apply one console policy to existing and future shared handlers.

    Logger levels and durable SQL/file outputs keep their configured behaviour.
    A surface may supply a stream that follows its active terminal renderer.
    """
    resolved = logging.getLevelNamesMapping().get(level.upper()) if isinstance(level, str) else level
    if not isinstance(resolved, int):
        raise ValueError(f'Unknown console log level: {level}')
    global _console_level, _console_stream
    _console_level = resolved
    if stream is not None:
        _console_stream = stream
    loggers = [logging.getLogger(), *(item for item in logging.Logger.manager.loggerDict.copy().values()
        if isinstance(item, logging.Logger))]
    for logger in loggers:
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                handler.setLevel(_console_level)
                if _console_stream is not None:
                    handler.setStream(_console_stream)


def configure_transport_logging():
    """Keep transport failures, without successful HTTP calls or SDK payload dumps.

    Agent input/output previews and the authoritative SQL records are separate
    from these library loggers and retain their complete content.
    """
    for name in ('httpx', 'httpcore', 'openai', 'anthropic', 'google.genai'):
        logging.getLogger(name).setLevel(logging.WARNING)


class ColoredFormatter(logging.Formatter):
    COLORS = {'DEBUG': Fore.BLUE, 'INFO': Fore.LIGHTGREEN_EX, 'WARNING': Fore.YELLOW,
              'ERROR': Fore.RED, 'CRITICAL': Fore.RED + Back.WHITE}

    def format(self, record):
        rendered = super().format(record)
        return f"{self.COLORS.get(record.levelname, '')}{rendered}{Style.RESET_ALL}"


class BotLogger:
    _initialized = False
    _instances = {}

    @classmethod
    def setup_global_logging(cls, level=None, format=None):
        configure_transport_logging()
        if cls._initialized:
            return
        from bot_config import config
        root = logging.getLogger()
        for handler in list(root.handlers):
            root.removeHandler(handler)
        if config.logging.enable_console:
            handler = logging.StreamHandler(_console_stream)
            handler.setLevel(_console_level)
            handler.setFormatter(ColoredFormatter(format or config.logging.log_format))
            root.addHandler(handler)
        root.setLevel(level or config.logging.log_level)
        cls._initialized = True

    def __new__(cls, bot_id=None):
        bot_id = bot_id or 'default'
        if bot_id not in cls._instances:
            cls._instances[bot_id] = super().__new__(cls)
        return cls._instances[bot_id]

    def __init__(self, bot_id=None):
        configure_transport_logging()
        if hasattr(self, 'initialized'):
            return
        from bot_config import config
        self._config = config
        self.bot_id = bot_id or 'default'
        self.db_path = str(database_path(self.bot_id, config.logging))
        from pathlib import Path
        self.log_dir = str(Path(self.db_path).parent)
        self._logger = logging.getLogger(f'bot.{self.bot_id}')
        self._logger.propagate = False
        if not self._logger.handlers and config.logging.enable_console:
            handler = logging.StreamHandler(_console_stream)
            handler.setLevel(_console_level)
            handler.setFormatter(ColoredFormatter(config.logging.log_format))
            self._logger.addHandler(handler)
        self._logger.setLevel(config.logging.log_level)
        self.initialized = True

    def log(self, data, *, sync=False):
        if not self._config.logging.enable_sql:
            return None
        future = get_store(self.bot_id, self.db_path).submit(data)
        if sync:
            return future.result()
        return future

    def flush(self):
        if self._config.logging.enable_sql:
            get_store(self.bot_id, self.db_path).flush()

    def _emit(self, level, message):
        if not self._logger.isEnabledFor(getattr(logging, level)):
            return
        if self._config.logging.enable_console:
            self._logger.log(getattr(logging, level), message)
        self.log({'event': level.lower(), 'message': message, 'level': level})

    def debug(self, message): self._emit('DEBUG', message)
    def info(self, message): self._emit('INFO', message)
    def warning(self, message): self._emit('WARNING', message)
    def error(self, message): self._emit('ERROR', message)
    def critical(self, message): self._emit('CRITICAL', message)

    def query_events(self, table_name=None, event_type=None, user_id=None,
                     start_time=None, end_time=None, limit=100):
        self.flush()
        if table_name not in (None, 'log_events', 'events'):
            raise ValueError('Events are stored in log_events; use event_type filters')
        return query_records(self.db_path, self.bot_id, event_type=event_type, user_id=user_id,
                             start_time=start_time, end_time=end_time, limit=limit, include_payloads=True)

    def _stats(self, user_id=None):
        self.flush()
        with closing(connect(self.db_path)) as connection:
            where = 'bot_id=?' + (' AND user_id=?' if user_id is not None else '')
            args = [canonical_bot_id(connection, self.bot_id)] + ([user_id] if user_id is not None else [])
            row = connection.execute(f'SELECT count(*) AS total_events, count(DISTINCT event_type) AS unique_events, count(DISTINCT user_id) AS unique_users, min(occurred_at_utc) AS first_event, max(occurred_at_utc) AS last_event FROM log_events WHERE {where}', args).fetchone()
            return dict(row)

    def get_event_stats(self):
        return self._stats()

    def get_user_stats(self, user_id):
        result = self._stats(user_id)
        result['first_seen'] = result.pop('first_event')
        result['last_seen'] = result.pop('last_event')
        return result
