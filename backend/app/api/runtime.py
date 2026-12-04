from dataclasses import dataclass, field
from threading import RLock

from app.core.config import Settings
from app.database.store import connect
from app.services.ocr_service import OCRService


@dataclass
class ApiRuntime:
    settings: Settings
    engine: object
    sessions: object
    ocr: object
    write_lock: object = field(default_factory=RLock)
    corrector: object = None
    _predictor: object = None

    @property
    def predictor(self):
        if self._predictor is None:
            from app.ml.predict import Predictor
            self._predictor = Predictor(self.settings.model_dir)
        return self._predictor


_runtime = None


def configure_runtime(settings=None, *, ocr=None, corrector=None):
    global _runtime
    settings = settings or Settings.from_env()
    settings.images_dir.mkdir(parents=True, exist_ok=True)
    engine, sessions = connect(settings.database_path)
    _runtime = ApiRuntime(settings, engine, sessions, ocr or OCRService(settings), corrector=corrector)
    return _runtime


def get_runtime():
    global _runtime
    if _runtime is None:
        from django.conf import settings as django_settings
        configure_runtime(getattr(django_settings, 'APP_SETTINGS', None) or Settings.from_env())
    return _runtime


def reset_runtime():
    global _runtime
    if _runtime is not None:
        _runtime.engine.dispose()
    _runtime = None
