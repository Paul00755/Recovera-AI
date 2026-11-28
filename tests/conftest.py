import os
import sys
from pathlib import Path

# Ensure backend is in python path
backend_path = Path(__file__).resolve().parent.parent / "backend"
if str(backend_path) not in sys.path:
    sys.path.insert(0, str(backend_path))

# Canonical test database (isolated from main production/development database)
os.environ["DATABASE_URL"] = "sqlite:///test_recovera.db"
os.environ["ONEPLUS_GATEWAY_ENABLED"] = "false"
os.environ["GEMINI_API_KEY"] = ""

# Initialize test database schema automatically
from app.core.config import settings
settings.ONEPLUS_GATEWAY_ENABLED = False
settings.GEMINI_API_KEY = None
settings.SMS_DAILY_LIMIT = 10000

# Ensure integration suite starts on a clean SQLite database every session
for _db_file in (
    "test_recovera.db",
    "test_recovera.db-wal",
    "test_recovera.db-shm",
    "test_recovera.db-journal",
):
    for _candidate in (
        os.path.join(os.getcwd(), _db_file),
        os.path.join(os.path.dirname(__file__), "..", _db_file),
        os.path.join(os.path.dirname(__file__), "..", "backend", _db_file),
    ):
        if os.path.exists(_candidate):
            try:
                os.remove(_candidate)
            except OSError:
                pass

from app.models import init_db
init_db()

# Disable external mobile SMS gateway & external Gemini network calls during integration tests
import app.services.recovery_ai_service as _rai_svc
import app.services.clinical_llm_risk_analyzer as _risk_llm_svc
import app.services.recovery_service as _rec_svc
import app.services.image_gemini_reassessment_service as _img_gem_svc
import app.services.ocr_service as _ocr_svc

_rai_svc.get_gemini_api_key = lambda: None
_risk_llm_svc.get_gemini_api_key = lambda: None
_rec_svc.get_gemini_api_key = lambda: None
_img_gem_svc.get_gemini_api_key = lambda: None
_ocr_svc._paddle_ocr_engine = False
