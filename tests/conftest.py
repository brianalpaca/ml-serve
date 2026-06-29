import pytest
import app.db as db_module
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture()
def client(tmp_path):
    db_module.DB_PATH = tmp_path / "test.db"
    with TestClient(app) as c:
        yield c
    db_module.DB_PATH = db_module._HERE / "predictions.db"
