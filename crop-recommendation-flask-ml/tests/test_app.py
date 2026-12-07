"""Basic checks. Run with: python -m pytest  (after training the model)."""
from app import app, parse_inputs


def test_parse_inputs_rejects_bad_values():
    _values, errors = parse_inputs({"nitrogen": "abc"})
    assert errors


def test_home_page_loads():
    client = app.test_client()
    assert client.get("/").status_code == 200
