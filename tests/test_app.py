from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_and_reacts_to_clicks():
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["weather_mode"] = "Manual"
    at.run()
    assert not at.exception
    assert "cold start" in " ".join(c.value for c in at.caption)
    first_buy = next(b for b in at.button if b.key and b.key.startswith("p"))
    first_buy.click().run()
    assert not at.exception
    assert len(at.session_state["users"]["Ana (utilizator nou)"].history) == 1
    assert "câteva interacțiuni" in " ".join(c.value for c in at.caption)
    view = next(b for b in at.button if b.key and b.key.startswith("vrec"))
    view.click().run()
    assert not at.exception and at.session_state["selected"]


def test_customer_and_questionnaire():
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["weather_mode"] = "Fără context"
    at.run()
    at.selectbox(key="user_name").select_index(1).run()
    assert not at.exception
    assert "istoric" in " ".join(c.value for c in at.caption)


def test_questionnaire_only_after_new_account():
    at = AppTest.from_file(APP, default_timeout=60)
    at.session_state["weather_mode"] = "Fără context"
    at.run()
    assert not any(h.value.startswith("Bun venit") for h in at.markdown)
    at.text_input(key="new_name").input("Maria")
    next(b for b in at.button if b.label == "Creează cont").click().run()
    assert at.session_state["user_name"] == "Maria"
    assert any("Bun venit, Maria" in m.value for m in at.markdown) and not at.tabs
    next(r for r in at.radio if r.label.startswith("1.")).set_value("Menswear")
    next(m for m in at.multiselect if m.label.startswith("3.")).set_value(["Black"])
    next(b for b in at.button if b.label == "Salvează").click().run()
    assert not at.exception and at.tabs
    q = at.session_state["users"]["Maria"].questionnaire
    assert q["dept"] == "Menswear" and q["colours"] == ["Black"]
    assert "filtru departament: Menswear" in " ".join(c.value for c in at.caption)
