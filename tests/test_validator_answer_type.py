import pytest

from src import validator

R = "http://dbpedia.org/resource/"
O = "http://dbpedia.org/ontology/"
P = "http://dbpedia.org/property/"

ONE_HOP = f"SELECT DISTINCT ?uri WHERE {{ <{R}Eiffel_Tower> <{P}location> ?uri . }}"
TWO_HOP = f"SELECT DISTINCT ?x WHERE {{ <{R}Back_to_Black> <{P}genre> ?genre . ?genre <{P}culturalOrigins> ?x . }}"


@pytest.fixture(autouse=True)
def fake_database(monkeypatch):
    def execute(query, timeout=None):
        if "?genre ?property" in query:
            rows = [{"property": f"{O}stylisticOrigin", "example": f"{R}Blues"}]
        else:
            rows = [{"property": f"{O}location", "example": f"{R}France"}]
        return {"type": "select", "rows": rows, "total": len(rows)}

    monkeypatch.setattr(validator, "execute", execute)


def check(value, answer_type="resource", attempts=0, query=ONE_HOP, question="In which country is the Eiffel Tower?"):
    return validator.validate({
        "question": question,
        "answer_type": answer_type,
        "sparql_final": query,
        "exec_result": {"type": "select", "vars": ["uri"], "rows": [{"uri": value}], "total": 1},
        "validator_attempts": attempts,
    })


def test_number_is_retried_with_real_patterns_when_the_question_asks_for_a_thing():
    state = check("7")

    assert state["validator_action"] == "retry_query_builder"
    assert state["validator_attempts"] == 1
    assert "The previous answer was 7" in state["probe_context"]
    assert f"<{R}Eiffel_Tower> <{O}location> ?answer .  # e.g. France" in state["probe_context"]


def test_two_hop_query_keeps_its_first_step():
    state = check("1950.0", query=TWO_HOP)

    assert f"<{R}Back_to_Black> <{P}genre> ?genre . ?genre <{O}stylisticOrigin> ?answer ." in state["probe_context"]


def test_number_is_retried_even_if_the_lookup_fails(monkeypatch):
    monkeypatch.setattr(validator, "execute", lambda query, timeout=None: {"type": "error", "message": "timed out"})

    assert check("7")["validator_action"] == "retry_query_builder"


@pytest.mark.parametrize("question", ["Who built it?", "Where did it start?"])
def test_who_and_where_questions_always_ask_for_a_thing(question):
    assert check("7", "list", question=question)["validator_action"] == "retry_query_builder"


def test_same_wrong_answer_is_not_retried_again():
    assert validator.validate(check("7"))["validator_action"] == "give_up"


def test_number_is_not_accepted_after_the_last_retry():
    state = check("7", attempts=validator.MAX_VALIDATOR_RETRIES)

    assert state["validator_action"] == "give_up"


@pytest.mark.parametrize("value", [f"{R}France", "Liverpool, England", "1879-03-14"])
def test_links_and_text_are_accepted_for_a_thing(value):
    assert check(value)["validator_action"] == "pass"


@pytest.mark.parametrize("answer_type", ["count", "literal", "list"])
def test_number_is_accepted_when_the_question_does_not_ask_for_a_thing(answer_type):
    assert check("7", answer_type)["validator_action"] == "pass"
