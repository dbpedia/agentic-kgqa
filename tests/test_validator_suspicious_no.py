from src import validator

BOOK = "http://dbpedia.org/resource/Harry_Potter"
ROWLING = "http://dbpedia.org/resource/J._K._Rowling"
AUTHOR = "http://dbpedia.org/property/author"
NOTABLE_WORK = "http://dbpedia.org/ontology/notableWork"

BACKWARDS_QUERY = f"ASK WHERE {{ <{ROWLING}> <http://dbpedia.org/ontology/author> <{BOOK}> . }}"


def fake_database(rows):
    return lambda query, timeout=None: {"type": "select", "rows": rows, "total": len(rows)}


def check(answer, attempts=0):
    return validator.validate({
        "sparql_final": BACKWARDS_QUERY,
        "exec_result": {"type": "ask", "result": answer},
        "validator_attempts": attempts,
    })


def test_no_is_rechecked_when_the_two_things_are_linked(monkeypatch):
    monkeypatch.setattr(validator, "execute", fake_database([{"s": BOOK, "p": AUTHOR, "o": ROWLING}]))

    state = check(answer=False)

    assert state["validator_action"] == "retry_query_builder"
    assert AUTHOR in state["probe_context"]


def test_no_is_accepted_when_there_is_no_link(monkeypatch):
    monkeypatch.setattr(validator, "execute", fake_database([]))

    assert check(answer=False)["validator_action"] == "pass"


def test_no_is_rechecked_only_once_with_the_same_facts(monkeypatch):
    links = [{"s": BOOK, "p": AUTHOR, "o": ROWLING}, {"s": ROWLING, "p": NOTABLE_WORK, "o": BOOK}]
    monkeypatch.setattr(validator, "execute", fake_database(links))
    first = check(answer=False)

    monkeypatch.setattr(validator, "execute", fake_database(links[::-1]))
    second = validator.validate(first)

    assert first["validator_action"] == "retry_query_builder"
    assert second["validator_action"] == "pass"


def test_no_is_accepted_after_the_last_retry(monkeypatch):
    monkeypatch.setattr(validator, "execute", fake_database([{"s": BOOK, "p": AUTHOR, "o": ROWLING}]))

    state = check(answer=False, attempts=validator.MAX_VALIDATOR_RETRIES)

    assert state["validator_action"] == "pass"


def test_yes_is_accepted():
    assert check(answer=True)["validator_action"] == "pass"
