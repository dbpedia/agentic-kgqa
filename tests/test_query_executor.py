"""Unit tests for the Query Executor node (src/query_executor.py).

Run with:
    uv run pytest tests/test_query_executor.py -v
"""

from unittest.mock import call, patch

import pytest

from src import query_executor as qe

CLASS_ONLY_QUERY = (
    "SELECT ?s WHERE { ?s a <http://dbpedia.org/ontology/FictionalCharacter> . }"
)
PROPERTY_QUERY = (
    "SELECT ?x WHERE { ?x <http://dbpedia.org/ontology/starring> ?y . }"
)
SWAPPED_PROPERTY_QUERY = (
    "SELECT ?x WHERE { ?x <http://dbpedia.org/property/starring> ?y . }"
)


# ---------------------------------------------------------------------------
# 1. Namespace Swap (_swap_dbo_to_dbp)
# ---------------------------------------------------------------------------

def test_swap_replaces_lowercase_property_uri():
    # Arrange
    sparql = PROPERTY_QUERY

    # Act
    swapped = qe._swap_dbo_to_dbp(sparql)

    # Assert
    assert swapped == SWAPPED_PROPERTY_QUERY


def test_swap_preserves_uppercase_class_uri():
    # Arrange
    sparql = CLASS_ONLY_QUERY

    # Act
    swapped = qe._swap_dbo_to_dbp(sparql)

    # Assert
    assert swapped == CLASS_ONLY_QUERY


def test_swap_replaces_multiple_lowercase_properties_in_one_query():
    # Arrange
    sparql = (
        "SELECT ?p ?b ?d WHERE { "
        "?p <http://dbpedia.org/ontology/birthPlace> ?b ; "
        "<http://dbpedia.org/ontology/deathPlace> ?d . }"
    )
    expected = (
        "SELECT ?p ?b ?d WHERE { "
        "?p <http://dbpedia.org/property/birthPlace> ?b ; "
        "<http://dbpedia.org/property/deathPlace> ?d . }"
    )

    # Act
    swapped = qe._swap_dbo_to_dbp(sparql)

    # Assert
    assert swapped == expected


def test_swap_returns_empty_string_when_input_is_empty():
    # Arrange
    sparql = ""

    # Act
    swapped = qe._swap_dbo_to_dbp(sparql)

    # Assert
    assert swapped == ""


def test_swap_leaves_uri_unchanged_when_local_name_is_empty():
    # Arrange
    sparql = "SELECT ?x WHERE { ?x <http://dbpedia.org/ontology/> ?y . }"
          
    # Act
    swapped = qe._swap_dbo_to_dbp(sparql)

    # Assert
    assert swapped == sparql


def test_swap_raises_type_error_when_input_is_none():
    # Arrange
    sparql = None

    # Act & Assert
    with pytest.raises(TypeError):
        qe._swap_dbo_to_dbp(sparql)


# ---------------------------------------------------------------------------
# 2. Result Summary (_summarise)
# ---------------------------------------------------------------------------

def test_summarise_formats_ask_result():
    # Arrange
    result = {"type": "ask", "result": True}

    # Act
    summary = qe._summarise(result)

    # Assert
    assert summary == "ASK=True"


def test_summarise_formats_select_result():
    # Arrange
    result = {"type": "select", "total": 5}

    # Act
    summary = qe._summarise(result)

    # Assert
    assert summary == "SELECT 5 rows"


def test_summarise_formats_select_result_with_zero_rows():
    # Arrange
    result = {"type": "select", "total": 0}

    # Act
    summary = qe._summarise(result)

    # Assert
    assert summary == "SELECT 0 rows"


def test_summarise_truncates_error_message_to_60_characters():
    # Arrange
    result = {"type": "error", "message": "x" * 80}

    # Act
    summary = qe._summarise(result)

    # Assert
    assert summary == f"ERROR: {'x' * 60}"


def test_summarise_returns_type_for_unknown_result_kind():
    # Arrange
    result = {"type": "construct"}

    # Act
    summary = qe._summarise(result)

    # Assert
    assert summary == "construct"


def test_summarise_raises_key_error_when_type_is_missing():
    # Arrange
    result = {}

    # Act & Assert
    with pytest.raises(KeyError):
        qe._summarise(result)


def test_summarise_raises_type_error_when_error_message_is_none():
    # Arrange
    result = {"type": "error", "message": None}

    # Act & Assert
    with pytest.raises(TypeError):
        qe._summarise(result)


# ---------------------------------------------------------------------------
# 3. Main Execution Flow (run)
# Only `execute` (external DBpedia call) is mocked; `needs_fix` runs for real.
# ---------------------------------------------------------------------------

@patch.object(qe, "execute")
def test_run_returns_initial_result_when_first_query_succeeds(mock_execute):
    # Arrange
    success_result = {"type": "select", "total": 1, "rows": [{"x": "Keanu"}]}
    mock_execute.return_value = success_result

    # Act
    output = qe.run(CLASS_ONLY_QUERY)

    # Assert
    assert output == {
        "sparql": CLASS_ONLY_QUERY,
        "result": success_result,
        "attempts": 1,
        "fallback": None,
    }


@patch.object(qe, "execute")
def test_run_calls_execute_only_once_when_first_query_succeeds(mock_execute):
    # Arrange
    mock_execute.return_value = {"type": "select", "total": 1, "rows": [{"x": "Keanu"}]}

    # Act
    qe.run(CLASS_ONLY_QUERY)

    # Assert
    mock_execute.assert_called_once_with(CLASS_ONLY_QUERY)


@patch.object(qe, "execute")
def test_run_returns_original_failure_when_no_swappable_properties_exist(mock_execute):
    # Arrange
    empty_result = {"type": "select", "total": 0, "rows": []}
    mock_execute.return_value = empty_result

    # Act
    output = qe.run(CLASS_ONLY_QUERY)

    # Assert
    assert output == {
        "sparql": CLASS_ONLY_QUERY,
        "result": empty_result,
        "attempts": 1,
        "fallback": None,
    }


@patch.object(qe, "execute")
def test_run_skips_retry_when_no_swappable_properties_exist(mock_execute):
    # Arrange
    mock_execute.return_value = {"type": "select", "total": 0, "rows": []}

    # Act
    qe.run(CLASS_ONLY_QUERY)

    # Assert
    mock_execute.assert_called_once_with(CLASS_ONLY_QUERY)


@patch.object(qe, "execute")
def test_run_returns_swapped_result_when_fallback_query_succeeds(mock_execute):
    # Arrange
    empty_result = {"type": "select", "total": 0, "rows": []}
    success_result = {"type": "select", "total": 1, "rows": [{"x": "Keanu"}]}
    mock_execute.side_effect = [empty_result, success_result]

    # Act
    output = qe.run(PROPERTY_QUERY)

    # Assert
    assert output == {
        "sparql": SWAPPED_PROPERTY_QUERY,
        "result": success_result,
        "attempts": 2,
        "fallback": "dbo_to_dbp",
    }


@patch.object(qe, "execute")
def test_run_executes_original_then_swapped_query_on_fallback(mock_execute):
    # Arrange
    mock_execute.side_effect = [
        {"type": "select", "total": 0, "rows": []},
        {"type": "select", "total": 1, "rows": [{"x": "Keanu"}]},
    ]

    # Act
    qe.run(PROPERTY_QUERY)

    # Assert
    assert mock_execute.call_args_list == [
        call(PROPERTY_QUERY),
        call(SWAPPED_PROPERTY_QUERY),
    ]


@patch.object(qe, "execute")
def test_run_returns_swapped_failure_when_both_attempts_fail(mock_execute):
    # Arrange
    first_failure = {"type": "select", "total": 0, "rows": []}
    second_failure = {"type": "error", "message": "endpoint timeout"}
    mock_execute.side_effect = [first_failure, second_failure]

    # Act
    output = qe.run(PROPERTY_QUERY)

    # Assert
    assert output == {
        "sparql": SWAPPED_PROPERTY_QUERY,
        "result": second_failure,
        "attempts": 2,
        "fallback": "dbo_to_dbp",
    }


@patch.object(qe, "execute")
def test_run_skips_retry_when_query_is_empty(mock_execute):
    # Arrange
    mock_execute.return_value = {"type": "select", "total": 0, "rows": []}

    # Act
    output = qe.run("")

    # Assert
    assert output["attempts"] == 1


@patch.object(qe, "execute")
def test_run_propagates_exception_when_execute_raises(mock_execute):
    # Arrange
    mock_execute.side_effect = ConnectionError("DBpedia unreachable")

    # Act & Assert
    with pytest.raises(ConnectionError, match="DBpedia unreachable"):
        qe.run(CLASS_ONLY_QUERY)