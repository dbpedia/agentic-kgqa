"""Unit tests for RedisEntityLinking combined Unicode punctuation fallbacks."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.entity_linking import RedisEntityLinking  # noqa: E402


def _make_mocked_el(forms_map, redir_map=None):
    el = RedisEntityLinking.__new__(RedisEntityLinking)
    redir_map = redir_map or {}

    el.redis_forms = MagicMock()
    el.redis_forms.hgetall.side_effect = lambda key: forms_map.get(key, {})

    el.redis_redir = MagicMock()
    el.redis_redir.get.side_effect = lambda key: redir_map.get(key)
    return el


def test_en_dash_and_curly_apostrophe_combination():
    stored_key = "People\u2019s Republic \u2013 1992"
    el = _make_mocked_el({stored_key: {"People_Republic_1992": "42"}})

    df = el._query_with_fallbacks("People's Republic - 1992")
    assert len(df) == 1
    assert df.iloc[0]["entity"] == "People_Republic_1992"
    assert df.iloc[0]["score"] == 1.0

    res = el.lookup("People's Republic - 1992")
    assert list(res.index) == ["People_Republic_1992"]
    assert res.iloc[0]["score"] == 1.0


def test_em_dash_and_curly_apostrophe_combination():
    stored_key = "Author\u2019s Note \u2014 Vol 1"
    el = _make_mocked_el({stored_key: {"Authors_Note_Vol_1": "15"}})

    df = el._query_with_fallbacks("Author's Note - Vol 1")
    assert len(df) == 1
    assert df.iloc[0]["entity"] == "Authors_Note_Vol_1"


def test_multiple_occurrences_of_same_punctuation():
    stored_key = "A \u2013 B \u2013 C\u2019s D\u2019s"
    el = _make_mocked_el({stored_key: {"ABC_D": "10"}})

    df = el._query_with_fallbacks("A - B - C's D's")
    assert len(df) == 1
    assert df.iloc[0]["entity"] == "ABC_D"
    # Uniform per-group expansion produces at most 3 * 2 = 6 candidates
    assert el.redis_forms.hgetall.call_count <= 6


def test_exact_match_precedence_skips_fallbacks():
    exact_key = "People's Republic - 1992"
    variant_key = "People\u2019s Republic \u2013 1992"
    el = _make_mocked_el({
        exact_key: {"Exact_Entity": "100"},
        variant_key: {"Variant_Entity": "200"},
    })

    df = el._query_with_fallbacks(exact_key)
    assert len(df) == 1
    assert df.iloc[0]["entity"] == "Exact_Entity"
    assert el.redis_forms.hgetall.call_count == 1
    el.redis_forms.hgetall.assert_called_once_with(exact_key)


def test_no_matching_candidate_returns_empty_dataframe():
    el = _make_mocked_el({})

    df = el._query_with_fallbacks("Nonexistent's - Entity")
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0
    assert list(df.columns) == ["entity", "support", "score"]

    res = el.lookup("Nonexistent's - Entity")
    assert isinstance(res, pd.DataFrame)
    assert len(res) == 0
    assert list(res.columns) == ["entity", "support", "score"]


def test_bounded_redis_requests_and_deduplication():
    el = _make_mocked_el({})
    # Even with many punctuation characters, candidate generation is bounded <= 16
    term = "A's - B's - C's - D's - E's - F's"
    el._query_with_fallbacks(term)

    calls = [call.args[0] for call in el.redis_forms.hgetall.call_args_list]
    assert len(calls) <= 16
    assert len(calls) == len(set(calls))
    assert calls[0] == term

    # Also verify explicit cap enforcement when many groups are present
    orig_groups = el._PUNCT_GROUPS
    try:
        el._PUNCT_GROUPS = [
            ("-", "\u2013", "\u2014"),
            ("'", "\u2019"),
            ("a", "A"),
            ("b", "B"),
            ("c", "C"),
        ]
        cands = el._generate_fallback_candidates("a'b-c")
        assert len(cands) == 16
        assert len(cands) == len(set(cands))
    finally:
        el._PUNCT_GROUPS = orig_groups


def test_existing_ranking_redirects_and_format_preserved():
    stored_key = "Foo\u2019s \u2013 Bar"
    el = _make_mocked_el(
        forms_map={
            stored_key: {
                "Alias_A": "30",
                "Target_A": "20",
                "Target_B": "25",
                "Low_Support": "1",
            }
        },
        redir_map={"Alias_A": "Target_A"},
    )

    res = el.lookup("Foo's - Bar", top_k=2, thr=0.1)
    assert list(res.index) == ["Target_A", "Target_B"]
    assert res.loc["Target_A", "support"] == 50
    assert res.loc["Target_A", "score"] == 1.0
    assert res.loc["Target_B", "support"] == 25
    assert res.loc["Target_B", "score"] == 0.5


def test_mixed_dash_occurrences_and_apostrophe_preserved():
    # Input has ASCII hyphen + en dash + ASCII apostrophe;
    # Redis key has en dash + em dash + curly apostrophe.
    stored_key = "A \u2013 B \u2014 C\u2019s"
    el = _make_mocked_el({stored_key: {"Mixed_Punct_Entity": "33"}})

    df = el._query_with_fallbacks("A - B \u2013 C's")
    assert len(df) == 1
    assert df.iloc[0]["entity"] == "Mixed_Punct_Entity"
    assert el.redis_forms.hgetall.call_count <= 16


def test_max_candidates_boundary_cases():
    el = _make_mocked_el({})
    term = "People's Republic - 1992"

    c1 = el._generate_fallback_candidates(term, max_candidates=1)
    assert c1 == [term]

    c2 = el._generate_fallback_candidates(term, max_candidates=2)
    assert len(c2) == 2
    assert c2[0] == term

    c_none = el._generate_fallback_candidates(term, max_candidates=None)
    assert len(c_none) <= 16
    assert len(c_none) == len(set(c_none))
    assert c_none[0] == term

    # Existing 0 -> 16 fallback behavior preserved
    c_zero = el._generate_fallback_candidates(term, max_candidates=0)
    assert c_zero == c_none

    # Fractional limit is truncated to int so it never exceeds requested count
    c_frac = el._generate_fallback_candidates(term, max_candidates=2.5)
    assert len(c_frac) == 2


def test_single_group_apostrophe_preserved_with_many_mixed_dashes():
    # Five hyphens, one en dash, and a straight apostrophe:
    # apostrophe-only variant must be generated before Tier 2 exhausts the 16-candidate cap.
    stored_key = "A - B - C - D - E - F \u2013 G\u2019s"
    el = _make_mocked_el({stored_key: {"Many_Dash_Entity": "19"}})

    df = el._query_with_fallbacks("A - B - C - D - E - F \u2013 G's")
    assert len(df) == 1
    assert df.iloc[0]["entity"] == "Many_Dash_Entity"
    assert el.redis_forms.hgetall.call_count <= 16

