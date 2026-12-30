#!/usr/bin/env python3
"""Answer check: decides whether a non-empty result answers the question.

Used by the Validator once needs_fix() has ruled out errors and empty results.
Two stages, cheapest first:
  1. Shape rules -- deterministic, no LLM call (e.g. a "how many" question
     must return numbers, a yes/no question must use ASK).
  2. LLM review  -- sees the question, the query and sample rows with their
     DBpedia types, and accepts the result or explains what is wrong.

The LLM review fails open: if the call or its output is unusable, the result
is accepted, so an LLM outage never blocks an answer.
"""

import json
import re

from src.sparql_client import execute

SAMPLE_ROWS = 10

REVIEW_PROMPT = """\
You review the result of a SPARQL query run against DBpedia. Decide whether the
query and its result answer the question.

Question: {question}

SPARQL:
{sparql}

Result ({summary}):
{sample}

Reply "retry" only if you can name a concrete problem, such as:
- the values are the wrong kind of thing (dams when cities were asked for)
- a relationship points the wrong way, or a property means something else
- a condition in the question is missing from the query (type, ranking, limit, filter)
- the query returns an intermediate entity instead of the final answer

Otherwise reply "accept". The query ran successfully on this endpoint: do not
reject it over SPARQL syntax, style, or how clauses are evaluated. DBpedia is
incomplete and can be outdated: do not reject because an answer you know is
missing, or because a value differs from what you remember. Listed types are
often incomplete too (Paris is not typed as City): reject a value for its type
only if the types show it is something else, not because one is missing.

Output ONLY JSON: {{"verdict": "accept" or "retry", "reason": "one short sentence"}}"""


def _is_number(value) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def check_shape(answer_type: str, result: dict):
    """Return a problem description if the result cannot fit the answer type,
    otherwise None."""
    is_ask = result["type"] == "ask"
    if answer_type == "boolean":
        return None if is_ask else "a yes/no question needs an ASK query, but this is a SELECT"
    if is_ask:
        return "the question is not yes/no, but the query is an ASK"
    if result["type"] != "select":
        return None

    values = [v for row in result.get("rows", []) for v in row.values()]
    if not values:
        return "the result rows contain no values"
    if answer_type == "count" and not any(_is_number(v) for v in values):
        return "the question asks for a number, but the result contains none"
    if answer_type == "resource" and all(_is_number(v) for v in values):
        return "the question asks for an entity, but the result contains only numbers"
    return None


def _sample(rows: list) -> list:
    """Pick up to SAMPLE_ROWS rows spread evenly over the result."""
    if len(rows) <= SAMPLE_ROWS:
        return rows
    return [rows[i * len(rows) // SAMPLE_ROWS] for i in range(SAMPLE_ROWS)]


def _fetch_types(rows: list) -> dict:
    """Return {resource_uri: [dbo class name, ...]} for the URIs in rows."""
    uris = {
        v for row in rows for v in row.values()
        if re.fullmatch(r"http://dbpedia\.org/resource/[^\s<>\"{}|\\^`]+", str(v))
    }
    if not uris:
        return {}
    values = " ".join(f"<{u}>" for u in sorted(uris))
    result = execute(f"""
SELECT DISTINCT ?s ?t WHERE {{
  VALUES ?s {{ {values} }}
  ?s <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> ?t .
  FILTER(STRSTARTS(STR(?t), "http://dbpedia.org/ontology/"))
}}
""", timeout=10)
    types = {}
    if result["type"] == "select":
        for row in result["rows"]:
            if "s" in row and "t" in row:
                types.setdefault(row["s"], []).append(row["t"].split("/")[-1])
    return types


def _format_result(result: dict) -> tuple:
    """Return (summary, sample) describing the result for the review prompt."""
    if result["type"] == "ask":
        return "ASK", str(result["result"])
    rows  = _sample(result["rows"])
    types = _fetch_types(rows)
    lines = []
    for row in rows:
        cells = []
        for var, value in row.items():
            names = types.get(value)
            suffix = f" (types: {', '.join(names)})" if names else ""
            cells.append(f"{var}={str(value)[:150]}{suffix}")
        lines.append("- " + " | ".join(cells))
    return f"{result['total']} rows, {len(rows)} shown", "\n".join(lines)


def review(question: str, sparql: str, result: dict, llm):
    """Ask the LLM whether the result answers the question.

    llm: callable taking a list of chat messages and returning the reply text.
    Returns a problem description, or None if accepted.
    """
    try:
        summary, sample = _format_result(result)
        reply = llm([{"role": "user", "content": REVIEW_PROMPT.format(
            question=question, sparql=sparql, summary=summary, sample=sample)}])
        verdict = json.loads(re.search(r"\{.*\}", reply, re.DOTALL).group(0))
        if str(verdict.get("verdict", "")).lower() == "retry":
            return str(verdict.get("reason") or "the result does not answer the question")
    except Exception as e:
        print(f"[ANSWER CHECK] Review unavailable, accepting result: {e}")
    return None
