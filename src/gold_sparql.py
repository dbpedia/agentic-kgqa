"""Repair gold queries whose aggregates are not valid SPARQL 1.1.

Some DB25 gold queries project a bare aggregate, for example
`SELECT DISTINCT COUNT(?x) WHERE {...}`. Virtuoso accepts this, but the
evaluation endpoint (Oxigraph) follows the standard, which requires
`(COUNT(?x) AS ?var)`, and answers HTTP 400.
"""

import re

_BARE_AGGREGATE_RE = re.compile(
    r"\bSELECT\s+(?:DISTINCT\s+)?"
    r"((?:COUNT|SUM|AVG|MIN|MAX)\s*\(\s*(?:DISTINCT\s+)?\?\w+\s*\))"
    r"(?=\s*(?:WHERE\b|\{))",
    re.IGNORECASE,
)


def repair_bare_aggregate(sparql: str) -> str:
    """Wrap a bare aggregate in the projection as `(AGG(...) AS ?value)`.

    The outer DISTINCT is dropped: it applies to the single result row, not to
    the counted values. Virtuoso returns the same number for
    `SELECT DISTINCT COUNT(?x)` as for `SELECT (COUNT(?x) AS ?value)`.
    Valid queries are returned unchanged.
    """
    alias = "?value"
    while re.search(re.escape(alias) + r"\b", sparql):
        alias += "_"
    return _BARE_AGGREGATE_RE.sub(lambda m: f"SELECT ({m.group(1)} AS {alias})", sparql, count=1)
