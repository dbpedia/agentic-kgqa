#!/usr/bin/env python3
"""Validator node: inspects execution result and decides what to do next.

Architecture:
  - Query Executor runs SPARQL + class-safe dbo->dbp swap
  - If result is still bad, Validator takes over
  - Validator probes live DBpedia (dbp: namespace only) to find actual
    properties for the subject entities in the failing query
  - Passes probe results back to Query Builder for a smarter retry
  - MAX_RETRIES = 2 (Validator retries, not executor retries)
  - After MAX_RETRIES, gives up and returns best effort

Probe strategy (two stages per subject x concept pair):
  Stage 1 -- keyword-filtered probe: search dbp: properties whose name
             contains a concept keyword. Fast, precise.
  Stage 2 -- if Stage 1 finds nothing for that subject, fall back to an
             UNFILTERED probe: list ALL dbp: properties for that subject
             (capped at UNFILTERED_PROBE_LIMIT) and let the LLM reason over
             the full list.

  Results are grouped by SUBJECT FIRST, then concept, so the LLM can
  clearly see which property belongs to which entity -- critical for
  multi-entity (INTERSECTION/UNION) queries.

Actions:
  "pass"                -- result is good
  "retry_query_builder" -- probe found data, retry QB with enriched context
  "give_up"             -- max retries reached or probe found nothing
"""

import re

from src.sparql_client import execute, needs_fix

MAX_VALIDATOR_RETRIES  = 2
UNFILTERED_PROBE_LIMIT = 30

# Feature flag: two-hop probe chaining. When True, for num_hops>=2 questions
# the Validator also resolves the intermediate entity (by executing just the
# first-hop triple) and probes THAT entity too, not just the original subject.
# Set to False to instantly revert to subject-only probing if this regresses
# results -- no other code needs to change.
ENABLE_TWO_HOP_PROBE_CHAINING = True

# Feature flag: type-aware probe filtering. When True, probing the ORIGINAL
# subject(s) of a multi-hop question (num_hops>=2) only surfaces properties
# whose value is a URI, since that value must resolve further as the subject
# of the second-hop triple -- a plain string/literal value there can never be
# joined against. Does not apply to single-hop questions or to resolved
# intermediate entities (their property IS the final answer, which is often
# a literal). Set to False to instantly revert -- no other code needs to change.
ENABLE_TYPE_AWARE_PROBE_FILTERING = True

# Feature flag: reverse-direction probing. When True, the Validator also probes
# incoming dbp: properties (?s ?p <entity>) for entities appearing in object
# position in the failing query, and falls back to incoming probing when
# outgoing probing finds nothing matching the concept. Set to False to
# instantly revert to subject-only probing -- no other code needs to change.
ENABLE_REVERSE_PROBING = True


# ─── Agentic Probe ────────────────────────────────────────────────────────────

def _extract_keywords(concept: str) -> list:
    """Extract lowercase alphanumeric tokens (>2 chars) safe for SPARQL CONTAINS."""
    return [w.lower() for w in re.findall(r"[A-Za-z0-9]+", concept) if len(w) > 2]


def _probe_keyword(subject: str, concept: str, require_uri_value: bool = False) -> list:
    """Stage 1: keyword-filtered dbp: probe for a single subject x concept pair.

    When require_uri_value is True, an additional ISURI(?o) filter is applied
    so only properties with a joinable URI value come back -- used when this
    subject's property will become the intermediate variable of a second hop.
    """
    keywords = [w.lower() for w in re.split(r"\s+", concept) if len(w) > 2]
    if not keywords:
        return []

    filter_parts = " || ".join(
        f'CONTAINS(LCASE(STR(?p)), "{kw}")' for kw in keywords
    )
    uri_filter = "FILTER(ISURI(?o))\n  " if require_uri_value else ""
    query = f"""
SELECT DISTINCT ?p ?o WHERE {{
  <{subject}> ?p ?o .
  FILTER(STRSTARTS(STR(?p), "http://dbpedia.org/property/"))
  {uri_filter}FILTER({filter_parts})
}}
LIMIT 10
"""
    return _extract_props(execute(query, timeout=10))


def _probe_unfiltered(subject: str, require_uri_value: bool = False) -> list:
    """Stage 2 fallback: list ALL dbp: properties for a subject.

    When require_uri_value is True, only properties with a joinable URI value
    are returned -- see _probe_keyword for why this matters.
    """
    uri_filter = "FILTER(ISURI(?o))\n  " if require_uri_value else ""
    query = f"""
SELECT DISTINCT ?p ?o WHERE {{
  <{subject}> ?p ?o .
  FILTER(STRSTARTS(STR(?p), "http://dbpedia.org/property/"))
  {uri_filter}}}
LIMIT {UNFILTERED_PROBE_LIMIT}
"""
    return _extract_props(execute(query, timeout=10))


def _probe_reverse_keyword(entity: str, concept: str) -> list:
    """Stage 1 (reverse): keyword-filtered incoming dbp: probe (?s ?p <entity>).

    Uses GROUP BY ?p with SAMPLE(?s) so high-degree entities return up to 10
    distinct predicates rather than duplicate subjects for a single predicate.
    """
    keywords = _extract_keywords(concept)
    if not keywords:
        return []

    filter_parts = " || ".join(
        f'CONTAINS(LCASE(STR(?p)), "{kw}")' for kw in keywords
    )
    query = f"""
SELECT ?p (SAMPLE(?s) AS ?o) WHERE {{
  ?s ?p <{entity}> .
  FILTER(ISURI(?s))
  FILTER(STRSTARTS(STR(?p), "http://dbpedia.org/property/"))
  FILTER({filter_parts})
}}
GROUP BY ?p
LIMIT 10
"""
    return _extract_props(execute(query, timeout=10))


def _probe_reverse_unfiltered(entity: str) -> list:
    """Stage 2 (reverse) fallback: list distinct incoming dbp: properties for an entity."""
    query = f"""
SELECT ?p (SAMPLE(?s) AS ?o) WHERE {{
  ?s ?p <{entity}> .
  FILTER(ISURI(?s))
  FILTER(STRSTARTS(STR(?p), "http://dbpedia.org/property/"))
}}
GROUP BY ?p
LIMIT {UNFILTERED_PROBE_LIMIT}
"""
    return _extract_props(execute(query, timeout=10))


def _extract_props(result: dict) -> list:
    """Extract deduplicated (uri, value) pairs from a SPARQL SELECT result."""
    props = []
    seen  = set()
    if result["type"] == "select":
        for row in result.get("rows", []):
            p    = row.get("p", "")
            o    = row.get("o", "")
            name = p.split("/")[-1]
            if p and name not in seen:
                seen.add(name)
                props.append((p, o))
    return props


def _probe_dbpedia(subjects: list, concepts: list, uri_required_subjects: set = None) -> dict:
    """Run the two-stage probe for every subject x concept pair.

    uri_required_subjects: optional set of subject URIs for which only
    URI-valued properties should be surfaced (see _probe_keyword). Subjects
    not in this set are probed normally with no value-type restriction.

    Returns: {subject: {concept: [(property_uri, sample_value), ...]}}
    """
    uri_required_subjects = uri_required_subjects or set()
    found = {}
    for subject in subjects:
        require_uri = subject in uri_required_subjects
        subject_found = {}
        for concept in concepts:
            print(f"  [VALIDATOR:PROBE] subject={subject.split('/')[-1]} concept='{concept}'" +
                  ("  (URI-valued only)" if require_uri else ""))
            props = _probe_keyword(subject, concept, require_uri_value=require_uri)
            if props:
                for p, o in props:
                    print(f"  [VALIDATOR:PROBE]   found {p.split('/')[-1]} = {str(o)[:40]}")
            else:
                print(f"  [VALIDATOR:PROBE]   keyword probe found nothing, trying unfiltered fallback...")
                props = _probe_unfiltered(subject, require_uri_value=require_uri)
                if props:
                    print(f"  [VALIDATOR:PROBE]   unfiltered probe found {len(props)} properties")
                else:
                    print(f"  [VALIDATOR:PROBE]   unfiltered probe also found nothing")
            if props:
                subject_found[concept] = props
        if subject_found:
            found[subject] = subject_found
    return found


def _probe_dbpedia_reverse(
    entities: list,
    concepts: list,
    allow_unfiltered: set = None,
    skip_pairs: set = None,
) -> dict:
    """Run the two-stage reverse probe (?s ?p <entity>) for entity x concept pairs.

    allow_unfiltered: set of entity URIs allowed to fall back to Stage 2
    unfiltered reverse probing when Stage 1 keyword probing finds nothing.
    Entities outside this set run Stage 1 keyword probing only, avoiding noisy
    unfiltered dumps when outgoing properties already exist.

    skip_pairs: optional set of (entity, concept) pairs to skip (e.g. when
    outgoing Stage 1 already matched that pair).

    Returns: {entity: {concept: [(property_uri, sample_subject_uri), ...]}}
    """
    allow_unfiltered = allow_unfiltered or set()
    skip_pairs = skip_pairs or set()
    found = {}
    for entity in entities:
        entity_found = {}
        unfiltered_cached = None
        for concept in concepts:
            if (entity, concept) in skip_pairs:
                continue
            print(f"  [VALIDATOR:PROBE:REV] object={entity.split('/')[-1]} concept='{concept}'")
            props = _probe_reverse_keyword(entity, concept)
            if props:
                for p, s in props:
                    print(f"  [VALIDATOR:PROBE:REV]   found ?s {p.split('/')[-1]} <obj> (ex: {str(s)[:40]})")
            elif entity in allow_unfiltered:
                print(f"  [VALIDATOR:PROBE:REV]   reverse keyword probe found nothing, trying unfiltered reverse fallback...")
                if unfiltered_cached is None:
                    unfiltered_cached = _probe_reverse_unfiltered(entity)
                props = unfiltered_cached
                if props:
                    print(f"  [VALIDATOR:PROBE:REV]   unfiltered reverse probe found {len(props)} properties")
                else:
                    print(f"  [VALIDATOR:PROBE:REV]   unfiltered reverse probe also found nothing")
            if props:
                entity_found[concept] = props
        if entity_found:
            found[entity] = entity_found
    return found


def _format_probe_context(probe_results: dict, reverse_probe_results: dict = None) -> str:
    """Format probe results for the Query Builder retry prompt.

    Grouped by entity first so the LLM can see which property belongs to
    which entity and in which triple direction (outgoing vs. incoming).
    """
    reverse_probe_results = reverse_probe_results or {}
    if not probe_results and not reverse_probe_results:
        return ""
    out = "\nACTUAL DBpedia properties found via live probe (use these instead of guessing):\n"
    for subject, by_concept in probe_results.items():
        subject_name = subject.split("/")[-1].replace("_", " ")
        out += f'  Subject <{subject}> ("{subject_name}"):\n'
        seen = set()
        for concept, props in by_concept.items():
            fresh = [(p, o) for p, o in props if p.split("/")[-1] not in seen]
            if not fresh:
                continue
            out += f'    Concept "{concept}":\n'
            for p, o in fresh:
                seen.add(p.split("/")[-1])
                out += f"      - {p}  (example value: {str(o)[:60]})\n"
    for obj_entity, by_concept in reverse_probe_results.items():
        obj_name = obj_entity.split("/")[-1].replace("_", " ")
        out += f'  Object <{obj_entity}> ("{obj_name}") -- INCOMING (?s <predicate> <{obj_entity}>):\n'
        seen = set()
        for concept, props in by_concept.items():
            fresh = [(p, s) for p, s in props if p.split("/")[-1] not in seen]
            if not fresh:
                continue
            out += f'    Concept "{concept}":\n'
            for p, sample_s in fresh:
                seen.add(p.split("/")[-1])
                out += f"      - ?s <{p}> <{obj_entity}>  (example subject: {str(sample_s)[:60]})\n"
    return out


def _extract_subjects(sparql: str) -> list:
    """Extract DBpedia resource URIs from a SPARQL query."""
    uris   = re.findall(r"<(http://dbpedia\.org/resource/[^>]+)>", sparql)
    seen   = set()
    result = []
    for u in uris:
        if u not in seen:
            seen.add(u)
            result.append(u)
    return result


_OBJECT_ENTITY_RE = re.compile(
    r"(?:\?\w+|<[^>]+>|;)\s+"
    r"(?:<[^>]+>|\ba\b)\s+"
    r"<(http://dbpedia\.org/resource/[^>]+)>"
)

_SUBJECT_ENTITY_RE = re.compile(
    r"(?:^|[{.\n])\s*<(http://dbpedia\.org/resource/[^>]+)>\s+(?:<[^>]+>|\ba\b)"
)


def _extract_object_entities(sparql: str) -> set:
    """Extract DBpedia resource URIs that appear in triple object position."""
    return set(_OBJECT_ENTITY_RE.findall(sparql))


def _extract_subject_entities(sparql: str) -> set:
    """Extract DBpedia resource URIs that appear in triple subject position."""
    return set(_SUBJECT_ENTITY_RE.findall(sparql))


# ─── Two-hop probe chaining ────────────────────────────────────────────────────

_FIRST_HOP_TRIPLE_RE = re.compile(
    r"<(http://dbpedia\.org/resource/[^>]+)>\s+"   # subject: literal entity URI
    r"<(http://dbpedia\.org/[^>]+)>\s+"             # predicate URI
    r"\?(\w+)\s*\."                                  # object: a variable
)


def _find_intermediate_hops(sparql: str) -> list:
    """Find first-hop triples whose object variable is later used as the
    SUBJECT of another triple -- i.e. the variable is an intermediate hop,
    not the final answer variable.

    Returns [(subject_uri, predicate_uri, variable_name), ...]
    """
    first_hop_triples = _FIRST_HOP_TRIPLE_RE.findall(sparql)
    if not first_hop_triples:
        return []

    subject_var_re = re.compile(r"\?(\w+)\s+<http://dbpedia\.org/")
    vars_used_as_subject = set(subject_var_re.findall(sparql))

    return [
        (subj, pred, var)
        for subj, pred, var in first_hop_triples
        if var in vars_used_as_subject
    ]


def _resolve_intermediate_entities(sparql: str) -> list:
    """For a two-hop (or more) query, resolve what the intermediate variable
    actually binds to by executing just the first-hop triple standalone.

    This lets the Validator probe the REAL intermediate entity (e.g. the
    country Oxford is in) instead of only ever probing the original subject
    (Oxford itself) -- the original subject-only probe can never discover a
    second-hop property that only exists on the intermediate entity.

    Returns a deduplicated list of resolved intermediate resource URIs.
    """
    hops = _find_intermediate_hops(sparql)
    resolved, seen = [], set()

    for subj, pred, var in hops:
        probe_query = f"""
SELECT DISTINCT ?{var} WHERE {{
  <{subj}> <{pred}> ?{var} .
}}
LIMIT 5
"""
        result = execute(probe_query, timeout=10)
        if result["type"] == "select":
            for row in result.get("rows", []):
                val = row.get(var, "")
                if val.startswith("http://dbpedia.org/resource/") and val not in seen:
                    seen.add(val)
                    resolved.append(val)

    return resolved


def _strip_disambiguation_suffix(uri: str):
    """Strip disambiguation suffix from a DBpedia resource URI.

    If the URI contains '_(' (e.g. Oddworld_(series), Back_to_Black_(album)),
    this is a DBpedia disambiguation pattern. The bare title without the suffix
    is often the canonical resource that actually holds the data.

    Returns the cleaned URI string if a suffix was found, None otherwise.
    """
    if "/resource/" not in uri:
        return None
    prefix, resource = uri.split("/resource/", 1)
    idx = resource.find("_(")
    if idx == -1:
        return None
    cleaned = resource[:idx]
    return f"{prefix}/resource/{cleaned}"


# ─── Main validate function ────────────────────────────────────────────────────

def validate(state: dict) -> dict:
    """Inspect the execution result and decide the next action."""
    sparql             = state.get("sparql_final", "")
    result             = state.get("exec_result", {"type": "error", "message": "no result"})
    validator_attempts = state.get("validator_attempts", 0)
    concepts           = state.get("concepts", [])

    fix, reason = needs_fix(result)

    # Rule 1: result is good
    if not fix:
        print(f"[VALIDATOR] Result is good ({_summarise(result)}). Action: PASS")
        return {**state,
                "validator_action":   "pass",
                "validator_reason":   f"good result: {_summarise(result)}",
                "probe_results":      state.get("probe_results", {}),
                "validator_attempts": validator_attempts}

    # Rule 2: max retries reached
    if validator_attempts >= MAX_VALIDATOR_RETRIES:
        print(f"[VALIDATOR] Max retries ({MAX_VALIDATOR_RETRIES}) reached. Action: GIVE_UP")
        return {**state,
                "validator_action":   "give_up",
                "validator_reason":   f"max retries reached after {validator_attempts} attempts",
                "probe_results":      state.get("probe_results", {}),
                "validator_attempts": validator_attempts}

    # Rule 3: endpoint down
    if result.get("type") == "error":
        msg = result.get("message", "").lower()
        if any(k in msg for k in ["timeout", "connection", "refused", "urlopen"]):
            print(f"[VALIDATOR] Endpoint unavailable. Action: GIVE_UP")
            return {**state,
                    "validator_action":   "give_up",
                    "validator_reason":   f"endpoint error: {result.get('message','')[:80]}",
                    "probe_results":      state.get("probe_results", {}),
                    "validator_attempts": validator_attempts}

    # Rule 4: run agentic probe and retry Query Builder
    print(f"[VALIDATOR] Result needs fix ({reason}). Running agentic probe...")
    subjects = _extract_subjects(sparql)
    original_subjects = set(subjects)  # captured before intermediates are appended below

    # Two-hop probe chaining: for multi-hop questions, also resolve and probe
    # the intermediate entity, not just the original subject. This directly
    # addresses cases where the second-hop predicate only exists on the
    # intermediate entity (e.g. Oxford -> country -> ?country -> areaTotal),
    # which subject-only probing could never discover.
    if ENABLE_TWO_HOP_PROBE_CHAINING and state.get("num_hops", 1) >= 2:
        intermediate_uris = _resolve_intermediate_entities(sparql)
        for uri in intermediate_uris:
            if uri not in subjects:
                subjects.append(uri)
                print(f"  [VALIDATOR] Resolved intermediate entity for two-hop probe: {uri.split('/')[-1]}")

    if not subjects:
        print(f"[VALIDATOR] No subjects found in SPARQL. Action: GIVE_UP")
        return {**state,
                "validator_action":   "give_up",
                "validator_reason":   "no DBpedia resource URIs found in SPARQL to probe",
                "probe_results":      state.get("probe_results", {}),
                "validator_attempts": validator_attempts + 1}

    uri_required = (
        original_subjects
        if (ENABLE_TYPE_AWARE_PROBE_FILTERING and state.get("num_hops", 1) >= 2)
        else None
    )

    if ENABLE_REVERSE_PROBING:
        object_entities = _extract_object_entities(sparql)
        subject_entities = _extract_subject_entities(sparql)
        object_only = object_entities - subject_entities

        outgoing_subjects = [s for s in subjects if s not in object_only]
        probe_results = (
            _probe_dbpedia(outgoing_subjects, concepts, uri_required_subjects=uri_required)
            if outgoing_subjects
            else {}
        )

        # Skip reverse probing on (subject, concept) pairs that already matched
        # a keyword on the outgoing side, unless the entity also appears as an object.
        skip_reverse_pairs = set()
        for subj, by_concept in probe_results.items():
            if subj in object_entities:
                continue
            for concept, props in by_concept.items():
                kws = _extract_keywords(concept)
                if kws and any(
                    any(kw in p.split("/")[-1].lower() for kw in kws) for p, _ in props
                ):
                    skip_reverse_pairs.add((subj, concept))

        reverse_targets = [
            s for s in subjects
            if s in object_entities or s in original_subjects or s not in probe_results
        ]
        allow_reverse_unfiltered = set(object_entities) | {
            s for s in outgoing_subjects if s not in probe_results
        }
        reverse_probe_results = (
            _probe_dbpedia_reverse(
                reverse_targets,
                concepts,
                allow_unfiltered=allow_reverse_unfiltered,
                skip_pairs=skip_reverse_pairs,
            )
            if reverse_targets
            else {}
        )

        # If an object-only entity returned zero incoming properties, also check
        # its outgoing side (recovers inverted direction mistakes and confirms
        # truly dead URIs before Rule 4.5).
        empty_object_only = [
            s for s in subjects if s in object_only and s not in reverse_probe_results
        ]
        if empty_object_only:
            probe_results.update(
                _probe_dbpedia(empty_object_only, concepts, uri_required_subjects=uri_required)
            )
    else:
        probe_results = _probe_dbpedia(
            subjects, concepts, uri_required_subjects=uri_required
        )
        reverse_probe_results = {}

    if not probe_results and not reverse_probe_results:
        # Rule 4.5: dead URI detection
        # If ALL subjects returned zero properties from the unfiltered probe,
        # the URI itself is likely wrong (dead resource). Check for DBpedia
        # disambiguation suffixes like _(series), _(film), _(band) etc.
        # If found, strip the suffix and retry with the cleaned URI.
        cleaned_entities = {}
        for subject in subjects:
            cleaned = _strip_disambiguation_suffix(subject)
            if cleaned:
                print(f"[VALIDATOR] Dead URI detected: {subject.split('/')[-1]}")
                print(f"[VALIDATOR] Stripped suffix -> {cleaned.split('/')[-1]}")
                linked = state.get("linked_entities", {})
                for mention, candidates in linked.items():
                    if candidates and candidates[0]["uri"] == subject:
                        cleaned_entities[mention] = [
                            {"uri": cleaned, "score": 1.0, "source": "validator_cleaned"}
                        ] + candidates[1:]

        if cleaned_entities:
            updated_linked = {**state.get("linked_entities", {}), **cleaned_entities}
            print(f"[VALIDATOR] Retrying with cleaned entity URIs. Action: RETRY_QUERY_BUILDER")
            return {**state,
                    "linked_entities":   updated_linked,
                    "probe_context":      "",
                    "probe_results":      {},
                    "validator_action":   "retry_query_builder",
                    "validator_reason":   "dead URI detected and stripped disambiguation suffix",
                    "validator_attempts": validator_attempts + 1}

        print(f"[VALIDATOR] Probe found nothing. Action: GIVE_UP")
        return {**state,
                "validator_action":   "give_up",
                "validator_reason":   "agentic probe found no matching dbp: properties",
                "probe_results":      {},
                "validator_attempts": validator_attempts + 1}

    probe_context = _format_probe_context(probe_results, reverse_probe_results)
    combined_probe_results = {
        subj: dict(by_concept) for subj, by_concept in probe_results.items()
    }
    for obj_entity, by_concept in reverse_probe_results.items():
        entry = combined_probe_results.setdefault(obj_entity, {})
        for concept, props in by_concept.items():
            entry[f"{concept} (incoming)"] = props

    n_subjects = len(combined_probe_results)
    print(f"[VALIDATOR] Probe found properties for {n_subjects} entity(ies). Action: RETRY_QUERY_BUILDER")

    return {**state,
            "validator_action":   "retry_query_builder",
            "validator_reason":   "probe found dbp: properties; retrying Query Builder with grounded context",
            "probe_results":      combined_probe_results,
            "probe_context":      probe_context,
            "validator_attempts": validator_attempts + 1}


def _summarise(result: dict) -> str:
    if result["type"] == "ask":
        return f"ASK={result['result']}"
    if result["type"] == "select":
        return f"SELECT {result['total']} rows"
    if result["type"] == "error":
        return f"ERROR: {result['message'][:60]}"
    return result["type"]
