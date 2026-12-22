#!/usr/bin/env python3

import itertools
import os
import redis
import pandas as pd
import time
from typing import List, Dict


class RedisEntityLinking:
    
    def __init__(self, host=None, port=None, password=None):
        self.host = host or os.environ.get('NEF_REDIS_HOST')
        self.port = port or os.environ.get('NEF_REDIS_PORT', 6379)
        self.password = password or os.environ.get('NEF_REDIS_PASSWORD')
        self.redis_forms = redis.Redis(host=self.host, port=self.port, password=self.password, db=0, decode_responses=True)
        self.redis_redir = redis.Redis(host=self.host, port=self.port, password=self.password, db=1, decode_responses=True)
        
        # Test connection
        try:
            if self.redis_forms.ping() and self.redis_redir.ping():
                print("Connected to Redis server successfully!")
                print(f"Surface forms DB size: {self.redis_forms.dbsize()}")
                print(f"Redirects DB size: {self.redis_redir.dbsize()}")
            else:
                print("Could not connect to Redis")
                raise ConnectionError("Redis connection failed")
        except Exception as e:
            print(f"Redis connection error: {e}")
            raise
    
    def calculate_redirect(self, source):
        result = self.redis_redir.get(source)
        if result is None:
            return source if isinstance(source, str) else source.decode('utf-8')
        return self.calculate_redirect(result)
    
    def query(self, surface_form):
        raw = self.redis_forms.hgetall(surface_form)
        if len(raw) == 0:
            return pd.DataFrame(columns=['entity', 'support', 'score'])
        
        out = []
        for label, score in raw.items():
            out.append({'entity': label, 'support': int(score)})
        df_all = pd.DataFrame(out)
        df_all['score'] = df_all['support'] / df_all['support'].max()
        
        return df_all.sort_values(by='score', ascending=False).reset_index(drop=True)
    
    # Unicode punctuation equivalence groups for fallback lookups
    _PUNCT_GROUPS = [
        ('-', '\u2013', '\u2014'),  # hyphen, en dash, em dash
        ("'", '\u2019'),            # ASCII apostrophe, right single quote
    ]
    _MAX_FALLBACK_CANDIDATES = 16

    def _generate_fallback_candidates(self, term, max_candidates=None):
        """Generate bounded, deduplicated Unicode punctuation variants, original first."""
        limit = int(max_candidates) if max_candidates else self._MAX_FALLBACK_CANDIDATES
        seen = {term}
        candidates = [term]
        if len(candidates) >= limit:
            return candidates

        active_groups = [g for g in self._PUNCT_GROUPS if any(ch in term for ch in g)]
        if not active_groups:
            return candidates

        def _add(cand):
            if len(candidates) >= limit:
                return False
            if cand not in seen:
                seen.add(cand)
                candidates.append(cand)
            return len(candidates) < limit

        # Tier 1: uniform per-group substitutions (handles arbitrary-length strings in <= 6 tries)
        char_to_group = {
            ch: g_idx
            for g_idx, group in enumerate(active_groups)
            for ch in group
        }
        for combo in itertools.product(*active_groups):
            candidate = "".join(
                combo[char_to_group[ch]] if ch in char_to_group else ch
                for ch in term
            )
            if not _add(candidate):
                return candidates

        # Tier 1b: substitute one group at a time, leaving other groups' original punctuation intact
        for group in active_groups:
            for alt in group:
                candidate = "".join(alt if ch in group else ch for ch in term)
                if not _add(candidate):
                    return candidates

        # Tier 2: per-occurrence mixed punctuation substitutions in BFS order (fewest edits first).
        # Pass 2a avoids downgrading existing Unicode punctuation back to ASCII so mixed
        # ASCII->Unicode combinations (e.g. "A - B – C's" -> "A – B — C’s") fit well within 16.
        group_map = {ch: g for g in self._PUNCT_GROUPS for ch in g}
        positions_no_downgrade = [
            (idx, [alt for alt in group_map[ch] if alt != ch and not (ch != group_map[ch][0] and alt == group_map[ch][0])])
            for idx, ch in enumerate(term)
            if ch in group_map
        ]
        positions_all = [
            (idx, [alt for alt in group_map[ch] if alt != ch])
            for idx, ch in enumerate(term)
            if ch in group_map
        ]
        for positions in (positions_no_downgrade, positions_all):
            active_pos = [(idx, alts) for idx, alts in positions if alts]
            if len(active_pos) <= 1:
                continue
            base_chars = list(term)
            for num_edits in range(1, len(active_pos) + 1):
                for chosen_pos in itertools.combinations(range(len(active_pos)), num_edits):
                    alt_lists = [active_pos[p][1] for p in chosen_pos]
                    for alts in itertools.product(*alt_lists):
                        chars = base_chars.copy()
                        for p, alt_ch in zip(chosen_pos, alts):
                            chars[active_pos[p][0]] = alt_ch
                        if not _add("".join(chars)):
                            return candidates

        return candidates

    def _query_with_fallbacks(self, term):
        """Query with bounded, combined Unicode character variant fallbacks."""
        df = pd.DataFrame(columns=['entity', 'support', 'score'])
        for candidate in self._generate_fallback_candidates(term):
            df = self.query(candidate)
            if len(df) > 0:
                return df
        return df

    def lookup(self, term, top_k=5, thr=0.01):
        df_temp = self._query_with_fallbacks(term)
        if len(df_temp) == 0:
            return pd.DataFrame(columns=['entity', 'support', 'score'])
        
        df_temp['entity'] = df_temp['entity'].apply(lambda x: self.calculate_redirect(x))
        df_final = df_temp.groupby('entity').sum()[['support']]
        df_final['score'] = df_final['support'] / df_final['support'].max()
        
        return df_final[df_final['score'] >= thr].sort_values(by='score', ascending=False)[:top_k]


def test_redis_entity_linking():
    print("Redis Entity Linking Test")
    print("=" * 50)
    
    # Initialize Redis entity linking
    try:
        redis_el = RedisEntityLinking()
    except Exception as e:
        print(f"Failed to initialize Redis: {e}")
        return
    
    # Test entities
    test_entities = [
        "Barack Obama",
        "Apple",
        "Tesla",
        "Paris",
        "Python",
        "United States",
        "Cambridge",
        "Meta",
        "Amazon",
        "Microsoft"
    ]
    
    print(f"\n Testing {len(test_entities)} entities...")
    print("=" * 50)
    
    results = []
    start_time = time.time()
    
    for i, entity in enumerate(test_entities, 1):
        print(f"\n{i}. Testing: '{entity}'")
        
        try:
            # Test basic query
            query_results = redis_el.query(entity)
            print(f"   Query results: {len(query_results)} entities found")
            
            # Test lookup with redirects
            lookup_results = redis_el.lookup(entity, top_k=3, thr=0.01)
            print(f"   Lookup results: {len(lookup_results)} entities after redirects")
            
            if len(lookup_results) > 0:
                top_result = lookup_results.iloc[0]
                print(f"   Top result: {top_result.name} (score: {top_result['score']:.3f}, support: {top_result['support']})")
                
                results.append({
                    'mention': entity,
                    'redis_entity': top_result.name,
                    'redis_score': top_result['score'],
                    'redis_support': top_result['support'],
                    'redis_count': len(lookup_results),
                    'query_count': len(query_results)
                })
            else:
                print(f"   No results found")
                results.append({
                    'mention': entity,
                    'redis_entity': 'No results',
                    'redis_score': 0.0,
                    'redis_support': 0,
                    'redis_count': 0,
                    'query_count': len(query_results)
                })
                
        except Exception as e:
            print(f"   Error: {e}")
            results.append({
                'mention': entity,
                'redis_entity': f'Error: {str(e)[:50]}',
                'redis_score': 0.0,
                'redis_support': 0,
                'redis_count': 0,
                'query_count': 0
            })
    
    end_time = time.time()
    print(f"\n⏱Total processing time: {end_time - start_time:.2f} seconds")
    
    results_df = pd.DataFrame(results)
    
  
    results_df.to_csv('redis_entity_linking_results.csv', index=False)
    print(f"\nResults saved to: redis_entity_linking_results.csv")
    
   
    print(f"\nSummary:")
    print(f"Successful lookups: {len(results_df[results_df['redis_entity'] != 'No results'])}")
    print(f"Failed lookups: {len(results_df[results_df['redis_entity'] == 'No results'])}")
    print(f" Average entities per query: {results_df['query_count'].mean():.1f}")
    print(f" Average entities after redirects: {results_df['redis_count'].mean():.1f}")
    

    print(f"\nTop Results:")
    successful_results = results_df[results_df['redis_entity'] != 'No results'].sort_values('redis_score', ascending=False)
    for _, row in successful_results.head(5).iterrows():
        print(f"  '{row['mention']}' → {row['redis_entity']} (score: {row['redis_score']:.3f})")
    
    print(f"\nRedis entity linking test completed!")


if __name__ == "__main__":
    test_redis_entity_linking() 