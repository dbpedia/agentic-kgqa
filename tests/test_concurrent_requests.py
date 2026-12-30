import asyncio
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import httpx

from src import api, schema_introspector


class SlowAgent:
    def answer(self, question, model=None):
        time.sleep(1)
        return "SELECT 1"


class ConcurrentRequestTests(unittest.TestCase):
    def _order_of_responses(self, answer_url):
        finished = []

        async def get(client, url, delay=0):
            await asyncio.sleep(delay)
            response = await client.get(url)
            self.assertEqual(response.status_code, 200)
            finished.append(url)

        async def main():
            transport = httpx.ASGITransport(app=api.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                await asyncio.gather(get(client, answer_url), get(client, "/models", 0.1))

        with patch.object(api, "agent", SlowAgent()):
            asyncio.run(main())
        return finished

    def test_other_requests_are_served_while_a_question_runs(self):
        query = f"answer?question=q&dataset={api.KNOWN_DATASETS[0]}"
        for url in (f"/{query}", f"/m/{next(iter(api.MODEL_SLUGS))}/{query}"):
            with self.subTest(url=url):
                self.assertEqual(self._order_of_responses(url), ["/models", url])

    def test_owl_file_is_loaded_once_and_completely(self):
        loads = []

        class SlowGraph:
            ready = False

            def parse(self, *args, **kwargs):
                loads.append(threading.get_ident())
                time.sleep(0.2)
                self.ready = True

        def load(_):
            schema_introspector._load_owl()
            return schema_introspector._owl_graph.ready

        with patch.object(schema_introspector, "_owl_graph", None), patch.object(
            schema_introspector.rdflib, "Graph", SlowGraph
        ), ThreadPoolExecutor(3) as pool:
            self.assertEqual(list(pool.map(load, range(3))), [True] * 3)

        self.assertEqual(len(loads), 1)


if __name__ == "__main__":
    unittest.main()
