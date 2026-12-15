import sys
import types
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest import mock

import src.evaluate as evaluate


class _Stop(Exception):
    pass


class _NoRedis:
    def __init__(self):
        raise ConnectionError("no redis in tests")


def _loaded_benchmark(name):
    """Call evaluate_pipeline and return the name it passed to load_benchmark."""
    agent = types.ModuleType("src.agent")
    agent.KGQAAgent = object
    agent.build_graph = lambda **kwargs: object()
    entity_linking = types.ModuleType("src.entity_linking")
    entity_linking.RedisEntityLinking = _NoRedis
    load = mock.Mock(side_effect=_Stop)
    with mock.patch.dict(sys.modules, {"src.agent": agent, "src.entity_linking": entity_linking}), \
            mock.patch.object(evaluate, "load_benchmark", load), \
            redirect_stdout(StringIO()):
        try:
            evaluate.evaluate_pipeline(n=1, model="m", benchmark=name)
        except _Stop:
            pass
    return load.call_args.args[0]


class BenchmarkNameTests(unittest.TestCase):
    def test_uppercase_name_runs_that_benchmark(self):
        self.assertEqual(_loaded_benchmark("DB26"), "db26")
        self.assertEqual(_loaded_benchmark(" Db25 "), "db25")

    def test_unknown_name_is_rejected_instead_of_running_db25(self):
        with self.assertRaises(ValueError):
            _loaded_benchmark("db-26")


if __name__ == "__main__":
    unittest.main()
