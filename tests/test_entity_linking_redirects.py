import unittest

from src.entity_linking import RedisEntityLinking


class _Redirects:
    def __init__(self, mapping):
        self.mapping = mapping

    def get(self, key):
        return self.mapping.get(key)


def _linker(mapping):
    # Skip __init__, which connects to Redis.
    linker = RedisEntityLinking.__new__(RedisEntityLinking)
    linker.redis_redir = _Redirects(mapping)
    return linker


class CalculateRedirectTests(unittest.TestCase):
    def test_follows_a_redirect_chain(self):
        linker = _linker({"Foo_(film)": "Foo_(movie)", "Foo_(movie)": "Foo_(2001_film)"})
        self.assertEqual(linker.calculate_redirect("Foo_(film)"), "Foo_(2001_film)")

    def test_no_redirect_returns_the_entity(self):
        self.assertEqual(_linker({}).calculate_redirect("Foo"), "Foo")
        self.assertEqual(_linker({}).calculate_redirect(b"Foo"), "Foo")

    def test_redirect_loop_terminates(self):
        linker = _linker({"A": "B", "B": "A"})
        self.assertEqual(linker.calculate_redirect("A"), "B")

    def test_self_redirect_terminates(self):
        self.assertEqual(_linker({"A": "A"}).calculate_redirect("A"), "A")


if __name__ == "__main__":
    unittest.main()
