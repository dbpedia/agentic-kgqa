import os
import unittest
from unittest import mock

from src.entity_linking import RedisEntityLinking


class RedisNotConfiguredTests(unittest.TestCase):
    def test_unset_host_raises_value_error_without_connecting(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("NEF_REDIS_HOST", None)
            with mock.patch("src.entity_linking.redis.Redis") as redis_cls:
                with self.assertRaisesRegex(ValueError, "NEF_REDIS_HOST unset"):
                    RedisEntityLinking()
                redis_cls.assert_not_called()

    def test_empty_host_raises_value_error(self):
        with mock.patch.dict(os.environ, {"NEF_REDIS_HOST": ""}):
            with self.assertRaisesRegex(ValueError, "NEF_REDIS_HOST unset"):
                RedisEntityLinking()

    def test_configured_but_unreachable_host_is_not_a_value_error(self):
        with mock.patch.dict(os.environ, {"NEF_REDIS_HOST": "127.0.0.1", "NEF_REDIS_PORT": "1"}):
            with self.assertRaises(Exception) as ctx:
                RedisEntityLinking()
            self.assertNotIsInstance(ctx.exception, ValueError)
