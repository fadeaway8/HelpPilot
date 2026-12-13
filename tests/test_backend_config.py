import asyncio
import unittest

from app.core.config import BackendSettings
from app.core.persistence import selector_loop_factory


class BackendConfigTests(unittest.TestCase):
    def test_uvicorn_loop_factory_returns_a_loop_instance(self):
        loop = selector_loop_factory()
        try:
            self.assertIsInstance(loop, asyncio.AbstractEventLoop)
        finally:
            loop.close()

    def test_checkpoint_backend_follows_database_uri(self):
        self.assertEqual(BackendSettings(db_uri="").checkpoint_backend, "sqlite")
        self.assertEqual(BackendSettings(db_uri="postgresql://localhost/test").checkpoint_backend, "postgres")

    def test_invalid_database_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            BackendSettings(db_uri="https://example.com")
        with self.assertRaises(ValueError):
            BackendSettings(db_uri="", pool_max_size=0)
        with self.assertRaises(ValueError):
            BackendSettings(db_uri='postgresql://localhost/test', pool_max_size=1)
        with self.assertRaises(ValueError):
            BackendSettings(db_uri='', redis_url='http://localhost:6379')
        with self.assertRaises(ValueError):
            BackendSettings(db_uri='', refund_max_retries=0)
        with self.assertRaises(ValueError):
            BackendSettings(db_uri='', refund_attempt_timeout=120, refund_lease_seconds=60)
        with self.assertRaises(ValueError):
            BackendSettings(db_uri='', refund_sweep_interval=float('nan'))


if __name__ == "__main__":
    unittest.main()
