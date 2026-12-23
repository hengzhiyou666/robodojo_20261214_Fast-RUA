"""Run in the local model-server environment. These checks do not need CUDA."""
import unittest
from unittest.mock import Mock, patch

from managed_serve import release_idle_cache


class CacheTests(unittest.TestCase):
    def test_no_cuda_or_small_cache(self):
        cuda = Mock()
        cuda.is_initialized.return_value = False
        release_idle_cache(cuda)
        cuda.memory_reserved.assert_not_called()
        cuda.is_initialized.return_value = True
        cuda.memory_reserved.return_value = 9011 << 20
        cuda.memory_allocated.return_value = 8500 << 20
        release_idle_cache(cuda)
        cuda.empty_cache.assert_not_called()

    def test_threshold_is_for_idle_blocks_only(self):
        cuda = Mock()
        cuda.memory_reserved.side_effect = [9012 << 20, 8500 << 20]
        cuda.memory_allocated.return_value = 8500 << 20
        with patch("builtins.print") as event:
            release_idle_cache(cuda)
        cuda.empty_cache.assert_called_once_with()
        self.assertIn("9012 -> 8500", event.call_args.args[0])
