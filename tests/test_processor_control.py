import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import processor_control
from processor_control import configure_processors


class ProcessorControlTests(unittest.TestCase):
    def setUp(self):
        self.previous_processors = processor_control._configured_processors
        self.previous_limiter = processor_control._threadpool_limiter
        self.previous_torch_processors = processor_control._torch_interop_processors
        processor_control._configured_processors = None
        processor_control._threadpool_limiter = None
        processor_control._torch_interop_processors = None
        self.threadpool_limits = Mock()
        self.threadpool_patch = patch.dict(
            sys.modules,
            {"threadpoolctl": SimpleNamespace(threadpool_limits=self.threadpool_limits)},
        )
        self.threadpool_patch.start()
        self.addCleanup(self.threadpool_patch.stop)

    def tearDown(self):
        processor_control._configured_processors = self.previous_processors
        processor_control._threadpool_limiter = self.previous_limiter
        processor_control._torch_interop_processors = self.previous_torch_processors

    def test_sets_all_supported_thread_and_joblib_limits(self):
        names = (
            "OMP_NUM_THREADS",
            "OMP_THREAD_LIMIT",
            "OPENBLAS_NUM_THREADS",
            "GOTO_NUM_THREADS",
            "MKL_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "NUMEXPR_MAX_THREADS",
            "TBB_NUM_THREADS",
            "LOKY_MAX_CPU_COUNT",
        )
        original = {name: os.environ.get(name) for name in names}
        try:
            configure_processors(12)
            self.assertTrue(all(os.environ[name] == "12" for name in names))
        finally:
            for name, value in original.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def test_rejects_nonpositive_or_noninteger_limits(self):
        for value in (0, -1, True, 1.5, "12"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                configure_processors(value)

    def test_applies_limit_to_loaded_threadpool_runtime(self):
        configure_processors(11)
        self.threadpool_limits.assert_called_once_with(limits=11)

    def test_rejects_changing_limit_after_torch_interop_initialization(self):
        torch = SimpleNamespace(set_num_threads=Mock(), set_num_interop_threads=Mock())
        with patch.dict(sys.modules, {"torch": torch}):
            configure_processors(12)
            with self.assertRaisesRegex(RuntimeError, "separate process"):
                configure_processors(8)
        torch.set_num_interop_threads.assert_called_once_with(12)


if __name__ == "__main__":
    unittest.main()
