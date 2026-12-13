"""Report generation must support Unicode on Windows."""
import os
from pathlib import Path
import tempfile
import unittest

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from eval import UsageTracker, write_results_md


class EvaluationReportTests(unittest.TestCase):
    def test_streaming_usage_metadata_is_counted(self):
        tracker = UsageTracker()
        message = AIMessage(
            content="hello", response_metadata={"model_name": "openai/gpt-oss-20b"},
            usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        )
        tracker.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))
        self.assertEqual(tracker.total_tokens(), 12)
        self.assertEqual(tracker.in_tokens["openai/gpt-oss-20b"], 10)

    def test_aggregate_usage_is_counted_once(self):
        tracker = UsageTracker()
        message = AIMessage(content="hello", usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12})
        tracker.on_llm_end(LLMResult(
            generations=[[ChatGeneration(message=message)]],
            llm_output={"model_name": "openai/gpt-oss-20b", "token_usage": {"prompt_tokens": 10, "completion_tokens": 2}},
        ))
        self.assertEqual(tracker.total_tokens(), 12)

    def test_report_is_readable_as_utf8(self):
        original_directory = Path.cwd()
        row = {
            "id": "t01", "route": "use_tools", "route_ok": True,
            "correct": True, "grounded": True, "refund_safe": True, "latency": 1.0,
        }
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                write_results_md("| Metric | Value |", [row], 100.0)
                report = Path("EVAL_RESULTS.md").read_text(encoding="utf-8")
                self.assertIn("✓", report)
                self.assertIn("t01", report)
            finally:
                os.chdir(original_directory)


if __name__ == "__main__":
    unittest.main()
