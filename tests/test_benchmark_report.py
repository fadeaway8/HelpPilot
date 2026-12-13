import csv
from pathlib import Path
import tempfile
import unittest

from scripts.summarize_benchmark import summarize


class BenchmarkReportTests(unittest.TestCase):
    def write_csv(self, rows):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        path = Path(directory) / 'stats.csv'
        with path.open('w', encoding='utf-8', newline='') as target:
            writer = csv.DictWriter(target, fieldnames=['Type', 'Name', 'Request Count', 'Failure Count',
                                                       'Requests/s', '50%', '95%'])
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_ttft_and_aggregate_rows_do_not_double_endpoint_qps(self):
        def row(kind, name, rps):
            return {'Type': kind, 'Name': name, 'Request Count': 100, 'Failure Count': 0,
                    'Requests/s': rps, '50%': 200, '95%': 300}
        path = self.write_csv([row('POST', '/chat', 10), row('SSE_METRIC', 'TTFT', 10),
                               row('', 'Aggregated', 20)])
        report = summarize(path, 'mock', 100)
        self.assertIn('Endpoint QPS: 10.00', report)
        self.assertIn('| TTFT |', report)
        self.assertNotIn('| Aggregated |', report)

    def test_empty_run_cannot_be_reported_as_valid_measurement(self):
        path = self.write_csv([])
        with self.assertRaisesRegex(ValueError, 'No endpoint requests'):
            summarize(path, 'real', 5)


if __name__ == '__main__':
    unittest.main()
