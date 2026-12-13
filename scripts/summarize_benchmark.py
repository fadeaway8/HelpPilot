"""Summarize endpoint QPS without counting synthetic TTFT samples twice."""
import argparse
import csv
from pathlib import Path


def summarize(path, mode, users):
    with Path(path).open(encoding='utf-8-sig', newline='') as source:
        rows = list(csv.DictReader(source))
    endpoints = [row for row in rows if row['Type'] == 'POST']
    if not endpoints or not sum(int(row['Request Count']) for row in endpoints):
        raise ValueError('No endpoint requests in the CSV')
    lines = [f'# HelpPilot benchmark ({mode})', '', f'Configured users: {users}; source: `{Path(path).name}`.', '',
             'QPS includes only POST requests; TTFT is a separate metric. Full stream duration includes consumption.', '',
             '| Metric | Requests | Failures | RPS | P50 ms | P95 ms |',
             '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        if row['Type'] not in ('POST', 'SSE_METRIC'):
            continue
        lines.append(f"| {row['Name']} | {row['Request Count']} | {row['Failure Count']} | "
                     f"{float(row['Requests/s']):.2f} | {row['50%']} | {row['95%']} |")
    lines += ['', f"Endpoint QPS: {sum(float(row['Requests/s']) for row in endpoints):.2f}.", '',
              'Refund safety requires the fixture verifier and SQL ledger; HTTP 409 alone is insufficient.',
              'Five hot tickets test contention after five decisions; their RPS is not sustained new-refund throughput.',
              'Record server settings, hardware, duration and dependency versions alongside this report.']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv')
    parser.add_argument('--mode', choices=('mock', 'real'), required=True)
    parser.add_argument('--users', type=int, required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    report = summarize(args.csv, args.mode, args.users)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
