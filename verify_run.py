import csv, json, os, subprocess, sys
from pathlib import Path

os.chdir(Path(__file__).parent)
before = set(Path('runs').glob('*/summary.csv'))
subprocess.run([sys.executable, '-I', 'run.py'], check=True,
               env={k:v for k,v in os.environ.items() if k not in ('N','MODEL')})
summary, = set(Path('runs').glob('*/summary.csv')) - before
cases = json.loads(Path('cases.json').read_text())['tests']
rows = [json.loads(line) for line in summary.with_name('trace.jsonl').read_text().splitlines()]
reports = list(csv.DictReader(summary.read_text().splitlines()))
assert len(reports) == 4 and len({r['method'] for r in reports}) == 4
for report in reports:
    group = [r for r in rows if r['method'] == report['method'] and r['phase'] == 'query']
    assert [r['question'] for r in group] == [q for q, _, _ in cases]
    assert sum(r['passed'] for r in group) == int(report['verified'])
    for key, column in [('input','input'), ('output','output'), ('embed','embedding')]:
        assert sum(c.get(key,0) for r in group for c in r['calls']) == int(report[column])
    assert int(report['input']) > 0 and int(report['output']) > 0
print('Verified all question sets, scores and token totals:', summary)
