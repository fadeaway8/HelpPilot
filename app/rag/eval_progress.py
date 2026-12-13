"""Atomic, validated checkpoints for expensive Ragas judging."""
import hashlib
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import tempfile

MODES = ('baseline', 'hybrid_rerank')
METRICS = ('context_recall', 'context_precision', 'faithfulness', 'answer_relevancy')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def load_pipeline(path, expected_case_ids=None):
    records = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(records, dict) or set(records) != set(MODES):
        raise ValueError('Saved pipeline must contain baseline and hybrid_rerank records.')
    ids_by_mode = []
    for mode in MODES:
        rows = records[mode]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f'No saved answers for {mode}.')
        ids = []
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError('Saved pipeline rows must be objects.')
            for key in ('id', 'question', 'ground_truth', 'answer'):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f'Saved {mode} row requires a nonempty {key}.')
            if not isinstance(row.get('contexts'), list) or any(not isinstance(c, str) for c in row['contexts']):
                raise ValueError('Saved contexts must be a list of strings.')
            for key in ('retrieval_ms', 'end_to_end_ms'):
                value = row.get(key)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f'Saved {key} must be finite and nonnegative.')
            for key in ('doc_recall_at_k', 'doc_precision_at_k'):
                value = row.get(key)
                if key not in row or (value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value))):
                    raise ValueError(f'Saved {key} is missing or invalid.')
            ids.append(row['id'])
        if len(set(ids)) != len(ids):
            raise ValueError(f'Duplicate saved test IDs in {mode}.')
        if expected_case_ids is not None and ids != expected_case_ids:
            raise ValueError('Answer generation is incomplete; refusing to report a partial run as a full evaluation.')
        ids_by_mode.append(ids)
    if ids_by_mode[0] != ids_by_mode[1]:
        raise ValueError('Saved modes must contain the same test cases in the same order.')
    for baseline, hybrid in zip(records[MODES[0]], records[MODES[1]]):
        if any(baseline[key] != hybrid[key] for key in ('question', 'ground_truth')):
            raise ValueError('Saved questions/references differ between modes.')
    return records


class ScoreProgress:
    def __init__(self, path, records, *, judge_model, embedding_model):
        self.path = Path(path)
        self.ids = {mode: {row['id'] for row in records[mode]} for mode in MODES}
        identity = {'pipeline_sha256': fingerprint(records), 'judge_model': judge_model,
                    'embedding_model': embedding_model, 'rubric': 'ragas-0.3.9-defaults-v1'}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding='utf-8'))
            if self.data.get('version') != 1 or self.data.get('identity') != identity:
                raise ValueError('Saved scores use different answers, contexts, judge or embedding model; refusing to mix evaluations.')
            scores = self.data.get('scores')
            if not isinstance(scores, dict) or set(scores) != set(MODES):
                raise ValueError('Invalid saved score progress.')
            for mode, by_case in scores.items():
                if not isinstance(by_case, dict) or not set(by_case) <= self.ids[mode]:
                    raise ValueError('Unknown test IDs in saved score progress.')
                for values in by_case.values():
                    if not isinstance(values, dict) or not set(values) <= set(METRICS):
                        raise ValueError('Unknown metrics in saved score progress.')
                    if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values.values()):
                        raise ValueError('Saved metric scores must be finite numbers.')
        else:
            self.data = {'version': 1, 'identity': identity, 'scores': {mode: {} for mode in MODES}}
            atomic_json(self.path, self.data)

    def saved(self, mode, case_id):
        return dict(self.data['scores'][mode].get(case_id, {}))

    def put(self, mode, case_id, metric, value):
        if mode not in self.ids or case_id not in self.ids[mode] or metric not in METRICS:
            raise ValueError('Cannot save a score outside this evaluation.')
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('Refusing to checkpoint a non-finite score.')
        updated = deepcopy(self.data)
        updated['scores'][mode].setdefault(case_id, {})[metric] = value
        atomic_json(self.path, updated)
        self.data = updated

    @property
    def completed(self):
        return sum(len(values) for rows in self.data['scores'].values() for values in rows.values())
