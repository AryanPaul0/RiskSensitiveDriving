"""Check the saved model identities and recompute the results table from the drives."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / 'results' / 'final_study'
sys.path.insert(0, str(STUDY / 'source'))
from driving_rl.extended.training import load_policy
from driving_rl.extended.evaluation import summarize


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    torch.set_num_threads(1)
    protocol = read(STUDY / 'protocol.json')
    seal = digest(STUDY / 'protocol.json')
    registry = read(ROOT / 'results/scenario_usage.json')
    require(any(r['sha256'] == seal for r in registry['reserved_final_blocks']), 'Protocol changed')
    expected = {(d, i) for d in (1.0, 2.0, 2.5) for i in range(20501, 20601)}
    checked = set()
    groups = {}
    for job in protocol['jobs']:
        run = f"{job['name']}_seed{job['training_seed']}"
        checkpoint = STUDY / 'models' / run / 'final.pt'
        require(digest(checkpoint) == job['sha256'], f'Checkpoint hash differs for {run}')
        if run not in checked:
            model, saved = load_policy(checkpoint)
            require(saved['step'] == 300000 and saved['config']['name'] == job['name']
                    and saved['config']['seed'] == job['training_seed'], run)
            action = model.act(np.zeros(40, dtype=np.float32), training=False)
            require(0 <= action < 5, f'Invalid action for {run}')
            checked.add(run)
        key = job['name'] + '/' + job['selector']
        filename = f"{job['name']}_{job['selector']}_seed{job['training_seed']}.json"
        data = read(STUDY / 'evaluation' / filename)
        require(data['provenance'] == dict(job, protocol_sha256=seal), filename)
        drives = data['episodes']
        require(len(drives) == 300 and {(r['density'], r['seed']) for r in drives} == expected, filename)
        for drive in drives:
            groups.setdefault((key, drive['density']), []).append(drive)
    require(len(checked) == 30 and len(groups) == 51, 'Missing models or evaluations')
    with (STUDY / 'report/results.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 51, 'Missing table rows')
    print('Density 1.0                     Collisions    Speed (m/s)    Distance (m)')
    for row in rows:
        key, density = row['key'], float(row['density'])
        drives = groups.pop((key, density))
        require(len(drives) == 300, key)
        stats = summarize(drives)[0]
        for field in ['crash_rate', 'mean_return', 'mean_speed_m_s', 'mean_distance_m']:
            require(abs(stats[field] - float(row[field])) < 1e-8, f'{key} {density} {field}')
        if density == 1:
            print(f"{key:30} {sum(r['crashed'] for r in drives):4}/300"
                  f" {stats['mean_speed_m_s']:13.2f} {stats['mean_distance_m']:14.1f}")
    print('Verified 30 final models, 15,300 evaluation drives and 51 table rows.')


if __name__ == '__main__':
    main()
