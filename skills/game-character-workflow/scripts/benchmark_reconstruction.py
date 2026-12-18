#!/usr/bin/env python3
"""Plan or run serial, isolated image-to-3D comparisons from a JSON suite."""
from __future__ import annotations
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

from reconstruction_backends import BACKENDS, digest, effective_settings, platform_blocker, safe_id, write_json


SCRIPT = Path(__file__).with_name('run_reconstruction_backend.py')


def resolve(base, path):
    p = Path(path).expanduser()
    return (base / p).resolve() if not p.is_absolute() else p.resolve()


def load_suite(path):
    suite = json.loads(path.read_text())
    if suite.get('version') != 1:
        raise ValueError('Suite version must be 1')
    if suite.get('track', 'geometry') not in ('geometry', 'native-pbr'):
        raise ValueError('Unknown benchmark track')
    if not suite.get('backends') or not suite.get('cases'):
        raise ValueError('Provide nonempty backends and cases')
    seeds = suite.get('seeds', [42])
    if not seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError('seeds must be integers in [0, 2**32)')
    if len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate seeds; use repetitions for repeated measurements')
    repetitions = suite.get('repetitions', 1)
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError('repetitions must be a positive integer')
    timeout = suite.get('timeout_seconds', 3600)
    if not isinstance(timeout, (int, float)) or not 0 < timeout <= 86400:
        raise ValueError('timeout_seconds must be in (0, 86400]')
    ids = set()
    for case in suite['cases']:
        safe_id(case['id'])
        if case['id'] in ids:
            raise ValueError('Duplicate case id')
        ids.add(case['id'])
        if not case.get('category') or not case.get('reference_provenance'):
            raise ValueError('Each case needs category and reference_provenance (observed / inferred details)')
        if 'front' not in case.get('inputs', {}) or set(case['inputs']) - {'front','left','right','back'}:
            raise ValueError('Each case needs front input; optional left/right/back only')
    ids = set()
    for backend in suite['backends']:
        name = backend['id']
        if name not in BACKENDS or name in ids:
            raise ValueError(f'Unknown or duplicate backend: {name}')
        ids.add(name)
        effective_settings(name, backend.get('settings', {}))
        if backend.get('device', 'auto') not in ('auto', 'mps', 'cpu', 'cuda', 'mlx'):
            raise ValueError('Unknown device')
        if not backend.get('tool_home'):
            raise ValueError('Each backend needs an explicit tool_home')
    return suite


def plan_jobs(suite, base, output, lock_home, check_inputs=True):
    jobs = []
    track = suite.get('track', 'geometry')
    for case, backend, seed, repeat in itertools.product(suite['cases'], suite['backends'],
                                                        suite.get('seeds', [42]),
                                                        range(suite.get('repetitions', 1))):
        name = backend['id']
        spec = BACKENDS[name]
        required = ('front','left','right','back') if spec['input_mode'] == 'multiview' else ('front',)
        reason = None
        if track not in spec['tracks']:
            reason = f'{name} does not implement {track}; no substitute texture projection'
        elif any(view not in case['inputs'] for view in required):
            reason = f'{name} requires inputs {required}'
        inputs = {key: str(resolve(base, case['inputs'][key])) for key in required if key in case['inputs']}
        hashes = {}
        if check_inputs:
            for key, path in inputs.items():
                if not Path(path).is_file():
                    raise ValueError(f'Missing {case["id"]} input: {path}')
                hashes[key] = digest(path)
        device = backend.get('device', 'auto')
        reason = reason or platform_blocker(name, device)
        job_id = f'{case["id"]}__{name}__s{seed}__r{repeat}'
        jobs.append({'id': job_id, 'case': case['id'], 'category': case['category'],
                     'reference_provenance': case['reference_provenance'],
                     'backend': name, 'track': track, 'seed': seed, 'repeat': repeat,
                     'input_mode': spec['input_mode'], 'inputs': inputs, 'input_sha256': hashes,
                     'tool_home': str(resolve(base, backend['tool_home'])), 'device': device,
                     'settings': effective_settings(name, backend.get('settings', {})),
                     'output': str(output / job_id), 'lock_home': str(lock_home), 'blocked_reason': reason})
    return jobs


def run_job(job, timeout):
    output = Path(job['output'])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'job.json', job)
    python = Path(job['tool_home']) / 'venv/bin/python'
    if job['blocked_reason'] or not python.exists():
        result = {'status': 'blocked', 'error': job['blocked_reason'] or f'Backend not installed: {python}', 'job': job}
        write_json(output / 'run.json', result)
        return result
    start = time.monotonic()
    with (output / 'worker.log').open('w') as log:
        process = subprocess.Popen([str(python), str(SCRIPT), '--job', str(output / 'job.json')],
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            returncode = process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            result = {'status': 'timeout' if isinstance(error, subprocess.TimeoutExpired) else 'interrupted',
                      'error': type(error).__name__, 'job': job, 'wall_seconds': time.monotonic()-start}
            write_json(output / 'run.json', result)
            if isinstance(error, KeyboardInterrupt):
                raise
            return result
    if (output / 'run.json').exists():
        result = json.loads((output / 'run.json').read_text())
        if returncode and result.get('status') == 'complete':
            result.update(status='failed', error=f'Worker exited with {returncode} after writing completion')
    else:
        result = {'status': 'failed', 'error': f'Worker exited {returncode} without run report', 'job': job}
    result['worker_returncode'] = returncode
    write_json(output / 'run.json', result)
    return result


def summarize(results):
    groups = {}
    for result in results:
        job = result['job']
        # Never combine single-image and multiview input advantages, runtimes or timing scopes.
        key = (job['category'], job['backend'], job['input_mode'], job['track'],
               json.dumps(job['settings'], sort_keys=True))
        groups.setdefault(key, []).append(result)
    summary = []
    for key, group in groups.items():
        complete = [r for r in group if r['status'] == 'complete']
        summary.append({'category': key[0], 'backend': key[1], 'input_mode': key[2], 'track': key[3],
                        'settings': json.loads(key[4]),
                        'measurement_scopes': sorted({r.get('measurement_scope', 'unknown') for r in complete}),
                        'attempts': len(group), 'completed': len(complete),
                        'statuses': {status: sum(r['status']==status for r in group) for status in sorted({r['status'] for r in group})},
                        'median_active_seconds': statistics.median(r['active_seconds'] for r in complete) if complete else None,
                        'median_triangles': statistics.median(r['raw_mesh']['triangles'] for r in complete) if complete else None,
                        'visual_quality': 'unrated', 'recommendation': None})
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--lock-home', type=Path, default=Path('~/.toolchains/character-reconstruction'))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='Run inference. Default only writes a plan.')
    mode.add_argument('--preflight', action='store_true', help='Plan without requiring case image files; never runs inference')
    args = p.parse_args()
    suite_path = args.suite.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        p.error('Use a new --output directory; previous results are never overwritten')
    try:
        suite = load_suite(suite_path)
        jobs = plan_jobs(suite, suite_path.parent, output, args.lock_home.expanduser().resolve(),
                         check_inputs=not args.preflight)
    except (ValueError, KeyError) as error:
        p.error(str(error))
    output.mkdir(parents=True)
    write_json(output / 'plan.json', {'suite_sha256': digest(suite_path), 'suite': suite,
                                      'runner_sha256': digest(__file__), 'jobs': jobs,
                                      'execution': args.execute, 'input_files_verified': not args.preflight})
    if not args.execute:
        print(f'Planned {len(jobs)} jobs; no inference. {output / "plan.json"}')
        return
    # Verify a shared, already masked RGBA input rather than comparing different segmentation models.
    # Each worker checks hashes again before inference. No input generation is done by the benchmark.
    results = []
    try:
        for index, job in enumerate(jobs):
            print(f'[{index+1}/{len(jobs)}] {job["id"]}', flush=True)
            result = run_job(job, suite.get('timeout_seconds', 3600))
            results.append(result)
            write_json(output / 'results.json', results)
            print(f'  {result["status"]}', flush=True)
    finally:
        write_json(output / 'summary.json', summarize(results))
        with (output / 'results.csv').open('w', newline='') as stream:
            columns = ['case','category','backend','input_mode','track','seed','repeat','status',
                       'active_seconds','generation_seconds','measurement_scope','triangles','error']
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for result in results:
                row = {key: result['job'].get(key) for key in columns}
                row.update({key: result.get(key) for key in ('status','active_seconds','generation_seconds','measurement_scope','error')})
                row['triangles'] = result.get('raw_mesh', {}).get('triangles')
                writer.writerow(row)
    if any(r['status'] != 'complete' for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
