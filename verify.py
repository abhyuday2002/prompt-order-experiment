"""Verify the 320 original research files and run five offline checks."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def restore_features():
    """Reassemble the two identical projection arrays without replacing existing files."""
    paths = [ROOT / 'experiments' / name / 'projections.npz'
             for name in ('06_beyond_reversal', '08_transformers')]
    parts = [ROOT / 'data' / f'projections.npz.part-{i:02d}' for i in range(3)]
    payload = b''.join(part.read_bytes() for part in parts)
    with (ROOT / 'data' / 'FILE_INDEX.csv').open(encoding='utf-8', newline='') as f:
        expected = {row['sha256'] for row in csv.DictReader(f)
                    if row['repository_path'].endswith('/projections.npz')}
    if expected != {hashlib.sha256(payload).hexdigest()}:
        raise ValueError('Projection parts do not match the original data')
    for path in paths:
        if not path.exists():
            with path.open('xb') as stream:
                stream.write(payload)
            print('Restored', path.relative_to(ROOT))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hashes-only', action='store_true', help='Skip scientific checks')
    args = parser.parse_args()
    restore_features()
    with (ROOT / 'data' / 'FILE_INDEX.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(set(row['repository_path'] for row in rows)) != 320:
        raise ValueError('Expected 320 source files')
    for row in rows:
        path = ROOT / row['repository_path']
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        if digest != row['sha256']:
            raise ValueError(f'File differs from original snapshot: {path}')
    print('Verified 320 original source files.', flush=True)
    if args.hashes_only:
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    for folder, script in [('05_four_passes', 'verify.py'),
                           ('06_beyond_reversal', 'verify.py'),
                           ('08_transformers', 'verify.py'),
                           ('07_order_pilot', 'study.py'),
                           ('07_order_pilot', 'pilot.py')]:
        print(f'Checking {folder}/{script}', flush=True)
        subprocess.run([sys.executable, script], cwd=ROOT/'experiments'/folder,
                       check=True, env=env)
    print('All five offline checks passed.')

if __name__ == '__main__':
    main()
