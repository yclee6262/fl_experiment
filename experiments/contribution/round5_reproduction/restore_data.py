"""Restore the thesis-v6 DATA layout from a trusted checksum, never execute a ZIP member."""
import argparse
import csv
import hashlib
import io
import re
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MAPPING = 'c4e6a9e7578e7fba3931861e1fcea90d0aa75982e8dea382d4bfbbe31bc88591'
SUPPORT = ('restore.tsv', 'withheld.tsv', 'matrix.tsv', 'offline-reference.tsv',
           'v6-cells.tsv', 'v6-figures.tsv', 'corrigenda/inputs.sha256')
TOOLS = ('tables.py', 'plots.py', 'verify.py', 'offline_v6.py', 'extra_jobs.py',
         'roles.py', 'extended.py', 'diagnostic_replay.py', 'check_outputs.py')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def store(root, rel, data):
    p = Path(rel)
    require(p.parts and not p.is_absolute() and '..' not in p.parts, rel)
    target = root / p
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as fp:
        fp.write(data)


def git_blob(ref):
    return subprocess.check_output(['git', '--no-replace-objects', '-C', str(REPO),
                                    'cat-file', 'blob', ref])


def restore(bundle, root, mode):
    mapping = bundle.read('meta/restore.tsv')
    require(sha(mapping) == MAPPING, 'Unknown source map')
    rows = list(csv.DictReader(io.StringIO(mapping.decode()), delimiter='\t'))
    pins = {r['sha'] for r in csv.DictReader((HERE/'pins.tsv').read_text().splitlines(), delimiter='\t')}
    aliases = {}
    for row in rows:
        if row['route'] == 'G1':
            ref = row['source']
            require(ref.partition(':')[0] in pins, ref)
            aliases[row['sha256']] = ref
    with (HERE/'core-inputs.sha256').open() as fp:
        for line in fp:
            h, rel = line.rstrip().split('  ', 1)
            data = bundle.read('core/' + rel)
            require(sha(data) == h, rel)
            store(root / 'core', rel, data)
    if mode == 'quick':
        return
    for rel in SUPPORT:
        store(root/'kit', rel, bundle.read('meta/' + rel))
    for rel in TOOLS:
        store(root/'kit', rel, (HERE/rel).read_bytes())
    omitted = []
    for row in rows:
        dest, route, ref, digest = (row[k] for k in ('path','route','source','sha256'))
        if route == 'G1':
            data = git_blob(ref)
        elif route == 'P1' and digest in aliases:
            data = git_blob(aliases[digest])
        elif dest in ('fl_experiment/run.py', 'fl_experiment/experiments/contribution/round5_reproduction/run.py',
                      'fl_experiment/experiments/contribution/round5_reproduction/__init__.py'):
            data = (REPO / dest.split('/', 1)[1]).read_bytes()
        elif route == 'P1':
            # Immutable copies, never imported by the restoration tool.
            archive = HERE/'historical'/f'{digest}.txt'
            if dest in ('fl_experiment/experiments/contribution/round5_reproduction/prepare.py',
                        'fl_experiment/experiments/contribution/round5_reproduction/stage_check.py'):
                omitted.append(dest)
                continue
            data = archive.read_bytes()
        elif route == 'Z':
            if ref == 'v6_01.zip':
                omitted.append(dest)
                continue
            require(ref.startswith(('v6_01/data/', 'v6_01/expected/')), ref)
            data = (root/'core'/ref.split('/',1)[1]).read_bytes()
        else:
            require(route in ('G2', 'G3', 'P2','P3') and ref == digest, dest)
            data = bundle.read('objects/' + digest)
        require(sha(data) == digest, dest)
        store(root/'restored', dest, data)
    store(root, 'omissions.txt', ('\n'.join(omitted)+'\n').encode())
    print('Restored', len(rows)-len(omitted), 'of', len(rows), 'historical paths. See omissions.txt.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('quick', 'full'))
    p.add_argument('bundle', type=Path)
    p.add_argument('new_directory', type=Path)
    p.add_argument('--sha256', required=True, help='Trusted digest received separately')
    args = p.parse_args()
    require(re.fullmatch('[0-9a-f]{64}', args.sha256), 'Expected lowercase SHA-256')
    with args.bundle.open('rb') as fp:
        require(hashlib.file_digest(fp, 'sha256').hexdigest() == args.sha256, 'Digest mismatch')
        fp.seek(0)
        with zipfile.ZipFile(fp) as z:
            require(len(z.namelist()) == len(set(z.namelist())), 'Duplicate ZIP member')
            args.new_directory.mkdir()
            restore(z, args.new_directory, args.mode)


if __name__ == '__main__':
    main()
