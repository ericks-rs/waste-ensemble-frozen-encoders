from settings import *
import csv
manifest = OUT/'freeze_manifest.csv'
assert digest(manifest) == json.loads((OUT/'FREEZE.json').read_text())['manifest_sha256']
with manifest.open(encoding='utf8', newline='') as f:
    for row in csv.DictReader(f):
        path = OUT / row['path']
        if path.stat().st_size != int(row['bytes']) or digest(path) != row['sha256']:
            raise ValueError(f'Frozen file differs: {path}')
print('Verified complete frozen file ledger.')
