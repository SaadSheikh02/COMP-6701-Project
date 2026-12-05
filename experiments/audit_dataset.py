"""Read-only inventory and exhaustive CSV/path checks; no image decoding or training."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('dataset_audit.json'))
    args = parser.parse_args()
    base = args.dataset / 'real_vs_fake' / 'real-vs-fake'
    result = {}
    identities = defaultdict(set)
    paths_by_split = {}
    for split in ('train', 'valid', 'test'):
        actual = {p.relative_to(base).as_posix() for p in (base / split).rglob('*')
                  if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}}
        with (args.dataset / f'{split}.csv').open(newline='') as file:
            rows = list(csv.DictReader(file))
        paths = [r['path'] for r in rows]
        mismatches = [r['path'] for r in rows if r['label_str'] not in ('real', 'fake')
                      or r['label'] != str(int(r['label_str'] == 'real'))
                      or Path(r['path']).parts[:2] != (split, r['label_str'])]
        for row in rows:
            identities[(row['label_str'], row['original_path'])].add(split)
        paths_by_split[split] = actual
        result[split] = dict(directory_counts=dict(Counter(Path(p).parts[1] for p in actual)),
                             metadata_counts=dict(Counter(r['label_str'] for r in rows)),
                             rows=len(rows), duplicate_csv_paths=len(paths)-len(set(paths)),
                             missing=sorted(set(paths)-actual), unlisted=sorted(actual-set(paths)),
                             label_or_split_mismatches=mismatches)
    overlaps = [dict(label=k[0], original_path=k[1], splits=sorted(v))
                for k,v in identities.items() if len(v)>1]
    result['cross_split_original_path_overlap'] = overlaps
    result['scope'] = 'All metadata paths checked; no content hashes, identity inference, or full decode scan.'
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
