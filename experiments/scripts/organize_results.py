"""Copy verified research outputs to project/experiments without large training assets.

Run from any directory. Originals remain in COMP-6701-Project-main/experiments.
No training, evaluation, dataset copying, checkpoint copying or deletion occurs.
"""
from pathlib import Path
import csv
import hashlib
import json
import shutil

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'COMP-6701-Project-main/experiments'
TARGET=ROOT/'experiments'
EXCLUDED_PARTS={'features','cache','notebook_runtime','__pycache__','.ipynb_checkpoints'}
EXCLUDED_SUFFIXES={'.pt','.pth','.npy','.joblib','.pyc','.aux','.out','.toc','.fls','.fdb_latexmk','.gz','.lock'}


def main():
    entries=[]
    def copy(source,destination):
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,destination)
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        if hashlib.sha256(destination.read_bytes()).hexdigest()!=digest:
            raise IOError(f'Copy verification failed: {destination}')
        entries.append(dict(destination=destination.relative_to(TARGET).as_posix(),
            original=source.relative_to(ROOT).as_posix(),bytes=destination.stat().st_size,sha256=digest))
    for folder in ['report','results','notebooks','configs']:
        for path in sorted((SOURCE/folder).rglob('*')):
            if not path.is_file():continue
            relative=path.relative_to(SOURCE/folder)
            if set(relative.parts)&EXCLUDED_PARTS or path.name=='.DS_Store':continue
            if path.suffix in EXCLUDED_SUFFIXES:continue
            if path.name=='progress_report.log':continue
            if folder=='notebooks' and path.suffix not in {'.ipynb','.txt'}:continue
            copy(path,TARGET/folder/relative)
    for name in ['PROJECT_PROGRESS.md','dataset_audit.json']:
        copy(SOURCE/name,TARGET/name)
    for name in ['AGENTS.md','PROJECT_AUDIT.md','requirements-macos.txt']:
        copy(ROOT/name,TARGET/'documentation'/name)
    for path in sorted((ROOT/'COMP-6701-Project-main/supervised_search_train_500_and_valid_50').glob('*.txt')):
        copy(path,TARGET/'provenance/team_logs'/path.name)
    with (TARGET/'package_manifest.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['destination','original','bytes','sha256'])
        writer.writeheader();writer.writerows(entries)
    result=dict(copied_files=len(entries),copied_bytes=sum(row['bytes'] for row in entries),
        every_copy_SHA256_verified=True,originals_preserved=True,
        excluded=['Datasets','Feature arrays/caches','Training checkpoints','Runtime source copies','LaTeX build intermediates'],
        source_directory=SOURCE.relative_to(ROOT).as_posix())
    (TARGET/'package_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
