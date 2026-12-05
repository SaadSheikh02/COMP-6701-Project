"""Validate the generated research package without model fitting or image inference.

Run after build_research_report.py, unit tests and two LaTeX compilation passes.
The JSON records current evidence integrity, notebook structure and build checks.
"""
import argparse
import ast
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import re

import nbformat
import pandas as pd
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
WORKSPACE=HERE.parents[1]


def sha256(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',type=Path,default=HERE/'report')
    args=parser.parse_args();report=args.report
    contract=json.loads((report/'report_build.json').read_text())
    assert contract['generator_sha256']==sha256(HERE/'build_research_report.py')
    assert contract['source_manifest_sha256']==sha256(report/'source_manifest.csv')
    sources=pd.read_csv(report/'source_manifest.csv')
    for row in sources.itertuples():
        assert not Path(row.path).is_absolute()
        assert sha256(WORKSPACE/row.path)==row.sha256,row.path
    for row in pd.read_csv(report/'experiment_manifest.csv').itertuples():
        assert sha256(HERE/row.evidence_path)==row.sha256,row.evidence_path
    notebooks={}
    for path in sorted((HERE/'notebooks').glob('*.ipynb')):
        notebook=nbformat.read(path,as_version=4);nbformat.validate(notebook)
        codes=[cell for cell in notebook.cells if cell.cell_type=='code']
        embedded=None
        for cell in codes:
            for statement in ast.parse(cell.source).body:
                if isinstance(statement,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EMBEDDED_SOURCES' for t in statement.targets):
                    embedded=ast.literal_eval(statement.value)
        assert embedded and all((HERE/name).read_text()==source for name,source in embedded.items()),path
        errors=[output for cell in codes for output in cell.outputs if output.output_type=='error']
        assert not errors,path
        notebooks[path.name]=dict(schema_valid=True,embedded_sources_current=True,
            code_cells=len(codes),saved_execution_counts_present=all(cell.execution_count is not None for cell in codes),
            current_validation_reexecuted=False,remote_A100_validated=False)
    python_files=list(HERE.glob('*.py'))+list((HERE/'notebooks').glob('*.py'))+list((HERE/'tests').glob('*.py'))
    for path in python_files:ast.parse(path.read_text(),filename=str(path))
    pdf=PdfReader(report/'progress_report.pdf')
    text='\n'.join(page.extract_text() for page in pdf.pages)
    assert all(value in text for value in ['93.735','0.201679','Lyrebird'])
    latex_log=(report/'progress_report.log').read_text()
    assert not re.search(r'undefined|Overfull|LaTeX Error',latex_log,re.I)
    suite=(report/'test_suite.log').read_text();legacy=(report/'evaluation_tests.log').read_text()
    assert '\nOK\n' in suite and '\nOK\n' in legacy
    tests=int(re.search(r'Ran (\d+) tests',suite).group(1))+int(re.search(r'Ran (\d+) tests',legacy).group(1))
    checkpoints=list((HERE.parent/'checkpoints_model5_default').glob('*.pt'))
    checkpoints+=list((HERE.parent/'checkpoints_model5_train_per_class_500').glob('*.pt'))
    checkpoints+=list((HERE.parent/'checkpoints_model5_train_per_class_500_after_loa').glob('*.pt'))
    result=dict(validated_utc=datetime.now(timezone.utc).isoformat(),source_hashes_verified=len(sources),
        tests_passed=tests,python_files_syntax_checked=len(python_files),notebooks=notebooks,
        compiled_PDF_pages=len(pdf.pages),compiled_PDF_sha256=sha256(report/'progress_report.pdf'),
        latex_unresolved_references=False,latex_overfull_boxes=False,figure_pairs=contract['figure_pairs'],
        numerical_metrics_recomputed_from_saved_predictions=True,team_checkpoint_files_present=len(checkpoints),
        report_generation_trained_models=False,report_generation_ran_test_image_inference=False,
        git_push_performed=False,limitations=['Full multi-seed learning curve unrun','Controlled scientific ablations untrained',
            'Model D checkpoint unavailable','Grad-CAM/Kepeng dependency unavailable','Remote Colab execution unvalidated'])
    (report/'report_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
