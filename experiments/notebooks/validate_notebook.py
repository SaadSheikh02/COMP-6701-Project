"""Validate embedded source parity; optionally execute quick mode using existing caches."""
import argparse
import ast
import json
import os
from pathlib import Path
import sys

import nbformat


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true',help='Executes default quick stages; never selects full')
    args=parser.parse_args()
    directory=Path(__file__).resolve().parent
    path=directory/'COMP6701_Task2_Learning_Curve.ipynb'
    nb=nbformat.read(path,as_version=4)
    nbformat.validate(nb)
    bundle=None
    for cell in nb.cells:
        if cell.cell_type!='code': continue
        tree=ast.parse(cell.source)
        for statement in tree.body:
            if isinstance(statement,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='EMBEDDED_SOURCES' for target in statement.targets):
                bundle=ast.literal_eval(statement.value)
    assert bundle
    assert all((directory.parent/name).read_text()==source for name,source in bundle.items()),'Embedded code is stale; rebuild the notebook'
    if args.execute:
        from nbclient import NotebookClient
        os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH','')
        os.environ['COMP6701_INSTALL_DEPENDENCIES']='0'
        os.environ['COMP6701_PROJECT_ROOT']=str(directory.parents[2])
        os.environ['COMP6701_TASK2_MODE']='quick'
        NotebookClient(nb,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(directory.parents[2])}}).execute()
        nbformat.write(nb,path)
        assert all(cell.execution_count is not None for cell in nb.cells if cell.cell_type=='code')
        assert not [output for cell in nb.cells if cell.cell_type=='code' for output in cell.outputs if output.output_type=='error']
    print(json.dumps(dict(schema_valid=True,embedded_sources_current=True,cells=len(nb.cells),executed=args.execute)))


if __name__=='__main__': main()
