"""Validate embedded Task3 sources and optionally execute real cached analyses locally."""
import argparse
import ast
import os
from pathlib import Path
import sys
import nbformat


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();directory=Path(__file__).resolve().parent
    path=directory/'COMP6701_Task3_Decision_Analysis.ipynb'
    nb=nbformat.read(path,as_version=4);nbformat.validate(nb)
    bundle=None
    for cell in nb.cells:
        if cell.cell_type!='code':continue
        for statement in ast.parse(cell.source).body:
            if isinstance(statement,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='EMBEDDED_SOURCES' for t in statement.targets):
                bundle=ast.literal_eval(statement.value)
    assert bundle and all((directory.parent/name).read_text()==source for name,source in bundle.items())
    if args.execute:
        from nbclient import NotebookClient
        os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH','')
        os.environ['COMP6701_PROJECT_ROOT']=str(directory.parents[2])
        os.environ['COMP6701_INSTALL_DEPENDENCIES']='0'
        NotebookClient(nb,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(directory.parents[2])}}).execute()
        nbformat.write(nb,path)
        assert all(c.execution_count is not None for c in nb.cells if c.cell_type=='code')
        assert not [o for c in nb.cells if c.cell_type=='code' for o in c.outputs if o.output_type=='error']
    print('Task3 notebook schema/source parity passed; executed=',args.execute)


if __name__=='__main__':main()
