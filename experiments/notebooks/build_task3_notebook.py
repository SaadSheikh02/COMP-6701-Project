"""Build a portable Part-B notebook with embedded analysis code and no image dependence."""
from pathlib import Path
import nbformat as nbf
root=Path(__file__).resolve().parents[1]
sources={name:(root/name).read_text() for name in ('common.py','task2_support.py','task3_decision_common.py','task3_tsne_analysis.py','task3_decision_boundary.py','task3_decision_report.py')}
md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
nb=nbf.v4.new_notebook()
nb.cells=[md('''# COMP 6701 Task 3 — t-SNE, actual PCA restrictions, and logit margins

All Part-B code is embedded. Reuse the verified **Part-A PCA folder** (features, estimators, manifests and predictions) and the small raw discriminator checkpoints. No face image dataset, backbone extraction, model training, or test data is needed. Nothing copies/uploads the dataset. Select a GPU runtime for head evaluation if desired; sklearn t-SNE itself uses CPU, not the A100 GPU.

Defaults reproduce4000 balanced validation images, backbone perplexities15/30/50 with seeds42/123, hidden perplexity30/seed42, and a shared200×200 PCA grid. All omitted PCA coordinates are zero. Per-model colours change on shared backbone embeddings; hidden embeddings are separate, not coordinate-aligned. No t-SNE inverse or decision boundary is drawn. Smoke tests run first in separate folders. Completed embeddings/checkpoints are reused with --resume.'''),
code('''from pathlib import Path
import os, sys, subprocess, hashlib, json
try:
    import google.colab
    IN_COLAB=True
except ImportError:
    IN_COLAB=False
local_root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/"COMP-6701-Project-main").is_dir()),Path.cwd())
# EDIT these existing locations. Only cached assets/checkpoints are required.
PROJECT_ROOT=Path(os.environ.get("COMP6701_PROJECT_ROOT","/content/drive/MyDrive/COMP6701/project" if IN_COLAB else str(local_root))).expanduser().resolve()
EXPERIMENTS=PROJECT_ROOT/"COMP-6701-Project-main/experiments"
PCA_ROOT=Path(os.environ.get("COMP6701_TASK3_PCA_ROOT",str(EXPERIMENTS/"results/task3/pca"))).resolve()
OUTPUT_ROOT=Path(os.environ.get("COMP6701_TASK3_OUTPUT_ROOT",str(EXPERIMENTS/"results/task3"))).resolve()
INSTALL_DEPENDENCIES=os.environ.get("COMP6701_INSTALL_DEPENDENCIES","1")=="1"
RUN_SMOKE=True
RUN_COMPLETE=True  # set False for smoke only
PER_CLASS=2000
PERPLEXITIES=[15,30,50]
SEEDS=[42,123]
TSNE_MAX_ITER=1000
GRID_SIZE=200
LOW_CONFIDENCE=0.6
HIDDEN_FULL_SWEEP=False  # True runs every setting for each hidden space (much longer)
DISPLAY_ALL_FIGURES=False
CHECKPOINT_OVERRIDES={}  # additional model aliases in Part-A contract: {name: Path(...)}
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
assert (PCA_ROOT/"analysis_contract.json").exists(), "Set PCA_ROOT to completed Part-A outputs"
OUTPUT_ROOT.mkdir(parents=True,exist_ok=True)
print("PCA inputs:",PCA_ROOT,"Outputs:",OUTPUT_ROOT)'''),
code('''if INSTALL_DEPENDENCIES:
    # Preserve the runtime's matched CUDA Torch/Torchvision; these assets use sklearn1.7.2.
    subprocess.run([sys.executable,"-m","pip","install","scikit-learn==1.7.2","pandas==2.3.3","matplotlib==3.10.8","PyYAML==6.0.3","tqdm==4.67.1"],check=True)
import torch, pandas as pd
DEVICE="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Actual head device:",DEVICE,torch.cuda.get_device_name(0) if DEVICE=="cuda" else "")
print("t-SNE device: CPU (sklearn Barnes-Hut)")'''),
code('EMBEDDED_SOURCES='+repr(sources)+'''
BUNDLE_ID=hashlib.sha256(json.dumps(EMBEDDED_SOURCES,sort_keys=True).encode()).hexdigest()[:16]
RUNTIME=OUTPUT_ROOT/"notebook_runtime"/BUNDLE_ID/"COMP-6701-Project-main/experiments"
for name,source in EMBEDDED_SOURCES.items():
    target=RUNTIME/name;target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and target.read_text()!=source:
        raise RuntimeError(f"Unexpected changed runtime code: {target}")
    target.write_text(source)
# Resolve only the six known small heads, not an expensive scan/copy of the dataset.
checkpoint_paths={
 "default":PROJECT_ROOT/"COMP-6701-Project-main/checkpoints_model5_default/discriminator_6000.pt",
 "train_500":PROJECT_ROOT/"COMP-6701-Project-main/checkpoints_model5_train_per_class_500/discriminator_1400.pt",
 "train_500_loa":PROJECT_ROOT/"COMP-6701-Project-main/checkpoints_model5_train_per_class_500_after_loa/discriminator_3000.pt"}
for path in (EXPERIMENTS/"results/task2/quick/steps").glob("size_*/seed_*/best_head.pt"):
    checkpoint_paths["task2_quick_"+path.parent.parent.name+"_"+path.parent.name]=path
checkpoint_paths.update({name:Path(path) for name,path in CHECKPOINT_OVERRIDES.items()})
model_names=list(json.loads((PCA_ROOT/"analysis_contract.json").read_text())["models"])
for name in model_names:
    assert name in checkpoint_paths and checkpoint_paths[name].exists(),f"Set CHECKPOINT_OVERRIDES for {name}"
CHECKPOINT_ARGS=[]
for name in model_names:
    CHECKPOINT_ARGS += ["--checkpoint",f"{name}={checkpoint_paths[name]}"]
BASE=["--pca-root",str(PCA_ROOT),"--device",DEVICE,"--resume",*CHECKPOINT_ARGS]
def stage(script,arguments):
    command=[sys.executable,"-u",str(RUNTIME/script),*arguments]
    print("Running:",' '.join(command))
    subprocess.run(command,check=True)
print("Embedded bundle:",RUNTIME)'''),
md('''## Smoke first

Uses30 images/class, a20×20 actual-head grid, and300 t-SNE iterations at perplexity30/seed42. These are pipeline checks, not scientific substitutes for the complete4000-image analysis. The same fixed class prefix is used across every model. No synthetic or missing results are filled in.'''),
code('''if RUN_SMOKE:
    smoke=OUTPUT_ROOT/"notebook_smoke"
    stage("task3_decision_boundary.py",[*BASE,"--per-class","30","--grid-size","20", "--low-confidence-threshold",str(LOW_CONFIDENCE),"--output",str(smoke/"decision_boundary"),"--margin-output",str(smoke/"margin_analysis")])
    stage("task3_tsne_analysis.py",[*BASE,"--per-class","30","--perplexities","30","--seeds","42","--max-iter","300","--output",str(smoke/"tsne")])'''),
md('''## Complete analysis

Default hidden embeddings use perplexity30/seed42. `HIDDEN_FULL_SWEEP=True` increases the work substantially and requires a fresh output location if it changes an existing contract. Shared-backbone embeddings are computed exactly once per setting and reused for all model-colour comparisons. CPU runtime varies; progress is printed and completed NPZ files persist across interruptions. No classifier is refitted or selected.'''),
code('''if RUN_COMPLETE:
    tsne_args=[*BASE,"--per-class",str(PER_CLASS),"--perplexities",*map(str,PERPLEXITIES),"--seeds",*map(str,SEEDS),"--max-iter",str(TSNE_MAX_ITER),"--output",str(OUTPUT_ROOT/"tsne")]
    if HIDDEN_FULL_SWEEP:tsne_args.append("--hidden-sweep")
    stage("task3_tsne_analysis.py",tsne_args)
    stage("task3_decision_boundary.py",[*BASE,"--per-class",str(PER_CLASS),"--grid-size",str(GRID_SIZE),"--low-confidence-threshold",str(LOW_CONFIDENCE),"--output",str(OUTPUT_ROOT/"decision_boundary"),"--margin-output",str(OUTPUT_ROOT/"margin_analysis")])
    stage("task3_decision_report.py",["--root",str(OUTPUT_ROOT),"--pca-root",str(PCA_ROOT)])'''),
code('''from IPython.display import display, Markdown, Image
if RUN_COMPLETE:
    for relative in ["tsne/embedding_metrics.csv","decision_boundary/boundary_fidelity.csv","margin_analysis/margin_metrics.csv"]:
        display(Markdown(f"### {relative}"));display(pd.read_csv(OUTPUT_ROOT/relative))
    if DISPLAY_ALL_FIGURES:
        images=[*sorted((OUTPUT_ROOT/"tsne/figures").glob("*.png")),*sorted((OUTPUT_ROOT/"decision_boundary").glob("*.png")),*sorted((OUTPUT_ROOT/"margin_analysis").glob("*.png"))]
    else:
        images=[OUTPUT_ROOT/"tsne/figures/backbone_perp30_seed42_ground_truth.png",OUTPUT_ROOT/"decision_boundary/baseline_LOA_comparison.png",OUTPUT_ROOT/"decision_boundary/slice_fidelity.png",OUTPUT_ROOT/"margin_analysis/confidence_correct_incorrect.png"]
    for image in images:
        display(Markdown(f"**{image.name}**"));display(Image(filename=str(image)))
    display(Markdown((OUTPUT_ROOT/"task3_analysis.md").read_text()))
    print("Every figure is saved as300-DPI PNG/PDF; numerical data are CSV/NPZ. Existing completed embeddings are reused.")'''),
md('''## Mathematical interpretation and limits

For training mean μ and two PCA axes U, the displayed classifier restriction is f(u)=D(μ+Uu). All omitted coordinates are fixed at their training mean. A contour at f(u)=0.5 is a genuine **restriction of the actual model** but is not its entire2048-D decision boundary. The background score need not equal the original score of an overlaid projected sample. Fidelity tables compare actual original/reconstructed predictions, probability differences, reconstruction errors and retained variance. Some inverse-PCA points are off the valid feature manifold.

Original pre-Sigmoid logits s give m=(2y−1)s for real y=1/fake y=0. Negative margins are strict errors; exact zero ties are recorded separately. Low confidence is max(p,1−p)<0.6 by default. Raw logit scales differ between heads and are not calibrated probability of correctness.

t-SNE minimizes KL neighbourhood-affinity distortion; global distances, cluster sizes and orientation are unreliable. It does not supply an ordinary inverse. No t-SNE decision boundary or surrogate is drawn. Different hidden embeddings and different seeds are not aligned coordinate systems. Real is blue, fake orange, and x marks indicate original-model errors. Embedding seeds do not measure classifier seed uncertainty.

All images are from validation, selected identically across models. Training-only PCA was reused without refitting on validation. The independent test split remains untouched. For interruptions, retain the same paths/versions/code and use resume; changed input hashes/settings require fresh outputs. Local notebook execution tests do not establish actual Drive or A100 runtime performance.''')]
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'},'colab':{'name':'COMP6701_Task3_Decision_Analysis.ipynb'}}
nbf.validate(nb);nbf.write(nb,root/'notebooks/COMP6701_Task3_Decision_Analysis.ipynb')
print('Built notebook',len(nb.cells),'cells')
