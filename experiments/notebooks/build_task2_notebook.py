import json
from pathlib import Path
import nbformat as nbf
root=Path(__file__).resolve().parents[1]
sources={name:(root/name).read_text() for name in ('common.py','evaluate_checkpoints.py','task2_support.py','extract_features.py','task2_learning_curve.py','task2_report.py','configs/task2.yaml')}
nb=nbf.v4.new_notebook()
md=lambda s: nbf.v4.new_markdown_cell(s)
code=lambda s: nbf.v4.new_code_cell(s)
nb.cells=[md('''# COMP 6701 — Task 2 Learning Curve

Self-contained implementation: all Python modules and the configuration are embedded below. No repository clone is required. Point `DATA_ROOT` at an **existing** train/valid dataset on Drive or local storage. This notebook never uploads, copies, unzips or downloads the face dataset. It downloads ImageNet backbone weights only if absent.

Default **quick**: 50/100/500 per class, seed42,100 updates,100 validation/class. Full: nine sizes, three seeds,10000 updates and all validation images. Full execution requires an explicit time budget and opt-in. Never uses test. Results are newly measured, not paper/reference targets. Across-seed SD is missing for one seed, not zero.

On Colab select a GPU runtime (A100 if available). The notebook detects actual hardware; it cannot allocate or guarantee an A100. Drive is the default persistent cache/checkpoint destination. Reading many small image files directly from Drive can limit throughput; use an already-local dataset if one exists rather than duplicating the whole dataset.'''),
code('''from pathlib import Path
import os, sys, time, json, hashlib, subprocess
IN_COLAB = False
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    pass
# EDIT THESE PATHS. PROJECT_ROOT need not contain source code: the code is embedded.
PROJECT_ROOT = Path(os.environ.get("COMP6701_PROJECT_ROOT", "/content/drive/MyDrive/COMP6701/project" if IN_COLAB else str(Path.cwd()))).expanduser().resolve()
DATA_ROOT = Path(os.environ.get("COMP6701_DATA_ROOT", str(PROJECT_ROOT / "dataset/real_vs_fake/real-vs-fake"))).expanduser().resolve()
OUTPUT_ROOT = Path(os.environ.get("COMP6701_TASK2_OUTPUT_ROOT", str(PROJECT_ROOT / "COMP-6701-Project-main/experiments/results/task2"))).expanduser().resolve()
CACHE_ROOT = Path(os.environ.get("COMP6701_TASK2_CACHE_ROOT", str(PROJECT_ROOT / "COMP-6701-Project-main/experiments/cache/task2"))).expanduser().resolve()
MODE = os.environ.get("COMP6701_TASK2_MODE", "quick")  # quick or full
PROTOCOL = "steps"  # primary; use epochs for the sensitivity experiment
MOUNT_DRIVE = IN_COLAB
INSTALL_DEPENDENCIES = os.environ.get("COMP6701_INSTALL_DEPENDENCIES", "1") == "1"
RUN_EXTRACTION = True
RUN_TRAINING = True
RESUME = True
ALLOW_FULL = False  # set True yourself for full mode
FULL_TIME_BUDGET_HOURS = None  # e.g. set an explicitly approved positive number
if MODE not in ("quick", "full") or PROTOCOL not in ("steps", "epochs"):
    raise ValueError("Invalid mode/protocol")
if MODE == "full" and not (ALLOW_FULL and FULL_TIME_BUDGET_HOURS and FULL_TIME_BUDGET_HOURS > 0):
    raise RuntimeError("Full mode requires ALLOW_FULL=True and a positive FULL_TIME_BUDGET_HOURS")
NOTEBOOK_STARTED = time.monotonic()
print({"project":str(PROJECT_ROOT),"dataset":str(DATA_ROOT),"output":str(OUTPUT_ROOT),"mode":MODE,"protocol":PROTOCOL})'''),
code('''if MOUNT_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
for split in ("train", "valid"):
    for label in ("fake", "real"):
        assert (DATA_ROOT/split/label).is_dir(), f"Set DATA_ROOT correctly: missing {split}/{label}"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
CACHE_ROOT.mkdir(parents=True, exist_ok=True)
# No test traversal and no dataset copying.'''),
code('''if INSTALL_DEPENDENCIES:
    # Keep Colab's matched CUDA torch/torchvision; never install a Mac/CUDA-specific lock here.
    subprocess.run([sys.executable,"-m","pip","install","PyYAML==6.0.3","tqdm==4.67.1","scikit-learn==1.7.2","matplotlib==3.10.8","pandas==2.3.3"],check=True)
import torch, torchvision, pandas as pd
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("Device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE=="cuda" else "")
print("torch",torch.__version__,"torchvision",torchvision.__version__)
if MODE=="full" and DEVICE=="cpu":
    print("CPU selected: consider a GPU runtime; the explicit full-run timeout still applies.")'''),
md('''## Embedded source bundle

Materializes only small code/config files in a versioned directory under persistent outputs. Existing teammate scripts are not overwritten. Source and data-content hashes define cache identity; changed versions/recipes create new caches. A completed compatible cache is reused. Extraction resumption requires the same backend. Training contracts reject changed budgets or source: choose a new output root for a changed protocol rather than mixing results.'''),
code('EMBEDDED_SOURCES = '+repr(sources)+'''
BUNDLE_ID = hashlib.sha256(json.dumps(EMBEDDED_SOURCES,sort_keys=True).encode()).hexdigest()[:16]
RUNTIME_EXPERIMENTS = OUTPUT_ROOT / "notebook_runtime" / BUNDLE_ID / "COMP-6701-Project-main" / "experiments"
for name, source in EMBEDDED_SOURCES.items():
    target = RUNTIME_EXPERIMENTS/name
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and target.read_text()!=source:
        raise RuntimeError(f"Unexpected modified runtime source: {target}")
    target.write_text(source)
CONFIG = RUNTIME_EXPERIMENTS/"configs/task2.yaml"
print("Self-contained bundle:",RUNTIME_EXPERIMENTS)
print(CONFIG.read_text())'''),
code('''# Cache parity can use the historical head if present. Otherwise use a seeded,
# architecture-identical reference head solely for direct/cached parity; never for results.
VERIFICATION_CHECKPOINT = PROJECT_ROOT/"COMP-6701-Project-main/checkpoints_model5_train_per_class_500_after_loa/discriminator_3000.pt"
if not VERIFICATION_CHECKPOINT.exists():
    sys.path.insert(0,str(RUNTIME_EXPERIMENTS))
    from common import Discriminator, seed_everything
    seed_everything(42)
    VERIFICATION_CHECKPOINT = RUNTIME_EXPERIMENTS/"parity_reference_head.pt"
    torch.save(Discriminator([128]).state_dict(),VERIFICATION_CHECKPOINT)
    print("Using seeded reference head only for cache parity verification.")
BASE_ARGS = ["--config",str(CONFIG),"--mode",MODE,"--device",DEVICE,
             "--data-root",str(DATA_ROOT),"--cache-root",str(CACHE_ROOT),"--output-root",str(OUTPUT_ROOT)]
if RESUME:
    BASE_ARGS.append("--resume")
def run_stage(script, arguments):
    command = [sys.executable,"-u",str(RUNTIME_EXPERIMENTS/script),*arguments]
    timeout = None
    if MODE=="full":
        timeout = FULL_TIME_BUDGET_HOURS*3600-(time.monotonic()-NOTEBOOK_STARTED)
        if timeout <= 0:
            raise TimeoutError("Approved full-run wall budget exhausted; resume later with a fresh approved budget")
    print("Running:", ' '.join(map(str,command)))
    started = time.monotonic()
    try:
        subprocess.run(command,check=True,timeout=timeout)
    except subprocess.TimeoutExpired:
        print("Time budget reached. Completed batches/checkpoints remain persistent; rerun with RESUME=True.")
        raise
    return time.monotonic()-started'''),
code('''stage_times = {}
if RUN_EXTRACTION:
    stage_times["extraction_command_wall_seconds"] = run_stage("extract_features.py",[
        *BASE_ARGS,"--batch-size","128" if DEVICE=="cuda" else "16",
        "--verification-checkpoint",str(VERIFICATION_CHECKPOINT)])
# No implicit image extraction happens during training.'''),
code('''if RUN_TRAINING:
    stage_times["training_command_wall_seconds"] = run_stage("task2_learning_curve.py",[*BASE_ARGS,"--protocol",PROTOCOL])
# latest.pt contains optimizer/RNG state; best_head.pt is validation-selected.
# The original dataset and historical checkpoints are untouched.'''),
code('''stage_times["report_command_wall_seconds"] = run_stage("task2_report.py",[
    "--mode",MODE,"--protocol",PROTOCOL,"--cache-root",str(CACHE_ROOT),"--output-root",str(OUTPUT_ROOT)])
RESULTS = OUTPUT_ROOT/MODE/PROTOCOL
(RESULTS/"notebook_stage_times.json").write_text(json.dumps(stage_times,indent=2))
completed = pd.read_csv(RESULTS/"completed_runs.csv")
aggregated = pd.read_csv(RESULTS/"aggregated_results.csv")
display(completed)
display(aggregated)
print((RESULTS/"verification.json").read_text())
print((RESULTS/"benchmark.json").read_text())'''),
code('''from IPython.display import Image, Markdown, display
for figure in sorted((RESULTS/"figures").glob("*.png")):
    display(Markdown(f"**{figure.name}**"))
    display(Image(filename=str(figure)))
display(Markdown((RESULTS/"task2_analysis.md").read_text()))
print("All seven figures are saved as PNG at300 DPI and vector PDF.")
print("CSV/JSON, predictions, checkpoints and resumable states:",RESULTS)
print("No missing seeds, full-mode points, paper scores or A100 benchmarks were simulated.")'''),
md('''## Interpretation and resumption

The primary comparison holds architecture, optimizer settings, validation membership, update budget and validation opportunities fixed. Training subsets are nested within seed; same-seed initial weights are paired across sizes. Matched updates do not match passes or exactly match processed examples because epoch tails are retained. Use `PROTOCOL="epochs"` for separate sensitivity results with the same cached features.

Training and validation loss/accuracy are measured on the same selected head. The gap is training minus validation accuracy. Marginal changes are paired adjacent-size accuracy differences per1,000 additional images/class; negatives are retained. Error bars are sample SD across completed seeds; one-seed SD is undefined. Small quick-validation sets and selection bias limit conclusions. These are not test results.

If interrupted, keep paths, versions, configuration and source bundle unchanged and rerun with `RESUME=True`. A runtime reset loses `/content` data but not Drive outputs/cache/checkpoints. No automatic dataset upload or full-dataset staging is performed. Drive file I/O can limit performance; CUDA/A100 timing must be measured on the actual runtime. The embedded source is the tested implementation; remote A100 execution has not been tested on the local Mac.''')]
nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'},'colab':{'name':'COMP6701_Task2_Learning_Curve.ipynb'}}
nbf.validate(nb)
nbf.write(nb,root/'notebooks/COMP6701_Task2_Learning_Curve.ipynb')
print('Wrote notebook',len(nb.cells),'cells')
