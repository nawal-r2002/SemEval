# Semeval RETECO Sub-track 2a — CS 7650 Project

BM25 baselines for SemEval-2027 Task 1 (RETECO), Sub-track 2a: conversational retrieval.

## Reproducing the baselines
*These setup and reproduction instructions were written with help from Claude.*

You need Python 3.12 or newer (Pyserini 2.4 requires it) and Java 21 (used by Pyserini's Lucene analyzer).

### Setup: macOS
```bash
brew install openjdk@21 python@3.12
echo 'export JAVA_HOME="$(brew --prefix openjdk@21)/libexec/openjdk.jdk/Contents/Home"' >> ~/.zshrc
echo 'export JVM_PATH="$JAVA_HOME/lib/server/libjvm.dylib"' >> ~/.zshrc
source ~/.zshrc

$(brew --prefix python@3.12)/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install pytrec-eval-terrier pyarrow huggingface_hub gensim "pyserini>=2.4" tqdm
```

### Setup: Windows (PowerShell)
```powershell
winget install EclipseAdoptium.Temurin.21.JDK Python.Python.3.12
# point JVM_PATH at Java's jvm.dll, then close and reopen PowerShell
$jdk = (Get-ChildItem "C:\Program Files\Eclipse Adoptium" -Filter "jdk-21*" | Select-Object -First 1).FullName
setx JVM_PATH "$jdk\bin\server\jvm.dll"

py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1   # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install pytrec-eval-terrier pyarrow huggingface_hub gensim "pyserini>=2.4" tqdm
```
If Pyserini won't install or load on native Windows, use WSL (Ubuntu) instead:
`sudo apt install openjdk-21-jdk python3.12-venv`, then
`export JVM_PATH=/usr/lib/jvm/java-21-openjdk-amd64/lib/server/libjvm.so` and follow the macOS steps from the `venv` line.

**Check:** `python -c "from pyserini import analysis; import gensim, pytrec_eval; print('ok')"`

### Download data and run
```bash
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --local-dir data/reteco_data --include "track2_recor/*"

cd starter_kit
python official_baseline.py --data ../data/reteco_data --out ../baselines_official --track1 --splits train dev
```
The bare `--track1` skips Track 1. If a run stops partway, rerun the same command; finished domains are skipped.

Expected macro nDCG@10 (per-domain numbers are in `starter_kit/BASELINE_RESULTS.md`):

| Query | train | dev |
|---|---|---|
| Current turn only (`2a`) | 0.1837 | 0.1827 |
| Turn + history (`2a_hist`) | 0.4539 | 0.4379 |

### Key files
- `starter_kit/`: official BM25 baseline and scorer, copied from [DataScienceUIBK/RETECO](https://github.com/DataScienceUIBK/RETECO)
- `baselines_official/summary.json`: our reproduced scores
- `data/reteco_data/track2_recor/<domain>/`: corpus, conversations and gold labels (not committed)