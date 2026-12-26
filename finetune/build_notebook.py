"""Wrap train.py into a self-contained Colab notebook. Rerun after every change to train.py."""
import json
from pathlib import Path
here = Path(__file__).parent
def md(t): return {"cell_type": "markdown", "metadata": {}, "source": t}
def code(t): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t}
ROOT = "/content/drive/MyDrive/datathon"


def check(files, gpu=True):
    lines = ["from google.colab import drive", "drive.mount('/content/drive')", "import os, torch"]
    for f, head in files:
        lines += [f"p = '{ROOT}/{f}'", f"assert os.path.exists(p), '{f} not found at ' + p",
                  f"assert open(p, encoding='utf-8').readline().strip() == '{head}', 'Wrong file: {f}'"]
    end = ["assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type'", "print('All good:', torch.cuda.get_device_name())"] if gpu else ["print('All good, running on', 'GPU' if torch.cuda.is_available() else 'CPU (slow but fine)')"]
    return code("\n".join(lines + end))


def script(name):
    return code(f"%%writefile {name}\n" + (here / name).read_text(encoding="utf-8"))


def save(name, cells):
    nb = {"nbformat": 4, "nbformat_minor": 0, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []}, "kernelspec": {"name": "python3", "display_name": "Python 3"}}, "cells": cells}
    (here / name).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")


TRAIN, TEST = ("sentiment/train.csv", "id,title,sentiment"), ("sentiment/test.csv", "id,title")
save("colab_sentiment.ipynb", [
    md("# Sentiment: XLM-RoBERTa-large, one validation fold\nKeep this notebook private."),
    check([TRAIN]), script("train.py"),
    code(f"!python train.py --task sentiment --fold 1 --data {ROOT}/sentiment/train.csv --out {ROOT}/runs"),
])
save("colab_sentiment_full.ipynb", [
    md("# Sentiment: train on all rows, then predict test.csv\nKeep this notebook private. Needs `train.csv` and `test.csv` in `MyDrive/datathon/sentiment/`."),
    check([TRAIN, TEST]), script("train.py"), script("predict.py"),
    code(f"!python train.py --task sentiment --full --data {ROOT}/sentiment/train.csv --out {ROOT}/runs"),
    code(f"!python predict.py --task sentiment --model {ROOT}/runs/sentiment_xlm-roberta-large_full_s42/model --input {ROOT}/sentiment/test.csv --output {ROOT}/02_xlmr_large_sentiment.csv\n!pip freeze > {ROOT}/runs/sentiment_xlm-roberta-large_full_s42/pip_freeze.txt"),
])
save("colab_relevance.ipynb", [
    md("# Relevance: XLM-RoBERTa-large, one validation fold, 2 epochs\nKeep this notebook private. Needs the Relevance `train.csv` in `MyDrive/datathon/relevance/`."),
    check([("relevance/train.csv", "id,title,relevant")]), script("train.py"),
    code(f"!python train.py --task relevance --fold 0 --epochs 2 --data {ROOT}/relevance/train.csv --out {ROOT}/runs"),
])
VAL = "sentiment/xlmr_large_val_probs.csv"
second = lambda m: code(f"!python train.py --task sentiment --val_ids {ROOT}/{VAL} --model {m} --lr 3e-5 --precision fp32 --epochs 3 --data {ROOT}/sentiment/train.csv --out {ROOT}/runs")
save("colab_sentiment_second_model.ipynb", [
    md("# Sentiment: two candidates for a second model, then blend with XLM-RoBERTa-large\nKeep this notebook private. Needs `train.csv` and `xlmr_large_val_probs.csv` in `MyDrive/datathon/sentiment/`. Both candidates use the same validation headlines as the XLM-RoBERTa-large trial."),
    check([TRAIN, (VAL, "p_Neqativ,p_Neytral,p_Pozitiv,id,y")]), code("!pip install -q -U sentencepiece tiktoken 'protobuf>=7.36.1'"),
    script("train.py"), script("blend.py"),
    second("microsoft/mdeberta-v3-base"), second("jhu-clsp/mmBERT-base"),
    code(f"!python blend.py {ROOT}/{VAL} {ROOT}/runs/sentiment_mdeberta-v3-base_valids_s42/val_probs.csv {ROOT}/runs/sentiment_mmBERT-base_valids_s42/val_probs.csv"),
])

# Kaggle version: finds the input files by their header, trains both candidates at once on "GPU T4 x2".
FIND = """import os, subprocess, sys, time
from pathlib import Path
import torch
heads = {'id,title,sentiment': 'TRAIN', 'p_Neqativ,p_Neytral,p_Pozitiv,id,y': 'VAL'}
found = {}
for f in Path('/kaggle/input').rglob('*.csv'):
    with open(f, encoding='utf-8') as h:
        k = heads.get(h.readline().strip())
    if k: found[k] = str(f)
assert 'TRAIN' in found, 'Sentiment train.csv not found in the attached dataset'
assert 'VAL' in found, 'val_probs.csv not found in the attached dataset'
GPUS = torch.cuda.device_count()
assert GPUS, 'No GPU: Settings > Accelerator > GPU T4 x2'
print('All good:', found, '|', GPUS, 'GPU(s):', torch.cuda.get_device_name())"""
RUN = """OUT = '/kaggle/working/runs'
def start(model, gpu):
    log = open(f"/kaggle/working/{model.split('/')[-1]}.log", 'w')
    cmd = [sys.executable, 'train.py', '--task', 'sentiment', '--val_ids', found['VAL'], '--model', model, '--lr', '3e-5',
           '--precision', 'fp32', '--epochs', '3', '--data', found['TRAIN'], '--out', OUT]
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)})
def wait(jobs, every=120):
    while any(j.poll() is None for j in jobs.values()):
        time.sleep(every)
        for m in jobs:
            lines = [l for l in open(f"/kaggle/working/{m.split('/')[-1]}.log", encoding='utf-8', errors='replace').read().splitlines() if l.startswith(('epoch', '==='))]
            print(m.split('/')[-1], '|', lines[-1] if lines else 'preparing', flush=True)
    for m, j in jobs.items():
        print('\\\\n#####', m, 'finished' if j.returncode == 0 else 'FAILED')
        text = open(f"/kaggle/working/{m.split('/')[-1]}.log", encoding='utf-8', errors='replace').read().splitlines()
        print('\\\\n'.join([l for l in text if l.startswith(('torch', 'valids', 'model ', '==='))] if j.returncode == 0 else text[-30:]))
MODELS = ['microsoft/mdeberta-v3-base', 'jhu-clsp/mmBERT-base']
if GPUS > 1:
    wait({m: start(m, i) for i, m in enumerate(MODELS)})
else:
    for m in MODELS: wait({m: start(m, 0)})""".replace("\\\\n", "\\n")
save("kaggle_sentiment_second_model.ipynb", [
    md("# Sentiment: two candidates for a second model (Kaggle)\nKeep this notebook AND its dataset private. Settings: GPU T4 x2, Internet on."),
    code(FIND), code("!pip install -q -U sentencepiece tiktoken 'protobuf>=7.36.1'"),
    script("train.py"), script("blend.py"), code(RUN),
    code("!python blend.py {found['VAL']} /kaggle/working/runs/sentiment_mdeberta-v3-base_valids_s42/val_probs.csv /kaggle/working/runs/sentiment_mmBERT-base_valids_s42/val_probs.csv"),
])

REL = "relevance_xlm-roberta-large_full_s42"
save("colab_relevance_full.ipynb", [
    md("# Relevance: train on all rows, then predict test.csv\nKeep this notebook private. Needs the Relevance `train.csv` in `MyDrive/datathon/relevance/` and `test.csv` in `MyDrive/datathon/sentiment/` (same test file for both)."),
    check([("relevance/train.csv", "id,title,relevant"), TEST]), script("train.py"), script("predict.py"),
    code(f"!python train.py --task relevance --full --epochs 2 --data {ROOT}/relevance/train.csv --out {ROOT}/runs"),
    code(f"!python predict.py --task relevance --model {ROOT}/runs/{REL}/model --input {ROOT}/sentiment/test.csv --output {ROOT}/ruslan_03_xlmr_large_relevance.csv\n!pip freeze > {ROOT}/runs/{REL}/pip_freeze.txt"),
])

prob = lambda t: code(f"!python predict.py --task {t} --model {ROOT}/runs/{t}_xlm-roberta-large_full_s42/model --input {ROOT}/sentiment/test.csv --output /content/{t}_labels.csv --probs {ROOT}/test_probs_{t}_xlmr_large.csv")
save("colab_test_probs.ipynb", [
    md("# Save class probabilities of both trained models on test.csv\nNo training. Run after the full Relevance training has finished. Keep this notebook private."),
    check([TEST]), script("predict.py"), prob("relevance"), prob("sentiment"),
])

# Kaggle, two jobs in parallel: full mDeBERTa for Sentiment, and an mDeBERTa trial for Relevance.
FIND2 = r"""import os, shutil, subprocess, sys, time
from pathlib import Path
import torch
heads = {'id,title,sentiment': 'SENT_TRAIN', 'id,title,relevant': 'REL_TRAIN', 'p_0,p_1,id,y': 'REL_VAL'}
found = {}
for d, _, files in os.walk('/kaggle/input', followlinks=True):
    for f in files:
        if f.endswith('.csv'):
            with open(os.path.join(d, f), encoding='utf-8') as h:
                k = heads.get(h.readline().strip())
            if k: found[k] = os.path.join(d, f)
missing = set(heads.values()) - set(found)
assert not missing, f'Missing from the attached dataset: {missing}. Found: {found}'
GPUS = torch.cuda.device_count()
assert GPUS == 2, 'Choose Settings > Accelerator > GPU T4 x2'
print('All good:', found, '|', GPUS, 'GPUs')"""
RUN2 = r"""W, M = '/kaggle/working', 'microsoft/mdeberta-v3-base'
JOBS = {
    'sentiment_full': ['--task', 'sentiment', '--full', '--epochs', '3', '--data', found['SENT_TRAIN']],
    'relevance_trial': ['--task', 'relevance', '--val_ids', found['REL_VAL'], '--epochs', '2', '--data', found['REL_TRAIN']],
}
def text(n): return open(f'{W}/{n}.log', encoding='utf-8', errors='replace').read().splitlines()
procs = {n: subprocess.Popen([sys.executable, 'train.py', *args, '--model', M, '--lr', '3e-5', '--precision', 'fp32', '--out', f'{W}/runs'],
                             stdout=open(f'{W}/{n}.log', 'w'), stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i)})
         for i, (n, args) in enumerate(JOBS.items())}
while any(p.poll() is None for p in procs.values()):
    time.sleep(120)
    for n in procs:
        l = [x for x in text(n) if x.startswith(('epoch', '===', 'saved'))]
        print(n, '|', l[-1] if l else 'preparing', flush=True)
for n, p in procs.items():
    print('\n#####', n, 'finished' if p.returncode == 0 else 'FAILED')
    print('\n'.join([x for x in text(n) if x.startswith(('torch', 'valids', 'model ', '===', 'saved'))] if p.returncode == 0 else text(n)[-30:]))"""
PACK = r"""src = f'{W}/runs/sentiment_mdeberta-v3-base_full_s42'
assert os.path.exists(f'{src}/model'), 'Sentiment model missing, see the log above'
os.system(f'pip freeze > {src}/pip_freeze.txt')
print(shutil.make_archive(f'{W}/sentiment_mdeberta_full', 'zip', src))
v = f'{W}/runs/relevance_mdeberta-v3-base_valids_s42/val_probs.csv'
if os.path.exists(v): shutil.copy(v, f'{W}/val_relevance_mdeberta.csv')
print([f for f in os.listdir(W) if f.endswith(('.zip', '.csv'))])"""
save("kaggle_mdeberta_round2.ipynb", [
    md("# mDeBERTa: full Sentiment training + Relevance trial (Kaggle)\nKeep this notebook AND its dataset private. Settings: GPU T4 x2, Internet on. The dataset needs both `train.csv` files and `val_relevance.csv`; never `test.csv`."),
    code(FIND2), code("!pip install -q -U sentencepiece tiktoken 'protobuf>=7.36.1'"), script("train.py"), script("blend.py"), code(RUN2), code(PACK),
    code("!python blend.py {found['REL_VAL']} /kaggle/working/val_relevance_mdeberta.csv"),
])

save("colab_test_probs_mdeberta.ipynb", [
    md("# Save mDeBERTa's Sentiment probabilities on test.csv\nNo training. Needs `sentiment_mdeberta_full.zip` (from Kaggle) in `MyDrive/datathon/`. Keep this notebook private."),
    check([TEST]), code(f"import shutil\nshutil.unpack_archive('{ROOT}/sentiment_mdeberta_full.zip', '/content/mdeberta')\n!pip install -q -U sentencepiece tiktoken 'protobuf>=7.36.1'"),
    script("predict.py"),
    code(f"!python predict.py --task sentiment --model /content/mdeberta/model --input {ROOT}/sentiment/test.csv --output /content/mdeberta_labels.csv --probs {ROOT}/test_probs_sentiment_mdeberta.csv"),
])

# Kaggle: pre-train XLM-R-large on training headlines, then Sentiment trial (GPU 0) and full Sentiment training (GPU 1) in parallel.
FIND3 = FIND2.replace("'p_0,p_1,id,y': 'REL_VAL'}", "'p_0,p_1,id,y': 'REL_VAL',\n         'p_Neqativ,p_Neytral,p_Pozitiv,id,y': 'SENT_VAL'}")
assert FIND3 != FIND2
RUN3 = r"""W, BASE, EXTRA = '/kaggle/working', 'FacebookAI/xlm-roberta-large', []
NEWS = f'{W}/xlmr-large-news'
def text(n): return open(f'{W}/{n}.log', encoding='utf-8', errors='replace').read().splitlines()
def run(jobs, every=120):
    procs = {n: subprocess.Popen([sys.executable, *cmd, *EXTRA], stdout=open(f'{W}/{n}.log', 'w'), stderr=subprocess.STDOUT,
                                 env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i)}) for i, (n, cmd) in enumerate(jobs.items())}
    while any(p.poll() is None for p in procs.values()):
        time.sleep(every)
        for n in procs:
            l = [x for x in text(n) if x.startswith(('epoch', '===', 'saved'))]
            print(n, '|', l[-1] if l else 'preparing', flush=True)
    for n, p in procs.items():
        print('\n#####', n, 'finished' if p.returncode == 0 else 'FAILED')
        print('\n'.join([x for x in text(n) if x.startswith(('torch', 'headlines', 'valids', 'model ', '===', 'saved'))] if p.returncode == 0 else text(n)[-30:]))
    return {n: p.returncode == 0 for n, p in procs.items()}
# GPU 0: pre-training. GPU 1 (otherwise idle): the usual Sentiment trial, but 5 epochs instead of 3.
ok = run({'pretrain': ['pretrain.py', '--model', BASE, '--data', found['REL_TRAIN'], found['SENT_TRAIN'], '--out', NEWS,
                       '--exclude', f"{found['REL_TRAIN']}={found['REL_VAL']}", f"{found['SENT_TRAIN']}={found['SENT_VAL']}"],
          'sentiment_5_epochs': ['train.py', '--task', 'sentiment', '--model', BASE, '--val_ids', found['SENT_VAL'], '--epochs', '5',
                                 '--data', found['SENT_TRAIN'], '--out', f'{W}/runs_5ep']})
for v in Path(f'{W}/runs_5ep').glob('*/val_probs.csv'): shutil.copy(v, f'{W}/val_sentiment_5ep.csv')
assert ok['pretrain'], 'Pre-training failed, see the log above'"""
RUN4 = r"""common = ['train.py', '--task', 'sentiment', '--model', NEWS, '--data', found['SENT_TRAIN'], '--out', f'{W}/runs']
run({'sentiment_trial': [*common, '--val_ids', found['SENT_VAL']], 'sentiment_full': [*common, '--full']})
v = f'{W}/runs/sentiment_xlmr-large-news_valids_s42/val_probs.csv'
if os.path.exists(v): shutil.copy(v, f'{W}/val_sentiment_news.csv')
full = f'{W}/runs/sentiment_xlmr-large-news_full_s42'
if os.path.exists(f'{full}/model'):
    shutil.copy(f'{NEWS}/pretrain_info.json', full); os.system(f'pip freeze > {full}/pip_freeze.txt')
    print(shutil.make_archive(f'{W}/sentiment_news_full', 'zip', full))
print([f for f in os.listdir(W) if f.endswith(('.zip', '.csv'))])"""
save("kaggle_pretrain.ipynb", [
    md("# Pre-train XLM-RoBERTa-large on training headlines, then train Sentiment (Kaggle)\nKeep this notebook AND its datasets private. Settings: GPU T4 x2, Internet on. Attach both existing datasets; never `test.csv`."),
    code(FIND3), script("train.py"), script("pretrain.py"), script("blend.py"), code(RUN3), code(RUN4),
    code("!python blend.py {found['SENT_VAL']} /kaggle/working/val_sentiment_news.csv /kaggle/working/val_sentiment_5ep.csv"),
])

# No-GPU fallback for the same step: slow, but needs no GPU quota. Relevance first; each file is saved to Drive as soon as it is done.
save("colab_test_probs_cpu.ipynb", [
    md("# Save class probabilities on test.csv WITHOUT a GPU\nSame as `colab_test_probs.ipynb`, for when Colab has no GPU available. Slow: keep this tab open. Keep this notebook private."),
    check([TEST], gpu=False), script("predict.py"), prob("relevance"), prob("sentiment"),
])

# Colab, in order of importance: XLM-R-large test probabilities (both tasks), then full mDeBERTa for Sentiment and its test probabilities.
MDEB = "sentiment_mdeberta-v3-base_full_s42"
TOKCHECK = code("# Fails here, before any GPU time is spent, if the tokenizer libraries do not fit together\n!python -c \"from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('microsoft/mdeberta-v3-base', revision='a0484667b22365f84929a935b5e50a51f71f159d'); print('Tokenizer OK')\"")
save("colab_round3.ipynb", [
    md("# Test probabilities of both XLM-R-large models, then mDeBERTa for Sentiment\nKeep this notebook private. Each result is saved to `MyDrive/datathon/` as soon as it is ready, most important first."),
    check([TRAIN, TEST]), code("!pip install -q -U sentencepiece tiktoken 'protobuf>=7.36.1'"), TOKCHECK, script("train.py"), script("predict.py"),
    prob("relevance"), prob("sentiment"),
    code(f"!python train.py --task sentiment --full --model microsoft/mdeberta-v3-base --lr 3e-5 --precision fp32 --epochs 3 --data {ROOT}/sentiment/train.csv --out {ROOT}/runs"),
    code(f"!python predict.py --task sentiment --model {ROOT}/runs/{MDEB}/model --input {ROOT}/sentiment/test.csv --output /content/mdeberta_labels.csv --probs {ROOT}/test_probs_sentiment_mdeberta.csv\n!pip freeze > {ROOT}/runs/{MDEB}/pip_freeze.txt"),
])

# Only the mDeBERTa part of round 3, for a fresh session after the tokenizer error.
save("colab_mdeberta_sentiment.ipynb", [
    md("# mDeBERTa for Sentiment: train on all rows, then save test probabilities\nKeep this notebook private. About 30 minutes on a T4."),
    check([TRAIN, TEST]), code("!pip install -q -U sentencepiece tiktoken 'protobuf>=7.36.1'"), TOKCHECK, script("train.py"), script("predict.py"),
    code(f"!python train.py --task sentiment --full --model microsoft/mdeberta-v3-base --lr 3e-5 --precision fp32 --epochs 3 --data {ROOT}/sentiment/train.csv --out {ROOT}/runs"),
    code(f"!python predict.py --task sentiment --model {ROOT}/runs/{MDEB}/model --input {ROOT}/sentiment/test.csv --output /content/mdeberta_labels.csv --probs {ROOT}/test_probs_sentiment_mdeberta.csv\n!pip freeze > {ROOT}/runs/{MDEB}/pip_freeze.txt"),
])

# Colab: Sentiment starting from our own Relevance model (it has already read all 188k training headlines).
VALF, RELM, FR = f"{ROOT}/runs/sentiment_xlm-roberta-large_fold1_s42/val_probs.csv", f"{ROOT}/runs/{REL}/model", "sentiment_from-relevance"
fr = lambda how: f"!python train.py --task sentiment {how} --model {RELM} --tag from-relevance --data {ROOT}/sentiment/train.csv --out {ROOT}/runs"
save("colab_sentiment_from_relevance.ipynb", [
    md("# Sentiment, starting from our trained Relevance model\nTrial on the usual validation headlines (compare with 0.8273), then full training and test probabilities. About 50 minutes on a T4. Keep this notebook private."),
    check([TRAIN, TEST, ("runs/sentiment_xlm-roberta-large_fold1_s42/val_probs.csv", "p_Neqativ,p_Neytral,p_Pozitiv,id,y")]),
    code(f"assert os.path.exists('{RELM}/model.safetensors'), 'Relevance model not found in Drive'\nprint('Relevance model found')"),
    script("train.py"), script("predict.py"), script("blend.py"),
    code(fr(f"--val_ids {VALF}")), code(f"!python blend.py {VALF} {ROOT}/runs/{FR}_valids_s42/val_probs.csv"),
    code(fr("--full")),
    code(f"!python predict.py --task sentiment --model {ROOT}/runs/{FR}_full_s42/model --input {ROOT}/sentiment/test.csv --output /content/from_relevance_labels.csv --probs {ROOT}/test_probs_sentiment_from_relevance.csv\n!pip freeze > {ROOT}/runs/{FR}_full_s42/pip_freeze.txt"),
])

# Kaggle round 4: uses the pre-trained encoder from kaggle_pretrain's output. Each phase = trial (GPU 0) + full training (GPU 1).
FIND4 = FIND3.replace("if f.endswith('.csv'):", "if f.endswith('.csv') and '/notebooks/' not in d:  # data files come from the datasets only")
assert FIND4 != FIND3
FIND4 += r"""
news = [d for d, _, f in os.walk('/kaggle/input', followlinks=True) if 'pretrain_info.json' in f and 'model.safetensors' in f]
if not news: print('Inputs attached:', [os.path.join(d, x) for d, sub, _ in os.walk('/kaggle/input', followlinks=True) if d.count('/') <= 4 for x in sub])
assert news, 'Pre-trained model not found: Add Input > Notebook Output > your pre-training notebook'
NEWS = news[0]; print('Pre-trained model:', NEWS)"""
TOK4 = r"""!pip install -q sentencepiece protobuf tiktoken
chk = [sys.executable, '-c', "from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('microsoft/mdeberta-v3-base')"]
MDEB_OK = subprocess.run(chk, capture_output=True).returncode == 0
if not MDEB_OK:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'protobuf>=7.36.1'])
    MDEB_OK = subprocess.run(chk, capture_output=True).returncode == 0
print('mDeBERTa tokenizer OK' if MDEB_OK else 'mDeBERTa tokenizer cannot load: its phase will be skipped')"""
RUN5 = r"""W, MDEB, EXTRA = '/kaggle/working', 'microsoft/mdeberta-v3-base', []
def text(n): return open(f'{W}/{n}.log', encoding='utf-8', errors='replace').read().splitlines()
def run(jobs, every=120):
    procs = {n: subprocess.Popen([sys.executable, *cmd, *EXTRA], stdout=open(f'{W}/{n}.log', 'w'), stderr=subprocess.STDOUT,
                                 env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i)}) for i, (n, cmd) in enumerate(jobs.items())}
    while any(p.poll() is None for p in procs.values()):
        time.sleep(every)
        for n in procs:
            l = [x for x in text(n) if x.startswith(('epoch', '===', 'saved'))]
            print(n, '|', l[-1] if l else 'preparing', flush=True)
    for n, p in procs.items():
        print('\n#####', n, 'finished' if p.returncode == 0 else 'FAILED')
        print('\n'.join([x for x in text(n) if x.startswith(('torch', 'valids', 'model ', '===', 'saved'))] if p.returncode == 0 else text(n)[-30:]))
def phase(task, tag, model, *settings):
    # trial on the usual validation headlines (GPU 0) and training on all rows (GPU 1), same settings
    K = 'SENT' if task == 'sentiment' else 'REL'
    cmd = ['train.py', '--task', task, '--model', model, '--tag', tag, '--data', found[f'{K}_TRAIN'], '--out', f'{W}/runs', *settings]
    run({f'{task}_{tag}_trial': [*cmd, '--val_ids', found[f'{K}_VAL']], f'{task}_{tag}_full': [*cmd, '--full']})
    v, full = f'{W}/runs/{task}_{tag}_valids_s42/val_probs.csv', f'{W}/runs/{task}_{tag}_full_s42'
    if os.path.exists(v): shutil.copy(v, f'{W}/val_{task}_{tag}.csv')
    if os.path.exists(f'{full}/model'):
        if model == NEWS: shutil.copy(f'{NEWS}/pretrain_info.json', full)
        os.system(f'pip freeze > {full}/pip_freeze.txt')
        shutil.make_archive(f'{W}/{task}_{tag}_full', 'zip', full); shutil.rmtree(f'{full}/model')
    print('files so far:', sorted(f for f in os.listdir(W) if f.endswith(('.zip', '.csv'))), flush=True)"""
save("kaggle_round4.ipynb", [
    md("# Round 4 (Kaggle): pre-trained XLM-R-large with 5 epochs for Sentiment, pre-trained for Relevance, mDeBERTa with 5 epochs\nKeep this notebook AND its datasets private. Settings: GPU T4 x2, Internet on. Inputs: both datasets and the output of the pre-training notebook. Never `test.csv`. About 3 hours."),
    code(FIND4), code(TOK4), script("train.py"), script("blend.py"), code(RUN5),
    code("phase('sentiment', 'news5ep', NEWS, '--epochs', '5')"),
    code("!python blend.py {found['SENT_VAL']} /kaggle/working/val_sentiment_news5ep.csv"),
    code("phase('relevance', 'news', NEWS, '--epochs', '2')"),
    code("!python blend.py {found['REL_VAL']} /kaggle/working/val_relevance_news.csv"),
    code("if MDEB_OK: phase('sentiment', 'mdeberta5ep', MDEB, '--epochs', '5', '--lr', '3e-5', '--precision', 'fp32')"),
    code("!python blend.py {found['SENT_VAL']} /kaggle/working/val_sentiment_news5ep.csv /kaggle/working/val_sentiment_mdeberta5ep.csv"),
])

# Colab: the plain XLM-R-large Sentiment model with 5 epochs on all rows, then test probabilities (best blend partner for mDeBERTa on validation).
E5 = "sentiment_xlmr-large-5ep_full_s42"
save("colab_sentiment_5ep_full.ipynb", [
    md("# Sentiment: XLM-RoBERTa-large, 5 epochs, all rows, then test probabilities\nAbout 45 minutes on a T4. Keep this notebook private."),
    check([TRAIN, TEST]), script("train.py"), script("predict.py"),
    code(f"!python train.py --task sentiment --full --epochs 5 --tag xlmr-large-5ep --data {ROOT}/sentiment/train.csv --out {ROOT}/runs"),
    code(f"!python predict.py --task sentiment --model {ROOT}/runs/{E5}/model --input {ROOT}/sentiment/test.csv --output /content/xlmr_5ep_labels.csv --probs {ROOT}/test_probs_sentiment_xlmr_large_5ep.csv\n!pip freeze > {ROOT}/runs/{E5}/pip_freeze.txt"),
    code("# Everything is saved in Drive: release the GPU so the session does not keep using the allowance\nfrom google.colab import runtime\nruntime.unassign()"),
])

# Colab: is a different base model the missing piece? Two MIT-licensed models of XLM-R-large's size and shape, same recipe, same validation rows.
# If the better one reaches our best single large model (0.8325), it is trained on all rows and predicts test.csv in the same run.
CANDS = {"intfloat/multilingual-e5-large": "e5_large", "BAAI/bge-m3": "bge_m3"}
trial = lambda m: code(f"!python train.py --task sentiment --val_ids {VALF} --model {m} --data {ROOT}/sentiment/train.csv --out {ROOT}/runs")
PICK = f"""import json, os, shutil
R, BAR = '{ROOT}', 0.8325  # the bar: our best single large model on these rows (XLM-R-large, 5 epochs)
CANDS = {CANDS!r}
scores = {{}}
for m, short in CANDS.items():
    run = f"{{R}}/runs/sentiment_{{m.split('/')[-1]}}_valids_s42"
    if os.path.exists(f'{{run}}/info.json'):
        h = json.load(open(f'{{run}}/info.json')).get('history', [])
        if len(h) == 3:  # all 3 epochs finished
            scores[m] = h[-1]; shutil.copy(f'{{run}}/val_probs.csv', f'{{R}}/val_sentiment_{{short}}.csv')
print('XLM-R-large on the same rows: 0.8273 (3 epochs), 0.8325 (5 epochs)')
for m in CANDS: print(f'{{m:32s}}', f'{{scores[m]:.4f}}' if m in scores else 'did not finish')
BEST = max(scores, key=scores.get) if scores else None
GO = BEST is not None and scores[BEST] >= BAR
print(f'NEXT: training {{BEST}} on all rows, then test probabilities' if GO else f'No candidate reached {{BAR}}: nothing more to train. The validation files are saved in Drive for the blend check.')"""
FULLBEST = """if GO:
    full = f"{R}/runs/sentiment_{BEST.split('/')[-1]}_full_s42"
    get_ipython().system(f"python train.py --task sentiment --full --model {BEST} --data {R}/sentiment/train.csv --out {R}/runs")
    get_ipython().system(f"python predict.py --task sentiment --model {full}/model --input {R}/sentiment/test.csv --output /content/{CANDS[BEST]}_labels.csv --probs {R}/test_probs_sentiment_{CANDS[BEST]}.csv")
    get_ipython().system(f"pip freeze > {full}/pip_freeze.txt")"""
save("colab_base_model_trial.ipynb", [
    md("# Sentiment: does a different base model do better than XLM-RoBERTa-large?\nTrials `multilingual-e5-large` and `BGE-M3` (both MIT license, same size as XLM-R-large) with our usual recipe on our usual validation headlines. "
       "Compare the `=== epoch 3` lines with XLM-R-large: **0.8273**. If the better one reaches 0.8325 it is trained on all rows and predicts `test.csv` automatically. "
       "About 50 minutes for the two trials, 30 more if it goes on. Everything is saved in Drive; the GPU is released at the end. Keep this notebook private."),
    check([TRAIN, TEST, ("runs/sentiment_xlm-roberta-large_fold1_s42/val_probs.csv", "p_Neqativ,p_Neytral,p_Pozitiv,id,y")]),
    script("train.py"), script("predict.py"),
    *[trial(m) for m in CANDS], code(PICK), code(FULLBEST),
    code("# Everything is saved in Drive: release the GPU so the session does not keep using the allowance\nfrom google.colab import runtime\nruntime.unassign()"),
])

# Colab, 18 Dec morning: both candidates ended above XLM-R-large's 3-epoch score on the same rows (0.8315 / 0.8312 against 0.8273) but under the 0.8325 bar.
# The bar was the 5-epoch model, which then scored lower on the public leaderboard than the 3-epoch one, so each candidate is judged by one upload instead.
def fullrun(m, short):
    run = f"{ROOT}/runs/sentiment_{m.split('/')[-1]}_full_s42"
    return code(f"!python train.py --task sentiment --full --model {m} --data {ROOT}/sentiment/train.csv --out {ROOT}/runs\n"
                f"!python predict.py --task sentiment --model {run}/model --input {ROOT}/sentiment/test.csv --output /content/{short}_labels.csv --probs {ROOT}/test_probs_sentiment_{short}.csv\n"
                f"!pip freeze > {run}/pip_freeze.txt")
save("colab_base_model_full.ipynb", [
    md("# Sentiment: `multilingual-e5-large` and `BGE-M3` on all rows, then test probabilities\nSame recipe as our XLM-R-large model (3 epochs). About 30 minutes per model. "
       "Each one saves its model and `test_probs_sentiment_<name>.csv` in Drive as soon as it is done; the GPU is released at the end. Keep this notebook private."),
    check([TRAIN, TEST]), script("train.py"), script("predict.py"),
    *[fullrun(m, s) for m, s in CANDS.items()],
    code("# Everything is saved in Drive: release the GPU so the session does not keep using the allowance\nfrom google.colab import runtime\nruntime.unassign()"),
])

# Kaggle: test probabilities for the models trained in kaggle_round4, read straight from that notebook's output.
# Needs test.csv in a PRIVATE Kaggle dataset (team decision, 17 Dec night). Prediction only: nothing is trained here.
KFIND = r"""import os, sys, zipfile
import pandas as pd, torch
TEST, MODELS = None, {}
for d, _, files in os.walk('/kaggle/input', followlinks=True):
    for f in files:
        p = os.path.join(d, f)
        if f.endswith('.csv') and '/notebooks/' not in d:
            with open(p, encoding='utf-8') as h:
                if h.readline().strip() == 'id,title': TEST = p
        if f.endswith('_full.zip') and f.startswith(('sentiment_', 'relevance_')): MODELS[f[:-9]] = p
    if d.endswith('_full') and os.path.basename(d).startswith(('sentiment_', 'relevance_')) and os.path.exists(f'{d}/model/config.json'):
        MODELS[os.path.basename(d)[:-5]] = d  # the same model if Kaggle has already unpacked the zip
assert TEST, 'test.csv not found: Add Input > Datasets > Your Work > the private dataset that holds test.csv'
assert MODELS, 'No trained models found: Add Input > Notebooks > Your Work > the round 4 notebook'
assert torch.cuda.is_available(), 'Choose Settings > Accelerator > GPU T4 x2'
print('All good. test.csv:', TEST)
for k, v in sorted(MODELS.items()): print('model:', k, '<-', v)"""
KPRED = r"""W, done = '/kaggle/working', {}
ids = pd.read_csv(TEST, keep_default_na=False).id.values
for name, src in sorted(MODELS.items()):
    out, task = f'{W}/test_probs_{name}.csv', name.split('_')[0]
    print(f'\n##### {name}', flush=True)
    if src.endswith('.zip'):
        zipfile.ZipFile(src).extractall(f'/tmp/{name}'); src = f'/tmp/{name}'
    get_ipython().system(f"{sys.executable} predict.py --task {task} --model {src}/model --input {TEST} --output /tmp/{name}_labels.csv --probs {out}")
    if os.path.exists(out):
        p = pd.read_csv(out); assert len(p) == len(ids) and (p.id.values == ids).all() and p.notna().all().all(), 'bad file: ' + out
        done[name] = len(p)
    else: print('FAILED:', name)
get_ipython().system(f"pip freeze > {W}/pip_freeze_predict.txt")
print('\nFiles to download from the Output panel:'); [print(f'  test_probs_{n}.csv  ({r} rows)') for n, r in done.items()]
print('Failed:', sorted(set(MODELS) - set(done)) or 'none')"""
save("kaggle_test_probs.ipynb", [
    md("# Test probabilities for the round 4 models (Kaggle)\nKeep this notebook AND its datasets private. Settings: GPU T4 x2, Internet on. Inputs: the round 4 notebook (Add Input > Notebooks > Your Work) and the private dataset that holds `test.csv`. "
       "Prediction only, nothing is trained. About 5 minutes per model. Download the `test_probs_...csv` files from the Output panel into `probs/`."),
    code(KFIND), code("!pip install -q sentencepiece protobuf tiktoken"), script("predict.py"), code(KPRED),
])

# Kaggle, 18 Dec (Colab unavailable): train Sentiment models on all rows, two at a time (one per GPU), and predict test.csv in the same run.
# Inputs: the private datasets with the Sentiment train.csv and with test.csv. Pushed through the Kaggle API. JOBS is the only part that changes between rounds.
KFULL_FIND = r"""import os, shutil, subprocess, sys, time
import pandas as pd, torch
TRAIN_CSV = TEST = None
for d, _, files in os.walk('/kaggle/input', followlinks=True):
    for f in files:
        if f.endswith('.csv') and '/notebooks/' not in d:
            with open(os.path.join(d, f), encoding='utf-8') as h: head = h.readline().strip()
            if head == 'id,title,sentiment': TRAIN_CSV = os.path.join(d, f)
            if head == 'id,title': TEST = os.path.join(d, f)
assert TRAIN_CSV, 'Sentiment train.csv not found in the inputs'
assert TEST, 'test.csv not found in the inputs'
assert torch.cuda.device_count() >= 2, 'Needs GPU T4 x2'
news = sorted((d for d, _, f in os.walk('/kaggle/input', followlinks=True) if 'pretrain_info.json' in f and 'model.safetensors' in f and os.path.basename(d) == 'xlmr-large-news'), key=len)
NEWS = news[0] if news else None  # the encoder pre-trained on the training headlines (output of the pre-training notebook), if attached
print('All good.', TRAIN_CSV, TEST, torch.cuda.get_device_name(), '| pre-trained encoder:', NEWS)"""
KFULL_RUN = r"""W = '/kaggle/working'
def text(n): return open(f'{W}/{n}.log', encoding='utf-8', errors='replace').read().splitlines()
def job(short, model, tag, extra):
    # train on all rows, then predict test.csv with the unchanged predict.py; the folder name is the one train.py gives
    if model == 'NEWS': assert NEWS and tag, 'attach the pre-training notebook output'; model = NEWS
    run = f"{W}/runs/sentiment_{tag or model.rstrip('/').split('/')[-1]}_full_s{dict(zip(extra[::2], extra[1::2])).get('--seed', '42')}"
    t = [sys.executable, 'train.py', '--task', 'sentiment', '--full', '--model', model, '--data', TRAIN_CSV, '--out', f'{W}/runs', *(['--tag', tag] if tag else []), *extra]
    q = [sys.executable, 'predict.py', '--task', 'sentiment', '--model', f'{run}/model', '--input', TEST, '--output', f'/tmp/{short}_labels.csv', '--probs', f'{W}/test_probs_sentiment_{short}.csv']
    return run, ' '.join(t) + ' && ' + ' '.join(q)
jobs = {short: job(short, *rest) for short, *rest in JOBS}
procs = {n: subprocess.Popen(cmd, shell=True, stdout=open(f'{W}/{n}.log', 'w'), stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i)})
         for i, (n, (_, cmd)) in enumerate(jobs.items())}
while any(p.poll() is None for p in procs.values()):
    time.sleep(120)
    for n in procs:
        l = [x for x in text(n) if x.startswith(('epoch', '===', 'saved')) or 'unique headlines' in x]
        print(n, '|', l[-1] if l else 'preparing', flush=True)
ids = pd.read_csv(TEST, keep_default_na=False).id.values
os.system(f'pip freeze > {W}/pip_freeze.txt')
for n, p in procs.items():
    run, out = jobs[n][0], f'{W}/test_probs_sentiment_{n}.csv'
    ok = p.returncode == 0 and os.path.exists(out)
    print('\n#####', n, 'finished' if ok else 'FAILED')
    print('\n'.join([x for x in text(n) if x.startswith(('torch', 'training', 'model ', 'saved'))] if ok else text(n)[-30:]))
    if ok:
        d = pd.read_csv(out); assert len(d) == len(ids) and (d.id.values == ids).all() and d.notna().all().all(), 'bad file: ' + out
        shutil.copy(f'{W}/pip_freeze.txt', run)
        if NEWS and NEWS in jobs[n][1]: shutil.copy(f'{NEWS}/pretrain_info.json', run)
        shutil.make_archive(f'{W}/sentiment_{n}_full', 'zip', run)
    shutil.rmtree(f'{W}/runs', ignore_errors=True) if n == list(procs)[-1] else None
print('\nfiles:', sorted(f for f in os.listdir(W) if f.endswith(('.zip', '.csv'))))"""
def kfull(name, title, jobs):
    save(name, [md(f"# {title}\nKeep this notebook AND its datasets private. GPU T4 x2, Internet on. Inputs: the private datasets holding the Sentiment `train.csv` and `test.csv`. "
                   "Each model is trained on all training rows and then predicts `test.csv` with `predict.py`; nothing is fitted on the test file."),
                code(KFULL_FIND), code("!pip install -q sentencepiece protobuf tiktoken"), script("train.py"), script("predict.py"),
                code(f"# (short name, model, tag or None, extra train.py settings): one job per GPU\nJOBS = {jobs!r}"), code(KFULL_RUN)])
kfull("kaggle_base_models_full.ipynb", "Sentiment: multilingual-e5-large and BGE-M3 on all rows, then test probabilities",
      [("e5_large", "intfloat/multilingual-e5-large", None, []), ("bge_m3", "BAAI/bge-m3", None, [])])

# Round 2 of 18 Dec: two diagnostics with the recipe of our best single model (XLM-R-large, 0.83843 public as `02`).
# (1) the same run with another seed: how far apart do two identical full-data runs land on the leaderboard?
# (2) 2 epochs instead of 3: 5 epochs was worse on the leaderboard than 3 although better on validation; is less fitting better still?
kfull("kaggle_seed_and_epochs.ipynb", "Sentiment: XLM-R-large with another seed, and with 2 epochs, on all rows, then test probabilities",
      [("xlmr_large_s7", "FacebookAI/xlm-roberta-large", None, ["--seed", "7"]), ("xlmr_large_2ep", "FacebookAI/xlm-roberta-large", "xlmr-large-2ep", ["--epochs", "2"])])

# CPU variant of kaggle_test_probs (Kaggle allows two GPU sessions at a time): identical except that it does not insist on a GPU. predict.py gives full precision on both.
_t = (here / "kaggle_test_probs.ipynb").read_text(encoding="utf-8"); _g = "assert torch.cuda.is_available(), 'Choose Settings > Accelerator > GPU T4 x2'"
assert _g in _t
(here / "kaggle_test_probs_cpu.ipynb").write_text(_t.replace(_g, "print('GPU' if torch.cuda.is_available() else 'CPU: slower, same result')"), encoding="utf-8")

# Round 3 of 18 Dec: the pre-trained encoder is what moved the leaderboard (5 epochs: 0.84717 against 0.82965 without it).
# Inputs additionally: version 1 of the pre-training notebook's output (the encoder `xlmr-large-news/`). 'NEWS' stands for that folder.
kfull("kaggle_news_round3.ipynb", "Sentiment: pre-trained XLM-R-large with 4 epochs, and with 5 epochs and another seed, on all rows, then test probabilities",
      [("news4ep", "NEWS", "news4ep", ["--epochs", "4"]), ("news5ep_s7", "NEWS", "news5ep", ["--epochs", "5", "--seed", "7"])])

# 18 Dec, 11:55: BGE-M3 alone is our best Sentiment file (0.85026 public against 0.83843 for plain XLM-R-large), so the same model is tried for Relevance.
# One notebook, two GPUs: the trial on our usual validation rows (for the comparison and the cutoff) and the training on all rows followed by test prediction.
KREL_FIND = r"""import os, shutil, subprocess, sys, time
import pandas as pd, torch
found = {}
for d, _, files in os.walk('/kaggle/input', followlinks=True):
    for f in files:
        if f.endswith('.csv') and '/notebooks/' not in d:
            with open(os.path.join(d, f), encoding='utf-8') as h: head = h.readline().strip()
            k = {'id,title,relevant': 'REL_TRAIN', 'p_0,p_1,id,y': 'REL_VAL', 'id,title': 'TEST'}.get(head)
            if k: found[k] = os.path.join(d, f)
for k in ['REL_TRAIN', 'REL_VAL', 'TEST']: assert k in found, 'Missing ' + k
assert torch.cuda.device_count() >= 2, 'Needs GPU T4 x2'
print('All good.', found, torch.cuda.get_device_name())"""
KREL_RUN = r"""W = '/kaggle/working'
base = [sys.executable, 'train.py', '--task', 'relevance', '--model', MODEL, '--data', found['REL_TRAIN'], '--out', f'{W}/runs', *SETTINGS]
name = MODEL.split('/')[-1]; full, trial = f'{W}/runs/relevance_{name}_full_s42', f'{W}/runs/relevance_{name}_valids_s42'
pred = [sys.executable, 'predict.py', '--task', 'relevance', '--model', f'{full}/model', '--input', found['TEST'], '--output', '/tmp/rel_labels.csv', '--probs', f'{W}/test_probs_relevance_{SHORT}.csv']
cmds = {'trial': ' '.join([*base, '--val_ids', found['REL_VAL']]), 'full': ' '.join([*base, '--full']) + ' && ' + ' '.join(pred)}
def text(n): return open(f'{W}/relevance_{SHORT}_{n}.log', encoding='utf-8', errors='replace').read().splitlines()
procs = {n: subprocess.Popen(c, shell=True, stdout=open(f'{W}/relevance_{SHORT}_{n}.log', 'w'), stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i)}) for i, (n, c) in enumerate(cmds.items())}
while any(p.poll() is None for p in procs.values()):
    time.sleep(300)
    for n in procs:
        l = [x for x in text(n) if x.startswith(('epoch', '===', 'saved')) or 'unique headlines' in x]
        print(n, '|', l[-1] if l else 'preparing', flush=True)
os.system(f'pip freeze > {W}/pip_freeze.txt')
for n, p in procs.items():
    print('\n#####', n, 'finished' if p.returncode == 0 else 'FAILED')
    print('\n'.join([x for x in text(n) if x.startswith(('torch', 'valids', 'training', 'model ', '===', 'saved'))] if p.returncode == 0 else text(n)[-30:]))
if os.path.exists(f'{trial}/val_probs.csv'): shutil.copy(f'{trial}/val_probs.csv', f'{W}/val_relevance_{SHORT}.csv')
out = f'{W}/test_probs_relevance_{SHORT}.csv'
if os.path.exists(out):
    ids = pd.read_csv(found['TEST'], keep_default_na=False).id.values; d = pd.read_csv(out)
    assert len(d) == len(ids) and (d.id.values == ids).all() and d.notna().all().all(), 'bad file: ' + out
    shutil.copy(f'{W}/pip_freeze.txt', full); shutil.make_archive(f'{W}/relevance_{SHORT}_full', 'zip', full)
shutil.rmtree(f'{W}/runs', ignore_errors=True)
print('\nfiles:', sorted(f for f in os.listdir(W) if f.endswith(('.zip', '.csv'))))"""
save("kaggle_relevance_bge_m3.ipynb", [
    md("# Relevance: BGE-M3, trial on the usual validation rows and training on all rows, then test probabilities\nKeep this notebook AND its datasets private. GPU T4 x2, Internet on. "
       "Inputs: the private datasets holding the Relevance `train.csv` with `val_relevance.csv`, and `test.csv`. Same settings as our XLM-R-large Relevance model (2 epochs). About 85 minutes."),
    code(KREL_FIND), code("!pip install -q sentencepiece protobuf tiktoken"), script("train.py"), script("predict.py"),
    code("MODEL, SHORT, SETTINGS = 'BAAI/bge-m3', 'bge_m3', ['--epochs', '2']"), code(KREL_RUN)])

# Round 3 as it actually ran (12:00): our two best public files, each repeated with another seed. The pre-trained encoder now comes from the private dataset
# `headlines-news` (a copy of version 1 of the pre-training notebook's output, made on the Kaggle site).
kfull("kaggle_seeds_round3.ipynb", "Sentiment: BGE-M3 (3 epochs) and pre-trained XLM-R-large (5 epochs), each with seed 7, on all rows, then test probabilities",
      [("bge_m3_s7", "BAAI/bge-m3", None, ["--seed", "7"]), ("news5ep_s7", "NEWS", "news5ep", ["--epochs", "5", "--seed", "7"])])

# 18 Dec, 12:05: BGE-M3 is our best plain model and pre-training on the training headlines was worth +0.0175 for XLM-R-large on the leaderboard,
# so: BGE-M3 pre-trained on the same headlines (same pretrain.py and exclusions as the XLM-R encoder), then our usual 3-epoch Sentiment recipe on all rows, then test.csv.
# Two chains, one per GPU: 1 and 2 epochs of pre-training. BGE-M3 is published without the masked-word layer, so that layer is copied from XLM-R-large (--lm_head_from).
KPRE_FIND = r"""import os, shutil, subprocess, sys, time
import pandas as pd, torch
found, heads = {}, {'id,title,relevant': 'REL_TRAIN', 'id,title,sentiment': 'SENT_TRAIN', 'p_0,p_1,id,y': 'REL_VAL', 'p_Neqativ,p_Neytral,p_Pozitiv,id,y': 'SENT_VAL', 'id,title': 'TEST'}
for d, _, files in os.walk('/kaggle/input', followlinks=True):
    for f in files:
        if f.endswith('.csv') and '/notebooks/' not in d:
            with open(os.path.join(d, f), encoding='utf-8') as h: k = heads.get(h.readline().strip())
            if k: found[k] = os.path.join(d, f)
for k in heads.values(): assert k in found, 'Missing ' + k
assert torch.cuda.device_count() >= 2, 'Needs GPU T4 x2'
print('All good.', found, torch.cuda.get_device_name())"""
KPRE_RUN = r"""W, py = '/kaggle/working', sys.executable
def chain(short, epochs):
    enc, tag = f'{W}/enc_{short}', short.replace('_', '-'); run = f'{W}/runs/sentiment_{tag}_full_s42'
    return run, ' && '.join([
        f"{py} pretrain.py --model {MODEL} --lm_head_from {HEAD} --epochs {epochs} --data {found['REL_TRAIN']} {found['SENT_TRAIN']} --exclude {found['REL_TRAIN']}={found['REL_VAL']} {found['SENT_TRAIN']}={found['SENT_VAL']} --out {enc}",
        f"{py} train.py --task sentiment --full --model {enc} --tag {tag} --data {found['SENT_TRAIN']} --out {W}/runs",
        f"{py} predict.py --task sentiment --model {run}/model --input {found['TEST']} --output /tmp/{short}_labels.csv --probs {W}/test_probs_sentiment_{short}.csv"])
def text(n): return open(f'{W}/{n}.log', encoding='utf-8', errors='replace').read().splitlines()
jobs = {s: chain(s, e) for s, e in JOBS}
procs = {n: subprocess.Popen(c, shell=True, stdout=open(f'{W}/{n}.log', 'w'), stderr=subprocess.STDOUT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(i)}) for i, (n, (_, c)) in enumerate(jobs.items())}
while any(p.poll() is None for p in procs.values()):
    time.sleep(300)
    for n in procs:
        l = [x for x in text(n) if x.startswith(('epoch', '===', 'saved')) or 'unique headlines' in x]
        print(n, '|', l[-1] if l else 'preparing', flush=True)
ids = pd.read_csv(found['TEST'], keep_default_na=False).id.values
os.system(f'pip freeze > {W}/pip_freeze.txt')
for n, p in procs.items():
    run, out = jobs[n][0], f'{W}/test_probs_sentiment_{n}.csv'; ok = p.returncode == 0 and os.path.exists(out)
    print('\n#####', n, 'finished' if ok else 'FAILED')
    print('\n'.join([x for x in text(n) if x.startswith(('torch', 'headlines', 'training', 'model ', '===', 'saved'))] if ok else text(n)[-30:]))
    if ok:
        d = pd.read_csv(out); assert len(d) == len(ids) and (d.id.values == ids).all() and d.notna().all().all(), 'bad file: ' + out
        shutil.copy(f'{W}/pip_freeze.txt', run); shutil.copy(f'{W}/enc_{n}/pretrain_info.json', run); shutil.make_archive(f'{W}/sentiment_{n}_full', 'zip', run)
shutil.rmtree(f'{W}/runs', ignore_errors=True)
print('\nfiles:', sorted(f for f in os.listdir(W) if f.endswith(('.zip', '.csv'))))"""
save("kaggle_bge_pretrain.ipynb", [
    md("# Sentiment: BGE-M3 pre-trained on the training headlines (1 and 2 epochs), then 3 epochs on all rows, then test probabilities\nKeep this notebook AND its datasets private. GPU T4 x2, Internet on. "
       "Inputs: the three private datasets (Sentiment and Relevance `train.csv` with their validation id files, and `test.csv`). The pre-training reads training headlines only, without labels, and leaves out the validation headlines exactly as the XLM-R pre-training did. Nothing is fitted on `test.csv`."),
    code(KPRE_FIND), code("!pip install -q sentencepiece protobuf tiktoken"), script("train.py"), script("pretrain.py"), script("predict.py"),
    code("MODEL, HEAD = 'BAAI/bge-m3', 'FacebookAI/xlm-roberta-large'\nJOBS = [('bge_m3_pre1', 1), ('bge_m3_pre2', 2)]  # (short name, epochs of pre-training), one chain per GPU"), code(KPRE_RUN)])

# Code package: the CPU inference run the README must report (wall-clock time, peak memory), with the package's own inference/predict.py, Internet OFF, no GPU.
# One notebook per model. Its submission.csv is compared locally, row by row, with the file we uploaded.
KCPU = r"""import os, sys, json, time, zipfile, shutil, subprocess, resource, platform
TEST = SRC = None
for d, sub, files in os.walk('/kaggle/input', followlinks=True):
    for f in files:
        if f == 'test.csv' and '/notebooks/' not in d: TEST = os.path.join(d, f)
        if f == NAME + '.zip': SRC = os.path.join(d, f)
    if os.path.basename(d) == NAME and os.path.exists(f'{d}/model/config.json'): SRC = SRC or d
assert TEST and SRC, (TEST, SRC)
S = f'/kaggle/working/solution/{TASK}'; os.makedirs(f'{S}/inference', exist_ok=True); shutil.copy('predict.py', f'{S}/inference/predict.py')
if SRC.endswith('.zip'): zipfile.ZipFile(SRC).extractall('/tmp/run'); SRC = '/tmp/run'
shutil.copytree(f'{SRC}/model', f'{S}/model')
if CUTOFF is not None: json.dump({'cutoff': CUTOFF}, open(f'{S}/model/decision.json', 'w'))
print('model files:', {f: os.path.getsize(f'{S}/model/{f}') for f in sorted(os.listdir(f'{S}/model'))})
env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}
t0 = time.time()
r = subprocess.run([sys.executable, 'inference/predict.py', '--model', 'model/', '--input', TEST, '--output', '/kaggle/working/submission.csv', '--probs', '/kaggle/working/probs_cpu.csv'], cwd=S, env=env)
wall, peak = time.time() - t0, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024 ** 2
cpu = [l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')]
ram = [l for l in open('/proc/meminfo') if l.startswith('MemTotal')][0].split()[1]
info = {'name': NAME, 'task': TASK, 'cutoff': CUTOFF, 'returncode': r.returncode, 'wall_clock_min': round(wall / 60, 1), 'peak_memory_gb': round(peak, 2),
        'cpu': cpu[0], 'cores': len(cpu), 'ram_gb': round(int(ram) / 1024 ** 2, 1), 'python': platform.python_version(), 'os': platform.platform(), 'gpu_visible': False, 'internet': 'off'}
import torch, transformers; info.update(torch=torch.__version__, transformers=transformers.__version__)
json.dump(info, open('/kaggle/working/cpu_inference.json', 'w'), indent=1); print(json.dumps(info, indent=1))
os.system('pip freeze > /kaggle/working/pip_freeze_cpu.txt'); shutil.rmtree('/kaggle/working/solution')"""
def kcpu(name, task, cutoff):
    lab = '["Neqativ", "Neytral", "Pozitiv"]' if task == "sentiment" else "[0, 1]"
    pred = (here.parent / "package" / "predict_template.py").read_text(encoding="utf-8").replace("__TITLE__", task.capitalize()).replace("__TASK__", task).replace("__LABELS__", lab)
    save(f"kaggle_cpu_check_{name}.ipynb", [md(f"# CPU inference check for the code package: `{name}`\nNo GPU, Internet off. Runs the package's `inference/predict.py` once on `test.csv` and records wall-clock time and peak memory. Keep private."),
                                           code("%%writefile predict.py\n" + pred), code(f"NAME, TASK, CUTOFF = {name!r}, {task!r}, {cutoff!r}"), code(KCPU)])
kcpu("sentiment_bge_m3_full", "sentiment", None); kcpu("sentiment_news5ep_full", "sentiment", None); kcpu("relevance_news_full", "relevance", 0.30)
kcpu("relevance_bge_m3_full", "relevance", 0.30)

# Code package assembly on Kaggle (CPU, Internet off): the weights never pass through the laptop.
# Inputs: private dataset `headlines-package` (the tree made by package/build.py, without weights), `headlines-c` (test.csv, for a 300-row smoke test only),
# and the outputs of the training notebooks that hold the weights. Writes mose_<username>_rank<N>.zip with one top-level folder solution/.
KASM = r"""import os, sys, json, shutil, zipfile, subprocess
import pandas as pd
W, SOL, TEST, Z, D = '/kaggle/working', None, None, {}, {}
for d, sub, files in os.walk('/kaggle/input', followlinks=True):
    if 'DECLARATION.md' in files and '/notebooks/' not in d: SOL = d
    for f in files:
        if f == 'test.csv' and '/notebooks/' not in d: TEST = os.path.join(d, f)
        if f.endswith('_full.zip'): Z[f[:-4]] = os.path.join(d, f)
    if os.path.basename(d).endswith('_full') and os.path.exists(f'{d}/model/config.json'): D[os.path.basename(d)] = d
assert SOL and TEST, (SOL, TEST)
meta = json.load(open(f'{SOL}/PACKAGE.json')); print('tree:', SOL, meta, '| weights found:', sorted(Z) + sorted(D))
shutil.copytree(SOL, f'{W}/solution'); os.remove(f'{W}/solution/PACKAGE.json')
pd.read_csv(TEST, keep_default_na=False).head(300).to_csv('/tmp/test300.csv', index=False)
for task in ['sentiment', 'relevance']:
    S = f'{W}/solution/{task}'; w = json.load(open(f'{S}/model/WEIGHTS.json')); os.remove(f'{S}/model/WEIGHTS.json'); name = w['weights']
    if name in Z: zipfile.ZipFile(Z[name]).extractall(f'/tmp/{name}'); src = f'/tmp/{name}'
    else: src = D[name]
    for f in os.listdir(f'{src}/model'): shutil.copy(f'{src}/model/{f}', f'{S}/model/{f}')
    if w['cutoff'] is not None: json.dump({'cutoff': w['cutoff']}, open(f'{S}/model/decision.json', 'w'))
    os.makedirs(f'{S}/model_info', exist_ok=True)
    for f in ['info.json', 'pip_freeze.txt', 'pretrain_info.json']:
        if os.path.exists(f'{src}/{f}'): shutil.copy(f'{src}/{f}', f'{S}/model_info/{f}')
    r = subprocess.run([sys.executable, 'inference/predict.py', '--model', 'model/', '--input', '/tmp/test300.csv', '--output', '/tmp/out300.csv'], cwd=S, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''}, capture_output=True, text=True)
    print(task, name, '|', (r.stdout.strip().splitlines() or [r.stderr[-800:]])[-1])
    a, b = pd.read_csv('/tmp/out300.csv'), pd.read_csv(f'{S}/submission.csv').head(len(pd.read_csv('/tmp/out300.csv')))
    assert (a.id.values == b.id.values).all(); same = int((a.label.astype(str) == b.label.astype(str)).sum()); print(f'  smoke test: {same} of {len(a)} first rows equal to submission.csv')
    assert same >= len(a) - 2, 'the weights do not reproduce submission.csv'
    if name in Z: shutil.rmtree(f'/tmp/{name}')
out = f"{W}/mose_{meta['username']}_rank{meta['rank']}"
shutil.make_archive(out, 'zip', root_dir=W, base_dir='solution')
print('\ncontents:'); [print(' ', os.path.relpath(os.path.join(d, f), W), os.path.getsize(os.path.join(d, f))) for d, _, fs in os.walk(f'{W}/solution') for f in sorted(fs)]
shutil.rmtree(f'{W}/solution'); print('\nwritten:', out + '.zip', round(os.path.getsize(out + '.zip') / 1e9, 2), 'GB')"""
save("kaggle_package_assemble.ipynb", [md("# Assemble the code package (weights added on Kaggle)\nCPU, Internet off. Keep private."), code(KASM)])

# Colab (CPU is enough): copy the finished package zip from the Kaggle assembly notebook's output straight into Google Drive, cloud to cloud.
save("colab_fetch_package.ipynb", [
    md("# Copy the code package from Kaggle to Google Drive\nCPU runtime is enough. Run the cells in order. The Kaggle token is typed into a hidden box, used only inside this session and deleted in the last cell. Keep this notebook private."),
    code("from google.colab import drive\ndrive.mount('/content/drive')"),
    code("import getpass, os, pathlib\nt = getpass.getpass('Paste your Kaggle API token (starts with KGAT_) and press Enter: ').strip()\n"
         "p = pathlib.Path.home() / '.kaggle'; p.mkdir(exist_ok=True); (p / 'access_token').write_text(t); os.chmod(p / 'access_token', 0o600); del t\n"
         "!pip install -q kaggle==2.2.5 six\n!kaggle kernels status YOUR_KAGGLE_USER/headlines-package-assemble"),
    code("import glob, hashlib, os, shutil, zipfile\n!rm -rf /content/pkg && mkdir -p /content/pkg && cd /content/pkg && kaggle kernels output YOUR_KAGGLE_USER/headlines-package-assemble -p . --file-pattern 'mose_.*\\.zip$'\n"
         "z = glob.glob('/content/pkg/mose_*.zip'); assert len(z) == 1, z\n"
         "names = zipfile.ZipFile(z[0]).namelist(); assert all(n.startswith('solution/') for n in names), 'unexpected layout'\n"
         "dst = '/content/drive/MyDrive/' + os.path.basename(z[0]); shutil.copy(z[0], dst)\n"
         "h = hashlib.sha256(); [h.update(b) for b in iter(lambda f=open(dst, 'rb'): f.read(1 << 24), b'')]\n"
         "print('\\nIn your Drive:', dst, '|', round(os.path.getsize(dst) / 1e9, 2), 'GB | sha256', h.hexdigest())\nprint('\\n'.join(sorted(n for n in names if not n.endswith('/'))))"),
    code("os.remove(os.path.expanduser('~/.kaggle/access_token')); print('token removed from this session')"),
])
