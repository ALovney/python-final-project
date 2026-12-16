"""Measure the completed encoders on the 10 curated demo pairs.

Writes report/metrics.json and report/arrays.npz; run from anywhere:
    python report/measure.py
"""
import json
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))

from clip import CLIP

out_dir = Path(__file__).resolve().parent
model = CLIP()
with (ROOT / 'demo_data' / 'cases.json').open(encoding='utf-8') as f:
    demo = json.load(f)
gallery = demo['gallery']
with np.load(ROOT / 'demo_data' / 'reference.npz', allow_pickle=False) as ref:
    reference = {k: ref[k] for k in ref.files}

tokens = model.preprocess_text([row['text'] for row in gallery])
tokens_equal = bool((tokens == reference['tokens']).all())

t0 = time.perf_counter()
image_times = []
image_embeddings = []
for row in gallery:
    start = time.perf_counter()
    image_embeddings.append(model.encode_image(ROOT / 'demo_data' / row['image']))
    image_times.append(time.perf_counter() - start)
images = np.concatenate(image_embeddings)

text_times = []
text_embeddings = []
for row in gallery:
    start = time.perf_counter()
    text_embeddings.append(model.encode_text(row['text']))
    text_times.append(time.perf_counter() - start)
texts = np.concatenate(text_embeddings)

scores = model.similarity(images, texts)
loss = float(model.contrastive_loss(images, texts))

def err(a, b):
    d = np.abs(a - b)
    return float(d.max()), float(d.mean())

img_max, img_mean = err(images, reference['image_embeddings'])
txt_max, txt_mean = err(texts, reference['text_embeddings'])

n = len(gallery)
t2i_ok = [int(np.argmax(scores[:, j])) == j for j in range(n)]
i2t_ok = [int(np.argmax(scores[i, :])) == i for i in range(n)]
diag = np.diag(scores)
t2i_second = []
i2t_second = []
for j in range(n):
    col = scores[:, j].copy()
    col[j] = -np.inf
    t2i_second.append(float(col.max()))
for i in range(n):
    row = scores[i, :].copy()
    row[i] = -np.inf
    i2t_second.append(float(row.max()))
t2i_margin = diag - np.array(t2i_second)
i2t_margin = diag - np.array(i2t_second)

params = {k: v for k, v in model.weights.items() if v.dtype.kind == 'f'}
visual_params = sum(v.size for k, v in params.items() if k.startswith('visual.'))
text_params = sum(v.size for k, v in params.items() if not k.startswith('visual.'))
total_params = sum(v.size for v in params.values())

# Ablation: drop the causal mask in the text tower (diagnostic only, not submitted code).
te = model.text_encoder
x = te.embed(tokens)
for block in te.blocks:
    x = block(x, causal=False)
x = te.post_norm(x)
eot = []
for row in tokens:
    pos = 0
    while int(row[pos]) != 49407:
        pos += 1
    eot.append(pos)
pooled = np.stack([x[i, eot[i], :] for i in range(x.shape[0])], axis=0)
nocausal_out = pooled @ te.projection
lengths = np.sqrt((nocausal_out * nocausal_out).sum(axis=-1, keepdims=True))
lengths[lengths < 1e-12] = 1e-12
nocausal_out = nocausal_out / lengths
ab_scores = model.similarity(images, nocausal_out)
ab_max, ab_mean = err(nocausal_out, reference['text_embeddings'])
ab_t2i = sum(int(np.argmax(ab_scores[:, j])) == j for j in range(n))
ab_i2t = sum(int(np.argmax(ab_scores[i, :])) == i for i in range(n))
ab_diag = np.diag(ab_scores)

metrics = dict(
    python_tokens_equal=tokens_equal,
    image_max_abs_err=img_max, image_mean_abs_err=img_mean,
    text_max_abs_err=txt_max, text_mean_abs_err=txt_mean,
    loss=loss,
    logit_scale=float(np.exp(model.weights['logit_scale'])),
    logit_scale_raw=float(model.weights['logit_scale']),
    total_params=int(total_params), visual_params=int(visual_params), text_params=int(text_params),
    image_time_mean=float(np.mean(image_times)), image_time_min=float(np.min(image_times)), image_time_max=float(np.max(image_times)),
    text_time_mean=float(np.mean(text_times)), text_time_min=float(np.min(text_times)), text_time_max=float(np.max(text_times)),
    t2i_correct=int(sum(t2i_ok)), i2t_correct=int(sum(i2t_ok)),
    diag_min=float(diag.min()), diag_max=float(diag.max()), diag_mean=float(diag.mean()),
    offdiag_max=float(np.max(scores - np.diag(diag))),
    t2i_second_max=float(max(t2i_second)), i2t_second_max=float(max(i2t_second)),
    t2i_margin_min=float(t2i_margin.min()), i2t_margin_min=float(i2t_margin.min()),
    t2i_margins=[float(v) for v in t2i_margin], i2t_margins=[float(v) for v in i2t_margin],
    t2i_second=[float(v) for v in t2i_second], i2t_second=[float(v) for v in i2t_second],
    diag=[float(v) for v in diag],
    ablation_nocausal=dict(text_max_abs_err=ab_max, text_mean_abs_err=ab_mean,
                           t2i_correct=int(ab_t2i), i2t_correct=int(ab_i2t),
                           diag_mean=float(ab_diag.mean()), diag_min=float(ab_diag.min()),
                           diag_max=float(ab_diag.max())),
)
(out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
np.savez(out_dir / 'arrays.npz', scores=scores, diag=diag,
         image_embeddings=images, text_embeddings=texts, nocausal_scores=ab_scores)
print(json.dumps(metrics, indent=2))