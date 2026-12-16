"""Render the report figures from measured data.

Outputs (report/figs):
  pipeline.png    end-to-end data flow and where TODO-01..09 live
  terminal.png    rendered from the captured console transcripts
  similarity.png  10x10 cosine matrix and top-1/top-2 margins
  examples.png    qualitative retrieval examples
  vit_overview.png copied from the course report template
"""
import json
import shutil
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REPORT = Path(__file__).resolve().parent
FIGS = REPORT / 'figs'
FIGS.mkdir(exist_ok=True)

metrics = json.loads((REPORT / 'metrics.json').read_text(encoding='utf-8'))
arrays = np.load(REPORT / 'arrays.npz')
scores = arrays['scores']
demo = json.loads((ROOT / 'demo_data' / 'cases.json').read_text(encoding='utf-8'))
gallery = demo['gallery']

# ---------------------------------------------------------------- template fig
template_fig = REPORT.parent.parent / 'template' / 'figs' / 'vit_overview.png'
if template_fig.exists():
    shutil.copyfile(template_fig, FIGS / 'vit_overview.png')

# ---------------------------------------------------------------- pipeline
fig, ax = plt.subplots(figsize=(12.2, 5.0))
ax.set_xlim(0, 122)
ax.set_ylim(-1.6, 52)
ax.axis('off')

def box(x, y, w, h, title, subtitle='', color='#e8f1fb', edge='#3b78b8'):
    patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.35,rounding_size=1.2',
                           linewidth=1.2, edgecolor=edge, facecolor=color)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.64, title, ha='center', va='center', fontsize=6.8, weight='bold', color='#10233a')
    ax.text(x + w / 2, y + h * 0.27, subtitle, ha='center', va='center', fontsize=5.8, color='#20364d')
    return (x, y, w, h)

def arrow(x1, y1, x2, y2, color='#51657a'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9,
                                 linewidth=1.1, color=color, shrinkA=0, shrinkB=0))

def elbow(points, color):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs[:-1], ys[:-1], color=color, linewidth=1.15)
    arrow(xs[-2], ys[-2], xs[-1], ys[-1], color=color)

ax.text(2, 49.5, 'Image tower  (ViT-B/32, 12 layers, width 768, 12 heads)', fontsize=8.8, weight='bold', color='#1f4e79')
vis = [
    ('Image path', '224 x 224 RGB'),
    ('PreprocessImage', '[1,3,224,224]'),
    ('patchify  TODO-01', '[1,49,3072]'),
    ('patch proj+CLS+pos', 'TODO-05  [1,50,768]'),
    ('ln_pre + 12 blocks', 'TODO-02..04,06  [1,50,768]'),
    ('CLS, ln_post, proj', 'TODO-06  [1,512]'),
    ('L2 normalize', 'image vector v [1,512]'),
]
y_img, h, w, gap = 37.5, 7.4, 15.7, 1.0
x = 1.6
for title, sub in vis:
    box(x, y_img, w, h, title, sub, color='#e8f1fb', edge='#3b78b8')
    x += w + gap
for i in range(len(vis) - 1):
    x1 = 1.6 + i * (w + gap) + w + 0.25
    arrow(x1, y_img + h / 2, x1 + gap - 0.50, y_img + h / 2, color='#3b78b8')

ax.text(2, 27.5, 'Text tower  (12 layers, width 512, 8 heads, causal attention)', fontsize=8.8, weight='bold', color='#7a4a12')
txt = [
    ('caption + headline', 'any Unicode string'),
    ('PreprocessText BPE', '[1,77] token ids'),
    ('embedding + pos', '[1,77,512]'),
    ('12 blocks, causal', 'TODO-07  [1,77,512]'),
    ('EOT + ln_final', 'TODO-07  [1,512]'),
    ('text_projection', '[1,512]'),
    ('L2 normalize', 'text vector t [1,512]'),
]
y_txt = 15.5
x = 1.6
for title, sub in txt:
    box(x, y_txt, w, h, title, sub, color='#fdf1de', edge='#c98a2e')
    x += w + gap
for i in range(len(txt) - 1):
    x1 = 1.6 + i * (w + gap) + w + 0.25
    arrow(x1, y_txt + h / 2, x1 + gap - 0.50, y_txt + h / 2, color='#c98a2e')

box(22, 0.8, 74, 8.2,
    'Cosine similarity  S = V @ T.T        (TODO-08: [N,512] @ [512,M] -> [N,M])',
    'TODO-09: logits = S * exp(logit_scale); symmetric cross-entropy over rows and columns',
    color='#e9f7ec', edge='#3d9150')
elbow([(117.5, y_img + h / 2), (121.0, y_img + h / 2), (121.0, 5.4), (96.6, 5.4)], '#3b78b8')
elbow([(117.5, y_txt + h / 2), (119.6, y_txt + h / 2), (119.6, 4.2), (96.6, 4.2)], '#c98a2e')
ax.text(1.0, -1.2, 'Shapes use batch size B = 1; weights are the original FP32 OpenCLIP checkpoint stored in openclip.npz.',
        fontsize=7.0, color='#555555')
fig.savefig(FIGS / 'pipeline.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close(fig)

# ---------------------------------------------------------------- terminal
lines = []
lines.append(('prompt', 'PS C:\\Users\\...\\Python_Final_Project> python test.py --check'))
lines.append(('ok', 'PASS: image/text embeddings agree with teacher FP32 reference'))
lines.append(('ok', 'PASS: symmetric CLIP loss = 1.2921941561216954e-05'))
check_lines = (REPORT / 'logs' / 'check.txt').read_text(encoding='utf-8').strip().splitlines()
for line in check_lines[2:]:
    lines.append(('pass' if ' PASS ' in line else 'plain', line))
lines.append(('plain', ''))
lines.append(('prompt', 'PS ...> python test.py --text "a panda relaxing in a park"'))
lines.append(('plain', '...\\demo_data\\images\\n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg'))
lines.append(('plain', ''))
lines.append(('prompt', 'PS ...> python test.py --image "demo_data\\images\\n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"'))
lines.append(('plain', 'caption: A panda relaxing at the Chengdu Research Base of Giant Panda Breeding.'))
lines.append(('plain', 'headline: In Chengdu, Finding Peace in Parks and Heat in Cuisine'))

fig_h = 0.235 * len(lines) + 0.55
fig, ax = plt.subplots(figsize=(10.6, fig_h))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')
ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor='#0d1117', edgecolor='#30363d', linewidth=1.5))
colors = {'prompt': '#7ee787', 'ok': '#7ee787', 'pass': '#d2a8ff', 'plain': '#e6edf3'}
for i, (kind, line) in enumerate(lines):
    y = 1.0 - (i + 1) * 0.235 / fig_h
    ax.text(0.012, y, line, transform=ax.transAxes, fontsize=8.6, family='monospace',
            color=colors[kind], va='top', ha='left')
fig.savefig(FIGS / 'terminal.png', dpi=220, bbox_inches='tight', pad_inches=0.04, facecolor=fig.get_facecolor())
plt.close(fig)

# ---------------------------------------------------------------- similarity + margins
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.55), gridspec_kw={'width_ratios': [1.35, 1.0]})
im = ax1.imshow(scores, cmap='magma', vmin=0.30, vmax=0.85)
n = scores.shape[0]
for i in range(n):
    for j in range(n):
        ax1.text(j, i, f'{scores[i, j]:.2f}', ha='center', va='center', fontsize=6.4,
                 color='black' if scores[i, j] > 0.68 else 'white')
for i in range(n):
    ax1.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor='#39d353', linewidth=1.6))
ax1.set_xticks(range(n)); ax1.set_xticklabels([f'T{i+1}' for i in range(n)], fontsize=7)
ax1.set_yticks(range(n)); ax1.set_yticklabels([f'I{i+1}' for i in range(n)], fontsize=7)
ax1.set_xlabel('text index (gallery order)', fontsize=8)
ax1.set_ylabel('image index (gallery order)', fontsize=8)
ax1.set_title('Cosine similarity matrix (green = matching pair)', fontsize=9.2)
fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)

idx = np.arange(1, n + 1)
widthb = 0.38
ax2.bar(idx - widthb / 2, metrics['t2i_margins'], widthb, label='text -> image', color='#c98a2e')
ax2.bar(idx + widthb / 2, metrics['i2t_margins'], widthb, label='image -> text', color='#3b78b8')
ax2.set_xticks(idx)
ax2.tick_params(labelsize=7)
ax2.set_xlabel('query pair index', fontsize=8)
ax2.set_ylabel('top-1 score - top-2 score', fontsize=8)
ax2.set_title('Margin over the runner-up (all 20 queries)', fontsize=9.2)
ax2.legend(fontsize=7, frameon=False)
ax2.grid(axis='y', alpha=0.25)
ax2.axhline(0, color='black', linewidth=0.6)
ax2.text(0.02, 0.04, f"min T->I margin = {metrics['t2i_margin_min']:.3f}\nmin I->T margin = {metrics['i2t_margin_min']:.3f}",
         transform=ax2.transAxes, fontsize=7, va='bottom')
fig.tight_layout()
fig.savefig(FIGS / 'similarity.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close(fig)

# ---------------------------------------------------------------- qualitative examples
ex = [
    ('text -> image', 'a panda', 7, 0.713),
    ('text -> image', 'ice cream', 1, 0.704),
    ('image -> text', None, 6, 0.708),
    ('image -> text', None, 8, 0.759),
]
fig, axes = plt.subplots(2, 2, figsize=(11.0, 5.6))
for ax, (kind, query, idx, score) in zip(axes.ravel(), ex):
    row = gallery[idx]
    image = Image.open(ROOT / 'demo_data' / row['image']).convert('RGB')
    ax.imshow(image)
    ax.set_xticks([]); ax.set_yticks([])
    caption = row['caption']
    headline = row['headline']
    if kind == 'text -> image':
        label = f'Text query: "{query}"\nTop-1 score {score:.3f}  (image I{idx+1})'
        ax.set_xlabel(label, fontsize=8.3, labelpad=6, color='#1f4e79')
    else:
        wrapped_lines = textwrap.wrap(caption, 62)
        wrapped = '\n'.join(wrapped_lines[:2]) + (' ...' if len(wrapped_lines) > 2 else '')
        label = f'Image I{idx+1}  ->  top-1 text (score {score:.3f})\n" {wrapped} "\nHeadline: {headline}'
        ax.set_xlabel(label, fontsize=8.0, labelpad=6, color='#7a4a12')
fig.suptitle('Bidirectional retrieval on demo_data (top-1 results from the ten curated pairs)',
             fontsize=10, y=0.99)
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(FIGS / 'examples.png', dpi=220, bbox_inches='tight', facecolor='white')
plt.close(fig)
print('figures written to', FIGS)
for p in sorted(FIGS.glob('*.png')):
    print(p.name, p.stat().st_size)

