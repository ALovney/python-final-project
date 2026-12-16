# NumPy OpenCLIP ViT-B/32 — 图文双向检索（期末大作业）

用**纯 NumPy** 实现真实微调后的 OpenCLIP ViT-B/32 双塔前向推理：给定一句话返回最匹配的图片（text → image），给定一张图片返回最匹配的 caption + headline（image → text）。模型权重、BPE 分词器、图像预处理与评测脚本来自课程发放的骨架，补全了其中 9 个练习、45 个步骤空位；没有调用 PyTorch / open_clip / SciPy。

仓库地址：<https://github.com/ALovney/python-final-project>

## 1. 完成情况

| 练习 | 位置 | 步骤 | 内容 | 状态 |
| --- | --- | ---: | --- | --- |
| TODO-01 | `image_encoder.py` · `ImageEncoder.patchify` | 3 | `[B,3,224,224]` → 49 个 32×32 patch → `[B,49,3072]` | 完成 |
| TODO-02 | `image_encoder.py` · `MultiHeadAttention.split_heads` | 2 | 拆头 `[B,L,D]` → `[B,H,L,64]` | 完成 |
| TODO-03 | `image_encoder.py` · `MultiHeadAttention.__call__` | 16 | QKV 投影、缩放点积、因果遮罩、稳定 softmax、拼头、输出投影 | 完成 |
| TODO-04 | `image_encoder.py` · `TransformerBlock.__call__` | 8 | Pre-LN 残差块（attention 与 MLP 两条残差） | 完成 |
| TODO-05 | `image_encoder.py` · `ImageEncoder.embed` | 3 | patch 线性投影、拼 CLS、加位置编码 → `[B,50,768]` | 完成 |
| TODO-06 | `image_encoder.py` · `ImageEncoder.__call__` | 10 | `ln_pre`、12 层 Transformer、取 CLS、`ln_post`、`visual.proj`、L2 归一化 | 完成 |
| TODO-07 | `text_encoder.py` · `TextEncoder.__call__` | 13 | 12 层因果 Transformer、取首个 EOT=49407、`text_projection`、L2 归一化 | 完成 |
| TODO-08 | `clip.py` · `CLIP.similarity` | 1 | 余弦相似度矩阵 `images @ texts.T` | 完成 |
| TODO-09 | `clip.py` · `CLIP.contrastive_loss` | 10 | 对称 CLIP 交叉熵（图像→文本、文本→图像两个方向） | 完成 |

`preprocess_image.py`、`preprocess_text.py`、`test.py`、`demo_data/` 未改动。所有空位只填 `[TODO-XX]` 行，保留原有步骤、注释与调用结构。

## 2. 目录结构

```
Python_Final_Project/
├── clip.py               # CLIP 封装：加载权重、编码、similarity、contrastive_loss、rank
├── image_encoder.py      # LayerNorm / MultiHeadAttention / GELU / TransformerBlock / ImageEncoder
├── text_encoder.py       # TextEncoder：BPE 嵌入 + 因果 Transformer + EOT 池化
├── preprocess_image.py   # PIL 最短边 bicubic 缩放 + 中心裁剪 + CLIP 均值方差归一化（提供）
├── preprocess_text.py    # 原始 49408 词 byte-level BPE 分词与 77 长度截断（提供）
├── test.py               # 参考数值校验 + 10 个双向检索用例 + 交互式 CLI（提供）
├── openclip.npz          # 微调权重（151,277,313 个 FP32 参数，613 MB，见第 4 节）
├── data.csv              # 20,000 条原始图文记录（caption / headline / url / image_path）
├── demo_data/
│   ├── images/           # 10 张本地演示图片（512 px JPEG）
│   ├── cases.json        # 5 个 text→image 与 5 个 image→text 用例
│   ├── reference.npz     # 教师端独立 FP32 参考嵌入与 token 校验
│   ├── data.csv          # 10 条演示记录
│   └── rebuild.py        # 恢复演示数据的脚本
├── report/
│   ├── final-report.tex  # 实验报告 LaTeX 源码（SZU 模板，XeLaTeX 编译）
│   ├── figs/             # 报告插图（5 张 PNG）
│   ├── logs/             # 真实终端输出记录（--check、单条查询、交互）
│   ├── measure.py        # 复现全部数值指标与消融实验
│   └── make_figures.py   # 由 metrics.json / arrays.npz / 日志重绘全部插图
├── requirements.txt      # 运行依赖（numpy、Pillow）
├── requirements-report.txt # 仅重绘报告图时需要（matplotlib）
└── README.md
```

## 3. 环境（实测版本）

| 组件 | 版本 |
| --- | --- |
| 操作系统 | Windows 11 (10.0.26200) |
| Python | 3.13.16 |
| NumPy | 2.5.5 |
| Pillow | 13.0.0 |
| matplotlib（仅重绘报告图） | 3.11.2 |
| 模型权重 | `openclip.npz`，613,030,292 字节，151,277,313 个 FP32 参数 |

安装与运行：

```powershell
python -m pip install -r requirements.txt
python test.py --check          # 参考数值校验 + 10 个双向检索用例
python test.py --text "a panda relaxing in a park"
python test.py --image "demo_data\images\n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python test.py                  # 交互模式：输入文字或粘贴图片路径，q 退出
```

`test.py` 顶部设置了 `OPENBLAS_NUM_THREADS=4`，限制 BLAS 线程数，避免小矩阵运算的线程竞争。

## 4. 权重与数据获取

- **`openclip.npz`（613 MB）不提交到 GitHub**：GitHub 单文件上限 100 MB。请从课程发放的 `Python_Final_Project.zip`（或畅课平台课程资料）解压得到，放在本目录 `clip.py` 同级即可；`clip.py` 默认按 `Path(__file__).parent / 'openclip.npz'` 加载。该文件内含微调后的 FP32 权重、原始 BPE merges 与 metadata，无需联网下载任何预训练模型。
- **`demo_data/`（10 张图、10 条文本、`reference.npz`）随仓库提交**，可直接运行 `python test.py --check`。
- 若演示图片丢失，可执行 `python demo_data/rebuild.py` 按 `data.csv` 的 SHA-256 校验并重建（需要课程数据源，见 `demo_data/README.md`）。
- `data.csv` 保留全部 20,000 条原始记录（article_id、caption、headline、url、image_path 等）；本次实验的图库只使用 `demo_data` 的 10 个候选，未使用 20k 全量图库与 `datasets/` 目录，因此未运行 `--full-gallery`。

## 5. 实现要点

- **权重布局**：OpenCLIP 线性层权重为 `[out, in]`，计算 `x @ W.T + b`；最后的 `visual.proj` 与 `text_projection` 为 `[in, out]`，直接 `@` 不转置。
- **图像塔 ViT-B/32**：`patchify` 用 reshape `[B,3,7,32,7,32]` → transpose `(0,2,4,1,3,5)` → `[B,49,3072]`；`conv1.weight` 重排为 `[768,3072]` 后做线性投影；CLS 用 `np.tile` 复制并 `np.concatenate` 到序列首位；位置编码 `[50,768]` 直接广播相加；12 层后取 `x[:,0,:]`，`ln_post` 后乘 `visual.proj`，L2 归一化（长度下限 `1e-12`）。
- **文本塔**：原始 BPE 词表 49,408（SOT=49406，EOT=49407），输入 `[B,77]`；词嵌入 + 位置编码 `[77,512]`；12 层因果注意力（上三角置 `-1e9`，无 padding mask），`ln_final` 后按每行**第一个** EOT 位置池化，`text_projection` 投影后 L2 归一化。
- **注意力**：`qkv = x @ W.T + b` 一次投影后切三段；每头 64 维，`scores = Q K^T / sqrt(64)`；softmax 先减行最大值再 `exp`，按行和归一；`out = softmax @ V` 后转置拼头，再过 `out_proj`。
- **Transformer 块**：Pre-LN 结构：`x = x + attn(norm1(x))`，`x = x + fc2(gelu(fc1(norm2(x))))`；GELU 使用骨架提供的 `math.erf` 精确实现。
- **相似度与损失**：`S = images @ texts.T`（已归一化，即余弦相似度）；logits = `S * exp(logit_scale)`（实测 `logit_scale=4.60517`，`exp=100.0`）；对行方向与列方向各做一次“减行最大 → log(sum(exp)) − 对角元素”，平均两个方向的平均损失并返回 Python `float`。

## 6. 验证结果（可复现）

运行 `python test.py --check`，输出见 `report/logs/check.txt` 与报告 Figure 3：

- `PASS: image/text embeddings agree with teacher FP32 reference`（容差 `rtol=5e-4, atol=5e-5`）
- `PASS: symmetric CLIP loss = 1.2921941561216954e-05`
- 10 个精选双向检索用例全部通过（T2I-01..05、I2T-01..05）
- `Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.`

补充实测（`python report/measure.py`，结果在 `report/metrics.json`）：

| 指标 | 图像嵌入 | 文本嵌入 |
| --- | ---: | ---: |
| 与教师参考的最大绝对误差 | 3.61 × 10⁻⁷ | 2.53 × 10⁻⁷ |
| 平均绝对误差 | 6.01 × 10⁻⁸ | 4.22 × 10⁻⁸ |
| 单次编码耗时（均值 / 范围） | 0.557 s（0.425–0.783） | 0.410 s（0.347–0.535） |

- 参数统计：visual 87,849,216 + text 63,428,097 = **151,277,313**，与课程给出的参数量一致。
- 10×10 相似度矩阵：对角均值 0.782（最小 0.743、最大 0.812），非对角最大值 0.679；Top-1 相对 Top-2 的最小间隔：text→image 0.0989，image→text 0.0962（20 个查询全部 Top-1 正确）。
- 消融（仅诊断、未写入提交代码）：去掉文本塔因果遮罩后，文本嵌入最大绝对误差升至 0.197，文本→图像仅 1/10、图像→文本仅 4/10 正确，对角均值降到 0.604——说明因果遮罩是保证 EOT 位置语义正确所必需的。

**说明**：10 个用例是课程从全量池中挑出的微调模型成功样例，只用于验证实现正确性，不代表全数据集准确率。

## 7. 复现报告中的图

```powershell
python -m pip install -r requirements-report.txt
python report/measure.py        # 重新计算指标，写出 report/metrics.json 与 arrays.npz
python report/make_figures.py   # 重绘 report/figs/*.png
```

`report/figs/terminal.png` 由 `report/logs/check.txt` 等真实终端输出渲染（长路径用 `...` 缩写，未改动任何结果行）；`examples.png` 直接使用 `demo_data/images` 的原始图片与真实模型得分；`vit_overview.png` 来自课程报告模板。

## 8. 已知局限

- 纯 NumPy CPU 推理，速度约 0.4–0.8 s/条，远慢于 GPU 上的 PyTorch；GELU 用 Python 循环逐元素调用 `math.erf`，是主要耗时点之一。
- 20k 全量图库的检索未测（缺少 `datasets/` 与 `openclip_teacher/runs/current/gallery.npz`），本报告只报告 10 条目库上的实现校验结果。
- 文本最长 77 个 BPE token，超长描述会截断并把末位强制为 EOT，caption+headline 很长时会丢失尾部信息。
- 权重为 FP32；与教师参考的差异来自浮点累加顺序（BLAS 分块），量级 1e-7，低于骨架给定容差约三个数量级。

## 9. 本人贡献

独立补全了 `image_encoder.py`、`text_encoder.py`、`clip.py` 中全部 9 个 TODO（45 个步骤）；编写了 `report/measure.py`、`report/make_figures.py` 用于数值度量、消融与绘图，并完成实验报告。骨架（预处理、分词、权重加载、测试脚本、报告模板）由课程提供。