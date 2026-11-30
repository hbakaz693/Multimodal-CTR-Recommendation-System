<div align="center">

<h1>🎬 Multimodal Sequential CTR Prediction</h1>

<h3>Click-Through Rate prediction on <a href="https://github.com/westlake-repl/MicroLens">MicroLens-1M</a> with SASRec user modeling and multimodal item embeddings</h3>

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Pandas-PyArrow-150458?logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/Dataset-MicroLens--1M-orange" alt="Dataset">
  <img src="https://img.shields.io/badge/Status-In%20Progress-yellow" alt="Status">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

<p>
  <a href="#demo">🎥 Demo</a> •
  <a href="#installation">⚙️ Installation</a> •
  <a href="#results">📊 Results</a> •
  <a href="#structure">📁 Structure</a> •
  <a href="#future">🚀 Roadmap</a>
</p>

<img src="assets/banner.png" alt="Project banner" width="85%">

</div>

---

<h2 id="toc">📑 Table of Contents</h2>

<table>
<tr>
<td width="50%" valign="top">

1. [Project Overview](#overview)
2. [Project Objectives](#objectives)
3. [Dataset Description](#dataset)
4. [Project Architecture](#architecture)
5. [Data Preprocessing & Feature Engineering](#preprocessing)
6. [Multimodal Item Embedding](#embedding)
7. [CTR Prediction Model](#ctr)
8. [Training & Evaluation](#training)

</td>
<td width="50%" valign="top">

9. [Results & Performance](#results)
10. [Demo Video & Screenshots](#demo)
11. [Installation & Usage](#installation)
12. [Project Structure](#structure)
13. [Technologies Used](#technologies)
14. [Future Improvements](#future)
15. [References & Acknowledgments](#references)

</td>
</tr>
</table>

---

<h2 id="overview">1. 📌 Project Overview</h2>

Short-video platforms must decide, in a few milliseconds, **which video a user is most likely to click next**. This project builds an end-to-end **CTR (Click-Through Rate) prediction pipeline** on the large-scale **MicroLens-1M** benchmark, combining:

- **Sequential user modeling**: a **SASRec** (Self-Attentive Sequential Recommendation) Transformer encodes each user's chronological interaction history.
- **Multimodal item representations**: item content (tags, popularity levels, and visual / textual content) is fused with ID embeddings to fight the cold-start problem.
- **CTR head**: a prediction network that outputs the probability that a user clicks a candidate video.

> ⚠️ **Project status:** data pipeline ✅ · SASRec sequence model ✅ (initial training) · multimodal embeddings 🚧 · CTR head 🚧 · full evaluation 🚧

---

<h2 id="objectives">2. 🎯 Project Objectives</h2>

| # | Objective | Status |
|---|-----------|:------:|
| 1 | Explore and validate the MicroLens-1M dataset (quality, duplicates, key uniqueness) | ✅ |
| 2 | Build a memory-safe preprocessing pipeline for 6M+ interactions | ✅ |
| 3 | Model user behavior sequences with a lightweight SASRec Transformer | ✅ |
| 4 | Build multimodal item embeddings (ID + tags + content features) | 🚧 |
| 5 | Train a CTR prediction model and evaluate it with AUC / LogLoss / GAUC | 🚧 |
| 6 | Deliver a reproducible repository, demo and report | 🚧 |

---

<h2 id="dataset">3. 🗂️ Dataset Description</h2>

The project uses the **MicroLens-1M (x2)** version distributed by [RecZoo](https://huggingface.co/reczoo) (downloaded through ModelScope: `reczoo/MicroLens_1M_x2`).

<table>
<tr>
<th>File</th>
<th>Size</th>
<th>Description</th>
</tr>
<tr>
<td><code>train.parquet</code></td>
<td>~241 MB</td>
<td>Training interactions — <b>6,155,540 rows</b> (after enrichment), <b>900,000 users</b></td>
</tr>
<tr>
<td><code>valid.parquet</code></td>
<td>~42 MB</td>
<td>Validation interactions — <b>340,220 rows</b>, <b>50,000 users</b></td>
</tr>
<tr>
<td><code>test_unlabeled.parquet</code></td>
<td>~44 MB</td>
<td>Test interactions without labels</td>
</tr>
<tr>
<td><code>item_info.parquet</code></td>
<td>~51 MB</td>
<td>Item metadata (<b>91,717 items</b>)</td>
</tr>
<tr>
<td><code>item_raw_feature.parquet</code></td>
<td>~591 MB</td>
<td>Raw item features: <code>likes_level</code>, <code>views_level</code>, <code>item_tags</code></td>
</tr>
</table>

**Main columns of the interaction tables**

| Column | Description |
|---|---|
| `user_id` | Anonymous user identifier |
| `item_id` | Video identifier (primary key in the item tables) |
| `timestamp` | Interaction time (Unix, **milliseconds**) |
| `hist_seq` / `hist_seq_ts` | User's historical item sequence and its timestamps |
| `label` | Target (click / no click) |
| `likes_level`, `views_level` | Discretized popularity levels of the item |
| `item_tags` | List of tags attached to the item |

**Data quality checks (validation set)**: 0 duplicated rows, 0 missing values on all columns.

---

<h2 id="architecture">4. 🏗️ Project Architecture</h2>

```mermaid
flowchart LR
    A[(MicroLens-1M<br/>parquet files)] --> B[EDA & Quality Checks]
    B --> C[Batch Enrichment<br/>interactions + item metadata]
    C --> D[Sequence Builder<br/>sorted user histories]
    C --> E[Multimodal Item Encoder<br/>ID + tags + content]
    D --> F[SASRec Transformer<br/>user interest vector]
    E --> G[Fusion layer]
    F --> G
    G --> H[CTR Prediction Head<br/>MLP + Sigmoid]
    H --> I[AUC · LogLoss · GAUC]
```

<div align="center">
<img src="assets/architecture.png" alt="Architecture diagram" width="80%">
<br><em>Figure 1 — Global architecture (replace with your exported diagram if desired)</em>
</div>

---

<h2 id="preprocessing">5. 🧹 Data Preprocessing & Feature Engineering</h2>

1. **Exploratory analysis**: shape, preview and schema of each Parquet file.
2. **Timestamp correction**: millisecond Unix timestamps converted to `datetime`.
3. **Quality control**: duplicate detection (hashable columns only) and missing-value report.
4. **Key integrity**: verification that `item_id` is unique in `item_info` and `item_raw_feature`.
5. **Metadata enrichment**: `item_info` ⨝ `item_raw_feature` (inner join on `item_id`), then a left join with each interaction table, **streamed in batches of 200,000 rows** with PyArrow (`ParquetWriter`) and explicit garbage collection, so the 6M-row training set never saturates RAM.
6. **Sequence construction**: interactions sorted by `(user_id, timestamp)`, grouped per user, left-padded with `0` to `MAX_LEN`.

```python
for batch in parquet_file.iter_batches(batch_size=200_000):
    enriched = pd.merge(batch.to_pandas(), df_meta, on="item_id", how="left")
    writer.write_table(pa.Table.from_pandas(enriched))
```

---

<h2 id="embedding">6. 🧬 Multimodal Item Embedding</h2>

> 🚧 **In progress.** Current implementation uses ID embeddings; multimodal fusion is the next milestone.

Each item is represented by the combination of several views:

| Modality | Source | Encoder |
|---|---|---|
| Item ID | `item_id` | Learned `nn.Embedding` (dim = 32, `padding_idx=0`) |
| Tags | `item_tags` | Embedding bag / mean pooling |
| Popularity | `likes_level`, `views_level` | Categorical embeddings |
| Visual / textual content | Cover image, title *(to be integrated)* | Frozen pre-trained encoder (e.g. CLIP / ViT / BERT) + projection layer |

The modality vectors are projected to the same dimension and **fused** (concatenation + linear projection, or gated sum) into a single item embedding used by both the sequence encoder and the CTR head.

---

<h2 id="ctr">7. 🤖 CTR Prediction Model</h2>

**Sequence encoder — SASRec** (implemented)

| Hyper-parameter | Value |
|---|---|
| Max sequence length | 20 |
| Embedding dimension | 32 |
| Attention heads | 2 |
| Transformer blocks | 1 |
| Dropout | 0.2 |
| Normalization | Pre-LayerNorm (`norm_first=True`), causal mask |

**CTR head** (planned): the user vector (last position of the SASRec output) is concatenated with the candidate multimodal item embedding and passed through an MLP with a sigmoid output:

```
ŷ = σ( MLP([ u_sasrec ; e_item_multimodal ; context ]) )
```

---

<h2 id="training">8. 🏋️ Training & Evaluation</h2>

**Training setup (SASRec stage)**

| Parameter | Value |
|---|---|
| Optimizer | Adam, learning rate `2e-3` |
| Loss | `CrossEntropyLoss(ignore_index=0)` (next-item objective) |
| Batch size | 64 (gradient accumulation × 2 → effective 128) |
| Epochs | 3 |
| Item vocabulary | 91,403 |
| Batches / epoch | 14,063 |

During the first epoch the loss decreases quickly (≈ 20.1 → 13.0 over the first 300 batches).

**Evaluation protocol**

- **CTR**: AUC, LogLoss, GAUC (user-grouped AUC)
- **Ranking** (SASRec stage): HR@K, NDCG@K, MRR
- Hold-out: official `valid.parquet`; final report on the test split

---

<h2 id="results">9. 📊 Results & Performance</h2>

> 🚧 Final numbers will be added once training is complete. Fill the table below with your measured values.

| Model | AUC ↑ | LogLoss ↓ | GAUC ↑ | HR@10 ↑ | NDCG@10 ↑ |
|---|:---:|:---:|:---:|:---:|:---:|
| Baseline (popularity) | – | – | – | – | – |
| SASRec (ID only) | – | – | – | – | – |
| SASRec + tags / popularity | – | – | – | – | – |
| **SASRec + multimodal (ours)** | **–** | **–** | **–** | **–** | **–** |

<div align="center">
<img src="assets/training_curve.png" alt="Training loss curve" width="60%">
<br><em>Figure 2 — Training loss per epoch</em>
</div>

---

<h2 id="demo">10. 🎥 Demo Video & Screenshots</h2>

<div align="center">

<a href="https://www.youtube.com/watch?v=YOUR_VIDEO_ID">
  <img src="assets/demo_thumbnail.png" alt="Watch the demo" width="70%">
</a>
<br>
<em>▶️ Click to watch the demo video</em>

</div>

<br>

<table>
<tr>
<td align="center"><img src="assets/screenshot_1.png" alt="Screenshot 1" width="100%"><br><sub>Data exploration</sub></td>
<td align="center"><img src="assets/screenshot_2.png" alt="Screenshot 2" width="100%"><br><sub>Training logs</sub></td>
<td align="center"><img src="assets/screenshot_3.png" alt="Screenshot 3" width="100%"><br><sub>Predictions</sub></td>
</tr>
</table>

---

<h2 id="installation">11. ⚙️ Installation & Usage</h2>

**Prerequisites**: Python 3.10+, ~10 GB of free disk space, a CUDA GPU (strongly recommended; training on CPU is very slow).

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/microlens-multimodal-ctr.git
cd microlens-multimodal-ctr

# 2. Create an environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset
pip install modelscope
modelscope download --dataset reczoo/MicroLens_1M_x2 --local_dir ./data/MicroLens_1M_x2
unzip -q ./data/MicroLens_1M_x2/MicroLens_1M_x2.zip -d ./data/MicroLens_1M_x2/
```

**Run the pipeline**

```bash
# Enrich train / validation tables (streamed, low RAM)
python src/preprocessing.py --data_dir ./data/MicroLens_1M_x2

# Train the model
python src/train.py --max_len 20 --embed_dim 32 --epochs 3 --batch_size 64

# Evaluate
python src/evaluate.py --checkpoint checkpoints/best_model.pt
```

Or open the notebook: `notebooks/training.ipynb` (Google Colab compatible).

---

<h2 id="structure">12. 📁 Project Structure</h2>

```text
microlens-multimodal-ctr/
├── assets/                    # Images, diagrams, demo thumbnails
├── data/                      # Dataset (not versioned)
├── notebooks/
│   └── training.ipynb         # EDA, preprocessing, SASRec training
├── src/
│   ├── preprocessing.py       # Timestamp fix, enrichment, batch streaming
│   ├── dataset.py             # SeqRecDataset (sequence builder)
│   ├── models/
│   │   ├── sasrec.py          # SASRec Transformer
│   │   ├── item_encoder.py    # Multimodal item embedding
│   │   └── ctr_head.py        # CTR prediction head
│   ├── train.py
│   └── evaluate.py
├── checkpoints/               # Saved weights (not versioned)
├── requirements.txt
├── LICENSE
└── README.md
```

---

<h2 id="technologies">13. 🛠️ Technologies Used</h2>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Apache%20Arrow-D22128?style=for-the-badge&logo=apache&logoColor=white" alt="PyArrow">
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Colab">
</p>

---

<h2 id="future">14. 🚀 Future Improvements</h2>

- [ ] Integrate pre-trained **visual and text encoders** (CLIP / ViT / BERT) for cover images and titles
- [ ] Implement and benchmark the **CTR head** (AUC, LogLoss, GAUC)
- [ ] Use the `label` column to separate positive and negative interactions during sequence building
- [ ] Replace the full-softmax loss with **sampled softmax / negative sampling** to scale to the full item catalog
- [ ] Add **hyper-parameter search** (embedding size, number of blocks / heads, sequence length)
- [ ] Compare against **DIN, DIEN, BST** and other CTR baselines
- [ ] Add a **Gradio / Streamlit** demo and export the model for inference (ONNX)
- [ ] Add unit tests and CI (GitHub Actions)

---

<h2 id="references">15. 📚 References & Acknowledgments</h2>

1. Ni, Y. et al. — *A Content-Driven Micro-Video Recommendation Dataset at Scale* (**MicroLens**), 2023. [arXiv:2309.15379](https://arxiv.org/abs/2309.15379)
2. Kang, W.-C. & McAuley, J. — *Self-Attentive Sequential Recommendation* (**SASRec**), ICDM 2018. [arXiv:1808.09781](https://arxiv.org/abs/1808.09781)
3. Zhou, G. et al. — *Deep Interest Network for Click-Through Rate Prediction* (**DIN**), KDD 2018. [arXiv:1706.06978](https://arxiv.org/abs/1706.06978)
4. Vaswani, A. et al. — *Attention Is All You Need*, NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
5. [RecZoo](https://github.com/reczoo) — benchmark datasets for recommendation, distributed via ModelScope.

**Acknowledgments**: thanks to the MicroLens authors and the RecZoo team for the dataset, and to the open-source PyTorch / Pandas / PyArrow communities.

---

<div align="center">

<h3>👤 Author</h3>

**Hicham Bakaz** — Master's student in Data Science & AI, Université Sorbonne Paris Nord

<a href="https://github.com/YOUR_USERNAME"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"></a>
<a href="https://www.linkedin.com/in/YOUR_PROFILE"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"></a>

⭐ If you find this project useful, please consider giving it a star!

</div>
