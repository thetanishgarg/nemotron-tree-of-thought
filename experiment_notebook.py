# %% [markdown]
# # 🌳 Tree-of-Thought Reasoning Engine — Experiment Notebook
#
# **NVIDIA Nemotron Kaggle Challenge**
#
# This notebook demonstrates the ToT reasoning engine and provides
# ablation experiments for beam width, search depth, and scoring weights.
#
# **Sections:**
# 1. Setup & Configuration
# 2. Single Problem Demo
# 3. Beam Width Ablation
# 4. Depth Ablation
# 5. Combined Heatmap
# 6. Scoring Weight Sensitivity
# 7. Results Summary
# 8. Kaggle Submission Pipeline

# %% [markdown]
# ## 1. Setup & Configuration

# %%
import sys
import time
import json
import warnings
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

# Ensure project root is on sys.path (Kaggle-compatible)
PROJECT_ROOT = Path(".").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ToTConfig
from tot_engine import BeamSearchEngine, AnswerSynthesizer, TreeNode
from tot_engine.generator import MockLLM
from utils import setup_logging, set_seed, extract_boxed_answer

# Reproducibility
SEED = 42
set_seed(SEED)

print("✅ All modules imported successfully")
print(f"📂 Project root: {PROJECT_ROOT}")

# %% [markdown]
# ## 2. Single Problem Demo
#
# Run the full ToT pipeline on a single problem and visualize the
# reasoning tree.

# %%
# ── Configure ──────────────────────────────────────────────────────────
demo_config = ToTConfig(
    beam_width=3,
    max_depth=3,
    n_candidates=3,
    use_llm_scoring=True,  # MockLLM handles scoring prompts
    verbose=False,
    seed=SEED,
)

mock_llm = MockLLM(seed=SEED)
logger = setup_logging(verbose=False)

print(demo_config.summary())

# %%
# ── Run beam search ───────────────────────────────────────────────────
DEMO_PROBLEM = (
    "Given the binary operation rules:\n"
    "  10110100 → 01001011\n"
    "  11001010 → 00110101\n"
    "  10010110 → 01101001\n"
    "What is the output for: 11100010?"
)

engine = BeamSearchEngine(config=demo_config, llm_fn=mock_llm)
result = engine.search(DEMO_PROBLEM)

synthesizer = AnswerSynthesizer(
    llm_fn=mock_llm, engine=engine, top_k=3
)
synthesis = synthesizer.synthesize_full(result, DEMO_PROBLEM)

print(f"\n📋 Problem: {DEMO_PROBLEM[:80]}...")
print(f"✅ Answer: {synthesis['answer']}")
print(f"🔍 Method: {synthesis['method']}")
print(f"📊 Best Score: {synthesis['best_score']:.4f}")
print(f"📞 LLM Calls: {result.stats['total_llm_calls']}")

# %%
# ── Visualize the reasoning tree ──────────────────────────────────────
if result.root:
    print("\n🌲 Reasoning Tree:")
    print(result.root.display_tree())

# %%
# ── Show best reasoning path ─────────────────────────────────────────
print("\n🧠 Best Reasoning Path:")
for i, step in enumerate(result.best_path):
    label = "Root" if i == 0 else f"Step {i}"
    preview = step[:100] + "…" if len(step) > 100 else step
    print(f"  [{label}] {preview}")

# %% [markdown]
# ## 3. Beam Width Ablation
#
# Fix `max_depth=4` and vary `beam_width ∈ {1, 2, 3, 5}`.
# Measures: best score, total LLM calls, search time.

# %%
BEAM_WIDTHS = [1, 2, 3, 5]
FIXED_DEPTH = 4

beam_results = []

for bw in BEAM_WIDTHS:
    set_seed(SEED)
    mock = MockLLM(seed=SEED)

    cfg = ToTConfig(
        beam_width=bw,
        max_depth=FIXED_DEPTH,
        n_candidates=3,
        use_llm_scoring=True,
        verbose=False,
        seed=SEED,
    )
    eng = BeamSearchEngine(config=cfg, llm_fn=mock)

    t0 = time.perf_counter()
    res = eng.search(DEMO_PROBLEM)
    elapsed = time.perf_counter() - t0

    syn = AnswerSynthesizer(llm_fn=mock, engine=eng, top_k=3)
    full = syn.synthesize_full(res, DEMO_PROBLEM)

    beam_results.append({
        "beam_width": bw,
        "best_score": full["best_score"],
        "llm_calls": res.stats["total_llm_calls"],
        "time_s": round(elapsed, 3),
        "tree_size": res.stats["tree_size"],
        "answer": full["answer"],
        "method": full["method"],
    })
    print(f"  beam_width={bw}: score={full['best_score']:.3f}, "
          f"calls={res.stats['total_llm_calls']}, time={elapsed:.3f}s")

df_beam = pd.DataFrame(beam_results)
print("\n")
print(df_beam.to_string(index=False))

# %%
# ── Plot beam width ablation ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# Score vs beam width
axes[0].bar(df_beam["beam_width"].astype(str), df_beam["best_score"],
            color="#6366f1", edgecolor="white", linewidth=1.5)
axes[0].set_xlabel("Beam Width")
axes[0].set_ylabel("Best Score")
axes[0].set_title("Score vs Beam Width")
axes[0].set_ylim(0, 1)

# LLM calls vs beam width
axes[1].bar(df_beam["beam_width"].astype(str), df_beam["llm_calls"],
            color="#f59e0b", edgecolor="white", linewidth=1.5)
axes[1].set_xlabel("Beam Width")
axes[1].set_ylabel("Total LLM Calls")
axes[1].set_title("Cost vs Beam Width")

# Time vs beam width
axes[2].bar(df_beam["beam_width"].astype(str), df_beam["time_s"],
            color="#10b981", edgecolor="white", linewidth=1.5)
axes[2].set_xlabel("Beam Width")
axes[2].set_ylabel("Time (s)")
axes[2].set_title("Time vs Beam Width")

plt.suptitle("Beam Width Ablation (depth=4)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("beam_width_ablation.png", dpi=150, bbox_inches="tight")
plt.show()
print("📊 Saved: beam_width_ablation.png")

# %% [markdown]
# ## 4. Depth Ablation
#
# Fix `beam_width=3` and vary `max_depth ∈ {2, 3, 4, 6}`.

# %%
MAX_DEPTHS = [2, 3, 4, 6]
FIXED_BW = 3

depth_results = []

for md in MAX_DEPTHS:
    set_seed(SEED)
    mock = MockLLM(seed=SEED)

    cfg = ToTConfig(
        beam_width=FIXED_BW,
        max_depth=md,
        n_candidates=3,
        use_llm_scoring=True,
        verbose=False,
        seed=SEED,
    )
    eng = BeamSearchEngine(config=cfg, llm_fn=mock)

    t0 = time.perf_counter()
    res = eng.search(DEMO_PROBLEM)
    elapsed = time.perf_counter() - t0

    syn = AnswerSynthesizer(llm_fn=mock, engine=eng, top_k=3)
    full = syn.synthesize_full(res, DEMO_PROBLEM)

    depth_results.append({
        "max_depth": md,
        "best_score": full["best_score"],
        "llm_calls": res.stats["total_llm_calls"],
        "time_s": round(elapsed, 3),
        "tree_size": res.stats["tree_size"],
        "answer": full["answer"],
        "method": full["method"],
    })
    print(f"  max_depth={md}: score={full['best_score']:.3f}, "
          f"calls={res.stats['total_llm_calls']}, time={elapsed:.3f}s")

df_depth = pd.DataFrame(depth_results)
print("\n")
print(df_depth.to_string(index=False))

# %%
# ── Plot depth ablation ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

axes[0].bar(df_depth["max_depth"].astype(str), df_depth["best_score"],
            color="#8b5cf6", edgecolor="white", linewidth=1.5)
axes[0].set_xlabel("Max Depth")
axes[0].set_ylabel("Best Score")
axes[0].set_title("Score vs Depth")
axes[0].set_ylim(0, 1)

axes[1].bar(df_depth["max_depth"].astype(str), df_depth["llm_calls"],
            color="#ef4444", edgecolor="white", linewidth=1.5)
axes[1].set_xlabel("Max Depth")
axes[1].set_ylabel("Total LLM Calls")
axes[1].set_title("Cost vs Depth")

axes[2].bar(df_depth["max_depth"].astype(str), df_depth["time_s"],
            color="#06b6d4", edgecolor="white", linewidth=1.5)
axes[2].set_xlabel("Max Depth")
axes[2].set_ylabel("Time (s)")
axes[2].set_title("Time vs Depth")

plt.suptitle("Depth Ablation (beam_width=3)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("depth_ablation.png", dpi=150, bbox_inches="tight")
plt.show()
print("📊 Saved: depth_ablation.png")

# %% [markdown]
# ## 5. Combined Heatmap
#
# Accuracy × (beam_width, max_depth) matrix.
# Visualizes the interaction between beam width and search depth.

# %%
GRID_BEAM_WIDTHS = [1, 2, 3, 5]
GRID_DEPTHS = [2, 3, 4, 6]

score_matrix = np.zeros((len(GRID_DEPTHS), len(GRID_BEAM_WIDTHS)))
calls_matrix = np.zeros_like(score_matrix)

grid_results = []

for i, md in enumerate(GRID_DEPTHS):
    for j, bw in enumerate(GRID_BEAM_WIDTHS):
        set_seed(SEED)
        mock = MockLLM(seed=SEED)

        cfg = ToTConfig(
            beam_width=bw,
            max_depth=md,
            n_candidates=3,
            use_llm_scoring=True,
            verbose=False,
            seed=SEED,
        )
        eng = BeamSearchEngine(config=cfg, llm_fn=mock)
        res = eng.search(DEMO_PROBLEM)

        syn = AnswerSynthesizer(llm_fn=mock, engine=eng, top_k=3)
        full = syn.synthesize_full(res, DEMO_PROBLEM)

        score_matrix[i, j] = full["best_score"]
        calls_matrix[i, j] = res.stats["total_llm_calls"]

        grid_results.append({
            "beam_width": bw,
            "max_depth": md,
            "best_score": full["best_score"],
            "llm_calls": res.stats["total_llm_calls"],
        })

print("Score matrix computed ✓")

# %%
# ── Plot heatmaps ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Score heatmap
im1 = axes[0].imshow(score_matrix, cmap="YlOrRd", aspect="auto",
                      vmin=0, vmax=1)
axes[0].set_xticks(range(len(GRID_BEAM_WIDTHS)))
axes[0].set_xticklabels(GRID_BEAM_WIDTHS)
axes[0].set_yticks(range(len(GRID_DEPTHS)))
axes[0].set_yticklabels(GRID_DEPTHS)
axes[0].set_xlabel("Beam Width")
axes[0].set_ylabel("Max Depth")
axes[0].set_title("Best Score")
for i in range(len(GRID_DEPTHS)):
    for j in range(len(GRID_BEAM_WIDTHS)):
        axes[0].text(j, i, f"{score_matrix[i, j]:.2f}",
                     ha="center", va="center", fontsize=11,
                     color="white" if score_matrix[i, j] > 0.6 else "black")
fig.colorbar(im1, ax=axes[0], shrink=0.8)

# LLM calls heatmap
im2 = axes[1].imshow(calls_matrix, cmap="Blues", aspect="auto")
axes[1].set_xticks(range(len(GRID_BEAM_WIDTHS)))
axes[1].set_xticklabels(GRID_BEAM_WIDTHS)
axes[1].set_yticks(range(len(GRID_DEPTHS)))
axes[1].set_yticklabels(GRID_DEPTHS)
axes[1].set_xlabel("Beam Width")
axes[1].set_ylabel("Max Depth")
axes[1].set_title("Total LLM Calls")
for i in range(len(GRID_DEPTHS)):
    for j in range(len(GRID_BEAM_WIDTHS)):
        axes[1].text(j, i, f"{int(calls_matrix[i, j])}",
                     ha="center", va="center", fontsize=11,
                     color="white" if calls_matrix[i, j] > calls_matrix.max() * 0.6 else "black")
fig.colorbar(im2, ax=axes[1], shrink=0.8)

plt.suptitle("Beam Width × Depth Grid Search", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("combined_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
print("📊 Saved: combined_heatmap.png")

# %% [markdown]
# ## 6. Scoring Weight Sensitivity
#
# Vary the validity/confidence/consistency weight distribution
# while keeping beam_width=3 and max_depth=4.

# %%
WEIGHT_CONFIGS = [
    {"label": "Balanced",    "v": 0.34, "c": 0.33, "s": 0.33},
    {"label": "Validity↑",  "v": 0.6,  "c": 0.2,  "s": 0.2},
    {"label": "Confidence↑", "v": 0.2,  "c": 0.6,  "s": 0.2},
    {"label": "Consistency↑","v": 0.2,  "c": 0.2,  "s": 0.6},
    {"label": "Val+Conf",   "v": 0.45, "c": 0.45, "s": 0.1},
]

weight_results = []

for wc in WEIGHT_CONFIGS:
    set_seed(SEED)
    mock = MockLLM(seed=SEED)

    cfg = ToTConfig(
        beam_width=3,
        max_depth=4,
        n_candidates=3,
        validity_weight=wc["v"],
        confidence_weight=wc["c"],
        consistency_weight=wc["s"],
        use_llm_scoring=True,
        verbose=False,
        seed=SEED,
    )
    eng = BeamSearchEngine(config=cfg, llm_fn=mock)
    res = eng.search(DEMO_PROBLEM)

    syn = AnswerSynthesizer(llm_fn=mock, engine=eng, top_k=3)
    full = syn.synthesize_full(res, DEMO_PROBLEM)

    weight_results.append({
        "config": wc["label"],
        "validity_w": wc["v"],
        "confidence_w": wc["c"],
        "consistency_w": wc["s"],
        "best_score": full["best_score"],
        "answer": full["answer"],
    })
    print(f"  {wc['label']}: score={full['best_score']:.3f}")

df_weights = pd.DataFrame(weight_results)
print("\n")
print(df_weights.to_string(index=False))

# %%
# ── Plot weight sensitivity ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))

labels = df_weights["config"]
scores = df_weights["best_score"]
colors = ["#6366f1", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6"]

bars = ax.barh(labels, scores, color=colors, edgecolor="white", linewidth=1.5)
ax.set_xlabel("Best Score")
ax.set_title("Scoring Weight Sensitivity (beam=3, depth=4)",
             fontsize=13, fontweight="bold")
ax.set_xlim(0, 1)

for bar, score in zip(bars, scores):
    ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}", va="center", fontsize=11)

plt.tight_layout()
plt.savefig("weight_sensitivity.png", dpi=150, bbox_inches="tight")
plt.show()
print("📊 Saved: weight_sensitivity.png")

# %% [markdown]
# ## 7. Results Summary
#
# Compile all ablation results into a single comparison table.

# %%
print("=" * 70)
print("ABLATION RESULTS SUMMARY")
print("=" * 70)

print("\n📊 Beam Width Ablation (depth=4):")
print(df_beam[["beam_width", "best_score", "llm_calls", "time_s"]]
      .to_string(index=False))

print(f"\n📊 Depth Ablation (beam_width=3):")
print(df_depth[["max_depth", "best_score", "llm_calls", "time_s"]]
      .to_string(index=False))

print(f"\n📊 Scoring Weight Sensitivity:")
print(df_weights[["config", "best_score"]].to_string(index=False))

# ── Efficiency analysis ──────────────────────────────────────────────
df_grid = pd.DataFrame(grid_results)
df_grid["efficiency"] = df_grid["best_score"] / df_grid["llm_calls"]

print(f"\n📊 Efficiency (score / LLM calls):")
best_eff = df_grid.loc[df_grid["efficiency"].idxmax()]
print(f"   Best: beam_width={int(best_eff['beam_width'])}, "
      f"max_depth={int(best_eff['max_depth'])} → "
      f"efficiency={best_eff['efficiency']:.4f}")

# %% [markdown]
# ## 8. Kaggle Submission Pipeline
#
# Template for running ToT on the competition dataset.
# Replace `MockLLM` with your actual model interface.

# %%
def run_tot_on_dataset(
    problems: list[dict],
    config: ToTConfig,
    llm_fn,
) -> list[dict]:
    """Run the ToT pipeline on a list of problems.

    Args:
        problems: List of dicts with at least a 'problem' key.
        config:   ToTConfig for the engine.
        llm_fn:   LLM callable.

    Returns:
        List of result dicts with 'problem', 'answer', 'score', etc.
    """
    results = []

    for i, item in enumerate(problems):
        problem = item.get("problem", item.get("input", str(item)))

        engine = BeamSearchEngine(config=config, llm_fn=llm_fn)
        search_result = engine.search(problem)

        synthesizer = AnswerSynthesizer(
            llm_fn=llm_fn, engine=engine, top_k=config.top_k_synthesis
        )
        synthesis = synthesizer.synthesize_full(search_result, problem)

        results.append({
            "id": item.get("id", i),
            "problem": problem[:100],
            "answer": synthesis["answer"],
            "score": synthesis["best_score"],
            "method": synthesis["method"],
            "llm_calls": search_result.stats["total_llm_calls"],
        })

        if (i + 1) % 10 == 0:
            print(f"  Processed {i + 1}/{len(problems)} problems")

    return results


# ── Demo with mock data ──────────────────────────────────────────────
mock_problems = [
    {"id": 1, "problem": "Given: 10110100 → 01001011. What is 11100010?"},
    {"id": 2, "problem": "If 64-65=201, 32-17=115, what is 28-41?"},
    {"id": 3, "problem": "Convert 1994 to Roman numerals."},
]

submission_config = ToTConfig(
    beam_width=3,
    max_depth=4,
    n_candidates=3,
    use_llm_scoring=True,
    verbose=False,
    seed=SEED,
)

mock_llm_submission = MockLLM(seed=SEED)
submission_results = run_tot_on_dataset(
    mock_problems, submission_config, mock_llm_submission
)

df_submission = pd.DataFrame(submission_results)
print("\n📋 Submission Preview:")
print(df_submission.to_string(index=False))

# %%
# ── Save submission ──────────────────────────────────────────────────
# Uncomment and adapt for the actual competition format:
#
# df_submission[["id", "answer"]].to_csv("submission.csv", index=False)
# print("💾 Saved: submission.csv")

print("\n✅ Experiment notebook complete!")
print("Replace MockLLM with your model interface for real experiments.")
