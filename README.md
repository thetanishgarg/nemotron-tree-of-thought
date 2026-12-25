# Tree-of-Thought Reasoning for Nemotron

A modular beam-search reasoning engine built for the NVIDIA Nemotron Kaggle challenge.

## How it works

1. **Generate** several candidate next reasoning steps per node.
2. **Score** each on logical validity, confidence and consistency (LLM-as-judge or rule-based).
3. **Prune** to the best `beam_width` paths.
4. **Synthesize** one answer from the top paths.

`hybrid_solver.py` tries deterministic solvers for structured problem families first and falls back to a GGUF Nemotron model.

## Run it

```bash
pip install -r requirements.txt
python run_tot.py --mock --problem "Test problem"
```

`submission.py` is the Kaggle pipeline and `experiment_notebook.py` runs the ablations.

## Ablations

![Beam width](beam_width_ablation.png)
![Depth](depth_ablation.png)
![Weight sensitivity](weight_sensitivity.png)
