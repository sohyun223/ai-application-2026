from pathlib import Path
import numpy as np
import tinytrack as tt

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "week14/my_policy_best.onnx"

policy = tt.OnnxPolicy(MODEL, threads=2)
scores = {}

for level in ["L1", "L2", "L3", "L4", "L5"]:

    tracks = ["A", "B", "C"] + tt.level_hidden_tracks(
        level, seeds=(101, 202)
    )

    results = []

    for seed in (0, 1, 2):
        result = tt.evaluate(
            policy,
            tracks,
            n_episodes=2,
            seed=seed,
            **tt.level_eval_kwargs(level, style_seed=7)
        )
        results.append(result)

    scores[level] = np.mean([
        r["score"] for r in results
    ])

    completion = np.mean([
        r["completion"] for r in results
    ])

    offtrack = np.mean([
        r["offtrack_rate"] for r in results
    ])

    print(
        f"{level}: {scores[level]:.2f} | "
        f"Completion={completion:.2%} | "
        f"Offtrack={offtrack:.2%}",
        flush=True
    )

print("L1-L4 Mean:", round(np.mean([
    scores[L] for L in ["L1", "L2", "L3", "L4"]
]), 2))

print("All Levels Mean:", round(
    np.mean(list(scores.values())), 2
))