# PufferFly native CUDA integration: synthetic evaluation
Source-available evaluation snapshot by Christopher Bryan. This is a separately scoped native CUDA overlay, not a full PufferFly release.

## Verified on 2026-12-25
- Historical overlay and configuration matched original source Git blobs.
- CUDA 13.0.88 / sm75 on a Tesla T4. The only compatibility change was replacing two removed CUB counting iterators with Thrust counting iterators and adding the corresponding include.
- Independent scalar replay passed 68 synthetic world steps, with 1,551 active motor spikes, max absolute error 0.000114440918, batch-1 versus batch-8 parity and action-replay parity.
- Full pinned PufferLib trainer compiled and linked, and its no-arguments usage path executed. No trainer learning, throughput or policy-quality test was performed.
- External PufferLib pin: https://github.com/PufferAI/PufferLib/tree/6ffa5b10dbbbe4d1e8288367c7d9d3acd3bad4a2 . Historical dependency evidence is 13 matching normalized source/config blobs, not a claim that every historical dependency was identical.
- Raylib 5.5 release archive SHA-256: 3d95ef03d5b38dfa55c0a16ca122d382134b078f0e5b270b52fe7eae0549c000.
- Exact machine-generated run receipt: evidence/p055-validation.json.

## Reproduction
verify/validate.py is the exact successful standalone validation script (including the checked historical source literals and synthetic harness), designed for a disposable Kaggle Linux GPU runner with CUDA 13, NCCL and NVML; it downloads pinned public dependencies. Run only in an isolated compatible environment, with network access for those dependencies. It writes the receipt to /kaggle/working, builds the synthetic harness and full trainer and checks CLI usage; it does not train a model. The extracted harness is provided for inspection, not as a separate build entry point. See NOTICE.md for rights and scope.

No biological validity, benchmark speed, full training or production deployment claim. No datasets, weights, biological graph or private project files are included.
