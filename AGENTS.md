# reasonprune — agent notes

Toolkit for reasoning-preserving, knowledge-shedding pruning of local MLX models.
Read `DESIGN.md` first: hypotheses, method, experimental ladder.

## Operating

- Python: reuse the oMLX venv — `~/Documents/LatentPlayground/omlx/.venv-codex/bin/python`
  (mlx 0.31.2 / mlx-lm 0.31.3, matches the running server). No project venv.
- Full pipeline: `scripts/experiment.py {baseline,score,sweep} --model qwen-0.8b`.
  Results append to `results/<model>/` (sweep.jsonl is resumable — done configs skip).
- Data: `python3 -c "from pathlib import Path; from reasonprune.datagen import generate_all; generate_all(Path('data'))"`.
  Deterministic (seed 7). Reasoning items are correct by construction; knowledge
  items come from `data/facts/*.tsv` (curated, verified — don't add unverified facts).
- oMLX server (synthetic paraphrase only, NOT used for evals): localhost:5599,
  key in `~/.omlx/settings.json`, client in `reasonprune/worker.py`.
- Memory: the M5 Max has 128 GB but the oMLX server holds ~50+ GB resident.
  Loading the 35B-A3B (35 GB) alongside is fine; don't load two big models at once.

## Gotchas

- `~/.cache/huggingface/hub/models--Qwen--*` entries may be TEMPLATE-ONLY stubs
  (just chat_template.jinja, no weights). Check for *.safetensors before assuming.
- Qwen3.5 dense = hybrid arch (GatedDeltaNet + full attention every 4th layer);
  MLPs are standard SwiGLU (`mlx_lm/models/qwen3_5.py`, MLP from qwen3_next).
- Eval prompts disable thinking via `enable_thinking=False`; the template injects
  an empty `<think></think>`. `strip_thinking` handles models that still emit it.
- Pruning = masking (zeroing channels), mathematically equal to removal; sweeps
  reload the model per config rather than undoing masks.
- Unstructured sparsity gives ZERO speedup on Metal — findings only count when
  cashed out as whole channels/experts/layers.
- Reference J-lens implementation (torch): ~/Documents/LatentPlayground/jacobian-lens.

## Agent context (scope + memory)
<!-- BEGIN agent-context (managed by ~/.agents/bin/project-sync.sh) -->
- You are in **PROJECT scope** (this repo). Everything that is true across projects lives in user-scope canon (`~/.agents/AGENTS.md` + skills) and is NOT repeated here; this file holds only what is true of THIS repo.
- Project memory + shared skills: `.agents/` (gitignored). Read `.agents/memory/MEMORY.md` first.
- `.claude`/`.agents` here may be symlinks; verify with `readlink` before claiming a write landed.
- This file holds project facts only. Check with `~/.agents/bin/canon-echo.sh .`; a real exception is marked `<!-- canon-override: <rule> — <why> (date) -->`.
- Refresh infra: `~/.agents/bin/project-sync.sh .`
<!-- END agent-context -->
