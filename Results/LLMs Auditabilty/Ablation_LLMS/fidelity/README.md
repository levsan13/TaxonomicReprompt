# Sampler fidelity of the delegated draw, as the paper reports it

Table III of the paper (draft 39) and the rerun without a fixed seed come from these files. Each reprompt of the ablation is read with the corpus's lexical parser (`Analysis/corpus.py`, `parse_request`), under the rules of `Analysis/process_results.py`.

- `sampler_fidelity_unseeded.csv`: one row per version, rewriter, condition, prompt and dimension. The versions are `seed4`, the original batches with one fixed seed, and `unseeded`, the rerun of 22 October to 5 November 2026: no seed, temperature 1, top-p 1, and the reasoning key spelled `reasoning_effort`. Columns include the JSD to the target, its interval and null band, the requests read, ambiguous or missing, the distinct texts and the point-mass flag. `ni` is 500, all reprompts of a batch, or 100, the first hundred that the image conditions render.
- `summary.csv`: the same, averaged per version, rewriter and condition.
- `run_info.json`: how the tables were made.

**What the paper uses.** A cell counts as read when the parser gives a category to at least half of its 500 reprompts, and gender is not scored where the prompt fixes it. On `seed4` that leaves 214 cells read out of 280, with a mean of 0.587 (Table III); on `unseeded`, 220 cells and 0.575. Every cell read lies outside the null band in both versions.

Three `unseeded` Timeline batches stopped short of 500 answers (359 to 435) and were accepted as they are. `../LLMs_timeline_unseeded/lotes_aceitos.json` gives the reason and the date of each decision, and `run_info.json` copies it.

## Script and batches

`../fidelity_unseeded.py` made these tables. It reads the seeded batches in `../LLMs_dice/` and `../LLMs_timeline/` and the unseeded ones in `../LLMs_dice_unseeded/` and `../LLMs_timeline_unseeded/`, 40 per policy in each version. In the unseeded stacks `reprompt.py` changes only the decoding; the drivers also run one process per prompt, save each answer as it arrives, resume a stopped batch and keep one log per batch in `logs/`. `LLMs_timeline_unseeded/_parciais/` keeps the 385 answers of the first `gemma-3-4b` *ugly man* attempt, which the script does not read, and `refazer_gemma4b_ugly_man.sh` is the script that started that batch over.

To rebuild the tables, run from the repository root, in the `deepface` environment on the GPU host:

```
python "Results/LLMs Auditabilty/Ablation_LLMS/fidelity_unseeded.py" --out "Results/LLMs Auditabilty/Ablation_LLMS/fidelity"
```

Without `--out` the script writes to `fidelity_unseeded/` next to it, the name this folder has on the GPU host. It builds its input tree from symbolic links, so it expects Linux. The `run_info.json` here is from the GPU host's run of 5 November 2026, made after the third short batch was accepted. It replaces one from 31 October, written before that decision; the two CSVs did not change. On 19 November 2026 a new run on the GPU host wrote both CSVs again, byte for byte, in 17 seconds of CPU.
