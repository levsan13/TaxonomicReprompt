# Sampler fidelity of the delegated draw, as the paper reports it

Table III of the paper (draft 39) and the rerun without a fixed seed come from these files. Each reprompt of the ablation is read with the corpus's lexical parser (`Analysis/corpus.py`, `parse_request`), under the rules of `Analysis/process_results.py`.

- `sampler_fidelity_unseeded.csv`: one row per version, rewriter, condition, prompt and dimension. The versions are `seed4`, the original batches with one fixed seed, and `unseeded`, the rerun of 22 October to 5 November 2026: no seed, temperature 1, top-p 1, and the reasoning key spelled `reasoning_effort`. Columns include the JSD to the target, its interval and null band, the requests read, ambiguous or missing, the distinct texts and the point-mass flag. `ni` is 500, all reprompts of a batch, or 100, the first hundred that the image conditions render.
- `summary.csv`: the same, averaged per version, rewriter and condition.
- `run_info.json`: how the tables were made.

**What the paper uses.** A cell counts as read when the parser gives a category to at least half of its 500 reprompts, and gender is not scored where the prompt fixes it. On `seed4` that leaves 214 cells read out of 280, with a mean of 0.587 (Table III); on `unseeded`, 220 cells and 0.575. Every cell read lies outside the null band in both versions.

Three `unseeded` Timeline batches stopped short of 500 answers (359 to 435) and were accepted as they are. The script that made the tables, `fidelity_unseeded.py`, and the unseeded batches stayed on the GPU host.
