# Prompt for the PC agent: add shot accuracy to the report and re-record the replays

You are on the Windows workstation (RTX 3060) in the DotShot repository, where `runs/` holds the final checkpoints and metrics of the v2.2 benchmark. This is a small documentation task. **Do not retrain anything, do not change the simulator, the rewards or any policy, and do not change any number already in the report.** The user likes the current PDF; it must stay the same apart from the additions below.

Follow `AGENTS.md`. Use `/ponytail` for the small code changes and `/humanizer` (file mode) for every prose edit.

## Why

Watching the replays, the agents waste many shots. Measured on the Mac with the calibrated scripted policy (8 episodes per setting, non-official seeds, so these numbers are only for orientation and must not appear in the report):

- the scripted expert hits only about 54–57% of the shots it fires on Stages 3–4;
- about a third of all bullets leave the arena and about one in ten ends in cover;
- 128 aim directions instead of 32 raise that only to 58–62%, and deciding every tick instead of every 8 ticks does not raise it at all.

So most misses come from the game rules (homing enemies that change direction, so linear leading fails at range; up to 2 bullets in flight per target, so the second one often flies on after a kill), not from the learners. The cloned-start learners start from this expert, so they should miss about as often. The report never shows this, because hit accuracy is logged but not tabulated. The replays in `docs/assets/videos/` were also recorded at twice the game speed (1 tick in 4 at 30 fps), which makes the agents hard to follow.

## Setup

```powershell
git fetch origin
git switch fix/report-hit-accuracy
git pull
```

This branch already contains two changes made on the Mac: `scripts/report_final.py` now outputs a `Hit (%)` column (`hit_accuracy` = hits of any element / shots fired, mean over seeds or episodes), and two broken `runs\final` paths in `README.md` are fixed.

## Tasks

1. **Regenerate the Stage 3 and Stage 4 summaries** with the same commands and directories that produced the committed `docs/results/final_stage3.json` and `final_stage4.json` (see `docs/04-experiments-log.md` and the README). Learner rows read `test/hit_accuracy` from each seed's `metrics.jsonl`; baseline rows read `hit_accuracy` from each episode in `runs/baselines/stage{3,4}/*.json`.
   - If the baseline JSONs lack `hit_accuracy`, rerun the scripted baselines with `configs/baselines/stage{3,4}_baselines.yaml` (evaluation only, deterministic test seeds).
   - **Check that every number except the new column is identical** to the committed JSON (compare the `markdown` fields). If anything else differs, stop and report it instead of committing.
   - Do the same for Stages 1–2 only if it is free (same check); the report's Stage 1–2 table does not need the column.

2. **LaTeX report** (`docs/paper/dotshot_marl_report.tex`):
   - Add a `Hit` column to `tab:results-stage3` and `tab:results-stage4`, right after `Right element`, for every row including the scripted reference. Extend the column spec by one `c`; keep `\resizebox`. Add one clause to each caption saying that Hit is the share of fired shots that hit an enemy.
   - Add one bullet to the **Limitations** list, *Shot efficiency*, of two or three sentences: give the measured hit rates (expert and the range across cloned-start learners, from your regenerated JSON), say that misses are mostly a property of the rules (homing enemies defeat linear leading; a second bullet often flies on after a kill), and that improving it would need a rule change and new training, which this report does not do. Only state where the bullets end up if you measure it yourself on the official test seeds (≥ 32 episodes of the scripted policy, saved under `docs/results/dev/`); otherwise leave that detail out.
   - Change nothing else. Recompile with MiKTeX (two passes plus BibTeX), check there are no errors, no undefined references and no new overfull boxes, and check the page count did not change.

3. **Re-record the two replays at half speed**, same runs and episodes as the committed ones:
   ```powershell
   .\.venv\Scripts\python.exe scripts\enjoy.py --run runs\final\stage3\s3_mat_bc\seed_2 --episode 2 --record docs\assets\videos\stage3_mat.mp4 --frame-skip 1 --fps 30
   .\.venv\Scripts\python.exe scripts\enjoy.py --run runs\final\stage4\s4_harl_mappo_bc\seed_0 --episode 1 --record docs\assets\videos\stage4_mappo.mp4 --frame-skip 1 --fps 30
   ```
   `--frame-skip 1 --fps 30` shows 30 ticks per second, half the game's 60. Confirm the printed summary matches the experiment log (Stage 3: won, Core at 21%; Stage 4: won, Core at 46%). If a file exceeds ~20 MB, re-encode it with ffmpeg (`-c:v libx264 -crf 26 -pix_fmt yuv420p`) rather than skipping frames. Also save real-time versions (`--frame-skip 2 --fps 30`) only if the user asks.

4. **Docs**: add "(half speed)" to the video links in `README.md` and `docs/04-experiments-log.md`, and the recording flags to the log sentence. Paste the regenerated Stage 3–4 tables into the experiment log where the old ones are. Add one dated status line to `.agents/docs/ROADMAP.md`.

5. **Finish**: run `pytest` and `scripts/validate_docs.py`, run `/ponytail-review` on the diff, delete this prompt file, commit with clear messages, push the branch and open a pull request into `dev` that lists the new column values and confirms that no other number changed.

## Stop and ask if

- any regenerated number other than Hit differs from the committed results;
- a replay no longer reproduces the logged episode;
- the PDF layout changes (page count, figure placement) and you cannot restore it without touching other content.
