# GazeLoop: Gaze-LLE as a tool for Claude on GRASP-Bench (runs on Chalk)

Conditions: a = frames only · b = + Gaze-LLE text · c = + Gaze-LLE arrows · d = arrows + text. Model: Claude Opus.
Everything heavy runs on a Chalk GPU (H100) and writes to the volume chalk://hypoloop-cache/gaze_opus/. Emails (smoke test, results, errors) go to jonas.juchelka@gmail.com.

1. Hugging Face (once): accept the conditions on https://huggingface.co/datasets/interlive/GRASP,
   create a Read token at https://huggingface.co/settings/tokens, then store it in Chalk (hidden input):
     read -s "T?Paste HF token (hidden): " && echo && printf '%s' "$T" | chalk secret set HF_TOKEN && unset T
2. Start:   python gazeloop/chalk/gaze_job.py start        -> "Queued on Chalk", then close the lid
3. Alerts:  ntfy app, topic gazeloop-jj-c225e182  (or: python gazeloop/chalk/gaze_job.py status)
4. Debug:   python gazeloop/chalk/gaze_job.py logs         (log, error, format report)
5. Results: python gazeloop/chalk/gaze_job.py fetch        -> results/out/results.md, accuracy.png, examples/, answers.csv
Options: GAZE_N=1000 (all gaze questions) · GAZE_GPU=nvidia-h100-80gb · GAZE_MODEL=claude-opus-5-5 · GAZE_RUN=opus
Run from ~/hypoloop. Tests (no GPU, no API): cd gazeloop && python -m pytest -q tests
