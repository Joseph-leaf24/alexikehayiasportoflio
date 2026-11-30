# The autopilot: the local model builds, Claude refines at the end

The Site 2 remaster runs unattended. A local model in LM Studio builds every remaining chunk in `../CHECKPOINT.md`,
one per session, each from its brief in `../briefs.md`. When none is left, Claude does one final pass (R2): it reviews
everything for bugs and refines it, without redoing what works. Nobody needs to be in the loop.

## How it works (`autopilot.ps1`)

- **The local model's steps.** The autopilot starts LM Studio's server, loads the model, and hands the model one task
  per session from `../CHECKPOINT.md`: its own cut-off chunk first, then the next unticked one. Chunks are small (a
  few files, about 150 lines), so a session is short and its context stays small. A big task takes several sessions; its "Left:" note says where it stopped. Each step
  ends with the checks and a line in the checkpoint's "Local model log".
- **How a step can end:**
  - **done**, or **out of turns with something changed** (it carries on next session from its "Left:" note);
  - **LM Studio or connection trouble**, including Claude Code failing to start or a session silent for 40 minutes:
    retried as it was, and it never counts against the task (after 3 in a row the autopilot restarts LM Studio's
    server and waits 15 minutes);
  - **a real failure**: running out of context, repeating the same action 4 times in a row (the session is stopped
    at once), or using all its turns without changing anything. The next session on that task is told why and works
    in smaller pieces (a numbered list of small steps in its "Left:" note, then only the first). After 4 real
    failures the chunk is blocked for Claude: its line becomes `**Claude:** (blocked)`, it's marked *(blocked)*,
    "Known bugs" says why, and the local model moves on.
- **Claude's turn.** When no chunk is left for the local model, the autopilot unloads it and runs headless Claude Code
  sessions on R2. Claude Code streams a usage meter; at **95%** of Claude's 5-hour window the run stops, and the
  autopilot waits for the window to reset.
- **The end.** It stops by itself when CHECKPOINT.md says `REMASTER COMPLETE`, or when the file `autopilot.stop`
  appears in this folder.
- **It runs on its own.** It's started through Windows' process service (WMI), in a hidden window, so closing VS Code,
  the dashboard or a chat doesn't end it, and LM Studio, which it starts, survives too. Sleep pauses it; it carries
  on when the PC wakes. A restart or shutdown stops it: press Start again afterwards.

## How the sessions share state

Each session starts fresh. They work from the same files and follow the same rules:

- **The shared files** in `Site 2/docs/remaster/`: `CHECKPOINT.md` (the tasks, "Known bugs", "In progress" and the
  "Local model log"), `PLAN.md` (the scope), `battle-notes.md` (the map of the code), `old-engine-map.md` (where things
  live in the old engine), and `git diff`.
- **"In progress" says who is doing what:** one line per chunk (`**Local model:**` or `**Claude:**`, the chunk, its
  files and a "Left:" note), removed when it's done. A line left there was cut off; the next session of the same
  model carries on with it.
- **The local model does exactly what its task says:** no extra features, no refactoring, no files it didn't list,
  no tests before phase F, no hacks or TODOs. When unsure, it writes its question in the log, marks
  the task *(blocked)* and stops.
- **It stays within bounds:** it may not commit, push, branch or reset (blocked in the tool permissions too), edit
  `src/engine/` or delete files. It reads the deleted old engine from git with `git show fe7d154:...`.

## The dashboard: one task, one button

Run **Terminal > Run Task... > "Remaster: dashboard"** (the only task, in `.vscode/tasks.json`). It starts a small
local server (`dashboard.mjs`, no dependencies) and opens **http://localhost:8090**. Press **Start**; the rest is
automatic. **Stop** ends the autopilot within about 10 seconds and unloads the local model; the next start carries on
from "In progress".

The page refreshes every 2 seconds and shows the progress (from `CHECKPOINT.md`), who is working, Claude's usage, the
local model's tokens/s (from LM Studio's own stats), the events, and the live activity of both models.

The dashboard only opens a browser when started from the VS Code task (`--open`), and only connects to LM Studio once
it's running: it never starts LM Studio itself.

Logs are in `logs/` (kept out of git): `autopilot-live.log` (the live activity), `autopilot.log` (the events), one
file per session with its full stream, and `state.json` for the dashboard.

## The local model and LM Studio

- **Model:** Qwen3.6-35B-A3B (`qwen3.6-35b-a3b`, unsloth UD-IQ4_XS, 17.7 GB: since 2026-11-30, 4.7 GB lighter than
  the UD-Q4_K_XL it replaced, which ran this PC out of memory), about 25 tokens/s. Its vision add-on
  (`mmproj`) isn't downloaded: it would cost 1.8 GB of memory, and nothing here needs it. To download the model again:
  `curl -L -o ~/.lmstudio/models/unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`.
- **Its LM Studio settings** live outside this repo, in
  `~/.lmstudio/.internal/user-concrete-model-default-config/unsloth/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf.json`,
  under `load`:
  - all layers on the GPU (`offloadRatio` 1), with 70% of the large "expert" weights in RAM and 30% on the GPU
    (`numCpuExpertLayersRatio` 0.7): about 11 GB of RAM and 7.15 GB of the GPU's 8 GB, measured on 2026-11-30 with a
    10k-token prompt, leaving 1 GB of GPU memory spare;
  - no memory-mapping (`tryMmap` false): mapped, the whole 17.7 GB file stays in RAM even for the layers copied to
    the GPU (measured: 16.8 GB instead of 11);
  - flash attention, and the prompt memory (KV cache) on the GPU at `q8_0` (without it the GPU runs out of memory and
    the engine crashes);
  - a 65,536 context and one slot (`numParallelSessions` 1): enough for a chunk, and it leaves this PC more memory;
    even LM Studio's own reload after a crash is usable.
- **`~/.lmstudio/.internal/hardware-config.json`:** `load.gpuStrictVramCap` false. LM Studio's memory estimate wrongly
  counts the experts as going to the GPU, so its cap would leave most layers on the CPU.
- **What the autopilot adds for each session:**
  - it checks the loaded model has the 65,536 context and one slot, and reloads it if not;
  - Claude Code gets only the tools the model uses (`--tools Bash,Edit,Read,Write,Glob,Grep`, no skills, no MCP
    servers): its opening prompt drops from about 47k tokens to 11k, and there are no subagents (with one slot, a
    second conversation evicts the main one);
  - replies are capped at 12,000 tokens and Claude Code compacts at 50,000, so the prompt and a reply always fit;
  - tests run with 1 worker (`--maxWorkers=1`): the model takes most of this PC's 31 GB.
- **The memory guard.** On 2026-11-30 the model, VS Code, Chrome and the model's own test runs filled the 31 GB:
  Windows swapped to disk, the PC froze and LM Studio's engine crashed. So the autopilot watches Windows' available
  memory: it loads the model only with 13 GB available (otherwise it waits, shown as "Paused: waiting for free
  memory" on the dashboard, and carries on by itself once there's room), and if it drops below 0.8 GB during a
  session it stops the session and unloads the model at once. That never counts against the task. With the split
  above it runs with Chrome, VS Code and Spotify open.
- **The dashboard outlives VS Code:** the autopilot starts it itself, hidden, whenever it isn't running.
- **Changing this model's settings in the LM Studio app can overwrite these.** If the speed drops to about 3 tokens/s,
  re-apply them.

## Other commands

| Command | What it does |
|---|---|
| `autopilot.ps1 -Start` / `-Stop` | The same as the dashboard's buttons |
| `autopilot.ps1 -Test` | One short, cheap cycle: Claude, the local model, Claude again |
| `autopilot.ps1 -LocalTask` | The local model does one real task, then the script exits |

## Limits to know

- Anthropic doesn't officially support Claude Code on non-Claude models. It works here, but the quality is the local
  model's, which is why Claude reviews and refines everything in R2.
- Memory is tight with the model loaded (about 11 GB of RAM plus most of the GPU): the guard above keeps the PC
  usable. Don't run other GPU-heavy programs (games, video editing) while it works.
