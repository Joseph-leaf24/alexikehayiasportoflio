# Remaster autopilot: the local model (in LM Studio) builds every remaining chunk in CHECKPOINT.md, one per session.
# When it has nothing left it can do, Claude does one final pass alone (R2: review everything for bugs and refine it),
# waiting out its usage limit whenever it hits 95%. Shared state lives in Site 2/docs/remaster/CHECKPOINT.md.
#
# Normally driven from the dashboard (dashboard.mjs, the VS Code task "Remaster: dashboard"): its Start button runs
# -Start, and Stop creates autopilot.stop in this folder, which ends the current session within about 10 seconds.
#
#   -Test        one short, cheap cycle (Claude -> simulated limit -> local model -> simulated reset -> Claude)
#   -LocalTask   the local model does one real task, then the script exits
#   -Start       starts the autopilot in a hidden window and returns
#   -Stop        stops a running autopilot within about 10 seconds
param([switch]$Test, [switch]$LocalTask, [switch]$Start, [switch]$Stop)

$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
$model = "qwen3.6-35b-a3b"
$SwitchAt = 0.95         # Claude's 5-hour utilization at which its run stops until the window resets
$MaxTries = 4            # real failures on one task (each retry in smaller pieces) before it's blocked for Claude
$MaxRepeats = 4          # the same action this many times in a row means the local model is stuck in a loop
# The memory guard (2026-11-30: the 35B model plus VS Code, Chrome and the model's own test runs filled this PC's 31 GB,
# Windows swapped to disk and everything froze). Measured as Windows' available memory (free plus reclaimable cache).
# The model's 17.7 GB is split, without memory-mapping, as about 11 GB in RAM and 7 GB on the GPU (LOCAL-MODEL.md), so
# it runs with Chrome, VS Code and Spotify open.
$MinFreeGB = 0.8         # below this during a local session: stop it and unload the model before the PC freezes
$LoadFreeGB = 13         # needed before the model is (re)loaded: its 11 GB in RAM plus room for its checks
# A session silent this long is hung. Claude streams something every few seconds, subagents included; a local reply
# is capped at 12k tokens (about 10 minutes at its speed, plus reading the prompt).
$StallMinutes = @{ claude = 20; local = 40 }
$here = $PSScriptRoot
$repo = (Resolve-Path (Join-Path $here "..\..\..\..")).Path
$checkpoint = Join-Path $repo "Site 2\docs\remaster\CHECKPOINT.md"
$stopFile = Join-Path $here "autopilot.stop"
$logDir = Join-Path $here "logs"
New-Item -ItemType Directory -Force $logDir | Out-Null
$log = Join-Path $logDir "autopilot.log"
$live = Join-Path $logDir "autopilot-live.log"
$lockFile = Join-Path $logDir "autopilot.lock"
$lms = Join-Path $env:USERPROFILE ".lmstudio\bin\lms.exe"
# Claude Code's binary, from the newest installed VS Code extension. Looked up for every session: VS Code updates the
# extension often and removes the old folder.
function Get-ClaudePath {
  $dirs = Get-ChildItem (Join-Path $env:USERPROFILE ".vscode\extensions") -Directory -Filter "anthropic.claude-code-*" |
    Sort-Object LastWriteTime -Descending
  foreach ($d in $dirs) {
    $exe = Join-Path $d.FullName "resources\native-binary\claude.exe"
    if (Test-Path $exe) { return $exe }
  }
  return $null
}

# A running autopilot holds autopilot.lock open; Windows releases it the moment the process ends, however it ends.
# Windows' available memory in GB: free plus the cache it can reclaim at once.
function Get-FreeGB {
  try { return [math]::Round((Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory).AvailableMBytes / 1024, 1) }
  catch { return 99 }
}

# The dashboard, started the way the autopilot is (through WMI, hidden) when it isn't up, so it outlives VS Code and
# whatever started it. Without --open: it never opens a browser by itself.
function Start-Dashboard {
  try { Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:8090/api/state" | Out-Null; return } catch { }
  $node = (Get-Command node -ErrorAction SilentlyContinue).Source
  if (-not $node) { return }
  $startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
  [void](Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = "`"$node`" `"$(Join-Path $here 'dashboard.mjs')`""; CurrentDirectory = $here
    ProcessStartupInformation = $startup
  })
}

function Test-Running {
  try { [IO.File]::Open($lockFile, "OpenOrCreate", "ReadWrite", "None").Close(); return $false } catch { return $true }
}

function Start-Autopilot {
  Remove-Item $stopFile -ErrorAction SilentlyContinue
  # Started through WMI, so it isn't part of whatever launched it (a chat session, the dashboard, VS Code): when that
  # ends, Windows ends everything it started. Hidden: nothing to click into (a click puts a console in "select" mode,
  # which freezes the script writing to it).
  $startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
  $command = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$PSCommandPath`""
  $result = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $command; CurrentDirectory = $here; ProcessStartupInformation = $startup
  }
  if ($result.ReturnValue -ne 0) { throw "Couldn't start the autopilot (WMI error $($result.ReturnValue))" }
}

if ($Stop) {
  New-Item -ItemType File -Force $stopFile | Out-Null
  Write-Host "Stop requested: the autopilot ends its current session within about 10 seconds."
  exit 0
}
if ($Start) {
  if (Test-Running) { Write-Host "The autopilot is already running."; exit 1 }
  Start-Autopilot
  Write-Host "Autopilot started (hidden window; the dashboard shows what it does)."
  exit 0
}

# One autopilot at a time. (A few tries: the dashboard's check opens the file for an instant every 2 seconds.)
$lock = $null
foreach ($try in 1..5) {
  try { $lock = [IO.File]::Open($lockFile, "OpenOrCreate", "ReadWrite", "None"); break } catch { Start-Sleep -Milliseconds 300 }
}
if (-not $lock) { Write-Host "The autopilot is already running."; exit 1 }

Add-Type -Namespace Autopilot -Name Native -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);
[DllImport("kernel32.dll")] public static extern IntPtr GetStdHandle(int handle);
[DllImport("kernel32.dll")] public static extern bool GetConsoleMode(IntPtr handle, out uint mode);
[DllImport("kernel32.dll")] public static extern bool SetConsoleMode(IntPtr handle, uint mode);
'@
# Keep the PC awake while this process runs (released automatically when it exits).
[void][Autopilot.Native]::SetThreadExecutionState([uint32]"0x80000001")
# Switch off the console's QuickEdit mode: a click in the window would otherwise freeze this script until Esc.
$consoleIn = [Autopilot.Native]::GetStdHandle(-10)
$consoleMode = [uint32]0
if ([Autopilot.Native]::GetConsoleMode($consoleIn, [ref]$consoleMode)) {
  [void][Autopilot.Native]::SetConsoleMode($consoleIn, [uint32](($consoleMode -band 0xFFFFFFBF) -bor 0x80))
}

$guard = "Never run git commit, push, branch, checkout, switch, reset, rebase, merge or stash. Never create branches or pull requests."

$claudePrompt = @"
You are doing the final pass of the Site 2 remaster unattended: phase R2 in Site 2/docs/remaster/CHECKPOINT.md. The
local model has built B3 and its F chunks, one small chunk at a time, from the briefs in
Site 2/docs/remaster/briefs.md; Claude built C1 and C2 in chat. Read CHECKPOINT.md (its "Working rules"), briefs.md
and battle-notes.md first. If any (Claude only) chunk is still unticked (C1, C2, F.2d to F.2f), build those first, in
order, from their briefs; then the review below.

1. Bugs first: everything under "Known bugs", and anything the checks report (run them all in Site 2/, tests with
   --maxWorkers=2). Remove each bug from the list once it's fixed and verified.
2. Review everything the local model built (B3, F.1a, F.2a to F.2c): every "Local model log" entry not marked
   (reviewed), git diff, and the code, against its brief. Fix every bug you find. Then refine it a little: make each feature match its brief's
   goal and numbers, tidy code that's hacky, duplicated or doesn't follow the existing patterns, and improve the
   art and behaviour where it's clearly weaker than the brief asks. Don't redo a feature unless it's broken beyond a
   fix. Mark each log entry (reviewed) once its work is reviewed.
3. Finish a task marked (blocked) if it's small; otherwise leave it blocked and say why in the log.
4. Check the scene in a headless Playwright browser with its own temporary profile, a few checks at most (npm run
   build, then npx playwright test); never open, close or kill the owner's Chrome, or use its profile. Then rebuild the
   Wallpaper (npm run build in Wallpaper/source/).
5. Before starting, add one line under "In progress": **Claude:** R2. Files: <files>. Left: <what's left>. Keep "Left:"
   current (your run can be stopped at any moment, at 95% usage). When everything is reviewed, fixed and verified,
   with every check passing, tick R2, remove your line, update battle-notes.md, and add REMASTER COMPLETE on a line of
   its own at the end of CHECKPOINT.md (the autopilot and the dashboard look for exactly that line).

Keep it lean: tokens are limited. This run is unattended: do the work yourself or with foreground subagents, and
don't leave background agents running when you finish. $guard
"@
$localPrompt = @"
You are building the Site 2 remaster's features, one small chunk at a time. Claude reviews your work only at the very
end, so be careful and conservative: every check must pass before you tick a chunk. Read
Site 2/docs/remaster/CHECKPOINT.md (its "Working rules" apply to everything you do).
Your chunk starts with its id (like B3.3b). Its brief in Site 2/docs/remaster/briefs.md is the spec: find the chunk
with Grep (pattern "^### B3.3b "), read it, then read its feature's section above it (from the "## B3.3 " heading:
the goal, the old code, the numbers and the art), and the shared recipes it names (R1 to R6, at the top of
briefs.md). Read Site 2/docs/remaster/battle-notes.md only for what the brief points you to. Then write the code.

Your ONE task, chosen for you from CHECKPOINT.md: @@TASK@@
Work on this one only. Any other unfinished tasks wait for later sessions, one at a time.
- If it starts with "**Local model:**", it's your own task, cut off earlier: continue it (git diff and its "Left:"
  note show what's done).
- Otherwise it's a new task: before changing any code, add one line under "In progress": **Local model:** <the
  task>. Files: <files you'll create or change>. Left: <what's left>.
Big tasks take several sessions: keep your line's "Left:" note current as you go, so the next session knows where you
stopped. Do only your chunk, exactly as its brief says: nothing from other chunks, no refactoring, no other files (if
you need another file, add it to your line first). Never touch the files on any other line in "In progress" or
Site 2/src/engine/, and don't delete files. All art must be original pixel art. It's a self-playing scene: never add
player controls. To port something from the old engine (deleted, but kept in git), read its code in parts with git
show, for example git show fe7d154:"Site 2/src/components/pixel/game.ts" | sed -n '4124,4150p'.
Study the existing code it builds on first and follow its patterns exactly: no hacks, no TODOs, no duplicated code,
small files. You are slow, so keep each reply short: to move existing code or data, copy the file with a node command
and then edit the copy, rather than retyping it; write a new big file in parts of about 150 lines. Your context is
small, so keep what you read small: find things with Grep first and read big files in parts (Read with offset and
limit); never print a whole diff (use git diff --stat, then one file at a time piped to head -150); and cut long
command output down to its end (for example npx vitest run 2>&1 | tail -40). Then run npm run
typecheck, npm run lint, npm run format:check and npx vitest run --maxWorkers=1 in Site 2/ (one test worker: with you
loaded, more run this PC out of memory), and fix what fails in your own code.
Unless your chunk is about tests, never write new tests (phase F adds them). Change an existing test only where your
chunk deliberately changes what it checks, as little as possible, and say so in the log. If an existing test fails
because of your change and you can't fix it in your own code, add one line about it under "Known bugs".

When the chunk is done, tick it in "Next tasks", remove your line, and add a dated line under "Local model log" in
CHECKPOINT.md: what you changed, the files, and whether every check passed. If you notice a bug outside your task,
add one line about it under "Known bugs" instead of fixing it. If you get stuck or are unsure, don't guess: write the
question for Claude in the log (with the files you changed), mark the task (blocked) in "Next tasks", change your
line's label to "**Claude:** (blocked)" so it waits for Claude's review, and stop. $guard
"@

# Added to the local model's prompt when its last session on the same task failed: smaller pieces this time.
$smallerPieces = @"

Your last session on this task failed: @@REASON@@
So work in smaller pieces this time. If your line's "Left:" note has no numbered list of steps yet, first write one:
small steps, each touching a few files and doable in one session. If it already has one, split its next step into
smaller ones. Then do only the first remaining step, tick it in the note, and stop.
"@

$allowed = @("Bash(npm *)", "Bash(npx *)", "Bash(node *)", "Bash(git status*)", "Bash(git diff*)", "Bash(git log*)", "Bash(git show*)")
$denied = @("Bash(git commit*)", "Bash(git push*)", "Bash(git branch*)", "Bash(git checkout*)", "Bash(git switch*)",
  "Bash(git reset*)", "Bash(git rebase*)", "Bash(git merge*)", "Bash(git stash*)", "Bash(rm -rf*)")
$localEnv = [ordered]@{
  ANTHROPIC_BASE_URL = "http://localhost:1234"; ANTHROPIC_AUTH_TOKEN = "lmstudio"
  ANTHROPIC_MODEL = $model; ANTHROPIC_DEFAULT_OPUS_MODEL = $model; ANTHROPIC_DEFAULT_SONNET_MODEL = $model
  ANTHROPIC_DEFAULT_HAIKU_MODEL = $model; CLAUDE_CODE_SUBAGENT_MODEL = $model
  CLAUDE_CODE_ATTRIBUTION_HEADER = "0"; CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS = "1"
  # The model's context is 64k (chunks are small, and it leaves the PC more memory): compact at 50k so the prompt plus
  # a capped reply (12k) always fits. The cap also
  # stops a rambling reply early. (Claude Code assumes 1M of context for models it doesn't know.)
  CLAUDE_CODE_AUTO_COMPACT_WINDOW = "50000"; CLAUDE_CODE_MAX_OUTPUT_TOKENS = "12000"
  # The local model is slower than Claude (about 22 tokens/s, and silent while it reads a long prompt): lift Claude
  # Code's stream limits to their maximums so a long reply isn't cut off and retried.
  API_TIMEOUT_MS = "3600000"; CLAUDE_STREAM_IDLE_TIMEOUT_MS = "1800000"; CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS = "1800000"
}

# What the dashboard shows: which model is working, since when, until when, and Claude's last usage reading.
$stateFile = Join-Path $logDir "state.json"
$state = [ordered]@{ pid = $PID; mode = "starting"; since = ""; localUntil = ""; util = -1; resetsAt = "" }
# Keep the last usage reading while its window lasts, so the dashboard isn't blank until Claude's first reply.
try {
  $last = Get-Content $stateFile -Raw -ErrorAction Stop | ConvertFrom-Json
  if ($last.resetsAt -and [datetime]$last.resetsAt -gt (Get-Date)) { $state.util = $last.util; $state.resetsAt = $last.resetsAt }
} catch { }

function Set-State([hashtable]$changes) {
  foreach ($name in $changes.Keys) { $state[$name] = $changes[$name] }
  $tmp = "$stateFile.tmp"
  [IO.File]::WriteAllText($tmp, ($state | ConvertTo-Json -Compress))
  Move-Item -Force $tmp $stateFile
}

function Set-Mode([string]$mode, $until = "") {
  $untilText = if ($until) { ([datetime]$until).ToString("o") } else { "" }
  Set-State @{ mode = $mode; since = (Get-Date).ToString("o"); localUntil = $untilText }
}

# Appends a line while letting the dashboard read the file at the same time (Add-Content blocks readers).
$utf8 = New-Object Text.UTF8Encoding($false)
function Add-Line([string]$path, [string]$line) {
  $bytes = $utf8.GetBytes($line + "`r`n")
  foreach ($try in 1..20) {
    try {
      $file = [IO.File]::Open($path, "Append", "Write", "ReadWrite")
      try { $file.Write($bytes, 0, $bytes.Length) } finally { $file.Close() }
      return
    } catch [IO.IOException] { Start-Sleep -Milliseconds 100 }
  }
}

function Write-Live($text) {
  $line = "{0}  {1}" -f (Get-Date -Format "HH:mm:ss"), $text
  Add-Line $live $line
  Write-Host $line
}

function Write-Log($text) {
  Add-Line $log ("{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $text)
  Write-Live "== $text"
}

# Waits, but returns as soon as a stop is requested.
function Wait-UnlessStopped([int]$seconds) {
  $until = (Get-Date).AddSeconds($seconds)
  while ((Get-Date) -lt $until -and -not (Test-Path $stopFile)) { Start-Sleep -Seconds 5 }
}

function Get-Short([string]$text, [int]$max) {
  $one = ($text -replace "\s+", " ").Trim()
  if ($one.Length -le $max) { return $one }
  return $one.Substring(0, $max) + "..."
}

function Get-InputSummary($inputs) {
  foreach ($name in "file_path", "command", "pattern", "path", "description", "prompt", "url") {
    $value = $inputs.$name
    if ($value) { return (Get-Short ([string]$value) 140) }
  }
  return ""
}

function Format-Arg([string]$a) { if ($a -match '[\s()*]') { return '"' + $a + '"' } return $a }

# Highest utilization across the usage windows in a rate_limit_event (0..1), or -1 if it has none.
function Get-Utilization($info) {
  $max = -1.0
  if ($info.unifiedWindows) {
    foreach ($w in $info.unifiedWindows.PSObject.Properties) {
      if ($null -ne $w.Value.utilization) { $max = [Math]::Max($max, [double]$w.Value.utilization) }
    }
  }
  return $max
}

# One headless Claude Code session on Anthropic ("claude") or LM Studio ("local"). Streams its actions to the live
# log. A Claude session is stopped as soon as its usage reaches $SwitchAt or the limit is reported.
function Invoke-Session([string]$backend, [string]$prompt, [int]$maxTurns) {
  $tag = if ($backend -eq "local") { "[Local]" } else { "[Claude]" }
  $psi = New-Object Diagnostics.ProcessStartInfo
  $psi.FileName = Get-ClaudePath
  $argv = @("-p", "--max-turns", "$maxTurns", "--permission-mode", "acceptEdits", "--output-format", "stream-json", "--verbose")
  if ($backend -eq "local") { $argv += @("--model", $model) }
  # The local model gets only the tools it uses: Claude Code's prompt drops from about 47k tokens to 11k, leaving room
  # in its 64k context (a full prompt plus a few big files made auto-compaction thrash on 2026-11-30). That also means
  # no subagents: with one slot, a second conversation evicts the main one, and it crashed LM Studio's engine.
  if ($backend -eq "local") {
    $argv += @("--tools", "Bash,Edit,Read,Write,Glob,Grep", "--disable-slash-commands", "--strict-mcp-config")
  }
  $argv += @("--allowedTools") + $allowed + @("--disallowedTools") + $denied
  $psi.Arguments = ($argv | ForEach-Object { Format-Arg $_ }) -join " "
  $psi.WorkingDirectory = $repo
  $psi.UseShellExecute = $false
  $psi.RedirectStandardInput = $true
  $psi.RedirectStandardOutput = $true
  $psi.RedirectStandardError = $true
  $psi.StandardOutputEncoding = [Text.Encoding]::UTF8
  $psi.StandardErrorEncoding = [Text.Encoding]::UTF8
  foreach ($name in $localEnv.Keys) { [void]$psi.EnvironmentVariables.Remove($name) }
  if ($backend -eq "local") { foreach ($name in $localEnv.Keys) { $psi.EnvironmentVariables[$name] = $localEnv[$name] } }

  try { $proc = [Diagnostics.Process]::Start($psi) } catch {
    # Not the task's fault (Claude Code missing or mid-update): counted as trouble, never against the task.
    Write-Live "$tag Claude Code couldn't start: $($_.Exception.Message)"
    return @{ Code = -1; Infra = $true; Limited = $false; Stalled = $false; Looped = $false; Result = ""; Util = -1; Log = "" }
  }
  $errTask = $proc.StandardError.ReadToEndAsync()
  # Raw UTF-8 bytes: the StreamWriter would put a byte-order mark in front of the prompt.
  $bytes = (New-Object Text.UTF8Encoding($false)).GetBytes($prompt)
  $proc.StandardInput.BaseStream.Write($bytes, 0, $bytes.Length)
  $proc.StandardInput.Close()

  $lines = New-Object System.Collections.Generic.List[string]
  $limited = $false
  $util = -1.0
  $resetsAt = $null
  $resultText = ""
  $subtype = ""
  $stalled = $false
  $looped = $false
  $lastCall = ""
  $lastKey = ""
  $repeats = 0
  $stallLimit = $StallMinutes[$backend]
  $lowMemory = $false
  $memoryCheck = Get-Date
  $lastOutput = Get-Date
  $next = $proc.StandardOutput.ReadLineAsync()
  while ($true) {
    if (Test-Path $stopFile) {
      Write-Live "$tag stop requested: ending this session"
      & taskkill /PID $proc.Id /T /F 2>&1 | Out-Null
      break
    }
    if ($backend -eq "local" -and ((Get-Date) - $memoryCheck).TotalSeconds -ge 5) {
      $memoryCheck = Get-Date
      $free = Get-FreeGB
      if ($free -lt $MinFreeGB) {
        Write-Live "$tag memory down to $free GB free: stopping this session and unloading the model before the PC freezes"
        & taskkill /PID $proc.Id /T /F 2>&1 | Out-Null
        $lowMemory = $true
        break
      }
    }
    if (-not $next.Wait(5000)) {
      if (((Get-Date) - $lastOutput).TotalMinutes -lt $stallLimit) { continue }
      Write-Live "$tag no output for $stallLimit minutes: stopping this hung session"
      & taskkill /PID $proc.Id /T /F 2>&1 | Out-Null
      $stalled = $true
      break
    }
    $line = $next.Result
    if ($null -eq $line) { break }
    $lastOutput = Get-Date
    $next = $proc.StandardOutput.ReadLineAsync()
    $lines.Add($line)
    if (-not $line.Trim()) { continue }
    try { $evt = $line | ConvertFrom-Json } catch { continue }
    switch ($evt.type) {
      "rate_limit_event" {
        $info = $evt.rate_limit_info
        $util = Get-Utilization $info
        if ($info.resetsAt) { $resetsAt = [DateTimeOffset]::FromUnixTimeSeconds([int64]$info.resetsAt).LocalDateTime }
        if ($util -ge 0) { Set-State @{ util = $util; resetsAt = $(if ($resetsAt) { $resetsAt.ToString("o") } else { "" }) } }
        if ($info.status -notlike "allowed*" -or $util -ge $SwitchAt) { $limited = $true }
      }
      "assistant" {
        foreach ($part in $evt.message.content) {
          if ($part.type -eq "text" -and $part.text.Trim()) { Write-Live "$tag says: $(Get-Short $part.text 300)" }
          elseif ($part.type -eq "tool_use") {
            $call = "{0}: {1}" -f $part.name, (Get-InputSummary $part.input)
            Write-Live "$tag $call"
            # Compared in full: building a file in parts means several different edits of the same file in a row.
            $key = $part.name + ($part.input | ConvertTo-Json -Compress -Depth 6)
            if ($key -eq $lastKey) { $repeats++ } else { $lastKey = $key; $repeats = 1 }
            $lastCall = $call
          }
        }
      }
      "result" {
        $resultText = [string]$evt.result
        $subtype = [string]$evt.subtype
        Write-Live ("$tag finished ({0}, {1} turns): {2}" -f $evt.subtype, $evt.num_turns, (Get-Short $resultText 200))
        if ($evt.is_error -and ([string]$evt.result) -match "usage limit|spend limit|rate.?limit|limit reached|hit your .*limit") { $limited = $true }
      }
    }
    if ($backend -eq "local" -and $repeats -ge $MaxRepeats) {
      Write-Live "$tag repeated the same action $repeats times in a row: stopping this session"
      & taskkill /PID $proc.Id /T /F 2>&1 | Out-Null
      $looped = $true
      break
    }
    if ($limited -and $backend -eq "claude") {
      Write-Live ("$tag usage at {0:P0}: stopping this run to hand over" -f [Math]::Max($util, 0))
      & taskkill /PID $proc.Id /T /F 2>&1 | Out-Null
      break
    }
  }
  $proc.WaitForExit()
  $stderr = $errTask.Result
  if ($stderr -match "usage limit|spend limit|rate.?limit|limit reached|hit your .*limit|\b429\b") { $limited = $true }
  $runLog = Join-Path $logDir ("{0}-{1}.log" -f (Get-Date -Format "yyyyMMdd-HHmmss"), $backend)
  ($lines + @("--- stderr ---", $stderr)) | Set-Content -Path $runLog -Encoding UTF8
  if ($util -ge 0) {
    Write-Live ("$tag usage: {0:P0} of the 5-hour window" -f $util)
    Set-State @{ util = $util; resetsAt = $(if ($resetsAt) { $resetsAt.ToString("o") } else { "" }) }
  }
  return @{
    Code = $proc.ExitCode; Limited = $limited; Stalled = $stalled; Looped = $looped; LastCall = $lastCall
    LowMemory = $lowMemory
    Result = $resultText; Subtype = $subtype; Util = $util
    ResetsAt = $resetsAt
    Log = $runLog
  }
}

# LM Studio is driven entirely from here: server, model, context.
function Start-Local {
  & $lms server start --port 1234 2>&1 | Out-Null
  # Loaded with our settings? After an engine crash LM Studio reloads the model by itself with its own defaults (an
  # 8k context, 4 slots), which can't hold Claude Code's prompt.
  $loaded = $null
  try { $loaded = (& $lms ps --json 2>$null | Out-String | ConvertFrom-Json) | Where-Object { $_.identifier -eq $model } } catch { }
  if (-not $loaded -or $loaded.contextLength -ne 65536 -or $loaded.parallel -ne 1) {
    & $lms unload --all 2>&1 | Out-Null
    # Only with room for it and its checks: otherwise wait (closing programs frees it; so does leaving the PC alone)
    $free = Get-FreeGB
    if ($free -lt $LoadFreeGB) {
      Write-Log ("waiting for memory: {0} GB available, the model needs {1} GB; it loads by itself once there's room" -f $free, $LoadFreeGB)
      Set-Mode "memory"
      while (-not (Test-Path $stopFile) -and (Get-FreeGB) -lt $LoadFreeGB) { Wait-UnlessStopped 30 }
      if (Test-Path $stopFile) { return }
      Set-Mode "local"
    }
    Write-Log "loading the local model ($model, 64k context)"
    # One request at a time: each parallel slot needs its own GPU memory (LM Studio's tuned settings: LOCAL-MODEL.md).
    & $lms load $model --context-length 65536 --parallel 1 --identifier $model -y 2>&1 | Out-Null
  }
}

# The local model's chunk, chosen here so it can't pick the wrong one, and only one at a time: its own cut-off chunk
# first, then the first unticked one. Anything marked (blocked) or (Claude only), like the final pass R2, is skipped.
# $null when nothing is left for it.
function Get-LocalTask {
  $text = Get-Content $checkpoint -Raw
  foreach ($who in @("Local model")) {
    # The local model sometimes writes its line as a list item ("- **Local model:** ...").
    foreach ($m in [regex]::Matches($text, "(?m)^(?:- )?\*\*$($who):\*\* (.+?)\r?$")) {
      if ($m.Groups[1].Value -notmatch "\(blocked|\(Claude only") { return "**$($who):** " + $m.Groups[1].Value }
    }
  }
  foreach ($m in [regex]::Matches($text, '(?ms)^- \[ \] (.*?)\r?\n(?=- \[|#|\r?\n|\z)')) {
    $task = ($m.Groups[1].Value -replace "\s+", " ").Trim()
    if ($task -notmatch "\(blocked\)|\(Claude only\)") { return $task }
  }
  return $null
}

# What the work looks like on disk (every change git sees, the checkpoint included), to tell whether a session that
# used all its turns got anywhere.
function Get-WorkState {
  $diff = & git -C $repo diff 2>$null | Out-String
  # New files git doesn't track yet: by size and time, since git only lists their names.
  $new = & git -C $repo ls-files --others --exclude-standard 2>$null | ForEach-Object {
    $f = Get-Item -LiteralPath (Join-Path $repo $_) -ErrorAction SilentlyContinue
    if ($f) { "$_ $($f.Length) $($f.LastWriteTimeUtc.Ticks)" }
  } | Out-String
  return ($diff + $new).GetHashCode()
}

function Get-TaskKey([string]$task) {
  $text = $task -replace '^\*\*(Local model|Claude):\*\* (\(blocked\) )?', ''
  return $text.Substring(0, [Math]::Min(60, $text.Length))
}

# Hands a task the local model can't do back to Claude: its "In progress" line becomes "**Claude:** (blocked)", its
# entry in "Next tasks" is marked (blocked) so no local session picks it again, and "Known bugs" says why. Claude
# builds it in phase R.
function Block-Task([string]$task, [string]$reason) {
  $text = Get-Content $checkpoint -Raw
  $nl = if ($text -match "`r`n") { "`r`n" } else { "`n" }
  $body = $task -replace '^\*\*(Local model|Claude):\*\* ', ''
  $start = [regex]::Escape(((($body -split '\s+') | Select-Object -First 3) -join ' '))
  $text = ([regex]('(?m)^(?:- )?\*\*(Local model|Claude):\*\* (?=' + $start + ')')).Replace($text, '**Claude:** (blocked) ', 1)
  $text = ([regex]('(?m)^- \[ \] (?=' + $start + ')')).Replace($text, '- [ ] *(blocked)* ', 1)
  $note = "- {0}: the local model failed it $MaxTries times, even in smaller pieces (last: {1}). Blocked for Claude." -f (Get-Short $body 80), (Get-Short $reason 160)
  $safe = $note.Replace('$', '$$')
  $text = $text -replace '(?m)^_\(none known\)_\r?$', $safe
  if ($text -notmatch [regex]::Escape($note)) {
    $text = ([regex]'(?ms)(^## Known bugs\r?\n.*?\r?\n\r?\n)').Replace($text, '$1' + $safe + $nl, 1)
  }
  [IO.File]::WriteAllText($checkpoint, $text)
}

function Stop-Local { & $lms unload --all 2>&1 | Out-Null }

if ($Test) {
  Set-Mode "test"
  Write-Log "TEST 1/4: Claude answers and reports its usage"
  $r = Invoke-Session "claude" "Reply with the single word OK." 1
  Write-Log ("TEST: Claude exit {0}, limit: {1}, usage {2:P0}, window resets {3}" -f $r.Code, $r.Limited, $r.Util, $r.ResetsAt)
  Write-Log "TEST 2/4: simulated limit, starting the local model"
  Start-Local
  Write-Log "TEST 3/4: the local model reads the checkpoint with Claude Code's tools"
  $read = "Use the Read tool to read Site 2/docs/remaster/CHECKPOINT.md, then reply with one line: the first unticked task. Don't change any files."
  $r = Invoke-Session "local" $read 4
  Write-Log ("TEST: local exit {0}" -f $r.Code)
  Write-Log "TEST 4/4: simulated reset, Claude probe, then unload"
  $p = Invoke-Session "claude" "Reply with the single word OK." 1
  Stop-Local
  Write-Log ("TEST: Claude exit {0}, limit: {1}; local model unloaded" -f $p.Code, $p.Limited)
  Set-Mode "stopped"
  exit 0
}

if ($LocalTask) {
  Set-Mode "local"
  $task = Get-LocalTask
  if (-not $task) { Write-Log "LOCAL TASK: no task is left for the local model"; Set-Mode "stopped"; exit 0 }
  Write-Log "LOCAL TASK: $(Get-Short $task 120)"
  Start-Local
  $r = Invoke-Session "local" ($localPrompt.Replace("@@TASK@@", $task)) 80
  Stop-Local
  Write-Log ("LOCAL TASK: exit {0} (log: {1})" -f $r.Code, $r.Log)
  Set-Mode "stopped"
  exit 0
}

Write-Log "autopilot started (Claude Code $(Split-Path -Leaf (Split-Path (Split-Path (Split-Path (Get-ClaudePath)))))); the local model builds, then Claude does R2; a session silent for $($StallMinutes.claude) min (Claude) or $($StallMinutes.local) min (local model) counts as hung"
$mode = if (Get-LocalTask) { "local" } else { "claude" }
Set-Mode $mode
$localFailures = 0
$lastFailure = $null

while ($true) {
  if (Test-Path $stopFile) { Remove-Item $stopFile; Write-Log "stop file found: stopping"; break }
  if ((Get-Content $checkpoint -Raw) -match '(?m)^REMASTER COMPLETE\s*$') { Write-Log "the remaster is complete: stopping"; break }

  Start-Dashboard
  if ($mode -eq "local") {
    $task = Get-LocalTask
    if (-not $task) {
      Write-Log "nothing left for the local model: Claude takes over for the final pass (R2: review and refine)"
      Stop-Local
      $mode = "claude"
      Set-Mode "claude"
      continue
    }
    $prompt = $localPrompt.Replace("@@TASK@@", $task)
    $retry = $lastFailure -and $lastFailure.Key -eq (Get-TaskKey $task)
    if ($retry) { $prompt += $smallerPieces.Replace("@@REASON@@", $lastFailure.Reason) }
    Write-Log ("local model step{0}: {1}" -f $(if ($retry) { " (smaller pieces, after a failure)" } else { "" }), (Get-Short $task 120))
    Start-Local
    $before = Get-WorkState
    if (Test-Path $stopFile) { continue }
    $r = Invoke-Session "local" $prompt 80
    if (Test-Path $stopFile) { continue }
    if ($r.LowMemory) {
      # Not the task's fault: its "In progress" line carries it on once the model is back
      Write-Log "memory ran low: the model is unloaded until there's room again (log: $($r.Log))"
      Stop-Local
      continue
    }
    # Three kinds of ending: done (or out of turns with something changed: it carries on next session from its
    # "Left:" note); trouble with LM Studio or the connection, which says nothing about the task (retried as it was,
    # never blocks it); or a real failure: running out of context, a loop of the same action, or all its turns used
    # without changing anything. Only real failures count, and each retry works in smaller pieces.
    $progress = (Get-WorkState) -ne $before
    # (PowerShell's -and and -or have equal precedence, so the brackets matter.)
    $trouble = "API Error|Engine protocol|fetch failed|ECONNREFUSED|socket|timed out|exceeds the available context"
    $infra = $r.Infra -or ((-not $r.Looped) -and ($r.Stalled -or $r.Result -match $trouble))
    if ($r.Code -eq 0 -or ($r.Subtype -eq "error_max_turns" -and $progress)) {
      $localFailures = 0
      $lastFailure = $null
      $how = if ($r.Code -eq 0) { "finished" } else { "used its turns; the next session carries on" }
      Write-Log "local model step $how (log: $($r.Log))"
    } else {
      $reason = if ($r.Looped) { "it got stuck repeating the same action ($(Get-Short $r.LastCall 100))" }
        elseif ($r.Subtype -eq "error_max_turns") { "it used all its turns without changing anything" }
        elseif ($r.Stalled) { "it went silent for too long" } elseif ($r.Result) { $r.Result } else { "exit $($r.Code)" }
      $key = Get-TaskKey $task
      if (-not $infra) {
        $tries = if ($lastFailure -and $lastFailure.Key -eq $key) { $lastFailure.Tries + 1 } else { 1 }
        $lastFailure = @{ Key = $key; Reason = (Get-Short $reason 240); Tries = $tries }
      }
      if ($infra) { $localFailures++ }
      $kind = if ($infra) { "LM Studio or connection trouble" } else { "attempt $($lastFailure.Tries) of $MaxTries at this task" }
      Write-Log "local model step failed ($kind, exit $($r.Code); log: $($r.Log))"
      if (-not $infra -and $lastFailure.Tries -ge $MaxTries) {
        Block-Task $task $lastFailure.Reason
        Write-Log "the local model can't do this task, even in smaller pieces: blocked for Claude's review; moving on"
        $lastFailure = $null
      }
      if ($localFailures -ge 3) {
        Write-Log "LM Studio keeps failing; restarting its server and waiting 15 minutes"
        & $lms server stop 2>&1 | Out-Null
        Stop-Local
        Wait-UnlessStopped 900
        $localFailures = 0
      } else {
        Wait-UnlessStopped 60
      }
    }
    continue
  }

  # Claude: the final phases. At 95% usage, wait for the window to reset (its reset time plus 2 minutes; an hour if
  # the meter gave none), then carry on.
  Write-Log "Claude run starting"
  $r = Invoke-Session "claude" $claudePrompt 400
  if (Test-Path $stopFile) { continue }
  if ($r.Limited) {
    $resumeAt = if ($r.ResetsAt -and $r.ResetsAt -gt (Get-Date)) { $r.ResetsAt.AddMinutes(2) } else { (Get-Date).AddHours(1) }
    Write-Log ("Claude's usage is at the limit; waiting for its window to reset, about {0:HH:mm}" -f $resumeAt)
    Set-Mode "waiting" $resumeAt
    Wait-UnlessStopped ([int]($resumeAt - (Get-Date)).TotalSeconds)
    Set-Mode "claude"
  } elseif ($r.Stalled) {
    Write-Log "Claude's session hung; starting a fresh one (log: $($r.Log))"
  } elseif ($r.Code -ne 0) {
    Write-Log "Claude run ended with an error (exit $($r.Code)); retrying in 10 minutes (log: $($r.Log))"
    Wait-UnlessStopped 600
  } else {
    Write-Log "Claude run finished (log: $($r.Log))"
  }
}
if ($mode -eq "local") { Stop-Local }
Write-Log "autopilot stopped"
Set-Mode $(if ((Get-Content $checkpoint -Raw) -match '(?m)^REMASTER COMPLETE\s*$') { "complete" } else { "stopped" })
$lock.Close()
