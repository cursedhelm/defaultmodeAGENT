"""Sleep page: pick a Hugging Face base, tune and start sleep-time training, watch it learn."""

import asyncio
import time
from typing import Optional

from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (Button, Checkbox, DataTable, Input, Label, ProgressBar, Select, Sparkline,
                             Static, TextArea)

from tui.shared import PATHS, discover_bots

ACTIVE = {"queued", "waiting", "running"}
STAGE_LABEL = {"gate": "waiting for agents to stop", "acquire": "downloading base model", "build": "building pairs",
               "train": "training", "export": "merging and quantizing", "baseline": "quantizing the untrained base",
               "eval": "evaluating", "promote": "promoting"}
PHASE_LABEL = {"loading": "loading model", "preparing": "scoring pairs with the frozen reference",
               "training": "training", "saving": "saving adapter"}
# Settings shown inline here; the full set lives in Config > Sleep.
QUICK_SETTINGS = [("dpo_learning_rate", "DPO lr"), ("sft_learning_rate", "SFT lr"), ("epochs", "epochs"),
                  ("max_steps", "max steps"), ("dpo_beta", "beta"), ("eval_prompts", "eval prompts")]
SCORES = [("redundancy", "redundancy", "lower"), ("shadow_overlap", "similar to frayed", "lower"),
          ("orphan", "orphaned", "lower"), ("distinct2", "word variety", "higher"), ("empty", "empty", "lower")]
CURVES = [("loss", "loss"), ("rewards/accuracies", "picks the survivor"), ("rewards/margins", "reward margin")]


def duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, minutes = divmod(seconds // 60, 60)
    return f"{hours}h {minutes}m" if hours else f"{minutes}m {seconds % 60}s" if minutes else f"{seconds}s"


class SleepPage(VerticalScroll):
    DEFAULT_CSS = """
    SleepPage .sleep-row { height: 3; }
    SleepPage .sleep-row Select { width: 22; }
    SleepPage .sleep-row Input { width: 1fr; }
    SleepPage .sleep-row Button { min-width: 10; }
    SleepPage .setting { width: 1fr; height: 3; }
    SleepPage .setting Label { width: auto; padding: 1 1 0 1; }
    SleepPage .setting Input { width: 1fr; }
    SleepPage .section { padding: 1 1 0 1; text-style: bold; }
    SleepPage #sleep-summary { height: auto; max-height: 12; padding: 0 1; }
    SleepPage #sleep-progress-text { padding: 0 1; }
    SleepPage #sleep-progress { padding: 0 1; }
    SleepPage .curve-label { padding: 0 1; }
    SleepPage Sparkline { height: 3; margin: 0 1; }
    SleepPage #sleep-scores { height: 8; }
    SleepPage #sleep-results { height: 8; }
    SleepPage #sleep-runs { height: 8; }
    SleepPage #sleep-log { height: 14; }
    """
    REFRESH_SECONDS = 5

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.agent: Optional[str] = None
        self.status: dict = {}
        self.detail: dict = {}
        self.settings: dict = {}
        self.results: list[dict] = []
        self.selected_run: Optional[str] = None
        self.generation = 0

    def compose(self) -> ComposeResult:
        bots = [(b, b) for b in discover_bots()]
        yield Horizontal(
            Select(bots, id="sleep-agent", prompt="select agent"),
            Button("Start run", variant="success", id="sleep-start"),
            Button("Cancel", variant="error", id="sleep-cancel"),
            Button("Check gate", id="sleep-gate"),
            Button("Roll back", id="sleep-rollback"),
            classes="sleep-row",
        )
        yield Static("[dim]select an agent[/dim]", id="sleep-summary")

        yield Label("Run settings [dim](used by the next run; all fields in Config > Sleep)[/dim]", classes="section")
        yield Horizontal(
            Select([("DPO", "dpo"), ("SFT", "sft")], id="sleep-method", value="dpo", allow_blank=False),
            *[Horizontal(Label(label), Input(id=f"set-{name}"), classes="setting") for name, label in QUICK_SETTINGS[:3]],
            classes="sleep-row",
        )
        yield Horizontal(
            Checkbox("promote when eval passes", id="set-auto_promote"),
            *[Horizontal(Label(label), Input(id=f"set-{name}"), classes="setting") for name, label in QUICK_SETTINGS[3:]],
            Button("Save settings", id="sleep-save-settings"),
            classes="sleep-row",
        )

        yield Label("Selected run", id="sleep-run-title", classes="section")
        yield Label("", id="sleep-progress-text")
        yield ProgressBar(total=100, show_eta=False, id="sleep-progress")
        for key, label in CURVES:
            yield Label(f"[dim]{label}[/dim]", id=f"curve-label-{key.replace('/', '-')}", classes="curve-label")
            yield Sparkline([], id=f"curve-{key.replace('/', '-')}")
        yield Label("Eval [dim](held-out DMN prompts scored against the agent's own indexes)[/dim]", classes="section")
        yield DataTable(id="sleep-scores", cursor_type="none")
        yield Label("", id="sleep-verdict")

        yield Label("Runs [dim](Enter shows a run)[/dim]", classes="section")
        yield DataTable(id="sleep-runs", cursor_type="row")
        yield Label("Base model [dim](Enter on a result selects it)[/dim]", classes="section")
        yield Horizontal(
            Input(placeholder="search Hugging Face (e.g. gemma-4, Qwen3.5)", id="sleep-query"),
            Input(value="unsloth", placeholder="owner", id="sleep-author"),
            Button("Search", id="sleep-search"),
            Button("Download base", id="sleep-download"),
            classes="sleep-row",
        )
        yield DataTable(id="sleep-results", cursor_type="row")
        yield Horizontal(
            Input(placeholder="nightly start HH:MM (empty = manual only)", id="sleep-time"),
            Button("Save schedule", id="sleep-schedule"),
            Button("Promote run", id="sleep-promote"),
            classes="sleep-row",
        )
        yield Label("Run log", classes="section")
        yield TextArea(id="sleep-log", read_only=True, soft_wrap=True)

    def on_mount(self):
        self.query_one("#sleep-results", DataTable).add_columns("Repository", "Size", "Task", "Train VRAM", "Downloads", "")
        self.query_one("#sleep-runs", DataTable).add_columns("Run", "Status", "Method", "Stage", "Redundancy vs base", "Model")
        self.query_one("#sleep-scores", DataTable).add_columns("Metric", "Untrained base", "This run", "Current model", "Change")
        bots = discover_bots()
        if bots:
            self.query_one("#sleep-agent", Select).value = bots[0]
        self.set_interval(self.REFRESH_SECONDS, self._tick)

    # -- helpers -----------------------------------------------------------
    def service(self):
        from sleeptime.service import SleepService
        return SleepService(PATHS.root, self.agent)

    async def call(self, method: str, *args, message: str | None = None):
        if not self.agent:
            self.app.notify("Select an agent first", severity="warning")
            return None
        try:
            result = await asyncio.to_thread(lambda: getattr(self.service(), method)(*args))
        except Exception as error:
            self.app.notify(str(error), severity="error", timeout=8)
            return None
        if message:
            self.app.notify(message)
        await self.refresh_status()
        return result

    async def refresh_status(self, gate: bool = False):
        if not self.agent:
            return
        # Agent switches can overlap a slow load; only the latest request may render.
        self.generation += 1
        generation, service = self.generation, self.service()
        try:
            status = await asyncio.to_thread(service.status, gate)
            settings = await asyncio.to_thread(service.run_settings)
        except Exception as error:
            if generation == self.generation:
                self.query_one("#sleep-summary", Static).update(f"[red]{error}[/red]")
            return
        if generation != self.generation:
            return
        self.status, self.settings = status, settings
        active = (status.get("active") or {})
        if active.get("id") or active.get("run_id"):
            self.selected_run = active.get("id") or active.get("run_id")
        elif not self.selected_run and status["runs"]:
            self.selected_run = status["runs"][0]["id"]
        self.render_status(gate)
        self.render_settings()
        await self.show_run()

    async def _tick(self):
        runs = self.status.get("runs") or []
        downloading = (self.status.get("download") or {}).get("status") == "running"
        if self.status.get("active") or downloading or (runs and runs[0]["status"] in ACTIVE):
            await self.refresh_status()

    # -- rendering ---------------------------------------------------------
    def render_status(self, gate: bool):
        from cli.sleep import render_status
        s = self.status
        text = render_status({**s, "runs": []}).replace("No sleep runs yet.", "").replace("runs:", "").strip()
        if not gate and s.get("gate") is None:
            text += "\n[dim]gate: press Check gate to see whether agents are running[/dim]"
        self.query_one("#sleep-summary", Static).update(text)
        time_input = self.query_one("#sleep-time", Input)
        if not time_input.has_focus:
            time_input.value = s["schedule"].get("time") or ""
        runs = self.query_one("#sleep-runs", DataTable)
        runs.clear()
        for run in s["runs"]:
            scores = (run.get("eval") or {}).get("scores") or {}
            delta = "—"
            if scores.get("candidate") and scores.get("baseline"):
                change = scores["candidate"]["redundancy"] - scores["baseline"]["redundancy"]
                passed = (run.get("eval") or {}).get("passed")
                delta = f"{change:+.3f}" + ("" if passed is None else " passed" if passed else " not promoted")
            runs.add_row(run["id"], run["status"] + (" · promoted" if run.get("promoted") else ""),
                         run.get("method", ""), run.get("stage") or "—", delta,
                         (run.get("model") or {}).get("name", "—"), key=run["id"])

    def render_settings(self):
        if not self.settings:
            return
        method = self.query_one("#sleep-method", Select)
        if not method.has_focus:
            method.value = self.settings["method"]["value"]
        checkbox = self.query_one("#set-auto_promote", Checkbox)
        checkbox.value = bool(self.settings["auto_promote"]["value"])
        for name, _ in QUICK_SETTINGS:
            field = self.query_one(f"#set-{name}", Input)
            if not field.has_focus:
                field.value = str(self.settings[name]["value"])
                field.tooltip = self.settings[name]["description"]

    async def show_run(self):
        log = self.query_one("#sleep-log", TextArea)
        if not self.selected_run:
            log.text = "No sleep runs yet."
            return
        try:
            self.detail = await asyncio.to_thread(lambda: self.service().run(self.selected_run, 300))
        except Exception as error:
            log.text = str(error)
            return
        run = self.detail["run"]
        self.query_one("#sleep-run-title", Label).update(f"Selected run [dim]{run['id']} · {run.get('method')}[/dim]")
        self.render_progress()
        self.render_curves()
        self.render_scores()
        text = "\n".join(self.detail["log"]) or "No output yet."
        if run.get("error"):
            text += "\n\n" + run["error"]
        log.text = text
        log.scroll_end(animate=False)

    def render_progress(self):
        run, progress = self.detail["run"], self.detail.get("progress") or {}
        bar = self.query_one("#sleep-progress", ProgressBar)
        label = self.query_one("#sleep-progress-text", Label)
        if run["status"] not in ACTIVE:
            bar.update(total=100, progress=100 if run["status"] == "succeeded" else 0)
            label.update(f"{run['status']}" + (" · promoted" if run.get("promoted") else "")
                         + (f" · {run['error']}" if run.get("error") else ""))
            return
        if run.get("stage") == "train" and progress.get("phase") == "training" and progress.get("max_steps"):
            elapsed = progress["updated"] - progress["started"]
            rate = elapsed / progress["step"] if progress["step"] else 0
            eta = f" · about {duration(rate * (progress['max_steps'] - progress['step']))} left" if rate else ""
            bar.update(total=progress["max_steps"], progress=progress["step"])
            label.update(f"training · step {progress['step']} of {progress['max_steps']} · epoch "
                         f"{progress['epoch']:.2f} of {progress['epochs']} · {duration(elapsed)} elapsed{eta}")
        elif run.get("stage") == "train" and progress.get("phase"):
            bar.update(total=None)
            label.update(PHASE_LABEL.get(progress["phase"], progress["phase"]))
        elif run.get("stage") == "eval" and progress.get("stage") == "eval":
            parts = len(progress["models"])
            done = progress["model_index"] * progress["total"] + progress["done"]
            bar.update(total=parts * progress["total"], progress=done)
            label.update(f"evaluating {progress['model']} · prompt {progress['done']} of {progress['total']} "
                         f"· model {progress['model_index'] + 1} of {parts}")
        else:
            bar.update(total=None)
            label.update(STAGE_LABEL.get(run.get("stage"), run.get("stage") or run["status"]))

    def render_curves(self):
        metrics = self.detail.get("metrics") or []
        dpo = (self.detail["run"].get("method") or "dpo") == "dpo"
        for key, label in CURVES:
            values = [float(m[key]) for m in metrics if key in m]
            ident = key.replace("/", "-")
            spark = self.query_one(f"#curve-{ident}", Sparkline)
            spark.display = bool(values) and (dpo or key == "loss")
            spark.data = values
            text = f"[dim]{label}[/dim]"
            if values:
                text += f"  first {values[0]:.3f} · latest {values[-1]:.3f} · min {min(values):.3f} · max {max(values):.3f} · {len(values)} steps"
                if key == "loss" and dpo:
                    text += " [dim](0.693 = no preference)[/dim]"
                if key == "rewards/accuracies":
                    text += " [dim](0.5 = chance)[/dim]"
            elif key == "loss":
                text += "  [dim]curves appear once the first step is logged[/dim]"
            label_widget = self.query_one(f"#curve-label-{ident}", Label)
            label_widget.display = dpo or key == "loss"
            label_widget.update(text)

    def render_scores(self):
        table = self.query_one("#sleep-scores", DataTable)
        table.clear()
        result = self.detail["run"].get("eval") or {}
        scores = result.get("scores") or {}
        for key, label, direction in SCORES:
            cells = [f"{scores[m][key]:.3f}" if m in scores else "—" for m in ("baseline", "candidate", "current")]
            change = (f"{scores['candidate'][key] - scores['baseline'][key]:+.3f}"
                      if "candidate" in scores and "baseline" in scores else "—")
            table.add_row(f"{label} ({direction} better)", *cells, change)
        verdict = self.query_one("#sleep-verdict", Label)
        if result.get("passed") is None:
            verdict.update("[dim]no verdict yet[/dim]" if scores else "")
        elif result["passed"]:
            verdict.update("✓ passed: frays less than the base without degenerating")
        else:
            verdict.update("✗ not promoted: " + "; ".join(result.get("reasons") or []))

    # -- events ------------------------------------------------------------
    @on(Select.Changed, "#sleep-agent")
    async def on_agent(self, event: Select.Changed):
        if isinstance(event.value, str):
            self.agent, self.selected_run = event.value, None
            await self.refresh_status(gate=True)

    @on(Button.Pressed, "#sleep-gate")
    async def on_gate(self):
        await self.refresh_status(gate=True)

    @on(Button.Pressed, "#sleep-start")
    async def on_start(self):
        record = await self.call("start", None, message="Sleep run started")
        if record:
            self.selected_run = record["id"]

    @on(Button.Pressed, "#sleep-cancel")
    async def on_cancel(self):
        await self.call("cancel", message="Sleep run cancelled")

    @on(Button.Pressed, "#sleep-rollback")
    async def on_rollback(self):
        await self.call("rollback", message="Rolled back · applies on next launch")

    @on(Button.Pressed, "#sleep-download")
    async def on_download(self):
        await self.call("download", message="Downloading base model in the background")

    @on(Button.Pressed, "#sleep-schedule")
    async def on_schedule(self):
        value = self.query_one("#sleep-time", Input).value.strip() or None
        await self.call("set_schedule", value, message=f"Schedule: {value or 'manual only'}")

    @on(Button.Pressed, "#sleep-promote")
    async def on_promote(self):
        if not self.selected_run:
            self.app.notify("Select a run first", severity="warning")
            return
        await self.call("promote", self.selected_run, message="Promoted · applies on next launch")

    @on(Button.Pressed, "#sleep-save-settings")
    async def on_save_settings(self):
        if not self.settings:
            return
        values = {}
        method = self.query_one("#sleep-method", Select).value
        if method != self.settings["method"]["value"]:
            values["method"] = method
        auto = self.query_one("#set-auto_promote", Checkbox).value
        if auto != self.settings["auto_promote"]["value"]:
            values["auto_promote"] = auto
        for name, label in QUICK_SETTINGS:
            raw = self.query_one(f"#set-{name}", Input).value.strip()
            kind = self.settings[name]["type"]
            try:
                value = int(raw) if kind == "int" else float(raw) if kind == "float" else raw
            except ValueError:
                self.app.notify(f"{label} must be a number", severity="error")
                return
            if value != self.settings[name]["value"]:
                values[name] = value
        if not values:
            self.app.notify("No setting changed")
            return
        await self.call("update_run_settings", values, message=f"Saved {len(values)} setting(s) · used by the next run")

    @on(Button.Pressed, "#sleep-search")
    @on(Input.Submitted, "#sleep-query")
    async def on_search(self):
        from sleeptime.service import search
        query = self.query_one("#sleep-query", Input).value.strip()
        if not query:
            return
        author = self.query_one("#sleep-author", Input).value.strip() or None
        table = self.query_one("#sleep-results", DataTable)
        table.clear()
        try:
            self.results = await asyncio.to_thread(search, query, author)
        except Exception as error:
            self.app.notify(f"Search failed: {error}", severity="error")
            return
        for r in self.results:
            flags = " ".join(f for f, on_ in (("gated", r["gated"]), ("cached", r["cached"])) if on_)
            table.add_row(r["id"], f"{r['params_b']}B", r["task"], f"~{r['train_vram_gb']} GB",
                          str(r["downloads"]), flags, key=r["id"])
        if not self.results:
            self.app.notify("No full-weight text models matched")

    @on(DataTable.RowSelected, "#sleep-results")
    async def on_result(self, event: DataTable.RowSelected):
        repo = event.row_key.value
        await self.call("select", repo, message=f"Base model: {repo}")

    @on(DataTable.RowSelected, "#sleep-runs")
    async def on_run(self, event: DataTable.RowSelected):
        self.selected_run = event.row_key.value
        await self.show_run()
