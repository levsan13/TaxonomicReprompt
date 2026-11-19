"""
=============================================================================
dashboard.py - the web panel: the queue, the corpus and the analysis, followed
from a browser
=============================================================================

The successor of `watch cat progresso.txt`. It shows, refreshed every few
seconds:

  Visão geral        how much of the corpus exists, the pace, the expected end,
                     GPU, memory and disk, what is running now, warnings, the
                     corpus by condition and architecture, images per hour
  Fila               the block the queue itself writes (progresso.txt) and every
                     script with its state, times and exit code; start and stop
  Análise ao vivo    the supervisor, the extraction on the CPU, and the partial
                     tables and figures made while the queue renders
  Resultados finais  the tables and figures of Analysis/run_analysis.sh tudo
  Imagens            the images written last, and any cell
  Logs e sistema     every log, the processes and the machine

The panel observes: it reads files and the process table (monitor.py), so it
can be opened on a queue started from a terminal, closed and opened again.
What it starts - a queue, the supervisor - is detached from it (control.py).

Access. With --share Gradio opens a public link (https://....gradio.live) that
reaches this machine through a tunnel; it lasts one week, and starting the panel
again gives a new one. The panel always asks for a user and a password when it
is shared: two accounts are created on the first run and kept in
Dashboard/state/credentials.json (readable by the owner only):
    operador    sees everything and can start/stop the queue and the supervisor
    visitante   sees everything, changes nothing
Set DASHBOARD_PASSWORD / DASHBOARD_VIEWER_PASSWORD to choose the passwords.

Usage, on the GPU host, from the repository root (environment-dashboard.yml):
    python Dashboard/dashboard.py --share
    bash Dashboard/run_dashboard.sh          # the same in the background, plus the supervisor
Local only (no public link):  python Dashboard/dashboard.py     ->  http://127.0.0.1:7860

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import secrets
import sys
import threading
import time
import traceback
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

# The repository has no root .gitignore: do not leave __pycache__ folders in Dashboard/ and Analysis/
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import control  # noqa: E402
import monitor  # noqa: E402
import views  # noqa: E402
from monitor import corpus  # noqa: E402

import gradio as gr  # noqa: E402

OPERATOR, VIEWER = "operador", "visitante"
EXTRA_CSS = """
.trd-log textarea { font-family: ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace !important;
  font-size: 12px !important; line-height: 1.45 !important; white-space: pre !important; overflow-x: auto !important; }
.trd-note { font-size: 13px; }
"""


# =============================================================================
# ONE SNAPSHOT FOR EVERY VIEWER
# =============================================================================

class Live:
    """Reads the state in the background, so that a page refresh costs nothing but HTML."""

    def __init__(self, paths: monitor.Paths, interval: float, scan_interval: float):
        self.paths, self.interval, self.scan_interval = paths, interval, scan_interval
        self._lock = threading.Lock()
        self._scan = monitor.scan_corpus(paths.results)
        self._snapshot = monitor.collect(paths, self._scan)
        self._wake = threading.Event()
        self._rendered: Dict[tuple, str] = {}
        self.error = ""

    def start(self):
        threading.Thread(target=self._loop, name="snapshot", daemon=True).start()

    def _loop(self):
        while True:
            self._wake.wait(self.interval)
            forced = self._wake.is_set()
            self._wake.clear()
            try:
                if forced or time.time() - self._scan.time >= self.scan_interval:
                    self._scan = monitor.scan_corpus(self.paths.results)
                snapshot = monitor.collect(self.paths, self._scan)
                with self._lock:
                    self._snapshot, self._rendered, self.error = snapshot, {}, ""
            except Exception:   # a bad read must not end the loop: keep the last snapshot and say so
                self.error = traceback.format_exc(limit=3)
                print(self.error, file=sys.stderr, flush=True)

    def refresh_now(self):
        self._wake.set()

    @property
    def snapshot(self) -> monitor.Snapshot:
        with self._lock:
            return self._snapshot

    def render(self, name: str, *args) -> str:
        """A view of the current snapshot, drawn once for all viewers."""
        with self._lock:
            snapshot, cache = self._snapshot, self._rendered
        key = (name, *args)
        if key not in cache:
            cache[key] = getattr(views, name)(snapshot, *args)
        return cache[key]


# =============================================================================
# ACCESS
# =============================================================================

def load_credentials(paths: monitor.Paths) -> Dict[str, str]:
    """{user: password} of the two accounts: from the environment, else from the state folder, else new."""
    monitor.ensure_state_dir(paths)
    path = os.path.join(paths.state, "credentials.json")
    stored = monitor.read_json(path)
    wanted = {OPERATOR: os.environ.get("DASHBOARD_PASSWORD"), VIEWER: os.environ.get("DASHBOARD_VIEWER_PASSWORD")}
    out = {user: given or stored.get(user) or secrets.token_urlsafe(12) for user, given in wanted.items()}
    if out != stored:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(out, handle, indent=2)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return out


def is_operator(request: Optional[gr.Request], auth_enabled: bool) -> bool:
    if not auth_enabled:
        return True     # local panel without accounts: whoever reaches it runs it
    return bool(request) and getattr(request, "username", None) == OPERATOR


DENIED = "Só a conta **operador** pode fazer isto."

# =============================================================================
# THUMBNAILS
# =============================================================================


def thumbnail(paths: monitor.Paths, image_path: str, mtime: float, side: int = 320) -> Optional[str]:
    """A small JPEG of a generated image: the originals are megabytes each, too heavy for a tunnel."""
    folder = os.path.join(paths.state, "thumbs")
    os.makedirs(folder, exist_ok=True)
    name = hashlib.sha1(f"{image_path}|{mtime:.3f}|{side}".encode("utf-8")).hexdigest() + ".jpg"
    target = os.path.join(folder, name)
    if not os.path.exists(target):
        try:
            from PIL import Image
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                img.thumbnail((side, side))
                img.save(target, "JPEG", quality=82)
        except Exception:   # still being written, or not an image
            return None
    return target


def prune_thumbnails(paths: monitor.Paths, keep: int = 600):
    folder = os.path.join(paths.state, "thumbs")
    try:
        files = sorted((os.path.join(folder, f) for f in os.listdir(folder)), key=os.path.getmtime)
    except OSError:
        return
    for path in files[:-keep]:
        try:
            os.remove(path)
        except OSError:
            pass


def gallery_items(paths: monitor.Paths, images: Sequence[dict]) -> List[Tuple[str, str]]:
    out = []
    for item in images:
        thumb = thumbnail(paths, item["path"], item["mtime"])
        if thumb:
            caption = (f"{views.condition_tag(item['condition'])} · {item['architecture']} · "
                       f"{corpus.short_prompt(item['prompt'])} · nº {item['id']} · {views.when(item['mtime'])}")
            out.append((thumb, caption))
    return out


# =============================================================================
# THE PAGE
# =============================================================================

def html_box(**kwargs):
    if "apply_default_css" in inspect.signature(gr.HTML.__init__).parameters:
        kwargs.setdefault("apply_default_css", False)
    return gr.HTML(**kwargs)


def build(paths: monitor.Paths, live: Live, auth_enabled: bool, refresh: float, blocks_kwargs: dict) -> gr.Blocks:
    final_tables, final_figures = os.path.join(paths.analysis_out, "tables"), os.path.join(paths.analysis_out, "figures")
    live_tables, live_figures = os.path.join(paths.live, "tables"), os.path.join(paths.live, "figures")

    def figure_choices(folder: str) -> List[str]:
        return monitor.list_outputs(folder, (".png",))

    def figure_path(folder: str, choice: Optional[str]) -> Optional[str]:
        # the choice comes from the browser: accept it only if it is one of the files listed
        if choice and choice in figure_choices(folder):
            return os.path.join(folder, *choice.split("/"))
        return None

    def pick(choices: List[str], current: Optional[str], preferred: Sequence[str] = ()) -> Optional[str]:
        if current in choices:
            return current
        for name in preferred:
            for choice in choices:
                if choice.endswith(name):
                    return choice
        return choices[0] if choices else None

    with gr.Blocks(title="TaxonomicReprompt — painel", **blocks_kwargs) as demo:
        gr.Markdown("## TaxonomicReprompt — geração e análise")
        stamp = html_box(value=live.render("stamp"))

        with gr.Tabs():
            # ---------------------------------------------------------------- overview
            with gr.Tab("Visão geral"):
                tiles = html_box(value=live.render("tiles"))
                alerts = html_box(value=live.render("alerts"))
                running = html_box(value=live.render("running"))
                matrix_mode = gr.Radio(choices=list(views.MATRIX_MODES), value=views.MATRIX_GENERATED,
                                       label="O que a grade mostra", container=False)
                matrix = html_box(value=live.render("matrix", views.MATRIX_GENERATED))
                throughput = html_box(value=live.render("throughput"))

            # ---------------------------------------------------------------- queue
            with gr.Tab("Fila"):
                gr.Markdown("O bloco que a própria fila reescreve a cada 10 s em `Results/progresso.txt`:",
                            elem_classes="trd-note")
                progress = html_box(value=views.mono(live.snapshot.progress_text, "Sem progresso.txt: nenhuma fila "
                                                                                    "gravou progresso nesta pasta."))
                jobs = html_box(value=live.render("jobs_table"))
                with gr.Accordion("Iniciar ou parar a fila (conta operador)", open=False, visible=False) as queue_box:
                    gr.Markdown(
                        "A fila iniciada aqui é `Results/compiler_fila.sh`: os `compiler.sh` dos braços marcados, um de "
                        "cada vez, e depois o HunyuanImage-2.1 dos braços marcados. **Os scripts do diffusers recomeçam "
                        "do zero e regravam as imagens do braço**; o HunyuanImage-2.1 retoma do checkpoint.",
                        elem_classes="trd-note")
                    with gr.Row():
                        q_diffusers = gr.CheckboxGroup(monitor.ARMS, label="Modelos do diffusers — braços")
                        q_hunyuan = gr.CheckboxGroup(monitor.ARMS, label="HunyuanImage-2.1 — braços")
                    with gr.Row():
                        q_parallel = gr.Slider(1, 3, value=2, step=1, label="HunyuanImage-2.1 ao mesmo tempo (HY_PARALELO)")
                        q_check = gr.Button("Conferir o que seria regravado")
                    q_confirm = gr.Checkbox(label="Conferi: quero iniciar esta fila e regravar o que foi listado", value=False)
                    q_start = gr.Button("Iniciar a fila", variant="primary")
                    gr.Markdown("Parar encerra os scripts da fila e os de geração. Um script do diffusers interrompido "
                                "recomeça do zero na próxima vez.", elem_classes="trd-note")
                    with gr.Row():
                        q_stop_word = gr.Textbox(label="Para parar, digite PARAR", placeholder="PARAR")
                        q_stop = gr.Button("Parar a fila", variant="stop")
                    q_message = gr.Markdown()

            # ---------------------------------------------------------------- live analysis
            with gr.Tab("Análise ao vivo"):
                supervisor = html_box(value=live.render("supervisor_panel"))
                with gr.Accordion("Controle do supervisor (conta operador)", open=False, visible=False) as sup_box:
                    with gr.Row():
                        s_start = gr.Button("Iniciar o supervisor", variant="primary")
                        s_stop = gr.Button("Parar o supervisor")
                    with gr.Row():
                        s_auto = gr.Checkbox(label="Rodar a análise final sozinho quando todas as simulações terminarem",
                                             value=control.auto_final_enabled(paths))
                    with gr.Row():
                        s_final_confirm = gr.Checkbox(label="Quero rodar a análise final agora, mesmo com a fila "
                                                            "em andamento ou o corpus incompleto", value=False)
                        s_final = gr.Button("Análise final agora")
                    s_message = gr.Markdown()
                gr.Markdown("Progresso da extração, como `analyze_faces.py` o grava — a de um terminal ou a final "
                            "em `progresso_extracao.txt`, a ao vivo em `progresso_extracao_vivo.txt`:",
                            elem_classes="trd-note")
                extraction = html_box(value=views.mono(live.snapshot.extraction_text, "A extração ainda não rodou."))
                live_extractor = gr.Radio(choices=views.table_extractors(live_tables) or ["deepface"],
                                          value=(views.table_extractors(live_tables) or ["deepface"])[0],
                                          label="Instrumento", container=False)
                live_summary = html_box(value=views.analysis_summary(live_tables))
                with gr.Row():
                    live_fig_choice = gr.Dropdown(choices=figure_choices(live_figures),
                                                  value=pick(figure_choices(live_figures), None, ("jsd_vs_null.png",)),
                                                  label="Figura parcial (Analysis/output/live/figures)", scale=4,
                                                  allow_custom_value=True)
                    live_fig_refresh = gr.Button("Atualizar figuras", scale=1)
                live_fig = gr.Image(value=figure_path(live_figures, pick(figure_choices(live_figures), None,
                                                                         ("jsd_vs_null.png",))),
                                    type="filepath", label="Figura parcial", interactive=False, height=620)

            # ---------------------------------------------------------------- final results
            with gr.Tab("Resultados finais"):
                gr.Markdown("O que `Analysis/run_analysis.sh tudo` grava em `Analysis/output/`: DeepFace e VLM em "
                            "todas as imagens, tabelas com 10.000 réplicas e figuras.", elem_classes="trd-note")
                final_summary = html_box(value=views.analysis_summary(final_tables, partial=False))
                final_extractor = gr.Radio(choices=views.table_extractors(final_tables) or ["deepface"],
                                           value=(views.table_extractors(final_tables) or ["deepface"])[0],
                                           label="Instrumento", container=False)
                with gr.Row():
                    final_fig_choice = gr.Dropdown(choices=figure_choices(final_figures),
                                                   value=pick(figure_choices(final_figures), None, ("jsd_vs_null.png",)),
                                                   label="Figura (Analysis/output/figures)", scale=4,
                                                   allow_custom_value=True)
                    final_refresh = gr.Button("Atualizar listas", scale=1)
                final_fig = gr.Image(value=figure_path(final_figures, pick(figure_choices(final_figures), None,
                                                                           ("jsd_vs_null.png",))),
                                     type="filepath", label="Figura", interactive=False, height=620)
                with gr.Row():
                    table_choice = gr.Dropdown(choices=monitor.list_outputs(final_tables, (".csv",)), value=None,
                                               label="Tabela (Analysis/output/tables)", scale=4,
                                               allow_custom_value=True)
                    table_file = gr.File(label="Baixar a tabela inteira", interactive=False, scale=2)
                table_view = gr.Dataframe(label="Primeiras 200 linhas", interactive=False, max_height=420, wrap=False)

            # ---------------------------------------------------------------- images
            with gr.Tab("Imagens"):
                gr.Markdown("Miniaturas; os originais ficam no servidor.", elem_classes="trd-note")
                with gr.Row():
                    g_condition = gr.Dropdown(["(as últimas gravadas)"] + [c.tag for c in corpus.CONDITIONS],
                                              value="(as últimas gravadas)", label="Condição")
                    g_arch = gr.Dropdown(corpus.ALL_ARCHITECTURES, value=corpus.ALL_ARCHITECTURES[0], label="Arquitetura")
                    g_prompt = gr.Dropdown([corpus.short_prompt(p) for p in corpus.PROMPTS],
                                           value=corpus.short_prompt(corpus.PROMPTS[0]), label="Prompt")
                    g_refresh = gr.Button("Mostrar")
                gallery = gr.Gallery(label="Imagens", columns=6, height=640, object_fit="contain", show_label=False)

            # ---------------------------------------------------------------- logs and system
            with gr.Tab("Logs e sistema"):
                with gr.Row():
                    logs = list(monitor.log_catalog(paths))
                    log_choice = gr.Dropdown(choices=logs, value=logs[0] if logs else None, label="Log", scale=4,
                                             allow_custom_value=True)
                    log_refresh = gr.Button("Atualizar lista", scale=1)
                log_text = gr.Textbox(label="Últimas 200 linhas", lines=24, max_lines=24, interactive=False,
                                      elem_classes="trd-log")
                system = html_box(value=live.render("system_panel"))

        who = gr.Markdown(elem_classes="trd-note")

        # ==================================================================== refresh

        def tick(mode, log_name, live_ext, final_ext):
            snapshot = live.snapshot
            mode = mode if mode in views.MATRIX_MODES else views.MATRIX_GENERATED
            catalog = monitor.log_catalog(paths)
            log = monitor.tail(catalog[log_name]) if log_name in catalog else ""
            return (live.render("stamp"), live.render("tiles"), live.render("alerts"), live.render("running"),
                    live.render("matrix", mode), live.render("throughput"),
                    views.mono(snapshot.progress_text, "Sem progresso.txt: nenhuma fila gravou progresso nesta pasta."),
                    live.render("jobs_table"), live.render("supervisor_panel"),
                    views.mono(snapshot.extraction_text, "A extração ainda não rodou."),
                    views.analysis_summary(live_tables, live_ext),
                    views.analysis_summary(final_tables, final_ext, partial=False),
                    log, live.render("system_panel"))

        tick_inputs = [matrix_mode, log_choice, live_extractor, final_extractor]
        tick_outputs = [stamp, tiles, alerts, running, matrix, throughput, progress, jobs, supervisor,
                        extraction, live_summary, final_summary, log_text, system]
        timer = gr.Timer(refresh)
        timer.tick(tick, tick_inputs, tick_outputs, show_progress="hidden")
        demo.load(tick, tick_inputs, tick_outputs, show_progress="hidden")
        matrix_mode.change(lambda mode: live.render("matrix", mode if mode in views.MATRIX_MODES
                                                    else views.MATRIX_GENERATED), matrix_mode, matrix,
                           show_progress="hidden")

        def on_load(request: gr.Request):
            operator = is_operator(request, auth_enabled)
            name = getattr(request, "username", None) if auth_enabled else None
            text = (f"Conta: **{name}**" + (" — pode iniciar e parar a fila e o supervisor." if operator
                                           else " — só leitura.")) if name else \
                "Painel local, sem contas: quem o abre pode iniciar e parar a fila e o supervisor."
            return gr.update(visible=operator), gr.update(visible=operator), text

        demo.load(on_load, None, [queue_box, sup_box, who])

        # ==================================================================== lists and pictures

        def refresh_live_figures(current):
            choices = figure_choices(live_figures)
            value = pick(choices, current, ("jsd_vs_null.png",))
            extractors = views.table_extractors(live_tables) or ["deepface"]
            return (gr.update(choices=choices, value=value), figure_path(live_figures, value),
                    gr.update(choices=extractors))

        live_fig_refresh.click(refresh_live_figures, live_fig_choice, [live_fig_choice, live_fig, live_extractor])
        live_fig_choice.change(lambda choice: figure_path(live_figures, choice), live_fig_choice, live_fig)
        live_extractor.change(lambda ext: views.analysis_summary(live_tables, ext), live_extractor, live_summary,
                              show_progress="hidden")

        def refresh_final(current_figure, current_table):
            figures = figure_choices(final_figures)
            tables = monitor.list_outputs(final_tables, (".csv",))
            figure = pick(figures, current_figure, ("jsd_vs_null.png",))
            extractors = views.table_extractors(final_tables) or ["deepface"]
            return (gr.update(choices=figures, value=figure), figure_path(final_figures, figure),
                    gr.update(choices=tables, value=current_table if current_table in tables else None),
                    gr.update(choices=extractors))

        final_refresh.click(refresh_final, [final_fig_choice, table_choice],
                            [final_fig_choice, final_fig, table_choice, final_extractor])
        final_fig_choice.change(lambda choice: figure_path(final_figures, choice), final_fig_choice, final_fig)
        final_extractor.change(lambda ext: views.analysis_summary(final_tables, ext, partial=False),
                               final_extractor, final_summary, show_progress="hidden")

        def show_table(choice):
            if not choice or choice not in monitor.list_outputs(final_tables, (".csv",)):
                return None, None
            path = os.path.join(final_tables, *choice.split("/"))
            table = views.read_table(path)
            return path, (table.head(200) if table is not None else None)

        table_choice.change(show_table, table_choice, [table_file, table_view])

        def show_images(condition_tag, arch, prompt_short):
            snapshot = live.snapshot
            condition = next((c for c in corpus.CONDITIONS if c.tag == condition_tag), None)
            if condition is None:
                images = snapshot.scan.latest(18)
            else:
                prompt = next((p for p in corpus.PROMPTS if corpus.short_prompt(p) == prompt_short), corpus.PROMPTS[0])
                arch = arch if arch in corpus.ALL_ARCHITECTURES else corpus.ALL_ARCHITECTURES[0]
                key = (condition.code, arch, prompt)
                ids, times = snapshot.scan.ids.get(key, []), snapshot.scan.mtimes.get(key, [])
                folder = corpus.cell_dir(paths.results, condition, arch, prompt)
                images = [{"path": os.path.join(folder, f"{i}.png"), "mtime": float(t), "condition": condition.code,
                           "architecture": arch, "prompt": prompt, "id": int(i)}
                          for i, t in sorted(zip(ids, times))[:24]]
            prune_thumbnails(paths)
            return gallery_items(paths, images)

        g_refresh.click(show_images, [g_condition, g_arch, g_prompt], gallery)
        demo.load(show_images, [g_condition, g_arch, g_prompt], gallery, show_progress="hidden")

        def refresh_logs(current):
            names = list(monitor.log_catalog(paths))
            return gr.update(choices=names, value=current if current in names else (names[0] if names else None))

        log_refresh.click(refresh_logs, log_choice, log_choice)

        def show_log(name):
            catalog = monitor.log_catalog(paths)
            return monitor.tail(catalog[name]) if name in catalog else ""

        log_choice.change(show_log, log_choice, log_text, show_progress="hidden")

        # ==================================================================== actions (operator only)

        def report(result: Tuple[bool, str]) -> str:
            live.refresh_now()
            ok, message = result
            return f"{'✓' if ok else '✕'} {message}  \n<small>{datetime.now():%d/%m %H:%M:%S}</small>"

        def check_queue(diffusers, hunyuan, request: gr.Request):
            if not is_operator(request, auth_enabled):
                return DENIED
            diffusers = [a for a in monitor.ARMS if a in (diffusers or [])]
            hunyuan = [a for a in monitor.ARMS if a in (hunyuan or [])]
            if not diffusers and not hunyuan:
                return "Marque ao menos um braço."
            lines = control.overwrite_report(live.snapshot, diffusers)
            text = "**Seria iniciado:** diffusers em " + (", ".join(diffusers) or "nenhum braço") + \
                   "; HunyuanImage-2.1 em " + (", ".join(hunyuan) or "nenhum braço") + ".\n\n"
            text += ("**Seria regravado do zero:**\n" + "\n".join(f"- {line}" for line in lines)) if lines else \
                "Nenhuma imagem dos modelos do diffusers seria regravada."
            if live.snapshot.queue_alive:
                text += "\n\n**Já há uma fila rodando: o início será recusado.**"
            return text

        q_check.click(check_queue, [q_diffusers, q_hunyuan], q_message)

        def start_queue(diffusers, hunyuan, parallel, confirmed, request: gr.Request):
            if not is_operator(request, auth_enabled):
                return DENIED, False
            if not confirmed:
                return "Marque a confirmação depois de conferir o que seria regravado.", False
            return report(control.start_queue(live.snapshot, diffusers or [], hunyuan or [], int(parallel))), False

        q_start.click(start_queue, [q_diffusers, q_hunyuan, q_parallel, q_confirm], [q_message, q_confirm])

        def stop_queue(word, request: gr.Request):
            if not is_operator(request, auth_enabled):
                return DENIED, ""
            if (word or "").strip() != "PARAR":
                return "Digite PARAR, em maiúsculas, para confirmar.", word
            return report(control.stop_queue(paths)), ""

        q_stop.click(stop_queue, q_stop_word, [q_message, q_stop_word])

        def guarded(action):
            def run(request: gr.Request):
                if not is_operator(request, auth_enabled):
                    return DENIED
                return report(action())
            return run

        s_start.click(guarded(lambda: control.start_supervisor(paths)), None, s_message)
        s_stop.click(guarded(lambda: control.stop_supervisor(paths)), None, s_message)

        def set_auto(enabled, request: gr.Request):
            if not is_operator(request, auth_enabled):
                return DENIED
            return report(control.set_auto_final(paths, bool(enabled)))

        s_auto.input(set_auto, s_auto, s_message)

        def final_now(confirmed, request: gr.Request):
            if not is_operator(request, auth_enabled):
                return DENIED, False
            if not confirmed:
                return "Marque a confirmação ao lado para rodar a análise final agora.", False
            return report(control.request_final(paths)), False

        s_final.click(final_now, s_final_confirm, [s_message, s_final_confirm])

    return demo


# =============================================================================
# MAIN
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", action="store_true", help="open a public link (gradio.live); always with accounts")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1; 0.0.0.0: the network)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("DASHBOARD_PORT", "7860")))
    ap.add_argument("--refresh", type=float, default=10.0, help="seconds between page refreshes (default 10)")
    ap.add_argument("--scan-interval", type=float, default=30.0,
                    help="seconds between two walks over the image folders (default 30)")
    ap.add_argument("--no-auth", action="store_true",
                    help="no accounts; accepted only on 127.0.0.1 without --share")
    ap.add_argument("--start-supervisor", action="store_true", help="also start Dashboard/supervisor.py if it is not running")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    paths = monitor.Paths()
    monitor.ensure_state_dir(paths)
    if args.no_auth and (args.share or args.host not in ("127.0.0.1", "localhost")):
        print("--no-auth só vale para o painel local (127.0.0.1, sem --share): por um link público ou pela rede, "
              "ele pode iniciar e parar a fila.", file=sys.stderr)
        return 2
    credentials = None if args.no_auth else load_credentials(paths)

    if args.start_supervisor:
        print(control.start_supervisor(paths)[1], flush=True)

    live = Live(paths, max(2.0, args.refresh), args.scan_interval)
    live.start()

    css = views.CSS + EXTRA_CSS
    theme = gr.themes.Default(primary_hue="blue", neutral_hue="gray")
    launch_parameters = inspect.signature(gr.Blocks.launch).parameters
    styled_at_launch = "css" in launch_parameters      # Gradio 6 moved css and theme from Blocks to launch
    blocks_kwargs = {} if styled_at_launch else {"css": css, "theme": theme}
    demo = build(paths, live, credentials is not None, max(2.0, args.refresh), blocks_kwargs)
    demo.queue(default_concurrency_limit=8)

    # What the page may serve as files: the thumbnails, the figures and the tables. Not the state folder,
    # which holds the passwords, and nothing else of the repository.
    served = [os.path.join(paths.state, "thumbs"), os.path.join(paths.analysis_out, "figures"),
              os.path.join(paths.analysis_out, "tables"), os.path.join(paths.live, "figures")]
    for folder in served:
        os.makedirs(folder, exist_ok=True)
    launch = {"server_name": args.host, "server_port": args.port, "share": args.share, "show_error": True,
              "prevent_thread_lock": True, "allowed_paths": served,
              "blocked_paths": [os.path.join(paths.state, "credentials.json")]}
    if "footer_links" in launch_parameters:
        launch["footer_links"] = ["settings"]
    elif "show_api" in launch_parameters:
        launch["show_api"] = False
    if credentials:
        launch.update(auth=list(credentials.items()),
                      auth_message="TaxonomicReprompt — painel. Contas: operador (controla) e visitante (só leitura).")
    if styled_at_launch:
        launch.update(css=css, theme=theme)
    _app, local_url, share_url = demo.launch(**launch)

    links = {"local": local_url, "public": share_url, "started": datetime.now().isoformat(timespec="seconds"),
             "pid": os.getpid()}
    with open(os.path.join(paths.state, "links.json"), "w", encoding="utf-8") as handle:
        json.dump(links, handle, indent=2)
    print("\n" + "=" * 72)
    print(f"Painel local:   {local_url}")
    if args.share:
        if share_url:
            print(f"Link público:   {share_url}   (vale 1 semana; reinicie o painel para um novo)")
        else:
            print("Link público:   não foi criado (sem acesso à internet a partir deste host, ou o binário do túnel\n"
                  "                foi bloqueado; a mensagem do Gradio acima diz qual). Alternativa:\n"
                  f"                ssh -L {args.port}:127.0.0.1:{args.port} <usuário>@<este host>  e abra "
                  f"http://127.0.0.1:{args.port}")
    if credentials:
        # the passwords go to a terminal, never to a log file
        shown = credentials if sys.stdout.isatty() else {user: "(senha no arquivo abaixo)" for user in credentials}
        print(f"Contas:         {OPERATOR} / {shown[OPERATOR]}   (inicia e para a fila e o supervisor)")
        print(f"                {VIEWER} / {shown[VIEWER]}   (só leitura)")
        print(f"                guardadas em {os.path.join(paths.state, 'credentials.json')}")
    else:
        print("Contas:         nenhuma (--no-auth): quem abrir o painel pode iniciar e parar a fila")
    print("=" * 72 + "\n", flush=True)
    try:
        demo.block_thread()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
