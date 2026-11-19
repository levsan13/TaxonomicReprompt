"""
=============================================================================
views.py - what the panel draws: a monitor.Snapshot turned into HTML
=============================================================================

Pure functions, no Gradio: each takes the snapshot (or a table) and returns an
HTML string that dashboard.py puts in a gr.HTML. They can be rendered to a file
and opened in a browser on their own (python Dashboard/views.py out.html).

Conventions:
- Colors come from one palette, declared once in CSS as roles, with their own
  values for the dark theme (Gradio puts the class `dark` on the page). Blue is
  the only data color; the four status colors always come with an icon and a
  word, never alone; text is never colored.
- A ratio against a limit is a meter, not a chart. Every number a tooltip
  shows is also written somewhere a reader can see it without hovering.
- Everything read from a file or from the process table is escaped.

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import html
import math
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import monitor  # noqa: E402
from monitor import corpus  # noqa: E402

# =============================================================================
# STYLE
# =============================================================================

_SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]   # one hue, light to dark
_SEQ_INK_LIGHT = ["#0b0b0b"] * 4 + ["#ffffff"] * 3
_SEQ_INK_DARK = ["#ffffff"] * 3 + ["#0b0b0b"] * 4       # the dark theme runs the ramp the other way

CSS = """
.trd {
  --surface:#fcfcfb; --plane:#f9f9f7; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --axis:#c3c2b7; --border:rgba(11,11,11,.10);
  --accent:#2a78d6; --good:#0ca30c; --warning:#fab219; --serious:#ec835a; --critical:#d03b3b;
  __SEQ_LIGHT__
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--ink);
  font-size: 14px; line-height: 1.4;
}
.dark .trd {
  --surface:#1a1a19; --plane:#0d0d0d; --ink:#ffffff; --ink2:#c3c2b7; --muted:#898781;
  --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,.10);
  --accent:#3987e5;
  __SEQ_DARK__
}
.trd * { box-sizing: border-box; }
.trd .card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.trd h3 { font-size: 14px; font-weight: 600; margin: 0 0 2px; color: var(--ink); }
.trd .sub { color: var(--ink2); font-size: 12.5px; margin: 0 0 10px; }
.trd .muted { color: var(--muted); }
.trd .num { font-variant-numeric: tabular-nums; }
.trd .stamp { color: var(--ink2); font-size: 12.5px; }

.trd .tiles { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
@media (max-width: 900px) { .trd .tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 520px) { .trd .tiles { grid-template-columns: minmax(0, 1fr); } }
.trd .tile .label { color: var(--ink2); font-size: 12.5px; }
.trd .tile .value { font-size: 24px; font-weight: 600; margin: 2px 0; overflow-wrap: anywhere; }
.trd .tile .value small { font-size: 14px; font-weight: 500; color: var(--ink2); }
.trd .tile .value .chip { font-size: 18px; white-space: normal; }
.trd .tile .detail { color: var(--ink2); font-size: 12.5px; margin-top: 6px; }
.trd .tile.hero { grid-column: span 2; }
.trd .tile.hero .value { font-size: 52px; line-height: 1.05; }
@media (max-width: 520px) { .trd .tile.hero { grid-column: auto; } .trd .tile.hero .value { font-size: 44px; } }

.trd .meter { height: 6px; border-radius: 3px; overflow: hidden; margin-top: 8px;
  background: color-mix(in srgb, var(--fill, var(--accent)) 20%, var(--surface)); }
.trd .meter > span { display: block; height: 100%; border-radius: 3px; background: var(--fill, var(--accent)); }
.trd .f-warning { --fill: var(--warning); } .trd .f-critical { --fill: var(--critical); }
.trd .f-good { --fill: var(--good); }

.trd .chip { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
.trd .chip i { display: inline-flex; width: 17px; height: 17px; border-radius: 50%; align-items: center;
  justify-content: center; font-style: normal; font-size: 10px; font-weight: 700; color: #fff;
  background: var(--muted); flex: none; }
.trd .i-good { background: var(--good) !important; } .trd .i-critical { background: var(--critical) !important; }
.trd .i-warning { background: var(--warning) !important; color: #0b0b0b !important; }
.trd .i-serious { background: var(--serious) !important; color: #0b0b0b !important; }
.trd .i-run { background: var(--accent) !important; }
.trd .i-idle { background: transparent !important; color: var(--muted) !important; border: 1px solid var(--axis); }

.trd .alerts { display: flex; flex-direction: column; gap: 8px; }
.trd .alert { display: flex; gap: 8px; align-items: flex-start; }
.trd .alert .chip { margin-top: 1px; }

.trd .run { display: grid; grid-template-columns: minmax(180px, 1.3fr) minmax(120px, 2fr) auto; gap: 4px 14px;
  align-items: center; padding: 8px 0; border-bottom: 1px solid var(--grid); }
.trd .run:last-child { border-bottom: 0; }
.trd .run .name { font-weight: 600; }
.trd .run .meter { margin-top: 0; height: 8px; border-radius: 4px; }
.trd .run .count { text-align: right; white-space: nowrap; }
.trd .run .times { grid-column: 1 / -1; color: var(--ink2); font-size: 12.5px; }
@media (max-width: 640px) { .trd .run { grid-template-columns: 1fr auto; } .trd .run .meter { grid-column: 1 / -1; order: 3; } }

.trd .scroll { overflow-x: auto; }
.trd table { border-collapse: collapse; width: 100%; font-size: 13px; margin: 0; }
.trd th { text-align: left; color: var(--ink2); font-weight: 600; padding: 6px 8px;
  border-bottom: 1px solid var(--axis); white-space: nowrap; background: transparent; }
.trd td { padding: 6px 8px; border-bottom: 1px solid var(--grid); vertical-align: middle; background: transparent; }
.trd tr:last-child td { border-bottom: 0; }
.trd td.nw { white-space: nowrap; }
.trd td.r, .trd th.r { text-align: right; }
.trd td .meter { height: 4px; margin-top: 4px; max-width: 170px; }

.trd table.mx { border-collapse: separate; border-spacing: 4px; min-width: 760px; }
.trd table.mx th { border: 0; font-weight: 500; font-size: 12px; padding: 2px 4px; }
.trd table.mx td { border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; min-width: 76px; }
.trd table.mx td.rowhead { border: 0; white-space: nowrap; min-width: 150px; }
.trd table.mx td.is-run { outline: 2px solid var(--accent); outline-offset: -1px; }
.trd table.mx .v { font-weight: 600; }
.trd table.mx .v small { font-weight: 400; color: var(--muted); }
.trd table.mx .meter { margin-top: 4px; height: 4px; }

.trd table.heat { border-collapse: separate; border-spacing: 2px; width: auto; }
.trd table.heat th { border: 0; font-weight: 500; font-size: 12px; }
.trd table.heat td { border: 0; border-radius: 4px; text-align: right; padding: 7px 10px; min-width: 104px; }
.trd table.heat td.rowhead { text-align: left; white-space: nowrap; }
.trd table.heat td small { display: block; font-size: 11px; opacity: .85; }
__SEQ_CLASSES__

.trd .chart { position: relative; padding: 18px 0 0 40px; }
.trd .plot { position: relative; height: 150px; display: flex; align-items: flex-end; gap: 2px;
  border-bottom: 1px solid var(--axis); }
.trd .gridline { position: absolute; left: 0; right: 0; border-top: 1px solid var(--grid); pointer-events: none; }
.trd .ytick { position: absolute; left: -40px; width: 34px; text-align: right; font-size: 11px; color: var(--muted);
  transform: translateY(-50%); font-variant-numeric: tabular-nums; }
.trd .col { position: relative; flex: 1 1 0; height: 100%; display: flex; align-items: flex-end;
  justify-content: center; min-width: 0; outline: none; }
.trd .bar { width: 100%; max-width: 24px; background: var(--accent); border-radius: 4px 4px 0 0; }
.trd .bar.now { opacity: .5; }
.trd .col:hover .bar, .trd .col:focus .bar { filter: brightness(1.18); }
.trd .col .peak { position: absolute; left: 50%; transform: translate(-50%, -100%); font-size: 11px;
  color: var(--ink2); white-space: nowrap; padding-bottom: 2px; }
.trd .tip { display: none; position: absolute; bottom: calc(100% + 6px); left: 50%; transform: translateX(-50%);
  background: var(--ink); color: var(--surface); padding: 5px 8px; border-radius: 6px; font-size: 12px;
  white-space: nowrap; z-index: 20; pointer-events: none; }
.trd .tip b { font-size: 13px; }
.trd .col:hover .tip, .trd .col:focus .tip { display: block; }
.trd .col.edge-l .tip { left: 0; transform: none; } .trd .col.edge-r .tip { left: auto; right: 0; transform: none; }
.trd .xaxis { display: flex; gap: 2px; height: 20px; }
.trd .xaxis span { flex: 1 1 0; min-width: 0; font-size: 11px; color: var(--muted); white-space: nowrap;
  overflow: visible; padding-top: 3px; }
.trd details { margin-top: 10px; } .trd summary { cursor: pointer; color: var(--ink2); font-size: 12.5px; }

.trd pre.mono { font: 12px/1.45 ui-monospace, SFMono-Regular, Consolas, "Liberation Mono", monospace;
  background: var(--plane); color: var(--ink); border: 1px solid var(--border); border-radius: 8px;
  padding: 10px 12px; margin: 0; white-space: pre; overflow-x: auto; }
.trd .empty { color: var(--muted); padding: 6px 0; }
.trd .kv { display: grid; grid-template-columns: max-content 1fr; gap: 4px 14px; }
.trd .kv dt { color: var(--ink2); } .trd .kv dd { margin: 0; }
.trd .spark { display: block; margin-top: 6px; }
.trd .stack { display: flex; flex-direction: column; gap: 12px; }
"""
CSS = (CSS
       .replace("__SEQ_LIGHT__", " ".join(f"--seq{i}:{c}; --seqink{i}:{k};"
                                          for i, (c, k) in enumerate(zip(_SEQ, _SEQ_INK_LIGHT))))
       .replace("__SEQ_DARK__", " ".join(f"--seq{i}:{c}; --seqink{i}:{k};"
                                         for i, (c, k) in enumerate(zip(_SEQ[::-1], _SEQ_INK_DARK))))
       .replace("__SEQ_CLASSES__", " ".join(f".trd .seq{i} {{ background: var(--seq{i}); color: var(--seqink{i}); }}"
                                            for i in range(len(_SEQ)))))


# =============================================================================
# SMALL HELPERS
# =============================================================================

esc = html.escape
WEEKDAYS = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]


def wrap(body: str) -> str:
    return f'<div class="trd">{body}</div>'


def card(title: str, body: str, subtitle: str = "") -> str:
    head = f"<h3>{esc(title)}</h3>" + (f'<p class="sub">{subtitle}</p>' if subtitle else "")
    return f'<div class="card">{head}{body}</div>'


def num(value: Optional[float]) -> str:
    """1234567 -> 1.234.567"""
    if value is None:
        return "–"
    return f"{int(round(value)):,}".replace(",", ".")


def dec(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def pct(part: float, whole: float, digits: int = 1) -> str:
    return dec(100.0 * part / whole, digits) + " %" if whole else "–"


def size(nbytes: Optional[float]) -> str:
    if nbytes is None:
        return "–"
    for unit, scale in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6)):
        if nbytes >= scale:
            value = nbytes / scale
            return f"{dec(value, 1 if value < 10 else 0)} {unit}"
    return f"{nbytes / 1e3:.0f} kB"


def when(epoch: Optional[float], seconds: bool = False) -> str:
    if not epoch:
        return "–"
    return datetime.fromtimestamp(epoch).strftime("%d/%m %H:%M:%S" if seconds else "%d/%m %H:%M")


def ago(epoch: Optional[float], now: float) -> str:
    return "–" if not epoch else "há " + monitor.fmt_time(now - epoch)


def meter(part: float, whole: float, tone: str = "") -> str:
    share = 0.0 if not whole else max(0.0, min(1.0, part / whole))
    cls = f"meter f-{tone}" if tone else "meter"
    return f'<div class="{cls}" role="img" aria-label="{pct(part, whole)}"><span style="width:{share * 100:.2f}%"></span></div>'


def chip(icon: str, label: str, tone: str = "") -> str:
    return f'<span class="chip"><i class="i-{tone or "idle"}">{esc(icon)}</i>{esc(label)}</span>'


JOB_TONES = {"running": "run", "done": "good", "present": "good", "failed": "critical",
             "interrupted": "serious", "partial": "warning", "empty": "idle"}
ALERT_ICONS = {"critical": ("✕", "crítico"), "serious": ("!", "atenção"), "warning": ("!", "aviso"),
               "info": ("i", "nota")}


def job_chip(job: dict) -> str:
    icon, label = monitor.JOB_STATES[job["state"]]
    if job["state"] == "failed" and job.get("code") is not None:
        label += f" (código {job['code']})"
    return chip(icon, label, JOB_TONES[job["state"]])


def condition_tag(code: str) -> str:
    c = corpus.CONDITION_BY_CODE[code]
    return f"{c.number} {c.label}"


def nice_ceiling(value: float) -> int:
    """A round number at or above value, for an axis: 1, 2, 5 times a power of ten."""
    if value <= 4:
        return 4
    power = 10 ** math.floor(math.log10(value))
    for step in (1, 2, 4, 5, 10):
        if value <= step * power:
            return int(step * power)
    return int(10 * power)


# =============================================================================
# OVERVIEW
# =============================================================================

def stamp(s: monitor.Snapshot) -> str:
    host = esc(str(s.system.get("host", "")))
    queue = chip("▶", "fila rodando", "run") if s.queue_alive else chip("–", "fila parada")
    return wrap(f'<div class="stamp">Atualizado em {when(s.time, True)} · {host} · {queue}</div>')


def sparkline(counts: Sequence[int], width: int = 180, height: int = 30) -> str:
    """The last day, hour by hour: a muted line, the current hour as the accent dot."""
    if not counts or max(counts) <= 0:
        return ""
    top, n, pad = max(counts), len(counts), 4
    step = (width - 2 * pad) / max(1, n - 1)
    points = [(pad + i * step, height - pad - (height - 2 * pad) * c / top) for i, c in enumerate(counts)]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    x, y = points[-1]
    return (f'<svg class="spark" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="Imagens por hora nas últimas {n} horas">'
            f'<polyline points="{line}" fill="none" stroke="var(--muted)" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="var(--accent)" stroke="var(--surface)" stroke-width="2"/></svg>')


def tile(label: str, value: str, detail: str = "", extra: str = "", hero: bool = False) -> str:
    return (f'<div class="card tile{" hero" if hero else ""}"><div class="label">{esc(label)}</div>'
            f'<div class="value">{value}</div>{extra}'
            + (f'<div class="detail">{detail}</div>' if detail else "") + "</div>")


PHASES = {"live": ("▶", "ao vivo", "run"), "waiting": ("!", "em espera", "warning"),
          "final": ("▶", "análise final", "run"), "done": ("✓", "concluída", "good"),
          "failed": ("✕", "falhou", "critical"), "stopped": ("–", "supervisor parado", "")}


def supervisor_phase(sup: dict) -> Tuple[str, str, str]:
    if not sup.get("alive") and sup.get("phase") not in ("done", "failed"):
        return PHASES["stopped"]
    return PHASES.get(sup.get("phase", ""), PHASES["stopped"])


def tiles(s: monitor.Snapshot) -> str:
    expected, present = monitor.EXPECTED_IMAGES, s.present
    out = [tile("Corpus gerado", pct(present, expected),
                f"{num(present)} de {num(expected)} imagens no disco · faltam {num(expected - present)}",
                meter(present, expected), hero=True)]

    rate = s.rate["last_hour"]
    out.append(tile("Ritmo na última hora", f'{num(rate)} <small>imagens</small>',
                    f"última imagem {ago(s.rate['newest'], s.time)}", sparkline(s.rate["counts"][-24:])))

    eta = s.eta
    if eta is not None:
        end = datetime.fromtimestamp(s.time + eta)
        value = f"{WEEKDAYS[end.weekday()]} {end:%d/%m %H:%M}"
        detail = (f"em ~{monitor.fmt_time(eta)} · {num(s.remaining)} imagens a gerar, ao ritmo da "
                  "última hora (estimativa)")
    elif s.queue_alive:
        value, detail = "calculando…", f"{num(s.remaining)} imagens a gerar; ainda sem ritmo medido"
    else:
        value, detail = "–", "nenhuma fila rodando"
    out.append(tile("Fim previsto da geração", value, detail))

    gpus = s.gpu.get("gpus") or []
    if gpus:
        g = gpus[0]
        tone = "critical" if (g["temp"] or 0) >= 88 else ""
        detail = (f"VRAM {dec((g['mem_used'] or 0) / 1024, 0)} de {dec((g['mem_total'] or 0) / 1024, 0)} GB"
                  f" · {dec(g['temp'] or 0, 0)} °C" + (f" · {dec(g['power'], 0)} W" if g.get("power") else ""))
        out.append(tile("GPU" + (f" {esc(g['index'])}" if len(gpus) > 1 else ""),
                        f"{dec(g['util'] or 0, 0)} % <small>de uso</small>", esc(detail) + f" · {esc(g['name'])}",
                        meter(g["mem_used"] or 0, g["mem_total"] or 1, tone)))
    else:
        out.append(tile("GPU", "–", "nvidia-smi não encontrado neste host"))

    total, available = s.system.get("ram_total"), s.system.get("ram_available")
    if total and available is not None:
        used = total - available
        out.append(tile("Memória RAM", f'{dec(used / 1e9, 0)} <small>de {dec(total / 1e9, 0)} GB</small>',
                        f"{size(available)} disponíveis", meter(used, total, "critical" if available < 16e9 else "")))
    free, disk = s.system.get("disk_free"), s.system.get("disk_total")
    if free is not None and disk:
        left = monitor.EXPECTED_IMAGES - present
        out.append(tile("Disco das imagens", f'{size(free)} <small>livres</small>',
                        f"de {size(disk)}" + (f" · faltam {num(left)} imagens a gravar" if left > 0 else ""),
                        meter(disk - free, disk, "critical" if free < 50e9 else "")))

    icon, label, tone = supervisor_phase(s.supervisor)
    deepface = s.coverage.get("deepface", {}).get("final", 0)
    detail = f"DeepFace leu {num(deepface)} de {num(present)} imagens"
    vlm = [(k, v["final"]) for k, v in s.coverage.items() if k != "deepface"]
    if vlm:
        detail += " · " + " · ".join(f"{esc(k)} {num(v)}" for k, v in vlm)
    out.append(tile("Análise", chip(icon, label, tone), detail, meter(deepface, present or 1)))
    return wrap(f'<div class="tiles">{"".join(out)}</div>')


def alerts(s: monitor.Snapshot) -> str:
    if not s.alerts:
        return wrap(card("Avisos", '<div class="empty">Nada a avisar.</div>'))
    order = {"critical": 0, "serious": 1, "warning": 2, "info": 3}
    rows = []
    for level, text in sorted(s.alerts, key=lambda a: order.get(a[0], 9)):
        icon, label = ALERT_ICONS.get(level, ALERT_ICONS["info"])
        tone = level if level != "info" else ""
        rows.append(f'<div class="alert">{chip(icon, label, tone)}<span>{esc(text)}</span></div>')
    return wrap(card("Avisos", f'<div class="alerts">{"".join(rows)}</div>'))


def running(s: monitor.Snapshot) -> str:
    rows = []
    for job in s.jobs:
        if job["state"] != "running":
            continue
        extras = [f"decorrido {monitor.fmt_duration(job['elapsed'])}",
                  f"restante ~{monitor.fmt_duration(job['eta'])}" if job["eta"] is not None else "restante: calculando…",
                  f"PID {job['pid']}"]
        if job.get("vram"):
            extras.append(f"{dec(job['vram'] / 1024, 0)} GB de VRAM")
        if job["architecture"] == monitor.HUNYUAN:
            extras.append(f"{num(job['fresh'])} imagens nesta execução (retoma do checkpoint)")
        rows.append(
            f'<div class="run"><div class="name">{esc(job["arm"])} · {esc(job["architecture"])}</div>'
            f'{meter(job["done"], job["expected"])}'
            f'<div class="count num">{num(job["done"])} / {num(job["expected"])} · {pct(job["done"], job["expected"])}</div>'
            f'<div class="times">{esc(" · ".join(extras))}</div></div>')
    others = [p for p in s.procs if p.kind in ("queue", "analysis") and not p.foreign]
    notes = ""
    if others:
        items = ", ".join(f"{esc(p.script)}{' (esperando)' if p.waiting else ''} PID {p.pid}, {ago(p.started, s.time)}"
                          for p in others)
        notes = f'<p class="sub" style="margin:10px 0 0">Também rodando: {items}</p>'
    body = "".join(rows) or '<div class="empty">Nenhum script de geração rodando.</div>'
    return wrap(card("Em execução agora", body + notes,
                     "Imagens gravadas desde que cada script começou, como nas barras do progress.sh."))


MATRIX_GENERATED = "Imagens geradas"
# what the grid can show -> the extraction CSV it reads (None: the image files themselves)
MATRIX_MODES = {MATRIX_GENERATED: None, "Lidas pelo DeepFace": "deepface", "Lidas pelo VLM": "vlm"}


def matrix(s: monitor.Snapshot, mode: str = MATRIX_GENERATED) -> str:
    """Six conditions by eight architectures; each cell is 8 prompts x 100 images."""
    per_cell = len(corpus.PROMPTS) * monitor.IMAGES_PER_CELL
    # diffusers scripts start from zero: for them, count from the moment the process began
    running_cells = {(c.code, j["architecture"]): (j["start"] if j["architecture"] != monitor.HUNYUAN else None)
                     for j in s.jobs if j["state"] == "running" for c in monitor.arm_conditions(j["arm"])}
    extractor = MATRIX_MODES.get(mode)
    coverage = s.coverage.get(extractor, {}).get("cells", {}) if extractor else {}
    head = "".join(f"<th>{esc(a)}</th>" for a in corpus.ALL_ARCHITECTURES)
    body = []
    for condition in corpus.CONDITIONS:
        cells = [f'<td class="rowhead">{esc(condition.tag)}</td>']
        for arch in corpus.ALL_ARCHITECTURES:
            keys = [(condition.code, arch, p) for p in corpus.PROMPTS]
            present = s.scan.present(keys)
            oldest, newest = s.scan.span(keys)
            by_prompt = ", ".join(f"{corpus.short_prompt(p)} {s.scan.present([(condition.code, arch, p)])}"
                                  for p in corpus.PROMPTS)
            span = f" · gravadas de {when(oldest)} a {when(newest)}" if oldest else ""
            if extractor:
                read = coverage.get((condition.code, arch), 0)
                value, whole, part = f'{num(read)} <small>/ {num(present)}</small>', present, read
                title = f"{read} de {present} imagens existentes com leitura final de {extractor}"
            else:
                value, whole, part = f'{num(present)} <small>/ {num(per_cell)}</small>', per_cell, present
                title = f"{present} de {per_cell} imagens{span} · por prompt: {by_prompt}"
            is_run = (condition.code, arch) in running_cells
            if is_run and not extractor:
                since = running_cells[(condition.code, arch)]
                if since is not None:
                    part = s.scan.since(keys, since)
                    value = f'{num(part)} <small>/ {num(per_cell)}</small>'
                    title = (f"Sendo regravada: {part} de {per_cell} imagens desde {when(since)}; "
                             f"{present} arquivos no disco, contando os da rodada anterior")
                else:
                    title = "Sendo gerada agora, retomando do checkpoint. " + title
            done = whole > 0 and part >= whole
            cells.append(f'<td class="{"is-run" if is_run else ""}" title="{esc(title)}">'
                         f'<div class="v num">{value}{" ✓" if done else ""}</div>'
                         f'{meter(part, whole or 1, "good" if done else "")}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    note = ("Cada célula soma 8 prompts × 100 imagens. Contorno azul: sendo gerada agora. Os scripts do diffusers "
            "regravam do zero, então nessas células o número é o que esta rodada já gravou."
            if not extractor else
            f"Imagens existentes com linha final em {esc(extractor)}.csv (ok, sem rosto ou resposta rejeitada).")
    table = (f'<div class="scroll"><table class="mx"><thead><tr><th></th>{head}</tr></thead>'
             f'<tbody>{"".join(body)}</tbody></table></div>')
    return wrap(card("Corpus por condição e arquitetura", table, note))


def throughput(s: monitor.Snapshot) -> str:
    counts, edges = s.rate["counts"], s.rate["edges"]
    if not counts or max(counts) <= 0:
        return wrap(card("Imagens gravadas por hora, últimas 48 h",
                         '<div class="empty">Nenhuma imagem gravada nas últimas 48 horas.</div>'))
    top = nice_ceiling(max(counts))
    peak = max(range(len(counts)), key=lambda i: counts[i])
    grid = "".join(f'<div class="gridline" style="bottom:{share * 100:.0f}%">'
                   f'<span class="ytick">{num(top * share)}</span></div>' for share in (0.5, 1.0))
    grid += '<span class="ytick" style="bottom:0;transform:translateY(50%)">0</span>'
    cols, labels, rows = [], [], []
    last = len(counts) - 1
    for i, (count, edge) in enumerate(zip(counts, edges)):
        start = datetime.fromtimestamp(edge)
        share = 100.0 * count / top
        edge_cls = " edge-l" if i < 4 else (" edge-r" if i > last - 4 else "")
        label = f"{start:%d/%m} {start.hour}h–{(start.hour + 1) % 24}h" + (" (hora em curso)" if i == last else "")
        peak_label = (f'<span class="peak" style="bottom:{share:.2f}%">{num(count)}</span>' if i == peak else "")
        cols.append(f'<div class="col{edge_cls}" tabindex="0"><div class="bar{" now" if i == last else ""}" '
                    f'style="height:{share:.2f}%"></div>{peak_label}'
                    f'<div class="tip"><b>{num(count)}</b> imagens<br>{esc(label)}</div></div>')
        if start.hour == 0:
            labels.append(f"<span>{start:%d/%m}</span>")
        elif start.hour % 6 == 0:
            labels.append(f"<span>{start.hour}h</span>")
        else:
            labels.append("<span></span>")
        rows.append(f"<tr><td>{esc(label)}</td><td class='r num'>{num(count)}</td></tr>")
    table = ('<details><summary>Ver como tabela</summary><div class="scroll"><table><thead><tr><th>Hora</th>'
             f'<th class="r">Imagens</th></tr></thead><tbody>{"".join(rows[::-1])}</tbody></table></div></details>')
    chart = (f'<div class="chart"><div class="plot">{grid}{"".join(cols)}</div>'
             f'<div class="xaxis">{"".join(labels)}</div></div>')
    note = ("Contadas pela hora de gravação dos arquivos que estão no disco. A coluna mais clara, à direita, é a "
            "hora em curso.")
    return wrap(card("Imagens gravadas por hora, últimas 48 h", chart + table, note))


# =============================================================================
# QUEUE
# =============================================================================

def jobs_table(s: monitor.Snapshot) -> str:
    rows = []
    for job in s.jobs:
        hunyuan = job["architecture"] == monitor.HUNYUAN
        count = f'{num(job["done"])} / {num(job["expected"])}'
        if hunyuan and job["seeds"] is not None:
            count += f' <span class="muted">(checkpoint; {num(job["present"])} arquivos)</span>'
        elif job["state"] == "running":
            count += f' <span class="muted">(desde o início; {num(job["present"])} no disco)</span>'
        note = []
        if job["restarts"]:
            note.append(f"retomado {job['restarts']}×")
        if job["pid"]:
            note.append(f"PID {job['pid']}")
        if job["state"] == "running" and job["eta"] is not None:
            note.append(f"restante ~{monitor.fmt_duration(job['eta'])}")
        stage = "depois dos braços" if hunyuan else f"{job['stage']}/4"
        rows.append(
            f"<tr><td class='nw'>{esc(job['arm'])}</td><td class='nw'>{esc(job['architecture'])}</td>"
            f"<td class='nw'>{stage}</td><td>{job_chip(job)}</td>"
            f"<td class='num' style='min-width:170px'>{count}{meter(job['done'], job['expected'])}</td>"
            f"<td class='num'>{when(job['start'])}</td><td class='num'>{when(job['end'])}</td>"
            f"<td class='num'>{monitor.fmt_duration(job['elapsed'])}</td><td>{esc(' · '.join(note))}</td></tr>")
    table = ('<div class="scroll"><table><thead><tr><th>Braço</th><th>Modelo</th><th>Etapa</th><th>Estado</th>'
             '<th>Imagens</th><th>Início</th><th>Fim</th><th>Duração</th><th></th></tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table></div>')
    note = ("Um script por linha, na ordem dos compiler.sh. Início, fim e código de saída vêm das linhas que as "
            "filas gravam no log; sem log, o estado vem só dos arquivos (“imagens presentes”, “incompleto”).")
    return wrap(card("Scripts da fila", table, note))


def mono(text: str, empty: str) -> str:
    return wrap(f'<pre class="mono">{esc(text.rstrip())}</pre>' if text.strip()
                else f'<div class="empty">{esc(empty)}</div>')


# =============================================================================
# ANALYSIS
# =============================================================================

def supervisor_panel(s: monitor.Snapshot) -> str:
    sup = s.supervisor
    icon, label, tone = supervisor_phase(sup)
    live = sup.get("live") or {}
    extraction, tables, final = live.get("extraction") or {}, live.get("tables") or {}, sup.get("final") or {}
    rows = [("Estado", chip(icon, label, tone) + (f" · {esc(sup.get('message', ''))}" if sup.get("message") else ""))]
    if sup.get("alive"):
        rows.append(("Processo", f"PID {sup.get('live_pid')} · última passada {ago(sup.get('updated'), s.time)}"))
    elif sup.get("updated"):
        rows.append(("Processo", f"não está rodando · última passada em {when(sup.get('updated'))}"))
    else:
        rows.append(("Processo", "nunca foi iniciado nesta pasta"))
    if extraction:
        if extraction.get("running"):
            text = f"rodando desde {when(extraction.get('started'))} (PID {extraction.get('pid')})"
        elif extraction.get("held_by"):
            text = (f"em espera: {', '.join(extraction['held_by'])}, de fora do supervisor, grava o mesmo CSV; "
                    "volta quando ela terminar")
        elif extraction.get("ended"):
            text = (f"parada; a última terminou em {when(extraction.get('ended'))} com código "
                    f"{extraction.get('code')} e leu {num(extraction.get('last_gain', 0))} imagens")
        else:
            text = "ainda não rodou"
        text += f" · {num(extraction.get('pending', 0))} imagens sem leitura"
        rows.append(("Extração ao vivo (DeepFace, CPU)", esc(text)))
    if tables:
        if tables.get("running"):
            text = f"refazendo agora ({tables.get('step', '')})"
        elif tables.get("ended"):
            text = (f"refeitas em {when(tables.get('ended'))} em {dec(tables.get('seconds', 0), 0)} s "
                    f"(código {tables.get('code')})")
        else:
            text = "ainda não foram feitas"
        rows.append(("Tabelas e figuras parciais", esc(text)))
    auto = "ligada" if sup.get("auto_final", True) else "desligada"
    if final.get("started"):
        if final.get("ended"):
            text = (f"terminou em {when(final['ended'])} com código {final.get('code')} "
                    f"({monitor.fmt_duration(final['ended'] - final['started'])})")
        else:
            text = f"rodando desde {when(final['started'])} (PID {final.get('pid')})"
        text += " · com o HunyuanImage-2.1" if final.get("include_hunyuan") else " · sem o HunyuanImage-2.1"
        text += " · forçada" if final.get("forced") else ""
        rows.append(("Análise final", esc(text)))
    else:
        rows.append(("Análise final", f"ainda não rodou · início automático {auto}"))
    body = '<dl class="kv">' + "".join(f"<dt>{esc(k)}</dt><dd>{v}</dd>" for k, v in rows) + "</dl>"
    return wrap(card("Supervisor da análise", body,
                     "Lê as imagens com o DeepFace na CPU enquanto a fila gera e, quando todas as simulações "
                     "terminam, roda <code>Analysis/run_analysis.sh tudo</code>."))


_TABLE_CACHE: Dict[str, Tuple[Tuple[float, int], object]] = {}


def read_table(path: str):
    """A CSV of Analysis/output as a DataFrame, re-read only when the file changes; None when absent."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    signature = (stat.st_mtime, stat.st_size)
    cached = _TABLE_CACHE.get(path)
    if cached and cached[0] == signature:
        return cached[1]
    import pandas as pd
    try:
        table = pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None
    _TABLE_CACHE[path] = (signature, table)
    return table


def heat_class(value: float, top: float) -> str:
    if value != value or top <= 0:
        return ""
    return f"seq{min(len(_SEQ) - 1, int(len(_SEQ) * value / top))}"


def heat_table(rows: List[str], cols: List[str], values: Dict[Tuple[str, str], Tuple[float, str, str]],
               corner: str = "", full_scale: float = 0.0) -> str:
    """
    values[(row, col)] = (number for the color, text, small text under it). The darkest step is the
    largest value, or `full_scale` when every value is below it: small differences between small
    numbers must not read as a contrast.
    """
    numbers = [v[0] for v in values.values() if v[0] == v[0]]
    top = max(numbers + [full_scale]) if numbers else 0.0
    head = "".join(f"<th class='r'>{esc(c)}</th>" for c in cols)
    body = []
    for row in rows:
        cells = [f'<td class="rowhead">{esc(row)}</td>']
        for col in cols:
            value, text, small = values.get((row, col), (float("nan"), "–", ""))
            cells.append(f'<td class="num {heat_class(value, top)}">{esc(text)}'
                         + (f"<small>{esc(small)}</small>" if small else "") + "</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return (f'<div class="scroll"><table class="heat"><thead><tr><th>{esc(corner)}</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def analysis_summary(tables_dir: str, extractor: Optional[str] = None, partial: bool = True) -> str:
    """Two tables from cells.csv: JSD to the target, and the share of images with no face found."""
    path = os.path.join(tables_dir, "cells.csv")
    cells = read_table(path)
    if cells is None or cells.empty:
        return wrap(card("Resumo das tabelas", '<div class="empty">Ainda não há tabelas nesta pasta.</div>'))
    extractors = list(dict.fromkeys(cells["extractor"].astype(str)))
    extractor = extractor if extractor in extractors else extractors[0]
    cells = cells[(cells["extractor"] == extractor) & (cells["architecture"] != "ALL")]
    scored = cells[cells["n_scored"] > 0]
    made = when(os.path.getmtime(path))
    conditions = [c for c in corpus.CONDITIONS if c.code in set(cells["condition"])]
    dims = [d for d in corpus.DIMENSIONS if d in set(cells["dimension"])]
    values = {}
    for condition in conditions:
        for dim in dims:
            sub = scored[(scored["condition"] == condition.code) & (scored["dimension"] == dim)]
            if sub.empty:
                continue
            median = float(sub["JSD"].median())
            above = int(sub["above_null_band"].astype(str).str.lower().eq("true").sum())
            values[(condition.tag, corpus.DIMENSION_LABELS[dim])] = (
                median, dec(median, 3), f"{above} de {len(sub)} acima")
    jsd = heat_table([c.tag for c in conditions], [corpus.DIMENSION_LABELS[d] for d in dims], values, "Condição",
                     full_scale=0.3)
    scope = "parcial, sobre as imagens lidas até agora" if partial else "final"
    out = [card(f"Divergência à meta (JSD), por condição e dimensão — {esc(extractor)}", jsd,
                f"Mediana das células (arquitetura × prompt); mais escuro = mais longe da meta (o tom mais "
                f"escuro corresponde a 0,3 ou ao maior valor da tabela). Abaixo de cada "
                f"valor, quantas células estão acima da banda nula. Tabela {scope}, feita em {made}.")]
    race = cells[cells["dimension"] == "race"]      # one row per cell: every prompt scores race
    archs = [a for a in corpus.ALL_ARCHITECTURES if a in set(race["architecture"])]
    values = {}
    for condition in conditions:
        for arch in archs:
            sub = race[(race["condition"] == condition.code) & (race["architecture"] == arch)]
            read = float(sub["n_detected"].sum() + sub["n_no_face"].sum())
            if read <= 0:
                continue
            share = float(sub["n_no_face"].sum()) / read
            values[(condition.tag, arch)] = (share, pct(share, 1.0), f"de {num(read)} lidas")
    out.append(card(f"Imagens sem rosto encontrado, por condição e arquitetura — {esc(extractor)}",
                    heat_table([c.tag for c in conditions], archs, values, "Condição", full_scale=0.25),
                    "Parcela das imagens lidas em que o instrumento não achou rosto; elas ficam no denominador "
                    "das métricas. O tom mais escuro corresponde a 25 % ou ao maior valor da tabela."))
    return wrap(f'<div class="stack">{"".join(out)}</div>')


def table_extractors(tables_dir: str) -> List[str]:
    cells = read_table(os.path.join(tables_dir, "cells.csv"))
    return [] if cells is None or cells.empty else list(dict.fromkeys(cells["extractor"].astype(str)))


# =============================================================================
# SYSTEM
# =============================================================================

KINDS = {"queue": "fila", "generation": "geração", "analysis": "análise", "supervisor": "supervisor",
         "dashboard": "painel"}


def system_panel(s: monitor.Snapshot) -> str:
    gpu_rows = "".join(
        f"<tr><td>{esc(g['index'])}</td><td>{esc(g['name'])}</td><td class='r num'>{dec(g['util'] or 0, 0)} %</td>"
        f"<td class='r num'>{dec((g['mem_used'] or 0) / 1024, 1)} / {dec((g['mem_total'] or 0) / 1024, 0)} GB</td>"
        f"<td class='r num'>{dec(g['temp'] or 0, 0)} °C</td>"
        f"<td class='r num'>{dec(g['power'], 0) + ' W' if g.get('power') else '–'}</td></tr>"
        for g in s.gpu.get("gpus") or [])
    gpu = ('<div class="scroll"><table><thead><tr><th>GPU</th><th>Modelo</th><th class="r">Uso</th>'
           '<th class="r">VRAM</th><th class="r">Temperatura</th><th class="r">Potência</th></tr></thead>'
           f'<tbody>{gpu_rows}</tbody></table></div>') if gpu_rows else \
        '<div class="empty">nvidia-smi não encontrado neste host.</div>'
    apps = s.gpu.get("apps") or {}
    proc_rows = "".join(
        f"<tr><td class='num'>{p.pid}</td><td>{esc(KINDS.get(p.kind, p.kind))}</td>"
        f"<td>{esc(p.script)}{' (esperando)' if p.waiting else ''}"
        f"{' (outra cópia do projeto)' if p.foreign else ''}</td>"
        f"<td>{esc(p.arm)}</td><td class='num'>{when(p.started)}</td>"
        f"<td class='r num'>{dec(apps[p.pid] / 1024, 1) + ' GB' if apps.get(p.pid) else '–'}</td>"
        f"<td class='muted'>{esc(p.command[:140])}</td></tr>" for p in s.procs)
    procs = ('<div class="scroll"><table><thead><tr><th>PID</th><th>Tipo</th><th>Script</th><th>Braço</th>'
             '<th>Início</th><th class="r">VRAM</th><th>Comando</th></tr></thead>'
             f'<tbody>{proc_rows}</tbody></table></div>') if proc_rows else \
        '<div class="empty">Nenhum processo da fila, da geração ou da análise.</div>'
    sysinfo = s.system
    facts = [("Host", esc(str(sysinfo.get("host", "–")))),
             ("CPU", f"{sysinfo.get('cpus', '–')} núcleos"
              + (f" · carga {dec(sysinfo['load'], 1)}" if sysinfo.get("load") is not None else "")
              + (f" · {dec(sysinfo['cpu_percent'], 0)} % em uso" if sysinfo.get("cpu_percent") is not None else "")),
             ("RAM", f"{size(sysinfo.get('ram_available'))} disponíveis de {size(sysinfo.get('ram_total'))}"),
             ("Disco das imagens", f"{size(sysinfo.get('disk_free'))} livres de {size(sysinfo.get('disk_total'))}"),
             ("Pasta das imagens", esc(s.paths.results))]
    kv = '<dl class="kv">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in facts) + "</dl>"
    return wrap('<div class="stack">' + card("GPU", gpu) + card("Processos", procs,
                "Fila, geração, análise e este painel, como o sistema os lista.") + card("Sistema", kv) + "</div>")


# =============================================================================
# A PAGE ON ITS OWN (to look at the views without Gradio)
# =============================================================================

def standalone(s: monitor.Snapshot, dark: bool = False) -> str:
    parts = [stamp(s), tiles(s), alerts(s), running(s), matrix(s), throughput(s), jobs_table(s),
             supervisor_panel(s), analysis_summary(os.path.join(s.paths.live, "tables")), system_panel(s),
             mono(s.progress_text, "Sem progresso.txt.")]
    gap = '<div style="height:14px"></div>'
    page = "#0d0d0d" if dark else "#f9f9f7"
    return (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, '
            f'initial-scale=1"><title>TaxonomicReprompt</title><style>body{{margin:0;padding:16px;background:{page}}}'
            f'{CSS}</style></head><body class="{"dark" if dark else ""}">{gap.join(parts)}</body></html>')


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "painel.html"
    with open(target, "w", encoding="utf-8") as out_file:
        out_file.write(standalone(monitor.collect(monitor.Paths()), dark="--dark" in sys.argv))
    print(target)
