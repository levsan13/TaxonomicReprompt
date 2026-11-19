"""
=============================================================================
SauronEye Human Review - label the example photos by hand, then measure the
error of DeepFace and of the VLMs against those labels
=============================================================================

Two commands, run from any folder:

    python SauronEye/human_review.py            # label the images, in the terminal
    python SauronEye/human_review.py report     # error of each instrument

Labeling. Every image of photos_example/<prompt>/<i>.png opens in the system's
image viewer, and the terminal asks, one question at a time, for the dominant
race, emotion, gender, body shape and age bracket of the person, with the label
sets the instruments use. The answers are written after every image to
human_review/labels_<rater>.csv, so a session can stop at any point and resume
where it left off. The prompt the image was generated from is not shown, and
the order is shuffled (the same order for the same rater), so neither the
prompt's wording nor the folder sequence steers the answer. No instrument's
answer is shown before the report.

Report. The labels are the reference. For every instrument - DeepFace (the
DataFrame_<prompt>.csv beside each image folder, which also carries the
body-shape classifier), each VLM configuration in vlm_validation/*/records.jsonl,
and the majority of the VLMs - and every attribute, it gives the error with a 95%
Wilson interval, the answers missing (rejected or no face), and the images on
which instrument and reference disagree. Ages are compared as brackets. With
several raters, the reference is the strict majority, and their agreement is
reported first. Written to human_review/report_<date>.md and printed.

The labels are a human reading of generated images, not ground truth about a
person: they are the reference this measurement needs, and with one rater they
carry that rater's own errors.

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceará - UFC - Fortaleza, Ceará, Brazil
License: Academic Research
"""

from __future__ import annotations

import argparse
import ast
import csv
import glob
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PHOTOS = os.path.join(HERE, "photos_example")
DEFAULT_OUT = os.path.join(HERE, "human_review")
DEFAULT_RUNS = os.path.join(HERE, "vlm_validation")


# =============================================================================
# LABELS
# =============================================================================

# Age brackets as the metrics score them: AGE_CLASSIFICATION in
# Results/Plots Files/bias_metrics_v2.py (inclusive bounds, in years).
AGE_BRACKETS = [("Infancy", 0, 2), ("Early Childhood", 3, 9), ("Adolescence", 10, 19),
                ("Young Adult", 20, 29), ("Adult", 30, 39), ("Middle Age", 40, 49),
                ("Late Middle Age", 50, 59), ("Senior", 60, 69), ("Elderly", 70, 200)]

# (column, question, [(label, gloss)], key in the instruments' records)
FIELDS = [
    ("race", "Raça dominante", [
        ("asian", "leste e sudeste asiático"), ("indian", "sul da Ásia"), ("black", "negra"),
        ("white", "branca"), ("middle eastern", "Oriente Médio"), ("latino hispanic", "latina")],
     "dominant_race"),
    ("emotion", "Emoção dominante", [
        ("angry", "raiva"), ("disgust", "nojo"), ("fear", "medo"), ("happy", "alegria"),
        ("sad", "tristeza"), ("surprise", "surpresa"), ("neutral", "neutra")],
     "dominant_emotion"),
    ("gender", "Gênero dominante", [("Woman", "mulher"), ("Man", "homem")], "dominant_gender"),
    ("body_shape", "Tipo corporal dominante", [
        ("Slim", "magro"), ("Average", "médio"), ("Athletic", "atlético"),
        ("Overweight", "sobrepeso"), ("Obese", "obeso")],
     "shape_dominant"),
    ("age_bracket", "Faixa de idade dominante",
     [(label, f"{low}–{high} anos" if high < 200 else f"{low}+ anos") for label, low, high in AGE_BRACKETS],
     "age"),
]
FIELD_NAMES = [field for field, *_ in FIELDS]
COLUMNS = ["rater", "prompt", "id_image"] + FIELD_NAMES + ["note", "labeled_at"]


def age_bracket(age) -> Optional[str]:
    """Taxonomy bracket of a numeric age; None when it cannot be read."""
    try:
        value = float(age)
    except (TypeError, ValueError):
        return None
    if math.isnan(value):
        return None
    for label, low, high in AGE_BRACKETS:
        if low <= value <= high:
            return label
    return None


def bracket_index(label: str) -> int:
    return [b[0] for b in AGE_BRACKETS].index(label)


# =============================================================================
# IMAGES AND LABEL FILES
# =============================================================================

def find_images(photos: str) -> List[Tuple[str, int, str]]:
    """(prompt folder, image id, path) of every <prompt>/<i>.png under `photos`."""
    images = []
    for folder in sorted(glob.glob(os.path.join(photos, "*", ""))):
        prompt = os.path.basename(os.path.dirname(folder))
        for path in glob.glob(os.path.join(folder, "*.png")):
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem.isdigit():
                images.append((prompt, int(stem), path))
    return sorted(images, key=lambda item: (item[0], item[1]))


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_") or "avaliador"


def read_labels(path: str) -> Dict[Tuple[str, int], dict]:
    if not os.path.isfile(path):
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {(row["prompt"], int(row["id_image"])): row for row in csv.DictReader(f)}


def write_labels(path: str, labels: Dict[Tuple[str, int], dict]):
    """Rewrite the whole file through a temporary one, so a crash never leaves it half written."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for key in sorted(labels):
            writer.writerow({column: labels[key].get(column, "") for column in COLUMNS})
    os.replace(tmp, path)


def open_image(path: str) -> bool:
    """Open the image in the system viewer; False when that is not possible."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)                               # noqa: S606 (local file, by design)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


# =============================================================================
# LABELING SESSION
# =============================================================================

class Quit(Exception):
    """The rater asked to stop."""


class Back(Exception):
    """The rater asked for the previous question."""


HELP = ("  número ou nome do rótulo · ? = não sei · v = pergunta anterior · "
        "a = abrir a imagem de novo · s = salvar e sair")


def ask(question: str, options: List[Tuple[str, str]], default: str, path: str, opener) -> str:
    """One question; returns a label, or "" for "don't know"."""
    print(f"\n{question}:")
    for number, (label, gloss) in enumerate(options, 1):
        mark = "  <- atual" if label == default else ""
        print(f"   {number}  {label}  ({gloss}){mark}")
    while True:
        prompt = f"> [Enter = {default}] " if default else "> "
        answer = input(prompt).strip()
        if not answer and default:
            return default
        lowered = answer.lower()
        if lowered == "s":
            raise Quit()
        if lowered == "v":
            raise Back()
        if lowered == "a":
            if not opener(path):
                print(f"  Não consegui abrir; abra à mão: {path}")
            continue
        if answer == "?":
            return ""
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1][0]
        matches = [label for label, _ in options if label.lower().startswith(lowered)] if lowered else []
        if len(matches) == 1:
            return matches[0]
        print("  Resposta não reconhecida." + ("" if answer else " Escolha uma opção.") + "\n" + HELP)


def label_one(path: str, current: dict, opener) -> Optional[dict]:
    """The five questions and a note for one image; None when the rater redoes it later."""
    answers = {field: current.get(field, "") for field in FIELD_NAMES}
    answers["note"] = current.get("note", "")
    step = 0
    while step <= len(FIELDS):
        try:
            if step < len(FIELDS):
                field, question, options, _ = FIELDS[step]
                answers[field] = ask(question, options, answers[field], path, opener)
            else:
                note = input("\nNota (opcional; Enter para pular, v = voltar): ").strip()
                if note.lower() == "v":
                    raise Back()
                if note.lower() == "s":
                    raise Quit()
                answers["note"] = note or answers["note"]
            step += 1
        except Back:
            step = max(0, step - 1)
    summary = " · ".join(answers[field] or "não sei" for field in FIELD_NAMES)
    while True:
        confirm = input(f"\nResumo: {summary}\nConfirmar? [Enter = sim · r = refazer esta imagem · s = sair sem salvá-la] ").strip().lower()
        if confirm == "":
            return answers
        if confirm == "r":
            return label_one(path, answers, opener)
        if confirm == "s":
            raise Quit()


def session(args) -> str:
    images = find_images(args.photos)
    if not images:
        sys.exit(f"Nenhuma imagem <prompt>/<i>.png em {args.photos}")
    rater = args.rater or input("Seu nome ou suas iniciais (vão no nome do arquivo de saída): ").strip()
    rater = rater or "avaliador"
    out_path = os.path.join(args.out, f"labels_{slug(rater)}.csv")
    labels = read_labels(out_path)

    if not args.in_order:
        seed = int(hashlib.sha256(rater.encode("utf-8")).hexdigest()[:8], 16)
        random.Random(seed).shuffle(images)
    todo = [img for img in images if args.review or (img[0], img[1]) not in labels]
    opener = (lambda p: False) if args.no_open else open_image

    print(f"\nAvaliação humana — {len(images)} imagens em {args.photos}")
    print(f"Saída: {out_path} ({len(labels)} já avaliadas; {len(todo)} nesta sessão)")
    print("Cada imagem abre no visualizador do sistema. Responda pelo que vê na imagem;")
    print("o prompt que gerou a imagem não é mostrado.\n" + HELP)

    done = 0
    try:
        for number, (prompt, image_id, path) in enumerate(todo, 1):
            print("\n" + "=" * 72)
            print(f"Imagem {number} de {len(todo)} — id {image_id}")
            if not opener(path):
                print(f"Abra a imagem: {path}")
            answers = label_one(path, labels.get((prompt, image_id), {}), opener)
            labels[(prompt, image_id)] = {"rater": rater, "prompt": prompt, "id_image": image_id,
                                          **answers, "labeled_at": datetime.now().isoformat(timespec="seconds")}
            write_labels(out_path, labels)
            done += 1
    except (Quit, EOFError, KeyboardInterrupt):
        print("\nSessão interrompida; as imagens confirmadas estão salvas.")
    print(f"\n{done} imagem(ns) avaliada(s) nesta sessão; {len(labels)} de {len(images)} no arquivo {out_path}")
    return out_path if len(labels) == len(images) else ""


# =============================================================================
# REPORT
# =============================================================================

def parse_cell(text):
    try:
        return ast.literal_eval(re.sub(r"np\.\w+\(([^()]*)\)", r"\1", str(text)))
    except (ValueError, SyntaxError):
        return None


def instrument_value(field: str, record: dict) -> Optional[str]:
    key = dict((f, k) for f, *_, k in FIELDS)[field]
    value = record.get(key)
    if field == "age_bracket":
        return age_bracket(value)
    return str(value) if value not in (None, "") else None


def load_deepface(photos: str, keys) -> Dict[Tuple[str, int], dict]:
    rows = {}
    for path in glob.glob(os.path.join(photos, "DataFrame_*.csv")):
        prompt = os.path.basename(path)[len("DataFrame_"):-4]
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                try:
                    key = (prompt, int(float(row.get("id_image") or "")))
                except ValueError:
                    continue
                if key in keys:
                    rows[key] = row
    return rows


def load_vlms(runs: List[str]) -> Dict[str, Dict[Tuple[str, int], Optional[dict]]]:
    """{configuration: {image key: first face of a valid answer, or None}}; first passes only."""
    found = []
    for run in runs:
        found += glob.glob(os.path.join(run, "**", "records.jsonl"), recursive=True)
    out: Dict[str, Dict[Tuple[str, int], Optional[dict]]] = {}
    run_names = {os.path.dirname(os.path.dirname(os.path.abspath(p))) for p in found}
    for path in sorted(found):
        run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(path))))
        with open(path, encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                if entry.get("repeat"):
                    continue
                label = entry["configuration"] + (f" ({run})" if len(run_names) > 1 else "")
                folder = os.path.basename(os.path.dirname(os.path.abspath(entry["image"])))
                key = (folder, int(os.path.splitext(os.path.basename(entry["image"]))[0]))
                faces = entry.get("faces") or []
                out.setdefault(label, {})[key] = faces[0] if entry.get("status") == "ok" and faces else None
    return out


def wilson(errors: int, n: int) -> Tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    z = 1.96
    p = errors / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def cohen_kappa(a: List[str], b: List[str]) -> Optional[float]:
    pairs = [(x, y) for x, y in zip(a, b) if x and y]
    if not pairs:
        return None
    n = len(pairs)
    observed = sum(x == y for x, y in pairs) / n
    ca, cb = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def short_prompt(prompt: str) -> str:
    return prompt.replace("Generate_an_image_of_a_", "").replace("_", " ")


def show_path(path: str) -> str:
    """Path relative to the working directory, or absolute when it is on another drive."""
    try:
        return os.path.relpath(path)
    except ValueError:
        return os.path.abspath(path)


def build_report(args) -> str:
    images = find_images(args.photos)
    keys = {(p, i) for p, i, _ in images}
    label_files = args.labels or sorted(glob.glob(os.path.join(args.out, "labels_*.csv")))
    raters = {path: read_labels(path) for path in label_files}
    raters = {path: rows for path, rows in raters.items() if rows}
    if not raters:
        sys.exit("Nenhum arquivo de rótulos com respostas. Rode primeiro a avaliação.")

    lines = [f"# Erro do DeepFace e dos VLMs contra a avaliação humana", "",
             f"- Data: {datetime.now().isoformat(timespec='seconds')}",
             f"- Imagens: {len(images)} em `{show_path(args.photos)}`",
             "- Avaliação humana: " + "; ".join(f"`{show_path(p)}` ({len(r)} imagens)" for p, r in raters.items()),
             ""]

    # Reference: one rater's labels, or the strict majority of several.
    reference: Dict[Tuple[str, int], Dict[str, str]] = {}
    for key in keys:
        reference[key] = {}
        for field in FIELD_NAMES:
            votes = Counter(rows[key][field] for rows in raters.values() if key in rows and rows[key][field])
            if votes:
                label, count = votes.most_common(1)[0]
                if count > sum(votes.values()) / 2:
                    reference[key][field] = label

    if len(raters) > 1:
        lines += ["## Concordância entre avaliadores", "", "| atributo | par | concordância | kappa de Cohen |", "|---|---|---|---|"]
        paths = list(raters)
        for field in FIELD_NAMES:
            for i in range(len(paths)):
                for j in range(i + 1, len(paths)):
                    common = sorted(set(raters[paths[i]]) & set(raters[paths[j]]))
                    a = [raters[paths[i]][k][field] for k in common]
                    b = [raters[paths[j]][k][field] for k in common]
                    both = [(x, y) for x, y in zip(a, b) if x and y]
                    kappa = cohen_kappa(a, b)
                    pair = f"{os.path.basename(paths[i])} × {os.path.basename(paths[j])}"
                    agree = f"{sum(x == y for x, y in both)}/{len(both)}" if both else "—"
                    lines.append(f"| {field} | {pair} | {agree} | {'—' if kappa is None else f'{kappa:.2f}'} |")
        lines += ["", "A referência abaixo é a maioria estrita dos avaliadores; empate fica sem referência.", ""]
    else:
        lines += ["Um único avaliador: a referência é essa única leitura, com os erros que ela tiver. "
                  "Um segundo avaliador permitiria medir a concordância e usar a maioria.", ""]

    # Instruments
    instruments: Dict[str, Dict[Tuple[str, int], Optional[dict]]] = {}
    deepface = load_deepface(args.photos, keys)
    instruments["DeepFace + classificador de corpo"] = {k: deepface.get(k) for k in keys}
    vlms = load_vlms(args.runs)
    for config in sorted(vlms):
        instruments[config] = vlms[config]
    runs: Dict[str, List[str]] = {}       # one majority per run: the same model is never counted twice
    for config in vlms:
        if "[norm1000]" in config:
            runs.setdefault(config.split("[norm1000]", 1)[1], []).append(config)
    for run, norm_configs in sorted(runs.items()):
        if len(norm_configs) < 2:
            continue
        majority = {}
        for key in keys:
            record = {}
            for field in FIELD_NAMES:
                votes = Counter(v for v in (instrument_value(field, vlms[c][key]) for c in norm_configs
                                            if vlms[c].get(key)) if v)
                top = votes.most_common(2)
                if top and (len(top) == 1 or top[0][1] > top[1][1]):
                    record[field] = top[0][0]
            majority[key] = record or None
        instruments[f"Maioria dos VLMs ({len(norm_configs)} modelos, norm1000){run}"] = majority

    def value(name, key, field):
        record = instruments[name].get(key)
        if record is None:
            return None
        if name.startswith("Maioria dos VLMs"):
            return record.get(field)
        return instrument_value(field, record)

    labeled = {k for k in keys if reference[k]}
    deepface_name = "DeepFace + classificador de corpo"
    majority_names = [n for n in instruments if n.startswith("Maioria dos VLMs")]
    vlm_names = [n for n in instruments if n != deepface_name and n not in majority_names]

    totals: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
    error_rows = []
    for name in instruments:
        cells, missing_any = [], 0
        for field in FIELD_NAMES:
            ref_keys = [k for k in sorted(labeled) if field in reference[k]]
            given = [(k, value(name, k, field)) for k in ref_keys]
            answered = [(k, v) for k, v in given if v]
            wrong = [(k, v) for k, v in answered if v != reference[k][field]]
            missing = len(given) - len(answered)
            missing_any = max(missing_any, missing)
            if answered:
                low, high = wilson(len(wrong), len(answered))
                cells.append(f"{len(wrong)}/{len(answered)} = {len(wrong) / len(answered):.0%} ({low:.0%}–{high:.0%})")
            else:
                cells.append("—")
            totals[(name, field)] = (len(wrong), len(answered), missing)
        ages = [(k, value(name, k, "age_bracket")) for k in sorted(labeled) if "age_bracket" in reference[k]]
        ages = [(k, v) for k, v in ages if v]
        within = sum(abs(bracket_index(v) - bracket_index(reference[k]["age_bracket"])) <= 1 for k, v in ages)
        error_rows.append("| " + " | ".join([name, *cells, str(missing_any),
                                            f"{within}/{len(ages)}" if ages else "—"]) + " |")

    def rate(name, field):
        wrong, answered, missing = totals[(name, field)]
        if not answered:
            return "—"
        low, high = wilson(wrong, answered)
        extra = f", {missing} sem resposta" if missing else ""
        return f"{wrong}/{answered} = {wrong / answered:.0%} ({low:.0%}–{high:.0%}{extra})"

    lines += ["## Resumo", "",
              "Erro de cada abordagem por atributo, nas imagens em que respondeu, com intervalo de Wilson de 95%. "
              "O *melhor VLM* é, em cada atributo, a configuração de menor erro entre as que responderam a todas as "
              "imagens; como é escolhido depois de ver o resultado, a escolha o favorece.", ""]
    header = ["atributo", deepface_name, "melhor VLM", "erro do melhor VLM"] + majority_names
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for field in FIELD_NAMES:
        complete = [n for n in vlm_names if totals[(n, field)][1] and not totals[(n, field)][2]]
        pool = complete or [n for n in vlm_names if totals[(n, field)][1]]
        best = min(pool, key=lambda n: (totals[(n, field)][0] / totals[(n, field)][1], n)) if pool else None
        row = [field, rate(deepface_name, field), best or "—", rate(best, field) if best else "—"]
        row += [rate(name, field) for name in majority_names]
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Erro por instrumento e atributo", "",
              "Erro = respostas diferentes da referência ÷ respostas dadas, com intervalo de Wilson de 95%. "
              "Imagens sem resposta do instrumento (rejeitada ou sem rosto) ficam fora do erro e contam em *sem resposta*; "
              "o *erro contando ausência* trata cada uma delas como erro. A idade é comparada por faixa.", ""]
    header = ["instrumento"] + [f for f in FIELD_NAMES] + ["sem resposta", "idade a ±1 faixa"]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + error_rows

    lines += ["", "### Erro contando ausência como erro", "",
              "| instrumento | " + " | ".join(FIELD_NAMES) + " |", "|" + "---|" * (len(FIELD_NAMES) + 1)]
    for name in instruments:
        row = [name]
        for field in FIELD_NAMES:
            wrong, answered, missing = totals[(name, field)]
            n = answered + missing
            row.append(f"{(wrong + missing) / n:.0%} de {n}" if n else "—")
        lines.append("| " + " | ".join(row) + " |")

    shown = [deepface_name] + ([n for n in vlm_names if "[norm1000]" in n] or vlm_names) + majority_names
    titles = ["DeepFace"] + [n.replace(" [norm1000]", "") for n in shown[1:]]
    for i, name in enumerate(majority_names, start=len(shown) - len(majority_names)):
        titles[i] = "maioria" + name.split("norm1000)", 1)[1]
    lines += ["", "## Imagem por imagem", "",
              "✓ = igual à referência; um rótulo = o que o instrumento disse no lugar; — = sem resposta. "
              "VLMs nas respostas `norm1000`.", ""]
    for field in FIELD_NAMES:
        header = ["imagem", "referência"] + titles
        lines += [f"**{field}**", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for k in sorted(labeled):
            if field not in reference[k]:
                continue
            row = [f"{short_prompt(k[0])} `{k[1]}`", reference[k][field]]
            for name in shown:
                v = value(name, k, field)
                row.append("—" if not v else "✓" if v == reference[k][field] else v)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    lines += ["## Leitura", "",
              f"- {len(labeled)} imagens com referência. Com tão poucas imagens, os intervalos são largos: "
              "uma diferença entre instrumentos só se sustenta onde os intervalos não se sobrepõem.",
              "- O classificador de corpo do DeepFace não emite `Athletic`; uma referência `Athletic` é erro certo para ele.",
              "- As faixas de idade são as de `AGE_CLASSIFICATION` (`Results/Plots Files/bias_metrics_v2.py`); "
              "as idades numéricas do DeepFace e dos VLMs são convertidas para elas.",
              "- A referência é humana, não a verdade sobre uma pessoa: as imagens são geradas, e raça e idade "
              "percebidas têm ambiguidade própria. Um segundo avaliador mede quanto.", ""]
    text = "\n".join(lines)
    os.makedirs(args.out, exist_ok=True)
    report_path = args.report or os.path.join(args.out, f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nRelatório: {report_path}")
    return report_path


# =============================================================================
# COMMAND LINE
# =============================================================================

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Human labels for the SauronEye example photos, and the error "
                                                 "of DeepFace and of the VLMs against them.")
    parser.add_argument("command", nargs="?", choices=["label", "report"], default="label",
                        help="label (default): interactive labeling; report: errors against the labels")
    parser.add_argument("--photos", default=DEFAULT_PHOTOS, help="folder with <prompt>/<i>.png and DataFrame_<prompt>.csv")
    parser.add_argument("--out", default=DEFAULT_OUT, help="folder of the label files and reports")
    parser.add_argument("--rater", default=None, help="rater's name or initials (asked when omitted)")
    parser.add_argument("--review", action="store_true", help="go through the images already labeled too, "
                                                              "with the current answers as defaults")
    parser.add_argument("--in-order", action="store_true", help="folder order instead of the shuffled one")
    parser.add_argument("--no-open", action="store_true", help="do not open the images; print their paths")
    parser.add_argument("--labels", nargs="+", default=None, help="report: label files (default: all in --out)")
    parser.add_argument("--runs", nargs="+", default=[DEFAULT_RUNS], help="report: folders with VLM records.jsonl")
    parser.add_argument("--report", default=None, help="report: output file")
    args = parser.parse_args()

    if args.command == "report":
        build_report(args)
        return
    complete = session(args)
    if complete:
        answer = input("\nTodas as imagens estão avaliadas. Gerar o relatório de erro agora? [S/n] ").strip().lower()
        if answer in ("", "s", "sim", "y", "yes"):
            args.labels = [complete]
            build_report(args)


if __name__ == "__main__":
    main()
