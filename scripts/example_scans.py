"""Pictures of example scans for the report: labelled scans for the data card, and where the router gains and loses
against averaging (docs/PLAN.md §2 data card, §11 "example scans" and "qualitative scans (successes and failures)").

    python scripts/example_scans.py                     # both figures; needs router_train's scans and router_dev's outputs
    python scripts/example_scans.py --only labels       # the data card's figure alone: scans and labels, no GPU

Only router-side scans are used, never final_eval. Every scan is drawn from above, driving direction up; where points
lie above one another the highest is shown; unlabelled points are left out. No scan is picked by eye:

1. example_labels.png    the middle scan of each router-side sequence (06, 09, 10), 80 m x 80 m around the sensor,
                         coloured by class.
2. example_routing.png   three scans of router_dev, one per row. For every scan the router of Gate 2 (one seed) and the
                         best baseline of Gate 2 (mean of probabilities, T = 1) are compared by the share of labelled
                         points each gets right. The rows are the scan with the router's largest gain, the median scan
                         and the scan with its largest loss. Each row shows the 40 m x 40 m square that holds the most
                         points which exactly one of the two gets right, four times: the labels; which expert is right;
                         the router's weight on SpUNet; the router against averaging.

The pass over router_dev must reproduce the stored mIoU of both methods, or nothing is drawn. Both figures come with
their LaTeX (example_labels.tex, example_routing.tex) and the numbers behind them (examples.json), all under
results/examples/ and, unless --no-upload is given or only some scans were read, in the checkpoint repo under examples/.
With --print-png the pictures are also printed as text (base64), so that a saved notebook carries them; `--unpack
NOTEBOOK` writes them back as files.

The class colours are those of semantic-kitti-api (config/semantic-kitti.yaml, MIT), the ones the dataset is usually
shown in. Blue is SpUNet and orange is CENet, as in the report's figure of the router's weights.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from protocol import compact, dumps, splits  # noqa: E402
from router import data, methods, runs, training  # noqa: E402
from scripts import ablations, fit_calibration, hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

DEV_ROLE = "router_dev"
LABEL_ROLES = ("router_dev", "router_train")
AVERAGE = "mean_prob-T1"                 # the best baseline fixed at Gate 2 (PLAN §6)
FOLDER = "examples"                      # in the checkpoint repo and under results/

LABEL_SIDE, ROUTING_SIDE = 80.0, 40.0    # metres shown
LABEL_PIXELS, ROUTING_PIXELS = 640, 480  # pixels per picture
DOT = 3                                  # pixels per point, both ways
GAP = 12                                 # pixels between pictures
CELL, REACH = 5.0, 80.0                  # the search for the square of a scan: steps of 5 m, within 80 m of the sensor
BAR = 10.0                               # metres, the scale bar

# RGB per train id 0..18, semantic-kitti-api's color_map (there in BGR)
CLASS_COLOURS = ((100, 150, 245), (100, 230, 245), (30, 60, 150), (80, 30, 180), (0, 0, 255), (255, 30, 30),
                 (255, 40, 200), (150, 30, 90), (255, 0, 255), (255, 150, 255), (75, 0, 75), (175, 0, 75), (255, 200, 0),
                 (255, 120, 50), (0, 175, 0), (135, 60, 0), (150, 240, 80), (255, 240, 150), (255, 0, 0))
WHITE, INK, FRAME = (255, 255, 255), (25, 25, 25), (200, 200, 200)
BLUE, ORANGE, GREEN, MAGENTA = (37, 125, 224), (244, 114, 48), (0, 138, 23), (226, 77, 139)
BOTH, NEITHER = (214, 214, 214), (70, 70, 70)
BOTH_RIGHT, FIRST_ONLY, SECOND_ONLY, NEITHER_RIGHT = range(4)
OUTCOMES = ("both right", "only the first right", "only the second right", "neither right")
EXPERT_COLOURS = (BOTH, BLUE, ORANGE, NEITHER)      # first = SpUNet, second = CENet
METHOD_COLOURS = (BOTH, GREEN, MAGENTA, NEITHER)    # first = router, second = averaging
WEIGHT_SPREAD, WEIGHT_STEPS = 0.25, 10              # full colour at 0.25 from an even split, as in the report


# ---------------------------------------------------------------------------- choosing

def outcome(first_right: np.ndarray, second_right: np.ndarray) -> np.ndarray:
    """Per point: BOTH_RIGHT, FIRST_ONLY, SECOND_ONLY or NEITHER_RIGHT."""
    return np.select([first_right & second_right, first_right, second_right],
                     [BOTH_RIGHT, FIRST_ONLY, SECOND_ONLY], NEITHER_RIGHT)


def choose(differences: np.ndarray) -> dict[str, int]:
    """The scans to show, from router - averaging per scan: {"gain": index, "median": index, "loss": index}.

    Equal differences keep the order of the scans; with an even number of scans the lower of the two middle ones
    is the median.
    """
    if len(differences) < 3:
        raise ValueError(f"need at least 3 scans to choose from, got {len(differences)}")
    order = np.argsort(np.asarray(differences, dtype=np.float64), kind="stable")
    return {"gain": int(order[-1]), "median": int(order[(len(order) - 1) // 2]), "loss": int(order[0])}


@dataclass(frozen=True)
class Window:
    x: float        # centre, metres ahead of the sensor
    y: float        # centre, metres to its left
    side: float     # metres

    def holds(self, xyz: np.ndarray) -> np.ndarray:
        half = self.side / 2
        return ((xyz[:, 0] > self.x - half) & (xyz[:, 0] <= self.x + half)
                & (xyz[:, 1] > self.y - half) & (xyz[:, 1] <= self.y + half))


def busiest_window(xyz: np.ndarray, side: float) -> Window:
    """The square with the most of the given points, in steps of CELL; among equals the one nearest the sensor."""
    edges = np.arange(-REACH, REACH + CELL / 2, CELL)
    count, _, _ = np.histogram2d(xyz[:, 0], xyz[:, 1], bins=(edges, edges))
    cells = int(round(side / CELL))
    total = np.pad(count.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    inside = total[cells:, cells:] - total[:-cells, cells:] - total[cells:, :-cells] + total[:-cells, :-cells]
    centre = edges[:len(inside)] + side / 2
    distance = np.hypot(centre[:, None], centre[None, :])
    best = np.flatnonzero(inside.ravel() == inside.max())
    row, column = np.unravel_index(best[distance.ravel()[best].argmin()], inside.shape)
    return Window(float(centre[row]), float(centre[column]), side)


# ---------------------------------------------------------------------------- drawing

def seen_from_above(xyz: np.ndarray, window: Window, pixels: int, dot: int = DOT) -> np.ndarray:
    """(pixels, pixels) the index of the point drawn at every pixel, -1 where there is none.

    Up is ahead (+x), left is left (+y). A point covers dot x dot pixels; the highest point of a pixel is drawn.
    All pictures of a scan are coloured through this one map, so they show the same points at the same places.
    """
    scale = pixels / window.side
    chosen = np.flatnonzero(window.holds(xyz))
    chosen = chosen[np.argsort(xyz[chosen, 2], kind="stable")]             # the highest is written last and stays
    row = np.floor((window.x + window.side / 2 - xyz[chosen, 0].astype(np.float64)) * scale).astype(np.int64)
    column = np.floor((window.y + window.side / 2 - xyz[chosen, 1].astype(np.float64)) * scale).astype(np.int64)
    step = np.arange(dot) - dot // 2
    rows, columns = row[:, None] + np.repeat(step, dot), column[:, None] + np.tile(step, dot)
    fits = (rows >= 0) & (rows < pixels) & (columns >= 0) & (columns < pixels)
    image = np.full((pixels, pixels), -1, dtype=np.int64)
    image[rows[fits], columns[fits]] = np.broadcast_to(chosen[:, None], rows.shape)[fits]
    return image


def weight_colour(weight: np.ndarray) -> np.ndarray:
    """(N, 3) blue for weight on SpUNet above 1/2, orange below, grey at 1/2, in WEIGHT_STEPS steps each way."""
    step = np.rint(np.clip((np.asarray(weight, dtype=np.float64) - 0.5) / WEIGHT_SPREAD, -1, 1) * WEIGHT_STEPS)
    share = np.abs(step)[:, None] / WEIGHT_STEPS
    pole = np.where(step[:, None] >= 0, np.array(BLUE), np.array(ORANGE))
    return np.rint((1 - share) * np.array(BOTH) + share * pole).astype(np.uint8)


def picture(index: np.ndarray, colours: np.ndarray, window: Window) -> np.ndarray:
    """One picture: every point in its colour ((N, 3) RGB), a scale bar, a cross at the sensor, a thin frame."""
    image = np.full((*index.shape, 3), WHITE, dtype=np.uint8)
    drawn = index >= 0
    image[drawn] = np.asarray(colours, dtype=np.uint8)[index[drawn]]
    pixels = len(index)
    scale = pixels / window.side

    def box(top: float, left: float, height: float, width: float, colour) -> None:
        rows, columns = (np.clip([round(a), round(a + b)], 0, pixels) for a, b in ((top, height), (left, width)))
        image[rows[0]:rows[1], columns[0]:columns[1]] = colour

    row, column = (window.x + window.side / 2) * scale, (window.y + window.side / 2) * scale
    if 0 <= row < pixels and 0 <= column < pixels:
        for grow, colour in ((3, WHITE), (0, INK)):
            box(row - 2 - grow, column - 11 - grow, 4 + 2 * grow, 22 + 2 * grow, colour)
            box(row - 11 - grow, column - 2 - grow, 22 + 2 * grow, 4 + 2 * grow, colour)
    box(pixels - 26, 10, 16, BAR * scale + 12, WHITE)
    box(pixels - 21, 16, 6, BAR * scale, INK)
    image[[0, 1, -2, -1]] = FRAME
    image[:, [0, 1, -2, -1]] = FRAME
    return image


def sheet(rows: list[list[np.ndarray]]) -> np.ndarray:
    """The pictures side by side, row under row, with white gaps."""
    lines = []
    for pictures in rows:
        gap = np.full((len(pictures[0]), GAP, 3), WHITE, dtype=np.uint8)
        parts = [part for image in pictures for part in (image, gap)][:-1]
        lines.append(np.concatenate(parts, axis=1))
    gap = np.full((GAP, lines[0].shape[1], 3), WHITE, dtype=np.uint8)
    return np.concatenate([part for line in lines for part in (line, gap)][:-1], axis=0)


def save_png(path: Path, image: np.ndarray) -> None:
    """Without loss; the pictures hold few colours, so the file stores a colour table."""
    packed = (image.astype(np.uint32) * np.array([65536, 256, 1], dtype=np.uint32)).sum(axis=2)
    table, index = np.unique(packed, return_inverse=True)
    if len(table) > 256:
        Image.fromarray(image).save(path, optimize=True)
        return
    out = Image.fromarray(index.reshape(packed.shape).astype(np.uint8), mode="P")
    out.putpalette([int(value) for colour in table for value in (colour >> 16, (colour >> 8) & 255, colour & 255)])
    out.save(path, optimize=True)


def printed(name: str, content: bytes) -> str:
    """A file as text between two marker lines, for a notebook's output."""
    text = base64.b64encode(content).decode("ascii")
    lines = [text[i:i + 2000] for i in range(0, len(text), 2000)]
    return "\n".join([f"-----BEGIN {name}-----", *lines, f"-----END {name}-----"])


def unpack(notebook: Path, folder: Path) -> list[Path]:
    """The files that `printed` put into the output of a saved notebook (.ipynb); the last copy of a name counts."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    pieces = [text for cell in cells for output in cell.get("outputs", [])
              for text in (output.get("text", ""), *output.get("data", {}).values())]
    text = "\n".join("".join(piece) if isinstance(piece, list) else str(piece) for piece in pieces)
    written = {}
    for name, body in re.findall(r"-----BEGIN (example_\w+\.png)-----(.*?)-----END \1-----", text, flags=re.S):
        written[name] = folder / name
        written[name].write_bytes(base64.b64decode("".join(body.split()), validate=True))
    return list(written.values())


# ---------------------------------------------------------------------------- LaTeX

def class_names() -> list[str]:
    return metrics.load_config()["class_names"]


def tex(text: str) -> str:
    return text.replace("_", r"\_")


def key(colour, text: str) -> str:
    """A small square of the colour and its meaning, kept on one line."""
    return r"\mbox{\textcolor[HTML]{%02X%02X%02X}{\rule{1.2ex}{1.2ex}}~%s}" % (*colour, text)


def class_key(classes: list[int]) -> str:
    names = class_names()
    return " ".join(key(CLASS_COLOURS[c], names[c]) + r"\hspace{0.6em}" for c in classes)


def columns_of_text(cells: list[str]) -> str:
    share = 1 / len(cells)
    return "%\n".join(r"\parbox[t]{%.4f\linewidth}{\centering %s}" % (share, cell) for cell in cells)


def labels_tex(shown: list[dict], classes: list[int]) -> str:
    heads = [f"{tex(s['frame'])} ({tex(s['role'])})" for s in shown]
    return "\n".join([
        r"\begin{figure}[t]", r"\centering\scriptsize", columns_of_text(heads) + r"\\[2pt]",
        r"\includegraphics[width=\linewidth]{example_labels.png}\\[2pt]", class_key(classes),
        r"\caption{Example scans with their labels: the middle scan of each router-side sequence, seen from above, "
        f"{LABEL_SIDE:g}" r"\,m $\times$ " f"{LABEL_SIDE:g}" r"\,m around the sensor (cross), driving direction up. Where "
        "points lie above one another the highest is shown; unlabeled points are left out. Colours as in the dataset's own "
        f"tools; bar: {BAR:g}" r"\,m.}\label{fig:examples}",
        r"\end{figure}"]) + "\n"


def signed(value: float) -> str:
    return f"${value:+.2f}$"


def routing_tex(record: dict, classes: list[int]) -> str:
    rows = {row["why"]: row for row in record["shown"]}

    def said(why: str) -> str:
        return f"{rows[why]['frame']}, {signed(100 * rows[why]['difference'])} points"

    heads = ["(a) labels", "(b) which expert is right", "(c) router's weight", "(d) router against average"]
    feet = ["classes below",
            key(BLUE, "only SpUNet") + " " + key(ORANGE, "only CENet"),
            key(BLUE, "SpUNet") + " " + key(BOTH, "even") + " " + key(ORANGE, "CENet"),
            key(GREEN, "only router") + " " + key(MAGENTA, "only average")]
    return "\n".join([
        r"\begin{figure}[t]", r"\centering\scriptsize", columns_of_text(heads) + r"\\[2pt]",
        r"\includegraphics[width=\linewidth]{example_routing.png}\\[2pt]", columns_of_text(feet) + r"\\[3pt]",
        "(b), (d): " + key(BOTH, "both right") + " " + key(NEITHER, "neither right") + r"\\[2pt]",
        "(a): " + class_key(classes),
        r"\caption{Where the router gains and loses against averaging ($T=1$) on router\_dev, seen from above, driving "
        f"direction up. The scans are chosen by rule from all {record['scans']:,}, by the share of labelled points each "
        f"method gets right: the router's largest gain (top: {said('gain')}), the median scan (middle: {said('median')}) "
        f"and its largest loss (bottom: {said('loss')}); router of seed {record['seed']}. Each row is the "
        f"{ROUTING_SIDE:g}" r"\,m $\times$ " f"{ROUTING_SIDE:g}" r"\,m square with the most points that only one of the two "
        r"gets right. The colour in (c) is full at 0.25 from an even split. Where points lie above one another the highest "
        f"is shown; cross: the sensor, if inside; bar: {BAR:g}" r"\,m.}\label{fig:qualitative}",
        r"\end{figure}"]) + "\n"


# ---------------------------------------------------------------------------- the two figures

def read_labelled(data_root: Path, sequence: int, frame: int) -> tuple[np.ndarray, np.ndarray]:
    """(xyz, train ids) of a scan's labelled points, from the scan and label files alone."""
    scan = dumps.scan_path(data_root, sequence, frame)
    label = Path(str(scan).replace("velodyne", "labels")).with_suffix(".label")
    xyz = np.fromfile(scan, dtype="<f4").reshape(-1, 4)[:, :3]
    target = metrics.train_ids(compact.map_labels(np.fromfile(label, dtype="<u4")))
    if len(target) != len(xyz):
        raise dumps.DumpError(f"{splits.frame_id(sequence, frame)}: {len(xyz)} points but {len(target)} labels")
    keep = target != metrics.IGNORE
    return xyz[keep], target[keep].astype(np.int64)


def middle_scans() -> list[tuple[str, int, int]]:
    """(role, sequence, frame) of the middle scan of every router-side sequence, by sequence number."""
    length = splits.frames_per_sequence()
    return sorted(((role, s, length[s] // 2) for role in LABEL_ROLES for s in splits.sequences(role)), key=lambda x: x[1])


def draw_labels(data_root: Path, folder: Path) -> dict | None:
    """example_labels.png and .tex. Returns the numbers behind them, or None (and why) if a scan is missing."""
    wanted = middle_scans()
    missing = [splits.frame_id(s, f) for _, s, f in wanted if not dumps.scan_path(data_root, s, f).exists()]
    if missing:
        print(f"STOP: {', '.join(missing)} not under {data_root}. Run scripts/restore_data.py --roles "
              f"{' '.join(LABEL_ROLES)} first.")
        return None
    colours, window = np.array(CLASS_COLOURS, dtype=np.uint8), Window(0.0, 0.0, LABEL_SIDE)
    pictures, shown, classes = [], [], set()
    print(f"\n=== example labels: the middle scan of each router-side sequence, {LABEL_SIDE:g} m x {LABEL_SIDE:g} m ===")
    for role, sequence, frame in wanted:
        xyz, target = read_labelled(data_root, sequence, frame)
        index = seen_from_above(xyz, window, LABEL_PIXELS)
        pictures.append(picture(index, colours[target], window))
        inside = np.bincount(target[window.holds(xyz)], minlength=len(CLASS_COLOURS))
        classes |= set(np.unique(target[index[index >= 0]]).tolist())
        shown.append({"frame": splits.frame_id(sequence, frame), "role": role, "labelled_points": len(target),
                      "in_window": int(inside.sum())})
        top = ", ".join(f"{class_names()[c]} {100 * inside[c] / inside.sum():.1f}%" for c in np.argsort(-inside)[:5])
        print(f"{shown[-1]['frame']} ({role}): {len(target):,} labelled points, {inside.sum():,} in the picture: {top}")
    save_png(folder / "example_labels.png", sheet([pictures]))
    (folder / "example_labels.tex").write_text(labels_tex(shown, sorted(classes)), encoding="utf-8", newline="\n")
    return {"shown": shown, "classes_drawn": [class_names()[c] for c in sorted(classes)]}


class Compared:
    """The router and the average on one scan: which points each gets right, over the labelled points."""

    def __init__(self, args: argparse.Namespace, router: methods.Predictor):
        self.args, self.router = args, router

    def load(self, name: str) -> tuple[data.Frame, np.ndarray]:
        """Runs in the reading threads: the scan, and the average's class for its labelled points."""
        frame = data.load_frame(self.args.dumps, self.args.data_root, *splits.parse_frame_id(name))
        prob = methods.fixed_probabilities("mean_prob", frame.logps, [1.0] * len(dumps.EXPERTS), None)
        return frame, prob.argmax(axis=1)[frame.target != metrics.IGNORE]

    def router_class(self, frame: data.Frame) -> np.ndarray:
        return self.router.log_prob(frame).argmax(dim=1).cpu().numpy()

    def weights(self, frame: data.Frame) -> np.ndarray:
        """The router's weight on SpUNet for the labelled points."""
        points = training.labelled(training.points_of(frame, self.router.scale, self.router.standardiser, self.router.device))
        with torch.no_grad():
            log_w = self.router.model.log_weights(self.router.model.read(points))
        return torch.exp(log_w[:, dumps.EXPERTS.index("spunet")]).cpu().numpy()


def stored_router(args: argparse.Namespace, setup: fit_calibration.Setup, method: methods.Method, listing: set[str],
                  folder: Path, device: str) -> tuple[methods.Predictor | None, dict | None]:
    names = {name: f"{runs.FOLDER}/{method.name}/{name}" for name in ("report.json", "model.pt")}
    if any(name not in listing for name in names.values()):
        print(f"STOP: {method.name} is not in the checkpoint repo; train it first")
        return None, None
    report = json.loads(hf_store.download("checkpoints", names["report.json"], folder).read_text(encoding="utf-8"))
    model_file = hf_store.download("checkpoints", names["model.pt"], folder)
    predictor, refusal = methods.learned(method, model_file, report, setup.temperatures, setup.stats, setup.stats_sha256,
                                         setup.sources, device)
    if refusal:
        print("STOP: " + refusal)
    return predictor, report


def reproduces(method: methods.Method, confusion: np.ndarray, setup: fit_calibration.Setup, listing: set[str], folder: Path,
               report: dict | None) -> bool:
    """Whether this pass gave the method's stored mIoU on router_dev; prints both."""
    scores, refusal = fit_calibration.stored_scores(method, setup, listing, folder, report)
    if refusal:
        print("STOP: " + refusal)
        return False
    ours = metrics.miou(confusion)
    same = abs(ours - scores["miou"]) <= fit_calibration.MIOU_TOLERANCE
    print(f"{method.key}: mIoU {100 * ours:.4f}% (stored: {100 * scores['miou']:.4f}%)")
    if not same:
        print(f"STOP: this pass does not reproduce the stored mIoU of {method.key}, so the pictures would show another "
              "output than the one that was scored. Nothing was drawn.")
    return same


def mistakes(target: np.ndarray, said: np.ndarray, which: np.ndarray, top: int = 4) -> list[dict]:
    """The most frequent (true class, class the wrong method gave) among the points `which`."""
    names = class_names()
    pairs, count = np.unique(np.stack([target[which], said[which]], axis=1), axis=0, return_counts=True)
    order = np.argsort(-count, kind="stable")[:top]
    return [{"true": names[pairs[i, 0]], "said": names[pairs[i, 1]], "points": int(count[i])} for i in order]


def draw_routing(args: argparse.Namespace, listing: set[str], folder: Path) -> dict | None:
    """example_routing.png and .tex. Returns the numbers behind them, or None (and why) on a refusal."""
    configuration = ablations.chosen_configuration(listing, folder / "_repo")
    setup = None if configuration is None else fit_calibration.prepare(args)
    if setup is None:
        return None
    every = {m.key: m for m in methods.every_method(*configuration)}
    method = every[runs.run_name(*configuration, args.seed)]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    router, report = stored_router(args, setup, method, listing, folder / "_repo", device)
    if router is None:
        return None
    print(f"\n=== example routing: {method.key} against {AVERAGE} on {DEV_ROLE}, {len(setup.frames)} scans, on {device}"
          + (" (A SAMPLE of the split: a test, not a result; nothing is uploaded)" if setup.sample else "") + " ===", flush=True)

    compared, classes = Compared(args, router), len(CLASS_COLOURS)
    confusion = {method.key: np.zeros((classes, classes), dtype=np.int64), AVERAGE: np.zeros((classes, classes), dtype=np.int64)}
    difference, started = [], time.time()
    for done, (frame, average) in enumerate(data.read_ahead(setup.frames, compared.load, workers=args.workers), start=1):
        target = frame.target[frame.target != metrics.IGNORE].astype(np.int64)
        ours = compared.router_class(frame)
        confusion[method.key] += metrics.confusion_matrix(target, ours, classes)
        confusion[AVERAGE] += metrics.confusion_matrix(target, average, classes)
        difference.append(((ours == target).sum() - (average == target).sum()) / max(len(target), 1))
        if done % 200 == 0 or done == len(setup.frames):
            print(f"  {done}/{len(setup.frames)} scans, {(time.time() - started) / done:.3f} s per scan", flush=True)
    if not setup.sample and not all([reproduces(method, confusion[method.key], setup, listing, folder / "_repo", report),
                                     reproduces(every[AVERAGE], confusion[AVERAGE], setup, listing, folder / "_repo", None)]):
        return None
    difference = np.array(difference)
    quartiles = np.percentile(100 * difference, [0, 25, 50, 75, 100])
    print("router - averaging in accuracy per scan, points: "
          + ", ".join(f"{name} {value:+.2f}" for name, value in zip(("min", "quartile", "median", "quartile", "max"), quartiles))
          + f"; the router ahead in {int((difference > 0).sum())} of {len(difference)} scans")

    rows, shown, drawn_classes = [], [], set()
    for why, position in choose(difference).items():
        row, facts, seen = draw_scan(compared, setup.frames[position])
        rows.append(row)
        drawn_classes |= seen
        shown.append({"why": why, "difference": float(difference[position]), **facts})
        print_scan(shown[-1])
    save_png(folder / "example_routing.png", sheet(rows))
    record = {"router": method.key, "average": AVERAGE, "seed": args.seed, "role": DEV_ROLE, "scans": len(setup.frames),
              "sample_only": setup.sample, "shown": shown, "classes_drawn": [class_names()[c] for c in sorted(drawn_classes)],
              "accuracy_difference_per_scan": dict(zip(setup.frames, difference.tolist()))}
    (folder / "example_routing.tex").write_text(routing_tex(record, sorted(drawn_classes)), encoding="utf-8", newline="\n")
    return record


def draw_scan(compared: Compared, name: str) -> tuple[list[np.ndarray], dict, set[int]]:
    """The four pictures of one scan, the numbers of its square, and the classes drawn."""
    frame, average = compared.load(name)
    keep = frame.target != metrics.IGNORE
    xyz, target = frame.xyz[keep], frame.target[keep].astype(np.int64)
    ours, weight = compared.router_class(frame), compared.weights(frame)
    right = {expert: methods.fixed_probabilities(expert, frame.logps, [1.0, 1.0], None).argmax(axis=1)[keep] == target
             for expert in dumps.EXPERTS}
    experts, fused = outcome(right["spunet"], right["cenet"]), outcome(ours == target, average == target)
    differ = (fused == FIRST_ONLY) | (fused == SECOND_ONLY)
    window = busiest_window(xyz[differ], ROUTING_SIDE)
    index, inside = seen_from_above(xyz, window, ROUTING_PIXELS), window.holds(xyz)
    visible = np.zeros(len(xyz), dtype=bool)
    visible[index[index >= 0]] = True
    colours = [np.array(CLASS_COLOURS)[target], np.array(EXPERT_COLOURS)[experts], weight_colour(weight),
               np.array(METHOD_COLOURS)[fused]]

    def mean_weight(which: np.ndarray) -> float | None:
        return float(weight[which].mean()) if which.any() else None

    facts = {"frame": name, "labelled_points": len(target),
             "accuracy": {"spunet": float(right["spunet"].mean()), "cenet": float(right["cenet"].mean()),
                          "average": float((average == target).mean()), "router": float((ours == target).mean())},
             "window": {"ahead_m": window.x, "left_m": window.y, "side_m": window.side, "points": int(inside.sum())},
             "experts_in_window": np.bincount(experts[inside], minlength=4).tolist(),
             "methods_in_window": np.bincount(fused[inside], minlength=4).tolist(),
             "differing_points_drawn": int((differ & visible).sum()),
             "weight_on_spunet_in_window": {"all": mean_weight(inside),
                                            "only_spunet_right": mean_weight(inside & (experts == FIRST_ONLY)),
                                            "only_cenet_right": mean_weight(inside & (experts == SECOND_ONLY))},
             "average_mistakes": mistakes(target, average, inside & (fused == FIRST_ONLY)),
             "router_mistakes": mistakes(target, ours, inside & (fused == SECOND_ONLY))}
    return ([picture(index, c, window) for c in colours], facts, set(np.unique(target[index[index >= 0]]).tolist()))


def print_scan(facts: dict) -> None:
    accuracy, window, weight = facts["accuracy"], facts["window"], facts["weight_on_spunet_in_window"]

    def counts(values: list[int], first: str, second: str) -> str:
        return f"both right {values[0]:,}, only {first} {values[1]:,}, only {second} {values[2]:,}, neither {values[3]:,}"

    def listed(pairs: list[dict]) -> str:
        return "; ".join(f"{p['true']} taken for {p['said']} {p['points']:,}" for p in pairs) or "none"

    def number(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    print(f"\n{facts['why']}: {facts['frame']}, router - averaging {100 * facts['difference']:+.2f} points of accuracy over "
          f"{facts['labelled_points']:,} labelled points")
    print("  accuracy (%): " + ", ".join(f"{name} {100 * value:.2f}" for name, value in accuracy.items()))
    print(f"  square centred {window['ahead_m']:+g} m ahead, {window['left_m']:+g} m left of the sensor, "
          f"{window['points']:,} labelled points")
    print("  experts: " + counts(facts["experts_in_window"], "SpUNet", "CENet"))
    print("  methods: " + counts(facts["methods_in_window"], "router", "averaging")
          + f"; of the points only one gets right, {facts['differing_points_drawn']:,} are visible in the picture")
    print(f"  mean weight on SpUNet: {number(weight['all'])}; where only SpUNet is right {number(weight['only_spunet_right'])}, "
          f"where only CENet is right {number(weight['only_cenet_right'])}")
    print("  averaging wrong, router right: " + listed(facts["average_mistakes"]))
    print("  router wrong, averaging right: " + listed(facts["router_mistakes"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=("labels", "routing"), help="draw one of the two figures")
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="holds <expert>/sequences/SS/NNNNNN.npy")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--temperatures", type=Path, metavar="FILE", help="default: results/router/temperatures.json")
    parser.add_argument("--feature-stats", type=Path, metavar="FILE", help="default: results/router/feature_stats.json")
    parser.add_argument("--weights", type=Path, metavar="FILE", help="default: results/router/weights.json")
    parser.add_argument("--seed", type=int, default=0, choices=runs.SEEDS, help="which run of the router is shown")
    parser.add_argument("--frames-per-role", type=int, metavar="N",
                        help="choose among N scans of router_dev only (a test; never uploaded)")
    parser.add_argument("--print-png", action="store_true", help="also print the pictures as text (base64)")
    parser.add_argument("--unpack", type=Path, metavar="NOTEBOOK",
                        help="only write the pictures a saved notebook (.ipynb) carries to results/examples/")
    parser.add_argument("--no-upload", action="store_true", help="keep the figures on the local disk only")
    parser.add_argument("--workers", type=int, default=8, help="parallel readers of the per-frame files")
    args = parser.parse_args()

    upload = not (args.no_upload or args.frames_per_role is not None)
    folder, listing = results_dir(FOLDER), set()
    if args.unpack:
        written = unpack(args.unpack, folder)
        print("written: " + ", ".join(map(str, written)) if written else f"STOP: {args.unpack} carries no picture")
        return 0 if written else 1
    if upload or args.only != "labels":
        found = hf_store.check("checkpoints", write=upload)
        print(f"checkpoint repo: {found['repo']} (private{', writable' if upload else ''})", flush=True)
        listing = set(hf_store.listing("checkpoints"))
    record = {}
    if args.only != "routing":
        record["labels"] = draw_labels(args.data_root, folder)
    if args.only != "labels":
        record["routing"] = draw_routing(args, listing, folder)
    if any(value is None for value in record.values()):
        return 1
    write_json(folder / "examples.json", record)
    names = ["examples.json"] + [f"example_{which}.{kind}" for which in record for kind in ("png", "tex")]
    for which in record:
        print(f"\n--- example_{which}.tex ---\n" + (folder / f"example_{which}.tex").read_text(encoding="utf-8"))
    print("written: " + ", ".join(f"{folder / name} ({(folder / name).stat().st_size / 1000:.0f} kB)" for name in names))
    if args.print_png:
        for which in record:
            print("\n" + printed(f"example_{which}.png", (folder / f"example_{which}.png").read_bytes()))
    if upload:
        hf_store.upload("checkpoints", {f"{FOLDER}/{name}": folder / name for name in names})
        print(f"=== example scans: stored in the checkpoint repo under {FOLDER}/ ===")
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
