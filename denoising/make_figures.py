"""Runs the whole project on an image and saves every figure for the presentation.

usage:
    python make_figures.py --input photo.jpg          # your photo (jpg, png, bmp, ...); noise is added
    python make_figures.py --input noisy.jpg --noisy-input [--reference clean.jpg]   # real noisy photo
    python make_figures.py                            # synthetic test image
    python make_figures.py --no-run                   # only redraw figures from existing CSVs

steps:
    1. converts the photo to a grayscale BMP (the C++ program reads BMP/PGM)
    2. denoise.exe --input ...          -> all denoised images + metrics.csv
    3. denoise.exe --input ... --bench  -> speedup.csv (strong scaling on YOUR image)
    4. denoise.exe --experiment all     -> experiment CSVs
    5. draws everything into results/figures/

needs: pip install matplotlib pillow
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
EXP = RES / "experiments"
FIG = RES / "figures"

BLUE, ORANGE, GREEN, RED, GRAY = "#257de0", "#f47230", "#00b894", "#ec4647", "#888888"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 130})

METHOD_TITLES = {
    "clean": "Original", "noisy": "Noisy", "gaussian": "Gaussian", "median": "Median",
    "adapt_median": "Adaptive median", "bilateral": "Bilateral", "nlm": "Non-Local Means",
}


def exe():
    for p in (HERE / "build" / "denoise.exe", HERE / "build" / "denoise", HERE / "denoise"):
        if p.exists():
            return str(p)
    sys.exit("denoise executable not found: run build.bat first")


def run(args):
    print(">", " ".join(args), flush=True)
    subprocess.run(args, check=True, cwd=HERE)


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", (FIG / name).relative_to(HERE))


# ---------------------------------------------------------------------------
def to_gray(path, max_size):
    im = Image.open(path).convert("L")
    if max(im.size) > max_size:
        scale = max_size / max(im.size)
        im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    return im


def prepare_input(path, max_size, name="input.bmp"):
    """Converts any image to a grayscale 24-bit BMP, at most max_size pixels on its long side."""
    im = to_gray(path, max_size)
    RES.mkdir(exist_ok=True)
    out = RES / name
    im.convert("RGB").save(out)  # 24-bit BMP: the format the C++ loader reads
    print(f"{name}: {path} -> {out.relative_to(HERE)} ({im.width}x{im.height}, grayscale)")
    return out


def prepare_reference(path, noisy_bmp, max_size):
    """Clean photo of the same scene, brightness-matched to the noisy one.

    A low-ISO and a high-ISO shot are exposed differently, so the reference is mapped
    to the noisy image with the least-squares line  ref' = a * ref + b.  Noise has mean
    zero, so it does not bias the fit."""
    ref = to_gray(path, max_size)
    noisy = Image.open(noisy_bmp).convert("L")
    if ref.size != noisy.size:
        ref = ref.resize(noisy.size, Image.LANCZOS)
    r = list(ref.getdata()) if not hasattr(ref, "get_flattened_data") else list(ref.get_flattened_data())
    n = list(noisy.getdata()) if not hasattr(noisy, "get_flattened_data") else list(noisy.get_flattened_data())
    mr, mn = sum(r) / len(r), sum(n) / len(n)
    a = sum((x - mr) * (y - mn) for x, y in zip(r, n)) / sum((x - mr) ** 2 for x in r)
    b = mn - a * mr
    ref = ref.point(lambda v: max(0, min(255, round(a * v + b))))
    out = RES / "reference.bmp"
    ref.convert("RGB").save(out)
    print(f"reference: {path} -> {out.relative_to(HERE)} (brightness matched: {a:.3f} * v + {b:.1f})")
    return out


# ---------------------------------------------------------------------------
def zoom_box(w, h, zoom):
    """Crop box: a quarter of the image around the point zoom = (x, y) in 0..1."""
    cw, ch = w // 4, h // 4
    cx = min(max(int(zoom[0] * w), cw // 2), w - cw // 2)
    cy = min(max(int(zoom[1] * h), ch // 2), h - ch // 2)
    return (cx - cw // 2, cy - ch // 2, cx + cw // 2, cy + ch // 2)


def fval(row, key):
    """Float from a CSV cell, or None when it is empty (e.g. no reference image)."""
    v = row.get(key, "") if row else ""
    return float(v) if v not in ("", None) else None


def fig_denoising(noise_desc, zoom, clean_label, show=None):
    """All denoising results as subplots, with time / PSNR / SSIM in each title."""
    metrics = {r["method"]: r for r in read_csv(RES / "metrics.csv")}
    methods = ["gaussian", "median", "adapt_median", "bilateral", "nlm"]
    names = (["clean"] if (RES / "clean.bmp").exists() else []) + ["noisy"] + methods
    imgs = {n: Image.open(RES / f"{n}.bmp").convert("L") for n in names}
    titles = dict(METHOD_TITLES, clean=clean_label)
    has_q = fval(metrics.get("noisy"), "psnr_db") is not None

    # every image also as PNG, full resolution
    (FIG / "images").mkdir(parents=True, exist_ok=True)
    for n, im in imgs.items():
        im.save(FIG / "images" / f"{n}.png")

    def title_of(n):
        t, m = titles[n], metrics.get(n)
        if fval(m, "psnr_db") is not None:
            t += f"\nPSNR {fval(m, 'psnr_db'):.2f} dB   SSIM {fval(m, 'ssim'):.3f}"
        if fval(m, "time_ms") is not None:
            t += f"\n{fval(m, 'time_ms'):.0f} ms"
        return t

    w, h = imgs["noisy"].size
    fig, axes = plt.subplots(2, 4, figsize=(16, 2 * (4 * h / w + 1.4)))
    for ax, n in zip(axes.flat, names):
        ax.imshow(imgs[n], cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        ax.set_title(title_of(n), fontsize=10)

    ax = axes.flat[7]  # 8th panel: quality (PSNR) or, without a reference, time
    meth = [n for n in names if n in metrics and n != "clean"]
    if has_q:
        vals = [fval(metrics[n], "psnr_db") for n in meth]
        best_v = max(vals[1:])
        lo, label = min(vals) - 4, "PSNR (dB), higher is better"
    else:
        meth = [n for n in meth if n != "noisy"]
        vals = [fval(metrics[n], "time_ms") for n in meth]
        best_v, lo, label = None, 0, "time (ms), 12 threads"
    ax.barh(range(len(meth)), [v - lo for v in vals], left=lo,
            color=[GRAY if n == "noisy" else (GREEN if v == best_v else BLUE) for n, v in zip(meth, vals)])
    for i, (n, v) in enumerate(zip(meth, vals)):  # labels inside the bars keep the panel narrow
        ax.text(lo + (max(vals) - lo) * 0.02, i, f"{METHOD_TITLES[n]}  {v:.1f}", va="center", color="white", fontsize=9)
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.set_xlabel(label)
    ax.set_xlim(lo, max(vals) * 1.03 if not has_q else max(vals) + 1)
    ax.set_title("Quality comparison" if has_q else "Running time", fontsize=10)
    fig.suptitle(f"Parallel image denoising with OpenMP — {noise_desc}", fontsize=13)
    save(fig, "01_denoising_subplots.png")

    # zoomed detail: easier to see
    box = zoom_box(w, h, zoom)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5))
    for ax, n in zip(axes.flat, names):
        ax.imshow(imgs[n].crop(box), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        ax.set_title(titles[n], fontsize=10)
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    fig.suptitle("Zoomed detail", fontsize=13)
    save(fig, "02_denoising_zoom.png")

    # The slide picture: noisy -> best method (-> reference), full image and zoom.
    if show:
        best = show
    else:
        best = max(methods, key=lambda n: fval(metrics[n], "psnr_db")) if has_q else "nlm"
    cols = [("noisy", "Noisy input"), (best, f"{METHOD_TITLES[best]} (parallel, 12 threads)")]
    if not has_q and not show:  # no reference: also show a second method to compare
        cols.append(("median", METHOD_TITLES["median"]))
    if "clean" in imgs:
        cols.append(("clean", clean_label))
    fig, axes = plt.subplots(2, len(cols), figsize=(5 * len(cols), 2 * (5 * h / w) + 1.6), squeeze=False)
    for j, (n, label) in enumerate(cols):
        m = metrics.get(n)
        sub = f"\nPSNR {fval(m, 'psnr_db'):.1f} dB, SSIM {fval(m, 'ssim'):.2f}" if fval(m, "psnr_db") is not None else ""
        axes[0, j].imshow(imgs[n], cmap="gray", vmin=0, vmax=255)
        axes[0, j].add_patch(plt.Rectangle(box[:2], box[2] - box[0], box[3] - box[1], fill=False, ec=ORANGE, lw=2))
        axes[0, j].set_title(label + sub, fontsize=12)
        axes[1, j].imshow(imgs[n].crop(box), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        for ax in axes[:, j]:
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    t = fval(metrics[best], "time_ms")
    fig.suptitle(f"Before / after — {noise_desc}, {w}x{h} image, {METHOD_TITLES[best]} in {t / 1000:.2f} s",
                 fontsize=14)
    save(fig, "10_before_after.png")


def fig_strong_scaling():
    rows = read_csv(RES / "speedup.csv")
    by = {}
    for r in rows:
        by.setdefault(r["method"], []).append(r)
    max_t = max(int(r["threads"]) for r in rows)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.6))
    a1.plot([1, max_t], [1, max_t], "k--", lw=1, label="ideal")
    for name, rs in by.items():
        t = [int(r["threads"]) for r in rs]
        a1.plot(t, [float(r["speedup"]) for r in rs], "o-", label=name)
        a2.plot(t, [100 * float(r["efficiency"]) for r in rs], "o-", label=name)
        kt = [(int(r["threads"]), float(r["karp_flatt"])) for r in rs if r["karp_flatt"]]
        a3.plot(*zip(*kt), "o-", label=name)
    a1.set(title="Strong scaling: speedup", xlabel="threads", ylabel="T(1) / T(p)")
    a2.set(title="Efficiency", xlabel="threads", ylabel="speedup / threads (%)", ylim=(0, 115))
    a3.set(title="Karp–Flatt serial fraction", xlabel="threads", ylabel="e (lower is better)")
    a3.set_ylim(bottom=min(0, a3.get_ylim()[0]), top=min(1.2, a3.get_ylim()[1]))
    for a in (a1, a2, a3):
        a.legend(fontsize=8)
    save(fig, "03_strong_scaling.png")


def fig_race(ax):
    rows = read_csv(EXP / "race.csv")
    names = [r["version"].replace(" (1 thread)", "").replace(" + merge", "\n+ merge").replace(", NO", "\nNO") for r in rows]
    t = [float(r["time_ms"]) for r in rows]
    ok = [r["correct"] == "1" for r in rows]
    bars = ax.bar(names, t, color=[BLUE if o else RED for o in ok])
    ax.set_yscale("log")
    for b, r, o in zip(bars, rows, ok):
        lost = int(r["lost"])
        label = f"{float(r['time_ms']):.1f} ms" + ("" if o else f"\nWRONG\n{lost:,} lost")
        ax.annotate(label, (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom", fontsize=8)
    ax.set_ylim(top=max(t) * 20)
    ax.set(title="1. Data race: histogram (red = wrong result)", ylabel="time (ms, log scale)")
    ax.tick_params(axis="x", labelsize=8)


def fig_false_sharing(ax):
    rows = read_csv(EXP / "false_sharing.csv")
    t = [float(r["time_ms"]) for r in rows]
    bars = ax.bar([r["version"].replace(" ", "\n", 1) for r in rows], t, color=[RED, BLUE, GREEN])
    for b, v in zip(bars, t):
        ax.annotate(f"{v:.1f} ms\n{v / t[1]:.2f}x", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=8)
    ax.set_ylim(top=max(t) * 1.3)
    ax.set(title="2. False sharing: same code, different layout", ylabel="time (ms)")


def fig_schedule(ax):
    rows = read_csv(EXP / "schedule.csv")
    x = range(len(rows))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [float(r["busiest_ms"]) for r in rows], w, color=BLUE, label="busiest thread")
    ax.bar([i + w / 2 for i in x], [float(r["idlest_ms"]) for r in rows], w, color=ORANGE, label="idlest thread")
    for i, r in zip(x, rows):
        ax.annotate(f"{float(r['speedup']):.2f}x", (i, float(r["busiest_ms"])), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x), [r["schedule"] for r in rows])
    ax.set(title="3. Load imbalance: thread busy time (label = speedup)", ylabel="time (ms)")
    ax.legend(fontsize=8)


def fig_tasks(ax):
    rows = read_csv(EXP / "tasks.csv")
    rows = [r for r in rows if int(r["tasks"]) > 0]
    base = float(read_csv(EXP / "tasks.csv")[0]["time_ms"])
    tasks = [int(r["tasks"]) for r in rows]
    t = [float(r["time_ms"]) for r in rows]
    ax.plot(tasks, t, "o-", color=BLUE)
    ax.axhline(base, ls="--", color=GRAY, lw=1.2)
    ax.annotate(f"no tasks: {base:.0f} ms", (tasks[0], base), va="bottom", fontsize=8, color=GRAY)
    i = t.index(min(t))
    ax.annotate(f"best: {tasks[i]} tasks\n{t[i]:.0f} ms", (tasks[i], t[i]), xytext=(0, -28),
                textcoords="offset points", ha="center", fontsize=8, color=GREEN)
    ax.set_xscale("log")
    ax.set_ylim(bottom=0)
    ax.set(title="4. Task granularity: parallel merge sort", xlabel="number of tasks (log)", ylabel="time (ms)")


def fig_weak(ax):
    rows = read_csv(EXP / "weak.csv")
    t = [int(r["threads"]) for r in rows]
    e = [100 * float(r["efficiency"]) for r in rows]
    ax.plot(t, e, "o-", color=BLUE)
    ax.axhline(100, ls="--", color=GRAY, lw=1.2)
    for ti, ei, r in zip(t, e, rows):
        ax.annotate(f"{ei:.0f}%\n{r['image_side']}²", (ti, ei), xytext=(0, 6), textcoords="offset points",
                    ha="center", fontsize=8)
    ax.set_ylim(0, 130)
    ax.set(title="5. Weak scaling: NLM, 65k pixels per thread", xlabel="threads", ylabel="efficiency (%)")


def fig_experiments():
    panels = [("04_exp1_data_race.png", fig_race), ("05_exp2_false_sharing.png", fig_false_sharing),
              ("06_exp3_scheduling.png", fig_schedule), ("07_exp4_task_granularity.png", fig_tasks),
              ("08_exp5_weak_scaling.png", fig_weak)]
    for name, f in panels:  # one figure each, for slides
        fig, ax = plt.subplots(figsize=(7, 4.5))
        f(ax)
        save(fig, name)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))  # all together
    for ax, (_, f) in zip(axes.flat, panels):
        f(ax)
    # 6th panel: the image used in the scheduling experiment
    ax = axes.flat[5]
    noisy = Image.open(EXP / "schedule_noisy.bmp").convert("L")
    den = Image.open(EXP / "schedule_denoised.bmp").convert("L")
    both = Image.new("L", (noisy.width * 2 + 8, noisy.height), 255)
    both.paste(noisy, (0, 0)), both.paste(den, (noisy.width + 8, 0))
    ax.imshow(both, cmap="gray"), ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    ax.set_title("Exp. 3 input: noise 0% (top) to 70% (bottom) -> adaptive median")
    fig.suptitle("Parallel programming experiments (OpenMP)", fontsize=14)
    save(fig, "09_all_experiments.png")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="your image (jpg, png, bmp, ...); default: synthetic image")
    ap.add_argument("--max-size", type=int, default=1280, help="longest side after resizing (default 1280)")
    ap.add_argument("--noisy-input", action="store_true",
                    help="the input already has real noise (e.g. high-ISO photo): add none")
    ap.add_argument("--reference", help="clean photo of the same scene, for PSNR/SSIM with --noisy-input")
    ap.add_argument("--title", help="text describing the noise in the figure titles")
    ap.add_argument("--sigma", type=float, help="noise level for bilateral/NLM (default: estimated)")
    ap.add_argument("--show", choices=["gaussian", "median", "adapt_median", "bilateral", "nlm"],
                    help="method for the before/after picture (default: best PSNR, or nlm without a reference)")
    ap.add_argument("--noise", default="gaussian", choices=["gaussian", "sp"])
    ap.add_argument("--level", type=float, default=0.1)
    ap.add_argument("--reps", type=int, default=2, help="repetitions per timing (default 2)")
    ap.add_argument("--no-run", action="store_true", help="only redraw figures from existing CSVs")
    ap.add_argument("--skip-experiments", action="store_true")
    ap.add_argument("--zoom", default="0.5,0.5", help="centre of the zoomed detail, x,y in 0..1 (default 0.5,0.5)")
    a = ap.parse_args()

    if not a.no_run:
        img_args = ["--input", str(prepare_input(a.input, a.max_size))] if a.input else []
        if a.noisy_input:
            if not a.input:
                sys.exit("--noisy-input needs --input")
            noise = ["--noisy-input"]
            if a.reference:
                noise += ["--reference", str(prepare_reference(a.reference, RES / "input.bmp", a.max_size))]
        else:
            noise = ["--noise", a.noise, "--level", str(a.level)]
        if a.sigma:
            noise += ["--sigma", str(a.sigma)]
        run([exe(), *img_args, *noise])
        run([exe(), *img_args, *noise, "--bench", "--reps", str(a.reps)])
        if not a.skip_experiments:
            run([exe(), "--experiment", "all", "--reps", str(a.reps)])

    if a.title:
        noise_desc = a.title
    elif a.noisy_input:
        noise_desc = "real camera noise"
    else:
        noise_desc = f"Gaussian noise σ = {a.level}" if a.noise == "gaussian" else f"salt & pepper {a.level:.0%}"
    clean_label = "Reference (clean photo)" if a.noisy_input else "Original"
    fig_denoising(noise_desc, tuple(float(v) for v in a.zoom.split(",")), clean_label, a.show)
    fig_strong_scaling()
    if (EXP / "race.csv").exists():
        fig_experiments()
    print(f"\nAll figures are in {FIG.relative_to(HERE)}")


if __name__ == "__main__":
    main()
