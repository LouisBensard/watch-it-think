"""Record the README GIF: layer slider, induction test, steering, against a running local app.

    make serve                          # in one terminal
    .venv/bin/python scripts/record_demo.py --url http://localhost:8000

Needs Playwright (`pip install -e ".[demo]"`), Pillow and Google Chrome; frames are page
screenshots, so no ffmpeg is needed. A first, unrecorded pass warms the server's caches; the
recorded pass then cuts the remaining waits (model calls) out of the GIF, so it shows
interactions rather than spinners.
"""

from __future__ import annotations

import argparse
import io
import logging
import time
from collections.abc import Callable
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
VIEWPORT = {"width": 1280, "height": 960}
SLIDER_LAYERS = [8, 12, 16, 18, 20, 21, 22, 24, 28]
KEEP_OF_WAIT = 0.3  # seconds of each cut-out wait left in, so cuts don't look like jumps
LAST_FRAME_HOLD = 0.6


class Recorder:
    """Screenshots with wall-clock timestamps, plus the waits to cut out of the GIF.

    With record=False it only paces and waits (the warm-up pass).
    """

    def __init__(self, page: Page, record: bool = True) -> None:
        self.page = page
        self.record = record
        self.frames: list[tuple[float, bytes]] = []
        self.cuts: list[tuple[float, float]] = []

    def snap(self) -> None:
        if self.record:
            self.frames.append((time.time(), self.page.screenshot(type="png")))
        else:
            self.page.wait_for_timeout(50)

    def hold(self, ms: int) -> None:
        """Keep capturing for ms milliseconds."""
        end = time.time() + ms / 1000
        self.snap()
        while time.time() < end:
            self.snap()

    def until(self, check: Callable[[], bool], timeout: float = 180.0) -> None:
        """Capture until check() is true; all but KEEP_OF_WAIT seconds of the wait is cut."""
        begin = time.time()
        while not check():
            if time.time() - begin > timeout:
                raise TimeoutError("the app did not reach the expected state")
            self.snap()
        end = time.time()
        if end - begin > KEEP_OF_WAIT:
            self.cuts.append((begin + KEEP_OF_WAIT, end))
        self.snap()


def visible(page: Page, text: str) -> bool:
    return page.get_by_text(text, exact=False).first.is_visible()


def idle(page: Page) -> bool:
    return bool(page.evaluate("() => !document.querySelector('[aria-busy=\"true\"]')"))


def scroll_to_tabs(page: Page) -> None:
    page.evaluate(
        "() => { const nav = document.querySelector('nav[aria-label=Views]');"
        " window.scrollTo({ top: nav.getBoundingClientRect().top + window.scrollY - 12, behavior: 'smooth' }); }"
    )


def run_script(page: Page, rec: Recorder) -> float:
    """Drive the demo; returns the wall-clock time the app was ready (the GIF starts there)."""
    rec.until(lambda: visible(page, "Top guess at layer") and idle(page))
    ready = time.time()
    rec.hold(500)

    slider = page.get_by_role("slider").first
    for layer in SLIDER_LAYERS:
        slider.fill(str(layer))
        rec.hold(280)
    rec.hold(600)

    page.get_by_role("button", name="Attention", exact=True).click()
    rec.hold(500)
    page.get_by_role("button", name="Run induction test").click()
    rec.until(lambda: visible(page, "Back to the prompt"))
    scroll_to_tabs(page)
    rec.until(lambda: visible(page, "That is an induction head"))
    rec.hold(2300)

    page.get_by_role("button", name="Steering", exact=True).click()
    rec.until(lambda: visible(page, "Baseline · strength 0") and idle(page))
    rec.hold(2600)
    return ready


def output_time(t: float, start: float, cuts: list[tuple[float, float]]) -> float:
    """Seconds into the GIF for wall-clock time t, with the cut intervals removed."""
    removed = sum(max(0.0, min(t, b) - max(a, start)) for a, b in cuts)
    return t - start - removed


def to_gif(frames: list[tuple[float, bytes]], start: float, end: float, cuts: list[tuple[float, float]], out: Path, width: int, fps: int) -> float:
    """Write the GIF; returns its length in seconds."""
    times = [output_time(t, start, cuts) for t, _ in frames]
    total = output_time(end, start, cuts)
    images: list[Image.Image] = []
    durations: list[int] = []
    step = 1.0 / fps
    shown_at: float | None = None
    for i, (t_out, (_, data)) in enumerate(zip(times, frames)):
        if t_out < 0 and (i + 1 < len(times) and times[i + 1] <= 0):
            continue  # before the GIF starts, and a later frame covers t=0
        t_out = max(t_out, 0.0)
        if shown_at is not None and t_out - shown_at < step:
            continue  # cap the frame rate
        if images:
            durations.append(round((t_out - shown_at) * 1000))
        img = Image.open(io.BytesIO(data)).convert("RGB")
        img = img.resize((width, round(img.height * width / img.width)), Image.Resampling.LANCZOS)
        images.append(img.quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        shown_at = t_out
    if not images or shown_at is None:
        raise RuntimeError("no frames were captured")
    durations.append(round((max(total - shown_at, 0.0) + LAST_FRAME_HOLD) * 1000))
    out.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(out, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)
    return sum(durations) / 1000


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "assets" / "demo.gif")
    parser.add_argument("--width", type=int, default=960, help="GIF width in pixels")
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args()

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)

        logger.info("warm-up pass (not recorded)")
        warm = browser.new_page(viewport=VIEWPORT)
        warm.goto(args.url)
        run_script(warm, Recorder(warm, record=False))
        warm.close()

        logger.info("recording pass")
        page = browser.new_page(viewport=VIEWPORT)
        recorder = Recorder(page)
        page.goto(args.url)
        ready = run_script(page, recorder)
        end = time.time()
        browser.close()

    logger.info(f"captured {len(recorder.frames)} frames; cutting {len(recorder.cuts)} waits")
    length = to_gif(recorder.frames, ready, end, recorder.cuts, args.out, args.width, args.fps)
    logger.info(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB, {length:.1f} s)")


if __name__ == "__main__":
    main()
