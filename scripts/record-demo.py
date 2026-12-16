"""Record the demo video, the README screenshots and the showcase with Playwright.

Story: problem and idea -> same task on three local Ollama models (replay of a real recording)
-> step trace -> leaderboard with honest ``source`` -> ACE before/after -> architecture and repo.
Captions are in English; the web UI itself is in Spanish. Only demo data: recorded cassettes,
no keys and no model calls (the UI loads htmx from unpkg when there is a connection).

Usage (from the repo root):

    uv run python scripts/record-demo.py --cassette cassettes/demo.json \
        --leaderboard demo/export/leaderboard.json --ace demo/export/ace.json

Output: docs/media/demo.mp4, docs/media/demo.gif (<= 30 s, <= 8 MB), docs/screens/*.png and
docs/showcase.png. Uses the installed Microsoft Edge (``channel="msedge"``), the Chromium
screencast (CDP) and the system ffmpeg: no browser or Playwright binary downloads.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import uvicorn
from playwright.async_api import Browser, CDPSession, Page, Route, async_playwright

from arena.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs" / "media"
SCREENS = ROOT / "docs" / "screens"
SIZE = {"width": 1280, "height": 720}
NL = chr(10)
REPO = "github.com/danielyatacoblas/agent-arena"
HEADER = "Agent Arena · CPU-only laptop, no GPU · Ollama qwen3:4b · llama3.2:3b · deepseek-r1:8b · $0"
BADGE = "recorded on a CPU-only laptop, no GPU · replay plays back the real trace · no model calls · $0"
SHOWCASE = ("side-by-side", "leaderboard", "ace")
PANEL = (1536, 1440)  # each showcase panel; three of them plus 32 px gutters = 4736 px wide
GAP = 32

# Fixed top bar, bottom caption and optional badge on every app page. Styles go through the
# CSSOM (element.style) because the app sends a strict Content-Security-Policy.
CHROME_JS = """
(([header, badge]) => {
  const paint = () => {
    if (!document.body || location.pathname.startsWith('/__card')) return;
    const make = (id, css) => {
      let el = document.getElementById(id);
      if (!el) { el = document.createElement('div'); el.id = id; document.body.appendChild(el); }
      el.style.cssText = css;
      return el;
    };
    const bar = make('demo-bar', 'position:fixed;left:0;right:0;top:0;height:46px;z-index:9999;'
      + 'background:#22252e;color:#aab1bd;display:flex;align-items:center;gap:10px;padding:0 18px;'
      + 'font:500 17px Consolas,monospace;white-space:nowrap');
    bar.textContent = '';
    for (const color of ['#f0645a', '#f0be50', '#6ec86e']) {
      const dot = document.createElement('span');
      dot.style.cssText = 'width:13px;height:13px;border-radius:50%;background:' + color;
      bar.appendChild(dot);
    }
    bar.appendChild(document.createTextNode(header));
    const cap = make('demo-caption', 'position:fixed;left:0;right:0;bottom:0;height:78px;z-index:9999;'
      + 'background:#0a0b0f;color:#fff;display:flex;align-items:center;padding:0 28px;'
      + 'font:600 22px/1.25 Segoe UI,system-ui,sans-serif');
    cap.textContent = sessionStorage.getItem('demo-caption') || '';
    const tag = make('demo-badge', 'position:fixed;left:0;right:0;bottom:78px;z-index:9999;'
      + 'background:#42361a;color:#fad278;padding:8px 28px;'
      + 'font:600 17px Segoe UI,system-ui,sans-serif;display:'
      + (location.pathname.startsWith('/runs/') || location.pathname.startsWith('/traces/') ? 'block' : 'none'));
    tag.textContent = badge;
    document.body.style.paddingTop = '46px';
    document.body.style.paddingBottom = '130px';
  };
  document.addEventListener('DOMContentLoaded', paint);
  window.__paintChrome = paint;
})
"""

CARD_CSS = """
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:100%;height:100%;overflow:hidden;background:#16181f;color:#e2e5ea;
font-family:"Segoe UI",system-ui,sans-serif}
.bar{position:fixed;left:0;right:0;top:0;height:46px;background:#22252e;display:flex;align-items:center;
gap:10px;padding:0 18px;color:#aab1bd;font:500 17px Consolas,monospace;white-space:nowrap}
.dot{width:13px;height:13px;border-radius:50%}
.cap{position:fixed;left:0;right:0;bottom:0;height:78px;background:#0a0b0f;color:#fff;display:flex;
align-items:center;padding:0 28px;font:600 22px/1.25 "Segoe UI",system-ui,sans-serif}
main{position:fixed;left:0;right:0;top:46px;bottom:78px;display:flex;flex-direction:column;
justify-content:center;padding:18px 32px}
h1{font:700 62px/1.1 "Segoe UI",system-ui,sans-serif;color:#6ebeff;margin-bottom:28px}
h2{font:700 30px "Segoe UI",system-ui,sans-serif;color:#6ebeff;margin-bottom:22px}
.lead{font-size:28px;line-height:1.45;margin-bottom:22px}
.lead.ok{color:#78d28c}.lead.dim{color:#8c93a0;font-size:23px}
.flow{display:flex;flex-wrap:wrap;gap:16px 10px;align-items:center}
.box{padding:16px 10px;border:2px solid #6ebeff;border-radius:12px;background:#10233a;
font-weight:600;font-size:21px;text-align:center;width:264px}
.box small{display:block;color:#aab1bd;font-weight:400;font-size:15px;margin-top:4px}
.arrow{color:#8c93a0;font-size:26px;width:18px;text-align:center}
.url{font-weight:700;font-size:46px;color:#fff;margin-top:42px;text-align:center}
"""

INTRO = (
    "<h1>Agent Arena</h1>"
    "<div class='lead'>Teams pick the model for an agent by gut feeling: no per-step tokens,<br>"
    "cost or latency, and no score they can reproduce.</div>"
    "<div class='lead ok'>Same task, same tools, several models side by side:<br>"
    "traces per step, checks plus a judge from another family, rules a human approves.</div>"
    "<div class='lead dim'>This demo: real Ollama runs recorded on a CPU-only laptop, replayed, $0.</div>"
)


def architecture() -> str:
    rows = [
        [
            ("Task suites", "100 tasks · 4 suites"),
            ("Providers", "Claude · Gemini · DeepSeek · Ollama"),
            ("Agent loop", "tools + fault injection"),
            ("Traces", "tokens · cost · TTFT"),
        ],
        [
            ("Cassettes", "record · replay · verify"),
            ("Evals", "checks + cross-family judge"),
            ("ACE rules", "human approval"),
            ("Leaderboard", "web UI · CI 95 %"),
        ],
    ]
    html = ["<h2>Architecture</h2>"]
    for row in rows:
        boxes = [f"<div class='box'>{name}<small>{note}</small></div>" for name, note in row]
        html.append(
            "<div class='flow' style='margin-bottom:16px'>" + "<div class='arrow'>→</div>".join(boxes) + "</div>"
        )
    html.append(f"<div class='url'>{REPO}</div>")
    return "".join(html)


def card_page(body: str, caption_text: str) -> str:
    dots = "".join(f"<span class='dot' style='background:{c}'></span>" for c in ("#f0645a", "#f0be50", "#6ec86e"))
    return (
        f"<!doctype html><html lang='en'><meta charset='utf-8'><style>{CARD_CSS}</style>"
        f"<body><div class='bar'>{dots}&nbsp;{HEADER}</div><main>{body}</main><div class='cap'>{caption_text}</div>"
    )


CARDS = {
    "intro": card_page(INTRO, "The problem and the idea."),
    "outro": card_page(architecture(), "Apache-2.0 · runs on a laptop · paid APIs off by default."),
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def start_server(args: argparse.Namespace, store: Path, port: int) -> uvicorn.Server:
    app = create_app(
        store_dir=store,
        cassette_path=args.cassette,
        leaderboard_path=args.leaderboard,
        ace_path=args.ace,
        mode="replay",
        replay_speed=args.speed,
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            return server
        time.sleep(0.1)
    raise RuntimeError("the UI did not start")


async def caption(page: Page, text: str, hold: float) -> None:
    await page.evaluate("t => { sessionStorage.setItem('demo-caption', t); window.__paintChrome(); }", text)
    await page.wait_for_timeout(int(hold * 1000))


async def card(page: Page, base: str, name: str, hold: float) -> None:
    await page.goto(f"{base}/__card/{name}")
    await page.wait_for_timeout(int(hold * 1000))


async def scroll_to(page: Page, y: int, hold: float) -> None:
    await page.evaluate("y => window.scrollTo({top: y, behavior: 'smooth'})", y)
    await page.wait_for_timeout(int(hold * 1000))


async def zoom(page: Page, factor: float) -> None:
    await page.evaluate("z => { document.querySelector('main').style.zoom = z; }", factor)


async def wait_run(page: Page, seconds: float) -> None:
    await page.wait_for_function(
        "() => (document.getElementById('run-status')||{}).textContent?.includes('terminada')",
        timeout=seconds * 1000,
    )


async def start_run(page: Page, base: str, args: argparse.Namespace) -> None:
    await page.goto(base + "/")
    await page.select_option("#task", args.task)
    for i, model in enumerate(args.models.split(",")):
        await page.fill(f"#model-{i}", model)
    await page.check("input[name=mode][value=replay]")


async def script(page: Page, base: str, args: argparse.Namespace) -> None:
    await page.wait_for_timeout(5500)  # intro card, already loaded
    await start_run(page, base, args)
    await zoom(page, 0.72)
    await page.evaluate("() => document.activeElement?.blur()")
    await caption(page, "1. One task, same tools, three local models. A table-booking tool fails on purpose once.", 5)
    await page.click("button[type=submit]")
    await page.wait_for_url("**/runs/**")
    await zoom(page, 0.8)
    await caption(page, f"2. Real recording, replayed x{args.speed:.0f}: tool calls, tokens, cost, TTFT per step.", 1)
    await wait_run(page, args.timeout)
    await page.wait_for_timeout(1500)
    await caption(page, "3. Same prompt: qwen3 retries and confirms the real id; deepseek-r1 invents one.", 3)
    await scroll_to(page, 420, 4.5)
    await page.click("text=Ver traza completa >> nth=0")
    await page.wait_for_url("**/traces/**")
    await page.evaluate("() => document.querySelectorAll('details')[1]?.setAttribute('open', '')")
    await caption(page, "4. Step-by-step trace: every model call, tool arguments and tool result.", 3.5)
    await scroll_to(page, 330, 3.5)
    await page.goto(base + "/leaderboard")
    await zoom(page, 0.82)
    await caption(page, "5. Leaderboard: deterministic checks plus a judge from another model family, 95 % CI.", 4.5)
    await caption(page, "Honest origin: Ollama rows measured; paid models stay 'pendiente de corrida real'.", 2)
    await scroll_to(page, 300, 3)
    await page.goto(base + "/ace")
    await zoom(page, 0.82)
    await caption(page, "6. ACE-style learning: rules proposed from dev failures, measured on unseen test tasks.", 5)
    await scroll_to(page, 260, 0.5)
    await caption(page, "Nothing enters the prompt without human approval. The CI crosses 0: inconclusive.", 4.5)
    await card(page, base, "outro", 7)


async def screens(browser: Browser, base: str, args: argparse.Namespace, tmp: Path) -> None:
    """README screenshots (no video chrome) and the three showcase panels, each with its full content."""
    SCREENS.mkdir(parents=True, exist_ok=True)
    page = await browser.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=1.5)

    async def save(name: str) -> None:
        await page.screenshot(path=str(SCREENS / f"{name}.png"), full_page=True, animations="disabled")

    async def panel(name: str) -> None:
        """Same size for the three: shrink the content until all of it fits one panel."""
        width, height = int(PANEL[0] / 1.2), int(PANEL[1] / 1.2)
        shot = await browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1.2)
        await shot.goto(page.url)
        if "/runs/" in page.url:
            await wait_run(shot, args.timeout)
        factor = 1.0
        while factor > 0.4:
            await zoom(shot, factor)
            fits = await shot.evaluate("() => document.documentElement.scrollHeight <= window.innerHeight")
            if fits:
                break
            factor -= 0.02
        else:
            raise SystemExit(f"showcase panel {name}: content does not fit")
        await shot.screenshot(path=str(tmp / f"{name}.png"), animations="disabled")
        await shot.close()

    await start_run(page, base, args)
    await save("new-run")
    await page.click("button[type=submit]")
    await page.wait_for_url("**/runs/**")
    await wait_run(page, args.timeout)
    await save("side-by-side")
    await panel("side-by-side")
    await page.click("text=Ver traza completa >> nth=0")
    await page.wait_for_url("**/traces/**")
    await save("trace")
    await page.goto(base + "/leaderboard")
    await save("leaderboard")
    await panel("leaderboard")
    await page.goto(base + "/ace")
    await save("ace")
    await panel("ace")
    await page.close()


async def showcase(browser: Browser, tmp: Path) -> None:
    """docs/showcase.png: comparator, leaderboard and ACE as three equal panels."""
    width, height = 3 * PANEL[0] + 4 * GAP, PANEL[1] + 2 * GAP
    images = "".join(
        f"<img width='{PANEL[0]}' height='{PANEL[1]}' src='data:image/png;base64,"
        f"{base64.b64encode((tmp / f'{name}.png').read_bytes()).decode()}'>"
        for name in SHOWCASE
    )
    page = await browser.new_page(viewport={"width": width, "height": height})
    await page.set_content(
        f"<body style='margin:0;background:#0c0d11;display:flex;gap:{GAP}px;padding:{GAP}px'>{images}"
    )
    await page.screenshot(path=str(ROOT / "docs" / "showcase.png"))
    await page.close()
    print(f"docs/showcase.png {width}x{height}")


class Screencast:
    """Frames JPEG del screencast de Chromium con su marca de tiempo."""

    def __init__(self, cdp: CDPSession, out: Path) -> None:
        self.cdp = cdp
        self.out = out
        self.frames: list[tuple[Path, float]] = []
        self._pending: set[asyncio.Future[object]] = set()
        out.mkdir(parents=True, exist_ok=True)

    async def start(self) -> None:
        self.cdp.on("Page.screencastFrame", self._on_frame)
        await self.cdp.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 85, "maxWidth": SIZE["width"], "maxHeight": SIZE["height"]},
        )

    def _on_frame(self, event: dict[str, object]) -> None:
        path = self.out / f"{len(self.frames):05d}.jpg"
        path.write_bytes(base64.b64decode(str(event["data"])))
        meta = event.get("metadata")
        stamp = float(meta["timestamp"]) if isinstance(meta, dict) and "timestamp" in meta else time.time()  # pyright: ignore[reportUnknownArgumentType]
        self.frames.append((path, stamp))
        ack = asyncio.ensure_future(self.cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]}))
        self._pending.add(ack)
        ack.add_done_callback(self._pending.discard)

    async def stop(self) -> None:
        await self.cdp.send("Page.stopScreencast")

    def seconds(self, end: float) -> float:
        return end - self.frames[0][1]

    def concat_file(self, end: float) -> Path:
        """ffconcat list: each frame lasts until the next one (the screencast only sends changes)."""
        lines = ["ffconcat version 1.0"]
        for (path, stamp), nxt in zip(self.frames, [*self.frames[1:], None], strict=True):
            duration = (nxt[1] if nxt else end) - stamp
            lines += [f"file '{path.as_posix()}'", f"duration {max(duration, 0.001):.3f}"]
        lines.append(f"file '{self.frames[-1][0].as_posix()}'")
        listing = self.out / "frames.txt"
        listing.write_text(NL.join(lines) + NL, encoding="utf-8")
        return listing


def convert(listing: Path, seconds: float, gif_seconds: float) -> None:
    MEDIA.mkdir(parents=True, exist_ok=True)
    mp4 = MEDIA / "demo.mp4"
    gif = MEDIA / "demo.gif"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-t",
            f"{seconds:.3f}",
            "-vf",
            "fps=25,format=yuv420p",
            "-c:v",
            "libx264",
            "-crf",
            "28",
            "-preset",
            "slow",
            "-movflags",
            "+faststart",
            "-an",
            str(mp4),
        ],
        check=True,
        capture_output=True,
    )
    duration = float(
        subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(mp4)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    speed = max(1.0, duration / gif_seconds)
    vf = (
        f"setpts=PTS/{speed:.3f},fps=10,scale=880:-1:flags=lanczos,"
        "split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
    )
    subprocess.run(["ffmpeg", "-y", "-i", str(mp4), "-vf", vf, str(gif)], check=True, capture_output=True)
    print(f"{mp4} ({duration:.0f} s) · {gif} ({gif.stat().st_size / 1e6:.1f} MB, x{speed:.1f})")


async def record(browser: Browser, base: str, args: argparse.Namespace, frames_dir: Path) -> tuple[Path, float]:
    context = await browser.new_context(viewport=SIZE)
    await context.add_init_script(f"({CHROME_JS.strip()})({json.dumps([HEADER, BADGE])})")

    async def fulfill(route: Route) -> None:
        name = route.request.url.rsplit("/", 1)[-1]
        await route.fulfill(content_type="text/html; charset=utf-8", body=CARDS[name])

    await context.route("**/__card/*", fulfill)
    page = await context.new_page()
    await page.goto(base + "/__card/intro")
    cast = Screencast(await context.new_cdp_session(page), frames_dir)
    await cast.start()
    await script(page, base, args)
    end = time.time()
    await cast.stop()
    await context.close()
    if not cast.frames:
        raise SystemExit("the screencast captured no frames")
    return cast.concat_file(end), cast.seconds(end)


async def capture(args: argparse.Namespace, base: str, tmp: Path) -> tuple[Path, float]:
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge", headless=True)
        await screens(browser, base, args, tmp)
        await showcase(browser, tmp)
        video = await record(browser, base, args, tmp / "frames")
        await browser.close()
    return video


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--cassette", default="cassettes/demo.json")
    parser.add_argument("--leaderboard", default="demo/export/leaderboard.json")
    parser.add_argument("--ace", default="demo/export/ace.json")
    parser.add_argument("--task", default="reservas-001")
    parser.add_argument("--models", default="ollama/qwen3:4b,ollama/llama3.2:3b,ollama/deepseek-r1:8b")
    parser.add_argument("--speed", type=float, default=110.0, help="speeds up the recorded latencies")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--gif-seconds", type=float, default=29.0)
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        port = free_port()
        server = start_server(args, tmp_path / "store", port)
        try:
            listing, seconds = asyncio.run(capture(args, f"http://127.0.0.1:{port}", tmp_path))
            convert(listing, seconds, args.gif_seconds)
        finally:
            server.should_exit = True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
