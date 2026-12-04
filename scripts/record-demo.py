"""Graba el video del funcionamiento de Agent Arena con Playwright sobre la UI local.

Guion fijo: problema -> comparador lado a lado (replay de una corrida real con Ollama) ->
traza paso a paso -> leaderboard con ``source`` honesto -> antes/después de ACE -> cierre.
Solo datos de demo: replay de cassettes grabados localmente, sin claves ni red externa
(salvo htmx desde unpkg, que la UI carga si hay conexión).

Uso (desde la raíz del repo):

    uv run python scripts/record-demo.py \
        --cassette cassettes/smoke-reservas-001.json \
        --leaderboard demo/export/leaderboard.json --ace demo/export/ace.json

Salida: docs/media/demo.mp4 (video completo) y docs/media/demo.gif (≤ 30 s, ≤ 8 MB).
Usa Microsoft Edge instalado (``channel="msedge"``) y graba con el screencast de Chromium
(CDP) + el ffmpeg del sistema: no descarga navegadores ni binarios de Playwright.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import uvicorn
from playwright.async_api import CDPSession, Page, async_playwright

from arena.web.app import create_app

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs" / "media"
SCREENS = ROOT / "docs" / "screens"
SIZE = {"width": 1280, "height": 760}
NL = chr(10)

CAPTION_JS = """
(text) => {
  let el = document.getElementById('demo-caption');
  if (!el) {
    el = document.createElement('div');
    el.id = 'demo-caption';
    el.style.cssText = 'position:fixed;left:50%;bottom:22px;transform:translateX(-50%);z-index:9999;'
      + 'background:rgba(17,24,39,.92);color:#fff;font:600 18px/1.4 system-ui,sans-serif;'
      + 'padding:12px 20px;border-radius:10px;max-width:86%;text-align:center;box-shadow:0 6px 24px rgba(0,0,0,.25)';
    document.body.appendChild(el);
  }
  el.textContent = text;
}
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def shot(page: Page, name: str) -> None:
    """Captura sin el subtítulo del video."""
    SCREENS.mkdir(parents=True, exist_ok=True)
    await page.evaluate("() => document.getElementById('demo-caption')?.remove()")
    await page.screenshot(path=str(SCREENS / f"{name}.png"))


async def caption(page: Page, text: str, hold: float = 2.5) -> None:
    await page.evaluate(CAPTION_JS, text)
    await page.wait_for_timeout(int(hold * 1000))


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
    raise RuntimeError("la UI no arrancó")


async def script(page: Page, base: str, args: argparse.Namespace) -> None:
    await page.goto(base + "/")
    await caption(page, "Agent Arena: la misma tarea, las mismas tools, varios modelos lado a lado.", 3.5)
    await caption(page, "Esta demo reproduce una corrida real con modelos locales de Ollama (costo $0).", 3)
    await page.select_option("#task", args.task)
    for i, model in enumerate(args.models.split(",")):
        await page.fill(f"#model-{i}", model)
    await page.check("input[name=mode][value=replay]")
    await shot(page, "new-run")
    await caption(page, "Tarea: reservar una mesa. Una tool falla a propósito la primera vez.", 3)
    await page.click("button[type=submit]")
    await page.wait_for_url("**/runs/**")
    await caption(page, "Cada fila es un paso del agente: tool calls, tokens, costo, TTFT y latencia.", 1)
    await page.wait_for_function(
        "() => (document.getElementById('run-status')||{}).textContent?.includes('terminada')",
        timeout=args.timeout * 1000,
    )
    await shot(page, "side-by-side")
    await caption(page, "Mismo prompt, resultados distintos: uno confirma con el id real, otro inventa un id.", 4)
    await page.mouse.wheel(0, 500)
    await page.wait_for_timeout(1500)
    await page.click("text=Ver traza completa >> nth=0")
    await page.wait_for_url("**/traces/**")
    await shot(page, "trace")
    await caption(page, "Traza paso a paso: cada llamada al modelo, sus tools y el resultado de cada tool.", 3.5)
    await page.mouse.wheel(0, 600)
    await page.wait_for_timeout(2000)
    await page.goto(base + "/leaderboard")
    await shot(page, "leaderboard")
    await caption(page, "Leaderboard: checks deterministas + juez de otra familia, con intervalo de confianza.", 3.5)
    await caption(page, "Origen honesto: Ollama medido; Claude y Gemini 'pendiente de corrida real'.", 3.5)
    await page.goto(base + "/ace")
    await shot(page, "ace")
    await caption(page, "Aprendizaje estilo ACE: reglas propuestas desde fallos en dev, medidas en test.", 3.5)
    await page.mouse.wheel(0, 500)
    await caption(page, "Nada entra al prompt sin aprobación humana. Si el IC cruza 0: 'no concluyente'.", 3.5)
    await page.goto(base + "/")
    await caption(page, "Agent Arena · Apache-2.0 · github.com/danielyatacoblas/agent-arena", 3)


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

    def concat_file(self, tail: float = 2.0) -> Path:
        """Lista ffconcat: cada frame dura hasta el siguiente (el screencast solo manda cambios)."""
        lines = ["ffconcat version 1.0"]
        for (path, stamp), nxt in zip(self.frames, [*self.frames[1:], None], strict=True):
            duration = (nxt[1] - stamp) if nxt else tail
            lines += [f"file '{path.as_posix()}'", f"duration {max(duration, 0.04):.3f}"]
        lines.append(f"file '{self.frames[-1][0].as_posix()}'")
        listing = self.out / "frames.txt"
        listing.write_text(NL.join(lines) + NL, encoding="utf-8")
        return listing


def showcase() -> None:
    """docs/showcase.png: comparador, leaderboard y ACE lado a lado (ffmpeg, sin dependencias)."""
    names = ["side-by-side", "leaderboard", "ace"]
    inputs: list[str] = []
    for name in names:
        inputs += ["-i", str(SCREENS / f"{name}.png")]
    scaled = ";".join(f"[{i}:v]scale=640:-2,pad=650:400:5:5:white[v{i}]" for i in range(len(names)))
    stack = "".join(f"[v{i}]" for i in range(len(names))) + f"hstack=inputs={len(names)}"
    subprocess.run(
        ["ffmpeg", "-y", *inputs, "-filter_complex", f"{scaled};{stack}", str(ROOT / "docs" / "showcase.png")],
        check=True,
        capture_output=True,
    )


def convert(listing: Path, gif_seconds: float) -> None:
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


async def record(args: argparse.Namespace, base: str, frames_dir: Path) -> Path:
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="msedge", headless=True)
        context = await browser.new_context(viewport=SIZE)
        page = await context.new_page()
        cast = Screencast(await context.new_cdp_session(page), frames_dir)
        await page.goto(base + "/")
        await cast.start()
        await script(page, base, args)
        await cast.stop()
        await browser.close()
    if not cast.frames:
        raise SystemExit("el screencast no capturó frames")
    return cast.concat_file()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cassette", default="cassettes/smoke-reservas-001.json")
    parser.add_argument("--leaderboard", default="demo/export/leaderboard.json")
    parser.add_argument("--ace", default="demo/export/ace.json")
    parser.add_argument("--task", default="reservas-001")
    parser.add_argument("--models", default="ollama/qwen3:4b,ollama/llama3.2:3b,ollama/deepseek-r1:8b")
    parser.add_argument("--speed", type=float, default=60.0, help="acelera las latencias grabadas")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--gif-seconds", type=float, default=28.0)
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("falta ffmpeg en el PATH")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        port = free_port()
        server = start_server(args, tmp_path / "store", port)
        try:
            listing = asyncio.run(record(args, f"http://127.0.0.1:{port}", tmp_path / "frames"))
            convert(listing, args.gif_seconds)
            showcase()
        finally:
            server.should_exit = True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
