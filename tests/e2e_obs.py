"""End-to-end test: runs the built filter inside a real, isolated OBS.

Copies an OBS install to --work in portable mode, so the user's OBS and profile
are untouched, drives it over obs-websocket, and checks rendered pixels.

  python tests/e2e_obs.py --face face.jpg --face-box 0.488,0.226,0.283,0.227 --work DIR

Needs: pip install websocket-client pillow numpy psutil, and ffmpeg on PATH.
--face-box is the normalized center and size of the face in the --face image.
"""

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import websocket
from PIL import Image, ImageDraw, ImageFilter

PORT = 4466
FILTER_KIND = "face_deface_filter"
BLUR, PIXELATE, SOLID, ICON, BACKGROUND, SOURCE = range(6)


class Obs:
    def __init__(self, work: Path):
        self.exe = work / "obs" / "bin" / "64bit" / "obs64.exe"
        self.log_dir = work / "obs" / "config" / "obs-studio" / "logs"
        self.process = subprocess.Popen(
            [
                str(self.exe),
                "--portable",
                "--multi",
                "--minimize-to-tray",
                "--disable-updater",
                "--disable-missing-files-check",
                "--disable-shutdown-check",
            ],
            cwd=self.exe.parent,
        )
        self.ws = self._connect()
        self.request_id = 0

    def _connect(self):
        deadline = time.time() + 60
        while True:
            try:
                ws = websocket.create_connection(f"ws://127.0.0.1:{PORT}", timeout=20)
                break
            except OSError:
                if time.time() > deadline or self.process.poll() is not None:
                    raise RuntimeError("OBS did not open its websocket")
                time.sleep(0.5)
        assert json.loads(ws.recv())["op"] == 0
        ws.send(json.dumps({"op": 1, "d": {"rpcVersion": 1, "eventSubscriptions": 0}}))
        assert json.loads(ws.recv())["op"] == 2
        return ws

    def call(self, request_type, **data):
        self.request_id += 1
        rid = str(self.request_id)
        self.ws.send(
            json.dumps(
                {
                    "op": 6,
                    "d": {
                        "requestType": request_type,
                        "requestId": rid,
                        "requestData": data,
                    },
                }
            )
        )
        while True:
            message = json.loads(self.ws.recv())
            if message["op"] == 7 and message["d"]["requestId"] == rid:
                break
        status = message["d"]["requestStatus"]
        if not status["result"]:
            raise RuntimeError(f"{request_type} failed: {status}")
        return message["d"].get("responseData", {})

    def screenshot(self, source, width, height):
        data = self.call(
            "GetSourceScreenshot",
            sourceName=source,
            imageFormat="png",
            imageWidth=width,
            imageHeight=height,
        )["imageData"]
        png = base64.b64decode(data.split(",", 1)[1])
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(np.float32)

    def latest_log(self):
        return max(self.log_dir.glob("*.txt"), key=lambda p: p.stat().st_mtime).read_text(
            encoding="utf-8", errors="replace"
        )

    def close(self):
        self.ws.close()
        self.process.terminate()
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()


def prepare_portable_obs(obs_install: Path, stage: Path, work: Path):
    obs = work / "obs"
    if not obs.exists():
        shutil.copytree(obs_install, obs)
        # CEF is slow to start and irrelevant here.
        for path in (obs / "obs-plugins" / "64bit").glob("obs-browser*"):
            path.unlink()

    shutil.copytree(stage / "obs-plugins", obs / "obs-plugins", dirs_exist_ok=True)
    shutil.copytree(stage / "data", obs / "data", dirs_exist_ok=True)

    config = obs / "config" / "obs-studio"
    # Keep the rest of the config: it records that the first-run wizard was dismissed.
    shutil.rmtree(config / "basic" / "scenes", ignore_errors=True)
    if (config / "global.ini").exists():
        return
    websocket_dir = config / "plugin_config" / "obs-websocket"
    websocket_dir.mkdir(parents=True)
    (websocket_dir / "config.json").write_text(
        json.dumps(
            {
                "alerts_enabled": False,
                "auth_required": False,
                "first_load": False,
                "server_enabled": True,
                "server_port": PORT,
            }
        )
    )
    first_run = "[General]\nFirstRun=false\nEnableAutoUpdates=false\n"
    (config / "global.ini").write_text(first_run)
    (config / "user.ini").write_text(first_run)


def textured_background(width, height):
    """High-frequency detail, so any blur outside the mask shows up."""
    rng = np.random.default_rng(7)
    noise = rng.integers(60, 200, (height // 4, width // 4, 3), dtype=np.uint8)
    return Image.fromarray(noise).resize((width, height), Image.NEAREST)


def build_scene_image(face_path, face_box, out):
    """1920x1080 image, returns the face center and size in pixels."""
    canvas = textured_background(1920, 1080)
    face = Image.open(face_path).convert("RGB")
    left, top = 900, 40
    canvas.paste(face, (left, top))
    canvas.save(out)
    cx, cy, w, h = face_box
    size = max(w * face.width, h * face.height)
    return left + cx * face.width, top + cy * face.height, size


def build_rotated_image(face_path, face_box, degrees, out):
    """Face rotated about its own center, with the head's top known."""
    face = Image.open(face_path).convert("RGB")
    cx, cy, w, h = face_box
    center = (cx * face.width, cy * face.height)
    rotated = face.rotate(-degrees, center=center, resample=Image.BICUBIC, fillcolor=(40, 60, 90))
    canvas = Image.new("RGB", (1920, 1080), (40, 60, 90))
    left, top = 600, 200
    canvas.paste(rotated, (left, top))
    canvas.save(out)
    return left + center[0], top + center[1], max(w * face.width, h * face.height)


def circle_mask(height, width, cx, cy, radius):
    y, x = np.ogrid[:height, :width]
    return (x - cx) ** 2 + (y - cy) ** 2 <= radius**2


def build_motion_video(face_path, face_box, speed_px_s, out, fps=60):
    """A face cut-out swaying sinusoidally over a flat green background, peaking at
    speed_px_s. Exactly one period, so looping has no jump. Returns the face radius
    in pixels."""
    face = Image.open(face_path).convert("RGB")
    cx, cy, w, h = face_box
    size = max(w * face.width, h * face.height)
    radius = size * 0.55
    box = (
        int(cx * face.width - radius),
        int(cy * face.height - radius),
        int(cx * face.width + radius),
        int(cy * face.height + radius),
    )
    patch = face.crop(box)
    side = patch.width
    alpha = Image.new("L", (side, side), 0)
    ImageDraw.Draw(alpha).ellipse((0, 0, side - 1, side - 1), fill=255)
    patch.putalpha(alpha)

    width, height = 1280, 720
    amplitude = (width - side - 40) / 2
    period_frames = round(2 * np.pi * amplitude / speed_px_s * fps)
    process = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-qp", "12", "-pix_fmt", "yuv420p", str(out),
        ],
        stdin=subprocess.PIPE,
    )
    for i in range(period_frames):
        x = int(20 + amplitude + amplitude * np.sin(2 * np.pi * i / period_frames))
        frame = Image.new("RGB", (width, height), (0, 255, 0))
        frame.paste(patch, (x, (height - side) // 2), patch)
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    process.wait()
    return radius


class Checks:
    def __init__(self):
        self.failures = []

    def check(self, name, condition, detail):
        print(f"{'PASS' if condition else 'FAIL'}  {name}: {detail}")
        if not condition:
            self.failures.append(name)


def difference(a, b, region):
    return float(np.abs(a - b).mean(axis=2)[region].mean())


def apply_filter_and_capture(obs, source, settings, settle=1.5):
    obs.call("SetSourceFilterSettings", sourceName=source, filterName="mask", filterSettings=settings, overlay=False)
    time.sleep(settle)
    return obs.screenshot(source, 1920, 1080)


def test_masks(obs, checks, work, face_path, face_box):
    scene_png = work / "scene.png"
    cx, cy, size = build_scene_image(face_path, face_box, scene_png)
    Image.new("RGB", (1920, 1080), (200, 30, 200)).save(work / "replacement.png")

    obs.call("CreateScene", sceneName="masks")
    obs.call("SetCurrentProgramScene", sceneName="masks")
    obs.call("CreateInput", sceneName="masks", inputName="photo", inputKind="image_source",
             inputSettings={"file": str(scene_png)})
    time.sleep(1.0)
    original = obs.screenshot("photo", 1920, 1080)

    obs.call("CreateSourceFilter", sourceName="photo", filterName="mask", filterKind=FILTER_KIND, filterSettings={})
    time.sleep(0.3)

    h, w = original.shape[:2]
    inner = circle_mask(h, w, cx, cy, size * 0.45)
    far = ~circle_mask(h, w, cx, cy, size * 1.2)

    blurred = apply_filter_and_capture(obs, "photo", {"mask_type": BLUR})
    Image.fromarray(blurred.astype(np.uint8)).save(work / "out_blur.png")
    checks.check("blur changes the face", difference(blurred, original, inner) > 8,
                 f"mean diff {difference(blurred, original, inner):.1f}")
    checks.check("blur leaves the rest untouched", difference(blurred, original, far) < 0.5,
                 f"mean diff {difference(blurred, original, far):.2f}")

    def detail(image):
        gray = image.mean(axis=2)
        return float(np.abs(np.diff(gray, axis=1))[inner[:, 1:]].mean())

    checks.check("blur removes facial detail", detail(blurred) < detail(original) * 0.25,
                 f"gradient {detail(blurred):.2f} vs {detail(original):.2f}")

    pixelated = apply_filter_and_capture(obs, "photo", {"mask_type": PIXELATE})
    Image.fromarray(pixelated.astype(np.uint8)).save(work / "out_pixelate.png")
    gray = pixelated.mean(axis=2)
    flat_fraction = float((np.abs(np.diff(gray, axis=1))[inner[:, 1:]] < 0.5).mean())
    checks.check("pixelate produces flat blocks", flat_fraction > 0.9, f"{flat_fraction:.1%} flat")
    checks.check("pixelate leaves the rest untouched", difference(pixelated, original, far) < 0.5,
                 f"mean diff {difference(pixelated, original, far):.2f}")

    solid = apply_filter_and_capture(obs, "photo", {"mask_type": SOLID, "solid_color": 0xFF0000FF})
    Image.fromarray(solid.astype(np.uint8)).save(work / "out_solid.png")
    mean_color = solid[inner].mean(axis=0)
    checks.check("solid paints the chosen color (red)",
                 mean_color[0] > 245 and mean_color[1] < 10 and mean_color[2] < 10,
                 f"mean RGB {mean_color.round(1).tolist()}")

    icon = apply_filter_and_capture(obs, "photo", {"mask_type": ICON})
    Image.fromarray(icon.astype(np.uint8)).save(work / "out_icon.png")
    checks.check("icon covers the face", difference(icon, original, inner) > 8,
                 f"mean diff {difference(icon, original, inner):.1f}")
    checks.check("icon leaves the rest untouched", difference(icon, original, ~circle_mask(h, w, cx, cy, size * 1.5)) < 0.5,
                 f"mean diff {difference(icon, original, ~circle_mask(h, w, cx, cy, size * 1.5)):.2f}")

    replaced = apply_filter_and_capture(
        obs, "photo", {"mask_type": BACKGROUND, "background_path": str(work / "replacement.png")})
    Image.fromarray(replaced.astype(np.uint8)).save(work / "out_background.png")
    mean_color = replaced[inner].mean(axis=0)
    checks.check("replacement image fills the mask",
                 abs(mean_color[0] - 200) < 6 and abs(mean_color[1] - 30) < 6 and abs(mean_color[2] - 200) < 6,
                 f"mean RGB {mean_color.round(1).tolist()}")

    inverted = apply_filter_and_capture(obs, "photo", {"mask_type": BLUR, "invert": True, "background_path": ""})
    Image.fromarray(inverted.astype(np.uint8)).save(work / "out_invert.png")
    core = circle_mask(h, w, cx, cy, size * 0.35)
    checks.check("invert keeps the face sharp", difference(inverted, original, core) < 1.0,
                 f"mean diff {difference(inverted, original, core):.2f}")
    checks.check("invert blurs the background", difference(inverted, original, far) > 8,
                 f"mean diff {difference(inverted, original, far):.1f}")

    short = apply_filter_and_capture(obs, "photo", {"mask_type": BLUR, "invert": False, "model": "short"}, settle=2.0)
    checks.check("switching to the short-range model still masks", difference(short, original, inner) > 8,
                 f"mean diff {difference(short, original, inner):.1f}")

    obs.call("RemoveSourceFilter", sourceName="photo", filterName="mask")


def test_two_faces(obs, checks, work, face_path, face_box):
    face = Image.open(face_path).convert("RGB")
    png = work / "two_faces.png"
    canvas = textured_background(1920, 1080)
    lefts = (60, 1040)
    for left in lefts:
        canvas.paste(face, (left, 40))
    canvas.save(png)
    obs.call("CreateScene", sceneName="two")
    obs.call("SetCurrentProgramScene", sceneName="two")
    obs.call("CreateInput", sceneName="two", inputName="pair", inputKind="image_source",
             inputSettings={"file": str(png)})
    time.sleep(0.5)
    original = obs.screenshot("pair", 1920, 1080)
    obs.call("CreateSourceFilter", sourceName="pair", filterName="mask", filterKind=FILTER_KIND,
             filterSettings={"mask_type": SOLID, "solid_color": 0xFF0000FF})
    time.sleep(1.5)
    image = obs.screenshot("pair", 1920, 1080)
    Image.fromarray(image.astype(np.uint8)).save(work / "out_two_faces.png")
    h, w = image.shape[:2]
    size = max(face_box[2] * face.width, face_box[3] * face.height)
    for left in lefts:
        cx = left + face_box[0] * face.width
        cy = 40 + face_box[1] * face.height
        color = image[circle_mask(h, w, cx, cy, size * 0.3)].mean(axis=0)
        checks.check(f"face at x={left} of two is masked", color[0] > 245 and color[1] < 10,
                     f"mean RGB {color.round(1).tolist()}")
    obs.call("RemoveSourceFilter", sourceName="pair", filterName="mask")


def test_cpu_cost(obs, work, face_path, face_box):
    """Informational: OBS CPU with and without the filter, in percent of one core."""
    png = work / "scene.png"
    build_scene_image(face_path, face_box, png)
    obs.call("CreateScene", sceneName="cpu")
    obs.call("SetCurrentProgramScene", sceneName="cpu")
    obs.call("CreateInput", sceneName="cpu", inputName="cpusrc", inputKind="image_source",
             inputSettings={"file": str(png)})
    process = psutil.Process(obs.process.pid)

    def measure():
        time.sleep(2.0)
        process.cpu_percent()
        time.sleep(8.0)
        return process.cpu_percent()

    without = measure()
    obs.call("CreateSourceFilter", sourceName="cpusrc", filterName="mask", filterKind=FILTER_KIND,
             filterSettings={"mask_type": BLUR})
    with_filter = measure()
    print(f"      OBS CPU: {without:.0f}% without the filter, {with_filter:.0f}% with it (100% = one core)")
    obs.call("RemoveInput", inputName="cpusrc")


def test_no_face(obs, checks, work):
    png = work / "no_face.png"
    textured_background(1920, 1080).save(png)
    obs.call("CreateScene", sceneName="empty")
    obs.call("SetCurrentProgramScene", sceneName="empty")
    obs.call("CreateInput", sceneName="empty", inputName="noface", inputKind="image_source",
             inputSettings={"file": str(png)})
    time.sleep(0.5)
    original = obs.screenshot("noface", 1920, 1080)
    obs.call("CreateSourceFilter", sourceName="noface", filterName="mask", filterKind=FILTER_KIND,
             filterSettings={"mask_type": BLUR})

    # Before the first result the frame must be covered, not shown.
    time.sleep(1.5)
    after = obs.screenshot("noface", 1920, 1080)
    everywhere = np.ones(original.shape[:2], dtype=bool)
    checks.check("no face leaves the image identical", difference(after, original, everywhere) < 0.5,
                 f"mean diff {difference(after, original, everywhere):.2f}")

    covered = apply_filter_and_capture(obs, "noface", {"mask_type": SOLID, "solid_color": 0xFF0000FF,
                                                       "cover_no_face": True})
    mean_color = covered[everywhere].mean(axis=0)
    checks.check("cover-when-no-face masks the whole frame",
                 mean_color[0] > 245 and mean_color[1] < 10 and mean_color[2] < 10,
                 f"mean RGB {mean_color.round(1).tolist()}")
    obs.call("RemoveSourceFilter", sourceName="noface", filterName="mask")


def test_fail_closed(obs, checks, work, stage):
    """Removes the model file, then expects the whole frame to be masked."""
    png = work / "closed.png"
    textured_background(1920, 1080).save(png)
    models = work / "obs" / "data" / "obs-plugins" / "obs-face-deface" / "models"
    hidden = work / "models_hidden"
    if hidden.exists():
        shutil.rmtree(hidden)
    models.rename(hidden)
    try:
        obs.call("CreateScene", sceneName="closed")
        obs.call("SetCurrentProgramScene", sceneName="closed")
        obs.call("CreateInput", sceneName="closed", inputName="closedsrc", inputKind="image_source",
                 inputSettings={"file": str(png)})
        time.sleep(0.5)
        original = obs.screenshot("closedsrc", 1920, 1080)
        obs.call("CreateSourceFilter", sourceName="closedsrc", filterName="mask", filterKind=FILTER_KIND,
                 filterSettings={"mask_type": SOLID, "solid_color": 0xFF0000FF})
        time.sleep(1.0)
        covered = obs.screenshot("closedsrc", 1920, 1080)
        mean_color = covered.reshape(-1, 3).mean(axis=0)
        checks.check("without a model the frame is fully masked", mean_color[0] > 245 and mean_color[1] < 10,
                     f"mean RGB {mean_color.round(1).tolist()}")

        obs.call("SetSourceFilterSettings", sourceName="closedsrc", filterName="mask",
                 filterSettings={"fail_closed": False}, overlay=True)
        time.sleep(0.5)
        opened = obs.screenshot("closedsrc", 1920, 1080)
        everywhere = np.ones(original.shape[:2], dtype=bool)
        checks.check("fail-closed can be turned off", difference(opened, original, everywhere) < 0.5,
                     f"mean diff {difference(opened, original, everywhere):.2f}")
        obs.call("RemoveSourceFilter", sourceName="closedsrc", filterName="mask")
    finally:
        hidden.rename(models)


def test_rotation(obs, checks, work, face_path, face_box):
    png = work / "rotated.png"
    degrees = 25
    cx, cy, size = build_rotated_image(face_path, face_box, degrees, png)
    obs.call("CreateScene", sceneName="rotated")
    obs.call("SetCurrentProgramScene", sceneName="rotated")
    obs.call("CreateInput", sceneName="rotated", inputName="tilted", inputKind="image_source",
             inputSettings={"file": str(png)})
    time.sleep(0.5)
    original = obs.screenshot("tilted", 1920, 1080)
    obs.call("CreateSourceFilter", sourceName="tilted", filterName="mask", filterKind=FILTER_KIND,
             filterSettings={"mask_type": ICON})
    time.sleep(1.5)
    image = obs.screenshot("tilted", 1920, 1080)
    Image.fromarray(image.astype(np.uint8)).save(work / "out_rotated_icon.png")
    h, w = image.shape[:2]
    checks.check("icon follows a tilted face", difference(image, original, circle_mask(h, w, cx, cy, size * 0.3)) > 8,
                 f"mean diff {difference(image, original, circle_mask(h, w, cx, cy, size * 0.3)):.1f}")
    obs.call("RemoveSourceFilter", sourceName="tilted", filterName="mask")


def test_source_sticker(obs, checks, work, face_path, face_box):
    png = work / "scene.png"
    cx, cy, size = build_scene_image(face_path, face_box, png)
    obs.call("CreateScene", sceneName="sticker_assets")
    sticker = obs.call("CreateInput", sceneName="sticker_assets", inputName="sticker", inputKind="color_source_v3",
                       inputSettings={"color": 0xFF00FF00, "width": 400, "height": 400})
    obs.call("CreateScene", sceneName="sourced")
    obs.call("SetCurrentProgramScene", sceneName="sourced")
    obs.call("CreateInput", sceneName="sourced", inputName="sourced_photo", inputKind="image_source",
             inputSettings={"file": str(png)})
    time.sleep(0.5)
    original = obs.screenshot("sourced_photo", 1920, 1080)
    h, w = original.shape[:2]
    inner = circle_mask(h, w, cx, cy, size * 0.3)
    far = ~circle_mask(h, w, cx, cy, size * 1.5)

    obs.call("CreateSourceFilter", sourceName="sourced_photo", filterName="mask", filterKind=FILTER_KIND,
             filterSettings={"mask_type": SOURCE, "sticker_source": sticker["inputUuid"], "cover_no_face": True})
    time.sleep(2.0)
    image = obs.screenshot("sourced_photo", 1920, 1080)
    Image.fromarray(image.astype(np.uint8)).save(work / "out_source.png")
    mean_color = image[inner].mean(axis=0)
    checks.check("source sticker covers the face (green)",
                 mean_color[1] > 245 and mean_color[0] < 10 and mean_color[2] < 10,
                 f"mean RGB {mean_color.round(1).tolist()}")
    checks.check("source sticker leaves the rest untouched", difference(image, original, far) < 0.5,
                 f"mean diff {difference(image, original, far):.2f}")

    shifted = apply_filter_and_capture(
        obs, "sourced_photo",
        {"mask_type": SOURCE, "sticker_source": sticker["inputUuid"], "sticker_offset_x": 100}, settle=1.0)
    checks.check("sticker offset moves the source off the face", difference(shifted, original, inner) < 1.0,
                 f"mean diff {difference(shifted, original, inner):.2f}")

    obs.call("RemoveInput", inputName="sticker")
    time.sleep(1.0)
    removed = obs.screenshot("sourced_photo", 1920, 1080)
    everywhere = np.ones((h, w), dtype=bool)
    checks.check("deleting the source stops drawing it", difference(removed, original, everywhere) < 0.5,
                 f"mean diff {difference(removed, original, everywhere):.2f}")
    obs.call("RemoveInput", inputName="sourced_photo")


def face_leak(image):
    """Fraction of pixels that are neither background green nor mask red."""
    r, g, b = image[..., 0], image[..., 1], image[..., 2]
    green = (g > 200) & (r < 110) & (b < 110)
    red = (r > 150) & (g < 90) & (b < 90)
    # The feathered edge blends red and green and shows no face.
    blend = (b < 60) & (r + g > 200)
    return ~(green | red | blend)


def test_motion(obs, checks, work, face_path, face_box, speed, limit):
    video = work / f"motion_{speed}.mp4"
    radius = build_motion_video(face_path, face_box, speed, video)
    name = f"motion{speed}"
    scene = f"{name}_scene"
    obs.call("CreateScene", sceneName=scene)
    obs.call("SetCurrentProgramScene", sceneName=scene)
    obs.call("CreateInput", sceneName=scene, inputName=name, inputKind="ffmpeg_source",
             inputSettings={"local_file": str(video), "looping": True, "is_local_file": True,
                            "hw_decode": False, "close_when_inactive": False})
    obs.call("CreateSourceFilter", sourceName=name, filterName="mask", filterKind=FILTER_KIND,
             filterSettings={"mask_type": SOLID, "solid_color": 0xFF0000FF})
    time.sleep(2.0)

    area = float(np.pi * radius * radius)
    leaks = []
    worst = None
    for _ in range(60):
        image = obs.screenshot(name, 1280, 720)
        leaked = float(face_leak(image).sum()) / area
        leaks.append(leaked)
        if worst is None or leaked > worst[0]:
            worst = (leaked, image)
        time.sleep(0.1)
    Image.fromarray(worst[1].astype(np.uint8)).save(work / f"out_motion_{speed}_worst.png")

    leaks = np.array(leaks)
    print(f"      motion peak {speed}px/s (face diameter {radius * 2:.0f}px): leak mean {leaks.mean():.1%}, "
          f"p95 {np.percentile(leaks, 95):.1%}, max {leaks.max():.1%}")
    checks.check(f"moving face at {speed} px/s stays masked", np.percentile(leaks, 95) < limit,
                 f"p95 leak {np.percentile(leaks, 95):.1%}, limit {limit:.0%}")
    obs.call("RemoveInput", inputName=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obs-install", default=r"C:\Program Files\obs-studio", type=Path)
    parser.add_argument("--stage", default=Path(__file__).parent.parent / "build-plugin" / "stage", type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--face", required=True, type=Path)
    parser.add_argument("--face-box", required=True)
    args = parser.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    face_box = tuple(float(v) for v in args.face_box.split(","))
    prepare_portable_obs(args.obs_install, args.stage, args.work)

    checks = Checks()
    obs = Obs(args.work)
    try:
        test_masks(obs, checks, args.work, args.face, face_box)
        test_two_faces(obs, checks, args.work, args.face, face_box)
        test_no_face(obs, checks, args.work)
        test_fail_closed(obs, checks, args.work, args.stage)
        test_rotation(obs, checks, args.work, args.face, face_box)
        test_source_sticker(obs, checks, args.work, args.face, face_box)
        test_motion(obs, checks, args.work, args.face, face_box, 300, 0.02)
        test_motion(obs, checks, args.work, args.face, face_box, 900, 0.10)
        test_cpu_cost(obs, args.work, args.face, face_box)
        log = obs.latest_log()
    finally:
        obs.close()

    for line in log.splitlines():
        if "face-deface" in line or "face-mask" in line:
            print("LOG  ", line)
    for bad in ("Device Remove", "effect parse", "Effect compile", "Pixel shader", "Failed to create"):
        checks.check(f"log has no '{bad}'", bad not in log, "")

    if checks.failures:
        print(f"\n{len(checks.failures)} failed: {checks.failures}")
        return 1
    print("\nall end-to-end checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
