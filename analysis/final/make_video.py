"""Build a ~75 s 1080p MP4 summary of the BDB 2027 entry from the submission figures (no raw data).

Usage: python analysis/final/make_video.py FFMPEG_EXE
Writes submission/video/practice_like_you_play.mp4
"""
import subprocess, sys, shutil
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageSequence

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "submission" / "figures"
OUT = ROOT / "submission" / "video"
TMP = OUT / "_frames"
FFMPEG = sys.argv[1]
W, H, FPS = 1920, 1080, 10
NAVY, WHITE, PALE, ORANGE = (11, 37, 69), (255, 255, 255), (201, 214, 234), (245, 133, 24)


def font(size, bold=False):
    for name in (["segoeuib.ttf", "arialbd.ttf"] if bold else ["segoeui.ttf", "arial.ttf"]):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def wrap(draw, text, f, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur); cur = w
    return lines + [cur]


def text_slide(title, body_lines, sub=None):
    im = Image.new("RGB", (W, H), NAVY); d = ImageDraw.Draw(im)
    y = 300 if body_lines else 420
    for line in wrap(d, title, font(84, True), 1600):
        d.text((160, y), line, font=font(84, True), fill=WHITE); y += 104
    y += 30
    for line in body_lines:
        for l in wrap(d, line, font(44), 1600):
            d.text((160, y), l, font=font(44), fill=PALE); y += 62
        y += 14
    if sub:
        d.text((160, H - 140), sub, font=font(34), fill=ORANGE)
    return im


def figure_slide(path, caption):
    im = Image.new("RGB", (W, H), WHITE); d = ImageDraw.Draw(im)
    bar = 150
    d.rectangle([0, H - bar, W, H], fill=NAVY)
    lines = wrap(d, caption, font(40, True), W - 160)
    y = H - bar + (bar - 52 * len(lines)) // 2
    for l in lines:
        d.text((80, y), l, font=font(40, True), fill=WHITE); y += 52
    fig = Image.open(path).convert("RGB")
    box_w, box_h = W - 80, H - bar - 40
    s = min(box_w / fig.width, box_h / fig.height)
    fig = fig.resize((int(fig.width * s), int(fig.height * s)), Image.LANCZOS)
    im.paste(fig, ((W - fig.width) // 2, 20 + (box_h - fig.height) // 2))
    return im


def main():
    shutil.rmtree(TMP, ignore_errors=True); TMP.mkdir(parents=True)
    frames = []  # (image, seconds)
    frames.append((text_slide("Practice Like You Play",
                              ["The Combine go route predicts NFL play speed beyond the 40-yard dash."],
                              "NFL Big Data Bowl 2027  ·  Sridhar Sukumar"), 5))
    frames.append((text_slide("Two receivers run the same 40.",
                              ["Which one plays faster on Sundays?",
                               "The 40 can't tell you. The Combine go route can: a stance, a long stem, and a ball."]), 6))
    gif = Image.open(FIG / "anim_goroute.gif")
    gframes = [(f.convert("RGB"), (f.info.get("duration", 100) or 100) / 1000) for f in ImageSequence.Iterator(gif)]
    for _ in range(2):
        for g, dur in gframes:
            frames.append((figure_slide_img(g, "Same forty, 0.8 yd/s apart on the go route: Thomas plays faster all season (9.53 vs 9.23 yd/s; 9.12 expected)"), dur))
    slides = [
        ("fig2_signal_map.png", "195 drill-to-game tests: almost nothing transfers. The go route stands clear of zero."),
        ("fig4_added_variable.png", "At the same forty and weight: β +0.338 [+0.089, +0.586], permutation p .0071, n 63 WRs"),
        ("fig5_robustness_forest.png", "21 of 29 specifications exclude zero. Null in the 2024 class: a strong lead, not yet validated."),
        ("fig3_specificity.png", "More game-like drills transfer more top speed (slope +0.061, permutation p .0065)"),
        ("table1_psoe_leaderboard.png", "In season: Play Speed over Expected (PSOE), shrunk for sample size"),
    ]
    for f, cap in slides:
        frames.append((figure_slide(FIG / f, cap), 7))
    frames.append((text_slide("How teams can use it",
                              ["Scouting tiebreaker when forties match and go routes differ by 0.5 yd/s or more.",
                               "Combine protocol: run the go route 3-4 times; one rep is noisy.",
                               "In season: track PSOE, shrunk toward zero."]), 8))
    frames.append((text_slide("Notebook and code",
                              ["kaggle.com/code/sridharsukumar/practice-like-you-play-bdb-2027",
                               "github.com/radhirsh/bdb-2027-practice-like-you-play"],
                              "Sridhar Sukumar · Senior AI Automation Engineer"), 6))

    n = 0
    for img, secs in frames:
        p = TMP / f"s{n:05d}.png"; img.save(p)
        for _ in range(max(1, round(secs * FPS)) - 1):
            n += 1; shutil.copy(p, TMP / f"s{n:05d}.png")
        n += 1
    OUT.mkdir(exist_ok=True)
    out = OUT / "practice_like_you_play.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(TMP / "s%05d.png"),
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-shortest",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", "-crf", "20", "-c:a", "aac", str(out)], check=True)
    shutil.rmtree(TMP)
    print(out, round(out.stat().st_size / 1e6, 1), "MB", round(n / FPS, 1), "s")


def figure_slide_img(img, caption):
    tmp = TMP / "_gif.png"; img.save(tmp)
    return figure_slide(tmp, caption)


if __name__ == "__main__":
    main()
