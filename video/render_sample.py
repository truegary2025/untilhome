"""UntilHome demo sample (first ~40s): sticker-explainer + kinetic type.
PIL frame renderer piped to ffmpeg. 1920x1080 30fps.
"""
import json, math, os, subprocess, sys
from PIL import Image, ImageDraw, ImageFont, ImageFilter

BASE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.join(BASE, "..", "site")
W, H, FPS = 1920, 1080, 30
SAND = (230, 219, 199); SAND2 = (222, 208, 182)
COBALT = (6, 43, 138); INK = (28, 32, 48); WHITE = (255, 255, 255)
CREAM = (250, 246, 238); MUTED = (96, 92, 82); RED = (179, 38, 30)

BESLEY = os.path.join(BASE, "assets/Besley.ttf")
SANS = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
SANSB = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
SANSSB = "/usr/share/fonts/truetype/noto/NotoSans-SemiBold.ttf"
_fonts = {}
def font(path, size):
    k = (path, size)
    if k not in _fonts:
        f = ImageFont.truetype(path, size)
        if path == BESLEY:
            try: f.set_variation_by_axes([700])
            except Exception: pass
        _fonts[k] = f
    return _fonts[k]

pets = json.load(open(os.path.join(SITE, "pets.json")))
vo = json.load(open(os.path.join(BASE, "assets/vo/meta.json")))
GAP, SPEED = 0.15, 1.06
starts, t = [], 0.4
for m in vo:
    starts.append(t); t += m["dur"] / SPEED + GAP
VO_END = t
CLOSE = 3.0
TOTAL = VO_END + CLOSE
print("vo_end", round(VO_END, 2), "total", round(TOTAL, 2), "starts", [round(s,2) for s in starts])

DISPLAY_SUBS = [
    "Some pets are adopted in days.",
    "Others wait months — older, shy, or simply photographed badly.",
    "In PetFinder.my's data, half of all pets wait a month or more.",
    "And the ones who wait longest are the least likely to be funded.",
    "UntilHome turns a one-off donation into a fostering relationship.",
    "For RM15 a month, you foster one specific pet from afar —",
    "and stay with them, with photo and health updates, until they're home.",
    "Then your sponsorship rolls over to the next pet still waiting.",
]

def clamp01(x): return max(0.0, min(1.0, x))
def ease(x): x = clamp01(x); return 1 - (1 - x) ** 3
def pop(x):  # overshoot
    x = clamp01(x); c = 1.70158
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2
def lerp(a, b, x): return a + (b - a) * x

def rounded(im, rad):
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, im.size[0]-1, im.size[1]-1], rad, fill=255)
    out = Image.new("RGBA", im.size, (0, 0, 0, 0)); out.paste(im, (0, 0), mask)
    return out

def make_sticker(pet, w, h):
    """Photo with thick white sticker border + name/risk chip. Returns RGBA."""
    src = Image.open(os.path.join(SITE, pet["photo"])).convert("RGB")
    # center crop to w:h
    tw, th = w - 28, h - 28
    scale = max(tw / src.width, th / src.height)
    src = src.resize((int(src.width * scale) + 1, int(src.height * scale) + 1), Image.LANCZOS)
    x = (src.width - tw) // 2; y = (src.height - th) // 2
    src = src.crop((x, y, x + tw, y + th))
    card = Image.new("RGBA", (w, h), WHITE + (255,))
    card.alpha_composite(rounded(src, 26), (14, 14))
    card = rounded(card, 38)
    d = ImageDraw.Draw(card)
    # name tag bottom-left
    label = pet["name"]
    f = font(SANSB, max(22, w // 16))
    twd = d.textlength(label, font=f)
    d.rounded_rectangle([26, h - 88, 26 + twd + 36, h - 30], 29, fill=COBALT + (255,))
    d.text((44, h - 88 + (58 - f.size) / 2 - 2), label, font=f, fill=WHITE)
    return card

STICK = {}
def sticker(idx, w, h):
    k = (idx, w, h)
    if k not in STICK: STICK[k] = make_sticker(pets[idx], w, h)
    return STICK[k]

def paste_rot(base, im, cx, cy, angle=0, scale=1.0, alpha=1.0):
    if scale != 1.0:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
    if alpha < 1.0:
        a = im.split()[3].point(lambda v: int(v * alpha)); im = im.copy(); im.putalpha(a)
    # shadow
    sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
    sh.paste((30, 30, 60, int(90 * alpha)), (0, 0), im.split()[3])
    sh = sh.filter(ImageFilter.GaussianBlur(14))
    for layer, dx, dy in [(sh, 10, 16), (im, 0, 0)]:
        r = layer.rotate(angle, expand=True, resample=Image.BICUBIC) if angle else layer
        base.alpha_composite(r, (int(cx - r.width / 2 + dx), int(cy - r.height / 2 + dy)))

def bg_canvas(t):
    im = Image.new("RGBA", (W, H), SAND + (255,))
    d = ImageDraw.Draw(im)
    # dotted grid, slow drift (camera pan feel)
    ox = int(-(t * 6) % 64); oy = int(-(t * 3) % 64)
    for gx in range(ox, W, 64):
        for gy in range(oy, H, 64):
            d.ellipse([gx-3, gy-3, gx+3, gy+3], fill=SAND2 + (255,))
    return im

def wrap(d, text, f, maxw):
    words, lines, cur = text.split(), [], ""
    for wd in words:
        if d.textlength(cur + " " + wd, font=f) <= maxw: cur = (cur + " " + wd).strip()
        else: lines.append(cur); cur = wd
    if cur: lines.append(cur)
    return lines

def kinetic(d, text, x, y, size, t, t0, color=INK, maxw=820, lh=1.12, align="left"):
    """Words stagger in with rise+fade. Returns bottom y."""
    f = font(BESLEY, size)
    lines = wrap(d, text, f, maxw)
    wi = 0
    for li, line in enumerate(lines):
        lw = d.textlength(line, font=f)
        cx = x if align == "left" else x - lw / 2
        for wd in line.split():
            p = ease((t - t0 - wi * 0.09) / 0.45)
            if p > 0:
                col = color + (int(255 * p),) if len(color) == 3 else color
                d.text((cx, y + li * size * lh + (1 - p) * 36), wd, font=f, fill=col)
            cx += d.textlength(wd + " ", font=f); wi += 1
    return y + len(lines) * size * lh

def chip(d, cx, cy, text, t, t0, bg=COBALT, fg=WHITE, size=34):
    p = pop((t - t0) / 0.5)
    if p <= 0: return
    f = font(SANSB, size); tw = d.textlength(text, font=f)
    w2, h2 = (tw + 56) * p / 2, 34 * p
    d.rounded_rectangle([cx - w2, cy - h2, cx + w2, cy + h2], h2, fill=bg + (255,))
    if p > 0.7: d.text((cx - tw / 2, cy - size * 0.62), text, font=f, fill=fg)

def card(d, x, y, w, h, t, t0, fill=CREAM):
    p = pop((t - t0) / 0.55)
    if p <= 0: return 0
    cx, cy = x + w / 2, y + h / 2
    w2, h2 = w * p / 2, h * p / 2
    d.rounded_rectangle([cx - w2 + 8, cy - h2 + 12, cx + w2 + 8, cy + h2 + 12], 34, fill=(30, 30, 60, 60))
    d.rounded_rectangle([cx - w2, cy - h2, cx + w2, cy + h2], 34, fill=fill + (255,),
                        outline=WHITE + (255,), width=8)
    return p

def subtitle(d, t):
    for i, s in enumerate(starts):
        if s <= t < s + vo[i]["dur"] / SPEED + GAP:
            text = DISPLAY_SUBS[i]
            f = font(SANSSB, 40)
            lines = wrap(d, text, f, 1500)
            th = len(lines) * 52 + 28
            tw = max(d.textlength(l, font=f) for l in lines) + 64
            x0, y0 = (W - tw) / 2, H - th - 36
            d.rounded_rectangle([x0, y0, x0 + tw, y0 + th], 24, fill=(10, 18, 48, 225))
            for li, l in enumerate(lines):
                d.text(((W - d.textlength(l, font=f)) / 2, y0 + 14 + li * 52), l, font=f, fill=WHITE)
            return

def scene(t):
    s = starts
    if t >= VO_END:  # closing cobalt kinetic type
        im = Image.new("RGBA", (W, H), COBALT + (255,))
        d = ImageDraw.Draw(im)
        p = ease((t - VO_END) / 0.5)
        kinetic(d, "You can't adopt them all.", W/2, 300, 88, t, VO_END + 0.1, WHITE, 1600, align="center")
        kinetic(d, "You can stay until they're home.", W/2, 430, 84, t, VO_END + 0.9, (255, 214, 120), 1700, align="center")
        if t > VO_END + 1.9:
            f = font(SANSB, 44); txt = "UntilHome"
            a = int(255 * ease((t - VO_END - 1.9) / 0.5))
            d.text(((W - d.textlength(txt, font=f)) / 2, 760), txt, font=f, fill=WHITE + (a,))
        return im

    im = bg_canvas(t); d = ImageDraw.Draw(im)
    # header brand
    f = font(SANSB, 36); d.text((64, 48), "UntilHome", font=f, fill=COBALT)
    d.text((64 + d.textlength("UntilHome ", font=f), 48), "· foster from afar", font=font(SANS, 36), fill=MUTED)

    if t < s[2]:  # hook: Bb Girl + others appear
        big = sticker(0, 640, 760)
        sc = pop((t - 0.15) / 0.7)
        drift = math.sin(t * 0.7) * 8
        paste_rot(im, big, 1380, 540 + drift, angle=-2.5, scale=max(0.01, sc) * (1 + 0.02 * t))
        kinetic(d, "Some pets are adopted in days.", 110, 270, 88, t, s[0] + 0.1, INK, 900)
        if t >= s[1]:
            kinetic(d, "Others wait months.", 110, 510, 84, t, s[1] + 0.1, COBALT, 1000)
            for i, (idx, cx, cy, ang) in enumerate([(1, 300, 825, -5), (2, 640, 840, 4), (3, 980, 825, -3)]):
                p = pop((t - s[1] - 0.5 - i * 0.35) / 0.6)
                if p > 0: paste_rot(im, sticker(idx, 260, 310), cx, cy, angle=ang, scale=max(0.01, p))
        chip(d, 1380, 150, "Bb Girl · wait-risk 93%", t, s[0] + 1.2)
    elif t < s[4]:  # data + least funded
        kinetic(d, "Half of all pets wait a month or more.", 110, 150, 80, t, s[2] + 0.1, INK, 1200)
        if card(d, 110, 430, 1050, 300, t, s[2] + 0.6) > 0.8:
            f = font(BESLEY, 140); d.text((170, 455), "50%", font=f, fill=COBALT)
            d.text((560, 510), "wait 31+ days", font=font(SANSB, 54), fill=INK)
            d.text((560, 585), "PetFinder.my data · 14,993 profiles", font=font(SANS, 34), fill=MUTED)
            bw = 900 * ease((t - s[2] - 1.0) / 1.2)
            d.rounded_rectangle([170, 665, 1070, 697], 16, fill=SAND2 + (255,))
            if bw > 32: d.rounded_rectangle([170, 665, 170 + bw * 0.5, 697], 16, fill=COBALT + (255,))
        paste_rot(im, sticker(0, 520, 620), 1500, 520, angle=2.5,
                  scale=max(0.01, pop((t - s[2] - 0.3) / 0.6)))
        if t >= s[3]:
            kinetic(d, "The longest wait gets funded last.", 110, 810, 68, t, s[3] + 0.1, RED, 1350)
            chip(d, 1580, 875, "least likely to be funded", t, s[3] + 0.8, bg=RED, size=30)
    elif t < s[5]:  # concept
        kinetic(d, "Not a one-off donation.", 110, 185, 88, t, s[4] + 0.1, INK, 1400)
        kinetic(d, "A fostering relationship.", 110, 300, 88, t, s[4] + 1.6, COBALT, 1400)
        for i, (idx, cx, ang) in enumerate([(4, 420, -4), (5, 820, 3), (6, 1220, -3), (7, 1620, 4)]):
            p = pop((t - s[4] - 0.4 - i * 0.3) / 0.6)
            if p > 0: paste_rot(im, sticker(idx, 330, 400), cx, 735, angle=ang, scale=max(0.01, p))
    elif t < s[7]:  # RM15 + updates
        paste_rot(im, sticker(0, 560, 670), 460, 550, angle=-2,
                  scale=max(0.01, pop((t - s[5]) / 0.6)))
        if card(d, 860, 190, 900, 300, t, s[5] + 0.4) > 0.8:
            d.text((930, 215), "RM15", font=font(BESLEY, 150), fill=COBALT)
            d.text((1445, 300), "/ month", font=font(SANSB, 54), fill=INK)
            d.text((935, 405), "foster one specific pet, from afar", font=font(SANS, 38), fill=MUTED)
        updates = [("Photo update", "week 2 · eating well"), ("Health update", "vaccinated, dewormed"),
                   ("Milestone", "first tail wag on camera")]
        for i, (a, b) in enumerate(updates):
            tt = s[6] + i * 1.1
            if card(d, 860, 540 + i * 150, 900, 128, t, tt) > 0.8:
                d.ellipse([915, 585 + i * 150, 955, 625 + i * 150], fill=COBALT + (255,))
                d.text((985, 572 + i * 150), a, font=font(SANSB, 42), fill=INK)
                d.text((985, 622 + i * 150), b, font=font(SANS, 34), fill=MUTED)
    else:  # rollover
        kinetic(d, "Adopted? Your sponsorship rolls on.", 110, 170, 80, t, s[7] + 0.1, INK, 1700)
        paste_rot(im, sticker(0, 480, 580), 480, 620, angle=-3, scale=max(0.01, pop((t - s[7]) / 0.6)))
        chip(d, 480, 330, "Bb Girl · ADOPTED", t, s[7] + 1.0, bg=(28, 107, 58))
        p = ease((t - s[7] - 1.4) / 0.8)
        if p > 0:
            x0, x1, cy = 780, 780 + 330 * p, 620
            d.line([x0, cy, x1, cy], fill=COBALT + (255,), width=16)
            d.polygon([(x1, cy - 34), (x1 + 56, cy), (x1, cy + 34)], fill=COBALT + (255,))
        paste_rot(im, sticker(1, 480, 580), 1440, 620, angle=3,
                  scale=max(0.01, pop((t - s[7] - 1.8) / 0.6)))
        chip(d, 1440, 330, "next pet still waiting", t, s[7] + 2.4)

    d = ImageDraw.Draw(im)
    subtitle(d, t)
    return im

def main():
    out = os.path.join(BASE, "untilhome-sample-40s-raw.mp4")
    frames = int(TOTAL * FPS)
    cmd = ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "18", "-pix_fmt", "yuv420p", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for i in range(frames):
        im = scene(i / FPS).convert("RGBA")
        proc.stdin.write(im.tobytes())
        if i % 150 == 0: print(i, "/", frames, flush=True)
    proc.stdin.close(); proc.wait()
    print("done", out)
    json.dump({"starts": starts, "vo_end": VO_END, "total": TOTAL, "speed": SPEED, "gap": GAP},
              open(os.path.join(BASE, "assets/timeline.json"), "w"))

if __name__ == "__main__":
    main()
