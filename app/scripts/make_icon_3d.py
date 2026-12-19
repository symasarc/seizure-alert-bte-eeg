import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from make_icon import SIZE, SS, S, bez, sc, circle, wave_mask, down

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "images" / "icon_variants"
BG = (0xF6, 0xFB, 0xFF, 255)
INK = (0x1D, 0x2D, 0x50)
WAVE = (0x2C, 0x6A, 0xC4)
IMG = ROOT / "assets" / "images"

VARIANTS = {
    "red": {"light": (0xF0, 0x6A, 0x6A), "base": (0xD6, 0x45, 0x45), "dark": (0xA8, 0x2E, 0x2E)},
    "blue": {"light": (0x4F, 0x8B, 0xE0), "base": (0x2C, 0x6A, 0xC4), "dark": (0x1D, 0x4E, 0x96)},
}


def blank():
    return Image.new("L", (S, S), 0)


def parts():
    cx = 512
    right = bez((cx + 185, 420), (cx + 185, 480), (cx + 182, 530), (cx + 178, 570))
    right += bez((cx + 178, 570), (cx + 172, 610), (cx + 215, 625), (cx + 240, 640))[1:]
    left = [(2 * cx - x, y) for x, y in right]
    body = blank()
    d = ImageDraw.Draw(body)
    d.polygon(sc(left + right[::-1]), fill=255)
    circle(d, (cx, 420), 185)
    rim = blank()
    ImageDraw.Draw(rim).rounded_rectangle([(cx - 262) * SS, 628 * SS, (cx + 262) * SS, 672 * SS], radius=22 * SS, fill=255)
    knob = blank()
    circle(ImageDraw.Draw(knob), (cx, 222), 30)
    clap = blank()
    circle(ImageDraw.Draw(clap), (cx, 716), 40)
    return body, rim, knob, clap


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return np.array(a, np.float32) * (1 - t[..., None]) + np.array(b, np.float32) * t[..., None]


def shade_body(mask, pal, X, Y, y_top, y_bot, cxl=512, hw=265):
    u = (X - cxl) / hw
    v = (Y - y_top) / (y_bot - y_top)
    t = 0.10 + 0.50 * np.clip(v, 0, 1) + 0.55 * smooth((u + 0.45) / 1.45) - 0.15
    m = np.asarray(mask.filter(ImageFilter.GaussianBlur(38 * SS / 4)), np.float32) / 255
    t += 0.35 * (1 - smooth(m / 0.9)) * (0.4 + 0.6 * smooth((u + 1) / 2))
    t = np.clip(t, 0, 1)
    half = t < 0.5
    col = np.where(half[..., None], lerp(pal["light"], pal["base"], np.clip(t * 2, 0, 1)),
                   lerp(pal["base"], pal["dark"], np.clip(t * 2 - 1, 0, 1)))
    return col


def spec(X, Y, cx, cy, sx, sy, a):
    return a * np.exp(-(((X - cx) / sx) ** 2 + ((Y - cy) / sy) ** 2))


def layer(col, mask):
    img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    img.putalpha(mask)
    return img


def shadow(mask, dy, blur, alpha, color):
    sh = Image.new("L", (S, S), 0)
    sh.paste(mask, (0, dy * SS))
    sh = sh.filter(ImageFilter.GaussianBlur(blur * SS)).point(lambda p: int(p * alpha))
    img = Image.new("RGBA", (S, S), color + (0,))
    img.putalpha(sh)
    return img


def build_fg(pal, wave_color=(255, 255, 255)):
    body, rim, knob, clap = parts()
    ys, xs = np.mgrid[0:S, 0:S].astype(np.float32)
    X, Y = xs / SS, ys / SS
    full = body
    from PIL import ImageChops
    for p in (rim, knob, clap):
        full = ImageChops.lighter(full, p)

    fg = shadow(full, 20, 16, 0.38, INK)

    bcol = shade_body(body, pal, X, Y, 230, 640)
    bcol = bcol + spec(X, Y, 430, 360, 34, 85, 95)[..., None] * 1.0
    bcol = bcol + spec(X, Y, 395, 470, 14, 70, 40)[..., None]
    under = smooth((Y - 590) / 45) * (1 - smooth((Y - 640) / 10))
    bcol = bcol * (1 - 0.28 * under[..., None])
    fg.alpha_composite(layer(bcol, body))

    rcol = lerp(pal["light"], pal["dark"], np.clip((Y - 628) / 44, 0, 1) * 0.9 + 0.05 + 0.25 * smooth((X - 512) / 262))
    rcol = np.where(((Y - 628) < 5)[..., None], rcol + 55, rcol)
    rsh = shadow(rim, 8, 6, 0.35, INK)
    fg.alpha_composite(rsh)
    fg.alpha_composite(layer(rcol, rim))

    for m, (cx, cy, r) in ((knob, (512, 222, 30)), (clap, (512, 716, 40))):
        d2 = np.sqrt((X - (cx - 0.35 * r)) ** 2 + (Y - (cy - 0.4 * r)) ** 2) / (1.5 * r)
        t = np.clip(d2, 0, 1) ** 1.2
        col = lerp(pal["light"], pal["dark"], t)
        col = col + spec(X, Y, cx - 0.35 * r, cy - 0.4 * r, 0.3 * r, 0.25 * r, 110)[..., None]
        fg.alpha_composite(layer(col, m))

    w = wave_mask()
    fg.alpha_composite(shadow(w, 7, 5, 0.5, INK))
    white = Image.new("RGBA", (S, S), wave_color + (0,))
    white.putalpha(w)
    fg.alpha_composite(white)
    return down(fg)


def main():
    tiles = []
    for name, pal in VARIANTS.items():
        fg = build_fg(pal)
        d = OUT / name
        d.mkdir(parents=True, exist_ok=True)
        icon = Image.new("RGBA", (SIZE, SIZE), BG)
        icon.alpha_composite(fg)
        icon.convert("RGB").save(d / "icon.png")
        fg.save(d / "android-icon-foreground.png")
        (d / "background_color.txt").write_text("#F6FBFF\n")
        tiles.append(icon)
    if len(sys.argv) > 1:
        t = 256
        pad = 24
        sheet = Image.new("RGB", (pad + 4 * (t + pad), t + 2 * pad + 20), (200, 200, 205))
        font = ImageFont.load_default(18)
        dr = ImageDraw.Draw(sheet)
        mask = Image.new("L", (SIZE, SIZE), 0)
        ImageDraw.Draw(mask).ellipse([0, 0, SIZE - 1, SIZE - 1], fill=255)
        for i, ic in enumerate(tiles):
            sq = ic.resize((t, t), Image.LANCZOS).convert("RGB")
            ci = ic.copy()
            ci.putalpha(mask)
            ci = ci.resize((t, t), Image.LANCZOS)
            x = pad + 2 * i * (t + pad)
            sheet.paste(sq, (x, pad + 20))
            sheet.paste(ci, (x + t + pad, pad + 20), ci)
            dr.text((x, 8), "AB"[i] + " - square", fill=(30, 30, 30), font=font)
            dr.text((x + t + pad, 8), "AB"[i] + " - adaptive (circle)", fill=(30, 30, 30), font=font)
        sheet.save(sys.argv[1])


def final(preview):
    fg = build_fg(VARIANTS["red"], WAVE)
    icon = Image.new("RGBA", (SIZE, SIZE), BG)
    icon.alpha_composite(fg)
    icon.convert("RGB").save(IMG / "icon.png")
    fg.save(IMG / "android-icon-foreground.png")
    fg.save(IMG / "splash-icon.png")
    icon.resize((48, 48), Image.LANCZOS).convert("RGB").save(IMG / "favicon.png")
    t, pad = 256, 24
    sheet = Image.new("RGB", (pad + 3 * (t + pad), t + 2 * pad), (200, 200, 205))
    mask = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(mask).ellipse([0, 0, SIZE - 1, SIZE - 1], fill=255)
    ci = icon.copy()
    ci.putalpha(mask)
    ci = ci.resize((t, t), Image.LANCZOS)
    mono = Image.open(IMG / "android-icon-monochrome.png").convert("RGBA")
    dark = Image.new("RGBA", (SIZE, SIZE), (30, 32, 38, 255))
    dark.alpha_composite(mono)
    sheet.paste(icon.resize((t, t), Image.LANCZOS).convert("RGB"), (pad, pad))
    sheet.paste(ci, (2 * pad + t, pad), ci)
    sheet.paste(dark.resize((t, t), Image.LANCZOS).convert("RGB"), (3 * pad + 2 * t, pad))
    sheet.save(preview)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--final":
        final(sys.argv[2])
    else:
        main()
