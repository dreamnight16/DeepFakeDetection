"""Describe visible differences at known crop coordinates without guessing forgery mechanisms."""
import numpy as np
from PIL import Image, ImageFilter

REGIONS = tuple(a+b for a in ("上","中","下") for b in ("左","中","右"))


def fields(image):
    # Compare equivalent relative locations in the central 72% of each detector input.
    rgb = np.asarray(image.convert("RGB").resize((200,200),Image.Resampling.BILINEAR),dtype=float)[28:172,28:172]
    y = np.asarray(Image.fromarray(rgb.astype("uint8")).convert("L"))
    low = np.asarray(Image.fromarray(y).filter(ImageFilter.GaussianBlur(1.6)),dtype=float)
    return rgb, y.astype(float), np.abs(y-low)


def grid(x):
    return x.reshape(3,48,3,48).mean(axis=(1,3))


def describe(image, other=None, reference=None):
    rgb,y,detail = fields(image)
    values = grid(y)
    brightest = int(values.argmax())
    darkest = int(values.argmin())
    if values.max()-values.min() >= 32:
        notes = [f"主帧中央区域的明暗分布不均，{REGIONS[brightest]}格最亮，{REGIONS[darkest]}格最暗。"]
    else:
        notes = ["主帧中央区域的光照较均匀，九个区域的平均明暗接近。"]
    if other is not None:
        _,y2,detail2 = fields(other)
        magnitude = float(np.median(y) - np.median(y2))
        if abs(magnitude) >= 16:
            direction = "亮" if magnitude > 0 else "暗"
            notes.append(f"与同视频对照帧相比，主帧中央区域整体偏{direction}。")
        a, b = grid(detail), grid(detail2)
        delta = a-b
        pos = int(np.abs(delta).argmax())
        if abs(delta.flat[pos]) >= 2 and (max(a.flat[pos], b.flat[pos])+1)/(min(a.flat[pos], b.flat[pos])+1) >= 1.4:
            direction = "更明显" if delta.flat[pos]>0 else "较弱"
            notes.append(f"两帧的细小明暗纹理在{REGIONS[pos]}格变化最明显，主帧这里的局部明暗起伏{direction}。")
    if reference is not None and reference.size == image.size:
        ref,_,_ = fields(reference)
        diff = grid(np.abs(rgb-ref).mean(axis=2))
        loc = int(diff.argmax())
        if diff.max() < 3:
            notes.append("与配对真帧并排比较时，中央各区的平均像素差都很小，可打开原尺寸局部查看。")
        elif diff.max() >= 1.5 * (np.mean(diff)+1):
            notes.append(f"与配对真帧的色彩或亮度差异在{REGIONS[loc]}格最集中，可在两张原图核对轮廓是否对齐。")
        else:
            notes.append("成对图像的像素差异分布在多个区域，并非集中在单一局部。")
    return notes
