"""Industrial acquisition corruptions for robust one-class anomaly detection.

These transforms simulate common real-world camera problems: motion blur,
defocus, sensor noise, bad exposure, JPEG artifacts, perspective/tilt,
low resolution, vignetting, glare, color cast, and partial shadows.

The same functions are used in two places:
    1. Train-time augmentation (``random_acquisition_augment``).
    2. Test-time robustness benchmarking (``apply_corruption``).
"""
from __future__ import annotations

import io
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy.ndimage import convolve, rotate as nd_rotate


def _to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32)


def _to_image(array: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(array, 0.0, 255.0).astype(np.uint8))


def motion_blur(img: Image.Image, kernel_size: int = 9, angle: float = 0.0) -> Image.Image:
    """Simulate camera or object motion blur."""
    kernel_size = max(3, int(kernel_size) | 1)  # force odd size
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    kernel[center, :] = 1.0
    kernel = nd_rotate(kernel, angle, reshape=False, order=1)
    total = kernel.sum()
    if total > 0:
        kernel /= total

    array = _to_array(img)
    for channel in range(3):
        array[..., channel] = convolve(array[..., channel], kernel, mode="reflect")
    return _to_image(array)


def defocus_blur(img: Image.Image, radius: float = 2.0) -> Image.Image:
    """Simulate an out-of-focus lens."""
    return img.filter(ImageFilter.GaussianBlur(radius=float(radius)))


def gaussian_blur(img: Image.Image, sigma: float = 1.5) -> Image.Image:
    """Simulate mild optical or atmospheric blur."""
    return img.filter(ImageFilter.GaussianBlur(radius=float(sigma)))


def gaussian_noise(img: Image.Image, sigma: float = 10.0,
                   rng: Optional[np.random.RandomState] = None) -> Image.Image:
    """Simulate sensor / ISO noise."""
    rng = rng or np.random.RandomState(0)
    array = _to_array(img)
    noise = rng.normal(0.0, float(sigma), array.shape)
    return _to_image(array + noise)


def brightness(img: Image.Image, factor: float = 1.0) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(float(factor))


def contrast(img: Image.Image, factor: float = 1.0) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(float(factor))


def gamma(img: Image.Image, gamma_value: float = 1.0) -> Image.Image:
    """Non-linear exposure change (underexposed / overexposed capture)."""
    array = _to_array(img) / 255.0
    array = np.power(np.clip(array, 0.0, 1.0), float(gamma_value)) * 255.0
    return _to_image(array)


def jpeg_compression(img: Image.Image, quality: int = 50) -> Image.Image:
    """Simulate low-quality camera or transmission compression."""
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def _perspective_coeffs(destination, source):
    matrix = []
    for (x, y), (u, v) in zip(destination, source):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.asarray(matrix, dtype=np.float64)
    b = np.asarray(source, dtype=np.float64).reshape(8)
    return np.linalg.solve(a, b)


def perspective(img: Image.Image, distortion: float = 0.08,
                rng: Optional[np.random.RandomState] = None) -> Image.Image:
    """Simulate a camera that is not perpendicular to the inspected part."""
    rng = rng or np.random.RandomState(0)
    width, height = img.size
    d = float(distortion)
    destination = [
        (rng.uniform(0, d) * width, rng.uniform(0, d) * height),
        (width - rng.uniform(0, d) * width, rng.uniform(0, d) * height),
        (width - rng.uniform(0, d) * width, height - rng.uniform(0, d) * height),
        (rng.uniform(0, d) * width, height - rng.uniform(0, d) * height),
    ]
    source = [(0, 0), (width, 0), (width, height), (0, height)]
    try:
        coeffs = _perspective_coeffs(destination, source)
        return img.transform(
            (width, height), Image.PERSPECTIVE, coeffs, resample=Image.BICUBIC
        )
    except np.linalg.LinAlgError:
        return img


def small_rotation(img: Image.Image, angle: float = 5.0) -> Image.Image:
    """Simulate a part placed slightly off-angle."""
    return img.rotate(
        float(angle), resample=Image.BILINEAR, expand=False, fillcolor=0
    )


def translate(img: Image.Image, max_shift: float = 0.08,
              rng: Optional[np.random.RandomState] = None) -> Image.Image:
    """Simulate a part that is not perfectly centered."""
    rng = rng or np.random.RandomState(0)
    width, height = img.size
    dx = int(rng.uniform(-max_shift, max_shift) * width)
    dy = int(rng.uniform(-max_shift, max_shift) * height)
    return img.transform(
        img.size,
        Image.AFFINE,
        (1, 0, dx, 0, 1, dy),
        resample=Image.BILINEAR,
        fillcolor=0,
    )


def zoom_crop(img: Image.Image, zoom: float = 1.1) -> Image.Image:
    """Simulate a slightly tighter crop / digital zoom."""
    width, height = img.size
    new_w, new_h = max(1, int(width / zoom)), max(1, int(height / zoom))
    left, top = (width - new_w) // 2, (height - new_h) // 2
    return img.crop((left, top, left + new_w, top + new_h)).resize(
        (width, height), Image.BILINEAR
    )


def _mask_to_pil(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(
        ((np.asarray(mask) > 0.5).astype(np.uint8) * 255), mode="L"
    )


def _pil_to_mask(mask: Image.Image) -> np.ndarray:
    return (np.asarray(mask) > 127).astype(np.float32)


def rotate_pair(img: Image.Image, mask: np.ndarray, angle: float):
    """Rotate image and mask with the same parameters."""
    pil_mask = _mask_to_pil(mask)
    img = img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=0)
    pil_mask = pil_mask.rotate(angle, resample=Image.NEAREST, expand=False, fillcolor=0)
    return img, _pil_to_mask(pil_mask)


def translate_pair(img: Image.Image, mask: np.ndarray, dx: int, dy: int):
    """Translate image and mask with the same parameters."""
    pil_mask = _mask_to_pil(mask)
    img = img.transform(
        img.size, Image.AFFINE, (1, 0, dx, 0, 1, dy),
        resample=Image.BILINEAR, fillcolor=0,
    )
    pil_mask = pil_mask.transform(
        pil_mask.size, Image.AFFINE, (1, 0, dx, 0, 1, dy),
        resample=Image.NEAREST, fillcolor=0,
    )
    return img, _pil_to_mask(pil_mask)


def zoom_crop_pair(img: Image.Image, mask: np.ndarray, zoom: float):
    """Zoom/crop image and mask with the same parameters."""
    width, height = img.size
    new_w, new_h = max(1, int(width / zoom)), max(1, int(height / zoom))
    left, top = (width - new_w) // 2, (height - new_h) // 2
    pil_mask = _mask_to_pil(mask)
    img = img.crop((left, top, left + new_w, top + new_h)).resize(
        (width, height), Image.BILINEAR
    )
    pil_mask = pil_mask.crop((left, top, left + new_w, top + new_h)).resize(
        (width, height), Image.NEAREST
    )
    return img, _pil_to_mask(pil_mask)


def perspective_pair(img: Image.Image, mask: np.ndarray, coeffs):
    """Apply a perspective transform to image and mask with the same coefficients."""
    pil_mask = _mask_to_pil(mask)
    img = img.transform(img.size, Image.PERSPECTIVE, coeffs, resample=Image.BICUBIC)
    pil_mask = pil_mask.transform(
        pil_mask.size, Image.PERSPECTIVE, coeffs, resample=Image.NEAREST
    )
    return img, _pil_to_mask(pil_mask)


def downscale_upscale(img: Image.Image, scale: float = 0.6) -> Image.Image:
    """Simulate a low-resolution camera or heavy digital zoom."""
    width, height = img.size
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return img.resize(new_size, Image.BILINEAR).resize((width, height), Image.BILINEAR)


def vignetting(img: Image.Image, strength: float = 0.3) -> Image.Image:
    """Simulate lens fall-off (darker corners)."""
    array = _to_array(img)
    height, width = array.shape[:2]
    y, x = np.ogrid[:height, :width]
    cx, cy = width / 2.0, height / 2.0
    radius = np.sqrt(((x - cx) / cx) ** 2 + ((y - cy) / cy) ** 2)
    mask = np.clip(1.0 - float(strength) * radius ** 2, 0.0, 1.0)[..., None]
    return _to_image(array * mask)


def glare(img: Image.Image, strength: float = 0.3,
          rng: Optional[np.random.RandomState] = None) -> Image.Image:
    """Simulate specular glare / a bright light spot."""
    rng = rng or np.random.RandomState(0)
    array = _to_array(img)
    height, width = array.shape[:2]
    cx = rng.uniform(0.2, 0.8) * width
    cy = rng.uniform(0.2, 0.8) * height
    sigma = rng.uniform(0.1, 0.25) * max(width, height)
    y, x = np.ogrid[:height, :width]
    blob = np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma ** 2)))
    return _to_image(array + float(strength) * 255.0 * blob[..., None])


def color_cast(img: Image.Image, gains: Sequence[float] = (1.0, 1.0, 1.0)) -> Image.Image:
    """Simulate an incorrect white balance."""
    array = _to_array(img) * np.asarray(gains, dtype=np.float32)
    return _to_image(array)


def shadow(img: Image.Image, strength: float = 0.3,
           rng: Optional[np.random.RandomState] = None) -> Image.Image:
    """Simulate partial illumination / a shadow across the part."""
    rng = rng or np.random.RandomState(0)
    array = _to_array(img)
    height, width = array.shape[:2]
    angle = rng.uniform(0.0, 2.0 * np.pi)
    y, x = np.mgrid[:height, :width]
    projection = (x - width / 2.0) * np.cos(angle) + (y - height / 2.0) * np.sin(angle)
    projection = (projection - projection.min()) / (projection.max() - projection.min() + 1e-6)
    mask = 1.0 - float(strength) * projection
    return _to_image(array * mask[..., None])


# ---------------------------------------------------------------------------
# Named corruption registry
# ---------------------------------------------------------------------------
AVAILABLE_CORRUPTIONS = [
    "gaussian_blur",
    "motion_blur",
    "gaussian_noise",
    "perspective",
    "rotation",
    "translate",
    "zoom_crop",
    "brightness",
    "contrast",
    "gamma",
    "jpeg",
    "downscale",
    "vignetting",
    "glare",
    "color_cast",
    "shadow",
]


def apply_corruption(
    img: Image.Image,
    name: str,
    severity: float = 0.5,
    rng: Optional[np.random.RandomState] = None,
) -> Image.Image:
    """Apply a named corruption with severity in [0, 1]."""
    rng = rng or np.random.RandomState(0)
    s = float(np.clip(severity, 0.0, 1.0))

    if name == "gaussian_blur":
        return gaussian_blur(img, sigma=0.5 + 3.5 * s)
    if name == "motion_blur":
        return motion_blur(img, kernel_size=int(3 + 12 * s), angle=rng.uniform(0, 180))
    if name == "gaussian_noise":
        return gaussian_noise(img, sigma=2.0 + 18.0 * s, rng=rng)
    if name == "defocus_blur":
        return defocus_blur(img, radius=0.5 + 3.0 * s)
    if name == "perspective":
        return perspective(img, distortion=0.02 + 0.12 * s, rng=rng)
    if name == "rotation":
        return small_rotation(img, angle=rng.uniform(-12 * s, 12 * s))
    if name == "translate":
        return translate(img, max_shift=0.02 + 0.12 * s, rng=rng)
    if name == "zoom_crop":
        return zoom_crop(img, zoom=1.0 + 0.35 * s)
    if name == "brightness":
        return brightness(img, factor=rng.uniform(1.0 - 0.45 * s, 1.0 + 0.45 * s))
    if name == "contrast":
        return contrast(img, factor=rng.uniform(1.0 - 0.45 * s, 1.0 + 0.45 * s))
    if name == "gamma":
        return gamma(img, gamma_value=rng.uniform(1.0 - 0.6 * s, 1.0 + 0.6 * s))
    if name == "jpeg":
        return jpeg_compression(img, quality=int(rng.uniform(90 - 65 * s, 90)))
    if name == "downscale":
        return downscale_upscale(img, scale=rng.uniform(1.0 - 0.55 * s, 1.0))
    if name == "vignetting":
        return vignetting(img, strength=0.1 + 0.5 * s)
    if name == "glare":
        return glare(img, strength=0.1 + 0.5 * s, rng=rng)
    if name == "color_cast":
        gains = tuple(rng.uniform(1.0 - 0.2 * s, 1.0 + 0.2 * s, size=3))
        return color_cast(img, gains=gains)
    if name == "shadow":
        return shadow(img, strength=0.1 + 0.5 * s, rng=rng)

    raise ValueError(f"Unknown corruption: {name}")


# Registry names of the corruptions that move pixels. For these, a ground-truth
# mask must be transformed with exactly the same parameters (see
# ``apply_corruption_pair``); all other corruptions keep masks valid as they are.
GEOMETRIC_CORRUPTIONS = frozenset({"perspective", "rotation", "translate", "zoom_crop"})


def apply_corruption_pair(
    img: Image.Image,
    mask: np.ndarray,
    name: str,
    severity: float = 0.5,
    rng: Optional[np.random.RandomState] = None,
):
    """Apply a named corruption to an image *and* its ground-truth mask.

    The image output is identical to ``apply_corruption(img, name, severity, rng)``
    for an ``rng`` in the same state: the random parameters are drawn in the same
    order. Geometric corruptions transform the mask with the same parameters
    (nearest-neighbour, zero fill), so pixel-level metrics stay valid. For
    non-geometric corruptions the mask is returned unchanged.

    Returns ``(corrupted_image, mask)`` with the mask as a float32 {0, 1} array.
    """
    rng = rng or np.random.RandomState(0)
    s = float(np.clip(severity, 0.0, 1.0))
    mask = (np.asarray(mask) > 0.5).astype(np.float32)

    if name not in GEOMETRIC_CORRUPTIONS:
        return apply_corruption(img, name, severity, rng), mask

    if name == "perspective":
        width, height = img.size
        d = 0.02 + 0.12 * s
        destination = [
            (rng.uniform(0, d) * width, rng.uniform(0, d) * height),
            (width - rng.uniform(0, d) * width, rng.uniform(0, d) * height),
            (width - rng.uniform(0, d) * width, height - rng.uniform(0, d) * height),
            (rng.uniform(0, d) * width, height - rng.uniform(0, d) * height),
        ]
        source = [(0, 0), (width, 0), (width, height), (0, height)]
        try:
            coeffs = _perspective_coeffs(destination, source)
        except np.linalg.LinAlgError:
            return img, mask
        return perspective_pair(img, mask, coeffs)
    if name == "rotation":
        return rotate_pair(img, mask, float(rng.uniform(-12 * s, 12 * s)))
    if name == "translate":
        width, height = img.size
        max_shift = 0.02 + 0.12 * s
        dx = int(rng.uniform(-max_shift, max_shift) * width)
        dy = int(rng.uniform(-max_shift, max_shift) * height)
        return translate_pair(img, mask, dx, dy)
    # zoom_crop
    return zoom_crop_pair(img, mask, 1.0 + 0.35 * s)


def random_acquisition_augment(
    img: Image.Image,
    rng: np.random.RandomState,
    strength: float = 0.5,
    max_corruptions: int = 3,
) -> Image.Image:
    """Apply 1..max_corruptions random industrial acquisition defects."""
    count = int(rng.randint(1, max_corruptions + 1))
    names = rng.choice(AVAILABLE_CORRUPTIONS, size=count, replace=False)
    for name in names:
        img = apply_corruption(img, str(name), severity=strength, rng=rng)
    return img
