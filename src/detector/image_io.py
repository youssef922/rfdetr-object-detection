"""Load images from bytes, base64 or URL, and encode crops."""

from __future__ import annotations

import base64
import binascii
import ipaddress
import socket
from io import BytesIO
from urllib.parse import urlparse

import requests
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_DOWNLOAD_BYTES = 15 * 1024 * 1024


class ImageLoadError(ValueError):
    """Raised when an input cannot be turned into an RGB image."""


def from_bytes(data: bytes, max_side: int = 2048) -> Image.Image:
    try:
        image = Image.open(BytesIO(data))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageLoadError("The file is not a readable image") from exc
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side))
    return image


def from_base64(value: str, max_side: int = 2048) -> Image.Image:
    if value.startswith("data:") and "," in value:
        value = value.split(",", 1)[1]
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageLoadError("Invalid base64 string") from exc
    return from_bytes(data, max_side)


def _is_public_host(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    return True


def from_url(url: str, max_side: int = 2048, timeout: float = 10.0) -> Image.Image:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ImageLoadError("Only http(s) URLs are accepted")
    if not _is_public_host(parsed.hostname):
        raise ImageLoadError("URL host is not reachable or not public")
    try:
        with requests.get(url, timeout=timeout, stream=True) as response:
            response.raise_for_status()
            chunks, size = [], 0
            for chunk in response.iter_content(64 * 1024):
                size += len(chunk)
                if size > MAX_DOWNLOAD_BYTES:
                    raise ImageLoadError("Image is larger than 15 MB")
                chunks.append(chunk)
    except requests.RequestException as exc:
        raise ImageLoadError(f"Could not download image: {exc.__class__.__name__}") from exc
    return from_bytes(b"".join(chunks), max_side)


def to_base64_jpeg(image: Image.Image, quality: int = 85) -> str:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
