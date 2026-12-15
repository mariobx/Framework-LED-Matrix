from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont

from framework_led_matrix.core.led_commands import (
    HEIGHT,
    WIDTH,
    draw_matrix_on_board,
    log,
)

DEFAULT_FONT_PATH = "/usr/share/fonts/TTF/DejaVuSansMono.ttf"

_FALLBACK_FONT_PATHS: Tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/Library/Fonts/Courier New.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "DejaVuSansMono.ttf",
)


def _load_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a cross-platform monospace TrueType font, falling back to PIL's default font."""
    size = max(1, int(font_size))
    candidates = [DEFAULT_FONT_PATH] + [
        path for path in _FALLBACK_FONT_PATHS if path != DEFAULT_FONT_PATH
    ]
    for path in candidates:
        try:
            font = ImageFont.truetype(path, size)
            log(f"_load_font: loaded truetype font '{path}' at size {size}")
            return font
        except OSError:
            continue
    log("_load_font: fallback to default font")
    return ImageFont.load_default()


def _is_resizable_font(font: ImageFont.FreeTypeFont | ImageFont.ImageFont) -> bool:
    """Return True when ``font`` is a scalable TrueType font loaded from a path."""
    if not isinstance(font, ImageFont.FreeTypeFont):
        return False
    # Pillow >= 10 returns a fixed-size FreeTypeFont backed by BytesIO for load_default()
    return isinstance(getattr(font, "path", None), str)


def _measure_text(
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    text: str,
) -> Tuple[int, int, int, int]:
    """Return ``(x0, y0, width, height)`` bounding metrics for ``text``."""
    try:
        x0, y0, x1, y1 = font.getbbox(text)
        return int(x0), int(y0), max(0, int(x1 - x0)), max(0, int(y1 - y0))
    except AttributeError:
        text_width, text_height = font.getsize(text)  # type: ignore[attr-defined]
        return 0, 0, max(0, int(text_width)), max(0, int(text_height))


def get_font_size(word_length: int) -> int:
    """Get an appropriate font size for rendering a word vertically on the 34x9 matrix.

    Constraints:
    1. Font height must be <= 9 (the matrix width).
    2. Total word length (as pixels) must be <= 34 (the matrix height).
    """
    SIZE_MAP = {
        2: 10,
        3: 10,
        4: 10,
        5: 9,
        6: 8,
        7: 7,
        8: 7,
        9: 6,
        10: 5,
        11: 5,
        12: 5,
        13: 5,
        14: 5,
    }

    if word_length < 2:
        return 10
    if word_length > 14:
        return 4

    return SIZE_MAP.get(word_length, 4)


def get_matrix_from_text_vertical(
    text: str,
    font_size: int | None = None,
    row_offset: int = 0,
) -> List[List[int]]:
    log(
        f"get_matrix_from_text_vertical: rendering '{text}' "
        f"requested_size={font_size} row_offset={row_offset}"
    )
    matrix = [[0] * WIDTH for _ in range(HEIGHT)]
    if not text or not text.strip():
        log("get_matrix_from_text_vertical: empty or whitespace-only text")
        return matrix

    if font_size is None:
        font_size = get_font_size(len(text))
        log(
            f"get_matrix_from_text_vertical: computed font_size={font_size} "
            f"using get_font_size(len(text)={len(text)})"
        )
    font_size = max(1, int(font_size))

    font = _load_font(font_size)
    x0, y0, text_width, text_height = _measure_text(font, text)

    # text width must be <= HEIGHT - row_offset, text height <= WIDTH
    max_width = max(0, HEIGHT - row_offset)
    while (
        (text_height > WIDTH or text_width > max_width)
        and font_size > 1
        and _is_resizable_font(font)
    ):
        font_size -= 1
        font = _load_font(font_size)
        x0, y0, text_width, text_height = _measure_text(font, text)

    if text_width <= 0 or text_height <= 0:
        log("get_matrix_from_text_vertical: zero-sized text bbox")
        return matrix

    log(
        f"get_matrix_from_text_vertical: final font_size={font_size} "
        f"bbox_w={text_width} bbox_h={text_height}"
    )
    temp_image = Image.new("1", (text_width, text_height), 0)
    draw = ImageDraw.Draw(temp_image)
    draw.text((-x0, -y0), text, font=font, fill=1)

    col_offset = (WIDTH - text_height) // 2
    pixels_mapped = 0

    for x in range(text_width):
        for y in range(text_height):
            matrix_row = (text_width - 1 - x) + row_offset
            matrix_col = col_offset + y

            if not (0 <= matrix_row < HEIGHT and 0 <= matrix_col < WIDTH):
                continue

            matrix[matrix_row][matrix_col] = 1 if temp_image.getpixel((x, y)) else 0
            pixels_mapped += 1

    log(f"get_matrix_from_text_vertical: mapped {pixels_mapped} pixels to matrix")
    return matrix


def get_matrix_from_text_horizontal(
    text: str,
    font_size: int | None = None,
    x_offset: int = 0,
    y_offset: int = 0,
) -> List[List[int]]:
    log(
        f"get_matrix_from_text_horizontal: rendering '{text}' "
        f"requested_size={font_size} x_offset={x_offset} y_offset={y_offset}"
    )
    matrix = [[0] * WIDTH for _ in range(HEIGHT)]
    if not text or not text.strip():
        log("get_matrix_from_text_horizontal: empty or whitespace-only text")
        return matrix

    if font_size is None:
        font_size = get_font_size(len(text))
        log(
            f"get_matrix_from_text_horizontal: computed font_size={font_size} "
            f"using get_font_size(len(text)={len(text)})"
        )
    font_size = max(1, int(font_size))

    font = _load_font(font_size)
    x0, y0, text_width, text_height = _measure_text(font, text)

    # If text height is too tall for the matrix, reduce font_size until it fits
    while text_height > HEIGHT and font_size > 1 and _is_resizable_font(font):
        font_size -= 1
        font = _load_font(font_size)
        x0, y0, text_width, text_height = _measure_text(font, text)

    if text_width <= 0 or text_height <= 0:
        log("get_matrix_from_text_horizontal: zero-sized text bbox")
        return matrix

    log(
        f"get_matrix_from_text_horizontal: final font_size={font_size} "
        f"bbox_w={text_width} bbox_h={text_height}"
    )
    temp_image = Image.new("1", (text_width, text_height), 0)
    draw = ImageDraw.Draw(temp_image)
    draw.text((-x0, -y0), text, font=font, fill=1)

    effective_y_offset = (HEIGHT - text_height) // 2 if y_offset == 0 else y_offset

    pixels_mapped = 0
    for matrix_col in range(WIDTH):
        for matrix_row in range(HEIGHT):
            source_x = matrix_col + x_offset
            source_y = matrix_row - effective_y_offset

            if not (0 <= source_x < text_width and 0 <= source_y < text_height):
                continue
            matrix[matrix_row][matrix_col] = (
                1 if temp_image.getpixel((source_x, source_y)) else 0
            )
            pixels_mapped += 1

    log(f"get_matrix_from_text_horizontal: mapped {pixels_mapped} pixels to matrix")
    return matrix


def draw_text_vertical(
    text: str,
    font_size: int | None = None,
    which: str = "both",
    row_offset: int = 0,
) -> List[List[int]]:
    log(
        f"draw_text_vertical: rendering '{text}' "
        f"requested_size={font_size} which={which} row_offset={row_offset}"
    )
    matrix = get_matrix_from_text_vertical(
        text,
        font_size=font_size,
        row_offset=row_offset,
    )
    draw_matrix_on_board(matrix, which)
    log("draw_text_vertical: drawbw sent")
    return matrix


def draw_text_horizontal(
    text: str,
    font_size: int | None = None,
    which: str = "both",
    x_offset: int = 0,
    y_offset: int = 0,
) -> List[List[int]]:
    log(
        f"draw_text_horizontal: rendering '{text}' "
        f"requested_size={font_size} which={which} "
        f"x_offset={x_offset} y_offset={y_offset}"
    )
    matrix = get_matrix_from_text_horizontal(
        text,
        font_size=font_size,
        x_offset=x_offset,
        y_offset=y_offset,
    )
    draw_matrix_on_board(matrix, which)
    log("draw_text_horizontal: drawbw sent")
    return matrix
