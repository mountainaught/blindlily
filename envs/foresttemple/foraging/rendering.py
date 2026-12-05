"""2D rendering of the Forest Temple environment (pyglet 1.5).

Tiles are drawn as solid coloured squares; agents as a disc in their (secret)
colour with a black silhouette on top, so both are obvious at a glance.
"""

import math
import os

import numpy as np

try:
    import pyglet
    from pyglet import gl
except ImportError as e:
    raise ImportError(
        "Rendering needs pyglet<2 and OpenGL: pip install 'pyglet<2'. On a headless "
        "machine, run under a virtual framebuffer, e.g. xvfb-run -s '-screen 0 1400x900x24'."
    ) from e

from .environment import Colour

_BLACK = (0, 0, 0)
_WHITE = (255, 255, 255)
_ICON_DIR = os.path.join(os.path.dirname(__file__), "icons")


def _circle(cx, cy, radius, resolution):
    verts = []
    for i in range(resolution):
        angle = 2 * math.pi * i / resolution
        verts += [cx + radius * math.cos(angle), cy + radius * math.sin(angle)]
    return verts


def _draw(mode, verts, colour):
    n = len(verts) // 2
    pyglet.graphics.draw(n, mode, ("v2f", verts), ("c3B", colour * n))


class Viewer:
    def __init__(self, world_size):
        self.rows, self.cols = world_size
        self.grid_size = 50
        self.cell = self.grid_size + 1  # cell pitch including the grid line

        self.width = 1 + self.cols * self.cell
        self.height = 1 + self.rows * self.cell
        # always visible: pixels of a hidden (unmapped) window can't be read back reliably
        self.window = pyglet.window.Window(width=self.width, height=self.height)
        self.window.on_close = self._on_close
        self.isopen = True

        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

        self.img_apple = pyglet.image.load(os.path.join(_ICON_DIR, "apple.png"))
        self.img_agent = pyglet.image.load(os.path.join(_ICON_DIR, "agent.png"))

    def close(self):
        if self.isopen:
            self.isopen = False
            self.window.close()

    def _on_close(self):
        self.close()

    def _cell_origin(self, row, col):
        """Bottom-left pixel of a grid cell (row 0 is at the top)."""
        return self.cell * col, self.height - self.cell * (row + 1)

    def render(self, env, return_rgb_array=False):
        if not self.isopen:
            return None if return_rgb_array else False

        self.window.switch_to()
        self.window.dispatch_events()
        gl.glClearColor(1, 1, 1, 1)
        self.window.clear()

        self._draw_grid()
        self._draw_tiles(env)
        self._draw_food(env)
        self._draw_players(env)

        arr = None
        if return_rgb_array:
            buffer = pyglet.image.get_buffer_manager().get_color_buffer()
            data = buffer.get_image_data().get_data("RGB", buffer.width * 3)
            arr = np.frombuffer(data, dtype=np.uint8).reshape(buffer.height, buffer.width, 3)
            arr = arr[::-1].copy()
        self.window.flip()
        return arr if return_rgb_array else self.isopen

    def _draw_grid(self):
        verts = []
        for r in range(self.rows + 1):
            y = self.cell * r + 1
            verts += [0, y, self.cell * self.cols, y]
        for c in range(self.cols + 1):
            x = self.cell * c + 1
            verts += [x, 0, x, self.cell * self.rows]
        _draw(gl.GL_LINES, verts, _BLACK)

    def _draw_tiles(self, env):
        inset = 2
        for row, col in zip(*env.tiles.nonzero()):
            x, y = self._cell_origin(row, col)
            x0, y0 = x + 1 + inset, y + 1 + inset
            x1, y1 = x + self.cell - inset, y + self.cell - inset
            quad = [x0, y0, x1, y0, x1, y1, x0, y1]
            _draw(gl.GL_QUADS, quad, Colour.from_index(int(env.tiles[row, col])).rgb)
            _draw(gl.GL_LINE_LOOP, quad, _BLACK)

    def _draw_sprites(self, image, cells, scale_to):
        batch = pyglet.graphics.Batch()
        offset = (self.cell - scale_to) / 2
        sprites = []
        for row, col in cells:
            x, y = self._cell_origin(row, col)
            sprite = pyglet.sprite.Sprite(image, x + offset, y + offset, batch=batch)
            sprite.scale = scale_to / sprite.width
            sprites.append(sprite)
        batch.draw()

    def _draw_food(self, env):
        cells = list(zip(*env.field.nonzero()))
        self._draw_sprites(self.img_apple, cells, self.grid_size)
        for row, col in cells:
            self._draw_badge(row, col, env.field[row, col])

    def _draw_players(self, env):
        radius = 0.46 * self.grid_size
        for p in env.players:
            x, y = self._cell_origin(*p.position)
            disc = _circle(x + self.cell / 2, y + self.cell / 2, radius, 32)
            _draw(gl.GL_POLYGON, disc, Colour.from_index(p.colour).rgb)
            _draw(gl.GL_LINE_LOOP, disc, _BLACK)

        self._draw_sprites(self.img_agent, [p.position for p in env.players], 0.7 * self.grid_size)
        for p in env.players:
            self._draw_badge(*p.position, p.level)

    def _draw_badge(self, row, col, level):
        x, y = self._cell_origin(row, col)
        bx, by = x + 0.75 * self.cell, y + 0.25 * self.cell
        hexagon = _circle(bx, by, self.grid_size / 5, 6)
        _draw(gl.GL_POLYGON, hexagon, _WHITE)
        _draw(gl.GL_LINE_LOOP, hexagon, _BLACK)
        pyglet.text.Label(
            str(level),
            font_name="Times New Roman",
            font_size=12,
            bold=True,
            x=bx,
            y=by + 2,
            anchor_x="center",
            anchor_y="center",
            color=(*_BLACK, 255),
        ).draw()
