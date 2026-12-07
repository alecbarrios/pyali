"""Read the nominal FOV positions out of a MATLAB ``<plate>_<well>_positions.fig`` file.

The acquisition software saves one figure per well: the planned path through the well. It holds

* one ``Line`` with one point per FOV, in acquisition order (point 1 = ``burst1``),
* one ``Rectangle`` per FOV (the field outline, centred on that point),
* a ``Quiver`` (arrows along the path) and a second ``Line`` (the well outline).

A ``.fig`` is a MAT v5 file whose graphics objects are stored in MATLAB's object ("MCOS")
subsystem, which ``scipy.io.loadmat`` returns undecoded. The three steps below decode just
enough of it to list each object's class and properties.
"""
import io
import struct

import numpy as np
from scipy.io import loadmat


def _object_cells(fig_path):
    """The cell array of the object subsystem: cell 0 is the metadata table, the rest are values."""
    raw = loadmat(fig_path)["__function_workspace__"].tobytes()
    # The subsystem is itself a MAT v5 stream: an 8-byte header, then one matrix element.
    # Re-wrap that element with a normal 128-byte file header so loadmat can read it.
    n_bytes = struct.unpack("<I", raw[12:16])[0]
    as_mat_file = b"MATLAB 5.0 MAT-file".ljust(124, b" ") + raw[:4] + raw[8:16 + n_bytes]
    top = loadmat(io.BytesIO(as_mat_file))["__function_workspace__"]
    return top["MCOS"][0, 0]["arr"][0].ravel()


def read_fig_objects(fig_path):
    """Every saved object as ``(class_name, {property: value})``.

    ``class_name`` is the last part of the MATLAB class (``Line``, ``Rectangle``, ``Text`` ...).
    """
    cells = _object_cells(fig_path)
    meta = cells[0].tobytes()
    n_names = struct.unpack("<I", meta[4:8])[0]
    seg = struct.unpack("<8I", meta[8:40])                 # byte offsets of the metadata segments
    names = [""] + [s.decode() for s in meta[40:seg[0]].split(b"\0")[:n_names]]

    def words(a, b):
        return np.frombuffer(meta[a:b], "<u4")

    def property_blocks(a, b):
        """A segment of blocks: n, then n x (name, kind, value), padded to 8 bytes."""
        w, blocks, i = words(a, b), [], 2
        while i < len(w):
            n = int(w[i])
            blocks.append(w[i + 1:i + 1 + 3 * n].reshape(n, 3))
            i += 1 + 3 * n
            i += i % 2
        return blocks

    classes = words(seg[0], seg[1]).reshape(-1, 4)         # (package name, class name, 0, 0)
    objects = words(seg[2], seg[3]).reshape(-1, 6)         # (class, 0, 0, block 1, block 2, _)
    blocks_1 = property_blocks(seg[1], seg[2])
    blocks_2 = property_blocks(seg[3], seg[4])

    out = []
    for class_id, _, _, b1, b2, _ in objects[1:]:
        block = blocks_1[b1 - 1] if b1 else blocks_2[b2 - 1]
        props = {}
        for name, kind, value in block:
            if kind == 0:                                  # a string from the name table
                props[names[name]] = names[value]
            elif kind == 1:                                # a value stored in the cell array
                props[names[name]] = cells[value + 2]
            else:                                          # a literal number
                props[names[name]] = int(value)
        out.append((names[classes[class_id][1]], props))
    return out


def read_fig_positions(fig_path):
    """Nominal ``[(x, y), ...]`` of the FOVs in acquisition order (stage units).

    Entry ``i`` is burst ``i + 1``. The path is the ``Line`` that has one point on the centre of
    every FOV ``Rectangle``; ``ValueError`` if the figure has no such line.
    """
    objects = read_fig_objects(fig_path)
    boxes = [p["Position_I"].ravel() for cls, p in objects if cls == "Rectangle"]
    centres = {(round(x + w / 2, 1), round(y + h / 2, 1)) for x, y, w, h in boxes}
    for cls, p in objects:
        if cls != "Line" or "XData_I" not in p:
            continue
        xy = list(zip(p["XData_I"].ravel().tolist(), p["YData_I"].ravel().tolist()))
        if centres and {(round(x, 1), round(y, 1)) for x, y in xy} == centres:
            return xy
    raise ValueError(f"no FOV path found in {fig_path}")
