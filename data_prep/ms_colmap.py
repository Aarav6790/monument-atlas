"""Streaming readers for MegaScenes COLMAP .bin files.

Parses COLMAP binary model files without loading the whole file into memory,
so a 500 MB images.bin can be read straight from an HTTP stream while keeping
only the per-image pose + track statistics we actually need.
"""
import struct
import numpy as np


class Reader:
    """Buffered sequential reader over a binary stream."""

    def __init__(self, fh, bufsize=1 << 20):
        self.fh = fh
        self.buf = b""
        self.pos = 0
        self.bufsize = bufsize
        self.consumed = 0

    def _fill(self, n):
        while len(self.buf) - self.pos < n:
            chunk = self.fh.read(max(self.bufsize, n))
            if not chunk:
                raise EOFError("stream ended early")
            if self.pos:
                self.buf = self.buf[self.pos:]
                self.pos = 0
            self.buf += chunk

    def read(self, n):
        self._fill(n)
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        self.consumed += n
        return out

    def unpack(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))

    def skip(self, n):
        remaining = n
        avail = len(self.buf) - self.pos
        take = min(avail, remaining)
        self.pos += take
        remaining -= take
        self.consumed += take
        while remaining > 0:
            chunk = self.fh.read(min(remaining, 1 << 22))
            if not chunk:
                raise EOFError("stream ended early while skipping")
            remaining -= len(chunk)
            self.consumed += len(chunk)

    def read_cstr(self):
        out = bytearray()
        while True:
            if self.pos >= len(self.buf):
                self._fill(1)
            b = self.buf[self.pos:self.pos + 1]
            self.pos += 1
            self.consumed += 1
            if b == b"\x00":
                break
            out += b
        # MegaScenes names contain non-ASCII Wikimedia filenames
        return out.decode("utf-8", "replace")


CAMERA_MODEL_NUM_PARAMS = {
    0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 3, 10: 4, 11: 5,
}
CAMERA_MODEL_NAMES = {
    0: "SIMPLE_PINHOLE", 1: "PINHOLE", 2: "SIMPLE_RADIAL", 3: "RADIAL",
    4: "OPENCV", 5: "OPENCV_FISHEYE", 6: "FULL_OPENCV", 7: "FOV",
    8: "SIMPLE_RADIAL_FISHEYE", 9: "RADIAL_FISHEYE", 10: "THIN_PRISM_FISHEYE",
    11: "RAD_TAN_THIN_PRISM_FISHEYE",
}


def read_cameras(fh):
    r = Reader(fh)
    (n,) = r.unpack("<Q")
    cams = {}
    for _ in range(n):
        cam_id, model_id = r.unpack("<iI")
        width, height = r.unpack("<QQ")
        npar = CAMERA_MODEL_NUM_PARAMS[model_id]
        params = r.unpack("<" + "d" * npar)
        cams[cam_id] = {
            "model": CAMERA_MODEL_NAMES.get(model_id, str(model_id)),
            "model_id": model_id, "width": width, "height": height,
            "params": list(params),
        }
    return cams


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ])


def read_images(fh, keep_xys=False):
    """Yield one dict per registered image; skips the bulky 2D point blocks."""
    r = Reader(fh)
    (n,) = r.unpack("<Q")
    for _ in range(n):
        image_id = r.unpack("<I")[0]
        qvec = np.array(r.unpack("<dddd"))
        tvec = np.array(r.unpack("<ddd"))
        camera_id = r.unpack("<I")[0]
        name = r.read_cstr()
        (n2d,) = r.unpack("<Q")
        n_valid = 0
        xys = None
        p3d = None
        if n2d:
            if keep_xys:
                raw = r.read(24 * n2d)
                arr = np.frombuffer(raw, dtype=np.dtype(
                    [("x", "<f8"), ("y", "<f8"), ("p", "<i8")]), count=n2d)
                xys = np.stack([arr["x"], arr["y"]], axis=1)
                p3d = arr["p"].copy()
                n_valid = int((p3d != -1).sum())
            else:
                raw = r.read(24 * n2d)
                ids = np.frombuffer(raw, dtype=np.dtype(
                    [("x", "<f8"), ("y", "<f8"), ("p", "<i8")]), count=n2d)["p"]
                n_valid = int((ids != -1).sum())
        R = qvec2rotmat(qvec)
        center = -R.T @ tvec
        yield {
            "image_id": image_id, "name": name, "camera_id": camera_id,
            "qvec": qvec, "tvec": tvec, "R": R, "center": center,
            "n_points2D": n2d, "n_points3D": n_valid,
            "xys": xys, "point3D_ids": p3d,
        }


def read_points3D(fh, with_tracks=False):
    r = Reader(fh)
    (n,) = r.unpack("<Q")
    xyz = np.empty((n, 3), dtype=np.float64)
    rgb = np.empty((n, 3), dtype=np.uint8)
    err = np.empty(n, dtype=np.float64)
    tracklen = np.empty(n, dtype=np.int64)
    pids = np.empty(n, dtype=np.int64)
    tracks = [] if with_tracks else None
    for i in range(n):
        pid = r.unpack("<Q")[0]
        x, y, z = r.unpack("<ddd")
        cr, cg, cb = r.unpack("<BBB")
        e = r.unpack("<d")[0]
        (tl,) = r.unpack("<Q")
        pids[i] = pid
        xyz[i] = (x, y, z)
        rgb[i] = (cr, cg, cb)
        err[i] = e
        tracklen[i] = tl
        if tl:
            raw = r.read(8 * tl)
            if with_tracks:
                t = np.frombuffer(raw, dtype="<u4", count=2 * tl)
                tracks.append(t[0::2].copy())
    return {"ids": pids, "xyz": xyz, "rgb": rgb, "error": err,
            "track_len": tracklen, "tracks": tracks, "n": n}
