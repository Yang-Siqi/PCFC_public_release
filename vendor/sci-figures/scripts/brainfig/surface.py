#!/usr/bin/env python3
r"""Cortical-surface parcel maps rendered by Connectome Workbench (wb_command)
or, where there is no Workbench, painted by matplotlib on the same surfaces.

The Workbench maps look like `wb_view` because they ARE `wb_view`'s renderer: for every
map a throw-away ``.dlabel.nii`` is written in which parcel *k* keeps its atlas
name but is given the colour ``cmap(value_k)`` evaluated in matplotlib - the
same call the colour bar uses - and ``wb_command -show-scene`` draws it on the
fs_LR 32k inflated surface, headless.  No Workbench palette is
involved; nothing but the surface shading stands between the ramp and the
pixels.  Vertices outside the parcellation (medial wall) keep label 0 with
alpha 0 and print in Workbench's own surface grey.

Which wb_command (`wb_backend`): one installed on this machine when it can
draw a scene - BRAINFIG_WB_COMMAND, the `wb_command` entry of LOCAL.json, then
PATH - otherwise the one in the Docker image.  The Windows build of Workbench
has no ``-show-scene`` at all, so on Windows it is always Docker; a small test
render decides, not the platform.

Six single-hemisphere renders (L lateral, L medial, L dorsal, R dorsal,
R medial, R lateral) are produced per map, cropped, cached on a hash of the
values + ramp + surface + lighting, and combined into the requested view set:

    row5   : L lateral | L medial | dorsal (both) | R medial | R lateral   (default)
    row4   : L lateral | L medial | R medial | R lateral
    lateral: L lateral | R lateral
    grid   : 2 x 2 - L lateral, R lateral / L medial, R medial

Renderers (``renderer`` / ``--renderer``):

    wb   : wb_command (on this machine or in Docker), or its cached render;
           fails without any of them
    mpl  : no Workbench.  The same per-parcel colours are put on the vertices of
           the bundled fs_LR 32k surface and matplotlib's Agg rasteriser paints
           the triangles (Gouraud, far to near, back faces dropped) in the six
           Workbench views, framed and cropped as Workbench frames them.  The
           light is Workbench's own, fitted on its cached renders:
           ``0.16 + 0.9 * colour * (normal . view)``; a vertex outside the
           parcellation is Workbench's surface grey.  Cached like the others,
           under its own key.
    auto : Workbench when every map of the figure is cached or a wb_command
           (on this machine, or in Docker) can draw, otherwise `mpl` with a
           one-line note (the default of the command
           line and of `surface_figure`; `render_rgba` stays with `wb` unless
           told, so no caller gets a renderer it did not name)

Placement: a render is resampled ONCE, outside matplotlib, to the pixels its
box covers at the output dpi (the box is moved onto that pixel grid, by less
than half a pixel) and handed over untouched - the PNG gets it pixel for
pixel, PDF and SVG embed that same array instead of a re-rasterisation
(`place_native`).

Environment: BRAINFIG_WB_COMMAND names a wb_command on this machine (``docker``
= use the Docker image even when there is one), BRAINFIG_WB_IMAGE picks the
Docker image (default ``mdd-wb:2.2.1``;
``brainlife/connectome_workbench:1.5.0`` is a public one that also works),
BRAINFIG_WB_FORCE=1 re-renders even when the cache is warm,
BRAINFIG_WB_TRANSFER=copy|mount chooses how files reach the container.

``copy`` (default) stages the six files a render needs, ``docker cp``s them into
a created container, runs it, and copies the PNGs back - so it works from ANY
folder.  ``mount`` bind-mounts the assets folder, which is faster but, with the
Hyper-V engine of Docker Desktop, HANGS silently when the folder is not in the
file-sharing whitelist; the mount mode therefore probes the mount with a short
timeout first and fails with an explanation instead of hanging.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import time
import warnings
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np
from matplotlib.image import AxesImage

from . import style as S

WB = Path(__file__).resolve().parents[2] / "assets" / "wb"
CACHE = WB / "cache"
RENDERS = WB / "renders"
TEMPLATE = WB / "scene_template.scene"
DEFAULT_DLABEL = WB / "Schaefer2018_100Parcels_7Networks_order.dlabel.nii"

DOCKER_IMAGE = os.environ.get("BRAINFIG_WB_IMAGE", os.environ.get("SNM_WB_IMAGE", "mdd-wb:2.2.1"))
TRANSFER = os.environ.get("BRAINFIG_WB_TRANSFER", "copy").lower()
LOCAL_SETTINGS = WB.parents[1] / "LOCAL.json"     # machine-local settings beside SKILL.md (never committed)
PROBE_RECORD = CACHE / "native_wb.json"           # a wb_command of this machine that was seen to draw a scene
RENDER_PX = 1600
DORSAL_GAP = 0.035

R_LATERAL = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
R_MEDIAL = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
R_DORSAL = np.eye(3)
_PANELS = [("CORTEX_LEFT", R_LATERAL), ("CORTEX_LEFT", R_MEDIAL), ("CORTEX_LEFT", R_DORSAL),
           ("CORTEX_RIGHT", R_DORSAL), ("CORTEX_RIGHT", R_MEDIAL), ("CORTEX_RIGHT", R_LATERAL)]
VIEW_SETS = {"row5": ["L_lateral", "L_medial", "dorsal", "R_medial", "R_lateral"],
             "row4": ["L_lateral", "L_medial", "R_medial", "R_lateral"],
             "lateral": ["L_lateral", "R_lateral"],
             "grid": ["L_lateral", "R_lateral", "L_medial", "R_medial"]}
DLABEL_TOKEN = "@@DLABEL@@"

RENDERERS = ("auto", "wb", "mpl")
RASTER_DPI = int(getattr(S, "RASTER_DPI", 600))   # a render is resampled once to this grid and placed 1:1
CROP_PAD = 6              # px of margin kept round a cropped view

# the matplotlib renderer: Workbench's framing and light, measured on its cached renders
MPL_FILL = 0.98           # a hemisphere's longest extent fills 98 % of the 1600 px window
MPL_AMBIENT = 0.16        # lit = 0.16 + 0.90 * colour * (normal . view), clipped at 1:
MPL_DIFFUSE = 0.90        #   least squares on 0.59 M pixels gave 0.157 and 0.886, median error 0.5 / 255
WB_SURFACE_GREY = "#B2B2B2"   # the unpainted Workbench surface; lit face-on it prints near S.MEDIAL_WALL
MPL_KEY = "mpl2"          # part of the cache key: raise it when the painting changes
# hemisphere, screen right, screen up, toward the viewer - in the order of `_PANELS`
_MPL_VIEWS = [("L", (0., -1., 0.), (0., 0., 1.), (-1., 0., 0.)),     # L lateral, anterior left
              ("L", (0., 1., 0.), (0., 0., 1.), (1., 0., 0.)),       # L medial, anterior right
              ("L", (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),       # L dorsal, anterior up
              ("R", (1., 0., 0.), (0., 1., 0.), (0., 0., 1.)),       # R dorsal
              ("R", (0., -1., 0.), (0., 0., 1.), (-1., 0., 0.)),     # R medial, anterior left
              ("R", (0., 1., 0.), (0., 0., 1.), (1., 0., 0.))]       # R lateral, anterior right
_CIFTI_HEMI = {"CIFTI_STRUCTURE_CORTEX_LEFT": "L", "CIFTI_STRUCTURE_CORTEX_RIGHT": "R"}


class WorkbenchUnavailable(RuntimeError):
    """No Workbench could be reached: no wb_command on this machine that can
    draw a scene, and no Docker with the Workbench image."""


# ------------------------------------------------------------------ scene XML
def _child(el, name):
    for c in el:
        if c.get("Name") == name:
            return c
    raise KeyError(name)


def _set(el, name, value):
    _child(el, name).text = str(value)


def _set_matrix(vt, R):
    m = np.eye(4)
    m[:3, :3] = R
    for e, v in zip(_child(vt, "m_rotationMatrix"), m.ravel()):
        e.text = repr(float(v))


def _tab(scene):
    for t in scene.iter("Object"):
        if t.get("Class") == "BrowserTabContent" and _child(t, "m_tabNumber").text.strip() == "2":
            return t
    raise RuntimeError("scene template has no browser tab 2")


def write_scene(dlabel_name: str, out: Path, l_surf: str, r_surf: str, lighting: bool) -> None:
    tpl = ET.parse(TEMPLATE).getroot()
    base = tpl.find("Scene")
    root = ET.Element("SceneFile", {"Version": "3.0"})
    ET.SubElement(root, "MetaData")
    sid = ET.SubElement(root, "SceneInfoDirectory")
    for tag in ("BalsaStudyID", "BalsaStudyTitle", "BalsaBaseDirectory", "BalsaExtractToDirectory"):
        ET.SubElement(sid, tag)
    ET.SubElement(sid, "BasePathType").text = "AUTOMATIC"
    for i, (structure, R) in enumerate(_PANELS):
        name = f"{structure}_{i}"
        info = ET.SubElement(sid, "SceneInfo", {"Index": str(i)})
        ET.SubElement(info, "Name").text = name
        ET.SubElement(info, "BalsaSceneID")
        ET.SubElement(info, "Description").text = name
        scene = copy.deepcopy(base)
        scene.set("Index", str(i))
        scene.find("Name").text = name
        scene.find("Description").text = name
        tab = _tab(scene)
        _set(tab, "m_selectedModelType", "MODEL_TYPE_SURFACE")
        sel = _child(tab, "m_surfaceModelSelector")
        _set(sel, "m_selectedStructure", structure)
        _set(sel, "surfaceFileName", l_surf if structure == "CORTEX_LEFT" else r_surf)
        _set_matrix(_child(tab, "m_viewingTransformation"), R)
        _set(tab, "m_lightingEnabled", "true" if lighting else "false")
        root.append(scene)
    xml = ET.tostring(root, encoding="unicode").replace(DLABEL_TOKEN, dlabel_name)
    # the template names the inflated surfaces; swap in another surface pair
    xml = xml.replace("tpl-fsLR_den-32k_hemi-L_inflated.surf.gii", l_surf)
    xml = xml.replace("tpl-fsLR_den-32k_hemi-R_inflated.surf.gii", r_surf)
    out.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + xml, encoding="utf-8")


# ------------------------------------------------------------------ dlabel
def write_dlabel(rgba, out: Path, dlabel: Path = DEFAULT_DLABEL) -> int:
    """A dlabel whose label colours are `rgba` (N, 4) in parcel-key order."""
    import logging
    import nibabel as nib
    logging.getLogger("nibabel").setLevel(logging.ERROR)   # "pixdim ... setting 0 dims to 1"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        src = nib.load(str(dlabel))
        data = np.asarray(src.dataobj).astype(np.float32)
    names = src.header.get_axis(0).label[0]
    brain_models = src.header.get_axis(1)
    keys = sorted(k for k in names if k != 0)
    n = len(keys)
    rgba = np.asarray(rgba, float)
    if rgba.shape[0] != n:
        raise ValueError(f"{rgba.shape[0]} colours for a dlabel with {n} parcels")
    table = {0: ("???", (1.0, 1.0, 1.0, 0.0))}
    for k, key in enumerate(keys):
        r, g, b, a = rgba[k]
        table[key] = (names[key][0], (float(r), float(g), float(b), float(a)))
    label_axis = nib.cifti2.LabelAxis(np.array(["map"]), [table])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nib.Cifti2Image(data, (label_axis, brain_models)).to_filename(str(out))
    return n


def parcel_count(dlabel: Path = DEFAULT_DLABEL) -> int:
    import nibabel as nib
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        names = nib.load(str(dlabel)).header.get_axis(0).label[0]
    return len([k for k in names if k != 0])


# ------------------------------------------------------------------ docker
def _docker(cmd, timeout, tries=4):
    if shutil.which("docker") is None:
        raise WorkbenchUnavailable("docker executable not found on PATH")
    last = None
    for attempt in range(tries):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            raise WorkbenchUnavailable(f"could not run docker: {exc}") from exc
        if p.returncode != 125 or "error during connect" not in (p.stderr or ""):
            return p
        last = p
        time.sleep(5 * (attempt + 1))
    raise WorkbenchUnavailable("the Docker daemon never answered - is Docker Desktop running?\n"
                               + (last.stderr or "")[-400:])


_version_cache: dict = {}


def _docker_version() -> str:
    if DOCKER_IMAGE in _version_cache:
        v = _version_cache[DOCKER_IMAGE]
        if isinstance(v, WorkbenchUnavailable):
            raise v
        return v
    try:
        p = _docker(["docker", "run", "--rm", "--entrypoint", "wb_command", DOCKER_IMAGE, "-version"], 300)
        out = (p.stdout or "") + (p.stderr or "")
        for line in out.splitlines():
            if line.startswith("Version:"):
                v = line.split(":", 1)[1].strip()
                _version_cache[DOCKER_IMAGE] = v
                return v
        raise WorkbenchUnavailable(f"{DOCKER_IMAGE} did not report a wb_command version:\n{out[:400]}")
    except WorkbenchUnavailable as exc:
        _version_cache[DOCKER_IMAGE] = exc
        raise


# ------------------------------------------------------------------ a wb_command on this machine
def native_wb() -> str | None:
    """A wb_command installed on this machine, or None: the environment
    variable BRAINFIG_WB_COMMAND, the `wb_command` entry of LOCAL.json beside
    SKILL.md, then PATH.  BRAINFIG_WB_COMMAND=docker means: use the Docker
    image even when there is one."""
    asked = os.environ.get("BRAINFIG_WB_COMMAND", "").strip()
    if asked.lower() == "docker":
        return None
    if not asked and LOCAL_SETTINGS.is_file():
        try:
            asked = str(json.loads(LOCAL_SETTINGS.read_text(encoding="utf-8")).get("wb_command") or "").strip()
        except (OSError, ValueError):
            asked = ""
    if asked:
        return shutil.which(asked) or (asked if Path(asked).is_file() else None)
    return shutil.which("wb_command")


def _native_probe(wb: str) -> tuple:
    """(version, '') when this wb_command draws a scene here, else (None, why)."""
    try:
        stamp = [str(Path(wb).resolve()), os.path.getmtime(wb), os.path.getsize(wb)]
    except OSError as exc:
        return None, f"{wb}: {exc}"
    try:
        known = json.loads(PROBE_RECORD.read_text(encoding="utf-8"))
        if known.get("stamp") == stamp and known.get("version"):
            return known["version"], ""
    except (OSError, ValueError, AttributeError):
        pass
    try:
        p = subprocess.run([wb, "-version"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"could not run {wb}: {exc}"
    version = next((line.split(":", 1)[1].strip() for line in ((p.stdout or "") + (p.stderr or "")).splitlines()
                    if line.startswith("Version:")), None)
    if version is None:
        return None, f"{wb} did not report a wb_command version"
    CACHE.mkdir(parents=True, exist_ok=True)
    scene, png = WB / f"probe_{os.getpid()}.scene", CACHE / f"probe_{os.getpid()}.png"
    try:
        write_scene(DEFAULT_DLABEL.name, scene, "tpl-fsLR_den-32k_hemi-L_inflated.surf.gii",
                    "tpl-fsLR_den-32k_hemi-R_inflated.surf.gii", True)
        p = subprocess.run([wb, "-show-scene", str(scene), "1", str(png), "160", "160"],
                           capture_output=True, text=True, timeout=300)
        ok = p.returncode == 0 and png.is_file() and png.stat().st_size > 0
        said = [line.strip() for line in ((p.stderr or "") + "\n" + (p.stdout or "")).splitlines() if line.strip()]
        why = "" if ok else next((line for line in said if "ERROR" in line), said[-1] if said else "no picture written")
    except (OSError, subprocess.SubprocessError) as exc:
        ok, why = False, f"{type(exc).__name__}: {exc}"
    finally:
        scene.unlink(missing_ok=True)
        png.unlink(missing_ok=True)
    if not ok:
        return None, f"the wb_command on this machine ({version}) cannot draw a scene - {why[:160]}"
    try:
        PROBE_RECORD.write_text(json.dumps({"stamp": stamp, "version": version}), encoding="utf-8")
    except OSError:
        pass
    return version, ""


def native_state(wb: str) -> tuple:
    """(version, '') when this wb_command can draw a scene on this machine,
    else (None, why).  `-version` answers where `-show-scene` cannot - the
    Windows build of Workbench has no scene rendering at all, a Linux one may
    find no OpenGL - so one small render decides.  A success is remembered for
    this executable in the cache folder; a failure is asked again next run."""
    if ("native", wb) not in _version_cache:
        _version_cache[("native", wb)] = _native_probe(wb)
    return _version_cache[("native", wb)]


def wb_backend(patient: bool = True) -> tuple:
    """('native', path, version) or ('docker', image, version): what runs
    wb_command for a render that is not in the cache.  A wb_command on this
    machine comes first when it can draw a scene, then the Docker image.
    Raises WorkbenchUnavailable, saying what was tried, when there is neither.
    `patient=False` asks the Docker daemon once and briefly: `auto` and a
    report line must not wait a minute to learn that there is none."""
    tried = []
    wb = native_wb()
    if wb:
        version, why = native_state(wb)
        if version:
            return "native", wb, version
        tried.append(why)
    if not patient and not docker_running():
        raise WorkbenchUnavailable("; ".join(tried + ["Docker is not running"]))
    try:
        return "docker", DOCKER_IMAGE, _docker_version()
    except WorkbenchUnavailable as exc:
        if not tried:
            raise
        raise WorkbenchUnavailable("; ".join(tried + [str(exc).strip().splitlines()[0][:160]])) from exc


def wb_version() -> str:
    """Version of the Workbench that renders what is not cached (`wb_backend`)."""
    return wb_backend()[2]


def _native_render(wb: str, key: str, n: int) -> None:
    """The six views of one map, by a wb_command of this machine, into RENDERS/<key>/."""
    shot = RENDERS / key
    shot.mkdir(parents=True, exist_ok=True)
    for i in range(1, n + 1):
        png = shot / f"v{i}.png"
        png.unlink(missing_ok=True)
        try:
            p = subprocess.run([wb, "-show-scene", str(WB / f"{key}.scene"), str(i), str(png),
                                str(RENDER_PX), str(RENDER_PX)], capture_output=True, text=True, timeout=900)
        except (OSError, subprocess.SubprocessError) as exc:
            raise WorkbenchUnavailable(f"could not run {wb}: {exc}") from exc
        if p.returncode != 0:
            raise WorkbenchUnavailable(f"wb_command failed ({p.returncode}): {(p.stderr or p.stdout)[-800:]}\n"
                                       f"BRAINFIG_WB_COMMAND=docker uses the Docker image instead")


def renderer_id(renderer: str = "wb") -> str:
    if renderer == "mpl":
        import matplotlib
        return (f"matplotlib {matplotlib.__version__} Agg, Gouraud triangles on the fs_LR 32k surface "
                f"(no Workbench; light {MPL_AMBIENT:g} + {MPL_DIFFUSE:g} x colour x cos)")
    try:
        kind, _, version = wb_backend(patient=False)
    except WorkbenchUnavailable:
        return f"wb_command via docker {DOCKER_IMAGE} (cached renders; daemon not reachable now)"
    if kind == "native":
        return f"wb_command {version} installed on this machine"
    return f"wb_command {version} via docker {DOCKER_IMAGE} ({TRANSFER} transfer)"


def docker_running(timeout: float = 20.0) -> bool:
    """One quick question to the daemon.  (`_docker` is patient with a daemon
    that is still starting; `auto` must not wait a minute to learn there is none.)"""
    if shutil.which("docker") is None:
        return False
    try:
        p = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"],
                           capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return False
    return p.returncode == 0 and bool((p.stdout or "").strip())


def _render_script(scene_rel: str, out_rel: str, n: int) -> str:
    return (f'set -e; mkdir -p "{out_rel}"; for i in $(seq 1 {n}); do '
            f'wb_command -show-scene "{scene_rel}" $i "{out_rel}/v$i.png" {RENDER_PX} {RENDER_PX} '
            f'>/dev/null 2>&1; done')


def _docker_render_mount(scene_rel: str, out_rel: str, n: int) -> None:
    """Bind-mount the assets folder.  Probe first: an unshared folder hangs."""
    probe = ["docker", "run", "--rm", "-v", f"{WB}:/work", "--entrypoint", "/bin/ls",
             DOCKER_IMAGE, "/work"]
    try:
        p = subprocess.run(probe, capture_output=True, text=True, timeout=45)
    except subprocess.TimeoutExpired as exc:
        raise WorkbenchUnavailable(
            f"mounting {WB} into Docker hangs - the folder is not in Docker Desktop's file-sharing "
            f"list (Settings > Resources > File sharing).  Add it, or use the default "
            f"BRAINFIG_WB_TRANSFER=copy which needs no mount.") from exc
    if p.returncode != 0:
        raise WorkbenchUnavailable(f"docker cannot mount {WB}: {(p.stderr or p.stdout)[-400:]}")
    cmd = ["docker", "run", "--rm", "-v", f"{WB}:/work", "-w", "/work",
           "--entrypoint", "/bin/bash", DOCKER_IMAGE, "-c", _render_script(scene_rel, out_rel, n)]
    p = _docker(cmd, 1800)
    if p.returncode != 0:
        raise WorkbenchUnavailable(f"wb_command failed ({p.returncode}): {(p.stderr or p.stdout)[-800:]}")


def _docker_render_copy(key: str, n: int, files: dict) -> None:
    """No mount: create a container, `docker cp` the inputs in, run, copy the PNGs out.

    `files` maps container-relative paths (under /work) to host source paths.
    """
    name = f"brainfig_{key}_{os.getpid()}"
    stage = CACHE / f"stage_{key}"
    shutil.rmtree(stage, ignore_errors=True)
    for rel, src in files.items():
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    (stage / "renders" / key).mkdir(parents=True, exist_ok=True)
    script = _render_script(f"{key}.scene", f"renders/{key}", n)
    try:
        p = _docker(["docker", "create", "--name", name, "-w", "/work", "--entrypoint", "/bin/bash",
                     DOCKER_IMAGE, "-c", script], 120)
        if p.returncode != 0:
            raise WorkbenchUnavailable(f"docker create failed: {(p.stderr or p.stdout)[-400:]}")
        p = _docker(["docker", "cp", f"{stage}{os.sep}.", f"{name}:/work"], 600)
        if p.returncode != 0:
            raise WorkbenchUnavailable(f"docker cp (in) failed: {(p.stderr or p.stdout)[-400:]}")
        p = _docker(["docker", "start", "-a", name], 1800)
        if p.returncode != 0:
            raise WorkbenchUnavailable(f"wb_command failed ({p.returncode}): {(p.stderr or p.stdout)[-800:]}")
        shot = RENDERS / key
        shutil.rmtree(shot, ignore_errors=True)
        RENDERS.mkdir(parents=True, exist_ok=True)
        p = _docker(["docker", "cp", f"{name}:/work/renders/{key}", str(RENDERS)], 600)
        if p.returncode != 0:
            raise WorkbenchUnavailable(f"docker cp (out) failed: {(p.stderr or p.stdout)[-400:]}")
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, text=True, timeout=120)
        shutil.rmtree(stage, ignore_errors=True)


# ------------------------------------------------------------------ images
def _background_mask(rgb):
    from scipy import ndimage
    white = np.all(rgb == 255, axis=-1)
    lab, _ = ndimage.label(white)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    border = border[border > 0]
    return np.isin(lab, border)


def _to_rgba(png: Path):
    from PIL import Image
    rgb = np.asarray(Image.open(png).convert("RGB"))
    return np.dstack([rgb, np.where(_background_mask(rgb), 0, 255)]).astype(np.uint8)


def _crop(img, pad: int = CROP_PAD):
    ink = img[..., 3] > 0
    rows, cols = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, img.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, img.shape[1])
    return img[r0:r1, c0:c1]


def _pad_to(img, h):
    if img.shape[0] == h:
        return img
    top = (h - img.shape[0]) // 2
    out = np.zeros((h, img.shape[1], 4), np.uint8)
    out[top:top + img.shape[0]] = img
    return out


def _combine(panels):
    ld, rd = panels[2], panels[3]
    h = max(ld.shape[0], rd.shape[0])
    ld, rd = _pad_to(ld, h), _pad_to(rd, h)
    gap = max(1, int(round(DORSAL_GAP * ld.shape[1])))
    dorsal = np.concatenate([ld, np.zeros((h, gap, 4), np.uint8), rd], axis=1)
    return {"L_lateral": panels[0], "L_medial": panels[1], "dorsal": dorsal,
            "R_medial": panels[4], "R_lateral": panels[5]}


# ------------------------------------------------------------------ matplotlib renderer
@lru_cache(maxsize=4)
def _mesh(surface: str) -> dict:
    """{'L': (xyz, triangles, face normals, unit vertex normals), 'R': ...} of a bundled surface."""
    import nibabel as nib
    out = {}
    for hemi in ("L", "R"):
        path = WB / f"tpl-fsLR_den-32k_hemi-{hemi}_{surface}.surf.gii"
        if not path.is_file():
            raise FileNotFoundError(f"surface {path.name} is not in {WB}")
        gii = nib.load(str(path))
        xyz = np.asarray(gii.agg_data("pointset"), float)
        tri = np.asarray(gii.agg_data("triangle"), np.int64)
        fn = np.cross(xyz[tri[:, 1]] - xyz[tri[:, 0]], xyz[tri[:, 2]] - xyz[tri[:, 0]])
        unit = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        vn = np.zeros_like(xyz)
        for k in range(3):                      # a vertex normal = the mean of its triangles' normals
            np.add.at(vn, tri[:, k], unit)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
        out[hemi] = (xyz, tri, fn, vn)
    return out


@lru_cache(maxsize=4)
def _vertex_parcels(dlabel: str) -> tuple:
    """({'L': (V,), 'R': (V,)}, N): for every surface vertex the position of its
    parcel among the sorted label keys (the row of `rgba`), -1 outside the parcellation."""
    import logging
    import nibabel as nib
    logging.getLogger("nibabel").setLevel(logging.ERROR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        src = nib.load(dlabel)
        data = np.asarray(src.dataobj)[0].astype(np.int64)
    keys = np.array(sorted(k for k in src.header.get_axis(0).label[0] if k != 0), np.int64)
    out = {}
    for name, where, model in src.header.get_axis(1).iter_structures():
        if name not in _CIFTI_HEMI:
            continue
        full = np.zeros(model.nvertices[name], np.int64)
        full[model.vertex] = data[where]
        pos = np.minimum(np.searchsorted(keys, full), len(keys) - 1)
        out[_CIFTI_HEMI[name]] = np.where(keys[pos] == full, pos, -1)
    if set(out) != {"L", "R"}:
        raise ValueError(f"{Path(dlabel).name} does not hold both cortical hemispheres")
    return out, len(keys)


def _paint(xyz, tri, face_normals, colours, view) -> np.ndarray:
    """One hemisphere seen along `view` (right, up, toward the viewer), orthographic
    and scaled as Workbench scales it; `colours` is (V, 4) per vertex.  RGBA uint8."""
    from matplotlib.backends.backend_agg import RendererAgg
    from matplotlib.transforms import IdentityTransform
    right, up, toward = (np.asarray(v, float) for v in view)
    scale = MPL_FILL * RENDER_PX / np.ptp(xyz, axis=0).max()
    x, y, depth = xyz @ right * scale, xyz @ up * scale, xyz @ toward
    front = tri[face_normals @ toward > 0]                  # a back face is never seen
    front = front[np.argsort(depth[front].mean(axis=1), kind="stable")]     # far first, near last
    width = int(np.ceil(np.ptp(x))) + 2 * CROP_PAD
    height = int(np.ceil(np.ptp(y))) + 2 * CROP_PAD
    points = np.stack([x[front] - x.min() + CROP_PAD, y[front] - y.min() + CROP_PAD], axis=-1)
    agg = RendererAgg(width, height, 72)
    agg.draw_gouraud_triangles(agg.new_gc(), points, colours[front], IdentityTransform())
    return np.asarray(agg.buffer_rgba()).copy()


def _render_mpl(rgba, surface: str, lighting: bool, dlabel: Path) -> list:
    """The six panels of `_PANELS`, cropped, without Workbench."""
    from matplotlib.colors import to_rgba
    mesh = _mesh(surface)
    parcels, n = _vertex_parcels(str(dlabel))
    rgba = np.asarray(rgba, float)
    if rgba.shape[0] != n:
        raise ValueError(f"{rgba.shape[0]} colours for a dlabel with {n} parcels")
    # the last row is the vertex without a parcel (index -1): the medial wall
    table = np.vstack([rgba, to_rgba(WB_SURFACE_GREY if lighting else S.MEDIAL_WALL)])
    table[:, 3] = 1.0
    panels = []
    for hemi, right, up, toward in _MPL_VIEWS:
        xyz, tri, fn, vn = mesh[hemi]
        if parcels[hemi].size != xyz.shape[0]:
            raise ValueError(f"{Path(dlabel).name} has {parcels[hemi].size} vertices in hemisphere {hemi}, "
                             f"the {surface} surface {xyz.shape[0]}: not the same mesh")
        colours = table[parcels[hemi]]
        if lighting:
            cos = np.clip(vn @ np.asarray(toward), 0.0, 1.0)[:, None]
            colours[:, :3] = np.clip(MPL_AMBIENT + MPL_DIFFUSE * colours[:, :3] * cos, 0.0, 1.0)
        panels.append(_crop(_paint(xyz, tri, fn, colours, (right, up, toward))))
    return panels


# ------------------------------------------------------------------ public API
def colours_for(values, cmap, vmin, vmax, nan_color=S.NAN_GREY):
    """(N, 4) RGBA per parcel: cmap(value) or the NaN grey."""
    from matplotlib.colors import to_rgba
    v = np.asarray(values, float)
    span = (vmax - vmin) or 1.0
    out = np.zeros((v.size, 4))
    for k, x in enumerate(v):
        out[k] = to_rgba(nan_color) if not np.isfinite(x) else cmap(float(np.clip((x - vmin) / span, 0, 1)))
    out[:, 3] = 1.0
    return out


def _key(rgba, surface, lighting, dlabel, renderer: str = "wb"):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.asarray(rgba, float)).round(4).tobytes())
    h.update(f"{surface}|{lighting}|{Path(dlabel).name}|{RENDER_PX}|{DORSAL_GAP}|v1".encode())
    if renderer != "wb":                      # the Workbench keys stay what they were
        h.update(f"|{MPL_KEY}|{MPL_FILL}|{MPL_AMBIENT}|{MPL_DIFFUSE}|{WB_SURFACE_GREY}|{S.MEDIAL_WALL}".encode())
    return h.hexdigest()[:16]


def _forced() -> bool:
    return os.environ.get("BRAINFIG_WB_FORCE", "") not in ("", "0")


def pick_renderer(requested: str, maps, *, surface: str = "inflated", lighting: bool = True,
                  dlabel: Path = DEFAULT_DLABEL) -> tuple:
    """('wb' | 'mpl', note) for a figure whose maps are the per-parcel RGBA
    arrays in `maps`.  `auto` takes Workbench when every map is in its cache or
    a wb_command can draw (one on this machine, or a Docker daemon with the
    image: `wb_backend`), and matplotlib otherwise; the note (None unless
    `auto` fell back) says why.  One renderer per figure: rows that are
    compared must not be lit by two different programs."""
    if requested in ("wb", "mpl"):
        return requested, None
    if requested != "auto":
        raise ValueError(f"unknown renderer {requested!r}; choose from {', '.join(RENDERERS)}")
    if not _forced() and all((RENDERS / f"{_key(m, surface, lighting, dlabel)}.npz").is_file() for m in maps):
        return "wb", None
    try:
        wb_backend(patient=False)
        return "wb", None
    except WorkbenchUnavailable as exc:
        why = str(exc).strip().splitlines()[0][:260]
    return "mpl", f"Workbench not available ({why}; no cached render): drawn by the matplotlib renderer"


def render_rgba(rgba, *, surface: str = "inflated", lighting: bool = True,
                dlabel: Path = DEFAULT_DLABEL, renderer: str = "wb") -> dict:
    """Render one map given per-parcel RGBA -> {'L_lateral': img, ...} (5 crops).

    `renderer` is 'wb' here unless asked otherwise, so a caller that does not
    name a renderer gets Workbench or an error, never a picture it did not ask
    for.  For a figure choose once with `pick_renderer` and pass the result on
    (as `surface_figure` does); record `renderer_id(<the choice>)`."""
    renderer, note = pick_renderer(renderer, [rgba], surface=surface, lighting=lighting, dlabel=dlabel)
    if note:
        print(f"note: {note}")
    key = _key(rgba, surface, lighting, dlabel, renderer)
    npz = RENDERS / f"{key}.npz"
    force = _forced()
    if npz.is_file() and not force:
        z = np.load(npz)
        return {k: z[k] for k in VIEW_SETS["row5"]}
    if renderer == "mpl":
        views = _combine(_render_mpl(rgba, surface, lighting, Path(dlabel)))
        RENDERS.mkdir(parents=True, exist_ok=True)
        part = RENDERS / f"{key}.{os.getpid()}.part.npz"     # several processes may draw one map at once
        np.savez_compressed(part, **views)
        os.replace(part, npz)
        return views
    kind, where, _ = wb_backend()             # fail fast before writing scratch
    CACHE.mkdir(parents=True, exist_ok=True)
    RENDERS.mkdir(parents=True, exist_ok=True)
    shot = RENDERS / key
    shot.mkdir(exist_ok=True)
    l_surf = f"tpl-fsLR_den-32k_hemi-L_{surface}.surf.gii"
    r_surf = f"tpl-fsLR_den-32k_hemi-R_{surface}.surf.gii"
    for s in (l_surf, r_surf):
        if not (WB / s).is_file():
            raise FileNotFoundError(f"surface {s} is not in {WB}")
    dl = Path(dlabel)
    if dl.resolve().parent != WB.resolve():
        # Workbench resolves scene paths relative to the scene: copy a foreign atlas in
        target = CACHE / dl.name
        if not target.is_file():
            shutil.copy2(dl, target)
        dl_src = target
    else:
        dl_src = dl
    write_dlabel(rgba, CACHE / f"{key}.dlabel.nii", dlabel=dl_src)
    write_scene(f"cache/{key}.dlabel.nii", WB / f"{key}.scene", l_surf, r_surf, lighting)
    if kind == "native":
        _native_render(where, key, len(_PANELS))
    elif TRANSFER == "mount":
        _docker_render_mount(f"{key}.scene", f"renders/{key}", len(_PANELS))
    else:
        _docker_render_copy(key, len(_PANELS), {
            l_surf: WB / l_surf, r_surf: WB / r_surf,
            f"{key}.scene": WB / f"{key}.scene",
            f"cache/{key}.dlabel.nii": CACHE / f"{key}.dlabel.nii"})
    panels = []
    for i in range(1, len(_PANELS) + 1):
        png = shot / f"v{i}.png"
        if not png.is_file():
            raise WorkbenchUnavailable(f"wb_command produced no {png}")
        panels.append(_crop(_to_rgba(png)))
    views = _combine(panels)
    np.savez_compressed(npz, **views)
    (CACHE / f"{key}.dlabel.nii").unlink(missing_ok=True)
    (WB / f"{key}.scene").unlink(missing_ok=True)
    return views


def render_values(values, cmap, vmin, vmax, **kw) -> dict:
    return render_rgba(colours_for(values, cmap, vmin, vmax), **kw)


class _NativeImage(AxesImage):
    """An image that is handed over as it is.  When the array has exactly the
    pixels of its box at the renderer's resolution - the case `place_native`
    prepares - every backend copies it (nearest neighbour at 1:1 is a copy).
    Otherwise Agg filters it (a PNG at another dpi, the tight crop: a bare
    copy would alias) and the vector backends embed the array itself."""

    def draw(self, renderer, *args, **kwargs):
        box = self.get_window_extent(renderer)
        rows, cols = self.get_array().shape[:2]
        mag = renderer.get_image_magnification()        # 1 for Agg, dpi / 72 for PDF and SVG
        fits = max(abs(box.width * mag - cols), abs(box.height * mag - rows)) < 0.01
        if renderer.option_scale_image():               # PDF, SVG, PS
            # 'none' would also embed the array, but tags it `image-rendering: pixelated`
            # in SVG, and a browser then decimates a 600 dpi picture on screen
            self.set_interpolation("nearest" if fits else "none")
        else:
            on_grid = max(abs(box.x0 - round(box.x0)), abs(box.y0 - round(box.y0))) < 0.01
            self.set_interpolation("nearest" if fits and on_grid else "bilinear")
        super().draw(renderer, *args, **kwargs)


def place_native(fig, img, x: float, y: float, w: float, h: float, dpi: int = RASTER_DPI):
    """Put an RGBA picture into the mm box (x, y, w, h) without letting
    matplotlib resample it: the box is moved onto the pixel grid of the page
    (by less than half a pixel), the picture is resampled once to exactly
    those pixels, and that array is what every output format receives.

    `dpi` is the resolution of the PNG.  The grid is that of
    `max(dpi, RASTER_DPI)`, the resolution `style.save` gives the rasters of
    the PDF and SVG, so the vector files never carry less than the PNG; a PNG
    below it is filtered down from the same array.  Returns the axes."""
    from PIL import Image
    W, H = S.size_mm(fig)
    k = max(int(dpi), RASTER_DPI) / 25.4
    # the pixels matplotlib itself gave such a box: size rounded up, corner rounded
    cols, rows = max(1, int(np.ceil(w * k - 1e-6))), max(1, int(np.ceil(h * k - 1e-6)))
    left = int(round(x * k))
    bottom = int(round((H - y - h) * k))        # Agg counts rows from the bottom edge of the page
    if (rows, cols) != img.shape[:2]:
        # the triangle filter over the whole footprint, colour and alpha each on its
        # own: what matplotlib computed when it resampled the picture at draw time
        size = (cols, rows)
        rgb = Image.fromarray(np.ascontiguousarray(img[..., :3])).resize(size, Image.BILINEAR)
        alpha = Image.fromarray(np.ascontiguousarray(img[..., 3])).resize(size, Image.BILINEAR)
        img = np.dstack([np.asarray(rgb), np.asarray(alpha)])
    # a hair under the whole pixel count: matplotlib rounds a box of n + 1e-13 px up to n + 1
    eps = 1e-3
    ax = fig.add_axes([left / k / W, bottom / k / H, (cols - eps) / k / W, (rows - eps) / k / H])
    im = _NativeImage(ax, interpolation="none", extent=(0, cols, rows, 0), origin="upper")
    im.set_data(img)
    ax.add_image(im)
    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.set_axis_off()
    return ax


def place_row(fig, images: list, x: float, y: float, h: float, gap: float = 0.8,
              dpi: int | None = RASTER_DPI) -> float:
    """Lay images on one row at height `h` mm (each keeps its aspect); returns the right edge.
    `dpi` is the resolution the PNG of the page will be saved at (see
    `place_native`); None leaves the resampling to matplotlib at draw time, as before."""
    cx = x
    for img in images:
        w = h * img.shape[1] / img.shape[0]
        if dpi:
            place_native(fig, img, cx, y, w, h, dpi)
        else:
            ax = S.ax_mm(fig, cx, y, w, h)
            ax.imshow(img, interpolation="bilinear", rasterized=True)
            ax.set_axis_off()
        cx += w + gap
    return cx - gap


def row_width(images: list, h: float, gap: float = 0.8) -> float:
    return sum(h * img.shape[1] / img.shape[0] for img in images) + gap * (len(images) - 1)


def surface_figure(rows: list[dict], *, view_set: str = "row5", row_h: float = 12.0,
                   surface: str = "inflated", lighting: bool = True, dlabel: Path = DEFAULT_DLABEL,
                   colorbar: bool = True, share_scale: bool = False, title: str | None = None,
                   gap_mm: float = 0.8, margin_mm: float = 1.5, legend_entries=None,
                   renderer: str = "auto", dpi: int | None = RASTER_DPI) -> tuple:
    """Stack of surface-map rows.

    rows = [{'title': str, 'values': (N,), 'cmap': name, 'vmin': v, 'vmax': v,
             'ticks': [...], 'rgba': optional (N,4) for categorical maps}, ...]
    legend_entries = [(colour, label), ...] draws a swatch legend under the maps
    (categorical maps).  `renderer`: 'wb', 'mpl' or 'auto' (see `pick_renderer`;
    one renderer draws the whole figure).  `dpi`: the resolution the PNG will be
    saved at - the renders are prepared for the page's pixel grid (`place_native`);
    None = resampled by matplotlib at draw time, as before.  Returns (fig, report).
    """
    views = VIEW_SETS[view_set]
    colours = [r["rgba"] if r.get("rgba") is not None
               else colours_for(r["values"], S.get_cmap(r["cmap"]), r["vmin"], r["vmax"]) for r in rows]
    used, note = pick_renderer(renderer, colours, surface=surface, lighting=lighting, dlabel=dlabel)
    if note:
        print(f"note: {note}")
    rendered = []
    for rgba in colours:
        imgs = render_rgba(rgba, surface=surface, lighting=lighting, dlabel=dlabel, renderer=used)
        rendered.append([imgs[v] for v in views])
    grid = view_set == "grid"
    if grid:
        per_row = 2
        widths = [max(row_width(im[:2], row_h, gap_mm), row_width(im[2:], row_h, gap_mm)) for im in rendered]
        row_block = 2 * row_h + gap_mm
    else:
        widths = [row_width(im, row_h, gap_mm) for im in rendered]
        row_block = row_h
    title_mm = 3.4 if title else 0.0
    label_mm = 3.0 if any(r.get("title") for r in rows) else 0.6
    cb_w, cb_gap, cb_label = 1.6, 2.2, 0.0
    if colorbar:
        quant_rows = [r for r in rows if r.get("rgba") is None]
        if quant_rows:
            cb_label = max(
                S.colorbar_extent_mm(
                    r.get("ticks") or ([r["vmin"], 0, r["vmax"]]
                                       if r["vmin"] < 0 < r["vmax"] else [r["vmin"], r["vmax"]]),
                    r.get("cbar_label"))
                for r in quant_rows)
    W = margin_mm + max(widths) + (cb_gap + cb_w + cb_label if colorbar else 0.0) + margin_mm
    legend_mm = 0.0
    if legend_entries:
        n_cols, col_mm = S.legend_columns(W - 2 * margin_mm, [l for _, l in legend_entries])
        legend_mm = 2.6 * int(np.ceil(len(legend_entries) / n_cols)) + 1.0
    H = margin_mm + title_mm + len(rows) * (label_mm + row_block) + (len(rows) - 1) * 1.2 \
        + legend_mm + margin_mm
    fig = S.new_figure(W, H)
    if title:
        S.text_mm(fig, margin_mm, margin_mm + 2.4, title, fontweight="bold")
    y = margin_mm + title_mm
    report = {"kind": "surface", "view_set": view_set, "surface": surface, "lighting": lighting,
              "renderer": renderer_id(used),
              "surface_renderer": {"requested": renderer, "used": used, "note": note},
              "raster": ({"dpi": max(int(dpi), RASTER_DPI),
                          "placement": "resampled once to the page's pixel grid, embedded as is"}
                         if dpi else {"dpi": None, "placement": "resampled by matplotlib when drawn"}),
              "rows": [], "size_mm": [W, H]}
    right = 0.0
    for r, imgs in zip(rows, rendered):
        if r.get("title"):
            S.text_mm(fig, margin_mm, y + 2.2, r["title"])
        y += label_mm
        if grid:
            e1 = place_row(fig, imgs[:2], margin_mm, y, row_h, gap_mm, dpi)
            e2 = place_row(fig, imgs[2:], margin_mm, y + row_h + gap_mm, row_h, gap_mm, dpi)
            right = max(right, e1, e2)
        else:
            right = max(right, place_row(fig, imgs, margin_mm, y, row_h, gap_mm, dpi))
        if colorbar and r.get("rgba") is None:
            lo, hi = r["vmin"], r["vmax"]
            S.vcolorbar(fig, margin_mm + max(widths) + cb_gap, y + 0.8, cb_w, row_block - 1.6,
                        S.get_cmap(r["cmap"]), lo, hi,
                        ticks=r.get("ticks") or ([lo, 0, hi] if lo < 0 < hi else [lo, hi]),
                        label=r.get("cbar_label"))
        report["rows"].append({"title": r.get("title"), "cmap": r.get("cmap"),
                               "vmin": r.get("vmin"), "vmax": r.get("vmax"),
                               "n_nan": int(np.sum(~np.isfinite(np.asarray(r["values"], float))))
                               if r.get("values") is not None else 0})
        y += row_block + 1.2
    if legend_entries:
        S.swatch_legend(fig, margin_mm + 0.5, y - 1.2 + 0.6, legend_entries, columns=n_cols, col_mm=col_mm)
    report["size_mm"] = [W, H]
    report["layout"] = S.layout_check(fig)
    return fig, report


def clear_cache() -> int:
    n = 0
    for d in (RENDERS, CACHE):
        if d.is_dir():
            for p in d.iterdir():
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
                n += 1
    return n
