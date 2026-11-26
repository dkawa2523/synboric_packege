"""Typeset saved display equations with a pinned, entirely local Node renderer."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

ET.register_namespace("", "http://www.w3.org/2000/svg")
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")

RENDERER_DIRECTORY = Path(__file__).with_name("math_render")


def renderer_identity():
    """Validate shipped runtime bytes, not just the npm dependency declaration."""
    root = RENDERER_DIRECTORY / "vendor"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("node_version") != "24.18.0":
        raise ValueError("Unsupported equation renderer manifest")
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if any(path.is_symlink() for path in root.rglob("*")) or actual != {*manifest["files"], "manifest.json"}:
        raise ValueError("Equation renderer assets differ from its pinned manifest inventory")
    for name, record in manifest["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError("Equation renderer asset is missing: " + name)
        content = path.read_bytes()
        if len(content) != record["size_bytes"] or hashlib.sha256(content).hexdigest() != record["sha256"]:
            raise ValueError("Equation renderer asset differs from its pinned manifest: " + name)
    return dict(node=manifest["node_version"], mathjax="4.1.3", font="mathjax-tex 4.1.3",
                manifest_sha256=hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
                em_px=16, ex_px=8, font_cache="none", numeric_precision=6)


def validate_math_svg(svg, identity="saved-equation"):
    """Require portable glyph paths and local references before embedding SVG."""
    if not isinstance(svg, str) or "<!" in svg:
        raise ValueError("Equation renderer did not return a data-only SVG")
    root = ET.fromstring(svg)
    if root.tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError("Equation renderer returned a non-SVG document")
    ids = {}
    references = []
    prefix = "eq-" + hashlib.sha256(identity.encode()).hexdigest()[:20] + "-"
    allowed = {"svg", "g", "path", "defs", "rect", "line", "circle", "ellipse", "polyline", "polygon", "use", "title", "desc", "metadata"}
    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1]
        if element.tag != "{http://www.w3.org/2000/svg}" + tag or tag not in allowed or element.get("data-mml-node") == "merror":
            raise ValueError("Equation SVG contains a font fallback, error or external content")
        if "id" in element.attrib:
            name = element.attrib["id"]
            if name in ids:
                raise ValueError("Equation SVG contains duplicate element IDs")
            # IDs are local names, not geometry. Repeated validation must not
            # grow prefixes or make the same image differ by its caller's IDs.
            ids[name] = prefix + str(len(ids))
        for key, value in element.attrib.items():
            local_key = key.rsplit("}", 1)[-1].lower()
            if local_key.startswith("on") or (local_key == "href" and not value.startswith("#")):
                raise ValueError("Equation SVG has an external or executable reference")
            if local_key == "href":
                references.append(value[1:])
            if "url(" in value.lower() or "@import" in value.lower():
                raise ValueError("Equation SVG depends on external styles")
    if not set(references) <= ids.keys():
        raise ValueError("Equation SVG references content outside its local glyph paths")
    for element in root.iter():
        for key, value in list(element.attrib.items()):
            local_key = key.rsplit("}", 1)[-1].lower()
            if local_key == "id":
                element.set(key, ids[value])
            elif local_key == "href":
                element.set(key, "#" + ids[value[1:]])
            elif local_key == "aria-labelledby":
                element.set(key, " ".join(ids.get(name, name) for name in value.split()))
    return ET.tostring(root, encoding="unicode")



@lru_cache(maxsize=1)
def _noto_text_font():
    import fontTools
    from fontTools.ttLib import TTCollection, TTFont

    candidates = [Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]
    if os.name == "nt":
        candidates.append(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/NotoSansJP-VF.ttf")
    chosen = None
    for path in candidates:
        if not path.is_file():
            continue
        faces = TTCollection(path, lazy=True).fonts if path.suffix.lower() == ".ttc" else [TTFont(path, lazy=True)]
        for index, font in enumerate(faces):
            family = font["name"].getDebugName(16) or font["name"].getDebugName(1)
            if family in {"Noto Sans CJK JP", "Noto Sans JP"}:
                chosen = path, index, font, family
                break
        if chosen:
            break
    if chosen is None:
        raise RuntimeError("Original-name equation glyphs require Noto Sans CJK JP and fonttools; no font fallback is published")
    path, face, font, family = chosen
    location = {axis.axisTag: 400 for axis in font["fvar"].axes if axis.axisTag == "wght"} if "fvar" in font else {}
    glyphs = font.getGlyphSet(location=location)
    cmap = font.getBestCmap()
    upem = font["head"].unitsPerEm
    return {"path": path, "face": face, "font": font, "family": family, "glyphs": glyphs,
            "cmap": cmap, "upem": upem, "glyph_cache": {}, "identity": {
                "family": family, "face_index": face, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "weight": 400, "fonttools": fontTools.__version__,
                "scope": "Original-name text outlined into paths; no ambient font is needed to view this SVG"}}


@lru_cache(maxsize=8192)
def text_width(value, size):
    """Measure the same regular Noto glyphs used by saved figure text."""
    saved = _noto_text_font()
    cmap, glyphs = saved["cmap"], saved["glyphs"]
    total = 0
    for char in str(value):
        if ord(char) not in cmap or not char.isprintable():
            raise RuntimeError(f"Noto JP has no supported figure glyph for U+{ord(char):04X}; the original text is retained in text output")
        total += glyphs[cmap[ord(char)]].width
    return total * size / saved["upem"]



def figure_glyph_atlas(texts):
    """Portable metrics and paths from the exact font used by both renderers."""
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.svgPathPen import SVGPathPen

    saved = _noto_text_font()
    # All display labels and the tick grammar come from the shared JS owner.
    characters = set()
    characters.update(character for value in texts for character in str(value) if character.isprintable())
    glyphs = {}
    for character in sorted(characters):
        text_width(character, 1)  # Same strict original-character validation.
        name = saved["cmap"][ord(character)]
        if name not in saved["glyph_cache"]:
            glyph = saved["glyphs"][name]
            pen, bounds = SVGPathPen(saved["glyphs"]), BoundsPen(saved["glyphs"])
            glyph.draw(pen)
            glyph.draw(bounds)
            saved["glyph_cache"][name] = pen.getCommands(), bounds.bounds, glyph.width
        commands, bounds, advance = saved["glyph_cache"][name]
        glyphs[character] = {"advance": advance, "bounds": bounds, "path": commands}
    return {"upem": saved["upem"], "identity": saved["identity"], "glyphs": glyphs}


def _outline_text(svg):
    """Resolve MathJax's internal text boxes to explicit Noto JP glyph paths.

    The fallback is never published: unsupported glyphs/styles fail here and
    the unchanged strict SVG validator still accepts paths/local references only.
    """
    root = ET.fromstring(svg)
    text_nodes = [element for element in root.iter() if element.tag == "{http://www.w3.org/2000/svg}text"]
    if not text_nodes:
        return svg, None
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.svgPathPen import SVGPathPen

    saved_font = _noto_text_font()
    glyphs, cmap, upem = (saved_font[key] for key in ("glyphs", "cmap", "upem"))
    parents = {child: parent for parent in root.iter() for child in parent}
    used = set()
    glyph_cache = saved_font["glyph_cache"]
    namespace = "{http://www.w3.org/2000/svg}"
    for element in text_nodes:
        label = element.text or ""
        if list(element) or element.get("data-variant", "normal") != "normal":
            raise RuntimeError("Equation text requires an unsupported shaped/style glyph sequence")
        size = element.get("font-size", "")
        if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?px", size):
            raise RuntimeError("Equation text has no explicit finite glyph scale")
        scale = float(size[:-2]) / upem
        total, bounds = 0, []
        for char in label:
            code = ord(char)
            if code not in cmap or not char.isprintable():
                raise RuntimeError(f"Noto JP has no supported equation glyph for U+{code:04X}; the original name is retained in text output")
            name = cmap[code]
            if name not in glyph_cache:
                pen, box = SVGPathPen(glyphs), BoundsPen(glyphs)
                glyphs[name].draw(pen)
                glyphs[name].draw(box)
                glyph_cache[name] = pen.getCommands(), box.bounds, glyphs[name].width
            commands, box, advance = glyph_cache[name]
            bounds.append((total, commands, box))
            total += advance
            used.add(char)
        # MathJax reserves a 1000-unit-em unknown-text box. Fit outlines to that
        # box, preserving aspect and baseline rather than clipping CJK ascenders.
        tops = [box[3] for _, _, box in bounds if box]
        bottoms = [box[1] for _, _, box in bounds if box]
        if tops and max(tops) > 0:
            scale = min(scale, 750 / max(tops))
        if bottoms and min(bottoms) < 0:
            scale = min(scale, 250 / -min(bottoms))
        if total > 0:
            scale = min(scale, len(label) * 1000 / total)
        attributes = {key: value for key, value in element.attrib.items() if key not in {"font-size", "font-family"}}
        attributes["data-original-name"] = label
        group = ET.Element(namespace + "g", attributes)
        body = ET.SubElement(group, namespace + "g", {"transform": f"scale({scale:.17g},{-scale:.17g})"})
        for offset, commands, _ in bounds:
            ET.SubElement(body, namespace + "path", {"d": commands, "transform": f"translate({offset},0)"})
        group.tail = element.tail
        parent = parents[element]
        index = list(parent).index(element)
        parent.remove(element)
        parent.insert(index, group)
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    identity = {**saved_font["identity"], "characters": "".join(sorted(used))}
    return ET.tostring(root, encoding="unicode"), identity

def render_math_equations(items, *, width_px=960, max_wall_seconds=None):
    """Render all requested lines in bounded Node batches, with no expression execution.

    Each item contains an arbitrary unique string id and generated LaTeX. The
    result maps ids to SVG, explicit dimensions and the verified renderer identity.
    Rendering failure raises; callers retain their existing atomic-publication boundary.
    """
    items = list(items)
    if not items:
        return {}
    if isinstance(width_px, bool) or not isinstance(width_px, (int, float)) or not 200 <= width_px <= 4000:
        raise ValueError("Equation rendering width must be 200..4000 pixels")
    ids = [item.get("id") for item in items]
    if any(not isinstance(name, str) or not name for name in ids) or len(set(ids)) != len(ids):
        raise ValueError("Equation rendering requires unique, nonempty IDs")
    if any(not isinstance(item.get("latex"), str) or not item["latex"] for item in items):
        raise ValueError("Equation rendering requires nonempty generated LaTeX")
    identity = renderer_identity()
    node = shutil.which("node")
    if node is None:
        raise RuntimeError("Equation figures/HTML require Node 24.18.0. Use the existing Docker profile, or export text/CSV with figures=False and include_html=False.")
    environment = {key: value for key, value in os.environ.items() if key not in {"NODE_PATH", "NODE_OPTIONS"}}
    # MathJax retains per-conversion objects in one process. Bound each process,
    # rather than its scientific inputs or the number of published equations.
    batches, batch, characters = [], [], 0
    for item in items:
        if batch and (len(batch) >= 64 or characters + len(item["latex"]) > 64_000):
            batches.append(batch)
            batch, characters = [], 0
        batch.append(item)
        characters += len(item["latex"])
    if batch:
        batches.append(batch)
    deadline = time.monotonic() + (max_wall_seconds if max_wall_seconds is not None else max(30, len(items) * 2))
    result = {}
    for batch in batches:
        payload = "".join(json.dumps({**item, "width": width_px}, ensure_ascii=True) + "\n" for item in batch)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("Equation rendering did not complete; no presentation result was published")
        try:
            completed = subprocess.run(
                [node, "--max-old-space-size=512", str(RENDERER_DIRECTORY / "renderer.mjs")],
                input=payload, capture_output=True, text=True, encoding="utf-8", env=environment,
                timeout=remaining, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RuntimeError("Equation rendering did not complete; no presentation result was published") from error
        if completed.returncode:
            raise RuntimeError("Equation rendering failed: " + completed.stderr.strip()[-6000:])
        batch_ids = {item["id"] for item in batch}
        returned = set()
        for line in completed.stdout.splitlines():
            item = json.loads(line)
            name = item.get("id")
            if name not in batch_ids or name in result:
                raise ValueError("Equation renderer returned an unexpected or repeated ID")
            if not all(isinstance(item.get(key), (int, float)) and 0 < item[key] <= 20000 for key in ("width", "height")):
                raise ValueError("Equation renderer dimensions exceed the supported sheet size; use bounded display subexpressions")
            item["svg"], text_font = _outline_text(item["svg"])
            item["svg"] = validate_math_svg(item["svg"], name)
            item.pop("font_fallback", None)
            result[name] = {**item, "renderer": {**identity, **({"outlined_text_font": text_font} if text_font else {})}}
            returned.add(name)
        if returned != batch_ids:
            raise ValueError("Equation renderer did not return every requested equation")
    if set(result) != set(ids):
        raise ValueError("Equation renderer did not return every requested equation")
    return result


def svg_dimensions(svg):
    root = ET.fromstring(svg)
    values = [root.get(key, "") for key in ("width", "height")]
    if not all(re.fullmatch(r"[0-9]+(?:\.[0-9]+)?px", value) for value in values):
        raise ValueError("Equation SVG dimensions must be explicit positive pixels")
    return tuple(float(value[:-2]) for value in values)


def compile_math_atlas(images):
    """Share glyph geometry across different equations, preserving SVG paint/layout."""
    namespace = "{http://www.w3.org/2000/svg}"
    ET.register_namespace("", namespace[1:-1])
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    glyphs, assets, glyph_index = {}, {}, {}
    for identity, svg in images.items():
        root = ET.fromstring(validate_math_svg(svg, identity))
        parents = {child: parent for parent in root.iter() for child in parent}
        used = set()
        for node in list(root.iter(namespace + "path")):
            commands = node.get("d")
            if commands is None:
                continue
            if commands not in glyph_index:
                key = "eqg" + str(len(glyphs))
                glyph_index[commands] = key
                glyphs[key] = commands
            key = glyph_index[commands]
            used.add(key)
            # Geometry alone is shared. The original transform, paint, role and
            # local ID stay on its placement, so unlike glyph styles do not merge.
            placement = ET.Element(namespace + "use", {**{k: v for k, v in node.attrib.items() if k != "d"}, "href": "#" + key})
            placement.extend(list(node))
            placement.tail = node.tail
            parent = parents[node]
            position = list(parent).index(node)
            parent.remove(node)
            parent.insert(position, placement)
        assets[identity] = {"svg": ET.tostring(root, encoding="unicode"), "glyph_ids": sorted(used)}
        # Validate the exact independent closure, rather than disabling the
        # existing external-reference check for atlas-dependent fragments.
        materialize_math_asset(assets[identity], glyphs, identity)
    return assets, glyphs


def materialize_math_asset(asset, glyphs, identity="math-asset"):
    """Close one shared equation asset into an independently portable SVG."""
    namespace = "{http://www.w3.org/2000/svg}"
    root = ET.fromstring(asset["svg"])
    definitions = ET.Element(namespace + "defs")
    for key in asset["glyph_ids"]:
        if key not in glyphs:
            raise ValueError("Math asset references a missing shared glyph")
        ET.SubElement(definitions, namespace + "path", {"id": key, "d": glyphs[key]})
    root.insert(0, definitions)
    return validate_math_svg(ET.tostring(root, encoding="unicode"), identity)
