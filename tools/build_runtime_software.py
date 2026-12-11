"""Build the Linux release's native extensions and patched sources from a reference installation."""
import argparse
import ast
import csv
import gzip
import hashlib
import io
import re
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
from install_runtime import LOCKS, PROFILES, digest

GITHUB = "https://raw.githubusercontent.com/"
EDITOR = GITHUB + "Lxiangyue/GaussianAvatar-Editor/0817cd8ec6ffd060caf4a76ecf987d5cd2b46b8c/"
VHAP = GITHUB + "ShenhanQian/VHAP/6e1e770e221d3c3d24498719308d21bd9e6e4c27/"
GA = GITHUB + "ShenhanQian/GaussianAvatars/29b0021308d45c6dce0b522044a4893e189c7a23/"
EDITOR_INPUTS = {
    "mesh_renderer/__init__.py", "scene/flame_gaussian_model.py", "scene/gaussian_model.py", "utils/viewer_utils.py",
    "utils/graphics_utils.py", "utils/vector_ops.py", "utils/thmodel.py", "utils/loss_utils.py",
}
EMMA_SOURCES = LOCKS / "ems4d-sources.txt"
EDITOR_HELPERS = json.loads((LOCKS / "editor-helpers.json").read_text())
EDITOR_MODULES = {"local_renderer.py", "optimizer_args.py", *EDITOR_HELPERS}


def include_editor_file(path):
    """Keep the importable renderer and model, plus the required fitting helpers."""
    if path.suffix != ".py":
        return True
    if len(path.parts) == 1:
        return path.name in EDITOR_MODULES
    return path.parts[0] != "tools"


def trim_editor_module(content, symbols):
    """Select the helpers at archive build time without rewriting their bodies."""
    source = content.decode()
    lines = source.splitlines(keepends=True)
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    nodes = ast.parse(source).body
    missing = set(symbols) - {node.name for node in nodes if isinstance(node, definitions)}
    if missing:
        raise ValueError(f"required editor helpers are missing: {sorted(missing)}")
    for node in reversed(nodes):
        if isinstance(node, definitions) and node.name not in symbols:
            start = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
        elif isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'":
            start = node.lineno
        else:
            continue
        del lines[start - 1:node.end_lineno]
    trimmed = re.sub(r"\n{4,}", "\n\n\n", "".join(lines)).rstrip() + "\n"
    compile(trimmed, "<editor helper module>", "exec")
    return trimmed.encode()


def public_source(name, path):
    """Remove lab-only paths from retained preprocessing helpers."""
    content = path.read_bytes()
    if name.endswith(".py") and "/ems4d/tools/" in name:
        source = content.decode()
        file = Path(name).name
        if file == "build_uv_consensus_texture.py":
            return subprocess.run(
                ["patch", "--batch", "--forward", "--silent", "--fuzz=0", "--reject-file=-", "--output=-",
                 "--input", str(LOCKS / "uv-consensus.patch"), str(path)],
                check=True, stdout=subprocess.PIPE,
            ).stdout
        if file == "distill_mesh_texture.py" and "DEFAULT_SOURCE_PATH =" in source:
            start = source.index("DEFAULT_SOURCE_PATH =")
            end = source.index("DEFAULT_TARGET_DIR", start)
            source = source[:start] + source[end:]
            source = re.sub(r"default=DEFAULT_(SOURCE_PATH|CHECKPOINT|ALIGNED_OBJ)", "required=True", source)
        if file == "vhap_front_render.py" and "VHAP_ROOT =" in source:
            start = source.index("VHAP_ROOT =")
            end = source.index("from vhap.util.render_nvdiffrast", start)
            source = (source[:start] + source[end:]).replace("import sys\n", "")
        return source.encode()
    return content


def build(root, output, ga_rasterizer):
    stage = root / "staging"
    deps = stage / "dependencies"
    science = next(deps.glob("emms-scientific-runtime-*"))
    ga = science / "third_party/GaussianAvatar-Editor"
    vhap = next(deps.glob("emms-vhap-preprocess-*"))
    target = next((stage / "assets").glob("target-preprocess-assets-*"))
    shared = next((stage / "assets").glob("scientific-assets-*"))
    software, models, star_files = {}, {}, {}

    def add(path, destination=None):
        destination = destination or path.relative_to(root)
        if path.is_symlink() or not path.is_file() or Path(destination).is_absolute() or ".." in Path(destination).parts:
            raise ValueError(f"unsafe software file: {path}")
        software[str(destination)] = path

    def model(path, source, **origin):
        key = str(source)
        if key not in models:
            models[key] = dict(source=key, sha256=digest(path), destinations=[], **origin)
        elif digest(path) != models[key]["sha256"]:
            raise ValueError(f"different assets mapped to {source}")
        models[key]["destinations"].append(path.relative_to(root).as_posix())

    def sources(path):
        for file in sorted(path.rglob("*")):
            relative = file.relative_to(path)
            if any(k in relative.parts for k in ("__pycache__", ".git", "submodules", "tests", "examples")):
                continue
            if not file.is_file():
                continue
            rel = relative.as_posix()
            if path == ga and not include_editor_file(relative):
                continue
            if rel == "vhap/img_preprocess_video.py":
                continue  # Unused lab video utility with private background paths.
            if path == ga and rel in EDITOR_INPUTS:
                model(file, "upstream/editor/" + rel, url=EDITOR + rel)
            elif path == ga and rel in {"flame_model/flame.py", "flame_model/lbs.py"}:
                model(file, "upstream/ga/" + rel, url=GA + rel)
            elif rel.startswith("vhap/") and file.suffix == ".py":
                model(file, "upstream/vhap/" + rel, url=VHAP + rel.replace("vhap/img_", "vhap/"))
            elif file.suffix in {".py", ".cpp", ".cu", ".cuh", ".h", ".inl", ".hpp"} or file.name.startswith(("LICENSE", "COPYING")):
                add(file)

    emma_sources = EMMA_SOURCES.read_text().splitlines()
    for relative in emma_sources:
        add(science / relative)
    sources(ga)
    sources(science / "third_party/VHAP")
    for project in ("diff-gaussian-rasterization", "nvdiffrast"):
        for notice in (ga / "submodules" / project).glob("LICENSE*"):
            add(notice)
    for name in ("setup.py", "ext.cpp", "spatial.cu", "spatial.h", "simple_knn.cu", "simple_knn.h"):
        rel = "submodules/simple-knn/" + name
        model(ga / rel, "upstream/simple-knn/" + name, url=EDITOR + rel)

    repo = LOCKS.parents[1]
    add(repo / "LICENSE", Path("notices/LICENSE"))
    licenses = repo / "LICENSES"
    for notice in sorted([*licenses.glob("*.md"), *licenses.glob("*.txt")]):
        add(notice, Path("notices/LICENSES") / notice.name)

    sources(vhap)
    for name in ("geffnet-*", "nvdiffrast-v0.3.3-vhap-*"):
        sources(next(deps.glob(name)))
    # Only executable sources, model configuration and notices from preprocessing.
    for f in sorted(target.rglob("*")):
        if not f.is_file(): continue
        rel = f.relative_to(target / "models")
        if rel.parts[:2] == ("star", "root"):
            star_files[rel.relative_to("star/root").as_posix()] = digest(f)
            continue
        if rel.parts[0] == "dsine" and f.suffix in {".py", ".md", ".txt"}:
            remote = (rel.relative_to("dsine/root") if rel.parts[1] == "root"
                      else Path("projects/dsine") / rel.relative_to("dsine"))
            model(f, Path("upstream/dsine") / remote,
                  url="https://raw.githubusercontent.com/baegwangbin/DSINE/ef0c2afa32b4dd19cb8ca4567c652802cd92591c/" + remote.as_posix())
            continue
        if f.suffix in {".py", ".txt", ".json", ".md"} or f.name.startswith("LICENSE"):
            add(f)
        else:
            model(f, Path("preprocessing") / rel)
    for tree in [shared / "models" / "vhap/flame", vhap / "asset/flame",
                 science / "third_party/GaussianAvatar-Editor/flame_model/assets/flame"]:
        for f in sorted(tree.iterdir()):
            if not f.is_file() or f.name == "head_template_mesh_teeth_5143.obj": continue
            src = Path("flame") / f.name
            if tree.parts[-3] == "flame_model" and f.name == "head_template_mesh.obj":
                src = Path("ga") / f.name
            model(f, src)
    flux = next((shared / "models/flux2").iterdir())
    for f in sorted(flux.rglob("*")):
        if f.is_file(): model(f, Path("flux2") / f.relative_to(flux))
    for receipt in (root / "runtime/asset-capture-receipts/scientific").glob("*.json"):
        add(receipt)

    for profile in PROFILES:
        spec = json.loads((LOCKS / (profile + ".json")).read_text())
        site = root / "runtime/envs" / spec["directory"] / "lib/python3.10/site-packages"
        shim = site / "sitecustomize.py"
        if shim.exists(): add(shim)
        for dist in spec["overlays"]:
            info = site / dist
            for name, *_ in csv.reader((info / "RECORD").open()):
                rel = Path(name)
                if (rel.is_absolute() or ".." in rel.parts or "__pycache__" in rel.parts or
                    rel.name in {"direct_url.json", "RECORD"} or "__editable__" in name):
                    continue
                f = site / rel
                if f.is_file() and not f.is_symlink(): add(f)
        if profile == "ga":
            for f in (ga_rasterizer / "__init__.py", *ga_rasterizer.glob("_C*.so")):
                add(f, site.relative_to(root) / "diff_gaussian_rasterization" / f.name)
            if len(list(ga_rasterizer.glob("_C*.so"))) != 1:
                raise ValueError("provide the Torch 2.3 Gaussian rasterizer package with its compiled extension")

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists(): raise FileExistsError(output)
    helper_digests = {}
    with TemporaryDirectory(dir=output.parent) as tmp:
        archive = Path(tmp) / output.name
        with archive.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as gz, tarfile.open(fileobj=gz, mode="w|") as tar:
            for key, path in sorted(software.items()):
                info = tarfile.TarInfo(key)
                info.mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
                if path.is_relative_to(science / "ems4d"):
                    relative = path.relative_to(science).as_posix()
                    data = public_source(key, path)
                    helper_digests[relative] = hashlib.sha256(data).hexdigest()
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                elif path.parent == ga and path.name in EDITOR_HELPERS:
                    data = trim_editor_module(path.read_bytes(), EDITOR_HELPERS[path.name])
                    relative = path.relative_to(science).as_posix()
                    helper_digests[relative] = hashlib.sha256(data).hexdigest()
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                else:
                    info.size = path.stat().st_size
                    with path.open("rb") as src:
                        tar.addfile(info, src)
        archive.rename(output)
    result = dict(software_sha256=digest(output), software_files=len(software), models=list(models.values()),
                  star=dict(url="https://codeload.github.com/ShenhanQian/STAR/tar.gz/be3c8605efb03849c23093f12b9bb87908a7a4d6",
                            sha256="1f1c3e779efbb9a3825ef9b2bb8ba46f83b3d2bb44dc8a79adafdac94aa235c7", file="star-source.tar.gz",
                            destination=str((target / "models/star/root").relative_to(root)), files=star_files))
    (LOCKS / "resources.json").write_text(json.dumps(result, indent=2) + "\n")
    lock = LOCKS.parent / "scientific-runtime-lock.json"
    document = json.loads(lock.read_text())
    document.pop("lock_sha256")
    document["required_entrypoints"] = {
        name: digest for name, digest in document["required_entrypoints"].items()
        if not name.startswith("ems4d/")
    } | helper_digests
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    document["lock_sha256"] = hashlib.sha256(payload.encode()).hexdigest()
    lock.write_text(json.dumps(document, indent=2) + "\n")
    print(f"{output}: {len(software)} software files, {len(models)} separate model inputs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--resource-root", type=Path, required=True)
    p.add_argument("--ga-rasterizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    build(a.resource_root.resolve(), a.output.resolve(), a.ga_rasterizer.resolve())
