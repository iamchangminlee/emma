"""Install the pinned Linux environment, native extensions and locally licensed models."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

LOCKS = Path(__file__).resolve().parents[1] / "environment" / "linux"
PROFILES = ("core", "ga", "vhap", "flux")
SOURCE_EDITS = json.loads((LOCKS / "source-edits.json").read_text())
FLAME_DOWNLOAD = "https://flame.is.tue.mpg.de/download.php"
MANUAL_DOWNLOADS = {
    "flame/flame2023.pkl": ("FLAME 2023 with jaw rotation", FLAME_DOWNLOAD),
    "flame/FLAME_masks.pkl": ("FLAME Vertex Masks", FLAME_DOWNLOAD),
    "preprocessing/star/weights/300W_STARLoss_NME_2_87.pkl": (
        "STAR 300W", "https://drive.google.com/file/d/1NFcZ9jzql_jnn3ulaSzUlyhS05HWB9n_/view?usp=sharing"
    ),
}


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def flame_original(name):
    if Path(name).name in ("flame.py", "lbs.py"):
        return Path("originals") / name.removeprefix("upstream/")


def model_input(root, name):
    """The three manual downloads also work in the original nested layout."""
    path = root / name
    if name in MANUAL_DOWNLOADS and not path.is_file():
        return root / path.name
    return path


def print_download_links(models, assets):
    root = models or Path("$EMMA_MODELS")
    print("Required downloads (sign in to FLAME and extract the .pkl files):")
    for name, (label, url) in MANUAL_DOWNLOADS.items():
        print(f"{label}: {url}\n  Save as {model_input(root, name)}")
    print("Optional source downloads (fetched automatically if absent, see LICENSES/README.md):")
    star = assets["star"]
    print(f"{star['url']}\n  Save as {root / 'originals' / star['file']}")
    for item in assets["models"]:
        original = flame_original(item["source"])
        if original:
            print(f"{item['url']}\n  Save as {root / original}")


def check_manual_downloads(root, assets):
    hashes = {item["source"]: item["sha256"] for item in assets["models"]}
    errors = []
    for name, (label, url) in MANUAL_DOWNLOADS.items():
        path = model_input(root, name)
        if not path.is_file():
            reason = "missing"
        elif digest(path) != hashes[name]:
            reason = "wrong checksum"
        else:
            continue
        errors.append(f"{label} ({reason}): {url}\n  Save as {path}")
    if errors:
        raise ValueError("Download the following files first (see docs/install.md):\n" + "\n".join(errors))


def apply_source_edits(path, name):
    """Apply only the local additions, using zero-based line ranges in a pinned upstream file."""
    change = SOURCE_EDITS.get(name)
    if change is None:
        return
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != change["upstream_sha256"]:
        raise ValueError(f"unexpected upstream revision for {name}")
    lines = data.decode().splitlines(keepends=True)
    # Work backwards so every offset still refers to the original file.
    for edit in reversed(change["edits"]):
        lines[edit["start"]:edit["stop"]] = edit["lines"]
    path.write_bytes("".join(lines).encode())


def obtain(record, cache, offline):
    expected = record["sha256"]
    if len(expected) != 64:
        raise ValueError("release artifact is missing its SHA-256 pin")
    name = record.get("file") or unquote(urlsplit(record["url"]).path.split("/")[-1])
    output = cache / expected / name
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file() and digest(output) == expected:
        return output
    if offline:
        raise ValueError(f"missing or invalid cached download: {output}")
    for attempt in range(3):
        try:
            with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
                scratch = Path(temporary.name)
                try:
                    request = Request(record["url"], headers={"User-Agent": "EMMA-installer"})
                    with urlopen(request, timeout=90) as response:
                        shutil.copyfileobj(response, temporary, 4 << 20)
                    temporary.flush()
                    if digest(scratch) != expected:
                        raise ValueError(f"hash mismatch for {name}")
                    scratch.replace(output)
                finally:
                    scratch.unlink(missing_ok=True)
            return output
        except (OSError, ValueError) as error:
            if attempt == 2:
                raise ValueError(f"failed to acquire {name} from {record['url']}: {error}") from error


def assemble_software(source, destination):
    if not source.is_dir():
        return source
    parts = sorted(source.glob("*.part"))
    if not parts:
        raise ValueError(f"no release archive parts in {source}")
    with destination.open("xb") as output:
        for part in parts:
            with part.open("rb") as stream:
                shutil.copyfileobj(stream, output)
    return destination


def extract_software(archive, root, expected):
    if digest(archive) != expected:
        raise ValueError(f"wrong release archive: {archive}")
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle:
            rel = Path(member.name)
            if not member.isfile() or rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"unexpected archive member: {member.name}")
            dest = root / rel
            if not dest.resolve().is_relative_to(root):
                raise ValueError(f"archive member escapes the prefix: {rel}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                try:
                    with bundle.extractfile(member) as src:
                        shutil.copyfileobj(src, temp)
                    temp.flush()
                    os.chmod(temp.name, member.mode & 0o755)
                    Path(temp.name).replace(dest)
                finally:
                    Path(temp.name).unlink(missing_ok=True)


def install_profile(name, args, state):
    spec = json.loads((LOCKS / f"{name}.json").read_text())
    lock = digest(LOCKS / f"{name}.json")
    prefix = args.prefix / "runtime/envs" / spec["directory"]
    stamp = state / (name + ".done")
    if stamp.is_file() and stamp.read_text() == lock and (prefix / "bin/python").is_file():
        return
    print(f"Installing {name} ({len(spec['conda'])} conda packages, {len(spec['wheels'])} wheels)", flush=True)
    with ThreadPoolExecutor(4) as pool:
        packages = list(pool.map(lambda r: obtain(r, args.cache, args.offline), spec["conda"]))
        wheels = list(pool.map(lambda r: obtain(r, args.cache, args.offline), spec["wheels"]))
    with TemporaryDirectory(dir=state) as tmp:
        explicit = Path(tmp) / "explicit.txt"
        explicit.write_text("@EXPLICIT\n" + "".join(p.as_uri() + "#" + r["md5"] + "\n" for p, r in zip(packages, spec["conda"])))
        existing = (prefix / "conda-meta/history").is_file()
        action = "install" if existing else "create"
        env = dict(os.environ, CONDA_PKGS_DIRS=str(args.cache / "conda-pkgs"), CONDA_NO_PLUGINS="true",
                   CONDA_SOLVER="classic", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
        subprocess.run([args.conda, action, "--offline", "--yes", "--prefix", str(prefix), "--file", str(explicit)], env=env, check=True)
        pip = [str(prefix / "bin/python"), "-m", "pip", "--isolated", "install",
               "--no-deps", "--no-index", "--no-cache-dir", "--no-compile"]
        # VHAP originally installed pip from a wheel. Use that verified wheel to bootstrap itself.
        pip_wheel = next((path for path in wheels if path.name.startswith("pip-")), None)
        if pip_wheel:
            subprocess.run([*pip, "--ignore-installed", str(pip_wheel)],
                           env=dict(env, PYTHONPATH=str(pip_wheel)), check=True)
        subprocess.run([*pip, *map(str, wheels)], env=env, check=True)
    stamp.write_text(lock)


def install_ga_opencv(args):
    # Both upstream wheels own cv2/. The paper used the headless wheel's implementation.
    spec = json.loads((LOCKS / "ga.json").read_text())
    root = args.prefix / "runtime/envs" / spec["directory"]
    binary = root / "lib/python3.10/site-packages/cv2/cv2.abi3.so"
    expected = "68fee49d266a95e730c1cb17d913a39a93ab5c50bee1581600f453026f9c7b8d"
    if binary.is_file() and digest(binary) == expected:
        return
    headless = next(wheel for wheel in spec["wheels"] if wheel["file"].startswith("opencv_python_headless-"))
    wheel = obtain(headless, args.cache, args.offline)
    subprocess.run([str(root / "bin/python"), "-m", "pip", "--isolated", "install", "--force-reinstall",
                    "--no-deps", "--no-index", "--no-cache-dir", "--no-compile", str(wheel)], check=True)
    if digest(binary) != expected:
        raise ValueError("GA OpenCV binary differs from the pinned headless implementation")


def install_star(root, spec, cache, offline, scratch, models):
    archive = models / "originals" / spec["file"]
    if not archive.is_file():
        archive = obtain(spec, cache, offline)
    elif digest(archive) != spec["sha256"]:
        raise ValueError(f"wrong STAR archive checksum: {archive}\nDownload from {spec['url']}")
    target = root / spec["destination"]
    with TemporaryDirectory(dir=scratch) as tmp:
        stage = Path(tmp)
        with tarfile.open(archive) as bundle:
            for rel in spec["files"]:
                member = bundle.getmember("STAR-be3c8605efb03849c23093f12b9bb87908a7a4d6/" + rel)
                if not member.isfile():
                    raise ValueError(f"unexpected STAR entry: {rel}")
                dest = stage / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)
        for rel, sha in spec["files"].items():
            apply_source_edits(stage / rel, rel)
            if digest(stage / rel) != sha:
                raise ValueError(f"STAR source differs after patching: {rel}")
        shutil.copytree(stage, target, dirs_exist_ok=True)


def build_simple_knn(root, records, state):
    """Compile the provider's CUDA extension against each of the two Torch ABIs."""
    sources = [r for r in records if r["source"].startswith("upstream/simple-knn/")]
    source_key = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    for profile in ("core", "ga"):
        lock = LOCKS / f"{profile}.json"
        prefix = root / "runtime/envs" / json.loads(lock.read_text())["directory"]
        package = prefix / "lib/python3.10/site-packages/simple_knn"
        package.mkdir(exist_ok=True)
        stamp = state / f"simple-knn-{profile}.done"
        binary = package / "_C.cpython-310-x86_64-linux-gnu.so"
        key = f"{source_key} {digest(lock)}"
        if binary.is_file() and stamp.is_file() and stamp.read_text() == f"{key} {digest(binary)}":
            continue
        print(f"Building simple-knn for {profile}", flush=True)
        env = dict(os.environ, CUDA_HOME="/usr/local/cuda-11.8", TORCH_CUDA_ARCH_LIST="8.6",
                   PATH=f"{prefix}/bin:/usr/local/cuda-11.8/bin:/usr/bin:/bin",
                   PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="")
        with TemporaryDirectory(dir=state) as tmp:
            build = Path(tmp)
            for item in sources:
                src = root / item["destinations"][0]
                shutil.copyfile(src, build / src.name)
            (build / "simple_knn").mkdir()
            subprocess.run([str(prefix / "bin/python"), "setup.py", "build_ext", "--inplace"],
                           cwd=build, env=env, check=True)
            (build / "simple_knn" / binary.name).replace(binary)
            stamp.write_text(f"{key} {digest(binary)}")


def install_models(root, models, records):
    # Two FLAME forks ship different files named head_template_mesh.obj.
    # Relative input paths preserve that distinction and avoid filename guessing.
    print(f"Installing {len(records)} verified model inputs", flush=True)
    for item in records:
        src = model_input(models, item["source"])
        for rel in item["destinations"]:
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file() and digest(dest) == item["sha256"]:
                continue
            checksum = hashlib.sha256()
            with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
                try:
                    with src.open("rb") as stream:
                        for block in iter(lambda: stream.read(4 << 20), b""):
                            checksum.update(block)
                            temp.write(block)
                    if checksum.hexdigest() != item["sha256"]:
                        raise ValueError(f"incorrect model file: {src}")
                    temp.flush()
                    os.chmod(temp.name, 0o644)
                    Path(temp.name).replace(dest)
                finally:
                    Path(temp.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True, type=Path, help="new installation directory")
    parser.add_argument("--cache", type=Path, help="verified package download cache")
    parser.add_argument("--conda", default=os.environ.get("CONDA_EXE") or shutil.which("conda"))
    parser.add_argument("--software", type=Path, default=LOCKS / "software", help="directory of release parts or the corresponding .tar.gz archive")
    parser.add_argument("--models", type=Path, help="model inputs arranged as in docs/install.md")
    parser.add_argument("--offline", action="store_true", help="use only already cached package downloads")
    parser.add_argument("--plan", action="store_true", help="show package and model requirements without installing")
    args = parser.parse_args()
    assets = json.loads((LOCKS / "resources.json").read_text())
    if args.plan:
        for name in PROFILES:
            spec = json.loads((LOCKS / f"{name}.json").read_text())
            print(f"{name}: {len(spec['conda'])} conda packages, {len(spec['wheels'])} wheels")
        print("Software archive SHA-256:", assets["software_sha256"])
        print("\n".join(item["source"] for item in assets["models"]))
        print_download_links(args.models, assets)
        return
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("the released profiles require Linux x86_64")
    if not args.models:
        parser.error("provide --models DIRECTORY (see tools/fetch_runtime_models.py --links)")
    try:
        check_manual_downloads(args.models, assets)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    if not args.conda:
        parser.error("install conda or pass --conda")
    args.prefix = args.prefix.expanduser().resolve()
    args.cache = (args.cache or args.prefix.parent / "emma-downloads").expanduser().resolve()
    if args.prefix == args.cache or args.cache.is_relative_to(args.prefix):
        parser.error("use a download cache outside the installation prefix")
    state = args.prefix / ".emma-install"
    if args.prefix.exists() and not state.is_dir() and any(args.prefix.iterdir()):
        parser.error("choose an empty prefix or an existing EMMA installation")
    state.mkdir(parents=True, exist_ok=True)
    try:
        with (state / "lock").open("a") as handle, TemporaryDirectory(dir=state) as scratch:
            fcntl.flock(handle, fcntl.LOCK_EX)
            archive = assemble_software(args.software, Path(scratch) / "emma-linux-x86_64.tar.gz")
            if digest(archive) != assets["software_sha256"]:
                raise ValueError("software archive SHA-256 differs from this release")
            missing = [item["source"] for item in assets["models"] if not model_input(args.models, item["source"]).is_file()]
            if missing:
                raise ValueError("missing provider files: " + ", ".join(missing))
            install_star(args.prefix, assets["star"], args.cache, args.offline, state, args.models)
            for name in PROFILES:
                install_profile(name, args, state)
            install_ga_opencv(args)
            extract_software(archive, args.prefix, assets["software_sha256"])
            install_models(args.prefix, args.models, assets["models"])
            build_simple_knn(args.prefix, assets["models"], state)
            alias = args.prefix / "runtime/envs/emms/bin/python"
            alias.parent.mkdir(parents=True, exist_ok=True)
            target = "../../emms-unified-v5-candidate/bin/python"
            if not alias.is_symlink():
                alias.symlink_to(target)
            if alias.readlink() != Path(target):
                raise ValueError(f"unexpected interpreter link: {alias}")
            env = dict(os.environ, EMMA_RESOURCE_ROOT=str(args.prefix), PYTHONDONTWRITEBYTECODE="1",
                       PYTHONPATH=str(LOCKS.parents[1] / "src"), PYTHONNOUSERSITE="1")
            media = json.loads((LOCKS.parent / "media-runtime-v1.json").read_text())["wheel"]
            wheel = obtain(media, args.cache, args.offline)
            media_dest = args.prefix / "staging/media-runtime-v1/wheelhouse" / media["filename"]
            media_dest.parent.mkdir(parents=True, exist_ok=True)
            if not media_dest.exists() or digest(media_dest) != media["sha256"]:
                shutil.copyfile(wheel, media_dest)
            subprocess.run([str(alias), "-c", "from emma.runtime.media_runtime import materialize_media_runtime; materialize_media_runtime()"], env=env, check=True)
            subprocess.run([str(alias), "-m", "emma.commands.doctor", "--runtime-only"], env=env, check=True)
            (state / "ready").write_text(assets["software_sha256"] + "\n")
    except subprocess.CalledProcessError as error:
        parser.exit(2, f"install_runtime: {error.cmd[0]} exited with status {error.returncode}. See its output above.\n")
    except (OSError, ValueError) as error:
        parser.exit(2, f"install_runtime: {error}\n")
    print(f"Set EMMA_RESOURCE_ROOT to {args.prefix}")


if __name__ == "__main__":
    main()
