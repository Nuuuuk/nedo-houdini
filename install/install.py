"""Install NeDO Houdini. Run it with any Python 3.12+, not hython."""

import argparse
import ctypes
import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
PACKAGE_NAME = "nedo_houdini"
DEPS = os.path.join(ROOT, ".deps")
UV = os.path.join(DEPS, "uv", "uv.exe")
VENV = os.path.join(ROOT, ".venv")
VENV_PYTHON = os.path.join(VENV, "Scripts", "python.exe")
REQUIREMENTS = "install/requirements.txt"
VENV_STATE = os.path.join(DEPS, "venv_lock.txt")
NEDO = os.path.join(DEPS, "nedo")
NEDO_STATE = os.path.join(DEPS, "nedo_commit.txt")

# upstream, pinned and used as it is
NEDO_COMMIT = "7fdfb8c074c44d8257089f992e37cb431ed58933"
NEDO_URL = f"https://github.com/zhojyu/nedo/archive/{NEDO_COMMIT}.zip"
NEDO_FILES = ("nedo", "config.yaml", os.path.join("checkpoints", "2026-12-05.pt"), "LICENSE")
NEDO_IMPORTS = (
    "nedo.collision.topology",
    "nedo.config",
    "nedo.model",
    "nedo.nn.network",
    "nedo.solver.solver",
    "nedo.state",
    "newton_neural.nedo",  # the Newton backend's solver, from the environment
)

GB = 1024**3
# longest path inside is ~155 chars, windows allows 259 without long paths
MAX_ROOT_LENGTH = 100
VENV_BYTES = 6 * GB
DEPS_BYTES = 0.3 * GB
# uninstall offers to delete the folder only when it holds nothing but these
TOOL_ENTRIES = (
    ".gitattributes",
    ".gitignore",
    "Install.bat",
    "Uninstall.bat",
    "README.md",
    "LICENSE",
    "OPcustomize",
    "install",
    "media",
    "nedo_houdini.json",
    "otls",
    "python",
    "service",
)
INSTALLED_ENTRIES = (".deps", ".venv", "service.log")
KEEP_FOLDER = 3
DRIVER_URL = "https://www.nvidia.com/Download/index.aspx"
VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


def find_hython(explicit=None):
    if explicit:
        return explicit
    if os.environ.get("HFS"):
        return os.path.join(os.environ["HFS"], "bin", "hython.exe")
    builds = [
        p
        for p in glob.glob("C:/Program Files/Side Effects Software/Houdini 22.0.*")
        if p.rsplit(".", 1)[-1].isdigit()
    ]
    found = sorted(builds, key=lambda p: int(p.rsplit(".", 1)[-1]))
    if not found:
        sys.exit("Houdini 22.0 not found. Install Houdini 22.0 first, or pass --hython <path to hython>.")
    return os.path.join(found[-1], "bin", "hython.exe")


def clean_env():
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}


def gui_env():
    env = clean_env()
    env.pop("HOME", None)
    env.pop("HOUDINI_PACKAGE_DIR", None)
    return env


def uv_env():
    """uv's cache and pythons inside .deps, no user config"""
    env = clean_env()
    env.update(
        UV_CACHE_DIR=os.path.join(DEPS, "uv-cache"),
        UV_PYTHON_INSTALL_DIR=os.path.join(DEPS, "python"),
        UV_NO_CONFIG="1",
    )
    return env


def run_hython(hython, code):
    out = subprocess.run(
        [hython, "-c", code], env=gui_env(), capture_output=True, text=True, check=True
    ).stdout
    return out.strip().splitlines()[-1]


def houdini_prefs(hython):
    """houdini's prefs folder, asked from houdini itself"""
    return json.loads(run_hython(hython, "import hou, json; print(json.dumps(hou.homeHoudiniDirectory()))"))


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_text(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")


def find_gpu():
    """first nvidia gpu from nvidia-smi, None if there's none"""
    exe = shutil.which("nvidia-smi") or os.path.join(
        os.environ.get("SystemRoot", "C:/Windows"), "System32", "nvidia-smi.exe"
    )
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2:
            return {"name": parts[0], "driver": parts[1]}
    return None


def long_paths_enabled():
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            return winreg.QueryValueEx(key, "LongPathsEnabled")[0] == 1
    except OSError:
        return False


def path_problem(root, long_paths):
    """a message if the folder's path is too long for windows"""
    if long_paths or len(root) <= MAX_ROOT_LENGTH:
        return None
    return (
        f"This folder's path is {len(root)} characters long: {root}\nWith the files inside it that is longer "
        f"than Windows allows. Move the folder to a shorter path (at most {MAX_ROOT_LENGTH} characters), for "
        f"example C:\\nedo_houdini, and run Install.bat there."
    )


def disk_problem(size, free):
    """a message if the drive is short on space"""
    if size and free < size + GB:
        return (
            f"Not enough free disk space: the install needs about {math.ceil(size / GB + 1)} GB here and "
            f"{math.floor(free / GB)} GB is free. Free some space, or move this folder to another drive, and "
            f"run Install.bat again."
        )
    return None


def msvc_runtime_present():
    try:
        ctypes.WinDLL("msvcp140.dll")
        return True
    except OSError:
        return False


def venv_action(venv, state, lock_hash):
    """'make', 'sync', 'done' or 'foreign' (a .venv we didn't make)"""
    if state is None and os.path.exists(venv):
        return "foreign"
    if not os.path.isfile(os.path.join(venv, "Scripts", "python.exe")):
        return "make"
    return "done" if state == lock_hash else "sync"


def make_venv(action, lock_hash):
    if action in ("done", "foreign"):
        return
    if not os.path.isfile(UV):
        sys.exit(f"uv not found at {UV}; run Install.bat.")
    print("Python packages (PyTorch is 2.6 GB of it), this takes a few minutes", flush=True)
    write_text(VENV_STATE, "pending")
    if action == "make":
        subprocess.run(
            [UV, "venv", VENV, "--python", sys.executable, "--allow-existing", "--no-project", "-q"],
            cwd=ROOT,
            env=uv_env(),
            check=True,
        )
    subprocess.run(
        [UV, "pip", "sync", REQUIREMENTS, "--python", VENV_PYTHON, "--strict", "-q"],
        cwd=ROOT,
        env=uv_env(),
        check=True,
    )
    write_text(VENV_STATE, lock_hash)
    # the cache hard links all of .venv and explorer counts it twice, so drop it once installed
    subprocess.run([UV, "cache", "clean", "-q"], cwd=ROOT, env=uv_env())


def nedo_present(path=NEDO):
    return all(os.path.exists(os.path.join(path, name)) for name in NEDO_FILES)


def nedo_done(state, path=NEDO):
    """.deps/nedo is whole and from the pinned commit"""
    return state == NEDO_COMMIT and nedo_present(path)


def fetch_nedo():
    """upstream's zip into .deps/nedo, its top folder stripped; one from another commit is replaced"""
    if nedo_done(read_text(NEDO_STATE)):
        return
    print("NeDO from github.com/zhojyu/nedo", flush=True)
    archive, part = NEDO + ".zip", NEDO + ".part"
    subprocess.run(["curl.exe", "-fL", "-#", "--retry", "3", "-o", archive, NEDO_URL], check=True)
    shutil.rmtree(part, ignore_errors=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(part)
    os.remove(archive)
    (top,) = os.listdir(part)
    if not nedo_present(os.path.join(part, top)):
        sys.exit("The downloaded NeDO is missing files it should have; run Install.bat again.")
    if os.path.exists(NEDO):
        shutil.rmtree(NEDO)
    os.replace(os.path.join(part, top), NEDO)
    os.rmdir(part)
    write_text(NEDO_STATE, NEDO_COMMIT)


def check_env(gpu):
    """torch sees the gpu and the nedo modules the service uses import"""
    cuda = (
        "import torch; t = torch.ones(8, device='cuda'); print(torch.cuda.get_device_name(0), float(t.sum()))"
    )
    imports = f"import sys, importlib; sys.path.insert(0, {NEDO!r}); [importlib.import_module(m) for m in {NEDO_IMPORTS!r}]"
    for code, hint in (
        (
            cuda,
            f"The NVIDIA driver (version {gpu['driver']}) may be too old for CUDA 13.0: install the latest from {DRIVER_URL}, restart the computer, and run Install.bat again. A GPU older than the RTX 20 series is not supported.",
        ),
        (imports, "Delete .deps\\nedo and .venv and run Install.bat again."),
    ):
        out = subprocess.run(
            [VENV_PYTHON, "-X", "utf8", "-c", code], env=clean_env(), capture_output=True, text=True
        )
        if out.returncode != 0:
            error = (out.stderr.strip().splitlines() or ["no output"])[-1]
            sys.exit(f"The solver environment does not work: {error}\n{hint}")


def write_pointer(pref_dir):
    path = os.path.join(pref_dir, "packages", f"{PACKAGE_NAME}.json")
    content = {"package_path": ROOT}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            old = f.read()
        try:
            if json.loads(old) == content:
                return path
        except json.JSONDecodeError:
            pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(content, f)
        f.write("\n")
    return path


def remove_pointer(pref_dir):
    """remove the package pointer if it points here"""
    path = os.path.join(pref_dir, "packages", f"{PACKAGE_NAME}.json")
    try:
        with open(path, encoding="utf-8") as f:
            target = json.load(f).get("package_path", "")
    except OSError:
        print(f"No package pointer in {os.path.dirname(path)}; Houdini is not linked to NeDO Houdini.")
        return
    except (ValueError, AttributeError):
        target = ""
    if os.path.normcase(os.path.abspath(target or "?")) != os.path.normcase(os.path.abspath(ROOT)):
        print(f"The package pointer {path} points at another folder ({target}); it is left as it is.")
        return
    os.remove(path)
    print(f"Removed the package pointer {path}: Houdini no longer loads NeDO Houdini.")


def foreign_entries(root):
    """what's in the folder that neither the zip nor Install.bat put there"""
    own = {name.lower() for name in TOOL_ENTRIES + INSTALLED_ENTRIES}
    return sorted((name for name in os.listdir(root) if name.lower() not in own), key=str.lower)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--hython", help="path to Houdini 22.0's hython (default: $HFS or the newest 22.0 install)"
    )
    ap.add_argument("--uninstall", action="store_true", help="remove the package pointer to this folder")
    args = ap.parse_args()

    hython = find_hython(args.hython)
    if args.uninstall:
        remove_pointer(houdini_prefs(hython))
        others = foreign_entries(ROOT)
        if others:
            print(
                f"\n{os.path.normpath(ROOT)} holds things that Install.bat did not put there, so it is not offered "
                "for deletion:"
            )
            for name in others:
                print("  " + name)
            sys.exit(KEEP_FOLDER)
        return
    gpu = find_gpu()
    if gpu is None:
        sys.exit(f"No NVIDIA GPU found. NeDO needs an NVIDIA GPU with its driver installed ({DRIVER_URL}).")
    lock_hash = file_hash(os.path.join(ROOT, REQUIREMENTS))
    action = venv_action(VENV, read_text(VENV_STATE), lock_hash)
    nedo_ok = nedo_done(read_text(NEDO_STATE))
    need = (VENV_BYTES if action in ("make", "sync") else 0) + (0 if nedo_ok else DEPS_BYTES)
    problem = path_problem(ROOT, long_paths_enabled()) or disk_problem(need, shutil.disk_usage(ROOT).free)
    if problem:
        sys.exit(problem)
    if not msvc_runtime_present():
        sys.exit(
            f"Microsoft's Visual C++ runtime, which PyTorch needs, is missing. Install it from {VC_REDIST_URL} and run Install.bat again."
        )

    make_venv(action, lock_hash)
    fetch_nedo()
    check_env(gpu)
    write_pointer(houdini_prefs(hython))

    check = "import hou, json; print(json.dumps(hou.getenv('NEDO_HOUDINI')))"
    loaded = json.loads(run_hython(hython, check))
    if loaded is None or os.path.normcase(os.path.abspath(loaded)) != os.path.normcase(os.path.abspath(ROOT)):
        sys.exit(
            f"Houdini did not load the package (NEDO_HOUDINI = {loaded}); see README.md, Troubleshooting"
        )
    print()
    print("NeDO Houdini is installed.")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(
            f"{os.path.basename(str(e.cmd[0]))} stopped with exit code {e.returncode}; the reason is above."
        )
