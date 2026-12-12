"""The Turing (sm75) vLLM fork's Docker image, run on Kaggle without Docker.

Qwen4-35B-A3B needs kernels that stock vLLM only builds for Ampere and newer
(bf16 sparse attention, Gated DeltaNet). github.com/weicj/vLLM-2080Ti-Definitive
patches vLLM 0.34 for sm75 (2080 Ti / T10, the T4's generation) and publishes
only a Docker image. Its compiled kernels are Python 3.12 modules; Kaggle runs
3.13 and has no Docker, so: pull the public image layers from ghcr.io, unpack
them to local disk (whiteouts applied) and run the image's own Python from
there. Its glibc is used through a patched interpreter only when the host's is
older (patchelf), so host tools (gcc for Triton, nvidia-smi) are untouched.

    root = fetch(dest)          # download + unpack; returns the rootfs path
    env = runtime_env(root)     # PATH has a `vllm` that runs the fork
    probe(root, env)            # imports, flags, registry (CPU is enough)
"""
import concurrent.futures as cf
import glob
import json
import os
import shutil
import subprocess
import time
import urllib.request

IMAGE = "weicj/vllm-2080ti-definitive"
TAG = os.environ.get("FORK_TAG", "v0.3.5-post5")
SITE = "usr/local/lib/python3.12/dist-packages"
ACCEPT = ",".join(["application/vnd.oci.image.manifest.v1+json",
                   "application/vnd.docker.distribution.manifest.v2+json",
                   "application/vnd.oci.image.index.v1+json",
                   "application/vnd.docker.distribution.manifest.list.v2+json"])
# glibc's own libraries: never taken from the image unless the whole process
# runs on the image's loader.
GLIBC = ("libc.so", "libm.so", "libpthread.so", "libdl.so", "librt.so", "ld-linux",
         "libresolv.so", "libutil.so", "libnss_", "libanl.so", "libmvec.so", "libBrokenLocale")


def _get(url, token, accept=None, dest=None, tries=5):
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}",
                                                       **({"Accept": accept} if accept else {})})
            with urllib.request.urlopen(req, timeout=120) as r:
                if dest is None:
                    return r.read()
                with open(dest + ".part", "wb") as f:
                    shutil.copyfileobj(r, f, 8 << 20)
                os.replace(dest + ".part", dest)
                return dest
        except Exception as e:  # noqa: BLE001  (registry hiccup: retry)
            if attempt == tries:
                raise
            print(f"ghcr {url[-40:]} attempt {attempt}: {type(e).__name__}: {e}", flush=True)
            time.sleep(10 * attempt)


def fetch(dest, threads=8):
    """Download every layer in parallel, unpacking in order as they land. Idempotent."""
    root = os.path.join(dest, "root")
    if os.path.exists(os.path.join(dest, "DONE")):
        return root
    t0 = time.time()
    tok = json.loads(urllib.request.urlopen(
        f"https://ghcr.io/token?scope=repository:{IMAGE}:pull", timeout=60).read())["token"]
    man = json.loads(_get(f"https://ghcr.io/v2/{IMAGE}/manifests/{TAG}", tok, ACCEPT))
    if "manifests" in man:  # multi-arch index: take linux/amd64
        d = next(m["digest"] for m in man["manifests"]
                 if m.get("platform", {}).get("architecture") == "amd64")
        man = json.loads(_get(f"https://ghcr.io/v2/{IMAGE}/manifests/{d}", tok, ACCEPT))
    layers = man["layers"]
    os.makedirs(os.path.join(dest, "blobs"), exist_ok=True)
    paths = [os.path.join(dest, "blobs", f"{i:03d}.tgz") for i in range(len(layers))]

    done = [cf.Future() for _ in layers]

    def dl(i):
        try:
            if not os.path.exists(paths[i]):
                _get(f"https://ghcr.io/v2/{IMAGE}/blobs/{layers[i]['digest']}", tok, dest=paths[i])
            done[i].set_result(time.time())
        except BaseException as e:  # noqa: BLE001  (surfaces in the unpack loop)
            done[i].set_exception(e)

    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root)
    gz = ["--use-compress-program=pigz"] if shutil.which("pigz") else ["-z"]
    # Downloads run in the background (in layer order); each layer is unpacked
    # as soon as it and every layer below it are on disk, so unpacking overlaps
    # the download instead of following it.
    ex = cf.ThreadPoolExecutor(threads)
    for i in range(len(layers)):
        ex.submit(dl, i)
    waited = 0.0
    try:
        for i, p in enumerate(paths):
            w0 = time.time()
            done[i].result()
            waited += time.time() - w0
            unpack_layer(p, root, gz)
            os.remove(p)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    gb = sum(l["size"] for l in layers) / 1e9
    t_dl = max(f.result() for f in done) - t0
    shutil.rmtree(os.path.join(dest, "blobs"), ignore_errors=True)
    info = {"image": f"{IMAGE}:{TAG}", "layers": len(layers), "gb": round(gb, 2),
            "download_s": round(t_dl), "unpack_waited_for_download_s": round(waited),
            "total_s": round(time.time() - t0)}
    json.dump(info, open(os.path.join(dest, "DONE"), "w"))
    print("fork image " + json.dumps(info), flush=True)
    return root


def unpack_layer(path, root, gz=("-z",)):
    """One gunzip pass: extract, then apply the layer's whiteouts (tar -v
    lists what it wrote). A whiteout .wh.X removes X of a lower layer (a layer
    never both adds and whites out the same path); an opaque marker removes
    every lower entry of its directory, keeping what this layer added."""
    r = subprocess.run(["tar", *gz, "-xvf", path, "-C", root, "--no-same-owner",
                        "--exclude=dev/*"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"unpack {os.path.basename(path)}: {r.stderr[-400:]}")
    # GNU tar lists to stdout; bsdtar (macOS, tests) to stderr as "x name".
    lines = r.stdout.splitlines() or [l[2:] for l in r.stderr.splitlines() if l.startswith("x ")]
    names = [n.rstrip("/") for n in lines if n.strip()]
    mine = {n.removeprefix("./") for n in names}
    for n in mine:
        parent, base = os.path.split(n)
        if not base.startswith(".wh."):
            continue
        _rm(os.path.join(root, n))
        if base == ".wh..wh..opq":
            d = os.path.join(root, parent)
            for x in os.listdir(d) if os.path.isdir(d) else ():
                if os.path.join(parent, x) not in mine:
                    _rm(os.path.join(d, x))
        else:
            _rm(os.path.join(root, parent, base[4:]))


def _rm(path):
    if os.path.islink(path) or os.path.isfile(path):
        os.remove(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)


def _glibc(path):
    """Newest GLIBC_2.x symbol version a libc.so.6 defines, e.g. (2, 35)."""
    import re
    data = open(os.path.realpath(path), "rb").read()
    vers = {(2, int(m.group(1))) for m in re.finditer(rb"GLIBC_2\.(\d+)", data)}
    return max(vers) if vers else (0, 0)


def runtime_env(root, mtp_meta=False):
    """Env for subprocesses: a `vllm` (and `python3.12`) on PATH that run the
    fork from `root`. mtp_meta: build the MTP draft's own embedding/lm_head on
    the meta device (they are replaced by the target's after loading; saves
    ~1 GB per GPU at startup), as the AutoRound checkpoint's patch does."""
    base = os.path.dirname(root)
    bindir, libdir, sitec = (os.path.join(base, d) for d in ("bin", "lib", "sitecustomize"))
    for d in (bindir, libdir, sitec):
        os.makedirs(d, exist_ok=True)
    host_libc = "/lib/x86_64-linux-gnu/libc.so.6"
    img_libc = os.path.join(root, "usr/lib/x86_64-linux-gnu/libc.so.6")
    if not os.path.exists(img_libc):
        img_libc = os.path.join(root, "lib/x86_64-linux-gnu/libc.so.6")
    own_loader = _glibc(img_libc) > _glibc(host_libc)
    # Image libraries the host lacks or has older, glibc itself only when the
    # image's loader runs the process. Reached through the interpreter's RPATH,
    # not LD_LIBRARY_PATH, so host tools (gcc for Triton) keep their own.
    for src_dir in ("usr/lib/x86_64-linux-gnu", "lib/x86_64-linux-gnu"):
        for p in glob.glob(os.path.join(root, src_dir, "*.so*")):
            n = os.path.basename(p)
            if any(n.startswith(g) for g in GLIBC) and not own_loader:
                continue
            link = os.path.join(libdir, n)
            if not os.path.lexists(link) and os.path.exists(p):
                os.symlink(os.path.realpath(p), link)
    # A copy of the image's python, next to the original so it still finds its
    # stdlib from its own path.
    py = os.path.join(root, "usr/bin/python3.12-img")
    if not os.path.exists(py):
        if not shutil.which("patchelf"):
            subprocess.run(["pip", "install", "-q", "patchelf"], check=True)
        shutil.copy2(os.path.realpath(os.path.join(root, "usr/bin/python3.12")), py)
        cmd = ["patchelf", "--force-rpath", "--set-rpath", libdir]
        if own_loader:
            ld = glob.glob(os.path.join(root, "usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"))
            cmd += ["--set-interpreter", os.path.realpath(ld[0])]
        subprocess.run(cmd + [py], check=True)
    site = os.path.join(root, SITE)
    open(os.path.join(sitec, "sitecustomize.py"), "w").write(
        "import site\n"
        f"site.addsitedir({site!r})\n"
        f"site.addsitedir({os.path.join(root, 'usr/lib/python3/dist-packages')!r})\n")
    for name, args in (("python3.12", ""), ("vllm", "-m vllm.entrypoints.cli.main")):
        w = os.path.join(bindir, name)
        open(w, "w").write(f"#!/bin/sh\nexec {py} {args} \"$@\"\n")
        os.chmod(w, 0o755)
    cuda = os.path.join(root, "usr/local/cuda")
    # FlashInfer compiles some kernels at startup and links them with -lcuda
    # against cuda/lib64/stubs; the image has no libcuda.so there (Docker
    # mounts the driver in). Point it at the host driver's library.
    FORK_LIBCUDA["path"] = link_libcuda(cuda)
    driver = [d for d in ("/usr/local/nvidia/lib64", "/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu")
              if os.path.isdir(d)]
    env = {
        "PATH": f"{bindir}:{cuda}/bin:{os.environ.get('PATH', '')}",
        "PYTHONPATH": sitec,
        "PYTHONNOUSERSITE": "1",
        # Driver first (libcuda), then the image's CUDA and libraries.
        "LD_LIBRARY_PATH": ":".join(driver + [f"{cuda}/lib64"]),
        "CUDA_HOME": cuda,
        "TRITON_PTXAS_PATH": f"{cuda}/bin/ptxas",
        "VLLM_CACHE_ROOT": os.path.join(base, "cache"),
        "HOME": os.path.join(base, "home"),
    }
    os.makedirs(env["HOME"], exist_ok=True)
    if mtp_meta:
        patch_mtp_meta(root)
    env["FORK_OWN_LOADER"] = "1" if own_loader else "0"
    env["FORK_LIBCUDA"] = FORK_LIBCUDA["path"] or ""
    return env


FORK_LIBCUDA = {"path": None}


def host_libcuda():
    """The host driver's libcuda.so.1 (None on a machine without a GPU driver)."""
    out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True).stdout
    hits = [l.split("=>")[-1].strip() for l in out.splitlines() if "libcuda.so.1 " in l
            and "x86-64" in l]
    hits += [p for d in ("/usr/local/nvidia/lib64", "/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu",
                         "/usr/lib64", "/usr/local/cuda/compat")
             for p in glob.glob(os.path.join(d, "libcuda.so.1"))]
    return next((os.path.realpath(h) for h in hits if os.path.exists(h)), None)


def link_libcuda(cuda):
    lib = host_libcuda()
    if not lib:
        return None
    stubs = os.path.join(cuda, "lib64", "stubs")
    os.makedirs(stubs, exist_ok=True)
    for name in ("libcuda.so", "libcuda.so.1"):
        link = os.path.join(stubs, name)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(lib, link)
    return lib


def patch_mtp_meta(root):
    """The AutoRound checkpoint's vllm-patch/mtp-meta-init.patch, applied to
    the fork's copy. Returns True when both spots were patched."""
    p = os.path.join(root, SITE, "vllm/models/qwen4_exp/nvidia/mtp.py")
    src = open(p).read()
    if "hq-meta" in src:
        return True
    a = "        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, self.hidden_size)\n"
    b = ("                self.lm_head = ParallelLMHead(\n")
    if src.count(a) != 1 or src.count(b) != 1:
        return False
    src = src.replace(a, "        with torch.device(\"meta\"):  # hq-meta\n    " + a)
    i = src.index(b)
    j = src.index(")\n", i) + 2
    block = src[i:j]
    src = src[:i] + "                with torch.device(\"meta\"):  # hq-meta\n" + \
        "".join("    " + l + "\n" for l in block.rstrip("\n").split("\n")) + src[j:]
    open(p, "w").write(src)
    for c in glob.glob(os.path.join(os.path.dirname(p), "__pycache__", "mtp.*.pyc")):
        os.remove(c)
    return True


PROBE = r"""
import json, sys, dataclasses
out = {"python": sys.version.split()[0]}
import torch, vllm, transformers
out.update(torch=torch.__version__, vllm=vllm.__version__, transformers=transformers.__version__,
           torch_cuda=torch.version.cuda)
from vllm.model_executor.models.registry import ModelRegistry
out["qwen4_arch"] = "Qwen4MoeForConditionalGeneration" in ModelRegistry.get_supported_archs()
from vllm.engine.arg_utils import EngineArgs
f = {x.name for x in dataclasses.fields(EngineArgs)}
want = ("engram_config", "language_model_only", "speculative_config", "kernel_config",
        "additional_config", "compilation_config", "kv_cache_dtype", "scheduling_policy")
out["engine_args"] = {n: n in f for n in want}
for m in ("vllm_sm75_flashqla", "humming", "vllm.models.qwen4_exp.nvidia.model",
          "vllm.models.qwen4_exp.nvidia.mtp", "xgrammar"):
    try:
        __import__(m)
        out[m] = "ok"
    except Exception as e:
        out[m] = f"{type(e).__name__}: {str(e)[:160]}"
print("PROBE " + json.dumps(out))
"""


def probe(env, timeout=900):
    r = subprocess.run(["python3.12", "-c", PROBE], capture_output=True, text=True,
                       env={**os.environ, **env}, timeout=timeout)
    for line in r.stdout.splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:])
    return {"error": (r.stderr or r.stdout)[-1500:]}
