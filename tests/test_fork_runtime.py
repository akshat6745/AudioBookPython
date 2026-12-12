"""fork_runtime helpers that run before any GPU: the MTP meta-init patch and
the glibc version check."""
import ast
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "ai_eval", "kaggle"))
import fork_runtime as F  # noqa: E402

# The two spots of the fork's qwen4_exp/nvidia/mtp.py (v0.3.5-post5), verbatim.
MTP = '''import torch


class Model:
    def __init__(self, config):
        self.hidden_size = config.hidden_size

        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, self.hidden_size)
        draft = 1


class ForCausalLM:
    def __init__(self, config, prefix=""):
        if get_pp_group().is_last_rank:
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        else:
            self.lm_head = PPMissingLayer()
'''


def _write(tmp_path, text):
    p = tmp_path / F.SITE / "vllm/models/qwen4_exp/nvidia/mtp.py"
    p.parent.mkdir(parents=True)
    p.write_text(text)
    return p


def test_mtp_meta_patch_wraps_both_and_is_idempotent(tmp_path):
    p = _write(tmp_path, MTP)
    assert F.patch_mtp_meta(str(tmp_path))
    src = p.read_text()
    ast.parse(src)
    assert src.count('with torch.device("meta"):  # hq-meta') == 2
    assert '            self.embed_tokens = VocabParallelEmbedding' in src
    assert '                    self.lm_head = ParallelLMHead(' in src
    assert '                        prefix=maybe_prefix(prefix, "lm_head"),' in src
    assert "self.lm_head = PPMissingLayer()" in src
    assert F.patch_mtp_meta(str(tmp_path))          # second call: no change
    assert p.read_text() == src


def test_mtp_meta_patch_refuses_unknown_layout(tmp_path):
    p = _write(tmp_path, MTP.replace("self.embed_tokens = Vocab", "self.embed = Vocab"))
    before = p.read_text()
    assert not F.patch_mtp_meta(str(tmp_path))
    assert p.read_text() == before


def test_glibc_version(tmp_path):
    lib = tmp_path / "libc.so.6"
    lib.write_bytes(b"\0GLIBC_2.2.5\0GLIBC_2.17\0GLIBC_2.35\0GLIBC_PRIVATE\0")
    assert F._glibc(str(lib)) == (2, 35)


def _layer(path, files):
    import io
    import tarfile
    with tarfile.open(path, "w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            if data is None:
                info.type, info.mode = tarfile.DIRTYPE, 0o755
                t.addfile(info)
            else:
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))


def test_unpack_layers_applies_whiteouts_and_opaque_dirs(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    _layer(tmp_path / "0.tgz", {"a/": None, "a/keep.txt": b"1", "a/gone.txt": b"2",
                                "pkg-1.0.dist-info/": None, "pkg-1.0.dist-info/METADATA": b"v1",
                                "opq/": None, "opq/old.txt": b"old"})
    _layer(tmp_path / "1.tgz", {"a/.wh.gone.txt": b"", ".wh.pkg-1.0.dist-info": b"",
                                "pkg-2.0.dist-info/": None, "pkg-2.0.dist-info/METADATA": b"v2",
                                "opq/": None, "opq/.wh..wh..opq": b"", "opq/new.txt": b"new"})
    for i in (0, 1):
        F.unpack_layer(str(tmp_path / f"{i}.tgz"), str(root))
    files = sorted(str(p.relative_to(root)) for p in root.rglob("*"))
    assert files == ["a", "a/keep.txt", "opq", "opq/new.txt",
                     "pkg-2.0.dist-info", "pkg-2.0.dist-info/METADATA"]
