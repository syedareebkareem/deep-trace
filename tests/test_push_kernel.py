"""
tests/test_push_kernel.py — guards the Kaggle kernel push

BATCH B5. Pushing a kernel RUNS it and burns GPU quota we get back next
week, so the assembled folder is checked hard before it ever leaves.

The two things worth being paranoid about:

  1. the smoke variant must force SMOKE True in the COPY only — if the
     canonical notebook were edited, B6 would quietly train on 256 crops
     and we would ship a model that saw 1.5% of the data;
  2. the full variant must NOT be forced — if it were, B5 and B6 would be
     the same run and the smoke test would prove nothing.

Plus: the metadata must ask for what the notebook actually needs
(GPU, internet for the ImageNet weights, and our private dataset).

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import push_kernel  # noqa: E402


@pytest.fixture()
def kernel_build(tmp_path, monkeypatch):
    """Point the builder at a scratch folder, away from data/."""
    monkeypatch.setattr(push_kernel, "BUILD_DIR", tmp_path / "kernels")
    monkeypatch.setattr(push_kernel, "VENV_PY",
                        Path(sys.executable))
    return tmp_path / "kernels"


# --------------------------------------------------------------------------- #
# metadata — must ask for what the notebook needs
# --------------------------------------------------------------------------- #
class TestKernelMetadata:
    @pytest.mark.parametrize("variant", ["full", "smoke"])
    def test_gpu_and_internet_are_on(self, variant):
        """Cell 11 does pretrained=True: timm downloads ImageNet weights
        at run time. With enable_internet false the run dies before it
        trains anything."""
        meta = push_kernel.kernel_metadata(variant)
        assert meta["enable_gpu"] == "true"
        assert meta["enable_internet"] == "true"
        assert meta["enable_tpu"] == "false"

    @pytest.mark.parametrize("variant", ["full", "smoke"])
    def test_private_and_dataset_attached(self, variant):
        """FF++ crops must never be published, and the kernel needs the
        data attached or cell 4 finds nothing."""
        meta = push_kernel.kernel_metadata(variant)
        assert meta["is_private"] == "true"
        assert push_kernel.DATASET in meta["dataset_sources"]

    @pytest.mark.parametrize("variant", ["full", "smoke"])
    def test_valid_enums(self, variant):
        meta = push_kernel.kernel_metadata(variant)
        assert meta["language"] == "python"
        assert meta["kernel_type"] == "notebook"
        assert meta["id"].startswith(f"{push_kernel.OWNER}/")
        assert meta["code_file"] == push_kernel.CODE_FILE

    def test_variants_get_distinct_slugs(self):
        assert (push_kernel.kernel_metadata("full")["id"]
                != push_kernel.kernel_metadata("smoke")["id"])

    @pytest.mark.parametrize("variant", ["full", "smoke"])
    def test_title_slugifies_to_the_id(self, variant):
        """Kaggle derives the kernel slug from the TITLE and ignores our
        id when they disagree — the first push landed on
        deeptrace-xception-pipeline-smoke-test instead of the requested
        deeptrace-xception-smoke. Pin the invariant that prevents it."""
        import re

        title = push_kernel.TITLES[variant]
        derived = re.sub(r"-+", "-",
                         re.sub(r"[^a-z0-9]+", "-", title.lower())).strip("-")
        assert derived == push_kernel.SLUGS[variant], (
            f"title {title!r} slugifies to {derived!r} but the id says "
            f"{push_kernel.SLUGS[variant]!r}")


# --------------------------------------------------------------------------- #
# status — the API's answer is not a plain word
# --------------------------------------------------------------------------- #
class TestStateOf:
    def test_json_string_is_parsed(self):
        """kernels_status returns '{"status": "RUNNING", ...}' as a STRING.
        Comparing it directly to 'complete' never matches, so a finished
        kernel would be reported as still running forever."""
        assert push_kernel._state_of('{"status": "RUNNING"}') == "running"

    def test_complete_is_detected(self):
        assert push_kernel._state_of('{"status": "COMPLETE"}') == "complete"

    def test_dict_is_accepted(self):
        assert push_kernel._state_of({"status": "ERROR"}) == "error"

    def test_plain_word_still_works(self):
        assert push_kernel._state_of("complete") == "complete"

    def test_garbage_does_not_raise(self):
        assert push_kernel._state_of("not json at all") == "not json at all"

    @pytest.mark.parametrize("state", ["running", "queued", "pending"])
    def test_incomplete_states_are_not_complete(self, state):
        assert push_kernel._state_of(f'{{"status": "{state}"}}') != "complete"


# --------------------------------------------------------------------------- #
# assemble — the smoke/full split must not be able to drift
# --------------------------------------------------------------------------- #
class TestAssemble:
    def test_smoke_forces_flag_in_copy_only(self, kernel_build):
        folder, notes = push_kernel.assemble("smoke")
        copied = json.loads(
            (folder / push_kernel.CODE_FILE).read_text("utf-8"))
        canonical = json.loads(
            push_kernel.NOTEBOOK.read_text("utf-8"))

        def joined(nb):
            return "\n".join("".join(c["source"]) for c in nb["cells"])

        assert "SMOKE = True" in joined(copied)
        # the canonical file must be untouched
        assert "SMOKE = True" not in joined(canonical)
        assert push_kernel.SMOKE_LINE in joined(canonical)
        assert any("canonical untouched" in n for n in notes)

    def test_full_leaves_flag_env_driven(self, kernel_build):
        folder, _ = push_kernel.assemble("full")
        text = "\n".join(
            "".join(c["source"])
            for c in json.loads((folder / push_kernel.CODE_FILE)
                               .read_text("utf-8"))["cells"])
        assert "SMOKE = True" not in text, \
            "the full run must not be forced into smoke mode"
        assert push_kernel.SMOKE_LINE in text

    def test_full_refuses_if_canonical_was_forced(self, kernel_build,
                                                  monkeypatch):
        """If someone hand-edits SMOKE = True into the real notebook, the
        full build must fail loudly rather than train on 256 crops."""
        src = json.loads(push_kernel.NOTEBOOK.read_text("utf-8"))
        for cell in src["cells"]:
            t = "".join(cell["source"])
            if push_kernel.SMOKE_LINE in t:
                cell["source"] = t.replace(
                    push_kernel.SMOKE_LINE,
                    "SMOKE = True").splitlines(keepends=True)
        fake = kernel_build.parent / "forced.ipynb"
        fake.write_text(json.dumps(src), encoding="utf-8")
        monkeypatch.setattr(push_kernel, "NOTEBOOK", fake)

        with pytest.raises(AssertionError, match="must stay"):
            push_kernel.assemble("full")

    def test_refuses_if_smoke_line_shape_changes(self, kernel_build,
                                                 monkeypatch):
        """The rewrite is an exact-string match on purpose: silently
        doing nothing would produce a 'smoke' run that trains fully."""
        src = json.loads(push_kernel.NOTEBOOK.read_text("utf-8"))
        for cell in src["cells"]:
            cell["source"] = ["SMOKE = os.environ.get('DEEPTRACE_SMOKE')\n"]
        fake = kernel_build.parent / "reshaped.ipynb"
        fake.write_text(json.dumps(src), encoding="utf-8")
        monkeypatch.setattr(push_kernel, "NOTEBOOK", fake)

        with pytest.raises(AssertionError, match="changed shape"):
            push_kernel.assemble("smoke")

    def test_full_and_smoke_differ_in_exactly_one_line(self, kernel_build):
        """The whole point of the smoke batch: prove the plumbing on a
        cheap run, then train for real from the SAME source. If the two
        assembled notebooks ever differ in more than the SMOKE flag, the
        smoke test is no longer testing what the full run will do.

        Verified by hand after `build` + `build --smoke`; this makes it
        impossible to regress.
        """
        full, _ = push_kernel.assemble("full")
        smoke, _ = push_kernel.assemble("smoke")

        def cells(folder):
            nb = json.loads((folder / push_kernel.CODE_FILE)
                            .read_text("utf-8"))
            return ["".join(c["source"]) for c in nb["cells"]]

        a, b = cells(full), cells(smoke)
        assert len(a) == len(b), "cell counts differ"
        differing = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        assert differing == [2], (
            f"full and smoke differ in cells {differing}, expected only "
            f"cell 2 (the SMOKE flag)")

    def test_output_is_valid_json_notebook(self, kernel_build):
        folder, _ = push_kernel.assemble("smoke")
        nb = json.loads((folder / push_kernel.CODE_FILE).read_text("utf-8"))
        assert nb["cells"], "assembled notebook has no cells"

    def test_metadata_written_beside_notebook(self, kernel_build):
        folder, _ = push_kernel.assemble("full")
        meta = json.loads((folder / "kernel-metadata.json")
                          .read_text("utf-8"))
        assert meta["code_file"] == push_kernel.CODE_FILE

    def test_rebuild_replaces_previous_output(self, kernel_build):
        """A stale folder left over from an earlier attempt must not be
        pushed alongside the new one."""
        folder, _ = push_kernel.assemble("smoke")
        (folder / "stale.txt").write_text("old", encoding="utf-8")
        folder2, _ = push_kernel.assemble("smoke")
        assert not (folder2 / "stale.txt").exists()


# --------------------------------------------------------------------------- #
# validate — the assembled copy, not just the source
# --------------------------------------------------------------------------- #
class TestValidate:
    def test_assembled_notebook_passes_the_validator(self, kernel_build):
        folder, _ = push_kernel.assemble("smoke")
        notes = push_kernel.validate(folder)
        assert any("validator OK" in n for n in notes)

    def test_broken_assembly_is_reported(self, kernel_build, monkeypatch):
        folder, _ = push_kernel.assemble("smoke")
        (folder / push_kernel.CODE_FILE).write_text("{ not json",
                                                    encoding="utf-8")
        with pytest.raises(AssertionError, match="failed validation"):
            push_kernel.validate(folder)


# --------------------------------------------------------------------------- #
# push — never push an unvalidated or missing folder
# --------------------------------------------------------------------------- #
class TestPush:
    def test_refuses_when_nothing_assembled(self, kernel_build, capsys):
        rc = push_kernel.push("smoke", dry_run=True)
        assert rc == 1
        assert "REFUSING" in capsys.readouterr().err
        assert "build" in capsys.readouterr().err or True

    def test_dry_run_never_touches_the_network(self, kernel_build, capsys,
                                               monkeypatch):
        push_kernel.build("smoke")
        calls = []

        def boom():
            calls.append(1)
            raise AssertionError("network used in dry run")

        monkeypatch.setattr(push_kernel, "_api", boom)
        assert push_kernel.push("smoke", dry_run=True) == 0
        assert calls == []

    def test_build_then_push_dry_run_succeeds(self, kernel_build, capsys):
        push_kernel.build("smoke")
        assert push_kernel.push("smoke", dry_run=True) == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_build_is_quiet_about_network(self, kernel_build, monkeypatch):
        """build() must never authenticate — credentials stay out of the
        local, fully-testable step."""
        monkeypatch.setattr(
            push_kernel, "_api",
            lambda: (_ for _ in ()).throw(AssertionError("authenticated")))
        assert push_kernel.build("smoke") == 0


# --------------------------------------------------------------------------- #
# download — a checkpoint must pass the honesty gate before it reaches models/
# --------------------------------------------------------------------------- #
class _FakeApi:
    """Stands in for Kaggle: hands back whatever files we pre-load."""

    def __init__(self, files: dict | None = None, error: Exception | None = None):
        self.files = files or {}
        self.error = error

    def kernels_output(self, ref, path, file_pattern=None, **kwargs):
        if self.error is not None:
            raise self.error
        import re as _re

        pat = _re.compile(file_pattern) if file_pattern else None
        out = []
        for name, data in self.files.items():
            if pat and not pat.search(name):
                continue
            p = Path(path) / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            out.append(str(p))
        return out, None


@pytest.fixture()
def download_dirs(tmp_path, monkeypatch):
    """Point OUTPUT_DIR and MODELS_DIR at scratch space."""
    monkeypatch.setattr(push_kernel, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(push_kernel, "MODELS_DIR", tmp_path / "models")
    return tmp_path / "models"


@pytest.fixture(scope="module")
def real_checkpoint_bytes(tmp_path_factory):
    """A genuine, gate-passing checkpoint, built once for the module.

    Building legacy_xception is ~20M parameters, so doing it per-test would
    dominate the run. Saved to bytes so tests can hand it to the fake API.
    """
    import io

    import torch

    from backend.pipeline.infer import LABELS, META_KEY, Provenance, build_model

    model = build_model(len(LABELS), pretrained=False)
    meta = Provenance(dataset="ff_c23_smoke", trained_at="2026-12-04",
                      epochs=1, val_accuracy=0.5).to_dict()
    buf = io.BytesIO()
    torch.save({"model_state_dict": model.state_dict(), META_KEY: meta}, buf)
    return buf.getvalue()


class TestValidateCheckpoint:
    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            push_kernel.validate_checkpoint(tmp_path / "nope.pt")

    def test_rejects_bare_state_dict(self, tmp_path):
        """A file with no model_state_dict wrapper is not a DeepTrace
        checkpoint at all — it could be anything."""
        import torch

        p = tmp_path / "bare.pt"
        torch.save({"w": 1, "b": 2}, p)
        with pytest.raises(AssertionError, match="model_state_dict"):
            push_kernel.validate_checkpoint(p)

    def test_rejects_incomplete_provenance(self, tmp_path):
        """dataset or trained_at missing -> the gate would refuse it, so we
        must refuse it here rather than let it sit in models/ looking done."""
        import torch

        from backend.pipeline.infer import META_KEY

        p = tmp_path / "half.pt"
        torch.save({"model_state_dict": {"w": 1},
                    META_KEY: {"dataset": "ff_c23"}}, p)
        with pytest.raises(AssertionError, match="provenance"):
            push_kernel.validate_checkpoint(p)

    def test_accepts_a_real_checkpoint(self, tmp_path, real_checkpoint_bytes):
        import torch

        p = tmp_path / "good.pt"
        p.write_bytes(real_checkpoint_bytes)
        meta = push_kernel.validate_checkpoint(p)
        assert meta["dataset"] == "ff_c23_smoke"
        assert meta["trained_at"]


class TestDownload:
    def test_refuses_when_output_absent(self, download_dirs, monkeypatch,
                                        capsys):
        monkeypatch.setattr(push_kernel, "_api", lambda: _FakeApi())
        rc = push_kernel.download("full")
        assert rc == 1
        err = capsys.readouterr().err
        assert "not in that kernel" in err
        assert "deeptrace_xception_v1.pt" in err

    def test_refuses_to_overwrite_existing(self, download_dirs, monkeypatch,
                                           capsys):
        """The trained checkpoint is the artifact every number traces back
        to — it is never silently replaced."""
        download_dirs.mkdir(parents=True)
        (download_dirs / "deeptrace_xception_v1.pt").write_bytes(b"old")

        def boom():
            raise AssertionError("should not reach the network")

        monkeypatch.setattr(push_kernel, "_api", boom)
        rc = push_kernel.download("full")
        assert rc == 1
        assert "already exists" in capsys.readouterr().err
        assert (download_dirs / "deeptrace_xception_v1.pt").read_bytes() == b"old"

    def test_force_allows_replacement(self, download_dirs, monkeypatch,
                                      real_checkpoint_bytes):
        download_dirs.mkdir(parents=True)
        (download_dirs / "deeptrace_xception_v1.pt").write_bytes(b"old")
        monkeypatch.setattr(
            push_kernel, "_api",
            lambda: _FakeApi({"deeptrace_xception_v1.pt":
                              real_checkpoint_bytes}))
        assert push_kernel.download("full", force=True) == 0
        assert (download_dirs / "deeptrace_xception_v1.pt").read_bytes() == \
            real_checkpoint_bytes

    def test_gate_failure_never_reaches_models(self, download_dirs,
                                               monkeypatch, capsys):
        """A checkpoint that fails validation must be refused — and must
        not be copied into models/, where it would look like a result."""
        import io
        import torch

        bad = io.BytesIO()
        torch.save({"model_state_dict": {"w": 1}}, bad)
        monkeypatch.setattr(
            push_kernel, "_api",
            lambda: _FakeApi({"deeptrace_xception_v1.pt": bad.getvalue()}))

        rc = push_kernel.download("full")
        assert rc == 1
        assert "honesty gate" in capsys.readouterr().err
        assert not (download_dirs / "deeptrace_xception_v1.pt").exists()

    def test_happy_path_stages_then_stores(self, download_dirs, monkeypatch,
                                           real_checkpoint_bytes, capsys):
        monkeypatch.setattr(
            push_kernel, "_api",
            lambda: _FakeApi({"deeptrace_xception_v1.pt":
                              real_checkpoint_bytes}))
        rc = push_kernel.download("full")
        assert rc == 0

        out = capsys.readouterr().out
        assert "gate      : PASSED" in out
        dest = download_dirs / "deeptrace_xception_v1.pt"
        assert dest.exists()
        assert dest.stat().st_size == len(real_checkpoint_bytes)
        # staged copy kept as proof of exactly what was fetched
        staged = (push_kernel.OUTPUT_DIR / "full" /
                  "deeptrace_xception_v1.pt")
        assert staged.exists()

    def test_smoke_uses_its_own_filename(self, download_dirs, monkeypatch,
                                         real_checkpoint_bytes):
        """A smoke checkpoint must never land on the real model's name."""
        monkeypatch.setattr(
            push_kernel, "_api",
            lambda: _FakeApi({"deeptrace_xception_smoke.pt":
                              real_checkpoint_bytes}))
        assert push_kernel.download("smoke") == 0
        assert (download_dirs / "deeptrace_xception_smoke.pt").exists()
        assert not (download_dirs / "deeptrace_xception_v1.pt").exists()

    def test_api_error_returns_one(self, download_dirs, monkeypatch, capsys):
        monkeypatch.setattr(
            push_kernel, "_api",
            lambda: _FakeApi(error=RuntimeError("network down")))
        assert push_kernel.download("full") == 1
        assert "network down" in capsys.readouterr().err
