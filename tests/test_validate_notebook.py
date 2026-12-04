"""
tests/test_validate_notebook.py — guards the training notebook

The notebook is the one artifact nobody reads line-by-line before running it
on Kaggle, after queueing for a GPU. These tests make `scripts/validate_notebook.py`
the thing that reads it instead.

Three failure modes are covered, each of which compiles happily and only
explodes at run time:
  - a module that does not exist (`import backend_probe`)
  - a syntax error
  - stored outputs left behind from an earlier run

Run: .venv\\Scripts\\python.exe -m pytest tests\\ -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.validate_notebook import KAGGLE_ONLY, validate  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
REAL_NOTEBOOK = REPO / "notebooks" / "train_xception.ipynb"


def _write_nb(path: Path, cells: list[dict]) -> Path:
    nb = {
        "cells": cells,
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(nb), encoding="utf-8")
    return path


def _code(source: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "outputs": [],
            "execution_count": None, "source": source.splitlines(keepends=True)}


def _md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": source.splitlines(keepends=True)}


# --------------------------------------------------------------------------- #
# the training cell must actually select parameters
# --------------------------------------------------------------------------- #
class TestSetPhase:
    """set_phase() decides which weights get trained.

    It matched names starting with 'head', but timm's legacy_xception ends
    in 'fc' — so phase 1 selected ZERO parameters. Locally that only showed
    up as "optimizer got an empty parameter list" after the notebook was
    already queued on a T4. Executing the notebook's own function against a
    real model catches it here instead, on every commit, with no GPU.
    """

    @staticmethod
    def _load_set_phase(model):
        """Exec the notebook cell that defines set_phase, with a real model
        already in scope so the cell's trailing `set_phase(model, 1)` runs
        too — that call is precisely what failed on Kaggle."""
        import torch.nn as nn

        nb = json.loads(REAL_NOTEBOOK.read_text(encoding="utf-8"))
        for i, c in enumerate(nb["cells"]):
            src = "".join(c["source"])
            if "def set_phase" in src:
                ns: dict = {"model": model, "nn": nn}
                exec(compile(src, f"<cell {i}>", "exec"), ns)
                return ns["set_phase"]
        raise AssertionError("notebook no longer defines set_phase")

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_phase1_selects_the_head(self, capsys):
        timm = pytest.importorskip("timm")
        model = timm.create_model("legacy_xception", num_classes=2,
                                  pretrained=False)
        set_phase = self._load_set_phase(model)

        set_phase(model, 1)
        assert "phase 1" in capsys.readouterr().out

        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        assert trainable, "phase 1 selected no parameters"
        # the head of legacy_xception is the final fc layer
        assert "fc.weight" in trainable and "fc.bias" in trainable
        # and nothing from the backbone
        assert not any(n.startswith("block") for n in trainable)

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_phase1_is_a_strict_subset_of_phase2(self):
        timm = pytest.importorskip("timm")
        model = timm.create_model("legacy_xception", num_classes=2,
                                  pretrained=False)
        set_phase = self._load_set_phase(model)

        set_phase(model, 1)
        p1 = {n for n, p in model.named_parameters() if p.requires_grad}
        set_phase(model, 2)
        p2 = {n for n, p in model.named_parameters() if p.requires_grad}

        assert p1 < p2, "phase 1 should train strictly less than phase 2"
        assert len(p2) == len(list(model.named_parameters()))

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_unknown_phase_is_rejected(self):
        timm = pytest.importorskip("timm")
        model = timm.create_model("legacy_xception", num_classes=2,
                                  pretrained=False)
        set_phase = self._load_set_phase(model)
        with pytest.raises(ValueError, match="unknown phase"):
            set_phase(model, 99)


# --------------------------------------------------------------------------- #
# the real notebook
# --------------------------------------------------------------------------- #
class TestRealNotebook:
    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_shipped_notebook_is_valid(self):
        errs = validate(REAL_NOTEBOOK)
        assert errs == [], "\n".join(errs)

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_shipped_notebook_has_no_stored_outputs(self):
        nb = json.loads(REAL_NOTEBOOK.read_text(encoding="utf-8"))
        for i, c in enumerate(nb["cells"]):
            assert not c.get("outputs"), f"cell {i} has stored outputs"
            assert c.get("execution_count") in (None, 0), \
                f"cell {i} has a stale execution_count"

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_shipped_notebook_saves_provenance_the_gate_requires(self):
        """The whole notebook is pointless if infer.py refuses the result.

        Checks the save cell actually writes `deeptrace_meta` with the two
        fields Provenance.is_complete demands.
        """
        nb = json.loads(REAL_NOTEBOOK.read_text(encoding="utf-8"))
        src = "".join("".join(c.get("source", [])) for c in nb["cells"]
                      if c["cell_type"] == "code")

        assert '"deeptrace_meta"' in src, "save cell does not write provenance"
        assert '"dataset"' in src, "provenance missing 'dataset'"
        assert '"trained_at"' in src, "provenance missing 'trained_at'"
        assert "model_state_dict" in src, "weights must go under model_state_dict"

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_shipped_notebook_uses_the_shared_contract_constants(self):
        """MODEL_NAME and the normalisation must match infer.py exactly."""
        nb = json.loads(REAL_NOTEBOOK.read_text(encoding="utf-8"))
        src = "".join("".join(c.get("source", [])) for c in nb["cells"]
                      if c["cell_type"] == "code")

        from backend.pipeline.infer import (INPUT_SIZE, MODEL_NAME,
                                            NORMALIZE_MEAN, NORMALIZE_STD)

        assert f'MODEL_NAME = "{MODEL_NAME}"' in src
        assert f"INPUT_SIZE = {INPUT_SIZE}" in src
        assert f"NORMALIZE_MEAN = {NORMALIZE_MEAN}" in src
        assert f"NORMALIZE_STD = {NORMALIZE_STD}" in src

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_shipped_notebook_labels_real_as_zero(self):
        """predict_crop returns probs[1] as P(fake) — if the notebook
        trained with fake=0, every reported score would be inverted while
        still looking completely plausible."""
        nb = json.loads(REAL_NOTEBOOK.read_text(encoding="utf-8"))
        src = "".join("".join(c.get("source", [])) for c in nb["cells"]
                      if c["cell_type"] == "code")
        assert 'LABELS = ("real", "fake")' in src


# --------------------------------------------------------------------------- #
# TRAIN/SERVE PARITY — the test that matters most
# --------------------------------------------------------------------------- #
def _extract_notebook_preprocess() -> callable:
    """Exec just enough of the notebook to get its `preprocess` function.

    The cell holding `preprocess` also ends with a sanity check that needs
    the dataset, so we cannot exec the whole cell — we pull out only the
    constants and the function definition via AST.
    """
    import ast

    import cv2
    import numpy as np

    nb = json.loads(REAL_NOTEBOOK.read_text(encoding="utf-8"))
    cell_src = next(
        ("".join(c.get("source", [])) for c in nb["cells"]
         if c["cell_type"] == "code"
         and "def preprocess(" in "".join(c.get("source", []))),
        None,
    )
    assert cell_src, "notebook no longer defines preprocess()"

    wanted_names = {"INPUT_SIZE", "NORMALIZE_MEAN", "NORMALIZE_STD",
                    "_MEAN", "_STD"}
    kept: list[ast.stmt] = []
    for node in ast.parse(cell_src).body:
        if isinstance(node, ast.FunctionDef) and node.name == "preprocess":
            kept.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in wanted_names for t in targets):
                kept.append(node)

    assert any(isinstance(n, ast.FunctionDef) for n in kept), \
        "could not find preprocess() in its cell"

    ns: dict = {"np": np, "cv2": cv2, "Path": Path, "IOError": IOError}
    exec(compile(ast.Module(body=kept, type_ignores=[]),   # noqa: S102
                 "notebook_preprocess", "exec"), ns)
    return ns["preprocess"]


class TestTrainServeParity:
    """The notebook's preprocessing must produce the SAME tensor as infer.py.

    If these diverge, the model is fed at inference something it never saw
    during training — and nothing raises an error. Probabilities still come
    out between 0 and 1, just systematically wrong. This is the classic
    train/serve skew, and it is silent.
    """

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    @pytest.mark.skipif(
        not (REPO / "data" / "training" / "crops").exists(),
        reason="no crops prepared yet")
    def test_outputs_are_identical_on_a_real_crop(self):
        from backend.pipeline.infer import preprocess_crop

        crops = sorted((REPO / "data" / "training" / "crops")
                       .glob("*/*/*.jpg"))
        assert crops, "crops directory is empty"

        theirs = _extract_notebook_preprocess()

        import cv2

        checked = 0
        for path in crops[:5]:
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            expected = preprocess_crop(img)          # infer.py
            actual = theirs(path)                    # notebook
            np.testing.assert_allclose(
                actual, expected, rtol=0, atol=1e-6,
                err_msg=f"notebook and infer.py disagree on {path.name}")
            checked += 1
        assert checked == 5

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_notebook_and_infer_agree_on_shape_and_range(self, tmp_path):
        """Works even without the dataset: a synthetic 299x299 image.

        Written as PNG, not JPEG — JPEG is LOSSY, so the file read back
        would differ from the array written, and the comparison would be
        testing OpenCV's compressor rather than our two preprocessors.
        (The first version of this test used JPEG and failed on 99% of
        pixels for exactly that reason.)

        Lives in tmp_path rather than the repo — nothing is ever written to
        the project tree and then deleted.
        """
        import cv2

        from backend.pipeline.infer import preprocess_crop

        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, size=(299, 299, 3), dtype=np.uint8)
        probe = tmp_path / "parity_probe.png"
        assert cv2.imwrite(str(probe), img), "could not write probe"

        # both sides consume the SAME file, so any difference is ours
        reread = cv2.imread(str(probe), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(reread, img)   # PNG must be lossless

        theirs = _extract_notebook_preprocess()
        np.testing.assert_allclose(theirs(probe), preprocess_crop(reread),
                                   rtol=0, atol=1e-6)


# --------------------------------------------------------------------------- #
# synthetic notebooks — each one reproduces a real bug class
# --------------------------------------------------------------------------- #
class TestDetectsBadNotebooks:
    def test_good_notebook_passes(self, tmp_path):
        p = _write_nb(tmp_path / "ok.ipynb",
                      [_md("# hi"), _code("x = 1\nprint(x)")])
        assert validate(p) == []

    def test_syntax_error_is_caught(self, tmp_path):
        p = _write_nb(tmp_path / "bad.ipynb",
                      [_code("def broken(:\n    pass")])
        errs = validate(p)
        assert errs and any("SyntaxError" in e for e in errs)

    def test_missing_module_is_caught(self, tmp_path):
        """The bug I actually shipped: a placeholder import of a module that
        does not exist. It compiles fine and raises only when run."""
        p = _write_nb(tmp_path / "bad.ipynb",
                      [_code("from backend_probe import contract_check")])
        errs = validate(p)
        assert errs and any("does not resolve" in e for e in errs)

    def test_typo_in_import_is_caught(self, tmp_path):
        p = _write_nb(tmp_path / "bad.ipynb", [_code("import numppy")])
        errs = validate(p)
        assert errs and any("numppy" in e for e in errs)

    def test_stored_outputs_are_caught(self, tmp_path):
        nb_path = tmp_path / "stale.ipynb"
        nb_path.write_text(json.dumps({
            "cells": [{"cell_type": "code", "metadata": {},
                       "outputs": [{"output_type": "stream", "text": ["old"]}],
                       "execution_count": 3, "source": ["x = 1\n"]}],
            "metadata": {}, "nbformat": 4, "nbformat_minor": 5,
        }), encoding="utf-8")
        errs = validate(nb_path)
        assert errs and any("stored outputs" in e for e in errs)

    def test_empty_code_cell_is_caught(self, tmp_path):
        p = _write_nb(tmp_path / "empty.ipynb", [_code("   \n")])
        errs = validate(p)
        assert errs and any("empty code cell" in e for e in errs)

    def test_invalid_json_is_caught(self, tmp_path):
        p = tmp_path / "broken.ipynb"
        p.write_text("{not json", encoding="utf-8")
        errs = validate(p)
        assert errs and any("invalid JSON" in e for e in errs)

    def test_no_cells_is_caught(self, tmp_path):
        p = _write_nb(tmp_path / "none.ipynb", [])
        errs = validate(p)
        assert errs and any("no cells" in e for e in errs)

    def test_missing_file_reported_by_main(self, capsys, tmp_path):
        from scripts.validate_notebook import main
        rc = main(["validate_notebook.py", str(tmp_path / "absent.ipynb")])
        assert rc == 1
        assert "MISSING" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# the allowlist must stay small and justified
# --------------------------------------------------------------------------- #
class TestAllowlist:
    def test_allowlist_is_only_kaggle_only_modules(self):
        """Every entry must be genuinely absent locally but present on
        Kaggle — otherwise it becomes a hole that hides real typos."""
        import importlib.util

        for name in KAGGLE_ONLY:
            assert importlib.util.find_spec(name) is None, (
                f"{name} IS installed locally, so it does not belong in "
                f"KAGGLE_ONLY — remove it"
            )

    def test_common_modules_are_not_allowlisted(self):
        for name in ("torch", "numpy", "cv2", "timm", "os", "json"):
            assert name not in KAGGLE_ONLY


# --------------------------------------------------------------------------- #
# the phase-2 loop must not be able to lose every epoch it trained
# --------------------------------------------------------------------------- #
class TestSafetyNet:
    """The official checkpoint is written only AFTER the phase-2 loop.

    A Kaggle session cut off at the 12-hour limit would therefore destroy
    every epoch trained. Measured run-to-run variance on the same hardware
    was 2x (phase-1 epoch: 84s in run 3, 42s in run 4 for identical work),
    so a timeout is a real possibility rather than a hypothetical.
    """

    @staticmethod
    def _cells() -> list[str]:
        nb = json.loads(REAL_NOTEBOOK.read_text(encoding="utf-8"))
        return ["".join(c["source"]) for c in nb["cells"]]

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_intermediate_checkpoint_written_inside_the_improved_branch(self):
        cells = self._cells()
        phase2 = next(s for s in cells if "EPOCHS_PHASE2" in s)

        assert "best_so_far.pt" in phase2, \
            "phase 2 never saves to disk - a timeout would lose everything"

        # it must be written WHEN IMPROVING, i.e. inside the `improved`
        # branch - saving once after the loop is exactly the bug this
        # guards against
        head, _, tail = phase2.partition("if improved:")
        assert tail, "phase 2 no longer has an `if improved:` branch"
        branch, _, _ = tail.partition("\n    else:")
        assert "best_so_far.pt" in branch, \
            "best_so_far.pt must be saved inside the `if improved:` branch"

        # and it must precede the final restore/save, not follow it
        assert phase2.index("best_so_far.pt") < \
            phase2.index("# restore the BEST weights")

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_intermediate_checkpoint_carries_honest_provenance(self):
        """If we ever salvage this file it must pass the same honesty gate
        as the finished artifact — but its notes must say plainly that it
        is an intermediate save, so nobody quotes it as the final model."""
        cells = self._cells()
        phase2 = next(s for s in cells if "EPOCHS_PHASE2" in s)
        block = phase2[phase2.index("torch.save"):phase2.index("best_so_far.pt")]

        assert "dataset" in block and "trained_at" in block, \
            "partial checkpoint would be refused by infer.py's gate"
        assert "INTERMEDIATE" in phase2, \
            "the notes must identify this as a partial save"

    @pytest.mark.skipif(not REAL_NOTEBOOK.exists(),
                        reason="notebook not written yet")
    def test_dataset_description_is_single_sourced(self):
        """The dataset string appears in the intermediate save and in the
        final meta. If the two are written out separately they will drift,
        and a reader could be told two different things about one model."""
        import re

        cells = self._cells()

        # exactly one cell DEFINES it (an assignment, not merely a use)
        defining = [i for i, s in enumerate(cells)
                    if re.search(r"^DATASET_DESC\s*=", s, re.M)]
        assert len(defining) == 1, \
            f"DATASET_DESC defined in cells {defining}, expected exactly 1"

        # the literal text may appear ONLY in that definition
        literal = "FaceForensics++ c23, 700 real + 700 fake subset"
        carriers = [i for i, s in enumerate(cells) if literal in s]
        assert carriers == defining, (
            f"the dataset description literal appears in cells {carriers} "
            f"but is defined in {defining} - it must live in one place")

        # both save sites must reference the shared name. Match on
        # torch.save too: markdown cells discuss `deeptrace_meta` in prose
        # and are not saves.
        savers = [s for s in cells
                  if "deeptrace_meta" in s and "torch.save" in s]
        assert len(savers) >= 2, "expected intermediate + final saves"
        for s in savers:
            assert "DATASET_DESC" in s, \
                "a checkpoint save hardcodes the dataset string instead"
