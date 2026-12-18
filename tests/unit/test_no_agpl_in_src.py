"""Política de licença do detector (D-06, R-10): nenhum código/lock AGPL no caminho servido."""

from __future__ import annotations

import re
from importlib.metadata import distributions

import pytest

from tests.conftest import ROOT

SRC = ROOT / "src"
IMPORT_ULTRALYTICS = re.compile(r"^\s*(import|from)\s+ultralytics\b", re.MULTILINE)
COPYLEFT_CLASSIFIER = re.compile(r"GNU (Affero )?General Public License", re.IGNORECASE)


def test_no_ultralytics_import_in_src() -> None:
    offenders = [
        str(p.relative_to(ROOT))
        for p in SRC.rglob("*.py")
        if IMPORT_ULTRALYTICS.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_ultralytics_absent_from_main_lock() -> None:
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "ultralytics"' not in lock


def test_rfdetr_plus_extra_is_not_requested() -> None:
    for name in ("pyproject.toml", "uv.lock"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "rfdetr[plus]" not in text
        assert not re.search(r'name = "rfdetr"[^\[]*\n(.|\n)*?extra = \["plus"\]', text)


COPYLEFT_ID = re.compile(
    r"\b(A?GPL)(v?\d|-\d|\b)|General Public License|\bPML\b|\bCC-BY-NC\b|NonCommercial",
    re.IGNORECASE,
)
LGPL_SAFE = re.compile(
    r"\bLGPL(?:v?\d|-\d+(?:\.\d+)?(?:-(?:only|or-later))?)?\b"
    r"|GNU\s+(?:Lesser|Library)\s+General\s+Public\s+License",
    re.IGNORECASE,
)


def _flags_copyleft(text: str) -> bool:
    """Detecta GPL/AGPL/PML/NC mesmo quando combinadas com LGPL ou licenças permissivas."""
    cleaned = LGPL_SAFE.sub(" ", text)
    return bool(COPYLEFT_ID.search(cleaned))


def _license_field_id(meta_license: str) -> str:
    """Campo ``License:`` só quando é um identificador curto (alguns pacotes, como scipy, põem o
    texto inteiro da licença ali, que cita GPL ao descrever componentes de terceiros)."""
    text = meta_license.strip()
    return text if text and "\n" not in text and len(text) <= 100 else ""


def test_no_gpl_or_agpl_distribution_installed() -> None:
    """Nenhuma dependência instalada declara GPL/AGPL/PML (LGPL é permitida pela RNF-16)."""
    offenders = []
    for dist in distributions():
        meta = dist.metadata
        classifiers = [c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
        declared = [
            meta.get("License-Expression") or "",
            _license_field_id(meta.get("License") or ""),
        ]
        flagged = any(
            COPYLEFT_CLASSIFIER.search(c) and "Lesser" not in c and "Library" not in c
            for c in classifiers
        ) or any(_flags_copyleft(text) for text in declared if text)
        if flagged:
            offenders.append(f"{meta.get('Name')} ({'; '.join(filter(None, declared))})")
    assert offenders == []


@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        ("GPL-2.0-or-later", True),
        ("GPLv3", True),
        ("AGPL-3.0", True),
        ("GNU General Public License v3", True),
        ("PML 1.0", True),
        ("GPL-3.0 AND LGPL-2.1", True),
        ("LGPL-2.1-or-later AND GPL-3.0-only", True),
        ("GNU Lesser General Public License v2.1 AND GPLv3", True),
        ("MIT AND CC-BY-NC-4.0", True),
        ("CC-BY-NC-SA-3.0", True),
        ("LGPL-2.1-or-later", False),
        ("GNU Lesser General Public License v3", False),
        ("MIT AND LGPL-2.1-or-later", False),
        ("MIT", False),
        ("Apache-2.0", False),
    ],
)
def test_copyleft_detector(text: str, flagged: bool) -> None:
    """Regressão: o campo ``License:`` (ex.: ``GPLv3``) não era inspecionado."""
    assert _flags_copyleft(_license_field_id(text)) is flagged


def test_ultralytics_baseline_is_isolated() -> None:
    """O baseline AGPL (v2, E12) não pode entrar no projeto principal nem ser importado por src/."""
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "third_party/ultralytics" not in pyproject
    offenders = [
        str(p.relative_to(ROOT))
        for p in SRC.rglob("*.py")
        if "third_party/ultralytics" in p.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_license_allowlist_forbids_copyleft_and_nc() -> None:
    """``configs/license_allowlist.txt`` (RNF-16) existe e não permite AGPL/GPL/PML/NC."""
    path = ROOT / "configs" / "license_allowlist.txt"
    entries = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert {"MIT", "BSD", "Apache", "ISC", "PSF", "MPL", "LGPL", "CC0"}.issubset(set(entries))
    for entry in entries:
        assert not _flags_copyleft(entry), f"Allowlist contém copyleft proibido: {entry}"
        assert "NC" not in entry.upper() and "NONCOMMERCIAL" not in entry.upper(), entry
