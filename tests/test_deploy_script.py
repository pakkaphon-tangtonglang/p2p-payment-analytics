"""infra/deploy.ps1 stops at the first failed az call instead of going on to upload code.

PowerShell 5.1 does not stop on a failed native command even with $ErrorActionPreference
"Stop", so every az call must go through Invoke-Az, which checks $LASTEXITCODE.
"""

import re
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "infra" / "deploy.ps1"
BARE_AZ = re.compile(r"^\s*(?:\$\w+\s*=\s*)?az\s", re.MULTILINE)


def test_every_az_call_goes_through_the_exit_code_wrapper() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    bare = [line.strip() for line in text.splitlines() if BARE_AZ.match(line)]
    assert bare == [], f"call these through Invoke-Az so a failure stops the script: {bare}"
    assert "$LASTEXITCODE" in text


def test_az_warnings_do_not_stop_the_script() -> None:
    # with output redirected, "Stop" turned an az WARNING on stderr into an error (2026-12-14)
    text = SCRIPT.read_text(encoding="utf-8")
    wrapper = text[text.index("function Invoke-Az") : text.index("& az @args")]
    assert '$ErrorActionPreference = "Continue"' in wrapper


def test_the_package_zip_is_not_made_with_compress_archive() -> None:
    # PowerShell 5.1 Compress-Archive writes "api\main.py"; on Linux that is a file name, not a
    # folder, so App Service started without the api package (2026-12-14).
    assert "Compress-Archive" not in SCRIPT.read_text(encoding="utf-8")


def test_the_bare_call_pattern_catches_both_forms() -> None:
    assert BARE_AZ.match("az group create --name x")
    assert BARE_AZ.match("$url = az deployment group create")
    assert not BARE_AZ.match("Invoke-Az group create --name x")
