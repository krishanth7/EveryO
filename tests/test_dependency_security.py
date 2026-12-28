"""Tests for automated dependency vulnerability auditing and severity policy enforcement."""

from __future__ import annotations

import datetime
import json
import subprocess
from pathlib import Path

import pytest

from everyo.security import vulnerability
from everyo.security.vulnerability import (
    VulnerabilityException,
    parse_pip_audit_json,
    run_pip_audit,
)


def test_parse_pip_audit_clean():
    sample_json = {
        "dependencies": [
            {"name": "numpy", "version": "2.5.5", "vulns": []},
            {"name": "matplotlib", "version": "3.11.2", "vulns": []},
        ],
        "fixes": [],
    }
    report = parse_pip_audit_json(sample_json, severity_threshold="high")
    assert report.passed is True
    assert report.total_scanned == 2
    assert len(report.findings) == 0
    assert len(report.violations) == 0
    assert report.critical_count == 0
    assert report.high_count == 0


def test_parse_pip_audit_high_severity_violation():
    sample_json = {
        "dependencies": [
            {
                "name": "vulnerable-lib",
                "version": "1.0.0",
                "vulns": [
                    {
                        "id": "GHSA-xxxx-yyyy-zzzz",
                        "severity": "high",
                        "description": "Remote code execution",
                        "fix_versions": ["1.0.1"],
                    }
                ],
            }
        ],
        "fixes": [],
    }
    report = parse_pip_audit_json(sample_json, severity_threshold="high")
    assert report.passed is False
    assert len(report.findings) == 1
    assert len(report.violations) == 1
    assert report.high_count == 1
    assert report.violations[0].package == "vulnerable-lib"
    assert report.violations[0].fix_versions == ["1.0.1"]


def test_severity_threshold_filtering():
    sample_json = {
        "dependencies": [
            {
                "name": "medium-lib",
                "version": "2.0.0",
                "vulns": [
                    {
                        "id": "CVE-2026-99999",
                        "severity": "medium",
                        "description": "Information disclosure",
                        "fix_versions": ["2.0.1"],
                    }
                ],
            }
        ],
        "fixes": [],
    }
    # When threshold is 'high', a medium vulnerability should not fail policy
    report_high = parse_pip_audit_json(sample_json, severity_threshold="high")
    assert report_high.passed is True
    assert len(report_high.findings) == 1
    assert len(report_high.violations) == 0
    assert report_high.medium_count == 1

    # When threshold is 'medium', it must trigger a violation
    report_med = parse_pip_audit_json(sample_json, severity_threshold="medium")
    assert report_med.passed is False
    assert len(report_med.violations) == 1


def test_exception_suppression_active():
    sample_json = {
        "dependencies": [
            {
                "name": "flagged-pkg",
                "version": "1.2.3",
                "vulns": [
                    {
                        "id": "CVE-2026-12345",
                        "severity": "high",
                        "description": "ReDoS in parsing",
                        "fix_versions": [],
                    }
                ],
            }
        ],
        "fixes": [],
    }
    future_date = (datetime.date.today() + datetime.timedelta(days=30)).isoformat()
    exc = VulnerabilityException(
        vuln_id="CVE-2026-12345",
        package="flagged-pkg",
        justification="ReDoS vector not reachable in our pipeline",
        expires=future_date,
        reviewer="Security Audit Team",
    )
    report = parse_pip_audit_json(sample_json, severity_threshold="high", exceptions=[exc])
    assert report.passed is True
    assert len(report.violations) == 0
    assert len(report.suppressed) == 1
    assert report.suppressed[0]["exception"]["vuln_id"] == "CVE-2026-12345"


def test_expired_exception_rejected():
    sample_json = {
        "dependencies": [
            {
                "name": "flagged-pkg",
                "version": "1.2.3",
                "vulns": [
                    {
                        "id": "CVE-2026-12345",
                        "severity": "critical",
                        "description": "Critical vulnerability",
                        "fix_versions": [],
                    }
                ],
            }
        ],
        "fixes": [],
    }
    past_date = (datetime.date.today() - datetime.timedelta(days=5)).isoformat()
    exc = VulnerabilityException(
        vuln_id="CVE-2026-12345",
        package="flagged-pkg",
        justification="Temporary deferral",
        expires=past_date,
        reviewer="SecOps",
    )
    report = parse_pip_audit_json(sample_json, severity_threshold="high", exceptions=[exc])
    assert report.passed is False
    assert len(report.violations) == 1
    assert any("expired" in err for err in report.errors)


def test_save_json_report(tmp_path: Path):
    sample_json = {
        "dependencies": [{"name": "numpy", "version": "2.5.5", "vulns": []}],
        "fixes": [],
    }
    report = parse_pip_audit_json(sample_json, severity_threshold="high")
    out_file = tmp_path / "report.json"
    report.save_json(out_file)

    assert out_file.exists()
    with out_file.open("r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["passed"] is True
    assert data["total_scanned"] == 1
    assert "counts" in data
    assert data["counts"]["total_findings"] == 0


def test_run_pip_audit_mock_mode(tmp_path: Path):
    mock_data = {
        "dependencies": [
            {"name": "numpy", "version": "2.5.5", "vulns": []},
            {"name": "matplotlib", "version": "3.11.2", "vulns": []},
        ],
        "fixes": [],
    }
    out_file = tmp_path / "audit_output.json"
    report = run_pip_audit(
        severity_threshold="high",
        output_path=out_file,
        mock_json=mock_data,
    )
    assert report.passed is True
    assert out_file.exists()


def test_pip_audit_tool_error_fails_closed(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 2, stdout="", stderr="OSV service unavailable")

    monkeypatch.setattr(vulnerability.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="exit code 2"):
        vulnerability.run_pip_audit()


def test_pip_audit_missing_json_fails_closed(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, stdout="", stderr="")

    monkeypatch.setattr(vulnerability.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="no JSON output"):
        vulnerability.run_pip_audit()


def test_malformed_pip_audit_schema_rejected():
    with pytest.raises(ValueError, match="dependencies array"):
        parse_pip_audit_json({"dependencies": None})


def test_null_severity_and_fix_versions_handled_safely():
    sample_json = {
        "dependencies": [
            {
                "name": "pillow",
                "version": "13.0.0",
                "vulns": [
                    {
                        "id": "CVE-2026-137940",
                        "severity": None,
                        "description": None,
                        "fix_versions": None,
                    }
                ],
            }
        ],
    }
    report = parse_pip_audit_json(sample_json, severity_threshold="high")
    assert report.passed is False
    assert report.unknown_count == 1
    assert report.to_dict()["counts"]["unknown"] == 1
    assert report.violations[0].severity == "unknown"
    assert report.violations[0].fix_versions == []
    assert report.violations[0].description == ""


def test_invalid_severity_threshold_rejected():
    with pytest.raises(ValueError, match="Unsupported severity threshold"):
        parse_pip_audit_json({"dependencies": []}, severity_threshold="severe")


def test_invalid_fix_versions_type_rejected():
    sample_json = {
        "dependencies": [
            {
                "name": "pkg",
                "version": "1.0.0",
                "vulns": [{"id": "CVE-2026-1", "severity": "high", "fix_versions": "1.0.1"}],
            }
        ]
    }
    with pytest.raises(ValueError, match="fix_versions"):
        parse_pip_audit_json(sample_json)


def test_exception_validation_rejects_empty_and_bad_date():
    with pytest.raises(ValueError, match="non-empty string"):
        VulnerabilityException(
            vuln_id="CVE-2026-1",
            package="pkg",
            justification="   ",
            expires="2027-01-22",
            reviewer="krishanth7",
        )
    with pytest.raises(ValueError, match="Invalid expiration date"):
        VulnerabilityException(
            vuln_id="CVE-2026-1",
            package="pkg",
            justification="Approved temporarily",
            expires="not-a-date",
            reviewer="krishanth7",
        )


def test_save_json_ends_with_newline(tmp_path: Path):
    report = parse_pip_audit_json({"dependencies": []}, severity_threshold="high")
    out_file = tmp_path / "audit.json"
    report.save_json(out_file)
    assert out_file.read_text(encoding="utf-8").endswith("\n")


def _load_audit_cli():
    import importlib.util

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "run_vulnerability_audit.py"
    spec = importlib.util.spec_from_file_location("run_vulnerability_audit", script_path)
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


def test_cli_load_exceptions_repository_file():
    cli = _load_audit_cli()
    exc_file = Path(__file__).resolve().parent.parent / ".github" / "vulnerability-exceptions.json"
    exceptions = cli.load_exceptions(str(exc_file))
    assert len(exceptions) >= 1
    assert all(isinstance(exc, VulnerabilityException) for exc in exceptions)


def test_cli_load_exceptions_fails_closed(tmp_path: Path):
    cli = _load_audit_cli()

    with pytest.raises(FileNotFoundError, match="not found"):
        cli.load_exceptions(str(tmp_path / "missing.json"))

    bad_root = tmp_path / "bad_root.json"
    bad_root.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        cli.load_exceptions(str(bad_root))

    bad_entry = tmp_path / "bad_entry.json"
    bad_entry.write_text(
        json.dumps({"exceptions": [{"id": "CVE-2026-1", "package": "pkg"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required non-empty string field"):
        cli.load_exceptions(str(bad_entry))


def test_cli_main_returns_error_for_missing_exceptions_file(tmp_path: Path, capsys):
    cli = _load_audit_cli()
    rc = cli.main(["--exceptions-file", str(tmp_path / "does-not-exist.json")])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_cli_main_logs_suppressed_and_expiring_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    cli = _load_audit_cli()
    soon = (
        datetime.datetime.now(datetime.timezone.utc).date() + datetime.timedelta(days=5)
    ).isoformat()
    exc_file = tmp_path / "exceptions.json"
    exc_file.write_text(
        json.dumps(
            {
                "exceptions": [
                    {
                        "id": "CVE-2026-137940",
                        "package": "pillow",
                        "justification": "Temporary exception pending upstream patch.",
                        "expires": soon,
                        "reviewer": "krishanth7",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    mock_output = {
        "dependencies": [
            {
                "name": "pillow",
                "version": "13.0.0",
                "vulns": [{"id": "CVE-2026-137940", "severity": None, "fix_versions": []}],
            }
        ]
    }
    monkeypatch.setattr(
        vulnerability,
        "run_pip_audit",
        lambda **kwargs: run_pip_audit(mock_json=mock_output, **kwargs),
    )

    rc = cli.main(["--exceptions-file", str(exc_file)])
    captured = capsys.readouterr()
    assert rc == 0
    assert "Suppressed vulnerabilities under active exceptions:" in captured.out
    assert "CVE-2026-137940 (pillow 13.0.0)" in captured.out
    assert "expires in 5 day(s)" in captured.err
