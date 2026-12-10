"""One entry point for the Opus runs of the codex_agent harness. Harness arguments pass through unchanged.

Run with ~/venvs/harmonize/bin/python -Bs opus.py <command> ...
  episode ...                  run.py episode (the batch starts these; same arguments as run.py)
  matcher ...                  matcher_server.py (episodes start these)
  batch [--historical] ACTION  batch.py: plan | status | run | import-standalone (defaults: Opus model and output)
  e1 --mode MODE ...           E1: batch | report | full | shortlist | loop
  e7 audit|followup ...        E7 audit and G3 / "why?" follow-ups on the historical-flow runs
  audit-writeback              writeback_v1 audit tables (writeback_audit/)
  initial-magneto              k=2 first pass from each primary run's first match_schema (e2_k2_agent_initial*.csv)
  status                       progress, failed calls, cost and quota across every flow
  probe | check-pilot | estimate | attribution | report | compare | verify-all | readme
                               offline checks and reports (analysis.py); only probe makes model calls
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hosted  # noqa: E402

P = hosted.OPUS
E1_STUDIES = ("clark", "cao", "dou", "gillette", "huang", "krug", "mcdermott")
E1_NEEDS_GO = ("wang", "vasaikar", "satpathy")  # Codex has no E1 results for these; only with Freya's go
# The Codex historical-flow archive (codex_runs_2026-11-19/batch): nine primary studies plus E2 clark match-t0.
HISTORICAL_CASES = ("e4-n1-clark-z1", "e4-n1-mcdermott-z", "e4-wang-fill-wang-z", "e4-n1-huang-z", "e6-e6-m1-cao-z",
                    "e6-e6-m1-vasaikar-z", "e6-e6-m1-krug-z", "e6-e6-m1-gillette-z", "e6-e6-m1-satpathy-z",
                    "e2-item0-item0-clark-match-t0")
PRIMARY_CASES = (*HISTORICAL_CASES[:-1], "e6-e6-m1-dou-dou-z")  # the ten primary write-back studies


def _approved_selection(argv, historical):
    """`run` may only dispatch the approved queue: the one-pass selection (writeback, minus scope_decision.json
    skips) or the historical case list. Group scopes such as e2 include unplanned repeat cohorts."""
    if not argv or argv[0] != "run":
        return argv
    scopes = argv[argv.index("--scope") + 1:] if "--scope" in argv else []
    scopes = scopes[:next((i for i, s in enumerate(scopes) if s.startswith("--")), len(scopes))]
    if scopes != ["one-pass"]:
        raise SystemExit("batch run accepts only --scope one-pass (optionally with --case-id); "
                         "group scopes include unplanned repeat cohorts")
    cases = [argv[i + 1] for i, a in enumerate(argv) if a == "--case-id"]
    if historical:
        if not set(cases) <= set(HISTORICAL_CASES):
            raise SystemExit(f"historical cases must be among {HISTORICAL_CASES}")
        argv = argv + [x for case in HISTORICAL_CASES for x in ("--case-id", case)] if not cases else argv
    return argv


def episode(argv):
    run = hosted.install_run(P)
    sys.argv = [str(hosted.CODEX_AGENT / "run.py"), *argv]
    run.main()


def matcher(argv):
    server = hosted.install_matcher(P)
    sys.argv = [str(hosted.CODEX_AGENT / "matcher_server.py"), *argv]
    server.main()


def _repeat(argv):
    """--replicate N (N >= 2): a repeat pass of the ten primary write-back cases into its own --output root."""
    if "--replicate" not in argv:
        return argv, None
    i = argv.index("--replicate")
    replicate, argv = int(argv[i + 1]), argv[:i] + argv[i + 2:]
    out = Path(argv[argv.index("--output") + 1]).resolve() if "--output" in argv else None
    if replicate < 2 or out is None or out == (P.root / "writeback_v1/batch").resolve():
        raise SystemExit("--replicate N needs N >= 2 and an --output root other than the r1 batch")
    if argv and argv[0] == "run":
        cases = [argv[k + 1] for k, a in enumerate(argv) if a == "--case-id"]
        if not cases or not set(cases) <= set(PRIMARY_CASES):
            raise SystemExit(f"a repeat pass runs only the primary cases {PRIMARY_CASES} (pass them as --case-id)")
    return argv, replicate


def batch(argv):
    historical = "--historical" in argv
    argv, replicate = _repeat([a for a in argv if a != "--historical"])
    argv = _approved_selection(argv, historical)
    defaults = {"--model": P.model, "--import-standalone": str(P.root / ("writeback_v1/batch" if historical else "batch"))}
    argv += [x for flag, value in defaults.items() if flag not in argv for x in (flag, value)]
    if argv[argv.index("--model") + 1] != P.model:
        raise SystemExit(f"This driver runs {P.model} only")
    module = hosted.install_batch(P, historical, replicate)
    sys.argv = [str(hosted.CODEX_AGENT / "batch.py"), *argv]
    module.main()


def e1(argv):
    ap = argparse.ArgumentParser(prog="opus.py e1")
    ap.add_argument("--study")
    ap.add_argument("--mode", required=True, choices=["full", "shortlist", "loop", "batch", "report"])
    ap.add_argument("--column")
    ap.add_argument("--replicate", type=int, default=1)
    ap.add_argument("--model", default=P.model, choices=[P.model])
    ap.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    ap.add_argument("--extra-study", action="append", choices=E1_NEEDS_GO, default=[])
    ap.add_argument("--output", type=Path, default=P.root / "e1")
    a = ap.parse_args(argv)
    if not a.output.resolve().is_relative_to(P.root.resolve()):
        ap.error(f"--output must be inside {P.root}")
    et = hosted.install_e1(P)
    if a.mode == "batch":
        et.STUDIES = [*E1_STUDIES, *a.extra_study]
        os.environ["HBENCH_E1_APPROVED"] = ",".join(a.extra_study)  # inherited by the workers
        try:
            et.batch(a)
        finally:
            et.report(a)
    elif a.mode == "report":
        et.report(a)
    elif a.study is None:
        ap.error("--study is required for a single run")
    elif a.study in E1_NEEDS_GO and a.mode != "loop" and a.study not in os.environ.get("HBENCH_E1_APPROVED",
                                                                                       "").split(","):
        ap.error(f"{a.study} needs Freya's go: use --mode batch --extra-study {a.study}")
    else:
        et.run(a)


def e7(argv):
    if not argv or argv[0] not in ("audit", "followup"):
        raise SystemExit("usage: opus.py e7 audit|followup --raw RAW --out OUT [--arm G3|W-a|W-b]")
    action, argv = argv[0], argv[1:]
    out = Path(argv[argv.index("--out") + 1]).resolve()
    if not out.is_relative_to(P.root.resolve()):
        raise SystemExit(f"--out must be inside {P.root}")
    audit, followup = hosted.install_e7(P)
    if action == "audit":
        summary, _ = audit.study_audit(Path(argv[argv.index("--raw") + 1]).resolve(), out)
        print({k: summary[k] for k in ("completed_audited", "assessable", "with_detected_mismatch", "eligible")})
    else:
        sys.argv = [str(hosted.CODEX_AGENT / "followup.py"), *argv]
        followup.main()


def audit_writeback(argv):
    hosted.install_batch(P)
    import audit_writeback as module
    sys.argv = [str(hosted.CODEX_AGENT / "audit_writeback.py"), "--root", str(P.root / "writeback_v1"), *argv]
    raise SystemExit(module.main())


def analysis(name):
    def command(argv):
        import analysis as module
        return getattr(module, name.replace("-", "_"))(argv)
    return command


COMMANDS = {"episode": episode, "matcher": matcher, "batch": batch, "e1": e1, "e7": e7,
            "audit-writeback": audit_writeback,
            **{name: analysis(name) for name in ("initial-magneto", "probe", "check-pilot", "estimate", "attribution",
                                                 "report", "compare", "verify-all", "status", "readme",
                                                 "check-repeat")}}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        raise SystemExit(__doc__)
    return COMMANDS[argv[0]](argv[1:])


if __name__ == "__main__":
    main()
