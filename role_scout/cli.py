"""CLI entry point for Role Scout."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

from dotenv import load_dotenv

from role_scout.agent import JobEvaluationAgent, format_trace, write_trace_jsonl
from role_scout.clustering import RoleCluster, cluster_postings, interleave_by_company
from role_scout.db import JobDB
from role_scout.digest import (
    PreviouslyScoredUpdate,
    ScoredJob,
    render_digest_markdown,
    write_digest,
)
from role_scout.eval_harness import (
    format_eval_report,
    load_golden_cases,
    run_eval_suite,
    save_eval_report,
)
from role_scout.fetchers import discover_ats_slug, fetch_all_companies
from role_scout.filters import check_filter, parse_applications_md
from role_scout.models import JobPosting, TraceExportRecord, load_config
from role_scout.notify import send_macos_notification
from role_scout.scorer import create_scorer
from role_scout.telemetry import track_job_agent
from role_scout.tools import ToolContext

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def cmd_run(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    load_dotenv(config_path.parent / ".env")
    cfg = load_config(config_path)

    started_at = datetime.now(UTC).isoformat()
    today = date.today().isoformat()

    enabled_aggs = [a for a in cfg.aggregators if a.enabled]
    agg_note = f" + {len(enabled_aggs)} remote aggregator(s)" if enabled_aggs else ""
    print(f"[role_scout] Scanning {len(cfg.companies)} companies{agg_note}...")
    fetch_res = fetch_all_companies(cfg.companies, aggregators=cfg.aggregators)
    errors = list(fetch_res.errors)
    print(f"[role_scout] Fetched {len(fetch_res.postings)} total active postings ({len(errors)} fetch warnings).")

    tracked = parse_applications_md(cfg.paths.applications)

    with JobDB(cfg.paths.db) as db:
        new_jobs = []
        for job in fetch_res.postings:
            if db.is_seen(job):
                db.touch_seen(job)
            else:
                new_jobs.append(job)

        print(f"[role_scout] New unseen postings: {len(new_jobs)}")

        candidates = []
        filtered_out_count = 0
        for job in new_jobs:
            keep, reason = check_filter(job, cfg.filters, tracked)
            if keep:
                candidates.append(job)
            else:
                filtered_out_count += 1
                if not args.dry_run:
                    db.record_filtered_out(job, reason or "filtered")

        print(
            f"[role_scout] Stage 1 filter kept {len(candidates)} candidate(s), "
            f"dropped {filtered_out_count}."
        )

        clusters = cluster_postings(candidates)
        print(
            f"[role_scout] Stage 1.5 clustered {len(candidates)} candidate(s) "
            f"into {len(clusters)} role family cluster(s)."
        )

        if args.dry_run:
            for cluster in clusters[:25]:
                rep = cluster.representative
                extra = f" ({len(cluster.openings)} openings)" if len(cluster.openings) > 1 else ""
                print(
                    f"  - [{cluster.company}] {cluster.display_title}{extra} "
                    f"({rep.location or 'Unspecified'})"
                )
            if len(clusters) > 25:
                print(f"  ... and {len(clusters) - 25} more.")
            if errors:
                print("\nFetch warnings:")
                for err in errors:
                    print(f"  ! {err}")
            return 0

        db.backfill_cluster_keys()

        previously_scored_updates: list[PreviouslyScoredUpdate] = []
        fresh_clusters: list[RoleCluster] = []
        grouped_count = 0

        for cluster in clusters:
            prior = db.find_recent_scored_cluster(cluster.cluster_key, within_days=30)
            if prior is not None:
                prior_result = prior["result"]
                for opening in cluster.openings:
                    db.record_grouped(
                        opening,
                        cluster_key=cluster.cluster_key,
                        result=prior_result,
                        digest_date=today,
                    )
                grouped_count += len(cluster.openings)
                previously_scored_updates.append(
                    PreviouslyScoredUpdate(
                        company=cluster.company,
                        display_title=cluster.display_title,
                        previous_score=int(prior["score"]),
                        previous_tier=str(prior["tier"]),
                        previous_digest_date=str(prior["digest_date"] or "unknown"),
                        previous_url=str(prior["url"]),
                        new_openings=cluster.openings,
                    )
                )
            else:
                fresh_clusters.append(cluster)

        if previously_scored_updates:
            print(
                f"[role_scout] Matched {len(previously_scored_updates)} cluster(s) "
                f"({grouped_count} opening(s)) to recently scored role families."
            )

        ordered_clusters = interleave_by_company(fresh_clusters)
        limit = args.limit if args.limit is not None else cfg.llm.max_jobs_per_run
        to_score = ordered_clusters[:limit]
        if len(ordered_clusters) > limit:
            print(
                f"[role_scout] Capping LLM scoring to {limit} role cluster(s) this run "
                f"({len(ordered_clusters) - limit} deferred to next run)."
            )

        scored_items: list[ScoredJob] = []
        provider_name = args.provider or cfg.llm.provider
        if args.model:
            model_name = args.model
        elif provider_name == "ollama":
            model_name = cfg.llm.ollama_model
        elif provider_name == "claude":
            model_name = cfg.llm.claude_model
        else:
            model_name = cfg.llm.model

        if to_score:
            use_agent = bool(getattr(args, "agent", False)) or (
                cfg.llm.mode == "agent" and not args.provider
            )
            if use_agent:
                tool_ctx = ToolContext.from_config(cfg, allow_writes=not args.dry_run)
                agent = JobEvaluationAgent(
                    tool_ctx=tool_ctx,
                    model=args.model or cfg.llm.model,
                    fallback_models=cfg.llm.resolved_fallback_models(),
                    max_steps=cfg.llm.agent_max_steps,
                    min_request_interval_sec=cfg.llm.min_request_interval_sec,
                    max_retries_per_step=cfg.llm.max_retries_per_step,
                )
                provider_name = agent.provider_name
                model_name = agent.model_name

                with track_job_agent(
                    "Role Scout Agent",
                    model=model_name,
                    project_path=str(config_path.parent),
                    metadata={"command": "run", "mode": "agent", "jobs_to_score": len(to_score)},
                ) as vo_session:
                    for idx, cluster in enumerate(to_score, start=1):
                        job = cluster.representative
                        extra = f" ({len(cluster.openings)} openings)" if len(cluster.openings) > 1 else ""
                        print(f"[role_scout] Agent ({idx}/{len(to_score)}): {cluster.company} — {cluster.display_title}{extra}")
                        try:
                            if len(cluster.openings) > 1:
                                run = agent.evaluate_with_trace(
                                    job,
                                    vo_session=vo_session,
                                    openings=cluster.openings,
                                    display_title=cluster.display_title,
                                )
                            else:
                                run = agent.evaluate_with_trace(job, vo_session=vo_session)
                            result = run.result
                            db.record_scored(
                                job,
                                result,
                                today,
                                cluster_key=cluster.cluster_key,
                            )
                            for opening in cluster.openings:
                                if opening.unique_key != job.unique_key:
                                    db.record_grouped(
                                        opening,
                                        cluster_key=cluster.cluster_key,
                                        result=result,
                                        digest_date=today,
                                    )
                                    grouped_count += 1
                            scored_items.append(
                                ScoredJob(
                                    job=job,
                                    result=result,
                                    display_title=cluster.display_title,
                                    openings=cluster.openings,
                                )
                            )
                            saved_note = f", saved={Path(run.trace.saved_posting_path).name}" if run.trace.saved_posting_path else ""
                            print(
                                f"            -> score={result.score} ({result.tier}), "
                                f"steps={run.trace.steps}, tools={len(run.trace.tool_calls)}{saved_note}"
                            )
                        except Exception as exc:  # noqa: BLE001
                            vo_session.error(f"Agent scoring failed for {cluster.company} — {cluster.display_title}: {exc}")
                            errors.append(f"Agent scoring failed for {cluster.company} — {cluster.display_title}: {exc}")
            else:
                resume_text = cfg.paths.resume.read_text(encoding="utf-8")
                profile_text = cfg.paths.profile.read_text(encoding="utf-8")
                scorer = create_scorer(
                    cfg.llm,
                    resume_text=resume_text,
                    profile_text=profile_text,
                    provider_override=args.provider,
                    model_override=args.model,
                )
                provider_name = scorer.provider_name
                model_name = scorer.model_name

                with track_job_agent(
                    f"Role Scout Scorer ({provider_name})",
                    model=model_name,
                    project_path=str(config_path.parent),
                    metadata={"command": "run", "mode": "single_shot", "jobs_to_score": len(to_score)},
                ) as vo_session:
                    for idx, cluster in enumerate(to_score, start=1):
                        job = cluster.representative
                        extra = f" ({len(cluster.openings)} openings)" if len(cluster.openings) > 1 else ""
                        print(f"[role_scout] Scoring ({idx}/{len(to_score)}): {cluster.company} — {cluster.display_title}{extra}")
                        vo_session.thinking(
                            f"Scoring ({idx}/{len(to_score)}): {cluster.company} — {cluster.display_title}",
                            payload={"company": cluster.company, "title": cluster.display_title, "openings": len(cluster.openings)},
                        )
                        try:
                            if len(cluster.openings) > 1:
                                result = scorer.score(
                                    job,
                                    openings=cluster.openings,
                                    display_title=cluster.display_title,
                                )
                            else:
                                result = scorer.score(job)
                            db.record_scored(
                                job,
                                result,
                                today,
                                cluster_key=cluster.cluster_key,
                            )
                            for opening in cluster.openings:
                                if opening.unique_key != job.unique_key:
                                    db.record_grouped(
                                        opening,
                                        cluster_key=cluster.cluster_key,
                                        result=result,
                                        digest_date=today,
                                    )
                                    grouped_count += 1
                            scored_items.append(
                                ScoredJob(
                                    job=job,
                                    result=result,
                                    display_title=cluster.display_title,
                                    openings=cluster.openings,
                                )
                            )
                            vo_session.log(
                                f"Scored {cluster.company} — {cluster.display_title}: {result.score} ({result.tier})",
                                payload={"company": cluster.company, "title": cluster.display_title, "score": result.score, "tier": result.tier},
                            )
                        except Exception as exc:  # noqa: BLE001
                            vo_session.error(f"Scoring failed for {cluster.company} — {cluster.display_title}: {exc}")
                            errors.append(f"Scoring failed for {cluster.company} — {cluster.display_title}: {exc}")

        strong_matches = [x for x in scored_items if x.result.score >= cfg.scoring.strong_threshold]
        notable_matches = [x for x in scored_items if x.result.score >= cfg.scoring.notify_min_score]

        db.record_run(
            started_at=started_at,
            provider=provider_name,
            model=model_name,
            companies_scanned=len(cfg.companies),
            fetched_count=len(fetch_res.postings),
            new_count=len(new_jobs),
            filtered_out_count=filtered_out_count,
            scored_count=len(scored_items),
            strong_count=len(strong_matches),
            errors=errors,
        )

    digest_md = render_digest_markdown(
        digest_date=today,
        scored_jobs=scored_items,
        scoring_cfg=cfg.scoring,
        companies_scanned=len(cfg.companies),
        fetched_count=len(fetch_res.postings),
        new_count=len(new_jobs),
        filtered_out_count=filtered_out_count,
        errors=errors,
        provider=provider_name,
        model=model_name,
        previously_scored_updates=previously_scored_updates,
        grouped_count=grouped_count,
    )
    out_path = write_digest(cfg.paths.digest_dir, today, digest_md)
    print(f"[role_scout] Digest written to {out_path}")

    if not args.no_notify and notable_matches:
        top_preview = ", ".join(
            f"{x.job.company} ({x.result.score})"
            for x in sorted(notable_matches, key=lambda i: i.result.score, reverse=True)[:3]
        )
        ok = send_macos_notification(
            title="Role Scout",
            subtitle=f"{len(notable_matches)} new match(es) >= {cfg.scoring.notify_min_score}",
            message=f"{top_preview} — click to open digests/{today}.md",
            open_path=out_path,
        )
        if not ok:
            print("[role_scout] Warning: macOS notification failed.")

    return 0


def cmd_discover_ats(args: argparse.Namespace) -> int:
    print(f"Probing Greenhouse, Lever, and Ashby for slug '{args.slug}'...")
    matches = discover_ats_slug(args.slug)
    if not matches:
        print("No public ATS board found for that slug.")
        return 1
    for ats, count in matches:
        print(f"  FOUND: ats={ats}, slug={args.slug} ({count} active jobs)")
    return 0


def cmd_test_notify(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config).resolve())
    digests = sorted(cfg.paths.digest_dir.glob("*.md")) if cfg.paths.digest_dir.exists() else []
    target = digests[-1] if digests else cfg.paths.applications
    ok = send_macos_notification(
        title="Role Scout",
        subtitle="Test notification",
        message=f"Click to open {target.name}",
        open_path=target,
    )
    print("Notification sent." if ok else "Notification failed (are you on macOS?).")
    return 0 if ok else 1


def cmd_stats(args: argparse.Namespace) -> int:
    cfg = load_config(Path(args.config).resolve())
    with JobDB(cfg.paths.db) as db:
        stats = db.get_stats()
    print(
        f"Runs: {stats['runs']} | Total seen: {stats['total_seen']} | "
        f"Filtered out: {stats['filtered_out']} | Scored: {stats['scored']} | "
        f"Strong (80+): {stats['strong_80_plus']}"
    )
    if stats["top_jobs"]:
        print("\nTop scored roles:")
        for row in stats["top_jobs"]:
            print(f"  [{row['score']}] {row['company']} — {row['title']} ({row['digest_date']})")
            print(f"       {row['url']}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    """Run the Stage 2 tool-using agent on a single local job posting file and print the full trace."""
    config_path = Path(args.config).resolve()
    load_dotenv(config_path.parent / ".env")
    cfg = load_config(config_path)

    posting_path = Path(args.posting_file).resolve()
    if not posting_path.exists():
        print(f"Posting file not found: {posting_path}")
        return 1

    text = posting_path.read_text(encoding="utf-8")
    parts = posting_path.stem.split("-", 1)
    company = args.company or parts[0].strip()
    title = args.title or (parts[1].replace("-", " ").strip() if len(parts) > 1 else posting_path.stem)

    job = JobPosting(
        ats="greenhouse",
        company=company,
        external_id=f"local:{posting_path.name}",
        title=title,
        location=args.location or "",
        url=args.url or f"file://{posting_path}",
        description_text=text,
    )

    tool_ctx = ToolContext.from_config(cfg, allow_writes=args.allow_save)
    agent = JobEvaluationAgent(
        tool_ctx=tool_ctx,
        model=args.model or cfg.llm.model,
        fallback_models=cfg.llm.resolved_fallback_models(),
        max_steps=args.max_steps or cfg.llm.agent_max_steps,
        min_request_interval_sec=cfg.llm.min_request_interval_sec,
        max_retries_per_step=cfg.llm.max_retries_per_step,
    )

    print(f"[role_scout] Running Stage 2 agent on '{posting_path.name}' (allow_writes={args.allow_save})...\n")
    run = agent.evaluate_with_trace(job)
    print(format_trace(run))
    if args.trace_out:
        trace_out_path = Path(args.trace_out).resolve()
        record = TraceExportRecord(
            timestamp_utc=datetime.now(UTC).isoformat(),
            source="inspect",
            mode="agent",
            company=job.company,
            title=job.title,
            location=job.location,
            url=job.url,
            result=run.result,
            trace=run.trace,
        )
        write_trace_jsonl([record], trace_out_path)
        print(f"\n[role_scout] Trace JSONL written to {trace_out_path}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Run the golden eval harness in agent or single_shot mode."""
    config_path = Path(args.config).resolve()
    load_dotenv(config_path.parent / ".env")
    cfg = load_config(config_path)

    default_cases = config_path.parent / "evals" / "golden_cases.yaml"
    cases_path = Path(args.cases_file).resolve() if args.cases_file else default_cases
    cases = load_golden_cases(cases_path)

    if args.case:
        cases = [c for c in cases if c.id == args.case]
        if not cases:
            print(f"No golden case found with id '{args.case}'.")
            return 1

    trace_out_path = Path(args.trace_out).resolve() if args.trace_out else None
    summary = run_eval_suite(
        cfg,
        cases,
        mode=args.mode,
        model_override=args.model,
        trace_out=trace_out_path,
    )
    print("\n" + format_eval_report(summary))

    if args.save_report:
        report_dir = cfg.paths.db.parent / "eval_runs"
        saved = save_eval_report(summary, report_dir)
        print(f"\n[role_scout] Eval report saved to {saved}")

    if trace_out_path is not None:
        print(f"\n[role_scout] Trace JSONL written to {trace_out_path}")

    return 0 if summary.passed_cases == summary.total_cases else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="role_scout",
        description="ATS job discovery and agentic role evaluation pipeline.",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Fetch, filter, score, and generate today's digest")
    p_run.add_argument("--dry-run", action="store_true", help="Fetch and filter only; no DB writes or LLM calls")
    p_run.add_argument("--limit", type=int, default=None, help="Max jobs to score with the LLM this run")
    p_run.add_argument("--provider", choices=["gemini", "claude", "ollama"], default=None, help="Override LLM provider")
    p_run.add_argument("--model", default=None, help="Override LLM model name")
    p_run.add_argument("--agent", action="store_true", help="Use the Stage 2 tool-using Gemini agent")
    p_run.add_argument("--no-notify", action="store_true", help="Skip macOS notification")
    p_run.set_defaults(func=cmd_run)

    p_insp = sub.add_parser("inspect", help="Run the Stage 2 agent on one local posting file with full trace")
    p_insp.add_argument("posting_file", help="Path to a local job posting file")
    p_insp.add_argument("--company", default=None, help="Override company name")
    p_insp.add_argument("--title", default=None, help="Override job title")
    p_insp.add_argument("--location", default="", help="Optional location hint")
    p_insp.add_argument("--url", default=None, help="Optional posting URL")
    p_insp.add_argument("--model", default=None, help="Override Gemini model name")
    p_insp.add_argument("--max-steps", type=int, default=None, help="Override max agent steps")
    p_insp.add_argument("--allow-save", action="store_true", help="Allow saving strong matches to Interesting Job Postings/")
    p_insp.add_argument("--trace-out", default=None, help="Export the AgentTrace record to a JSONL file")
    p_insp.set_defaults(func=cmd_inspect)

    p_eval = sub.add_parser("eval", help="Run the golden eval harness (agent vs single_shot)")
    p_eval.add_argument("--mode", choices=["agent", "single_shot"], default="agent", help="Stage 2 mode to evaluate")
    p_eval.add_argument("--case", default=None, help="Run only one golden case by id")
    p_eval.add_argument("--model", default=None, help="Override Gemini model name")
    p_eval.add_argument("--cases-file", default=None, help="Path to golden_cases.yaml")
    p_eval.add_argument("--save-report", action="store_true", help="Save JSON eval report to data/eval_runs/")
    p_eval.add_argument("--trace-out", default=None, help="Export per-case AgentTrace records to a JSONL file")
    p_eval.set_defaults(func=cmd_eval)

    p_disc = sub.add_parser("discover-ats", help="Probe Greenhouse/Lever/Ashby for a company slug")
    p_disc.add_argument("slug", help="Company board slug to test (e.g. 'chainguard')")
    p_disc.set_defaults(func=cmd_discover_ats)

    p_notif = sub.add_parser("test-notify", help="Send a test macOS notification")
    p_notif.set_defaults(func=cmd_test_notify)

    p_stats = sub.add_parser("stats", help="Show SQLite stats and top scored roles")
    p_stats.set_defaults(func=cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
