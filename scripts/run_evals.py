"""Run the evaluation harness on all clips in evals/clips/.

Usage:
  python -m scripts.run_evals                    # use cache where possible
  python -m scripts.run_evals --force            # ignore cache, reprocess everything
  python -m scripts.run_evals --clip CLIP_ID     # single clip
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from config.loader import load_settings
from evals.harness import RESULTS_ROOT, _config_hash, run_clip
from evals.schema import Clip, EvalReport

CLIPS_ROOT = Path("evals/clips")


def compute_report(clip_results, settings) -> EvalReport:
    """Aggregate per-event precision/recall across clips."""
    # For each event type, gather:
    #   support     = number of labeled events of that type
    #   true_pos    = labeled events that were detected
    #   false_neg   = labeled events NOT detected
    # Precision here is a coverage-adjusted concept: "when the model flagged during
    # an event window, was it a real event". We approximate by counting all detected
    # labeled events as TP. False positives are hard to define per-event without
    # additional "normal" labeled counter-events. This is why the "normal" event
    # type exists in the schema - clips of nothing happening give FP signal.
    per_type_support = defaultdict(int)
    per_type_tp = defaultdict(int)
    per_type_fp = defaultdict(int)

    for cr in clip_results:
        for evt in cr.per_event:
            t = evt["type"]
            if evt.get("detected") is None:
                continue
            per_type_support[t] += 1
            if t == "normal":
                # For "normal" events: detected=True means signals stayed silent (good),
                # detected=False means model fired when it shouldn't (false positive).
                # Our EVENT_TO_SIGNAL for normal returns not f.any_flag; coverage=1.0
                # means the pipeline was quiet the whole window. Coverage < 1.0 means
                # at least some frames fired - count as FP.
                coverage = evt.get("coverage", 0.0) or 0.0
                if coverage >= 0.9:
                    per_type_tp[t] += 1
                else:
                    per_type_fp[t] += 1
            else:
                if evt["detected"]:
                    per_type_tp[t] += 1

    n_events_total = sum(per_type_support.values())

    per_type_precision = {}
    per_type_recall = {}
    for t, support in per_type_support.items():
        tp = per_type_tp[t]
        fp = per_type_fp[t]
        # Precision = TP / (TP + FP). For non-"normal" event types we have no per-type FP,
        # so precision defaults to 1.0 there. This is an intentional simplification for v1.
        if tp + fp > 0:
            per_type_precision[t] = tp / (tp + fp)
        else:
            per_type_precision[t] = 1.0
        # Recall = TP / support (detected + missed)
        per_type_recall[t] = tp / support if support > 0 else 0.0

    # Overall precision/recall = weighted by support.
    total_tp = sum(per_type_tp.values())
    total_fp = sum(per_type_fp.values())
    overall_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    overall_recall = total_tp / n_events_total if n_events_total > 0 else 0.0
    if overall_precision + overall_recall > 0:
        overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall)
    else:
        overall_f1 = 0.0

    return EvalReport(
        n_clips=len(clip_results),
        n_events_total=n_events_total,
        per_event_type_precision=dict(per_type_precision),
        per_event_type_recall=dict(per_type_recall),
        per_event_type_support=dict(per_type_support),
        overall_precision=overall_precision,
        overall_recall=overall_recall,
        overall_f1=overall_f1,
        per_clip=clip_results,
        config_hash=_config_hash(settings),
    )


def print_scoreboard(report: EvalReport) -> None:
    print("\n" + "=" * 70)
    print(f"EVAL REPORT  (config hash {report.config_hash})")
    print("=" * 70)
    print(f"Clips: {report.n_clips}   Events: {report.n_events_total}")
    print(f"Overall precision: {report.overall_precision:.3f}")
    print(f"Overall recall:    {report.overall_recall:.3f}")
    print(f"Overall F1:        {report.overall_f1:.3f}")
    print()
    print(f"{'event type':20s} {'support':>8s} {'precision':>11s} {'recall':>8s}")
    print("-" * 52)
    for t in sorted(report.per_event_type_support.keys()):
        s = report.per_event_type_support[t]
        p = report.per_event_type_precision.get(t, 0.0)
        r = report.per_event_type_recall.get(t, 0.0)
        print(f"{t:20s} {s:>8d} {p:>11.3f} {r:>8.3f}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="ignore cache")
    parser.add_argument("--clip", help="only run this clip id")
    args = parser.parse_args()

    settings = load_settings()

    if args.clip:
        meta_paths = [CLIPS_ROOT / f"{args.clip}.json"]
        if not meta_paths[0].exists():
            print(f"ERROR: {meta_paths[0]} not found")
            return
    else:
        meta_paths = sorted(CLIPS_ROOT.glob("*.json"))
        if not meta_paths:
            print("No clips found. Record some with `python -m scripts.record_clips CLIP_ID`.")
            return

    clip_results = []
    for meta_path in meta_paths:
        clip = Clip.load(meta_path)
        if not clip.events:
            print(f"WARNING: {clip.clip_id} has no labeled events; still processing.")
        result = run_clip(clip, settings=settings, force=args.force, verbose=True)
        clip_results.append(result)

    report = compute_report(clip_results, settings)

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_ROOT / f"eval_{report.config_hash}.json"
    out_path.write_text(json.dumps(report.to_dict(), indent=2))
    print(f"Report saved: {out_path}")

    print_scoreboard(report)


if __name__ == "__main__":
    main()
