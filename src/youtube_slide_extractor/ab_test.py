"""A/B test harness for slide-extractor detection/enhancement strategies."""

import argparse
import csv
import json
import os
import time
from dataclasses import asdict, dataclass

from .extract_slides import extract_slides


@dataclass
class RunResult:
    video: str
    video_id: str
    webcam_strategy: str
    bottom_strategy: str
    enhance: bool
    slide_count: int
    runtime: float


def _video_id(url: str) -> str:
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    return url.rstrip("/").split("/")[-1]


def _format_duration(seconds: float) -> str:
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes}m {secs}s"


def run_matrix(videos: list[str], output_dir: str) -> list[RunResult]:
    os.makedirs(output_dir, exist_ok=True)

    webcam_strategies = ["frequency", "dnn", "mediapipe", "ensemble"]
    bottom_strategies = ["fixed", "temporal"]
    enhance_flags = [False, True]

    total_runs = len(videos) * len(webcam_strategies) * len(bottom_strategies) * len(enhance_flags)
    results: list[RunResult] = []

    for video_idx, video in enumerate(videos):
        vid = _video_id(video)
        for run_idx, webcam in enumerate(webcam_strategies):
            for bottom in bottom_strategies:
                for enhance in enhance_flags:
                    progress = len(results) + 1
                    print(
                        f"\n[{progress}/{total_runs}] Video {vid} | webcam={webcam} | bottom={bottom} | enhance={enhance}"
                    )
                    out_name = f"{vid}_{webcam}_{bottom}_enhance{enhance}.pdf"
                    out_path = os.path.join(output_dir, out_name)

                    start = time.perf_counter()
                    try:
                        extract_slides(
                            video,
                            out_path,
                            webcam_strategy=webcam,
                            bottom_strategy=bottom,
                            enhance=enhance,
                            temp_dir=os.path.join(output_dir, "temp", vid),
                        )
                        runtime = time.perf_counter() - start
                        from pypdf import PdfReader

                        slide_count = len(PdfReader(out_path).pages)
                    except Exception as e:
                        print(f"FAILED: {e}")
                        runtime = time.perf_counter() - start
                        slide_count = -1

                    result = RunResult(
                        video=video,
                        video_id=vid,
                        webcam_strategy=webcam,
                        bottom_strategy=bottom,
                        enhance=enhance,
                        slide_count=slide_count,
                        runtime=round(runtime, 2),
                    )
                    results.append(result)

                    remaining = total_runs - progress
                    avg_time = sum(r.runtime for r in results) / progress
                    eta = remaining * avg_time
                    print(
                        f"  -> slides={slide_count}, runtime={_format_duration(runtime)}, ETA={_format_duration(eta)}"
                    )

    return results


def save_report(results: list[RunResult], output_dir: str) -> None:
    report_path = os.path.join(output_dir, "ab_report.json")
    with open(report_path, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"\nReport saved to {report_path}")

    csv_path = os.path.join(output_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(results[0]).keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))
    print(f"Summary CSV saved to {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="A/B test slide extraction strategies.")
    parser.add_argument("--video", action="append", required=True, help="YouTube video URL (can repeat)")
    parser.add_argument("--output-dir", default="ab_outputs", help="Directory for outputs")
    args = parser.parse_args()

    results = run_matrix(args.video, args.output_dir)
    save_report(results, args.output_dir)


if __name__ == "__main__":
    main()
