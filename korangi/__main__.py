"""One protocol per process to isolate mutable search grids and time budgets."""

import argparse
from importlib import import_module
from pathlib import Path

HISTORICAL = (
    "00 01 02a 02b 02b1 02b2 03 04 05a 05b 06 06-reuse 07 07a 07b 08 99".split()
)
JOBS = "paper_cpu remaining quarterly temporal_cpu temporal probe grouped cv clean_build clean_tep clean_xgb 09 10 11".split()
TRANSFER = {
    "09": ("context", "data/09/foundation_12m_inputs"),
    "10": ("full", "data/10/foundation_full_inputs"),
    "11": ("frozen", "data/ca/11/canada_07_inputs"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", choices=JOBS + ["legacy-" + j for j in HISTORICAL])
    parser.add_argument(
        "--resume",
        default="",
        help="Trusted checkpoint archive for temporal, 09, 10 or 11",
    )
    args = parser.parse_args()
    job = args.job
    if args.resume and job not in (*TRANSFER, "temporal"):
        parser.error("This protocol does not accept a resume archive")
    base = Path("outputs")
    base.mkdir(exist_ok=True)
    out = base / job
    us = Path("data/us/processed")
    if job in TRANSFER:
        module, folder = TRANSFER[job]
        if not Path(folder).is_dir():
            parser.error(f"Missing prepared inputs in {folder}")
        return import_module("." + module, __package__).run(
            Path(folder), out, resume_zip=args.resume
        )
    if not us.is_dir() and job not in ("clean_tep", "clean_xgb", "legacy-99"):
        parser.error("Prepare data/us/processed first. See docs/data.md")
    from . import grouped, models

    if job.startswith("legacy-"):
        from . import historical

        return historical.run(job.removeprefix("legacy-"))
    if job.startswith("clean_"):
        from . import clean_time

        if job == "clean_build":
            return clean_time.build(us, out)
        return clean_time.run(
            base / "clean_build", out, job.split("_")[1].upper(), models
        )
    runner = import_module("." + job, __package__)
    if job == "probe":
        return runner.train(*runner.build(us, out, models), out, models)
    if job in ("grouped", "cv"):
        return runner.run(us, out, models)
    if job == "temporal_cpu":
        return runner.run(us, out, grouped, models)
    if job == "temporal":
        return runner.run(us, out, resume_zip=args.resume)
    return runner.run(us, out)


if __name__ == "__main__":
    main()
