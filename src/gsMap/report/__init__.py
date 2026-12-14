"""Load the report pipeline only when requested, not in each plot worker."""

__all__ = ["ReportDataManager", "run_report"]


def __getattr__(name):
    if name == "run_report":
        from .report import run_report

        return run_report
    if name == "ReportDataManager":
        from .report_data import ReportDataManager

        return ReportDataManager
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
