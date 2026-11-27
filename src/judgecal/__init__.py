"""judgecal: calibrate an LLM judge against human labels, offline."""

from .calibrate import (agreement, cohen_kappa, confusion, kappa_ci, position_bias, length_bias,
                        calibration_report, load_records)

__all__ = ["agreement", "cohen_kappa", "confusion", "kappa_ci", "position_bias", "length_bias",
           "calibration_report", "load_records"]
__version__ = "0.1.0"
