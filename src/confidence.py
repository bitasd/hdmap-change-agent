"""Phase 4: turn each element's measurement into a verdict + confidence.

Every number below is an assumption stated up front; phase 6 (calibration) tunes them on labels.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

TOLERANCE_CM = 20.0  # paint within this of the map line = "matches" (a lane line is ~10-15 cm wide)
POSE_NOISE_CM = 5.0  # noise floor from imperfect sweep alignment (the smeared crosswalk stripes, step 8)
CROSSWALK_EDGE_NOISE_CM = 5.0  # crosswalk band edges come from percentiles, not a spread estimate
LINE_LENGTH_SCALE_M = 3.0  # seeing this much of a line = 63% sure it's the line, not a symbol/blob
# How much road must be seen before "no paint" is convincing. US dashed lines: 3 m dash + 9 m gap.
MISSING_LENGTH_SCALE_M = {"DASHED": 6.0, "SOLID": 1.0, "CROSSWALK": 1.0}
ASPHALT_INTENSITY, FAINT_INTENSITY = 10.0, 25.0  # on-line 90th-pct intensity: bare asphalt .. faint paint
DECIDE = 0.5  # below this confidence, the verdict is "uncertain"


def offset_sigma_cm(row: pd.Series) -> float:
    """1-sigma uncertainty of the measured offset: statistics of the band + a pose noise floor.

    Points within the same 0.5 m stretch of line are not independent, so the effective sample
    size is the number of 0.5 m bins seen, not the number of points. Standard error of a median
    = 1.2533 * spread / sqrt(n).
    """
    if row.type == "CROSSWALK":
        return float(np.hypot(CROSSWALK_EDGE_NOISE_CM, POSE_NOISE_CM))
    n_eff = max(1.0, row.observed_m / 0.5)
    return float(np.hypot(1.2533 * row.spread_cm / np.sqrt(n_eff), POSE_NOISE_CM))


def p_line(length_m: float) -> float:
    """Seeing `length_m` of a band: how likely it's a painted line rather than a symbol or blob."""
    return float(1 - np.exp(-length_m / LINE_LENGTH_SCALE_M))


def p_not_bare(intensity_p90: float) -> float:
    """On-line intensity: 0 = bare asphalt (<= 10), 1 = at least faint paint (>= 25), linear between."""
    return float(np.clip((intensity_p90 - ASPHALT_INTENSITY) / (FAINT_INTENSITY - ASPHALT_INTENSITY), 0, 1))


def p_identity(row: pd.Series) -> float:
    """Probability the band we measured really is this map element (not a symbol or a neighbor line)."""
    p_long = p_line(row.observed_m)
    competing = row.get("competing_m", 0.0)
    competing = 0.0 if pd.isna(competing) else competing
    return float(p_long * row.observed_m / (row.observed_m + competing))


def score(row: pd.Series) -> dict:
    """Verdict (matches / moved / paint_missing / uncertain / not_observed) + confidence + its factors."""
    if row.status == "not_observed":
        return {"verdict": "not_observed", "confidence": 0.0}

    if row.status == "measured":
        sigma = offset_sigma_cm(row)
        # P(true |offset| <= tolerance), with true offset ~ Normal(measured, sigma)
        p_within = norm.cdf(TOLERANCE_CM, row.offset_cm, sigma) - norm.cdf(-TOLERANCE_CM, row.offset_cm, sigma)
        p_id = p_identity(row)
        if abs(row.offset_cm) <= TOLERANCE_CM:
            verdict, conf, p_still = "matches", p_within * p_id, np.nan
        else:
            # "Moved" needs paint at the new spot AND no paint left at the map's spot: neither a second
            # band in the paint range near the map line, nor faint paint (below the paint range) on it.
            # Lane lines only: a crosswalk shifted by less than its width still overlaps its own stripes.
            p_still = 0.0
            if row.type != "CROSSWALK":
                competing_cm = row.get("competing_cm", np.nan)
                near_map = not pd.isna(competing_cm) and abs(competing_cm) <= TOLERANCE_CM
                p_still = max(p_line(row.competing_m) if near_map else 0.0, p_not_bare(row.line_intensity_p90))
            verdict, conf = "moved", (1 - p_within) * p_id * (1 - p_still)
        return {"verdict": verdict if conf >= DECIDE else "uncertain", "confidence": round(conf, 2),
                "sigma_cm": round(sigma, 1), "p_side": round(p_within if verdict == "matches" else 1 - p_within, 2),
                "p_identity": round(p_id, 2), "p_paint_at_map": round(p_still, 2)}

    # Road seen, no paint in the band: how much did we look, and how bare is it?
    # Any solid part (SOLID_WHITE, DASH_SOLID_YELLOW, DOUBLE_SOLID_...) means continuous paint should be there;
    # dashed-only and UNKNOWN markings get the cautious dashed scale.
    kind = "CROSSWALK" if row.type == "CROSSWALK" else ("SOLID" if "SOLID" in row.type else "DASHED")
    seen_m = row.ground_coverage * row.length_m
    p_looked = 1 - np.exp(-seen_m / MISSING_LENGTH_SCALE_M[kind])
    p_bare = 1 - p_not_bare(row.line_intensity_p90)
    conf = p_looked * p_bare
    verdict = "paint_missing" if conf >= DECIDE else "uncertain"
    return {"verdict": verdict, "confidence": round(conf, 2), "p_looked": round(p_looked, 2), "p_bare": round(p_bare, 2)}


def score_table(table: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([table, pd.DataFrame([score(r) for _, r in table.iterrows()], index=table.index)], axis=1)
