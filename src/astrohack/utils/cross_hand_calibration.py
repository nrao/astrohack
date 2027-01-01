"""CASA calibration of the four correlations of holography observations with circular feeds."""

import re
import warnings
from collections import Counter
from datetime import datetime, timedelta

import numpy as np
import ppigrf
import toolviper.utils.logger as logger

from astrohack.utils.pipeline_support import MessageBoard, run_casatask

# An error of 2 % in a channel. Leakages from data with strong interference are below this.
MIN_LEAKAGE_SNR = 50

# An antenna with a larger leakage has no signal in one of the hands
MAX_LEAKAGE = 0.5

# Limit of the level of a baseline, relative to the median over the baselines
MAX_BASELINE_LEVEL = 3

# A baseline above this limit in a larger share of the scans is flagged for the whole observation
MAX_OUTLYING_SCANS = 0.1

# Smallest share of the antennas with a bandpass, for a channel in the solution of the leakages
MIN_BANDPASS_ANTENNAS = 0.5

# Right ascension and declination [deg] of the calibrators
_STANDARDS = {
    "3C84": (49.95067, 41.51170),
    "3C138": (80.29119, 16.63946),
    "3C147": (85.65057, 49.85201),
    "3C286": (202.78453, 30.50916),
}
_UNPOLARIZED = ("3C84", "3C147")

# Year: frequency [GHz], fraction [%] and angle [deg] of the linear polarization. From tables 8.2.6 to 8.2.8 of the
# VLA observing guide, https://science.nrao.edu/facilities/vla/docs/manuals/obsguide/modes/pol
_POLARIZATION = {
    "3C138": {
        2010.9: [
            [1.05, 5.6, -14],
            [1.45, 7.5, -11],
            [1.64, 8.4, -10],
            [1.95, 9.0, -10],
            [2.45, 10.4, -9],
            [2.95, 10.7, -10],
            [3.25, 10.0, -10],
            [4.50, 10.0, -11],
            [5.00, 10.4, -11],
        ],
        2019.1: [
            [1.02, 5.5, -13],
            [1.47, 7.8, -9.6],
            [1.87, 9.0, -9.3],
            [2.57, 9.9, -10],
            [3.57, 10.3, -9.5],
            [4.89, 10.5, -10.5],
        ],
        2026.9: [
            [1.03, 6.03, -16.5],
            [1.42, 7.79, -13.4],
            [1.87, 9.13, -12.6],
            [2.56, 8.91, -11.6],
            [3.56, 9.04, -10.1],
            [4.93, 9.74, -13.4],
        ],
    },
    "3C286": {
        2010.9: [
            [1.05, 8.6, 33],
            [1.45, 9.5, 33],
            [1.64, 9.9, 33],
            [1.95, 10.1, 33],
            [2.45, 10.5, 33],
            [2.95, 10.8, 33],
            [3.25, 10.9, 33],
            [3.75, 11.1, 33],
            [4.50, 11.3, 33],
            [5.00, 11.4, 33],
        ],
        2019.1: [
            [1.02, 8.6, 33],
            [1.47, 9.8, 33],
            [1.87, 10.1, 33],
            [2.57, 10.6, 33],
            [3.57, 11.2, 33],
            [4.89, 11.5, 33],
        ],
    },
}

# Largest frequency [GHz] and polynomial in log10 of the frequency [GHz] for the angle [deg], from 1 GHz. From equations
# 10 and 12 of Perley et al. (2026), arXiv:2603.09001. The angle of 3C138 changes with time above 4 GHz
_ANGLE = {
    "3C138": (4, [-22.0, 95.4, -340, 534, -308]),
    "3C286": (50, [26.1, 17.1, -16.1, 5.75]),
}

# Height of the electrons [m] in the maps of the ionosphere
IONOSPHERE_HEIGHT = 450e3


def rotation_measure(tec, source, position, time):
    """Rotation measure of the ionosphere towards a source

    CASA has a table for this (caltype tecim), but the field of EarthMagneticMachine in casacore has a wrong sign in one
    of its terms, and CASA divides the vertical electron content by the sine of the elevation at the antenna, not at the
    ionosphere.

    Args:
        tec (float): vertical electron content [1/m^2] where the line of sight crosses the ionosphere
        source (numpy.ndarray): unit vector to the source, ITRF
        position (numpy.ndarray): position of the antenna [m], ITRF
        time (datetime.datetime): time of the observation

    Returns:
        float: rotation measure [rad/m^2]
    """
    radius = np.linalg.norm(position) + IONOSPHERE_HEIGHT
    along = position @ source
    crossing = position + source * (
        np.sqrt(along**2 + radius**2 - position @ position) - along
    )
    up = crossing / radius
    colatitude, longitude = np.arccos(up[2]), np.arctan2(up[1], up[0])
    south = np.array(
        [np.cos(longitude) * up[2], np.sin(longitude) * up[2], -np.sin(colatitude)]
    )
    east = np.array([-np.sin(longitude), np.cos(longitude), 0])
    field = [
        component.item()
        for component in ppigrf.igrf_gc(
            radius / 1e3, np.degrees(colatitude), np.degrees(longitude), time
        )
    ]
    towards_antenna = -(np.array([up, south, east]) @ source) @ field * 1e-9
    return 2.631e-13 * tec / (up @ source) * towards_antenna


def identify_standard(direction):
    """Name of the calibrator at a J2000 direction (right ascension, declination) [rad], None if there is none"""
    ra, dec = np.degrees(direction)
    for name, (std_ra, std_dec) in _STANDARDS.items():
        delta_ra = (ra - std_ra + 180) % 360 - 180
        if np.hypot(delta_ra * np.cos(np.radians(std_dec)), dec - std_dec) < 5 / 3600:
            return name
    return None


def linear_polarization(name, frequency, year, rotation=0.0):
    """Q/I and U/I of a calibrator at a frequency [Hz], from the measurement closest in time

    The rotation measure [rad/m^2] of the ionosphere turns the angle.
    """
    epochs = _POLARIZATION[name]
    table = np.array(epochs[min(epochs, key=lambda epoch: abs(epoch - year))]).T
    frequency = frequency / 1e9
    fraction, angle = (np.interp(frequency, table[0], row) for row in table[1:])
    limit, coefficients = _ANGLE[name]
    if 1 <= frequency <= limit:
        angle = np.polynomial.Polynomial(coefficients)(np.log10(frequency))
    wavelength = 0.299792458 / frequency
    angle = np.radians(angle) + rotation * wavelength**2
    q_plus_iu = fraction / 100 * np.exp(2j * angle)
    return q_plus_iu.real, q_plus_iu.imag


def center_leakages(leakage, flags):
    """Remove the part of the leakages that an unpolarized source cannot measure

    The cross hands of an unpolarized source measure only d_R(i) + conj(d_L(j)), so CASA sets d_R of the reference
    antenna to zero. This function moves the leakages by the constant that makes the mean over the antennas of
    d_R - conj(d_L) zero. The calibrated cross hands do not change.

    Args:
        leakage (numpy.ndarray): d_R and d_L, (2, channel, antenna)
        flags (numpy.ndarray): True for the leakages without a solution, same shape

    Returns:
        numpy.ndarray: leakages, same shape
    """
    d_r, d_l = np.where(flags, np.nan, leakage)
    with np.errstate(invalid="ignore"):
        shift = np.nanmean((d_r - np.conj(d_l)) / 2, axis=-1, keepdims=True)
    centered = np.stack([d_r - shift, d_l + np.conj(shift)])
    return np.where(flags | np.isnan(centered), leakage, centered)


def _center_leakage_table(caltable):
    import casatools

    table = casatools.table()
    table.open(caltable, nomodify=False)
    for spw in np.unique(table.getcol("SPECTRAL_WINDOW_ID")):
        rows = table.query(f"SPECTRAL_WINDOW_ID=={spw}")
        leakage = rows.getcol("CPARAM")
        flags = rows.getcol("FLAG") | (np.abs(leakage) > MAX_LEAKAGE)
        rows.putcol("CPARAM", center_leakages(leakage, flags))
        rows.putcol("FLAG", flags)
        rows.close()
    table.close()


def edge_channels(n_channel, quack):
    """Selections of the channels outside of quack to n_channel - quack, which get no calibration"""
    outside = {
        spw: [str(c) for c in range(n) if not quack <= c <= n - quack]
        for spw, n in n_channel.items()
    }
    return [f"{spw}:{';'.join(c)}" for spw, c in outside.items() if c]


def median_levels(visibility, flags, antenna_1, antenna_2, n_block=4):
    """Median amplitude of each baseline in each parallel hand and block of channels

    Args:
        visibility (numpy.ndarray): (correlation, channel, row), with RR first and LL last
        flags (numpy.ndarray): same shape
        antenna_1 (numpy.ndarray): (row,)
        antenna_2 (numpy.ndarray): (row,)
        n_block (int): number of blocks of channels

    Returns:
        dict: (antenna_1, antenna_2): levels, (hand, block), NaN without data
    """
    amplitude = np.where(flags[[0, -1]], np.nan, np.abs(visibility[[0, -1]]))
    blocks = np.array_split(np.arange(amplitude.shape[1]), n_block)
    levels = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for pair in np.unique(np.stack([antenna_1, antenna_2]), axis=1).T:
            rows = (antenna_1 == pair[0]) & (antenna_2 == pair[1])
            baseline = amplitude[..., rows]
            levels[tuple(pair.tolist())] = np.array(
                [np.nanmedian(baseline[:, block], axis=(1, 2)) for block in blocks]
            ).T
    return levels


def outlying_baselines(levels):
    """Baselines with a level far above the others, from a fault of the correlator or from interference

    Args:
        levels (dict): result of median_levels

    Returns:
        set: pairs of antennas
    """
    values = np.array(list(levels.values()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        above = values > MAX_BASELINE_LEVEL * np.nanmedian(values, axis=0)
    return {
        pair for pair, bad in zip(levels, above.any(axis=(1, 2)), strict=True) if bad
    }


def baseline_flags(outlying, spw, names):
    """Commands of flagdata for the outlying baselines of a spectral window

    The scans on the raster cannot show the level of a baseline, since it changes with the beam. A baseline that is
    often above the limit is therefore flagged in all scans.

    Args:
        outlying (dict): scan: result of outlying_baselines
        spw (int): spectral window
        names (list): antenna names

    Returns:
        list: commands
    """
    count = Counter(pair for pairs in outlying.values() for pair in pairs)
    always = {p for p, n in count.items() if n > MAX_OUTLYING_SCANS * len(outlying)}
    selections = {"": always}
    selections |= {f" scan='{s}'": p - always for s, p in outlying.items()}
    return [
        f"mode='manual' spw='{spw}'{scan} antenna='"
        + ";".join(f"{names[i]}&{names[j]}" for i, j in sorted(pairs))
        + "'"
        for scan, pairs in selections.items()
        if pairs
    ]


def flag_outlying_baselines(ms_name, scans, spws, msger):
    """Flag the baselines with a level far above the others in the scans on the source"""
    import casatools

    msmd = casatools.msmetadata()
    msmd.open(ms_name)
    names = msmd.antennanames()
    data_descriptions = {spw: int(msmd.datadescids(spw=spw)[0]) for spw in spws}
    msmd.done()
    table = casatools.table()
    table.open(ms_name, lockoptions={"option": "usernoread"})
    commands = []
    for spw, data_description in data_descriptions.items():
        data = table.query(
            f"DATA_DESC_ID=={data_description} && SCAN_NUMBER IN {list(scans)} && ANTENNA1!=ANTENNA2",
            columns="SCAN_NUMBER,ANTENNA1,ANTENNA2,DATA,FLAG",
        )
        scan_numbers = data.getcol("SCAN_NUMBER")
        outlying = {}
        for scan in np.unique(scan_numbers).tolist():
            rows = np.flatnonzero(scan_numbers == scan)
            selection = (int(rows[0]), int(rows[-1] - rows[0] + 1))
            columns = ("DATA", "FLAG", "ANTENNA1", "ANTENNA2")
            levels = median_levels(*(data.getcol(c, *selection) for c in columns))
            outlying[scan] = outlying_baselines(levels)
        data.close()
        commands += baseline_flags(outlying, spw, names)
    table.close()
    if commands:
        run_casatask(
            "flagdata", {"vis": ms_name, "mode": "list", "inpfile": commands}, msger
        )


def _fetch_calibrators(param_dict):
    """Fields, scans and windows for the calibration of the four correlations"""
    import casatools

    msmd = casatools.msmetadata()
    msmd.open(param_dict["ms_name"])
    scans = [int(scan) for scan in param_dict["calibration_scans"].split(",")]
    fields = {scan: int(msmd.fieldsforscan(scan)[0]) for scan in scans}
    names = {}
    for field in np.unique(list(fields.values())):
        center = msmd.phasecenter(int(field))
        names[int(field)] = identify_standard(
            (center["m0"]["value"], center["m1"]["value"])
        )
    spws = [int(spw) for spw in msmd.spwsforintent("*MAP*")]
    angle_scans = [int(scan) for scan in msmd.scansforintent("*POL_ANGLE*")]
    calibrators = {
        "field_names": names,
        "frequencies": {spw: float(np.mean(msmd.chanfreqs(spw))) for spw in spws},
        "edge_channels": edge_channels(
            {spw: msmd.nchan(spw) for spw in spws}, param_dict["quack_nchan"]
        ),
        "band": re.match(r"EVLA_(\w+)#", msmd.namesforspws(spws[0])[0])[1],
        "year": 1858.88 + msmd.timesforscan(scans[0])[0] / 86400 / 365.25,
        "unpolarized_scans": [s for s in scans if names[fields[s]] in _UNPOLARIZED],
        "angle_scans": [
            s for s in angle_scans if names.get(fields.get(s)) in _POLARIZATION
        ],
    }
    msmd.done()
    if max(calibrators["frequencies"].values()) > 5e9:
        raise RuntimeError("3C84 and 3C147 are polarized above 5 GHz")
    for key, source in (
        ("unpolarized", "3C84 or 3C147"),
        ("angle", "3C138 or 3C286"),
    ):
        if not calibrators[f"{key}_scans"]:
            raise RuntimeError(
                f"The calibration of the cross hands needs scans of {source}"
            )
    return calibrators


def _angle_scan_rotation_measure(param_dict, msger, scans):
    """Mean rotation measure of the ionosphere in the scans of the angle calibrator, from the maps of its electrons"""
    try:
        from casatasks.private import tec_maps

        tec_image = tec_maps.create(param_dict["ms_name"])[0]
    except Exception as error:
        logger.warning(f"No maps of the ionosphere: {error}")
        return 0.0
    import casatools

    name = param_dict["tecim_cal_name"]
    run_casatask(
        "gencal",
        {
            "vis": param_dict["ms_name"],
            "caltable": name,
            "caltype": "tecim",
            "infile": tec_image,
        },
        msger,
        intended_output=name,
        overwrite=param_dict["overwrite"],
    )
    table, msmd = casatools.table(), casatools.msmetadata()
    measures, quanta = casatools.measures(), casatools.quanta()
    msmd.open(param_dict["ms_name"])
    table.open(name)
    antenna = msmd.antennaposition(0)
    measures.doframe(antenna)
    itrf = measures.measure(antenna, "ITRF")
    position = _unit_vector(itrf) * itrf["m2"]["value"]
    rotations = []
    for scan in scans:
        time = float(np.mean(msmd.timesforscan(scan)))
        measures.doframe(measures.epoch("UTC", quanta.quantity(time, "s")))
        center = msmd.phasecenter(int(msmd.fieldsforscan(scan)[0]))
        elevation = measures.measure(center, "AZEL")["m1"]["value"]
        rows = table.query(f"SCAN_NUMBER=={scan}")
        tec = np.median(rows.getcol("FPARAM")[~rows.getcol("FLAG")])
        rows.close()
        rotations.append(
            rotation_measure(
                tec * np.sin(elevation),
                _unit_vector(measures.measure(center, "ITRF")),
                position,
                datetime(1858, 11, 17) + timedelta(seconds=time),
            )
        )
    table.close()
    msmd.done()
    logger.info(
        "Rotation measure of the ionosphere in the scans of the angle calibrator [rad/m^2]: "
        + ", ".join(
            f"{scan}: {r:.2f}" for scan, r in zip(scans, rotations, strict=True)
        )
    )
    return float(np.mean(rotations))


def _unit_vector(measure):
    longitude, latitude = (measure[key]["value"] for key in ("m0", "m1"))
    return np.array(
        [
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ]
    )


def prepare_cross_hand_calibration(param_dict: dict, msger: MessageBoard):
    """Flag the data, make the tables for the prior calibration and set the models of the calibrators

    Returns:
        list, dict: calibration tables, fields and scans of the calibrators
    """
    ms_name = param_dict["ms_name"]
    calibrators = _fetch_calibrators(param_dict)
    spws = ",".join(map(str, calibrators["frequencies"]))
    calibration_scans = param_dict["calibration_scans"]
    mapping_scans = param_dict["holography_scans"]

    # The calibration is applied to the channels between the edges only, the others would keep their raw values
    commands = [
        "mode='shadow'",
        "mode='clip' clipzeros=True",
        *(f"mode='manual' spw='{spw}'" for spw in calibrators["edge_channels"]),
        f"mode='quack' quackinterval=4.0 scan='{calibration_scans}'",
    ]
    run_casatask(
        "flagdata", {"vis": ms_name, "mode": "list", "inpfile": commands}, msger
    )
    flag_outlying_baselines(
        ms_name,
        [int(scan) for scan in calibration_scans.split(",")],
        list(calibrators["frequencies"]),
        msger,
    )
    # flagdata is more than ten times slower if tfcrop is in the same call as other modes. The automatic flags of the
    # mapping scans use only the frequency axis, since the beam changes with time
    commands = [
        f"mode='tfcrop' spw='{spws}' scan='{calibration_scans}' extendflags=False",
        f"mode='tfcrop' spw='{spws}' scan='{mapping_scans}' flagdimension='freq' extendflags=False",
    ]
    run_casatask(
        "flagdata", {"vis": ms_name, "mode": "list", "inpfile": commands}, msger
    )

    # 3C84 is variable and keeps the default model of 1 Jy, only its relative gains are used
    for field, name in calibrators["field_names"].items():
        if name not in (None, "3C84"):
            run_casatask(
                "setjy",
                {
                    "vis": ms_name,
                    "field": str(field),
                    "spw": spws,
                    "standard": "Perley-Butler 2017",
                    "model": f"{name}_{calibrators['band']}.im",
                    "usescratch": False,
                },
                msger,
            )

    gaintable = []
    for caltype in ("antpos", "gceff"):
        name = param_dict[f"{caltype}_cal_name"]
        run_casatask(
            "gencal",
            {"vis": ms_name, "caltable": name, "caltype": caltype},
            msger,
            intended_output=name,
            overwrite=param_dict["overwrite"],
        )
        gaintable.append(name)

    calibrators["rotation_measure"] = _angle_scan_rotation_measure(
        param_dict, msger, calibrators["angle_scans"]
    )
    return gaintable, calibrators


def solved_channels(flags, times, first=0):
    """Selection of the channels in which enough antennas have a bandpass at all times

    Args:
        flags (numpy.ndarray): True for the solutions without a bandpass, (channel, solution)
        times (numpy.ndarray): time of each solution
        first (int): number of the first channel

    Returns:
        str: selection of channels in the format of CASA, empty if there are none
    """
    used = ~flags.all(axis=0)
    if not used.any():
        return ""
    flags, times = flags[:, used], times[used]
    share = [(~flags[:, times == t]).mean(axis=1) for t in np.unique(times)]
    channels = np.flatnonzero(np.min(share, axis=0) >= MIN_BANDPASS_ANTENNAS) + first
    ranges = np.split(channels, np.flatnonzero(np.diff(channels) > 1) + 1)
    return ";".join(f"{r[0]}~{r[-1]}" for r in ranges if r.size)


def _select_solved_channels(bandpass_cal, spw_selection):
    """Remove the channels without a bandpass from a selection such as 2:4~60,3:4~60

    polcal starts each channel from the solution of the previous channel. If a channel has data of a few antennas only,
    it does not converge, and all the following channels of the window keep its values.
    """
    import casatools

    table = casatools.table()
    table.open(bandpass_cal)
    selection = []
    for part in spw_selection.split(","):
        spw, channels = part.split(":")
        rows = table.query(f"SPECTRAL_WINDOW_ID=={spw}")
        solved = ""
        if rows.nrows():
            flags, times = rows.getcol("FLAG").any(axis=0), rows.getcol("TIME")
            solved = solved_channels(flags, times, int(channels.split("~")[0]))
        rows.close()
        selection.append(f"{spw}:{solved or channels}")
    table.close()
    return ",".join(selection)


def solve_cross_hands(
    param_dict: dict, msger: MessageBoard, calibrators, gaintable, spwmap, interp
):
    """Solve for the leakages and for the phase between the hands, for each channel

    Returns:
        list: names of the two calibration tables
    """
    ms_name = param_dict["ms_name"]
    leakage_cal = param_dict["leakage_cal_name"]
    if run_casatask(
        "polcal",
        {
            "vis": ms_name,
            "caltable": leakage_cal,
            "scan": ",".join(map(str, calibrators["unpolarized_scans"])),
            "spw": _select_solved_channels(
                param_dict["bandpass_cal_name"], param_dict["quacked_spw_selection"]
            ),
            "refant": param_dict["refant"],
            "poltype": "Df",
            "solint": "inf",
            "combine": "scan,field",
            "minsnr": MIN_LEAKAGE_SNR,
            "gaintable": gaintable,
            "spwmap": spwmap,
            "interp": interp,
        },
        msger,
        intended_output=leakage_cal,
        overwrite=param_dict["overwrite"],
    ):
        _center_leakage_table(leakage_cal)

    # A point source model has the right phases only on the baselines that do not resolve the source
    angle_scans = ",".join(map(str, calibrators["angle_scans"]))
    for field, name in calibrators["field_names"].items():
        if name in _POLARIZATION:
            for spw, frequency in calibrators["frequencies"].items():
                q, u = linear_polarization(
                    name,
                    frequency,
                    calibrators["year"],
                    calibrators["rotation_measure"],
                )
                run_casatask(
                    "setjy",
                    {
                        "vis": ms_name,
                        "field": str(field),
                        "spw": str(spw),
                        "standard": "manual",
                        "fluxdensity": [1.0, q, u, 0.0],
                        "usescratch": False,
                    },
                    msger,
                    verbose=False,
                )

    phase_cal = param_dict["cross_phase_cal_name"]
    run_casatask(
        "polcal",
        {
            "vis": ms_name,
            "caltable": phase_cal,
            "scan": angle_scans,
            "spw": param_dict["quacked_spw_selection"],
            "uvrange": "<100klambda",
            "refant": param_dict["refant"],
            "poltype": "Xf",
            "solint": "inf",
            "combine": "scan",
            "gaintable": [*gaintable, leakage_cal],
            "spwmap": [*spwmap, param_dict["full_spwmap"]],
            "interp": [*interp, ""],
        },
        msger,
        intended_output=phase_cal,
        overwrite=param_dict["overwrite"],
    )
    return [leakage_cal, phase_cal]
