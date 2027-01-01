import argparse
import inspect
import pathlib
import re
import shutil
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from astrohack.utils.algorithms import encoders_follow_offsets
from astrohack.utils.text import (
    add_preformatted_text_file_to_html,
    format_duration,
    lnbr,
    spc,
)


def yesno(prompt):
    user_ans = input(f"{prompt} <(Y)es/(N)o>: ").lower()
    if user_ans == "y" or user_ans == "yes":
        return True
    elif user_ans == "n" or user_ans == "no":
        return False
    else:
        print("Use <yes> or <no>")
        return yesno(prompt)


def file_is_asdm(filename):
    file_path = Path(f"{filename}/ASDM.xml")
    return file_path.exists()


class MessageBoard:
    def __init__(self, width=None, block_char="#", spacing=1, blocking=3):
        if width is None:
            term_size = shutil.get_terminal_size((80, 20))
            self.width = term_size.columns
        else:
            self.width = width
        self.block_char = block_char
        self.spacing = (spacing,)
        self.blocking = blocking

        self.capo = blocking * block_char + spacing * spc
        self.coda = self.capo[::-1] + lnbr
        self.usable_width = self.width - 2 * spacing - 2 * blocking
        self.block_line = self.width * self.block_char + lnbr
        self.block_len = len(self.capo)

    def _end_line(self, line):
        line_len = len(line) + 1 - self.block_len
        spc_to_add = (self.usable_width - line_len - self.blocking) * spc
        out_line = self.capo + line + spc_to_add + self.coda
        return out_line

    def heading(self, user_msg):
        outstr = ""
        outstr += self.block_line
        head_wrds = user_msg.split()

        line = ""
        for wrd in head_wrds:
            wrd_len = len(wrd)
            if wrd_len > self.usable_width:
                raise ValueError(f"Word {wrd} is larger than the usable self.width")
            line_len = len(line) + wrd_len + 1
            if line_len > self.usable_width:
                outstr += self._end_line(line)
                line = wrd
            else:
                line += spc + wrd
        outstr += self._end_line(line)
        outstr += self.block_line
        print(outstr)
        return outstr

    def one_liner(self, msg):
        outstr = self.capo + msg + lnbr
        print(outstr)
        return outstr

    def done(self):
        return self.one_liner("Done!")

    def welcome_message(self, pipeline_type):
        self.heading(f"Welcome to the AstroHACK {pipeline_type} reduction pipeline")

    def goodbye_message(self, pipeline_type: str, param_dict: dict, duration: float):
        msg = (
            f"{pipeline_type.capitalize()} processing finished in {format_duration(duration)}"
            f", individual plots and text results saved at: {param_dict['exports_name']}."
            f" Checkout the HTML report at: {param_dict['report_name']}."
        )
        self.heading(msg)


def run_casatask(
    task_name: str,
    kwargs_dict: dict,
    msger: MessageBoard = None,
    intended_output: str | None = None,
    overwrite: bool = False,
    verbose: bool = True,
) -> bool:
    """
    Run a casatask and returns True if it has been run, False if it was skipped
    :param task_name: Casatask name
    :param kwargs_dict: Dict containing arguments for casatask
    :param msger: MessageBoard object
    :param intended_output: Possible intended output
    :param overwrite: Overwrite flag (only used when there is an intended output)
    :param verbose: Verbose flag (print messages regarding execution and execution time)
    :return: True when casatask was run, False otherwise
    """
    if intended_output is not None:
        intended_path = pathlib.Path(intended_output)
        if intended_path.exists():
            if overwrite:
                if verbose:
                    msger.one_liner(
                        f"{intended_output} already exists, overwriting it..."
                    )
                if intended_path.is_dir():
                    shutil.rmtree(intended_output)
                    shutil.rmtree(f"{intended_output}.flagversions", ignore_errors=True)
                else:
                    intended_path.unlink(missing_ok=True)
            else:
                if verbose:
                    msger.one_liner(
                        f"{intended_output} already exists, skipping its creation."
                    )
                return False

    if task_name == "plotms":
        import casaplotms

        casatask_func = casaplotms.plotms
    else:
        import casatasks

        casatask_func = getattr(casatasks, task_name)

    if verbose:
        msger.one_liner(f"Running {task_name}...")
    task_start_time = time.time()
    casatask_func(**kwargs_dict)
    task_end_time = time.time()
    if verbose:
        msger.one_liner(
            f"{task_name} finished in {format_duration(task_end_time - task_start_time)}."
        )
    return True


def parse_list_or_none(
    param_dict: dict,
    param_key: str,
    list_type: type = int,
    max_size: int = None,
) -> list:
    parameter_value = param_dict[param_key]
    if parameter_value is None:
        return None
    else:
        wrd_list = parameter_value.split(",")
        if list_type is not str:
            wrd_list = [list_type(wrd) for wrd in wrd_list]
        if max_size is not None:
            if len(wrd_list) > max_size:
                raise ValueError(f"List {param_key} must be at most of size {max_size}")
        return wrd_list


def parse_list_or_all(
    parameter_dict: dict,
    param_key: str,
    list_type: type = str,
    max_size: int = None,
) -> list:
    parameter_value = parameter_dict[param_key]
    if parameter_value == "all":
        return "all"
    else:
        wrd_list = parameter_value.split(",")
        if list_type is not str:
            wrd_list = [list_type(wrd) for wrd in wrd_list]
        if max_size is not None:
            if len(wrd_list) > max_size:
                raise ValueError(f"List {param_key} must be at most of size {max_size}")
        return wrd_list


def make_dict_str_simple(the_dict, ident=4):
    key_len = 0
    for key in the_dict.keys():
        if not isinstance(key, str):
            key = str(key)
        if len(key) > key_len:
            key_len = len(key)

    outstr = ""
    for key, value in the_dict.items():
        if not isinstance(key, str):
            key = str(key)
        outstr += f"{ident * ' '}{key:{key_len}s} => {value}{lnbr}"
    return outstr


def initialization_check(param_dict: dict, title: str):
    print()
    print(f"{title}:")
    print(make_dict_str_simple(param_dict))
    print()
    proceed_check(param_dict)
    print()


def proceed_check(param_dict: dict, prompt: str = "Proceed?"):
    if not param_dict["assume_yes"]:
        if not yesno(prompt):
            exit(0)


def list_input_tooltip(example):
    return f"for a list use comma separated values with no spaces, e.g.: '{example}'"


def created_filtered_kwargs_dict(param_dict: dict, function):
    valid_kwarg_keys = inspect.signature(function).parameters
    filtered_dict = {
        key: value for key, value in param_dict.items() if key in valid_kwarg_keys
    }
    return filtered_dict


def run_astrohack_function(
    param_dict: dict, function, msger: MessageBoard, verbose: bool = True
):
    function_name = function.__name__
    try:
        if verbose:
            msger.one_liner(f"Running {function_name}...")
        function_start_time = time.time()
        function(**created_filtered_kwargs_dict(param_dict, function))
        function_end_time = time.time()
        if verbose:
            msger.one_liner(
                f"{function_name} finished in {format_duration(function_end_time - function_start_time)}."
            )
        return True, None
    except Exception as the_exception:
        return False, the_exception


def base_name_determination(param_dict: dict):
    if param_dict["root_name"] is None:
        if "," in param_dict["filename"]:
            raise ValueError("More than one ASDM needs a root name for the products")
        base_name = param_dict["filename"]
    else:
        base_name = param_dict["root_name"]
    base_name_wrds = base_name.split(".")
    if base_name_wrds[-1] == "ms":
        base_name = ".".join(base_name_wrds[:-1])
    return base_name


def asdm_test_and_import(
    param_dict: dict, base_name: str, msger: MessageBoard, for_holography: bool = False
):
    from astrohack.utils.alma_calibration import import_alma_executions, is_alma_asdm

    asdm_names = param_dict["filename"].split(",")
    param_dict["is_asdm"] = all(file_is_asdm(name) for name in asdm_names)
    is_alma = for_holography and all(is_alma_asdm(name) for name in asdm_names)
    if len(asdm_names) > 1 and not is_alma:
        raise ValueError("Only ASDMs of ALMA holographies can be reduced together")

    if param_dict["is_asdm"]:
        param_dict["ms_name"] = f"{base_name}.ms"
        if pathlib.Path(param_dict["ms_name"]).is_dir():
            execute_import = param_dict["reimport_asdm"]
        else:
            execute_import = True
        if execute_import:
            msger.one_liner("Input is an ASDM, importing it...")
            if is_alma:
                import_alma_executions(
                    asdm_names,
                    param_dict["ms_name"],
                    param_dict["quack_nchan"],
                    param_dict["ncores"],
                    msger,
                )
                return param_dict
            base_param_dict = {
                "asdm": param_dict["filename"],
                "vis": param_dict["ms_name"],
                "overwrite": param_dict["overwrite"],
            }
            if for_holography:
                base_param_dict.update(
                    {
                        "ocorr_mode": "co",
                        "asis": "Receiver CalAtmosphere",
                        "savecmds": True,
                        "outfile": f"{param_dict['ms_name']}.online-flags.txt",
                        "with_pointing_correction": True,
                    }
                )

            run_casatask(
                "importasdm",
                base_param_dict,
                msger,
            )
            if for_holography:
                apply_online_flags(
                    param_dict["ms_name"], base_param_dict["outfile"], msger
                )
        else:
            msger.one_liner("ASDM already imported, skipping import.")
    else:
        param_dict["ms_name"] = param_dict["filename"]

    return param_dict


def keep_on_the_fly_data(
    commands: list, scanning: set, mapping_scans: dict, other_scans: list
) -> list:
    """
    Leave out the flags ANTENNA_NOT_ON_SOURCE in the mapping scans of an on-the-fly raster, in which they cover all the
    data of most scanning antennas. In a raster with stops they mark the motion from one point to the next.
    :param commands: Online flags of importasdm
    :param scanning: Names of the antennas that scan the beam
    :param mapping_scans: Scan number: first and last time [MJD, s]
    :param other_scans: Scan numbers outside of the raster
    :return: Flag commands
    """
    start, end = np.array(list(mapping_scans.values())).T
    time_off_source = dict.fromkeys(scanning, 0.0)
    off_source = []
    for i_command, command in enumerate(commands):
        antenna = re.search(r"antenna='(\w+)", command)[1]
        if "ANTENNA_NOT_ON_SOURCE" in command and antenna in scanning:
            first, last = (
                _online_flag_time(time_str)
                for time_str in re.search(r"timerange='([^']+)'", command)[1].split("~")
            )
            overlap = np.minimum(last, end) - np.maximum(first, start)
            time_off_source[antenna] += np.sum(np.maximum(overlap, 0))
            off_source.append(i_command)

    if (
        not off_source
        or np.median(list(time_off_source.values())) < np.sum(end - start) / 2
    ):
        return commands
    selection = f" scan='{','.join(map(str, other_scans))}'"
    return [
        command + selection if i_command in off_source else command
        for i_command, command in enumerate(commands)
        if other_scans or i_command not in off_source
    ]


def _online_flag_time(time_str):
    day, time_of_day = time_str.rsplit("/", 1)
    time = np.datetime64(f"{day.replace('/', '-')}T{time_of_day}")
    return (time - np.datetime64("1858-11-17")) / np.timedelta64(1, "s")


def apply_online_flags(ms_name: str, flag_file: str, msger: MessageBoard):
    import casatools

    msmd = casatools.msmetadata()
    msmd.open(ms_name)
    names = msmd.antennanames()
    mapping_scans = {
        int(scan): (np.min(times), np.max(times))
        for scan in msmd.scansforintent("*MAP*ON_SOURCE")
        for times in [msmd.timesforscan(int(scan))]
    }
    other_scans = [int(s) for s in msmd.scannumbers() if s not in mapping_scans]
    msmd.done()

    commands = pathlib.Path(flag_file).read_text().splitlines()
    if mapping_scans:
        times = np.array(list(mapping_scans.values()))
        is_moving = find_scanning_antennas(
            ms_name, len(names), (float(np.min(times)), float(np.max(times)))
        )
        scanning = {
            name for name, moving in zip(names, is_moving, strict=True) if moving
        }
        commands = keep_on_the_fly_data(commands, scanning, mapping_scans, other_scans)
    run_casatask(
        "flagdata",
        {"vis": ms_name, "mode": "list", "inpfile": commands, "flagbackup": False},
        msger,
    )


def get_time_string_from_dict(time_dict, qa):
    time_str = qa.time(
        qa.quantity(
            time_dict["m0"]["value"],
            "d",
        ),
        form="ymd",
    )[0]
    time_str_wrds = time_str.split("/")
    out_str = "-".join(time_str_wrds[:3]) + spc + time_str_wrds[-1]
    return out_str


def get_lst_string_from_time_str(time_str):
    import astropy.units as u
    from astropy.coordinates import EarthLocation
    from astropy.time import Time

    vla_location = EarthLocation(
        lat=34.0785 * u.deg, lon=-107.6184 * u.deg, height=2124 * u.m
    )
    observing_time = Time(time_str, scale="utc", location=vla_location)
    lst = observing_time.sidereal_time("apparent").to_string(
        unit=u.hour, pad=True, sep=":"
    )
    return lst


def add_basic_info_and_parameters_to_report(param_dict: dict):
    try:
        import casatools

        casatools_available = True
    except ModuleNotFoundError:
        casatools_available = False

    html_str = add_preformatted_text_file_to_html(
        make_dict_str_simple(param_dict), "Pipeline parameters:"
    )

    if casatools_available and Path(param_dict["ms_name"]).is_dir():
        msmd = casatools.msmetadata()
        msmd.open(param_dict["ms_name"])
        timerange = msmd.timerangeforobs(0)
        start_time = timerange["begin"]
        end_time = timerange["end"]
        msmd.done()
        qa = casatools.quanta()

        start_time = get_time_string_from_dict(start_time, qa)
        end_time = get_time_string_from_dict(end_time, qa)
        times_dict = {
            "Observation start (UTC)": start_time,
            "Starting LST": get_lst_string_from_time_str(start_time),
            "Observation end (UTC)": end_time,
            "End LST": get_lst_string_from_time_str(end_time),
        }

        html_str += add_preformatted_text_file_to_html(
            make_dict_str_simple(times_dict), "Basic Time information:"
        )

    return html_str


def create_parser_with_base_options(pipeline_type: str, stage_choices: list):
    parser = argparse.ArgumentParser(
        description=f"{pipeline_type.capitalize()} reduction pipeline"
    )

    parser.add_argument(
        "filename",
        type=str,
        help="Path to the input dataset to process, or a comma separated list of the ASDMs of an ALMA holography.",
    )

    parser.add_argument(
        "refant",
        type=str,
        default=None,
        nargs="?",
        help=(
            "Reference antenna for calibration, the default is to choose tracking antennas near the centre of the array "
            "with few flags."
        ),
    )

    parser.add_argument(
        "-r",
        "--root-name",
        type=str,
        default=None,
        help="Root name for the products of the pipeline, default is ms_name without extension",
    )

    parser.add_argument(
        "-s",
        "--spw",
        type=str,
        default="all",
        help=f"Select SPWs for processing, {list_input_tooltip('0,1,2')}, default is %(default)s",
    )

    parser.add_argument(
        "-a",
        "--antenna",
        type=str,
        default="all",
        help=f"Select antennas for processing, {list_input_tooltip('ea01,ea02')}, default is %(default)s",
    )

    parser.add_argument(
        "-n",
        "--ncores",
        type=int,
        default=4,
        help="Number of cores to use, default is %(default)d",
    )

    parser.add_argument(
        "-m",
        "--memory-per-core",
        type=str,
        default="10GB",
        help="Memory per core to use, if no unit is given GB is assumed, default is %(default)s",
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level to use, default is %(default)s",
    )

    parser.add_argument(
        "-o",
        "--overwrite",
        action="store_true",
        help="Overwrite existing files if found",
    )

    parser.add_argument(
        "-y", "--assume-yes", action="store_true", help="Assume yes on proceed."
    )

    parser.add_argument(
        "--reimport-asdm",
        action="store_true",
        default=False,
        help="Forcefully re-import the asdm file is the ms already exists (default: %(default)s)",
    )

    # Example of parameter with choice
    parser.add_argument(
        "--starting-stage",
        type=str,
        default=stage_choices[0],
        choices=stage_choices,
        help="Starting stage in which to start processing (default: %(default)s).",
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Dots Per Inch for plotting, default is %(default)d",
    )

    return parser


def basic_holography_parser(pipeline_type: str, stage_choices: list):
    parser = create_parser_with_base_options(pipeline_type, stage_choices)

    parser.add_argument(
        "-d",
        "--data-column",
        type=str,
        default="CORRECTED_DATA",
        help="Data column to be extracted from MS, default is %(default)s",
    )

    parser.add_argument(
        "--plot-pointing",
        action="store_true",
        help="Plot antenna pointing, default is %(default)s",
    )

    parser.add_argument(
        "--exclude-bad-antennas",
        default=None,
        type=str,
        help=f"Exclude antennas with bad data, {list_input_tooltip('ea18,ea01')}, default is %(default)s.",
    )

    parser.add_argument(
        "-q",
        "--quack-nchan",
        default=4,
        type=int,
        help="Number of channels to quack at the edge of the spectral window (default is %(default)s)",
    )

    parser.add_argument(
        "-f",
        f"--{pipeline_type}-field",
        default=None,
        type=str,
        help=f"Field Id or name containing {pipeline_type} data (default is to determine it from data)",
    )

    parser.add_argument(
        "--baseline-average-nearest",
        default=1,
        type=lambda value: value if value == "all" else int(value),
        help="Number of baselines to average for each mapping antenna, or all (default is %(default)s)",
    )

    parser.add_argument(
        "--pointing-interpolation-method",
        default="linear",
        type=str,
        choices=["linear", "gaussian"],
        help="Interpolation method to use for matching pointing and visibilities, default is %(default)s",
    )

    return parser


def group_spws_by_base_band(spw_names: dict) -> list:
    """
    Group spectral windows by the base band in their names, e.g. A0C0 in EVLA_S#A0C0#2
    :param spw_names: Name of each spectral window, by its id
    :return: List of the spectral window ids of each base band
    """
    base_bands = {}
    for i_spw, name in spw_names.items():
        fields = name.split("#")
        base_bands.setdefault(fields[1] if len(fields) > 1 else "", []).append(
            int(i_spw)
        )
    return list(base_bands.values())


def median_delays(
    delays: np.ndarray,
    flags: np.ndarray,
    spws: np.ndarray,
    antennas: np.ndarray,
    base_bands: list,
) -> np.ndarray:
    """
    Median of the delays of each antenna over the time and the spectral windows of a base band. The solutions of a
    single spectral window scatter by about 0.2 ns in time, much more than the delay of an antenna changes
    :param delays: Delays of the two polarizations, (2, solution)
    :param flags: True for the delays without a solution, same shape
    :param spws: Spectral window id of each solution
    :param antennas: Antenna id of each solution
    :param base_bands: Spectral window ids of each base band
    :return: Delays, NaN for an antenna without a solution, same shape
    """
    base_band_of_spw = {
        spw: i for i, base_band in enumerate(base_bands) for spw in base_band
    }
    groups = [np.array([base_band_of_spw[spw] for spw in spws]), antennas]
    valid = pd.DataFrame(np.where(flags, np.nan, delays).T)
    return valid.groupby(groups).transform("median").to_numpy().T


def use_median_delays(caltable: str, base_bands: list) -> None:
    """Replace the delays of a calibration table by the result of median_delays"""
    import casatools

    table = casatools.table()
    table.open(caltable, nomodify=False)
    delays = median_delays(
        table.getcol("FPARAM")[:, 0],
        table.getcol("FLAG")[:, 0],
        table.getcol("SPECTRAL_WINDOW_ID"),
        table.getcol("ANTENNA1"),
        base_bands,
    )[:, np.newaxis]
    table.putcol("FPARAM", np.nan_to_num(delays))
    table.putcol("FLAG", np.isnan(delays))
    table.close()


def rank_reference_antennas(
    names: list, positions: np.ndarray, good_data: np.ndarray, is_moving: np.ndarray
) -> list:
    """
    Rank the antennas that track the source by their share of unflagged data and their distance to the centre of the
    array. Both parts of the score go from 0 to 1.
    :param names: Antenna names
    :param positions: Antenna positions [antenna, 3]
    :param good_data: Share of unflagged data [antenna, selection], e.g. for each spectral window and correlation
    :param is_moving: True for the antennas that scan the beam
    :return: Names of the tracking antennas with data in all selections, the best one first
    """
    distance = np.linalg.norm(positions - np.median(positions, axis=0), axis=1)
    score = np.mean(good_data, axis=1) + 1 - distance / np.max(distance)
    usable = ~np.asarray(is_moving) & np.all(good_data > 0, axis=1)
    return [names[i_ant] for i_ant in np.argsort(-score) if usable[i_ant]]


def find_scanning_antennas(ms_name: str, n_ant: int, mapping_times) -> np.ndarray:
    """
    Find the antennas that scan the beam, which have pointing offsets in most samples. The antennas that track the
    source can have a few, at the edges of the scans or in scans with an offset of the whole array. Without online pointing
    data the table can have the offsets for all antennas, and the encoders show which of them move.
    :param ms_name: Name of the measurement set
    :param n_ant: Number of antennas
    :param mapping_times: First and last time of the mapping scans
    :return: True for the antennas that scan the beam
    """
    import casatools

    table = casatools.table()
    table.open(f"{ms_name}/POINTING")
    mapping = (
        f"select ANTENNA_ID from '{ms_name}/POINTING' "
        f"where TIME between {mapping_times[0]!r} and {mapping_times[1]!r}"
    )
    n_samples = []
    for condition in ("", " and any(abs(POINTING_OFFSET) > 1e-12)"):
        samples = table.taql(mapping + condition)
        n_samples.append(np.bincount(samples.getcol("ANTENNA_ID"), minlength=n_ant))
        samples.close()
    is_moving = n_samples[1] > n_samples[0] / 2

    no_source = table.taql(mapping + " and any(TARGET != 0) limit 1").nrows() == 0
    if no_source and table.taql(mapping + " and any(ENCODER != 0) limit 1").nrows():
        for i_ant in np.flatnonzero(is_moving):
            samples = table.taql(
                mapping.replace("ANTENNA_ID", "TIME, ENCODER, POINTING_OFFSET", 1)
                + f" and ANTENNA_ID == {i_ant}"
            )
            is_moving[i_ant] = encoders_follow_offsets(
                samples.getcol("TIME"),
                samples.getcol("ENCODER").T,
                samples.getcol("POINTING_OFFSET")[:, 0].T,
            )
            samples.close()
    table.close()
    return is_moving


def choose_reference_antennas(ms_name: str, scans, spws, mapping_times) -> str:
    """
    Choose the reference antennas for the calibration of a holography
    :param ms_name: Name of the measurement set
    :param scans: Calibration scans, for the flags
    :param spws: Spectral windows of the holography
    :param mapping_times: First and last time of the mapping scans
    :return: Comma separated antenna names, the best one first
    """
    import casatasks
    import casatools

    table = casatools.table()
    table.open(f"{ms_name}/ANTENNA")
    names = list(table.getcol("NAME"))
    positions = table.getcol("POSITION").T
    table.close()

    is_moving = find_scanning_antennas(ms_name, len(names), mapping_times)

    selections = [(i_spw, corr) for i_spw in spws for corr in ("RR", "LL")]
    summaries = casatasks.flagdata(
        vis=ms_name,
        mode="list",
        inpfile=[
            f"mode='summary' spw='{i_spw}' correlation='{corr}' scan='{','.join(map(str, scans))}'"
            for i_spw, corr in selections
        ],
        flagbackup=False,
    )
    good_data = np.zeros((len(names), len(selections)))
    for i_sel in range(len(selections)):
        counts = summaries[f"report{i_sel}"]["antenna"]
        for i_ant, name in enumerate(names):
            if name in counts and counts[name]["total"] > 0:
                good_data[i_ant, i_sel] = (
                    1 - counts[name]["flagged"] / counts[name]["total"]
                )

    ranked = rank_reference_antennas(names, positions, good_data, is_moving)
    if len(ranked) == 0:
        raise RuntimeError(
            "No antenna tracks the source and has data in all spectral windows and polarizations, please choose the "
            "reference antenna"
        )
    return ",".join(ranked)


def fetch_ms_metadata_for_holography(param_dict, pipeline_type):
    import casatools

    # Fetch metadata from ms
    msmd = casatools.msmetadata()
    msmd.open(param_dict["ms_name"])
    param_dict["telescope"] = msmd.observatorynames()[0]
    is_alma = "ALMA" in param_dict["telescope"]
    cal_scans = msmd.scansforintent("*PHASE*")
    if param_dict.get("calibrate_cross_hands"):
        cal_scans = sorted({*cal_scans, *msmd.scansforintent("*POL_*")})
    mapping_scans = msmd.scansforintent("*MAP*" if is_alma else "*MAP*ON_SOURCE")
    mapping_spw_list = msmd.spwsforintent("*MAP*")
    n_spw = msmd.nspw()
    mapping_times = msmd.timesforscans(mapping_scans)
    mapping_fields = np.unique(msmd.fieldsforscans(mapping_scans))
    mapping_spw_nchan = [msmd.nchan(i_spw) for i_spw in mapping_spw_list]
    mapping_spw_names = [msmd.namesforspws(i_spw) for i_spw in mapping_spw_list]
    all_fields = msmd.fieldnames()
    msmd.done()

    base_bands = group_spws_by_base_band(
        {
            i_spw: name[0]
            for i_spw, name in zip(mapping_spw_list, mapping_spw_names, strict=True)
        }
    )

    field_key = f"{pipeline_type}_field"
    if param_dict[field_key] is None:
        if mapping_fields.size > 1:
            raise RuntimeError(
                f"More than 1 {pipeline_type} field, try splitting the ms"
            )
        param_dict[field_key] = mapping_fields[0]
    else:
        try:
            field_id = int(param_dict[field_key])
            if field_id > all_fields.size - 1 or field_id < 0:
                raise RuntimeError(
                    f"Specified {pipeline_type} field ID is out of range"
                )
        except ValueError:
            if param_dict[field_key] not in all_fields:
                raise RuntimeError(f"{param_dict[field_key]} not present in the ms")

    fchan = param_dict["quack_nchan"]
    quacked_spws = {
        i_spw: f"{i_spw}:{fchan}~{nchan - fchan}" if nchan > 1 else str(i_spw)
        for i_spw, nchan in zip(mapping_spw_list, mapping_spw_nchan, strict=True)
    }
    param_dict["quacked_spw_selection"] = ",".join(quacked_spws.values())

    if pipeline_type == "holography":
        param_dict["base_bands"] = base_bands
        param_dict["full_spwmap"] = list(range(n_spw))

    # All antennas of ALMA observe the source between the rows of a map, their choice is a part of the calibration
    if param_dict["refant"] is None and not is_alma:
        param_dict["refant"] = choose_reference_antennas(
            param_dict["ms_name"],
            cal_scans,
            mapping_spw_list,
            (float(np.min(mapping_times)), float(np.max(mapping_times))),
        )

    # Convert to comma-separated string
    param_dict["calibration_scans"] = ",".join(map(str, cal_scans))
    param_dict[f"{pipeline_type}_scans"] = ",".join(map(str, mapping_scans))

    return param_dict


def parse_core_memory(user_memory_value):
    memory_units = ["kB", "MB", "GB", "TB", "B"]
    for unit in memory_units:
        if unit in user_memory_value:
            user_numeral = user_memory_value.replace(unit, "")
            try:
                user_numeral = float(user_numeral)
                return user_memory_value
            except ValueError:
                raise ValueError(
                    f"{user_memory_value} is not a valid memory description"
                )

    try:
        user_numeral = float(user_memory_value)
        return f"{user_numeral}GB"
    except ValueError:
        raise ValueError(f"{user_memory_value} is not a valid memory description")


def common_parameter_initialization_for_holography(
    pipeline_type: str,
    stages: list,
    extensions: dict,
    parse_function: Callable,
    msger: MessageBoard,
    for_holograpy: bool = False,
):
    param_dict = parse_function(pipeline_type, stages)

    base_name = base_name_determination(param_dict)
    param_dict = asdm_test_and_import(param_dict, base_name, msger, for_holograpy)

    for identifier, extension in extensions.items():
        param_dict[f"{identifier}_name"] = base_name + extension

    if param_dict["starting_stage"] == "calibration":
        param_dict = fetch_ms_metadata_for_holography(param_dict, pipeline_type)

    param_dict["antenna"] = parse_list_or_all(param_dict, "antenna")
    param_dict["spw"] = parse_list_or_all(param_dict, "spw", list_type=int)

    if param_dict["exclude_bad_antennas"] is not None:
        param_dict["exclude_bad_antennas"] = parse_list_or_all(
            param_dict, "exclude_bad_antennas"
        )
    param_dict["parallel"] = param_dict["ncores"] >= 2
    param_dict["memory_per_core"] = parse_core_memory(param_dict["memory_per_core"])

    return param_dict


def open_astrohack_file(open_function, file_name):
    mds_obj = open_function(file_name)
    if mds_obj is None:
        raise RuntimeError(f"{file_name} not found")
    return mds_obj


def client_initialization(
    param_dict,
    astrohack_stages,
):
    from toolviper.dask.client import local_client

    log_level = param_dict["log_level"]
    client_log_params = {
        "logger_name": "client",
        "log_to_term": True,
        "log_level": log_level,
        "log_to_file": False,
        "log_file": "client.log",
    }

    worker_log_params = {
        "logger_name": "worker",
        "log_to_term": True,
        "log_level": log_level,
        "log_to_file": False,
        "log_file": "client_worker.log",
    }

    if param_dict["ncores"] > 0 and param_dict["processing_stage"] in astrohack_stages:
        client = local_client(
            cores=param_dict["ncores"],
            memory_limit=param_dict["memory_per_core"],
            worker_log_params=worker_log_params,
            log_params=client_log_params,
        )
    else:
        client = None

    return client
