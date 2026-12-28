# v1.3.0

## General

- CI & CD Changes

  - pre-commit use formalized.

  - Removed installation of gcc 14 on Linux tests as it is no longer
    needed.
	
  - Added a hook to heck for changed dependencies.

- AGENT.md Changes

  - Added rules about how pre-commit should be run.

  - Added rule against package root imports.

- Documentation

  - Added a development guide page that is linked in the README in a new
  development section.

  - Added a bug report form.

- Zarr version 3

  - Astrohack now uses Zarr version 3 as the default format for output
    files.
	
  - Zarr version 2 files produced by previous versions may be read but
    the Zarr 3 files created by this new version will not be readable
    by previous astrohack versions.
	
  - Updated all telescope files to Zarr version 3.
	
- MS v2 backend

  - Astrohack now uses Arcae to access data in MS v2s.

  - Hence the dependency on casacoretables is being dropped.

  - Arcae is the MS v2 backend being used by Xradio and is installed
    via a dependency of Xradio.
	
- Deprecation changes

  - Replaced deprecated Scipy distance matrix calculation with the new
    method from Scipy.
	
  - Replaced deprecated DataTree.ds with DataTree.dataset
	
- Graphs

  - Graph building functions now produce a genealogy that can be used
    to trace parents.


	
## Holography

- `extract_holog`

  - Fixed a bug in the averaging of multiple baselines. Previously
    there was no real averaging, only the last baseline on the list
    was used, now a proper averaging of the baselines is done.
	
  - Fixed the normalization of data interpolated in time using
    Gaussian interpolation.

- `holog`

  - Fixed some corner cases in phase fitting and the exporting of
    phase fitting results.
	
  - `holog` now fetches the first mapping of the data, even if it is
    not map_0.
	
  - AIPS like phase fitting now correctly deals with apertures with
    multiple channels.
	
  - Fixed the averaging of channel axes that were not in ascending
    order.
	
  - Data with zero weight is now excluded from being gridded when
    using Scipy griddata.

- `panel`

  - The threshold for the panel screw map now also applies to the list
    of screw corrections.
	
  - Added a new combined threshold that is triggered when a panel has
    small corrections that sum up to a larger significant value.
	
  - .panel.zarr files now contain screw adjustments.

  - Added a list of undesirable panels for the VLA, so that they are
    not included in the filtered list of panel screw adjustments. These
    panels are the ones on the edge of the dish and those under the
    arms of legs of the secondary.
	
  -
	
- Plotting

  - Aperture plots now have a Z label.

  - Separated beam and aperture maps into two classes, phase like and
    amplitude like, for which the colormaps be chosen independently.
	

- `holography-reduction-pipeline`

  - Deviation limits and unit are now available as parameters.

  - Now offering the choice of different colormaps for amplitude and
    phase like maps.
	
  - Added control over the thresholds for screw corrections.

  - spwmap resolution is now only performed when using the holography
    pipeline.
	
- Ray-traced aperture simulator.

  - Ported CASA's BeamCalc aperture Ray tracer to astrohack.


## Antenna position corrections

- `locit`

  - Dask changed how some pointers are passed when passing data so
    that the parent pointer in data trees is now broken. This broke how
    locit worked which is now fixed.
	
  - The Numpy least square fitter was not producing the correct errors
    as it was being passed the combined matrix rather than the matrix
    with all samples independently.

- `baseline-reduction-pipeline`

  - Implemented list of ranked calibrators to be chosen automatically
    by the pipeline if user does not choose a fringe fit calibrator.
	
  - Now produces an export compatible with VLA's weblog.

  - Added a function to pull the actual refant used in the phase cal
    table creation; Made antenna phase plots more robust to missing
    data; split the corrected phase plots into SPWs.

# v1.2.0

## General


- Antenna tapering

  - There was previous an error on how beam tapering values were
    presented, there was a factor 2 missing caused by the fact that we
    are dealing with the beam power, this has now been fixed.
	
- Python versions

  - To keep AstroHACK up to date with the rest of the VIPER code base
    in this release we are dropping python 3.11 and adding support to
    Python 3.14.
	
- Documentation changes

  - Several pages have been updated to reflect the changes, specially
    to the pipelines.
	
- Branch changes

  - The `main` branch of AstroHACK has been renamed `stable`.

  - The `astrohack-dev` branch of AstroHACK has been renamed `main`.

  - These name changes have been done so that AstroHACK more closely
    aligns with the rest of the RADPS projects.
	
## Beam cuts


- `beamcut` now assumes that the brightest peak is the PB even when
  its identification is not 100% certain.

- Improved labelling of beam cuts in plots and other export
  products.

- Enriched the subtitle for each plot by adding the expected PB
  FWHM.


## Antenna position corrections


- Scan awareness

  - `locit_mds` and `position_mds` now carry scan information.

  - Added parameter to exclude problematic scans in both `locit` and
    `fringefit_locit`.
	
  - Delay plots now single out scans so that the user can decide if a
    removal is warranted.
	
  - The `baseline-reduction-pipeline` now has a parameter to exclude
    the bad scans.


- Factorization

  - Common code blocks in `locit` have been group together in a single
    processing function.
	
  - re-wrote code for Hour angle and elevation calculations so that
    `locit` and `fringefit_locit` use the same code base. This has
    been re-writting fully using astropy to avoid a incoherence
    between the 2 locits and an error that appeared in the elevation
    calculation in `locit`.
	
	
## Holography

- `holography-reduction-pipeline`

  - This release is the first public release of the holography
    reduction pipeline.
	
  - This pipeline is intedended to cover the day to day holography
    necessities of the VLA and to help the commissioning of the ngVLA
    antenna prototype.
	
  - This pipeline shares a lot of its parameters with the baseline
    reduction pipeline due to the similar calibration and processing
    paths.


# v1.1.0

## General:

- Plotting improvements

  - matplotlib.pyplot is no longer used which allows for the creation
    of concurrent plots without race conditions.

  - Added mechanism for the creation of plots in parallel with
    parallelization occuring one leve higher to minimize
    parallelization overheads.
	
  - Improved title card that appears on holography and beamcut plots
    to now include observation frequency.
	
  - Added tool to filter out duplicated names in legend in
    plot_tools.py.
	
  - Array configuration plot inner box is now dynamically determined.


- Replacement of casacore

  - casacore dependency has been replaced with new python package
    called [casacoretables](https://github.com/nrao/casacoretables),
    this allows astrohack to be run inside CASA without symbol
    conflicts with regular casacore.
	
- Decibel convertion is now protected against invalid values.


- Updated documentation building in readthedocs.

  - Up to this point documentation was built using python 3.7, now the
    building process uses python 3.13.
	
  - Updated documentation dependence list.


- Miscellanious

  - Fixed circular imports present in code.

  - Removed several unused and obsolete example scripts and notebooks.

  - Removed some unused and obsolete code from active files.'

  - Used ruff to fix some code problems such as nested quotes in f
    strings.


- Testing:

  - Implemented factorized tool to determine if test is to cleanup
    after itself (useful for debugging).
	
  - Implemented factorized tool to tell tests to create new reference
    data to be uploaded.
	
  - Most png comparison tests are now skipped as tests are flaky and
    may fail even when pngs are indistinguishable by a human.
	
	
## Holography:

- `extract_pointing`

  - Made detection of erratic sampling less strict to avoid warnings
    on perfectly valid data.
	
  - Removed exclude parameter as it was broken and the same
    functionality already exists downstream in `extract_holog` and
    works well there.
	
  - Added post processing warning that identifies antennas with
    pointing data that has a significantly different pointing table
    when compared to other antennas.
	
- `extract_holog`

  - Now raises RuntimeError for the cases of no reference antennas or
    no mapping antennas.
	
  - Re-wrote matching of visibilities to time bins, previously several
    valid visibilities were being ignored
	
## Beam cuts:

- Changed the names of `beamcut_mds` methods:

  - `plot_beamcut_in_attenuation` -> `plot_in_db`.

  - `plot_beamcut_in_amplitude` -> `plot_in_amplitude`.

  - `plot_beamcut_in_phase` -> `plot_in_phase`.

  - `plot_beam_cuts_over_sky` -> `plot_lm_offsets`.

  - `create_beam_fit_report` -> `export_report`.


- Beam cut fitting

  - When beamcut data is bad, peak identification fails, which leaded
    to the identification of hundreds of peaks which took a long time
    to fit and produced no relevant data. This has been fixed by
    limiting the amount of found peaks to 10.
	
  - Aded further protections for the cases where there is no valid
    data on that beamcut.
	
  - If fitting fails but data seems reasonable `beamcut` now falls
    back to a heuristic single gaussian fit.


- Beam cut pipeline

  - Introduced a python script that is installed as an executable in
    the current python envrinoment that executes all the steps of
    processing beam cut data delivering a report at the end.
	
  - This script is intended to be run inside CASA or in an environment
    that provides casatools and casatasks.
	
  - The pipeline has a command line interface implemtented using
    argparse.
	
  - Pipeline instructions can be found
    [here](https://astrohack.readthedocs.io/en/stable/online_pages/AstroHACK_BeamCut_reduction.html).
	
  - The processing steps are:
	
	0. If input file is a SDM import it with `importasdm`.
	
	1. Calibration.
	   a. Delay calibration using `gaincal`.
	   b. Bandpass calibration using `bandpass`.
	   c. Amplitude and phase calibration using `gaincal`.
	
	2. "Holographic extraction", i.e. Running `extract_pointing` and
       `extract_holog` to extract beamcut data from ms.
	
	3. Run `beamcut`.
	
	4. Produce plots and export products from astrohack data files.
	
	5. Create a standalone HTML report with all the plots and reports.
	

## Antenna position corrections:

- `locit`

  - Difference method now works even when data has more than 2 ddis,
    as long as the user provides the 2 ddis to use.


- Changes to `position_mds` files.

  - The `AstrohackPositionFile` class now enherits from
    `AstrohackLocitFile` meaning that all methods from that class are
    now available for `position_mds` files.
	
  - This also means that `position_mds` files now carry all the
    metadata that was only present in `locit_mds` files.

- `fringefit_locit`

  - Introduced new antenna position correction determination function
    that uses fringefit results.
	
  - This task is intended to be used in the case where the antenna
    position is very poorly known and therefore there are very large
    delays that correspond to antenna position shifts much larger one
    wavelength, which renders the precise antenna position
    determination useless.
	
  - The product of this new function is a regular `position_mds` file
    that works exactly the same way as the ones produced by regular
    `locit`.
	
- Antenna position correction pipeline

  - Introduced a python script that is installed as an executable in
    the current python envrinoment that executes all the steps of
    processing antenna position correction (often called baseline)
    data delivering a report at the end.
	
  - This script is intended to be run inside CASA or in an environment
    that provides casatools and casatasks.
	
  - The pipeline has a command line interface implemtented using
    argparse.
	
  - Pipeline instructions can be found
    [here](https://astrohack.readthedocs.io/en/stable/online_pages/AstroHACK_antenna_position_corrections.html).
	
  - There are two processing paths for this pipeline, one for huge
    antenna position errors using `fringefit_locit`, the other for
    regular antenna position errors using `locit`.
	
  - The processing steps using `fringefit_locit` are:
	
	0. If input file is a SDM import it with `importasdm`.
	
	1. Separate pointing data from the remainder of the ms using
       `split`.
	
	2. Flag user provided bad scans using `flagdata` (optional).
	
	3. Run `fringefit` in all sources present in the pointing ms to
       obtain delays towards all of them.
	
	4. Run `fringefit_locit` on the caltable produced in the previous
       step.
	
	5. Produce plots and export products from the `position_mds` file.
	
	6. Create a standalone HTML report with all the plots and reports.
	
  - The processing steps using regular `locit` are:

    0. If input file is a SDM import it with `importasdm`.
	
	1. Separate pointing data from the remainder of the ms using
       `split`.
	
	2. Flag user provided bad scans using `flagdata` (optional).
	
	3. Run `fringefit` in a strong source to estimate the overall
       dominant delay and allow for channel average inside a spectral
       window.
	
	4. Apply the `fringefit` caltable to the pointing ms.
	
	5. Average channels in each spectral window using `split`.
	
	6. Compute phase corrections for each antenna based on the channel
       averaged ms using gaincal.
	
	7. Apply the phase corrections to the channel averaged ms to check
       if they are successfull.
	
	8. Plot phase corrections with plotms for user inspection (optional).
	
	9. Run astrohack functions `extract_locit` and `locit`.
	
	10. Produce plots and export products from the `position_mds` file.
	
	11. Generate antenna position corrections caltable with `gencal`
        and apply it to the channel averaged ms.

    12. Generate phase over time plots for the channel averaged plots
        showing original and position corrected data for the
        improvement evaluation.
	
	13. Create a standalone HTML report with all the plots and reports.

# v1.0.2

## Beam cuts:

- Fixed crash in beam pattern fitting caused by all 0 data.

- Primary beam fits with fitted primary beam FWHM that are less than
  0.5 or more than 3 times the size of the estimated primary beam FWHM
  are now considered bad fits.


# v1.0.1

## General:

- Scatter plot improvements

  - Add new methods for linear regression.

  - Added possibility to force square aspect for plots.

- Bug fixes:

  - General:

    - get_default_file_name now removes slashes from output file
      names, this grants a host of benefits, including no hiccups in
      the overwrite checking and execution.

  - `extract_pointing`:

    - The expected time interval is now chosen to be the most common
      unique interval in the pointing data.

  - `extract_holog`:

    - holog_obs_dict is now copied when passed to extract_holog to
      ensure that the user space object is not modified.

  - `image_comparison_tool`:

    - Scatter plot of images is now square.

    - now properly treat the cases where a fits_filename is given with a
      path.

    - Changed how origin is checked due to the changes in attributes.


# v1.0.0

## General:

- `AstrohackBaseFile`:
  - New base class for all astrohack data files.

  - Uses `xarray` Data Trees as its backbone.

  - All IO: reading, writting, appending, concatenation handled by
    this class.
	
  - Factorized summary creation.

  - Factorized data file creation.

  - New tests on most of its functionality

  - mds objects can now be compared using the `.is_close_to`
    method implemented in `AstrohackBaseFile`.
	
- `plot_array_configuration` methods now have a dynamically sized
  inner array box with 20% of the linear size of the full array
  configuration.

- Revised types of exceptions raised so that no bare exceptions are
  raised..

- Testing:

  - New module `utils/verification_tools.py` containing:
	
	- PNG file comparison.
	
	- TXT file comparison.
	
	- FITS file comparison.
	
	- Dictionary, equality and closeness comparison.
	
	- Data Tree closeness comparison.
	
  - Test coverage increased from 49% to 70%.

  - uploaded reference data files to cloudflare for numerical
    comparison.

- Cleanup:

  - Removed unused module `gauss_fitter.py`.

  - Removed obsolete modules: `visualization/fits.py`; `utils/data.py`

  - Trimmed down and renamed modules: `visualization/diagnostics.py`
    becomes `visualization/array_cfg_plot.py`;
    `visualization/textual_data.py` becomes
    `visualization/observation_summary.py`.
	
  - Trimmed down modules: `utils/conversion.py`; `utils/fits.py`;
    `utils/file.py`; `utils/text.py`; `utils/tools.py`; `utils/veritas.py`.

- Documentation:

  - Updated and added new functionality to tutorials.

## Holography:

- `AstrohackPointFile`, `AstrohackHologFile`, `AstrohackImageFile` and
  `AstrohackPanelFile` rewritten to be based on `AstrohackBaseFile`.

- Added tests on the products of `AstrohackPointFile`,
  `AstrohackHologFile`, `AstrohackImageFile` and `AstrohackPanelFile`
  methods.

- `extract_pointing`:
  - Baseline distance matrix is now computed at this step and stored
    in the `AstrohackPointFile`.
	
  - Added method `plot_pointing_in_time` to plot pointing data keys
    over time for the selected antennas.
	
  - Added method to produce an array configuration plot,
    `plot_array_configuration`.
	
  - Added method `set_antennas_as_reference` to replace the obsolete
    `fix_pointing_table` function that modified the ms directly, now
    we can achieve the same result without having to modify the ms.

- `extract_holog`:
  - `holog_obs_dict`:
	- Code split into is own module `core/holog_obs_dict.py`.

    - Class re-implemented in a more concise manner.
	
	- Creation now only depends on a point_mds file.
	
	- No longer saved as a json file, but rather saved as an attribute
      of `AstrohackHologFile`'s root.
	
  - Added selection by antenna to `extract_holog` parameters.

  - New parameter `append` to add data to a previously created
    `AstrohackHologFile`
	
  - Execution re-factorised into 2 main blocks, serial preprocessing
    to generate looping dictionary and main parallel execution.
	
  - Changed `AstrohackHologFile` depth order from `ddi -> map -> ant`
    to `ant -> ddi -> map`, putting it in line with the ordering of
    the other data file classes.

- `combine`:
  - Regridding is now only performed, if aperture pixel coordinates
    are different by more than 1e-6 of a pixel.
	
  - The output summary of a combined dataset us is an aggregation of
    the combined DDIs summaries.
	
  - The ddi_key for a `combine_xds` is "ddi_99".


## Beam cuts:

- `AstrohackBeamcutFile` rewritten to be based on `AstrohackBaseFile`.

- Added tests on the products of `AstrohackBeamcutFile` methods.

- Added new method `plot_beamcut_in_phase` to `AstrohackBeamcutFile`
  for plotting beamcuts in phase.

## Antenna position corrections:

- `AstrohackLocitFile` and `AstrohackPositionFile` rewritten to be
  based on `AstrohackBaseFile`.

- Added tests on the products of `AstrohackLocitFile` and
  `AstrohackPositionFile` methods.

- `extract_locit` habe `locit` been re-factorised during the porting to
  the new file structure.

- Obsolete code related to the IO of the old .locit.zarr and
  .position.zarr files has been removed.



# v0.10.0

This release brings a new functionality to astrohack, the ability to
analyze beam cuts. Beam cuts are extremely useful as they are in a
sense a type of very poor resolution holography while but also are
very cheap to obtain in terms of time.

## General:

- Documentation has been slightly reorganized.
  - Tutorials are now found in a dedicated section of the read the
    docs pages.
  - Remaining pages are now all found in one directory inside the docs
    root.

- A script for cloudflare file uploading has been added to
  astrohack/etc/test_data_upload, it relies on the user setting
  cloudflare account info and tokens as environment variables

- Added a deep checking tool to verify if 2 mdses are equal, it works
  with both regular dict based mdses and newer data tree based mdses.

- Python files containing IO, and in memory data storage functions and
  classes that are user facing have been moved to a sub directory
  called IO.

- Fixed numpy version to <= 2.2 as Numba does not support numpy 2.3 or
  2.4.

- Tutorial notebooks now close their clients at the end of execution.


## Beam cuts:

- `beamcut` is a new astohack function to process .holog.zarr files
  that contain beam cut measurements.

- The newly introduced `AstrohackBeamcutFile` class uses Xarray Data
  Trees to store that in memory and uses Xarray interfaces to save it
  to disk.

- `open_beamcut` is a new astrohack function to process .beamcut.zarr
  files created by `beamcut`.

- A beam cut calibration pipeline can be found at
  astrohack/etc/beamcuts.

- A beam cut tutorial has been included and can be found on the new
  tutorial section of astrohack.readthedocs.io.


## Holography:

- `extract_holog` now stores scan information in the output
  .holog.zarr files. This change was made to simplify processing of
  beam cuts.

# v0.9.4

This release contains only fixes to the readthedocs pages.

# v0.9.3

This release contains no changes to the code itself, but it contains
needed changes to address the change in the URL for the Astrohack
repo.
	
# v0.9.0

This releases brings quite a few major changes, with the biggest
change being the tentative full support for the ngVLA prototype
holography commissioning tests. A summary of the changes can be found
below.

## General:

- Telescope objects:

  - The telescope class has been split up.

  - Cassegrain telescopes are now supported by the `RingedCassegrain`
    class.

  - The ngvla prototype is supported by the `NgvlaPrototype` class.

  - Telescope objects may now be initialized with the
    global function `get_proper_telescope`.

- Changed import scopes:

  - Now only user intended functions are available at the package
    level.

- Increased test coverage:

  - Now 2D gridding and 1D interpolation functions are tested during
	continuous integration.

  - Opening routines for all `AstrohackDataFiles` are now tested during
    continuous integration.

- Bug fixes:

  - The creation of file names based on input files now uses
    str.removesuffix as .rstrip has behaviors that were leading to
    weirdness in output file names.

  - `check_if_file_can_be_opened` now checks if path exists before doing
    anything.

## Holography:

- `panel`:

  - part of the work in processing the apertures done by the
    AntennaSurface class has now be ported to the new telescope
    classes as some of the processing differs between Cassegrain and
    the ngVLA due to their different optics.

  - Improved `PolygonPanel` class has been brought to production, this
    class is used to represent panels that are represented by
    polygons, such as the ngVLA panels.

  - Phase to deviation correction for the ngVLA is computed using a
    Quintic Pseudo Spline (QPS) representation of the surface to
    compute the cosine of the surface normal to the direction of
    boresight.

  - Aperture plot orientation and panel sample coordinates reference
    frames have been reconciled yeilding cohesive coordinate frames
    between panel points and the points in aperture plots.

- `extract_holog`:

  - Found a bug in the interpolation of pointings onto visibility
    times that allowed for NaNs in the interpolated pointings.

  - Added a new method to interpolate pointings onto visibility
    times using a gaussian convolution, this is also the fallback
    behavior when NaNs are detected in the linear interpolation of
    the pointings.

- `extract_pointing`:

  - `extract_pointing` now raises a warning when the pointing tables
    have irregular sampling times.


# v0.8.0

This release includes the following changes:

## Holography:

- There is now a observation summary attached to each holography
  xarray dataset inside a mds (holog.zarr, image.zarr and panel.zarr).

- This summary can be printed and exported to an ASCII file through a
  method called .observation_summary of the respective mdses.

- This allows for the decoupling of automatically defined beam
  gridding characteristics between DDIs.

- This change breaks backward compatibility with files from versions
  before this one.

- Checking if a file can be opened is now performed at the start of
  processing and when opening files.

## General:

- Added a Z scale control to the `image_compare_tool`.

# v0.7.1

This release addresses a bug that disabled the 'AIPS' colormap.

# v0.7.0

This release includes some features for astrohack.

## General:
- Astrohack is now fully Black compliant.

- Astrohack now supports python versions 3.11, 3.12 and 3.13.

- Astrohack now uses the toolviper set of configurations for testing
  and code coverage.
	
- Astrohack now uses Numpy V>2.

- Astrohack is now compatible with the latest releases of Dask.

## Holography

- `holog`:
  - `holog` now fits Zernike polynomials to the apertures before
    converting them to Stokes.
	
  - The Zernike polynomial fitting can be controlled by chosen the
    highest order of polynomials to be fitted using parameter
    `zernike_n_order`.
	
  - The highest order of Zernike polynomials that can be fitted is N =
    10 (66 polynomial coefficients in total).
	
  - The Zernike polynomial fit can also be used for phase fitting,
    this new feature can be chosen by using the parameter
    `phase_fit_engine`.
	
  - Zernike polynomial phase fitting should be used with orders 2-4 as
    higher orders may start fitting structures in the aperture plane
    that are caused by the panels.
	
  - It is possible to retrieve the values of the fitted Zernike
    polynomial coefficients by using the `image_mds` method
    `export_zernike_fit_results`.
	
  - It is possible to plot the Zernike polynomial model along with the
    fitting residuals by using the `image_mds` method `plot_zernike_model`.
	
  - Both phase fitting engines are now almost fully covered by tests.

  - Perturbation phase fitting (classic AIPS like algorithm) can now
    handle non-square pixels or images.

# v0.6.2

## General:

- Fixed issues with problematic scape sequences.

- Moved user documentation pages from the wiki to the readthedocs.

- Misc improvements to readthedocs page.

## FITS Comparison tool:

- Fixed bug caused by a typo.

- Added new types of plot: Reference image plot and unresampled data
  plot.

- Added statistics to the headers of all plots.

- Created a function to extract RMS values from an FITSImage obj:
  `rms_table_from_zarr_datatree`.

## Holography:

- Panel:
  - Fixed a bug that prevented old files with no polarization state
    information from being opened.

# v0.6.1

## General:

- Dropped support for Python 3.9 as the latest release of xarray drops
  support for this python version

- Added support for Python 3.12, this python version was not supported
  by python-casacore for a long time but that is no longer the case.

## Holography:

- Panel:

  - Introduced a new parameter called `exclude_shadows`.

  - This parameter activates using a mask which also excludes the
    shadows caused by the secondary support structures.

## Image Comparison Tool:

- This release introduces a simple FITS comparison tool to gauge the
  differences between apertures taken at different epochs and softwares
  such as AIPS.

# v0.6.0

This release includes the release of the Cassegrain ray Tracing tool.
More information about this tool can be seen at our
[astrohack.readthedocs.io](readthedocs page).

# v0.5.11

## Bug fixes:

- `locit`:
  - `locit` was crashing when a delay fit failed, there is now error
    trapping around the fitting routines giving out a warning when a
    fit fails.

# v0.5.10

This is a patch release, that brings a bug fix to `holog`.

## Bug fixes:

- `holog`:

  - After the phase fitting process the phase corrections were
    subtracted from the phase image without wrapping the phase to
    the - $\pi$ to $\pi$ interval, this has now been fixed by the
    addition of phase wrapping at the end of the phase fitting
    process.
	
  - A test has been added to panel to detect images from `holog` that
    have been produced with astrohack versions previous to this one to
    trigger a phase wrapping of the input phase image before computing
    deviations.


# v0.5.9

This release brings some improvements to `locit`.

## Antenna position corrections:
- `locit`:
  - It is now possible to use 'RL', 'LR', 'XY' or 'YX' to describe
    the polarization to be used, 'both' is still accepted as well.
	
  - `locit` no longer crashes in the event of missing data, it will
    produce a warning instead.
	
  - If all data for an antenna DDI combination is missing during
    processing due to filtering (e.g. low elevation data) `locit` will
    now produce a warning.

# v0.5.8

This release contains a few changes to locit, plus a new method for
installing astrohack in NRAO machines.

## Antenna position corrections:
- `locit`:

  - Delay plots with the fitted delay model now display the delay
    model residuals.

  - Improved selection of X and Y limits on delay, and sky coverage
    plots.
	
  - Table that contains position corrections now present station
    numbers and fit RMS in degrees.
	
  - Added a method to the `position_mds` called `export_to_parminator` to
    export `locit` results to a parminator file.
	
  - Changed formatting of values in the table that contains position
    corrections.
	
## Installation under a VENV:
- Installation script at etc/installation/.

- CASA fringe fit and phase gain script for pre `locit` reduction.

- `locit` execution script.

- post locit parminator export script

- installation instructions on the wiki

- Execution instructions on the wiki

# v0.5.7

This release contains a miscellany of minor changes and a few bug fixes.

## Bug fixes:

- `extract_holog`:

  - Corrected the time interpolation of pointing for the case in which
    the pointing table is sampled less frequently than the
    visibilities (pre 2021 VLA).
	
  - Changed test on needing to fix the pointing table to when there
    are no mapping antennas rather than using a date.
	
- `locit`:
  - Fixed the case where field_ids were taken from the negative phases
    but assumed to be the same as the positive phases which caused an
    access error due to array length.
	
  - Reference antenna is now always marked on the output table with
    antenna position corrections.
	
  - The antenna position corrections table is now printed when
    `position_mds.export_locit_fit_results` is called.
	
- Miscellanious:

  - Fixed the formatting of the API documentation in readthedocs for a
    few tasks where line breaks were causing a formatting breakdown.
	
## Holography:

- `extract_holog`:

  - Changed the default of `baseline_average_nearest` parameter from
    'all' to 1.
	

## General:	

- Updated github workflows to use V4 artefacts rather than V3
  artefacts.

# v0.5.6

This release contains a series of minor improvements.

## Holography:

- `panel`:
  - New amplitude cutoff method based on noise maximum and a threshold
    for excluding data.

  - RMS in screws file is now always quoted in mm as well as the unit
    chosen.

  - Antenna gain is now computed using the expected FWHM of the
    primary beam.

- `extract_holog`:
  - It is now possible to exclude antennas that have bad data.

## General:

- Fixed a typo in notebooks referencing `apply_mask`, a deprecated
  parameter of holog, that caused the notebooks to not complete
  execution.

# v0.5.5

This release contains the following changes.

## Hologaphy:

- `panel`:
  - It is now possible to specify a specific amplitude cut off for any
    antenna and ddi combination.
	
  - Aperture amplitude plots now display simple amplitude and noise
    statistics.
	
- `holog`:
  - Apertures are no longer clipped to allow for the analysis of the
    noise outside the dish image.
	

# v0.5.4

## Holography:

- `panel`:
  - Added antenna surface RMS estimates before and after screw
    adjustments to Gain table and screw adjustment files.

# v0.5.3

## Bug fixes:

- `holog`:
  - The U and V axes of the aperture FITS files produced by
    `image_mds.export_to_fits` had the wrong values, this is now fixed.

- `extract_holog`:
  - `extract_holog` now works with `int` as inputs for `ddi`.


## Holography:

- `panel`:
  - Improved resolution of the display of frequency in the file
    containing the screw adjustments

  - Improved header definition of the exported ASCII screw adjustment
    file
	
  - Panel fitting and correction have been optimized with execution
    times being 10-50% faster depending on model.
	
  - New method for panel_mds file that export estimated antenna gains
    at multiple frequencies: `export_gains_table`.

  - New model for panel fitting, flexible, based on the model of the
    same name found in AIPS.


- `holog`:
  - gaussian convolution is now the default gridding method in `holog`.

  - New method for `image_mds` file that export phase fitting results:
    `export_phase_fit_results`.



- `extract_holog`:

  - `holog_obs_dict` json files are no longer created as hidden files
    (. file name).
	
  - `inspect_holog_obs_dict` now also opens the `holog_obs_dict` inside
    of `holog_mds` files.


## General:

- Decreasead overall verbosity of functions.

- Replaced dependency of graphviper with toolviper

# v0.5.1

## Holography:

-`holog`:
  - New method of gridding the visibilities onto a beam. This method
    uses the convolution of the visibilities with a gaussian kernel
    with a size similar to the primary beam. This is a fast release to
    attend to VLA validation needs, no documentation on the gaussian
    convolution gridding is provided at this point.

# v0.5.0

## Bug fixes:
- `holog`:
  - Calling holog with a `grid_size` and `cell_size` no longer overwrite
    these values in the input .holog.zarr file
	
## General
  - Dropped support for python 3.8, prompted by drop of support for
    3.8 in `graphviper`.
	
  - Pixel coordinates now reflect the middle of the pixel rather than
    its left edge.
	
  - U and V axes are now always in meters in data files rather than in
    kilo lambda.

## Holography:

- `combine`:

  - Fixed weighted combining of DDIs

- `holog`:
  - Refactoring for better separation between beam gridding and
    aperture generation.
	
  - Padding with zeros now produces images that have a size of
    `2^(ceiling(log2((original_size*padding_factor)))`.
	
  - `image_mds.plot_apertures` can now choose polarization state.

  - `image_mds.plot_beams` plots are now split by polarization state.

  - Beam gridding using a gaussian kernel.

- ALMA Near field support (Alpha):
  - ALMA NF ASDM filler to the .holog.zarr format at etc/alma-nf-filler/.

  - Selection of ALMA OSF pad in holog to determine distance and
    defocusing.
	
  - Beam apodization.

  - Non-fresnel terms in aperture generation (Not fully correct).

  - Phase near field corrections (Not fully correct).

  - GILDAS\CLIC like phase fitting including astigmatism.


- `panel`:

  - Screw adjustments file now contains the method used to fit the
    panel and if it was a fallback.
	
  - Polarization state selection with I being the default.




# v0.4.3

## Bug Fixes:

- `extract_holog`:
  - Fixed issue with dropping antenna messing with antenna indexing.

  - Updated default calculation for grid and cell size.

  - Filter out SYSTEM_CONFIGURATION scans.

## Holography:

- `extract_holog`:
  - Added time smoothing of the visibilities and pointing data.

# v0.4.2

## Bug fixes:

- `extract_holog`:

  - Fixed missing import of extract_pointing in memory test.

- Miscellanious:
  - Fix bug where client didn't load worker logging plugin when logger
    parameters were not specifically passed to `local_client(...)`
    function.

## Holography:

- `panel`:
  - `panel` can now select a polarization state.
    - Previously `panel` picked the 0th element in the polarization axis
      of the aperture for doing the work, but this was not robust if
      the data is not on the stokes order I, Q, U, V.
    - `panel` is now allowed to choose which polarization state to pick
      from the data, for example running on RR or XX when stokes
      parameters are not available.

- `extract_point`:
  - `extract_point(...)` now includes an option to drop a given
    antenna(s).
  - The changes have been propagated into `extract_holog(...)` as
    well. The new input parameter to `extract_point(...)` is `exclude
    = []` and takes a single or list of antennas.
	
  - A warning has been added to `extract_point(...)` to notify the
    user when the antenna data length ensemble has a fractional error
    of more than 1%, ie. this should be essentially zero.

  - Dropped antenna info in recorded in the pointing dataset object.


## General:

- Generalize creation of default file name.
  - When output file names were not given the code created a default
    name based on the input name. This was repeated code among the
    different modules and has now been generalized to a single
    agnostic function.

- Parameter checking no longer fails in Github Actions in MacOS.

- Parameter checking validation added to plotting API.
