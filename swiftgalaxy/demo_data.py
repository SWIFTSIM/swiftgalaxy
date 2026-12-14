"""Functions and definitions to retrieve, generate and use illustrative example data."""

from pathlib import Path
import h5py
import numpy as np
import unyt as u
from types import EllipsisType
from typing import Optional, Callable, Union, List, Sequence
from numpy.typing import ArrayLike, NDArray
from astropy.cosmology import LambdaCDM
from astropy import units as U
from swiftsimio.objects import cosmo_array, _AHelper
import swiftsimio
from swiftsimio import Writer, SWIFTMask
from swiftgalaxy import SWIFTGalaxy
from swiftgalaxy.masks import MaskCollection, LazyMask
from swiftgalaxy.halo_catalogues import _HaloCatalogue
from swiftsimio.metadata.writer.unit_systems import cosmo_units

_scale_factor = 1.0
_a = _AHelper(scale_factor=_scale_factor)
_demo_data_dir = Path("demo_data")
_toysnap_filename = _demo_data_dir / "toysnap.hdf5"
_toyvr_filebase = _demo_data_dir / "toyvr"
_toysoap_filename = _demo_data_dir / "toysoap.hdf5"
_toysoap_membership_filebase = _demo_data_dir / "toysoap_membership"
_toysoap_virtual_snapshot_filename = _demo_data_dir / "toysnap_virtual.hdf5"
_toycaesar_filename = _demo_data_dir / "toycaesar.hdf5"
_present_particle_types = {0: "gas", 1: "dark_matter", 4: "stars", 5: "black_holes"}
# named aliases (soft links) of the particle type groups in SWIFT snapshots
_swift_group_aliases = {
    0: "GasParticles",
    1: "DMParticles",
    4: "StarsParticles",
    5: "BHParticles",
}
_boxsize = 10.0 * u.Mpc * _a.comoving
# top-level cells: the box is split in two along the x-axis
_cell_dimension = np.array([2, 1, 1])
_cell_size = _boxsize.to_comoving_value(u.Mpc) / _cell_dimension  # comoving Mpc
_cell_min = np.array([[0, 0, 0], [1, 0, 0]]) * _cell_size  # comoving Mpc
_n_g_all = 32**3
_centre_1 = 2
_centre_2 = 8
_vcentre_1 = 200
_vcentre_2 = 600
_n_g_1 = 5000
_n_g_2 = 5000
_n_g_b = _n_g_all - _n_g_1 - _n_g_2
_n_dm_all = 32**3
_n_dm_1 = 5000
_n_dm_2 = 5000
_n_dm_b = _n_dm_all - _n_dm_1 - _n_dm_2
_n_s_1 = 5000
_n_s_2 = 5000
_n_s_all = _n_s_1 + _n_s_2
_n_bh_1 = 1
_n_bh_2 = 1
_n_bh_all = _n_bh_1 + _n_bh_2
# (background, group 1, group 2) particle counts by particle type
_n_by_ptype = {
    0: (_n_g_b, _n_g_1, _n_g_2),
    1: (_n_dm_b, _n_dm_1, _n_dm_2),
    4: (0, _n_s_1, _n_s_2),
    5: (0, _n_bh_1, _n_bh_2),
}
# particle IDs are consecutive, starting at 1, ordered by particle type
_id_offset = {
    0: 1,
    1: 1 + _n_g_all,
    4: 1 + _n_g_all + _n_dm_all,
    5: 1 + _n_g_all + _n_dm_all + _n_s_all,
}
# particle masses: gas to dark matter roughly in the cosmic baryon ratio, giving
# haloes of ~1e11 Msun whose R200 is about the extent of the dark matter halo
_m_g = 4e6 * u.solMass * _a.comoving**0
_m_dm = 2e7 * u.solMass * _a.comoving**0
_m_s = 1e6 * u.solMass * _a.comoving**0
_m_bh = 1e6 * u.solMass * _a.comoving**0
# toy galaxy structure: lengths in comoving Mpc, speeds in km/s
_gas_disc: dict[str, float] = dict(radius=0.01, height=0.001, v_rot=100, v_z=10)
_star_disc: dict[str, float] = dict(radius=0.005, height=0.0005, v_rot=50, v_z=10)
_dm_halo: dict[str, float] = dict(radius=0.1, sigma_v=100)
# total mass of the particles in each galaxy (FOF group), Msun
_fof_mass = tuple(
    (n_g * _m_g + n_dm * _m_dm + n_s * _m_s + n_bh * _m_bh).to_comoving_value(u.solMass)
    for n_g, n_dm, n_s, n_bh in (
        (_n_g_1, _n_dm_1, _n_s_1, _n_bh_1),
        (_n_g_2, _n_dm_2, _n_s_2, _n_bh_2),
    )
)
# halo catalogue spherical overdensity masses of the two galaxies (radii below)
_halo_mass = tuple(0.8 * m for m in _fof_mass)  # Msun, 80% of the FOF mass
_v_background = 1.0  # km/s, velocity range of background particles
_bh_offset = 3e-6  # Mpc, black holes offset from centre to avoid r==0 warnings
# ToyHF: half-width of the spatial mask, and aperture used to define regions
_toyhf_mask_half_width = 0.1  # comoving Mpc
_toyhf_aperture = 0.5  # comoving Mpc
# halo catalogue identifiers of the two galaxies
_fof_ids = (1, 2)
_fof_id_none = 2**31 - 1  # FOF group ID of particles not in a group
_soap_halo_catalogue_index = (1111, 2222)  # index in the SOAP input halo catalogue
# offsets keeping the different centre definitions in the catalogues distinguishable
_centre_offset = 0.001  # comoving Mpc
_vcentre_offset = 1.0  # km/s
_T_g_background = 1e4  # K
_T_g_galaxy = 1e3  # K
_mu = 0.6  # mean molecular weight of the gas

# cosmology, matching the web_examples (EAGLE) data
_Om_m = 0.307
_Om_l = 0.693
_Om_b = 0.0482519
_h = 0.6777
_w0 = -1.0
_cosmology = LambdaCDM(
    H0=_h * 100 * U.km / U.s / U.Mpc, Om0=_Om_m, Ode0=_Om_l, Ob0=_Om_b
)
_redshift = 1 / _scale_factor - 1
# halo catalogue spherical overdensity radii (R200c of _halo_mass), comoving Mpc
_halo_radius = tuple(
    (
        (3 * m * U.Msun / (4 * np.pi * 200 * _cosmology.critical_density(_redshift)))
        ** (1 / 3)
    ).to_value(U.Mpc)
    / _scale_factor
    for m in _halo_mass
)
# Hubble parameter, critical density (physical) and age at the snapshot redshift
_H = u.unyt_quantity.from_astropy(_cosmology.H(_redshift))
_rho_c = u.unyt_quantity.from_astropy(_cosmology.critical_density(_redshift)).to(
    u.solMass / u.kpc**3
)
_age = u.unyt_quantity.from_astropy(_cosmology.age(_redshift))
_a_begin = 1 / 128  # scale factor at the start of the (notional) simulation
# internal (SWIFT) base units in CGS
_unit_cgs = {
    "U_M": (1 * cosmo_units["mass"]).to_value(u.g),
    "U_L": (1 * cosmo_units["length"]).to_value(u.cm),
    "U_t": (1 * cosmo_units["time"]).to_value(u.s),
    "U_T": (1 * cosmo_units["temperature"]).to_value(u.K),
    "U_I": (1 * cosmo_units["current_mks"]).to_value(u.A),
}
_swift_field_metadata = {
    "Coordinates": ("Co-moving position of the particles", "a U_L  [ cm ]"),
    "Velocities": (
        "Peculiar velocities of the particles. This is a * dx/dt where x is the "
        "co-moving position of the particles.",
        "U_L U_t^-1  [ cm s^-1 ]",
    ),
    "Masses": ("Masses of the particles", "U_M  [ g ]"),
    "ParticleIDs": ("Unique ID of the particles", "[ - ] "),
    "SmoothingLengths": (
        "Co-moving smoothing lengths (FWHM of the kernel) of the particles",
        "a U_L  [ cm ]",
    ),
    "InternalEnergies": (
        "Co-moving thermal energies per unit mass of the particles",
        "a^-2 U_L^2 U_t^-2  [ cm^2 s^-2 ]",
    ),
    "FOFGroupIDs": (
        "Friends-Of-Friends ID of the group the particles belong to",
        "[ - ] ",
    ),
    "AtomicHydrogenMasses": (
        "Atomic hydrogen masses contained in the particles",
        "U_M  [ g ]",
    ),
    "Temperatures": ("Temperatures of the gas particles", "U_T  [ K ]"),
    "HydrogenIonizationFractions": (
        "Fractions of neutral and ionized hydrogen: [nHI/nH, nHII/nH]",
        "[ - ] ",
    ),
}
# physical constants as written by SWIFT ("SWIFT defaults (PDG 2019)"): CGS value and
# dimensions as exponents of the internal base units
_physical_constants_cgs: dict[str, tuple[float, dict[str, int]]] = {
    "T_CMB_0": (2.7255, {"U_T": 1}),
    "astronomical_unit": (14959787070000.0, {"U_L": 1}),
    "avogadro_number": (6.02214076e23, {}),
    "boltzmann_k": (1.380649e-16, {"U_M": 1, "U_L": 2, "U_t": -2, "U_T": -1}),
    "caseb_recomb": (2.6e-13, {"U_L": 3, "U_t": -1}),
    "earth_mass": (5.97217e27, {"U_M": 1}),
    "earth_radius": (637810000.0, {"U_L": 1}),
    "electron_charge": (1.602176634e-19, {"U_I": 1, "U_t": 1}),
    "electron_mass": (9.1093837015e-28, {"U_M": 1}),
    "electron_volt": (1.602176634e-12, {"U_M": 1, "U_L": 2, "U_t": -2}),
    "light_year": (9.46063e17, {"U_L": 1}),
    "newton_G": (6.6743e-08, {"U_M": -1, "U_L": 3, "U_t": -2}),
    "parsec": (3.08567758149e18, {"U_L": 1}),
    "planck_h": (6.62607015e-27, {"U_M": 1, "U_L": 2, "U_t": -1}),
    "planck_hbar": (1.054571817e-27, {"U_M": 1, "U_L": 2, "U_t": -1}),
    "primordial_He_fraction": (0.248, {}),
    "proton_mass": (1.67262192369e-24, {"U_M": 1}),
    "reduced_hubble": (3.2407792894458e-18, {"U_t": -1}),
    "solar_luminosity": (3.828e33, {"U_M": 1, "U_L": 2, "U_t": -3}),
    "solar_mass": (1.98841e33, {"U_M": 1}),
    "solar_radius": (69570000000.0, {"U_L": 1}),
    "speed_light_c": (29979245800.0, {"U_L": 1, "U_t": -1}),
    "stefan_boltzmann": (5.670374419e-05, {"U_M": 1, "U_t": -3, "U_T": -4}),
    "thomson_cross_section": (6.6524587321e-25, {"U_L": 2}),
    "vacuum_permeability": (
        0.12566370621219,
        {"U_M": 1, "U_L": 1, "U_t": -2, "U_I": -2},
    ),
    "year": (31556925.1, {"U_t": 1}),
}


def _swift_unit_attrs(
    *,
    U_M: float = 0.0,
    U_L: float = 0.0,
    U_t: float = 0.0,
    U_T: float = 0.0,
    U_I: float = 0.0,
    a_exp: float = 0.0,
    h_exp: float = 0.0,
    description: Optional[str] = None,
) -> dict[str, Union[NDArray, str]]:
    """
    Create the unit metadata attributes of a SWIFT-style hdf5 dataset.

    The conversion factors to CGS are computed from the internal unit system
    (``_unit_cgs``, taken from
    :obj:`~swiftsimio.metadata.writer.unit_systems.cosmo_units`) and the exponents
    given. The physical conversion factor also includes the scale factor raised to
    ``a_exp``. Use as ``dataset.attrs.update(_swift_unit_attrs(...))``.

    Parameters
    ----------
    U_M : :obj:`float`, default: ``0.0``
        Exponent of the mass unit.

    U_L : :obj:`float`, default: ``0.0``
        Exponent of the length unit.

    U_t : :obj:`float`, default: ``0.0``
        Exponent of the time unit.

    U_T : :obj:`float`, default: ``0.0``
        Exponent of the temperature unit.

    U_I : :obj:`float`, default: ``0.0``
        Exponent of the current unit.

    a_exp : :obj:`float`, default: ``0.0``
        Exponent of the scale factor.

    h_exp : :obj:`float`, default: ``0.0``
        Exponent of the reduced Hubble constant.

    description : :obj:`str` (optional), default: ``None``
        If given, stored as the ``"Description"`` attribute.

    Returns
    -------
    :obj:`dict`
        The attribute names and values.
    """
    cgs_factor = (
        _unit_cgs["U_M"] ** U_M
        * _unit_cgs["U_L"] ** U_L
        * _unit_cgs["U_t"] ** U_t
        * _unit_cgs["U_T"] ** U_T
        * _unit_cgs["U_I"] ** U_I
    )
    attrs: dict[str, Union[NDArray, str]] = {
        "Conversion factor to CGS (not including cosmological corrections)": np.array(
            [cgs_factor], dtype=float
        ),
        "Conversion factor to physical CGS (including cosmological corrections)": (
            np.array([cgs_factor * _scale_factor**a_exp], dtype=float)
        ),
        "U_I exponent": np.array([U_I], dtype=float),
        "U_L exponent": np.array([U_L], dtype=float),
        "U_M exponent": np.array([U_M], dtype=float),
        "U_T exponent": np.array([U_T], dtype=float),
        "U_t exponent": np.array([U_t], dtype=float),
        "a-scale exponent": np.array([a_exp], dtype=float),
        "h-scale exponent": np.array([h_exp], dtype=float),
    }
    if description is not None:
        attrs["Description"] = description
    return attrs


def _swift_cosmology_attrs() -> dict[str, NDArray]:
    """
    Create the attributes of the ``"Cosmology"`` group of a SWIFT (or SOAP) file.

    Values are derived from ``_cosmology`` at the snapshot redshift and given in the
    internal units (``_unit_cgs``). The set of attributes matches that of the
    web_examples (SWIFT-EAGLE) snapshot: no radiation and no neutrinos.

    Returns
    -------
    :obj:`dict`
        The attribute names and values.
    """
    time_unit = _unit_cgs["U_t"] * u.s
    density_unit = _unit_cgs["U_M"] * u.g / (_unit_cgs["U_L"] * u.cm) ** 3

    def internal(quantity: U.Quantity, unit: u.unyt_quantity) -> NDArray:
        """
        Convert an :mod:`astropy` quantity to a 1-element array in internal units.

        Parameters
        ----------
        quantity : :class:`~astropy.units.Quantity`
            The quantity to convert.

        unit : :class:`~unyt.array.unyt_quantity`
            The internal unit.

        Returns
        -------
        :class:`~numpy.ndarray`
            The value in internal units.
        """
        return np.array(
            [(u.unyt_quantity.from_astropy(quantity) / unit).to_value(u.dimensionless)]
        )

    z_begin = 1 / _a_begin - 1
    rho_c0 = _cosmology.critical_density0
    x = _cosmology.Om(_redshift) - 1
    return {
        "Cosmological run": np.array([1], dtype=np.int32),
        "Critical density [internal units]": internal(
            _cosmology.critical_density(_redshift), density_unit
        ),
        "Critical density at redshift zero [internal units]": internal(
            rho_c0, density_unit
        ),
        "H [internal units]": internal(_cosmology.H(_redshift), 1 / time_unit),
        "H0 [internal units]": internal(_cosmology.H0, 1 / time_unit),
        "Hubble time [internal units]": internal(1 / _cosmology.H0, time_unit),
        "Lookback time [internal units]": internal(
            _cosmology.lookback_time(_redshift), time_unit
        ),
        "Mean baryonic density [internal units]": internal(
            _Om_b * rho_c0 / _scale_factor**3, density_unit
        ),
        "Mean matter density [internal units]": internal(
            _Om_m * rho_c0 / _scale_factor**3, density_unit
        ),
        "N_eff": np.array([0.0]),
        "N_nu": np.array([0], dtype=np.int32),
        "N_ur": np.array([0.0]),
        "Omega_b": np.array([_Om_b]),
        "Omega_cdm": np.array([_Om_m - _Om_b]),
        "Omega_g": np.array([0.0]),
        "Omega_k": np.array([0.0]),
        "Omega_lambda": np.array([_Om_l]),
        "Omega_m": np.array([_Om_m]),
        "Omega_nu": np.array([0.0]),
        "Omega_nu_0": np.array([0.0]),
        "Omega_r": np.array([0.0]),
        "Omega_ur": np.array([0.0]),
        "Redshift": np.array([_redshift]),
        "Scale-factor": np.array([_scale_factor]),
        "T_CMB_0 [K]": np.array([0.0]),
        "T_CMB_0 [internal units]": np.array([0.0]),
        "T_nu_0 [eV]": np.array([0.0]),
        "T_nu_0 [internal units]": np.array([0.0]),
        "Universe age [internal units]": internal(_cosmology.age(_redshift), time_unit),
        # Bryan & Norman (1998), relative to the critical density
        "Virial overdensity (BN98)": np.array([18 * np.pi**2 + 82 * x - 39 * x**2]),
        "a_beg": np.array([_a_begin]),
        "a_end": np.array([1.0]),
        "deg_nu_tot": np.array([0.0]),
        "h": np.array([_h]),
        "time_beg [internal units]": internal(_cosmology.age(z_begin), time_unit),
        "time_end [internal units]": internal(_cosmology.age(0), time_unit),
        "w": np.array([_w0]),
        "w_0": np.array([_w0]),
        "w_a": np.array([0.0]),
    }


def _swift_units_attrs() -> dict[str, NDArray]:
    """
    Create the attributes of a ``"Units"`` (or ``"InternalCodeUnits"``) group.

    Returns
    -------
    :obj:`dict`
        The attribute names and values: the internal base units in CGS.
    """
    names = {
        "U_I": "current",
        "U_L": "length",
        "U_M": "mass",
        "U_T": "temperature",
        "U_t": "time",
    }
    return {
        f"Unit {name} in cgs ({symbol})": np.array([_unit_cgs[symbol]])
        for symbol, name in names.items()
    }


def _physical_constants_attrs(internal: bool = False) -> dict[str, NDArray]:
    """
    Create the attributes of a ``"PhysicalConstants"`` subgroup (CGS or internal units).

    Parameters
    ----------
    internal : :obj:`bool`, default: ``False``
        If ``True``, give the constants in internal units, otherwise in CGS.

    Returns
    -------
    :obj:`dict`
        The attribute names and values.
    """
    return {
        name: np.array(
            [
                value
                / (
                    np.prod([_unit_cgs[unit] ** exp for unit, exp in dims.items()])
                    if internal
                    else 1
                )
            ]
        )
        for name, (value, dims) in _physical_constants_cgs.items()
    }


def _swift_storage_attrs(
    *,
    stored_as_physical: bool,
    convertible_to_comoving: bool,
    soap: bool = False,
    masked: bool = False,
) -> dict[str, Union[NDArray, np.bool_, np.bytes_, str]]:
    """
    Create the storage metadata attributes of a SWIFT snapshot or SOAP hdf5 dataset.

    These complement the unit attributes from
    :func:`~swiftgalaxy.demo_data._swift_unit_attrs`. Use as
    ``dataset.attrs.update(_swift_storage_attrs(...))``.

    SWIFT snapshots store the compression filter name as bytes and the flags as
    ``uint8``. SOAP catalogues store the filter name as a string, the flags as
    integers, and additionally have ``"Is Compressed"`` and ``"Masked"`` attributes.

    No lossy compression is applied to the example data, so the attributes always
    record that the data are not compressed.

    Parameters
    ----------
    stored_as_physical : :obj:`bool`
        Whether the values are stored in physical (rather than comoving) units.

    convertible_to_comoving : :obj:`bool`
        Whether the property can be converted to comoving units.

    soap : :obj:`bool`, default: ``False``
        If ``True``, create attributes in the SOAP catalogue format, otherwise in the
        SWIFT snapshot format.

    masked : :obj:`bool`, default: ``False``
        Whether the dataset is masked. Ignored unless ``soap`` is ``True``.

    Returns
    -------
    :obj:`dict`
        The attribute names and values.
    """
    if not soap:
        return {
            "Lossy compression filter": np.bytes_("None"),
            "Property can be converted to comoving": np.array(
                [convertible_to_comoving], dtype=np.uint8
            ),
            "Value stored as physical": np.array([stored_as_physical], dtype=np.uint8),
        }
    return {
        "Is Compressed": np.False_,
        "Lossy compression filter": "None",
        "Masked": np.bool_(masked),
        "Property can be converted to comoving": np.array(
            [int(convertible_to_comoving)]
        ),
        "Value stored as physical": np.array([int(stored_as_physical)]),
    }


def _with_background(
    ptype: int, background: ArrayLike, group_1: ArrayLike, group_2: ArrayLike
) -> NDArray:
    """
    Arrange per-particle values in the order particles are stored in the snapshot.

    For each particle type the order is: first half of the background particles,
    particles of group 1, second half of the background particles, particles of
    group 2. The counts of each are taken from ``_n_by_ptype``.

    Parameters
    ----------
    ptype : :obj:`int`
        The particle type (``0``, ``1``, ``4`` or ``5``).

    background : :obj:`~numpy.typing.ArrayLike`
        Values for background particles: a scalar (filled in for every background
        particle) or an array with one entry (e.g. a value or a 3-vector) per
        background particle along its first axis. Scalars are filled to match the
        per-particle shape of the other arguments.

    group_1 : :obj:`~numpy.typing.ArrayLike`
        Values for group 1 particles: a scalar or an array with one entry per particle.

    group_2 : :obj:`~numpy.typing.ArrayLike`
        Values for group 2 particles: a scalar or an array with one entry per particle.

    Returns
    -------
    :class:`~numpy.ndarray`
        The values for all particles of this type, in storage order.
    """
    n_b, n_1, n_2 = _n_by_ptype[ptype]
    # shape of one particle's value, e.g. () for a scalar or (3,) for a vector
    tail = np.broadcast_shapes(
        *(np.shape(v)[1:] for v in (background, group_1, group_2))
    )
    bg = np.broadcast_to(background, (n_b,) + tail)
    return np.concatenate(
        (
            bg[: n_b // 2],
            np.broadcast_to(group_1, (n_1,) + tail),
            bg[n_b // 2 :],
            np.broadcast_to(group_2, (n_2,) + tail),
        )
    )


def _id_range(ptype: int, index: Optional[int]) -> NDArray:
    """
    Get the particle IDs of the particles of one type in a galaxy or the background.

    Particles are stored in the order given by
    :func:`~swiftgalaxy.demo_data._with_background` and IDs are consecutive within a
    particle type, starting from ``_id_offset[ptype]``.

    Parameters
    ----------
    ptype : :obj:`int`
        The particle type (``0``, ``1``, ``4`` or ``5``).

    index : :obj:`int` or ``None``
        The galaxy: ``0`` for group 1 or ``1`` for group 2. If ``None``, the
        background (not in any galaxy) particles instead.

    Returns
    -------
    :class:`~numpy.ndarray`
        The particle IDs.
    """
    n_b, n_1, n_2 = _n_by_ptype[ptype]
    if index is None:
        positions = np.r_[0 : n_b // 2, n_b // 2 + n_1 : n_b + n_1]
    elif index == 0:
        positions = np.arange(n_b // 2, n_b // 2 + n_1)
    else:
        positions = np.arange(n_b + n_1, n_b + n_1 + n_2)
    return _id_offset[ptype] + positions


def _cell_counts(coordinates: cosmo_array) -> NDArray:
    """
    Count the particles (or objects) in each of the two top-level cells.

    The box is divided into two cells along the x-axis (see ``_cell_min``).
    Particles are stored ordered by cell (see
    :func:`~swiftgalaxy.demo_data._with_background`), so these counts also give
    the cell offsets.

    Parameters
    ----------
    coordinates : :class:`~swiftsimio.objects.cosmo_array`
        The coordinates, with shape ``(N, 3)``.

    Returns
    -------
    :class:`~numpy.ndarray`
        The number of particles in the first and second cell.
    """
    n_first = np.sum(coordinates[:, 0].to_comoving_value(u.Mpc) <= _cell_min[1, 0])
    return np.array([n_first, len(coordinates) - n_first], dtype=int)


def _background(n: int) -> tuple[NDArray, NDArray]:
    """
    Draw positions and velocities for background particles.

    Positions are uniform in the box, with the first ``n // 2`` particles in the first
    top-level cell (lower half in x) and the rest in the second. Velocities are uniform
    in a cube of half-width ``_v_background``.

    Parameters
    ----------
    n : :obj:`int`
        The number of particles.

    Returns
    -------
    :obj:`tuple`
        Positions (comoving Mpc) and velocities (km/s), each with shape ``(n, 3)``.
    """
    positions = np.vstack(
        (
            np.random.rand(n // 2, 3) * _cell_size + _cell_min[0],
            np.random.rand(n - n // 2, 3) * _cell_size + _cell_min[1],
        )
    )
    velocities = (np.random.rand(n, 3) * 2 - 1) * _v_background
    return positions, velocities


def _disc(
    n: int,
    centre: float,
    vcentre: float,
    radius: float,
    height: float,
    v_rot: float,
    v_z: float,
) -> tuple[NDArray, NDArray]:
    """
    Draw positions and velocities for a toy disc of particles in the x-y plane.

    Cylindrical radii are uniform up to ``radius`` and heights uniform within
    ``height`` of the midplane. In-plane velocities scale linearly with radius up to
    ``v_rot`` at the edge; vertical velocities are uniform within ``v_z``.

    Parameters
    ----------
    n : :obj:`int`
        The number of particles.

    centre : :obj:`float`
        The centre coordinate (comoving Mpc), applied to each axis.

    vcentre : :obj:`float`
        The centre velocity (km/s), applied to each axis.

    radius : :obj:`float`
        The disc radius (comoving Mpc).

    height : :obj:`float`
        The disc half-thickness (comoving Mpc).

    v_rot : :obj:`float`
        The rotation speed at the disc edge (km/s).

    v_z : :obj:`float`
        The maximum vertical speed (km/s).

    Returns
    -------
    :obj:`tuple`
        Positions (comoving Mpc) and velocities (km/s), each with shape ``(n, 3)``.
    """
    phi = np.random.rand(n) * 2 * np.pi
    R = np.random.rand(n)
    positions = centre + np.column_stack(
        (
            R * np.cos(phi) * radius,
            R * np.sin(phi) * radius,
            (np.random.rand(n) * 2 - 1) * height,
        )
    )
    velocities = vcentre + np.column_stack(
        (
            -R * np.sin(phi) * v_rot,
            R * np.cos(phi) * v_rot,
            (np.random.rand(n) * 2 - 1) * v_z,
        )
    )
    return positions, velocities


def _sphere(
    n: int, centre: float, vcentre: float, radius: float, sigma_v: float
) -> tuple[NDArray, NDArray]:
    """
    Draw positions and velocities for a toy spherical halo of particles.

    Directions are isotropic and radii uniform up to ``radius``. Velocity components
    are uniform within ``sigma_v``.

    Parameters
    ----------
    n : :obj:`int`
        The number of particles.

    centre : :obj:`float`
        The centre coordinate (comoving Mpc), applied to each axis.

    vcentre : :obj:`float`
        The centre velocity (km/s), applied to each axis.

    radius : :obj:`float`
        The halo radius (comoving Mpc).

    sigma_v : :obj:`float`
        The maximum speed along each axis (km/s).

    Returns
    -------
    :obj:`tuple`
        Positions (comoving Mpc) and velocities (km/s), each with shape ``(n, 3)``.
    """
    phi = np.random.rand(n) * 2 * np.pi
    theta = np.arccos(np.random.rand(n) * 2 - 1)
    r = np.random.rand(n, 1) * radius
    positions = centre + r * np.column_stack(
        (np.cos(phi) * np.sin(theta), np.sin(phi) * np.sin(theta), np.cos(theta))
    )
    velocities = vcentre + (np.random.rand(n, 3) * 2 - 1) * sigma_v
    return positions, velocities


def _ensure_demo_data_directory(func: Callable) -> Callable:
    """
    Make sure demo data directory exists (decorator).

    Parameters
    ----------
    func : :obj:`Callable`
        Function to be decorated.

    Returns
    -------
    callable
        Decorated function.
    """

    def wrapper(*args: tuple, **kwargs: dict) -> object:
        """
        Create demo data directory if it does not exist, then call wrapped function.

        Parameters
        ----------
        *args : :obj:`tuple`
            Arguments for wrapped function.

        **kwargs : :obj:`dict`
            Keyword arguments for wrapped function.
        """
        using_demo_data_dirs: list[Path] = []
        for arg in args:
            if isinstance(arg, Path):
                using_demo_data_dirs.append(arg.parent)
        for val in kwargs.values():
            if isinstance(val, Path):
                using_demo_data_dirs.append(val.parent)
        for dd in using_demo_data_dirs:
            dd.mkdir(exist_ok=True)
        return func(*args, **kwargs)

    return wrapper


class WebExamples(object):
    """
    Fetch example data from the web storage on demand.

    An instantiated helper is available using
    ``from swiftgalaxy.demo_data import web_examples``. The available examples are
    then:

    ::

        web_examples.snapshot
        web_examples.velociraptor
        web_examples.caesar
        web_examples.soap
        web_examples.virtual_snapshot

    Examples
    --------
    For usage examples see :doc:`/demonstration_data/index`.
    """

    webstorage_location = (
        "https://virgodb.cosma.dur.ac.uk/swift-webstorage/IOExamples/sg_ci_04_2026/"
    )
    # Each example can require one or more files. We store a list of these, and also
    # the string that will be returned by the function for a user-friendly interface.
    available_examples = {
        "snapshot": {"handle": "EagleSingle.hdf5", "files": ("EagleSingle.hdf5",)},
        "soap": {"handle": "SOAPEagleSingle.hdf5", "files": ("SOAPEagleSingle.hdf5",)},
        "virtual_snapshot": {
            "handle": "EagleSingleVirtual.hdf5",
            "files": ("EagleSingleVirtual.hdf5", "membership_0000.0.hdf5"),
        },
        "caesar": {
            "handle": "CaesarEagleSingle.hdf5",
            "files": ("CaesarEagleSingle.hdf5",),
        },
        "velociraptor": {
            "handle": "VelociraptorEagleSingle",
            "files": (
                "VelociraptorEagleSingle.properties",
                "VelociraptorEagleSingle.catalog_particles",
                "VelociraptorEagleSingle.catalog_particles.unbound",
                "VelociraptorEagleSingle.catalog_parttypes",
                "VelociraptorEagleSingle.catalog_parttypes.unbound",
                "VelociraptorEagleSingle.catalog_groups",
            ),
        },
    }
    _demo_data_dir = _demo_data_dir  # so that we can manipulate in tests

    def __init__(self) -> None:
        return

    def __str__(self) -> str:
        """
        Return a string listing available example data.

        Returns
        -------
        :obj:`str`
            The list of available example data.
        """
        return f"Available examples: {', '.join(self.available_examples.keys())}."

    @_ensure_demo_data_directory
    def _get_webdata_if_not_present(self, file_location: Path) -> None:
        """
        Retrieve a file from the web store.

        Parameters
        ----------
        file_location : :class:`~pathlib._local.Path`
            Location of the file to fetch from the web store.
        """
        if file_location.exists():
            return

        import requests
        from requests.exceptions import HTTPError

        try:
            from tqdm.auto import tqdm
        except ImportError:  # pragma: no cover
            show_progressbar = False
        else:
            show_progressbar = True

        url = f"{self.webstorage_location}{file_location.name}"
        with requests.get(url, stream=True) as r:
            r.raise_for_status()
            total_size_in_bytes = int(r.headers.get("content-length", 0))
            chunk_size = 8192
            try:
                with open(file_location, "wb") as f:
                    if show_progressbar:  # pragma: no branch
                        progressbar = tqdm(
                            total=total_size_in_bytes,
                            unit="iB",
                            unit_scale=True,
                            leave=False,
                        )
                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if show_progressbar:  # pragma: no branch
                            progressbar.update(len(chunk))
                        f.write(chunk)
                    if show_progressbar:  # pragma: no branch
                        progressbar.close()
            except HTTPError:  # pragma: no cover
                Path(file_location).unlink(
                    missing_ok=True
                )  # (if) it wrote an empty file, kill it
                raise

    def __getattr__(self, attr: str) -> Path:
        """
        Get the needed file(s) and return the path to the requested example file.

        First checks if the attribute is in the list of available examples.

        Getting a virtual file for example would get the virtual file itself and the files
        that it links to, then return the path to the virtual file.

        Parameters
        ----------
        attr : :obj:`str`
            The name of the example to retrieve.

        Returns
        -------
        :class:`~pathlib._local.Path`
            The path to the requested example file (that was downloaded if needed).
        """
        if attr in self.available_examples:
            files_required = self.available_examples[attr]["files"]
            for file_required in files_required:
                self._get_webdata_if_not_present(self._demo_data_dir / file_required)
            return self._demo_data_dir / str(self.available_examples[attr]["handle"])
        else:
            raise AttributeError(f"WebExamples attribute {attr} not found.")

    def remove(self) -> None:
        """
        Remove all downloaded example files.

        Also removes the example data directory, if it is empty after the files have been
        removed.
        """
        for example_dict in self.available_examples.values():
            filenames = example_dict["files"]
            for filename in filenames:
                (self._demo_data_dir / filename).unlink(missing_ok=True)
        try:
            self._demo_data_dir.rmdir()
        except OSError:
            # it wasn't empty, doesn't exist or is not a directory by the time we got here
            pass
        return


web_examples = WebExamples()


class GeneratedExamples(object):
    """
    Helper class to generate example data on demand.

    An instantiated helper is available using
    ``from swiftgalaxy.demo_data import generated_examples``. The available examples are
    then:

    ::

        generated_examples.snapshot
        generated_examples.velociraptor
        generated_examples.caesar
        generated_examples.soap
        generated_examples.virtual_snapshot

    Examples
    --------
    For usage examples see :doc:`/demonstration_data/index`.
    """

    available_examples = (
        "snapshot",
        "velociraptor",
        "caesar",
        "soap",
        "virtual_snapshot",
    )
    _demo_data_dir = _demo_data_dir  # so that we can manipulate in tests

    def __init__(self) -> None:
        return

    def __str__(self) -> str:
        """
        Return a string listing available example data.

        Returns
        -------
        :obj:`str`
            The list of available example data.
        """
        return f"Available examples: {', '.join(self.available_examples)}."

    def __getattr__(self, attr: str) -> Path:
        """
        Create the needed file(s) and return the path to the requested example file.

        First checks if the attribute is in the list of available examples.

        Creating a virtual file for example would create the virtual file itself and the
        files that it links to, then return the path to the virtual file.

        Parameters
        ----------
        attr : :obj:`str`
            The name of the example to retrieve.

        Returns
        -------
        :class:`~pathlib._local.Path`
            The path to the requested example file.
        """
        if attr == "snapshot":
            toysnap_filename = self._demo_data_dir / _toysnap_filename.name
            _create_toysnap(snapfile=toysnap_filename, withfof=True)
            return toysnap_filename
        if attr == "velociraptor":
            toyvr_filebase = self._demo_data_dir / _toyvr_filebase.name
            _create_toyvr(filebase=toyvr_filebase)
            return toyvr_filebase
        if attr == "caesar":
            toycaesar_filename = self._demo_data_dir / _toycaesar_filename.name
            _create_toycaesar(filename=toycaesar_filename)
            return toycaesar_filename
        if attr == "soap":
            toysnap_filename = self._demo_data_dir / _toysnap_filename.name
            toysoap_filename = self._demo_data_dir / _toysoap_filename.name
            membership_filebase = (
                self._demo_data_dir / _toysoap_membership_filebase.name
            )
            toysoap_virtual_snapshot_filename = (
                self._demo_data_dir / _toysoap_virtual_snapshot_filename.name
            )
            _create_toysnap(snapfile=toysnap_filename, withfof=True)
            _create_toysoap(
                filename=toysoap_filename,
                membership_filebase=membership_filebase,
                create_membership=True,
                create_virtual_snapshot=True,
                create_virtual_snapshot_from=toysnap_filename,
                virtual_snapshot_filename=toysoap_virtual_snapshot_filename,
            )
            return toysoap_filename
        if attr == "virtual_snapshot":
            toysnap_filename = self._demo_data_dir / _toysnap_filename.name
            toysoap_filename = self._demo_data_dir / _toysoap_filename.name
            membership_filebase = (
                self._demo_data_dir / _toysoap_membership_filebase.name
            )
            toysoap_virtual_snapshot_filename = (
                self._demo_data_dir / _toysoap_virtual_snapshot_filename.name
            )
            _create_toysnap(snapfile=toysnap_filename, withfof=True)
            _create_toysoap(
                filename=toysoap_filename,
                membership_filebase=membership_filebase,
                create_membership=True,
                create_virtual_snapshot=True,
                create_virtual_snapshot_from=toysnap_filename,
                virtual_snapshot_filename=toysoap_virtual_snapshot_filename,
            )
            return toysoap_virtual_snapshot_filename
        else:
            raise AttributeError(f"GeneratedExamples attribute {attr} not found.")

    def remove(self) -> None:
        """
        Remove all generated example files.

        Also removes the example data directory, if it is empty after the files have been
        removed.
        """
        _remove_toysnap(snapfile=self._demo_data_dir / _toysnap_filename.name)
        _remove_toyvr(filebase=self._demo_data_dir / _toyvr_filebase.name)
        _remove_toycaesar(filename=self._demo_data_dir / _toycaesar_filename.name)
        _remove_toysoap(
            filename=self._demo_data_dir / _toysoap_filename.name,
            membership_filebase=self._demo_data_dir / _toysoap_membership_filebase.name,
            virtual_snapshot_filename=self._demo_data_dir
            / _toysoap_virtual_snapshot_filename.name,
        )
        try:
            self._demo_data_dir.rmdir()
        except OSError:
            # it wasn't empty, doesn't exist or is not a directory by the time we got here
            pass
        return


generated_examples = GeneratedExamples()


class ToyHF(_HaloCatalogue):
    """
    Minimalist halo catalogue class for use with :class:`~swiftgalaxy.reader.SWIFTGalaxy`.

    Parameters
    ----------
    snapfile : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toysnap.hdf5"``
        The snapshot filename.

    index : :obj:`int` or :obj:`list`, default: ``0``
        The index (position in the catalogue) of the target galaxy.

    extra_mask : :obj:`str` or :class:`~swiftgalaxy.masks.MaskCollection` (optional), \
    default: ``"bound_only"``
        The "extra" mask to apply to data when it is read (extra in the sense of in
        addition to the spatial mask applied by the
        :class:`~swiftgalaxy.reader.SWIFTGalaxy`).
    """

    _index_attr = "_index"

    def __init__(
        self,
        snapfile: Union[str, Path] = _toysnap_filename,
        index: Union[int, List[int]] = 0,
        extra_mask: Optional[str] = "bound_only",
    ) -> None:
        self.snapfile = snapfile
        if isinstance(index, Sequence):
            assert set(index) <= {0, 1}  # only 0 and 1 can be in the list of indices
        else:
            assert index in {0, 1}
        self._index = index
        super().__init__(extra_mask=extra_mask)
        return

    def _load(self) -> None:
        """Any non-trivial i/o operations needed at initialization go here."""
        return

    @property
    def index(self) -> Optional[Union[int, list[int]]]:
        """
        Get the position in the catalogue of the target galaxy.

        Returns
        -------
        :obj:`int`
            The position in the catalogue of the target galaxy.
        """
        return self._mask_index

    def _generate_spatial_mask(self, snapshot_filename: str) -> SWIFTMask:
        """
        Evaluate the spatial mask for the target galaxy.

        Parameters
        ----------
        snapshot_filename : :obj:`str`
            Name of the snapshot file to be masked.

        Returns
        -------
        swiftsimio.masks.SWIFTMask
            The spatial mask.
        """
        if self.index == 0:
            spatial_mask = (
                [
                    [
                        _centre_1 - _toyhf_mask_half_width,
                        _centre_1 + _toyhf_mask_half_width,
                    ]
                ]
                * 3
                * u.Mpc
                * _a.comoving
            )
        else:  # self.index == 1
            spatial_mask = (
                [
                    [
                        _centre_2 - _toyhf_mask_half_width,
                        _centre_2 + _toyhf_mask_half_width,
                    ]
                ]
                * 3
                * u.Mpc
                * _a.comoving
            )
        swift_mask = swiftsimio.mask(self.snapfile)
        swift_mask.constrain_spatial(spatial_mask)
        return swift_mask

    def _generate_bound_only_mask(
        self,
        sg: SWIFTGalaxy,
        mask_loaded: bool = True,
        load_masked: bool = False,
    ) -> MaskCollection:
        """
        Evaluate the extra mask selecting particles belonging to the target galaxy.

        This should be applied after the spatial mask.

        Parameters
        ----------
        sg : :class:`~swiftgalaxy.reader.SWIFTGalaxy`
            The :class:`~swiftgalaxy.reader.SWIFTGalaxy` for which the mask is being
            evaluated.

        mask_loaded : :obj:`bool`
            Whether to mask any data loaded while creating the mask. The iterator wants to
            switch this off.

        load_masked : :obj:`bool`
            If ``True``, any data loaded to evaluate the mask are loaded in their masked
            state, otherwise masking is bypassed during loading.

        Returns
        -------
        :class:`~swiftgalaxy.masks.MaskCollection`
            The extra mask.
        """

        def generate_lazy_mask(group_name: str) -> LazyMask:
            """
            Generate a function that evaluates a mask for bound particles.

            This is for particles of a specified particle type.

            Parameters
            ----------
            group_name : :obj:`str`
                The particle type to evaluate a mask for.

            Returns
            -------
            Callable
                The generated function that evaluates a mask.
            """

            def lazy_mask() -> Union[NDArray, slice, EllipsisType]:
                """
                "Evaluate" a mask that selects bound particles.

                This function must optionally mask the data (``particle_ids``) that it
                has loaded.

                Returns
                -------
                :class:`~numpy.ndarray`, :obj:`slice` or :obj:`Ellipsis`
                    The mask that selects bound particles.
                """
                assert isinstance(self._mask_index, int)  # placate mypy
                ptype_by_name = {
                    name: pt for pt, name in _present_particle_types.items()
                }
                if group_name not in ptype_by_name:
                    raise ValueError("Unknown particle type.")
                bound_ids = _id_range(ptype_by_name[group_name], self._mask_index)
                if load_masked:
                    particle_ids = getattr(
                        getattr(sg, group_name), sg.id_particle_dataset_name
                    )
                else:
                    particle_ids = getattr(
                        getattr(sg, group_name)._particle_dataset,
                        sg.id_particle_dataset_name,
                    )
                mask = np.isin(
                    particle_ids.to_physical_value(u.dimensionless),
                    bound_ids,
                )
                if mask_loaded:
                    # mask the particle_ids
                    setattr(
                        getattr(sg, group_name)._particle_dataset,
                        f"_{sg.id_particle_dataset_name}",
                        getattr(
                            getattr(sg, group_name)._particle_dataset,
                            f"_{sg.id_particle_dataset_name}",
                        )[mask],
                    )
                assert (
                    isinstance(mask, np.ndarray)
                    or isinstance(mask, slice)
                    or (mask is Ellipsis)
                )  # placate mypy
                return mask

            return LazyMask(mask_function=lazy_mask)

        return MaskCollection(
            **{
                group_name: generate_lazy_mask(group_name)
                for group_name in sg.metadata.present_group_names
            }
        )

    @property
    def centre(self) -> cosmo_array:
        """
        Get the coordinate centre of the target galaxy.

        Returns
        -------
        :class:`~swiftsimio.objects.cosmo_array`
            The coordinate centre of the target galaxy.
        """
        if self.index == 0:
            return [_centre_1, _centre_1, _centre_1] * u.Mpc * _a.comoving
        else:  # self.index == 1
            return [_centre_2, _centre_2, _centre_2] * u.Mpc * _a.comoving

    @property
    def velocity_centre(self) -> cosmo_array:
        """
        Get the velocity centre of the target galaxy.

        Returns
        -------
        :class:`~swiftsimio.objects.cosmo_array`
            The velocity centre of the target galaxy.
        """
        if self.index == 0:
            return [_vcentre_1, _vcentre_1, _vcentre_1] * u.km / u.s * _a.comoving**0
        else:  # self.index == 1
            return [_vcentre_2, _vcentre_2, _vcentre_2] * u.km / u.s * _a.comoving**0

    @property
    def _region_centre(self) -> cosmo_array:
        """
        Get the centre of the bounding box that defines the spatial mask.

        Returns
        -------
        :class:`~swiftsimio.objects.cosmo_array`
            The bounding box centre.
        """
        return (
            [[_centre_1, _centre_1, _centre_1], [_centre_2, _centre_2, _centre_2]]
            * u.Mpc
            * _a.comoving
        )[(self.index,)]

    @property
    def _region_aperture(self) -> cosmo_array:
        """
        Get the half-side length of the bounding box that defines the spatial.

        Returns
        -------
        :class:`~swiftsimio.objects.cosmo_array`
            The half-length of the bounding box used to construct the spatial mask.
        """
        return ([_toyhf_aperture] * 2 * u.Mpc * _a.comoving)[(self.index,)]


@_ensure_demo_data_directory
def _create_toysnap(
    snapfile: Union[str, Path] = _toysnap_filename,
    alt_coord_name: Optional[str] = None,
    alt_vel_name: Optional[str] = None,
    alt_id_name: Optional[str] = None,
    withfof: bool = False,
) -> None:
    """
    Create a sample 'snapshot file' dataset containing 2 galaxies.

    Also contains a 'background' of unassigned particles.

    The data are created entirely "by hand" by drawing from random distributions (uniform,
    exponential disk, etc.). They are not the result of any actual simulation. Their
    purpose is to illustrate :mod:`swiftgalaxy` use by providing files with formats
    identical to actual SWIFT snapshot files without the need for additional downloads.

    Parameters
    ----------
    snapfile : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toysnap.hdf5"``
        Filename for snapshot file.

    alt_coord_name : :obj:`str`, default: ``None``
        Intended for continuous integration testing purposes. Create additional
        coordinate-like data arrays with this name.

    alt_vel_name : :obj:`str`, default: ``None``
        Intended for continuous integration testing purposes. Create additional
        velocity-like data arrays with this name.

    alt_id_name : :obj:`str`, default: ``None``
        Intended for continuous integration testing purposes. Create additional
        particle ID-like data arrays with this name.

    withfof : :obj:`bool`, default: ``False``
        If ``True``, include friends-of-friends (FOF) group identifiers for each
        particle.
    """
    if Path(snapfile).is_file():
        return

    sd = Writer(
        unit_system=cosmo_units,
        boxsize=np.ones(3) * _boxsize,
        scale_factor=_scale_factor,
    )

    # Insert a uniform gas background plus two galaxy discs
    bg_xyz, bg_vxyz = _background(_n_g_b)
    g1_xyz, g1_vxyz = _disc(_n_g_1, _centre_1, _vcentre_1, **_gas_disc)
    g2_xyz, g2_vxyz = _disc(_n_g_2, _centre_2, _vcentre_2, **_gas_disc)
    getattr(sd, _present_particle_types[0]).particle_ids = _id_offset[0] + np.arange(
        _n_g_all
    )
    getattr(sd, _present_particle_types[0]).coordinates = (
        _with_background(0, bg_xyz, g1_xyz, g2_xyz) * u.Mpc * sd.a.comoving
    )
    getattr(sd, _present_particle_types[0]).velocities = (
        _with_background(0, bg_vxyz, g1_vxyz, g2_vxyz) * (u.km / u.s) * sd.a.comoving**0
    )
    getattr(sd, _present_particle_types[0]).masses = (
        np.ones(_n_g_all, dtype=float) * _m_g
    )
    # physical internal energy 3/2 k_B T / (mu m_p), stored comoving (a^2 times)
    getattr(sd, _present_particle_types[0]).internal_energy = (
        (
            _with_background(0, _T_g_background, _T_g_galaxy, _T_g_galaxy)
            * u.K
            * 1.5
            * u.kb
            / (_mu * u.mp)
        ).to_value(u.km**2 / u.s**2)
        * _scale_factor**2
        * (u.km**2 / u.s**2)
        * sd.a.comoving**-2
    )
    getattr(sd, _present_particle_types[0]).generate_smoothing_lengths()

    # Insert a uniform DM background plus two galaxy halos
    bg_xyz, bg_vxyz = _background(_n_dm_b)
    g1_xyz, g1_vxyz = _sphere(_n_dm_1, _centre_1, _vcentre_1, **_dm_halo)
    g2_xyz, g2_vxyz = _sphere(_n_dm_2, _centre_2, _vcentre_2, **_dm_halo)
    getattr(sd, _present_particle_types[1]).particle_ids = _id_offset[1] + np.arange(
        _n_dm_all
    )
    getattr(sd, _present_particle_types[1]).coordinates = (
        _with_background(1, bg_xyz, g1_xyz, g2_xyz) * u.Mpc * sd.a.comoving
    )
    getattr(sd, _present_particle_types[1]).velocities = (
        _with_background(1, bg_vxyz, g1_vxyz, g2_vxyz) * (u.km / u.s) * sd.a.comoving**0
    )
    getattr(sd, _present_particle_types[1]).masses = (
        np.ones(_n_dm_all, dtype=float) * _m_dm
    )

    # Insert two galaxy stellar discs (no background)
    g1_xyz, g1_vxyz = _disc(_n_s_1, _centre_1, _vcentre_1, **_star_disc)
    g2_xyz, g2_vxyz = _disc(_n_s_2, _centre_2, _vcentre_2, **_star_disc)
    getattr(sd, _present_particle_types[4]).particle_ids = _id_offset[4] + np.arange(
        _n_s_all
    )
    getattr(sd, _present_particle_types[4]).coordinates = (
        _with_background(4, 0, g1_xyz, g2_xyz) * u.Mpc * sd.a.comoving
    )
    getattr(sd, _present_particle_types[4]).velocities = (
        _with_background(4, 0, g1_vxyz, g2_vxyz) * (u.km / u.s) * sd.a.comoving**0
    )
    getattr(sd, _present_particle_types[4]).masses = (
        np.ones(_n_s_1 + _n_s_2, dtype=float) * _m_s
    )
    getattr(sd, _present_particle_types[4]).generate_smoothing_lengths()

    # Insert a black hole in two galaxies
    getattr(sd, _present_particle_types[5]).particle_ids = _id_offset[5] + np.arange(
        _n_bh_all
    )
    getattr(sd, _present_particle_types[5]).coordinates = (
        _with_background(
            5,
            0,
            np.full((1, 3), _centre_1 - _bh_offset),
            np.full((1, 3), _centre_2 - _bh_offset),
        )
        * u.Mpc
        * sd.a.comoving
    )
    getattr(sd, _present_particle_types[5]).velocities = (
        _with_background(5, 0, np.full((1, 3), _vcentre_1), np.full((1, 3), _vcentre_2))
        * (u.km / u.s)
        * sd.a.comoving**0
    )
    getattr(sd, _present_particle_types[5]).masses = (
        np.ones(_n_bh_1 + _n_bh_2, dtype=float) * _m_bh
    )

    sd.write(snapfile)

    with h5py.File(snapfile, "r+") as f:
        # complete the header written by swiftsimio to match SWIFT snapshots (which
        # have 7 particle types)
        n_types = 7
        num_part = np.array(
            [
                sum(_n_by_ptype[ptype]) if ptype in _present_particle_types else 0
                for ptype in range(n_types)
            ]
        )
        f["Header"].attrs.update(
            {
                "CanHaveTypes": (num_part > 0).astype(np.int32),
                "Code": np.bytes_("SWIFT"),
                "Dimension": np.array([3], dtype=np.int32),
                "Flag_Entropy_ICs": np.zeros(n_types, dtype=np.uint32),
                "InitialMassTable": np.zeros(n_types),
                "MassTable": np.zeros(n_types),  # masses are stored per particle
                "NumFilesPerSnapshot": np.array([1], dtype=np.int32),
                "NumPartTypes": np.array([n_types], dtype=np.int32),
                "NumPart_ThisFile": num_part,
                "NumPart_Total": num_part.astype(np.uint32),
                "NumPart_Total_HighWord": np.zeros(n_types, dtype=np.uint32),
                "OutputType": np.bytes_("FullVolume"),
                "Redshift": np.array([_redshift]),
                "RunName": np.bytes_("swiftgalaxy-test"),
                "Scale-factor": np.array([_scale_factor]),
                "SelectOutput": np.bytes_("Default"),
                "Shift": np.zeros(3),
                "SnapshotDate": np.bytes_("00:00:00 1900-01-01 GMT"),
                "System": np.bytes_("swiftgalaxy-test"),
                "ThisFile": np.array([0], dtype=np.int32),
                # age of the Universe, in internal units
                "Time": np.array([_age.to_value(u.s) / _unit_cgs["U_t"]]),
                "TotalNumberOfParticles": num_part,
                "Virtual": np.array([0], dtype=np.int32),
            }
        )
        f.create_group("Cosmology").attrs.update(_swift_cosmology_attrs())
        f.create_group("Code").attrs.update(
            {
                "Code": np.bytes_("SWIFT"),
                "Code Version": np.bytes_("undefined"),
                "Git Branch": np.bytes_("undefined"),
                "Git Date": np.bytes_("undefined"),
                "Git Revision": np.bytes_("undefined"),
                "RandomSeed": np.array([0], dtype=np.int32),
            }
        )
        f.create_group("InternalCodeUnits").attrs.update(_swift_units_attrs())
        pcg = f.create_group("PhysicalConstants")
        pcg.attrs["Constants choice"] = np.bytes_("SWIFT defaults (PDG 2019)")
        pcg.create_group("CGS").attrs.update(_physical_constants_attrs())
        pcg.create_group("InternalUnits").attrs.update(
            _physical_constants_attrs(internal=True)
        )
        g = f.create_group("Cells")
        g.create_dataset("Centres", data=_cell_min + _cell_size / 2)
        cg = g.create_group("Counts")
        fg = g.create_group("Files")
        bbming = g.create_group("MinPositions")
        bbmaxg = g.create_group("MaxPositions")
        og = g.create_group("OffsetsInFile")
        for ptype, name in _present_particle_types.items():
            counts = _cell_counts(getattr(sd, name).coordinates)
            cg.create_dataset(f"PartType{ptype}", data=counts)
            og.create_dataset(f"PartType{ptype}", data=np.array([0, counts[0]]))
            fg.create_dataset(f"PartType{ptype}", data=np.array([0, 0], dtype=int))
            bbming.create_dataset(f"PartType{ptype}", data=_cell_min.astype(int))
            bbmaxg.create_dataset(
                f"PartType{ptype}", data=(_cell_min + _cell_size).astype(int)
            )
        mdg = g.create_group("Meta-data")
        mdg.attrs["dimension"] = _cell_dimension[np.newaxis]
        mdg.attrs["nr_cells"] = np.array([np.prod(_cell_dimension)])
        mdg.attrs["size"] = _cell_size.astype(int)
        hsg = f.create_group("HydroScheme")
        hsg.attrs["Adiabatic index"] = 5.0 / 3.0
        hsg.attrs["Kernel function"] = np.bytes_("Quartic spline (M5)")

        for pt in (0, 1, 4, 5):
            g = f[f"PartType{pt}"]
            g["ExtraCoordinates"] = g["Coordinates"]
            g["ExtraVelocities"] = g["Velocities"]
            if alt_id_name is not None:
                g[alt_id_name] = g["ParticleIDs"]
                del g["ParticleIDs"]
            if alt_coord_name is not None:
                g[alt_coord_name] = g["Coordinates"]
                del g["Coordinates"]
            if alt_vel_name is not None:
                g[alt_vel_name] = g["Velocities"]
                del g["Velocities"]

        ssg = f.create_group("SubgridScheme")
        ncg = ssg.create_group("NamedColumns")
        ncg.create_dataset(
            "HydrogenIonizationFractions",
            data=np.array([b"Neutral", b"Ionized"], dtype="|S32"),
        )
        g = f["PartType0"]
        f_neutral = np.random.rand(_n_g_all)
        f_ion = 1 - f_neutral
        hifd = g.create_dataset(
            "HydrogenIonizationFractions",
            data=np.array([f_neutral, f_ion], dtype=float).T,
        )
        hifd.attrs.update(_swift_unit_attrs())
        mHI_g = (
            np.ones(_n_g_all, dtype=float) * 0.7 * _m_g * f_neutral / 1e10
        )  # 1e10 Msun
        mhid = g.create_dataset("AtomicHydrogenMasses", data=mHI_g, dtype=float)
        mhid.attrs.update(_swift_unit_attrs(U_M=1))
        T_g = _with_background(0, _T_g_background, _T_g_galaxy, _T_g_galaxy)
        td = g.create_dataset("Temperatures", data=T_g, dtype=float)
        td.attrs.update(_swift_unit_attrs(U_T=1))

        if withfof:
            for ptype in _present_particle_types:
                f[f"PartType{ptype}"].create_dataset(
                    "FOFGroupIDs",
                    data=_with_background(ptype, _fof_id_none, *_fof_ids),
                    dtype=int,
                )
                f[f"PartType{ptype}/FOFGroupIDs"].attrs.update(_swift_unit_attrs())

        aliases = {
            alt_coord_name: "Coordinates",
            alt_vel_name: "Velocities",
            alt_id_name: "ParticleIDs",
        }
        for ptype in _present_particle_types:
            f[f"PartType{ptype}"].attrs.update(
                {
                    "NumberOfFields": np.array(
                        [len(f[f"PartType{ptype}"])], dtype=np.int32
                    ),
                    "NumberOfParticles": np.array([sum(_n_by_ptype[ptype])]),
                    "TotalNumberOfParticles": np.array([sum(_n_by_ptype[ptype])]),
                }
            )
            for name, ds in f[f"PartType{ptype}"].items():
                field = aliases.get(name, name)
                if field not in _swift_field_metadata:
                    continue
                description, expression = _swift_field_metadata[field]
                ds.attrs["Description"] = np.bytes_(description)
                ds.attrs["Expression for physical CGS units"] = np.bytes_(expression)
                ds.attrs.update(
                    _swift_storage_attrs(
                        stored_as_physical=field == "ParticleIDs",
                        convertible_to_comoving=field != "ParticleIDs",
                    )
                )
            f[_swift_group_aliases[ptype]] = h5py.SoftLink(f"/PartType{ptype}")

    return


def _remove_toysnap(snapfile: Union[str, Path] = _toysnap_filename) -> None:
    """
    Remove file created by :func:`~swiftgalaxy.demo_data._create_toysnap`.

    Parameters
    ----------
    snapfile : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toysnap.hdf5"``
        Filename for snapshot file.
    """
    Path(snapfile).unlink(missing_ok=True)
    return


@_ensure_demo_data_directory
def _create_toyvr(filebase: Union[str, Path] = _toyvr_filebase) -> None:
    """
    Create a sample Velociraptor catalogue containing 2 galaxies.

    These match the snapshot file created by
    :func:`~swiftgalaxy.demo_data._create_toysnap`.

    The data are created entirely "by hand". They are not the result of any actual
    simulation. Their purpose is to illustrate :mod:`swiftgalaxy` use by providing files
    with formats identical to actual Velociraptor catalogue files without the need for
    additional downloads.

    Parameters
    ----------
    filebase : :obj:`str` or :class:`~pathlib._local.Path`, default: ``"demo_data/toyvr"``
        The base name for catalogue files (several files ``base.properties``,
        ``base.catalog_groups``, etc. will be created).
    """
    if not Path(f"{filebase}.properties").is_file():
        with h5py.File(f"{filebase}.properties", "w") as f:
            f.create_group("SimulationInfo")
            f["SimulationInfo"].attrs["ScaleFactor"] = _scale_factor
            f["SimulationInfo"].attrs["Cosmological_Sim"] = 1
            for coord in "XYZ":
                f.create_dataset(
                    f"{coord}c",
                    data=np.array([_centre_1, _centre_2], dtype=float) + _centre_offset,
                )
                (
                    f.create_dataset(
                        f"{coord}cminpot",
                        data=np.array([_centre_1, _centre_2], dtype=float),
                    )
                )
                (
                    f.create_dataset(
                        f"{coord}cmbp",
                        data=np.array([_centre_1, _centre_2], dtype=float)
                        + 2 * _centre_offset,
                    )
                )
                f.create_dataset(f"{coord}c_gas", data=np.full(2, 3 * _centre_offset))
                f.create_dataset(f"{coord}c_star", data=np.full(2, 4 * _centre_offset))
                f.create_dataset(
                    f"V{coord}c",
                    data=np.array([_vcentre_1, _vcentre_2], dtype=float)
                    + _vcentre_offset,
                )
                (
                    f.create_dataset(
                        f"V{coord}cminpot",
                        data=np.array([_vcentre_1, _vcentre_2], dtype=float),
                    )
                )
                (
                    f.create_dataset(
                        f"V{coord}cmbp",
                        data=np.array([_vcentre_1, _vcentre_2], dtype=float)
                        + 2 * _vcentre_offset,
                    )
                )
                f.create_dataset(f"V{coord}c_gas", data=np.full(2, 3 * _vcentre_offset))
                f.create_dataset(
                    f"V{coord}c_star", data=np.full(2, 4 * _vcentre_offset)
                )
                for ct in ("c", "cminpot", "cmbp", "c_gas", "c_star"):
                    f[f"{coord}{ct}"].attrs["Dimension_Length"] = 1.0
                    f[f"{coord}{ct}"].attrs["Dimension_Mass"] = 0.0
                    f[f"{coord}{ct}"].attrs["Dimension_Time"] = 0.0
                    f[f"{coord}{ct}"].attrs["Dimension_Velocity"] = 0.0
                    f[f"V{coord}{ct}"].attrs["Dimension_Length"] = 0.0
                    f[f"V{coord}{ct}"].attrs["Dimension_Mass"] = 0.0
                    f[f"V{coord}{ct}"].attrs["Dimension_Time"] = 0.0
                    f[f"V{coord}{ct}"].attrs["Dimension_Velocity"] = 1.0
            f.create_group("Configuration")
            f["Configuration"].attrs["h_val"] = _h
            f["Configuration"].attrs["w_of_DE"] = _w0
            f["Configuration"].attrs["Omega_DE"] = _Om_l
            f["Configuration"].attrs["Omega_b"] = _Om_b
            f["Configuration"].attrs["Omega_m"] = _Om_m
            f["Configuration"].attrs["Period"] = _boxsize.to_comoving_value(u.Mpc)
            f.create_dataset("File_id", data=np.array([0, 0], dtype=int))
            f.create_dataset("ID", data=np.array([1, 2], dtype=int))
            f["ID"].attrs["Dimension_Length"] = 0.0
            f["ID"].attrs["Dimension_Mass"] = 0.0
            f["ID"].attrs["Dimension_Time"] = 0.0
            f["ID"].attrs["Dimension_Velocity"] = 0.0
            # pick arbitrary particle in the galaxy to be most bound
            f.create_dataset(
                "ID_mbp", data=np.array([_id_range(0, 0)[0], _id_range(0, 1)[0]])
            )
            f["ID_mbp"].attrs["Dimension_Length"] = 0.0
            f["ID_mbp"].attrs["Dimension_Mass"] = 0.0
            f["ID_mbp"].attrs["Dimension_Time"] = 0.0
            f["ID_mbp"].attrs["Dimension_Velocity"] = 0.0
            # pick arbitrary particle in the galaxy to be potential minimum
            f.create_dataset(
                "ID_minpot", data=np.array([_id_range(0, 0)[1], _id_range(0, 1)[1]])
            )
            f["ID_minpot"].attrs["Dimension_Length"] = 0.0
            f["ID_minpot"].attrs["Dimension_Mass"] = 0.0
            f["ID_minpot"].attrs["Dimension_Time"] = 0.0
            f["ID_minpot"].attrs["Dimension_Velocity"] = 0.0
            for field in (
                "Mvir",
                "Mass_200crit",
                "Mass_200mean",
                "Mass_BN98",
                "Mass_FOF",
            ):
                mass = _fof_mass if field == "Mass_FOF" else _halo_mass
                f.create_dataset(field, data=np.array(mass) / 1e10)  # 1e10 Msun
                f[field].attrs["Dimension_Length"] = 0.0
                f[field].attrs["Dimension_Mass"] = 1.0
                f[field].attrs["Dimension_Time"] = 0.0
                f[field].attrs["Dimension_Velocity"] = 0.0
            for field in ("R_200crit", "R_200mean", "R_BN98", "R_size", "Rmax", "Rvir"):
                # R_size is the extent of the halo, the others overdensity radii
                f.create_dataset(
                    field,
                    data=(
                        np.full(2, _dm_halo["radius"])
                        if field == "R_size"
                        else np.array(_halo_radius)
                    ),
                )
                f[field].attrs["Dimension_Length"] = 1.0
                f[field].attrs["Dimension_Mass"] = 0.0
                f[field].attrs["Dimension_Time"] = 0.0
                f[field].attrs["Dimension_Velocity"] = 0.0
            f.create_dataset("Num_of_files", data=np.array([1], dtype=int))
            f.create_dataset("Num_of_groups", data=np.array([2], dtype=int))
            f.create_dataset("Structuretype", data=np.array([10, 10], dtype=int))
            f["Structuretype"].attrs["Dimension_Length"] = 0.0
            f["Structuretype"].attrs["Dimension_Mass"] = 0.0
            f["Structuretype"].attrs["Dimension_Time"] = 0.0
            f["Structuretype"].attrs["Dimension_Velocity"] = 0.0
            f.create_dataset("Total_num_of_groups", data=np.array([2], dtype=int))
            # same internal units as the snapshot
            length_to_kpc = (1 * cosmo_units["length"]).to_value(u.kpc)
            mass_to_msun = (1 * cosmo_units["mass"]).to_value(u.solMass)
            velocity_to_kms = (
                1 * cosmo_units["length"] / cosmo_units["time"]
            ).to_value(u.km / u.s)
            # VELOCIraptor's own conventions, not derived from the internal units
            metallicity_to_solar = 83.33
            sfr_to_msun_per_yr = 97.78
            stellar_age_to_yr = 977813413600.0
            f.create_group("UnitInfo")
            # have not checked UnitInfo in detail
            f["UnitInfo"].attrs["Comoving_or_Physical"] = b"0"
            f["UnitInfo"].attrs["Cosmological_Sim"] = b"1"
            f["UnitInfo"].attrs["Length_unit_to_kpc"] = f"{length_to_kpc:f}".encode()
            f["UnitInfo"].attrs["Mass_unit_to_solarmass"] = f"{mass_to_msun:f}".encode()
            f["UnitInfo"].attrs["Metallicity_unit_to_solar"] = (
                f"{metallicity_to_solar:f}".encode()
            )
            f["UnitInfo"].attrs["SFR_unit_to_solarmassperyear"] = (
                f"{sfr_to_msun_per_yr:f}".encode()
            )
            f["UnitInfo"].attrs["Stellar_age_unit_to_yr"] = (
                f"{stellar_age_to_yr:f}".encode()
            )
            f["UnitInfo"].attrs["Velocity_unit_to_kms"] = (
                f"{velocity_to_kms:f}".encode()
            )
            f.attrs["Comoving_or_Physical"] = 0
            f.attrs["Cosmological_Sim"] = 1
            f.attrs["Length_unit_to_kpc"] = length_to_kpc
            f.attrs["Mass_unit_to_solarmass"] = mass_to_msun
            f.attrs["Metallicity_unit_to_solar"] = metallicity_to_solar
            f.attrs["Period"] = _boxsize.to_comoving_value(u.Mpc)
            f.attrs["SFR_unit_to_solarmassperyear"] = sfr_to_msun_per_yr
            f.attrs["Stellar_age_unit_to_yr"] = stellar_age_to_yr
            f.attrs["Time"] = _scale_factor  # VELOCIraptor stores a as "Time"
            f.attrs["Velocity_to_kms"] = velocity_to_kms
            f.create_dataset("hostHaloID", data=np.array([-1, -1], dtype=int))
            f["hostHaloID"].attrs["Dimension_Length"] = 0.0
            f["hostHaloID"].attrs["Dimension_Mass"] = 0.0
            f["hostHaloID"].attrs["Dimension_Time"] = 0.0
            f["hostHaloID"].attrs["Dimension_Velocity"] = 0.0
            f.create_dataset("n_bh", data=np.array([_n_bh_1, _n_bh_2], dtype=int))
            f.create_dataset("n_gas", data=np.array([_n_g_1, _n_g_2], dtype=int))
            f.create_dataset("n_star", data=np.array([_n_s_1, _n_s_2], dtype=int))
            f.create_dataset(
                "npart",
                data=np.array(
                    [
                        _n_g_1 + _n_dm_1 + _n_s_1 + _n_bh_1,
                        _n_g_2 + _n_dm_2 + _n_s_2 + _n_bh_2,
                    ],
                    dtype=int,
                ),
            )
            for pt in ("_bh", "_gas", "_star", "part"):
                f[f"n{pt}"].attrs["Dimension_Length"] = 0.0
                f[f"n{pt}"].attrs["Dimension_Mass"] = 0.0
                f[f"n{pt}"].attrs["Dimension_Time"] = 0.0
                f[f"n{pt}"].attrs["Dimension_Velocity"] = 0.0
            f.create_dataset("numSubStruct", data=np.array([0, 0], dtype=int))
            f["numSubStruct"].attrs["Dimension_Length"] = 0.0
            f["numSubStruct"].attrs["Dimension_Mass"] = 0.0
            f["numSubStruct"].attrs["Dimension_Time"] = 0.0
            f["numSubStruct"].attrs["Dimension_Velocity"] = 0.0
    if not Path(f"{filebase}.catalog_groups").is_file():
        with h5py.File(f"{filebase}.catalog_groups", "w") as f:
            f.create_dataset("File_id", data=np.array([0, 0], dtype=int))
            f.create_dataset(
                "Group_Size",
                data=np.array(
                    [
                        _n_g_all // 2 + _n_dm_all // 2 + _n_s_1 + _n_bh_1,
                        _n_g_all // 2 + _n_dm_all // 2 + _n_s_2 + _n_bh_2,
                    ],
                    dtype=int,
                ),
            )
            f.create_dataset("Num_of_files", data=np.array([1], dtype=int))
            f.create_dataset("Num_of_groups", data=np.array([2], dtype=int))
            f.create_dataset(
                "Number_of_substructures_in_halo", data=np.array([0, 0], dtype=int)
            )
            f.create_dataset(
                "Offset",
                data=np.array([0, _n_g_1 + _n_dm_1 + _n_s_1 + _n_bh_1], dtype=int),
            )
            f.create_dataset(
                "Offset_unbound",
                data=np.array([0, _n_g_b // 2 + _n_dm_b // 2], dtype=int),
            )
            f.create_dataset("Parent_halo_ID", data=np.array([-1, -1], dtype=int))
            f.create_dataset("Total_num_of_groups", data=np.array([2], dtype=int))
    if not Path(f"{filebase}.catalog_particles").is_file():
        with h5py.File(f"{filebase}.catalog_particles", "w") as f:
            f.create_dataset("File_id", data=np.array([0], dtype=int))
            f.create_dataset("Num_of_files", data=np.array([1], dtype=int))
            f.create_dataset(
                "Num_of_particles_in_groups",
                data=np.array(
                    [
                        _n_g_1 + _n_dm_1 + _n_s_1 + _n_bh_1,
                        _n_g_2 + _n_dm_2 + _n_s_2 + _n_bh_2,
                    ],
                    dtype=int,
                ),
            )
            f.create_dataset(
                "Particle_IDs",
                # all particle types of group 1, then all of group 2
                data=np.concatenate(
                    [
                        _id_range(ptype, index)
                        for index in (0, 1)
                        for ptype in _present_particle_types
                    ]
                ),
            )
            f.create_dataset(
                "Total_num_of_particles_in_all_groups",
                data=np.array(
                    [
                        _n_g_1
                        + _n_g_2
                        + _n_dm_1
                        + _n_dm_2
                        + _n_s_1
                        + _n_s_2
                        + _n_bh_1
                        + _n_bh_2
                    ],
                    dtype=int,
                ),
            )
    if not Path(f"{filebase}.catalog_particles.unbound").is_file():
        with h5py.File(f"{filebase}.catalog_particles.unbound", "w") as f:
            f.create_dataset("File_id", data=np.array([0], dtype=int))
            f.create_dataset("Num_of_files", data=np.array([1], dtype=int))
            f.create_dataset(
                "Num_of_particles_in_groups",
                data=np.array([_n_g_b // 2 + _n_dm_b // 2, _n_g_b // 2 + _n_dm_b // 2]),
            )
            f.create_dataset(
                "Particle_IDs",
                data=np.concatenate(
                    [_id_range(ptype, None) for ptype in _present_particle_types]
                ),
            )
            f.create_dataset(
                "Total_num_of_particles_in_all_groups",
                data=np.array([_n_g_b + _n_dm_b], dtype=int),
            )
    if not Path(f"{filebase}.catalog_parttypes").is_file():
        with h5py.File(f"{filebase}.catalog_parttypes", "w") as f:
            f.create_dataset("File_id", data=np.array([0], dtype=int))
            f.create_dataset("Num_of_files", data=np.array([1], dtype=int))
            f.create_dataset(
                "Num_of_particles_in_groups",
                data=np.array(
                    [
                        _n_g_1 + _n_dm_1 + _n_s_1 + _n_bh_1,
                        _n_g_2 + _n_dm_2 + _n_s_2 + _n_bh_2,
                    ],
                    dtype=int,
                ),
            )
            f.create_dataset(
                "Particle_types",
                data=np.concatenate(
                    (
                        0 * np.ones(_n_g_1, dtype=int),
                        1 * np.ones(_n_dm_1, dtype=int),
                        4 * np.ones(_n_s_1, dtype=int),
                        5 * np.ones(_n_bh_1, dtype=int),
                        0 * np.ones(_n_g_2, dtype=int),
                        1 * np.ones(_n_dm_2, dtype=int),
                        4 * np.ones(_n_s_2, dtype=int),
                        5 * np.ones(_n_bh_2, dtype=int),
                    )
                ),
            )
            f.create_dataset(
                "Total_num_of_particles_in_all_groups",
                data=np.array(
                    [
                        _n_g_1
                        + _n_dm_1
                        + _n_s_1
                        + _n_bh_1
                        + _n_g_2
                        + _n_dm_2
                        + _n_s_2
                        + _n_bh_2
                    ],
                    dtype=int,
                ),
            )
    if not Path(f"{filebase}.catalog_parttypes.unbound").is_file():
        with h5py.File(f"{filebase}.catalog_parttypes.unbound", "w") as f:
            f.create_dataset("File_id", data=np.array([0], dtype=int))
            f.create_dataset("Num_of_files", data=np.array([1], dtype=int))
            f.create_dataset(
                "Num_of_particles_in_groups",
                data=np.array(
                    [_n_g_b // 2 + _n_dm_b // 2, _n_g_b // 2 + _n_dm_b // 2], dtype=int
                ),
            )
            f.create_dataset(
                "Particle_types",
                data=np.concatenate(
                    (0 * np.ones(_n_g_b, dtype=int), 1 * np.ones(_n_dm_b, dtype=int))
                ),
            )
            f.create_dataset(
                "Total_num_of_particles_in_all_groups",
                data=np.array([_n_g_b + _n_dm_b], dtype=int),
            )
    return


def _remove_toyvr(filebase: Union[str, Path] = _toyvr_filebase) -> None:
    """
    Remove files created by :func:`~swiftgalaxy.demo_data._create_toyvr`.

    Parameters
    ----------
    filebase : :obj:`str` or :class:`~pathlib._local.Path`, default: ``"demo_data/toyvr"``
        The base name for catalogue files (several files ``base.properties``,
        ``base.catalog_groups``, etc. will be removed).
    """
    files_to_remove = (
        f"{filebase}.properties",
        f"{filebase}.catalog_groups",
        f"{filebase}.catalog_particles",
        f"{filebase}.catalog_particles.unbound",
        f"{filebase}.catalog_parttypes",
        f"{filebase}.catalog_parttypes.unbound",
    )
    for file_to_remove in files_to_remove:
        Path(file_to_remove).unlink(missing_ok=True)
    return


@_ensure_demo_data_directory
def _create_toycaesar(
    filename: Union[str, Path] = _toycaesar_filename,
    include_glist: bool = True,
    include_dmlist: bool = True,
    include_slist: bool = True,
    include_bhlist: bool = True,
) -> None:
    """
    Create a sample Caesar catalogue containing 2 galaxies.

    These match the snapshot file created by
    :func:`~swiftgalaxy.demo_data._create_toysnap`.

    The data are created entirely "by hand". They are not the result of any actual
    simulation. Their purpose is to illustrate :mod:`swiftgalaxy` use by providing files
    with formats identical to actual Caesar catalogue files without the need for
    additional downloads.

    Parameters
    ----------
    filename : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toycaesar.hdf5"``
        The file name for the catalogue file to be created.
    include_glist : :obj:`bool`, default: ``True``
        If ``True``, include information to select bound gas particles in the catalogue,
        else omit.
    include_dmlist : :obj:`bool`, default: ``True``
        If ``True``, include information to select bound dark matter particles in the
        catalogue, else omit.
    include_slist : :obj:`bool`, default: ``True``
        If ``True``, include information to select bound star particles in the catalogue,
        else omit.
    include_bhlist : :obj:`bool`, default: ``True``
        If ``True``, include information to select bound black hole particles in the
        catalogue, else omit.
    """
    if Path(filename).is_file():
        return
    with h5py.File(filename, "w") as f:
        f.attrs["caesar"] = "fake"
        f.attrs["nclouds"] = 0
        f.attrs["ngalaxies"] = 2
        f.attrs["nhalos"] = 2
        with open(Path(__file__).parent / "json/caesar_unit_registry.json") as json:
            f.attrs["unit_registry_json"] = json.read()
        f.create_group("galaxy_data")
        f["/galaxy_data"].create_dataset("GroupID", data=np.array([0, 1], dtype=int))
        if include_bhlist:
            f["/galaxy_data"].create_dataset(
                "bhlist_end", data=np.array([_n_bh_1, _n_bh_2], dtype=int)
            )
            f["/galaxy_data"].create_dataset(
                "bhlist_start", data=np.array([0, _n_bh_1], dtype=int)
            )
        f["/galaxy_data"].create_dataset(
            "central", data=np.array([True, True], dtype=bool)
        )
        f["/galaxy_data"].create_group("dicts")
        f["/galaxy_data/dicts"].create_dataset(
            "masses.total",
            data=np.array(
                [
                    (_n_g_1 * _m_g + _n_s_1 * _m_s + _n_bh_1 * _m_bh).to_comoving_value(
                        u.solMass
                    ),
                    (_n_g_2 * _m_g + _n_s_2 * _m_s + _n_bh_2 * _m_bh).to_comoving_value(
                        u.solMass
                    ),
                ],
                dtype=float,
            ),
        )
        f["/galaxy_data/dicts/masses.total"].attrs["unit"] = "Msun"
        f["/galaxy_data/dicts"].create_dataset(
            "radii.total_rmax",
            data=np.full(2, _dm_halo["radius"] * 1000),  # kpc
        )
        f["/galaxy_data/dicts/radii.total_rmax"].attrs["unit"] = "kpccm"
        if include_glist:
            f["/galaxy_data"].create_dataset(
                "glist_end", data=np.array([_n_g_1, _n_g_1 + _n_g_2], dtype=int)
            )
            f["/galaxy_data"].create_dataset(
                "glist_start", data=np.array([0, _n_g_1], dtype=int)
            )
        f["/galaxy_data"].create_group("lists")
        if include_bhlist:
            f["/galaxy_data/lists"].create_dataset(
                "bhlist", data=np.array([0, 1], dtype=int)
            )
        if include_glist:
            f["/galaxy_data/lists"].create_dataset(
                "glist",
                data=np.concatenate(
                    [_id_range(0, index) - _id_offset[0] for index in (0, 1)]
                ),
            )
        if include_slist:
            f["/galaxy_data/lists"].create_dataset(
                "slist",
                data=np.concatenate(
                    [_id_range(4, index) - _id_offset[4] for index in (0, 1)]
                ),
            )
        f["/galaxy_data"].create_dataset(
            "minpotpos",
            data=np.array(
                [
                    [
                        _centre_1 * 1000,
                        _centre_1 * 1000,
                        _centre_1 * 1000,
                    ],
                    [
                        _centre_2 * 1000,
                        _centre_2 * 1000,
                        _centre_2 * 1000,
                    ],
                ],
                dtype=float,
            ),
        )
        f["/galaxy_data/minpotpos"].attrs["unit"] = "kpccm"
        f["/galaxy_data"].create_dataset(
            "minpotvel",
            data=np.array(
                [
                    [_vcentre_1, _vcentre_1, _vcentre_1],
                    [_vcentre_2, _vcentre_2, _vcentre_2],
                ],
                dtype=float,
            ),
        )
        f["/galaxy_data/minpotvel"].attrs["unit"] = "km/s"
        f["/galaxy_data"].create_dataset(
            "nbh", data=np.array([_n_bh_1, _n_bh_2], dtype=int)
        )
        f["/galaxy_data"].create_dataset("ndm", data=np.array([0, 0], dtype=int))
        f["/galaxy_data"].create_dataset("ndm2", data=np.array([0, 0], dtype=int))
        f["/galaxy_data"].create_dataset("ndm3", data=np.array([0, 0], dtype=int))
        f["/galaxy_data"].create_dataset("ndust", data=np.array([0, 0], dtype=int))
        f["/galaxy_data"].create_dataset(
            "ngas", data=np.array([_n_g_1, _n_g_2], dtype=int)
        )
        f["/galaxy_data"].create_dataset(
            "nstar", data=np.array([_n_s_1, _n_s_2], dtype=int)
        )
        f["/galaxy_data"].create_dataset(
            "parent_halo_index", data=np.array([0, 1], dtype=int)
        )
        f["/galaxy_data"].create_dataset(
            "pos",
            # kpc
            data=np.array([[_centre_1] * 3, [_centre_2] * 3], dtype=float) * 1000
            + _centre_offset * 1000,
        )
        f["/galaxy_data/pos"].attrs["unit"] = "kpccm"
        if include_slist:
            f["/galaxy_data"].create_dataset(
                "slist_end", data=np.array([_n_s_1, _n_s_1 + _n_s_2], dtype=int)
            )
            f["/galaxy_data"].create_dataset(
                "slist_start", data=np.array([0, _n_s_1], dtype=int)
            )
        f["/galaxy_data"].create_dataset(
            "vel",
            data=np.array([[_vcentre_1] * 3, [_vcentre_2] * 3], dtype=float)
            + _vcentre_offset,
        )
        f["/galaxy_data/vel"].attrs["unit"] = "km/s"
        f.create_group("global_lists")
        if include_bhlist:
            f["/global_lists"].create_dataset(
                "galaxy_bhlist",
                data=_with_background(5, -1, 0, 1),
            )
        if include_glist:
            f["/global_lists"].create_dataset(
                "galaxy_glist",
                data=_with_background(0, -1, 0, 1),
            )
        if include_slist:
            f["/global_lists"].create_dataset(
                "galaxy_slist",
                data=_with_background(4, -1, 0, 1),
            )
        if include_bhlist:
            f["/global_lists"].create_dataset(
                "halo_bhlist",
                data=_with_background(5, -1, 0, 1),
            )
        if include_dmlist:
            f["/global_lists"].create_dataset(
                "halo_dmlist",
                data=_with_background(1, -1, 0, 1),
            )
        if include_glist:
            f["/global_lists"].create_dataset(
                "halo_glist",
                data=_with_background(0, -1, 0, 1),
            )
        if include_slist:
            f["/global_lists"].create_dataset(
                "halo_slist",
                data=_with_background(4, -1, 0, 1),
            )
        f.create_group("halo_data")
        f["/halo_data"].create_dataset("GroupID", data=np.array([0, 1], dtype=int))
        if include_bhlist:
            f["/halo_data"].create_dataset(
                "bhlist_end", data=np.array([_n_bh_1, _n_bh_1 + _n_bh_2], dtype=int)
            )
            f["/halo_data"].create_dataset(
                "bhlist_start", data=np.array([0, _n_bh_1], dtype=int)
            )
        f["/halo_data"].create_dataset(
            "central_galaxy", data=np.array([0, 1], dtype=int)
        )
        f["/halo_data"].create_dataset(
            "child", data=np.array([False, False], dtype=bool)
        )
        f["/halo_data"].create_group("dicts")
        f["/halo_data/dicts"].create_dataset(
            "masses.total",
            data=np.array(_fof_mass),
        )
        f["/halo_data/dicts/masses.total"].attrs["unit"] = "Msun"
        f["/halo_data/dicts"].create_dataset(
            "radii.total_rmax",
            data=np.full(2, _dm_halo["radius"] * 1000),  # kpc
        )
        f["/halo_data/dicts/radii.total_rmax"].attrs["unit"] = "kpccm"

        f["/halo_data/dicts"].create_dataset(
            "virial_quantities.m200c", data=np.array(_halo_mass)
        )
        f["/halo_data/dicts/virial_quantities.m200c"].attrs["unit"] = "Msun"
        if include_dmlist:
            f["/halo_data"].create_dataset(
                "dmlist_end", data=np.array([_n_dm_1, _n_dm_1 + _n_dm_2], dtype=int)
            )
            f["/halo_data"].create_dataset(
                "dmlist_start", data=np.array([0, _n_dm_1], dtype=int)
            )
        f["/halo_data"].create_dataset(
            "galaxy_index_list_end", data=np.array([1, 2], dtype=int)
        )
        f["/halo_data"].create_dataset(
            "galaxy_index_list_start", data=np.array([0, 1], dtype=int)
        )
        if include_glist:
            f["/halo_data"].create_dataset(
                "glist_end", data=np.array([_n_g_1, _n_g_1 + _n_g_2], dtype=int)
            )
            f["/halo_data"].create_dataset(
                "glist_start", data=np.array([0, _n_g_1], dtype=int)
            )
        f["/halo_data"].create_group("lists")
        if include_bhlist:
            f["/halo_data/lists"].create_dataset(
                "bhlist", data=np.array([0, 1], dtype=int)
            )
        if include_dmlist:
            f["/halo_data/lists"].create_dataset(
                "dmlist",
                data=np.concatenate(
                    [_id_range(1, index) - _id_offset[1] for index in (0, 1)]
                ),
            )
        f["/halo_data/lists"].create_dataset(
            "galaxy_index_list", data=np.array([0, 1], dtype=int)
        )
        if include_glist:
            f["/halo_data/lists"].create_dataset(
                "glist",
                data=np.concatenate(
                    [_id_range(0, index) - _id_offset[0] for index in (0, 1)]
                ),
            )
        if include_slist:
            f["/halo_data/lists"].create_dataset(
                "slist",
                data=np.concatenate(
                    [_id_range(4, index) - _id_offset[4] for index in (0, 1)]
                ),
            )
        f["/halo_data"].create_dataset(
            "minpotpos",
            data=np.array(
                [
                    [
                        _centre_1 * 1000,
                        _centre_1 * 1000,
                        _centre_1 * 1000,
                    ],
                    [
                        _centre_2 * 1000,
                        _centre_2 * 1000,
                        _centre_2 * 1000,
                    ],
                ],
                dtype=float,
            ),
        )
        f["/halo_data/minpotpos"].attrs["unit"] = "kpccm"
        f["/halo_data"].create_dataset(
            "minpotvel",
            data=np.array(
                [
                    [_vcentre_1, _vcentre_1, _vcentre_1],
                    [_vcentre_2, _vcentre_2, _vcentre_2],
                ],
                dtype=float,
            ),
        )
        f["/halo_data/minpotvel"].attrs["unit"] = "km/s"
        f["/halo_data"].create_dataset(
            "nbh", data=np.array([_n_bh_1, _n_bh_2], dtype=int)
        )
        f["/halo_data"].create_dataset("ndm", data=np.array([0, 0], dtype=int))
        f["/halo_data"].create_dataset("ndm2", data=np.array([0, 0], dtype=int))
        f["/halo_data"].create_dataset("ndm3", data=np.array([0, 0], dtype=int))
        f["/halo_data"].create_dataset("ndust", data=np.array([0, 0], dtype=int))
        f["/halo_data"].create_dataset(
            "ngas", data=np.array([_n_g_1, _n_g_2], dtype=int)
        )
        f["/halo_data"].create_dataset(
            "nstar", data=np.array([_n_s_1, _n_s_2], dtype=int)
        )
        f["/halo_data"].create_dataset(
            "pos",
            # kpc
            data=np.array([[_centre_1] * 3, [_centre_2] * 3], dtype=float) * 1000
            + _centre_offset * 1000,
        )
        f["/halo_data/pos"].attrs["unit"] = "kpccm"
        if include_slist:
            f["/halo_data"].create_dataset(
                "slist_end", data=np.array([_n_s_1, _n_s_1 + _n_s_2], dtype=int)
            )
            f["/halo_data"].create_dataset(
                "slist_start", data=np.array([0, _n_s_1], dtype=int)
            )
        f["/halo_data"].create_dataset(
            "vel",
            data=np.array([[_vcentre_1] * 3, [_vcentre_2] * 3], dtype=float)
            + _vcentre_offset,
        )
        f["/halo_data/vel"].attrs["unit"] = "km/s"
        f.create_group("simulation_attributes")
        f["/simulation_attributes"].attrs["Densities"] = [
            200 * _rho_c.to_value(u.solMass / u.kpc**3),
            500 * _rho_c.to_value(u.solMass / u.kpc**3),
            2500 * _rho_c.to_value(u.solMass / u.kpc**3),
        ]
        # f["/simulation_attributes"].attrs["E_z"] = ...
        f["/simulation_attributes"].attrs["G"] = 4.51691362044e-39
        f["/simulation_attributes"].attrs["H_z"] = _H.to_value(u.s**-1)
        # f["/simulation_attributes"].attrs["Om_z"] = ...
        f["/simulation_attributes"].attrs["XH"] = 0.76
        f["/simulation_attributes"].attrs["baryons_present"] = True
        f["/simulation_attributes"].attrs["basename"] = "toysnap.hdf5"
        f["/simulation_attributes"].attrs["boxsize"] = _boxsize.to_comoving_value(u.kpc)
        f["/simulation_attributes"].attrs["boxsize_units"] = "kpccm"
        f["/simulation_attributes"].attrs["cosmological_simulation"] = True
        f["/simulation_attributes"].attrs["critical_density"] = _rho_c.to_value(
            u.solMass / u.kpc**3
        )
        f["/simulation_attributes"].attrs["ds_type"] = "SwiftDataset"
        # f["/simulation_attributes"].attrs["effective_resolution"] = ...
        # f["/simulation_attributes"].attrs["fullpath"] = ...
        f["/simulation_attributes"].attrs["hubble_constant"] = _h
        f["/simulation_attributes"].attrs["mean_interparticle_separation"] = (
            _boxsize.to_comoving_value(u.kpc) / _n_dm_all ** (1 / 3)
        )
        f["/simulation_attributes"].attrs["nbh"] = _n_bh_1 + _n_bh_2
        f["/simulation_attributes"].attrs["ndm"] = _n_dm_all
        f["/simulation_attributes"].attrs["ndust"] = 0
        f["/simulation_attributes"].attrs["ngas"] = _n_g_all
        f["/simulation_attributes"].attrs["nstar"] = _n_s_1 + _n_s_2
        f["/simulation_attributes"].attrs["ntot"] = (
            _n_g_all + _n_dm_all + _n_s_1 + _n_s_2 + _n_bh_1 + _n_bh_2
        )
        f["/simulation_attributes"].attrs["omega_baryon"] = _Om_b
        f["/simulation_attributes"].attrs["omega_lambda"] = _Om_l
        f["/simulation_attributes"].attrs["omega_matter"] = _Om_m
        f["/simulation_attributes"].attrs["redshift"] = _redshift
        f["/simulation_attributes"].attrs["scale_factor"] = _scale_factor
        f["/simulation_attributes"].attrs["search_radius"] = [300.0, 1000.0, 3000.0]
        f["/simulation_attributes"].attrs["time"] = _age.to_value(u.s)
        f["/simulation_attributes"].attrs["unbind_galaxies"] = False
        f["/simulation_attributes"].attrs["unbind_halos"] = False
        f["/simulation_attributes"].create_group("parameters")  # attrs not needed
        f["/simulation_attributes"].create_group("units")
        f["/simulation_attributes/units"].attrs["Densities"] = "Msun/kpc**3"
        f["/simulation_attributes/units"].attrs["G"] = "kpc**3/(Msun*s**2)"
        f["/simulation_attributes/units"].attrs["H_z"] = "1/s"
        f["/simulation_attributes/units"].attrs["boxsize"] = "kpccm"
        f["/simulation_attributes/units"].attrs["critical_density"] = "Msun/kpc**3"
        f["/simulation_attributes/units"].attrs["mean_interparticle_separation"] = (
            "kpccm"
        )
        f["/simulation_attributes/units"].attrs["search_radius"] = "kpccm"
        f["/simulation_attributes/units"].attrs["time"] = "s"
    return


def _remove_toycaesar(filename: Union[str, Path] = _toycaesar_filename) -> None:
    """
    Remove files created by :func:`~swiftgalaxy.demo_data._create_toycaesar`.

    Parameters
    ----------
    filename : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toycaesar.hdf5"``
        The file name for the catalogue file to be removed.
    """
    Path(filename).unlink(missing_ok=True)
    return


@_ensure_demo_data_directory
def _create_toysoap(
    filename: Union[str, Path] = _toysoap_filename,
    membership_filebase: Union[str, Path] = _toysoap_membership_filebase,
    create_membership: bool = True,
    create_virtual_snapshot: bool = False,
    create_virtual_snapshot_from: Union[str, Path] = _toysnap_filename,
    virtual_snapshot_filename: Union[str, Path] = _toysoap_virtual_snapshot_filename,
) -> None:
    """
    Create a sample SOAP catalogue containing 2 galaxies.

    These match the snapshot file created by
    :func:`~swiftgalaxy.demo_data._create_toysnap`. Files containing particle membership
    information and a virtual snapshot linking this information into the snapshot file can
    optionally be created.

    The data are created entirely "by hand". They are not the result of any actual
    simulation. Their purpose is to illustrate :mod:`swiftgalaxy` use by providing files
    with formats identical to actual SOAP catalogue files without the need for
    additional downloads.

    Parameters
    ----------
    filename : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toysoap.hdf5"``
        The file name for the catalogue file to be created.

    membership_filebase : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toysoap_membership"``
        The base name for membership files, completed as ``base.N.hdf5`` where ``N`` is
        an integer. Ignored if ``create_membership`` is ``False``.

    create_membership : :obj:`bool`, default: ``True``
        If ``True``, create membership files.

    create_virtual_snapshot : :obj:`bool`, default: ``False``
        If ``True``, create virtual snapshot with real snapshot and membership information
        as links to other hdf5 files.

    create_virtual_snapshot_from : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toysnap.hdf5"``
        Snapshot file to use as the basis for the virtual snapshot file. Ignored if
        ``create_virtual_snapshot`` is ``False``.

    virtual_snapshot_filename : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toysnap_virtual.hdf5"``
        Filename for virtual snapshot file. Ignored if ``create_virtual_snapshot`` is
        ``False``.
    """
    if not Path(filename).is_file():
        with h5py.File(filename, "w") as f:
            f.create_group("Cells")
            f.create_group("Code")
            f["Code"].attrs["Code"] = "SOAP"
            f["Code"].attrs["git_hash"] = "undefined"
            f.create_group("Cosmology").attrs.update(_swift_cosmology_attrs())
            f.create_group("Header")
            f["Header"].attrs["BoxSize"] = np.ones(3) * _boxsize.to_comoving_value(
                u.Mpc
            )
            f["Header"].attrs["Code"] = "SOAP"
            f["Header"].attrs["Dimension"] = np.array([3])
            f["Header"].attrs["NumFilesPerSnapshot"] = np.array([1])
            f["Header"].attrs["NumPartTypes"] = np.array([6])
            f["Header"].attrs["NumPart_ThisFile"] = np.array([0, 0, 0, 0, 0, 0])
            f["Header"].attrs["NumPart_Total"] = np.array([0, 0, 0, 0, 0, 0])
            f["Header"].attrs["NumPart_Total_HighWord"] = np.array([0, 0, 0, 0, 0, 0])
            f["Header"].attrs["NumSubhalos_ThisFile"] = np.array([2])
            f["Header"].attrs["NumSubhalos_Total"] = np.array([2])
            f["Header"].attrs["OutputType"] = "SOAP"
            f["Header"].attrs["Redshift"] = np.array([_redshift])
            f["Header"].attrs["RunName"] = "swiftgalaxy-test"
            f["Header"].attrs["Scale-factor"] = np.array([_scale_factor])
            f["Header"].attrs["SnapshotDate"] = "00:00:00 1900-01-01 GMT"
            f["Header"].attrs["SubhaloTypes"] = [
                "BoundSubhalo",
                "ExclusiveSphere/1000kpc",
                "ExclusiveSphere/100kpc",
                "ExclusiveSphere/10kpc",
                "ExclusiveSphere/3000kpc",
                "ExclusiveSphere/300kpc",
                "ExclusiveSphere/30kpc",
                "ExclusiveSphere/500kpc",
                "ExclusiveSphere/50kpc",
                "InclusiveSphere/1000kpc",
                "InclusiveSphere/100kpc",
                "InclusiveSphere/10kpc",
                "InclusiveSphere/3000kpc",
                "InclusiveSphere/300kpc",
                "InclusiveSphere/30kpc",
                "InclusiveSphere/500kpc",
                "InclusiveSphere/50kpc",
                "InputHalos",
                "InputHalos/FOF",
                "InputHalos/HBTplus",
                "ProjectedAperture/100kpc/projx",
                "ProjectedAperture/100kpc/projy",
                "ProjectedAperture/100kpc/projz",
                "ProjectedAperture/10kpc/projx",
                "ProjectedAperture/10kpc/projy",
                "ProjectedAperture/10kpc/projz",
                "ProjectedAperture/30kpc/projx",
                "ProjectedAperture/30kpc/projy",
                "ProjectedAperture/30kpc/projz",
                "ProjectedAperture/50kpc/projx",
                "ProjectedAperture/50kpc/projy",
                "ProjectedAperture/50kpc/projz",
                "SO/1000_crit",
                "SO/100_crit",
                "SO/200_crit",
                "SO/200_mean",
                "SO/2500_crit",
                "SO/500_crit",
                "SO/50_crit",
                "SO/5xR_500_crit",
                "SO/BN98",
                "SOAP",
            ]
            f["Header"].attrs["System"] = "swiftgalaxy-test"
            f["Header"].attrs["ThisFile"] = np.array([0])
            f.create_group("Parameters")
            f["Parameters"].attrs["calculations"] = [
                "SO_1000_crit",
                "SO_100_crit",
                "SO_200_crit",
                "SO_200_mean",
                "SO_2500_crit",
                "SO_500_crit",
                "SO_50_crit",
                "SO_5xR_500_crit",
                "SO_BN98",
                "bound_subhalo_properties",
                "exclusive_sphere_1000kpc",
                "exclusive_sphere_100kpc",
                "exclusive_sphere_10kpc",
                "exclusive_sphere_3000kpc",
                "exclusive_sphere_300kpc",
                "exclusive_sphere_30kpc",
                "exclusive_sphere_500kpc",
                "exclusive_sphere_50kpc",
                "inclusive_sphere_1000kpc",
                "inclusive_sphere_100kpc",
                "inclusive_sphere_10kpc",
                "inclusive_sphere_3000kpc",
                "inclusive_sphere_300kpc",
                "inclusive_sphere_30kpc",
                "inclusive_sphere_500kpc",
                "inclusive_sphere_50kpc",
                "projected_aperture_100kpc",
                "projected_aperture_10kpc",
                "projected_aperture_30kpc",
                "projected_aperture_50kpc",
            ]
            f["Parameters"].attrs["centrals_only"] = 0
            f["Parameters"].attrs["halo_basename"] = "undefined"
            f["Parameters"].attrs["halo_format"] = "HBTplus"
            f["Parameters"].attrs["halo_indices"] = np.array([])
            f["Parameters"].attrs["snapshot_nr"] = 0
            f["Parameters"].attrs["swift_filename"] = "toysnap.hdf5"
            f.create_group("PhysicalConstants/CGS").attrs.update(
                _physical_constants_attrs()
            )
            f.create_group("SWIFT")
            f.create_group("Units").attrs.update(_swift_units_attrs())
            # SOAP property groups (intermediate groups are created implicitly);
            apertures = (1000, 100, 10, 3000, 300, 30, 500, 50)
            sphere_groups = [
                f"{kind}/{r}kpc"
                for kind in ("ExclusiveSphere", "InclusiveSphere")
                for r in apertures
            ]
            projected_groups = [
                f"ProjectedAperture/{r}kpc/proj{ax}"
                for r in (100, 10, 30, 50)
                for ax in "xyz"
            ]
            so_groups = [
                f"SO/{so}"
                for so in (
                    "1000_crit",
                    "100_crit",
                    "200_crit",
                    "200_mean",
                    "2500_crit",
                    "500_crit",
                    "50_crit",
                    "5xR_500_crit",
                    "BN98",
                )
            ]
            for group in ["BoundSubhalo"] + sphere_groups + so_groups:
                f.create_group(group).attrs["Masked"] = False
            for group in ["InputHalos/FOF", "InputHalos/HBTplus"] + projected_groups:
                f.create_group(group)
            f.create_group("SOAP")
            soap_hhi = f["SOAP"].create_dataset(
                "HostHaloIndex", data=np.array([-1, -1]), dtype=int
            )
            soap_hhi.attrs.update(
                _swift_unit_attrs(
                    description=(
                        "Index (within the SOAP arrays) of the top level parent of this"
                        " subhalo. -1 for central subhalos."
                    )
                )
            )
            soap_hhi.attrs.update(
                _swift_storage_attrs(
                    stored_as_physical=True, convertible_to_comoving=False, soap=True
                )
            )
            for i_so, so in enumerate(
                ["BoundSubhalo"] + sphere_groups + projected_groups + so_groups
            ):
                com_ds = f[so].create_dataset(
                    "CentreOfMass",
                    data=np.array(
                        [
                            [_centre_1, _centre_1, _centre_1],
                            [_centre_2, _centre_2, _centre_2],
                        ]
                    )
                    + i_so * _centre_offset,
                    dtype=float,
                )
                com_ds.attrs.update(
                    _swift_unit_attrs(U_L=1, a_exp=1, description="Centre of mass.")
                )
                com_ds.attrs.update(
                    _swift_storage_attrs(
                        stored_as_physical=False,
                        convertible_to_comoving=True,
                        soap=True,
                    )
                )
                comv_ds = f[so].create_dataset(
                    "CentreOfMassVelocity",
                    data=np.array(
                        [
                            [_vcentre_1, _vcentre_1, _vcentre_1],
                            [_vcentre_2, _vcentre_2, _vcentre_2],
                        ]
                    )
                    + i_so * _vcentre_offset,
                    dtype=float,
                )
                comv_ds.attrs.update(
                    _swift_unit_attrs(
                        U_L=1, U_t=-1, a_exp=1, description="Centre of mass velocity."
                    )
                )
                comv_ds.attrs.update(
                    _swift_storage_attrs(
                        stored_as_physical=False,
                        convertible_to_comoving=True,
                        soap=True,
                    )
                )
            er = f["BoundSubhalo"].create_dataset(
                "EncloseRadius", data=np.full(2, _dm_halo["radius"]), dtype=float
            )
            er.attrs.update(
                _swift_unit_attrs(
                    U_L=1,
                    a_exp=1,
                    description="Radius of the particle furthest from the halo centre",
                )
            )
            er.attrs.update(
                _swift_storage_attrs(
                    stored_as_physical=False,
                    convertible_to_comoving=True,
                    soap=True,
                )
            )
            f["Cells"].create_dataset("Centres", data=_cell_min + _cell_size / 2)
            subhalo_counts = _cell_counts(
                [[_centre_1] * 3, [_centre_2] * 3] * u.Mpc * _a.comoving
            )
            f["Cells"].create_group("Counts")
            f["Cells/Counts"].create_dataset("Subhalos", data=subhalo_counts)
            f["Cells"].create_group("Files")
            f["Cells/Files"].create_dataset(
                "Subhalos", data=np.array([0, 0], dtype=int)
            )
            f["Cells"].create_group("Meta-data")
            f["Cells/Meta-data"].attrs["dimension"] = _cell_dimension[np.newaxis]
            f["Cells/Meta-data"].attrs["nr_cells"] = np.array(
                [np.prod(_cell_dimension)]
            )
            f["Cells/Meta-data"].attrs["size"] = _cell_size.astype(int)
            f["Cells"].create_group("OffsetsInFile")
            f["Cells/OffsetsInFile"].create_dataset(
                "Subhalos", data=np.array([0, subhalo_counts[0]])
            )
            fof_c = f["InputHalos/FOF"].create_dataset(
                "Centres",
                data=np.array(
                    [
                        [_centre_1, _centre_1, _centre_1],
                        [_centre_2, _centre_2, _centre_2],
                    ]
                ),
                dtype=float,
            )
            fof_c.attrs.update(
                _swift_unit_attrs(
                    U_L=1,
                    a_exp=1,
                    description=(
                        "Centre of mass of the host FOF halo of this subhalo. Zero for "
                        "satellite and hostless subhalos."
                    ),
                )
            )
            fof_c.attrs.update(
                _swift_storage_attrs(
                    stored_as_physical=False,
                    convertible_to_comoving=True,
                    soap=True,
                )
            )
            fof_m = f["InputHalos/FOF"].create_dataset(
                "Masses",
                data=np.array(_fof_mass),
                dtype=float,
            )
            fof_m.attrs.update(
                _swift_unit_attrs(
                    U_M=1,
                    description=(
                        "Mass of the host FOF halo of this subhalo. Zero for satellite "
                        "and hostless subhalos."
                    ),
                )
            )
            fof_m.attrs.update(
                _swift_storage_attrs(
                    stored_as_physical=True,
                    convertible_to_comoving=True,
                    soap=True,
                )
            )
            fof_s = f["InputHalos/FOF"].create_dataset(
                "Sizes",
                data=np.array(
                    [
                        _n_g_1 + _n_dm_1 + _n_s_1 + _n_bh_1,
                        _n_g_2 + _n_dm_2 + _n_s_2 + _n_bh_2,
                    ]
                ),
                dtype=int,
            )
            fof_s.attrs.update(
                _swift_unit_attrs(
                    description=(
                        "Number of particles in the host FOF halo of this subhalo. Zero"
                        " for satellite and hostless subhalos."
                    )
                )
            )
            fof_s.attrs.update(
                _swift_storage_attrs(
                    stored_as_physical=True, convertible_to_comoving=False, soap=True
                )
            )
            hbt_hostfof = f["InputHalos/HBTplus"].create_dataset(
                "HostFOFId", data=np.array(_fof_ids), dtype=int
            )
            hbt_hostfof.attrs.update(
                _swift_unit_attrs(
                    description=(
                        "ID of the host FOF halo of this subhalo. Hostless halos have "
                        "HostFOFId == -1"
                    )
                )
            )
            hbt_hostfof.attrs.update(
                _swift_storage_attrs(
                    stored_as_physical=True, convertible_to_comoving=False, soap=True
                )
            )
            hci = f["InputHalos"].create_dataset(
                "HaloCatalogueIndex",
                data=np.array(_soap_halo_catalogue_index),
                dtype=int,
            )
            hci.attrs.update(
                _swift_unit_attrs(
                    description=(
                        "Index of this halo in the original halo finder catalogue "
                        "(first halo has index=0)."
                    )
                )
            )
            hci.attrs.update(
                _swift_storage_attrs(
                    stored_as_physical=True, convertible_to_comoving=False, soap=True
                )
            )
            hcentre = f["InputHalos"].create_dataset(
                "HaloCentre",
                data=np.array(
                    [
                        [_centre_1, _centre_1, _centre_1],
                        [_centre_2, _centre_2, _centre_2],
                    ]
                ),
                dtype=float,
            )
            hcentre.attrs.update(
                _swift_unit_attrs(
                    U_L=1,
                    a_exp=1,
                    description=(
                        "The centre of the subhalo as given by the halo finder. Used as"
                        " reference for all relative positions. For VR and HBTplus this"
                        " is equal to the position of the most bound particle in the "
                        "subhalo."
                    ),
                )
            )
            hcentre.attrs.update(
                _swift_storage_attrs(
                    stored_as_physical=False,
                    convertible_to_comoving=True,
                    soap=True,
                )
            )
            iscent = f["InputHalos"].create_dataset(
                "IsCentral", data=np.array([1, 1]), dtype=int
            )
            iscent.attrs.update(
                _swift_unit_attrs(
                    description=(
                        "Whether the halo finder flagged the halo as central (1) or "
                        "satellite (0)."
                    )
                )
            )
            iscent.attrs.update(
                _swift_storage_attrs(
                    stored_as_physical=True, convertible_to_comoving=False, soap=True
                )
            )
            nbp = f["InputHalos"].create_dataset(
                "NumberOfBoundParticles",
                data=np.array(
                    [
                        _n_g_1 + _n_dm_1 + _n_s_1 + _n_bh_1,
                        _n_g_2 + _n_dm_2 + _n_s_2 + _n_bh_2,
                    ]
                ),
                dtype=int,
            )
            nbp.attrs.update(
                _swift_unit_attrs(
                    description="Total number of particles bound to the subhalo."
                )
            )
            nbp.attrs.update(
                _swift_storage_attrs(
                    stored_as_physical=True, convertible_to_comoving=False, soap=True
                )
            )
            r200 = f["SO/200_crit"].create_dataset(
                "SORadius",
                data=np.array(_halo_radius),
                dtype=float,
            )
            r200.attrs.update(
                _swift_unit_attrs(
                    U_L=1,
                    a_exp=1,
                    description=(
                        "Radius of a sphere within which the density is 200 times the "
                        "critical value."
                    ),
                )
            )
            r200.attrs.update(
                _swift_storage_attrs(
                    stored_as_physical=False,
                    convertible_to_comoving=True,
                    soap=True,
                )
            )

    if create_membership:
        if not Path(f"{membership_filebase}.0.hdf5").is_file():
            Path(membership_filebase).parent.mkdir(exist_ok=True)
            with h5py.File(f"{membership_filebase}.0.hdf5", "w") as f:
                for ptype in _present_particle_types:
                    _, n_1, n_2 = _n_by_ptype[ptype]
                    g = f.create_group(f"PartType{ptype}")
                    ds_fof = g.create_dataset(
                        "FOFGroupIDs",
                        data=_with_background(ptype, _fof_id_none, *_fof_ids),
                        dtype=int,
                    )
                    ds_grnr = g.create_dataset(
                        "GroupNr_bound",
                        data=_with_background(ptype, -1, *_soap_halo_catalogue_index),
                        dtype=int,
                    )
                    ds_rank = g.create_dataset(
                        "Rank_bound",
                        data=_with_background(
                            ptype, -1, np.arange(n_1), np.arange(n_2)
                        ),
                        dtype=int,
                    )
                    ds_fof.attrs.update(
                        _swift_unit_attrs(
                            description=(
                                "Friends-Of-Friends ID of the group in which this "
                                "particle is a member, or -1 if none"
                            )
                        )
                    )
                    ds_grnr.attrs.update(
                        _swift_unit_attrs(
                            description=(
                                "Index of halo in which this particle is a bound "
                                "member, or -1 if none"
                            )
                        )
                    )
                    ds_rank.attrs.update(
                        _swift_unit_attrs(
                            description=(
                                "Ranking by binding energy of the bound particles "
                                "(first in halo=0), or -1 if not bound"
                            )
                        )
                    )
                    # SOAP's make_virtual_snapshot otherwise loudly fills these in
                    for ds in (ds_fof, ds_grnr, ds_rank):
                        ds.attrs["Value stored as physical"] = np.array([1])
                        ds.attrs["Property can be converted to comoving"] = np.array(
                            [0]
                        )
    if create_virtual_snapshot:
        if not Path(virtual_snapshot_filename).is_file():
            from SOAP.compression.make_virtual_snapshot import make_virtual_snapshot

            membership_filepattern = str(membership_filebase) + ".{file_nr}.hdf5"
            make_virtual_snapshot(
                create_virtual_snapshot_from,
                [membership_filepattern],
                virtual_snapshot_filename,
                absolute_paths=True,
            )
    return


def _remove_toysoap(
    filename: Union[str, Path] = _toysoap_filename,
    membership_filebase: Union[str, Path] = _toysoap_membership_filebase,
    virtual_snapshot_filename: Union[str, Path] = _toysoap_virtual_snapshot_filename,
) -> None:
    """
    Remove files created by :func:`~swiftgalaxy.demo_data._create_toysoap`.

    Any files not found are ignored.

    Parameters
    ----------
    filename : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toysoap.hdf5"``
        The file name for the catalogue file to be removed.

    membership_filebase : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toysoap_membership"``
        The base name for membership files, completed as ``base.N.hdf5`` where ``N`` is
        an integer.

    virtual_snapshot_filename : :obj:`str` or :class:`~pathlib._local.Path`, default: \
    ``"demo_data/toysnap_virtual.hdf5"``
        Filename for virtual snapshot file.
    """
    Path(filename).unlink(missing_ok=True)
    membership_path = Path(membership_filebase)
    for path in membership_path.parent.glob(f"{membership_path.name}.*.hdf5"):
        path.unlink(missing_ok=True)
    Path(virtual_snapshot_filename).unlink(missing_ok=True)
