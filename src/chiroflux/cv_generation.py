import os

os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import re
import traceback
import warnings
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Annotated, Optional

import numpy as np
import pandas as pd
import tomli
import typer

from . import panels
from .pathdata import read_traj_plan, remove_offset_files, traj_plan_segments

# MDAnalysis is a required dependency, but only this module uses it and it costs
# ~0.5s to import, so it is bound on first use rather than at import time. That
# keeps `chiroflux --help` and every command that does not touch trajectories
# free of it. _require_mdanalysis() populates the three globals below.
mda = None
capped_distance = None
mda_rmsd = None

_MDANALYSIS_HINT = (
    "chiroflux generate-cvs needs MDAnalysis, which is a required dependency "
    "of chiroflux - if it is missing, the install is incomplete. Reinstall "
    "with:\n\n    pip install -e .\n"
)


def _require_mdanalysis():
    """Bind MDAnalysis into module scope on first use."""
    global mda, capped_distance, mda_rmsd
    if mda is not None:
        return
    try:
        import MDAnalysis as _mda
        from MDAnalysis.analysis.rms import rmsd as _rmsd
        from MDAnalysis.lib.distances import capped_distance as _cd
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ImportError(f"{exc}\n\n{_MDANALYSIS_HINT}") from exc
    mda, capped_distance, mda_rmsd = _mda, _cd, _rmsd

#######################################################################################
### UGENT
### Received from SS on 20-02-2026
### Adapted to match proline system by TV
###
### MDAnalysis rewrite (this file)
### -------------------------------
### The original `parallel_system_file_gen_archive.py` computes every CV by shelling
### out to a GROMACS CLI tool (gmx traj / rms / gyrate / angle / select / hbond /
### pairdist) once PER FEATURE PER TRAJECTORY SEGMENT, writing an intermediate .xvg
### text file that is then re-read with np.loadtxt.  For ~90 features and several
### xtc segments per path that is ~90x more subprocess launches and full-trajectory
### re-reads than necessary, plus ~90 intermediate files per path that then have to
### be archived into a per-path tar and (for the bulk coordinate dumps) purged again
### -- all of which exists purely to work around gmx's file-in/file-out interface.
###
### This version loads each xtc segment with MDAnalysis ONCE, walks its frames a
### single time, and computes every raw quantity (coordinates, distances, box) it
### needs directly in memory. There are no intermediate .xvg files, no per-path Files/
### staging directory, and no tar archive -- so the entire cache-invalidation /
### archive-rewrite machinery from the original (delete_from_tar, tar_member_names,
### archive_path, migrate_flat_xvg_files, purge_dumps, PURGED_TAGS, ...) is gone
### along with the disk and inode footprint it existed to manage.  The only cache
### left is coarse: `ML/{path}.txt` existing already skips a path unless --overwrite
### is given.  --recalculate / --only / --keep-dumps are gone with it: they existed
### to make per-feature recomputation cheap against a tar archive, which no longer
### exists -- everything for a path is now computed together in one (fast) pass.
###
### All the pure-numpy CV math (compute_angles, compute_ring_plane_angle*, the
### chirality-sensitive pseudoscalars, ACSF, tetrahedrality, Cremer-Pople, ...) is
### copied verbatim from the original: it only ever operated on coordinate arrays,
### never on gmx itself, so it needs no changes.
###
### VALIDATION CAVEAT: atom groups were cross-checked against the real topol.tpr /
### .ndx files (atom names, indices, the "PRO_HB.ndx" donor/acceptor chemistry) but
### there is no local ../load/<path>/accepted/ trajectory data to run this against
### the original gmx-based script and diff the resulting ML/*.txt column-by-column.
### Before pointing production at this file, run both scripts on a handful of the
### same paths and compare outputs -- pay particular attention to PRO_PO_hb /
### PRO_CO_hb / PRO_N_hb (hand-rolled replica of gmx hbond's donor/acceptor distance
### + angle criterion) and PRO_dih_chiral / PRO_dih_OH (hand-rolled dihedral --
### standard IUPAC sign convention, should match gmx angle -type dihedral, but was
### not checked bit-for-bit against a real gmx run).
#######################################################################################

ML = "ML_mda"
ERROR_LOG = "errors.log"


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Analysis script for the PRO system (MDAnalysis backend)."
    )
    parser.add_argument("-s", "--start", type=int, default=None,
                        help="Start from this path number.")
    parser.add_argument("-e", "--end", type=int, default=None,
                        help="End with this path number.")
    parser.add_argument("-d", "--data", type=str, required=True,
                        help="Path to the infretis_data.txt file")
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="Recompute a path even if ML/{path}.txt already exists.")
    parser.add_argument("-w", "--workers", type=int, default=64)
    return parser.parse_args()


def get_reactive_paths(path_number, infretis_data_file, lambda_B):
    first_cols = []
    third_cols = []

    with open(infretis_data_file, "r") as file:
        for line in file:
            if line.startswith("#") or not line.strip():
                continue
            columns = line.split()
            first_cols.append(int(columns[0]))
            third_cols.append(float(columns[2]))

    first_cols = np.array(first_cols)
    third_cols = np.array(third_cols)
    match_indices = np.where(first_cols == path_number)[0]

    if match_indices.size > 0:
        return third_cols[match_indices[0]] > lambda_B
    else:
        return None


def read_toml(toml_file):
    if os.path.isfile(toml_file):
        with open(toml_file, mode="rb") as read:
            config = tomli.load(read)
    else:
        print("No toml file, exit.")
        return
    interfaces = config["simulation"]["interfaces"]
    lambda_A = interfaces[0]
    lambda_B = interfaces[-1]
    if "tis_set" in config["simulation"]:
        lambda_minus_one = config["simulation"]["tis_set"].get("lambda_minus_one")
    else:
        lambda_minus_one = None
    return lambda_A, lambda_B, lambda_minus_one


# ── .ndx parsing ──────────────────────────────────────────────────────────────
# The leaflet-split lipid marker groups (upper/lower by a z-cutoff frozen at the
# time these files were generated -- see the "z_>_4.06" / "z_<_4.06" group names)
# cannot be reconstructed from a live selection without knowing that historical
# cutoff, so they are read verbatim from the same .ndx files the original script
# used, in the same file order gmx numbers them (0-based here, gmx is 1-based).

def parse_ndx(path):
    """Parse a GROMACS .ndx file into an OrderedDict of name -> 0-based int array."""
    groups = OrderedDict()
    cur = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = re.match(r"\[\s*(.+?)\s*\]", line)
            if m:
                cur = m.group(1)
                groups[cur] = []
            elif cur is not None:
                groups[cur].extend(int(tok) - 1 for tok in line.split())
    return OrderedDict((k, np.asarray(v, dtype=int)) for k, v in groups.items())


def ndx_group_list(path):
    """Groups in file order -- i.e. gmx's positional group numbering (0, 1, 2, ...)."""
    return list(parse_ndx(path).values())


# ── Pure-numpy CV math (verbatim from the original script; unchanged) ────────

def compute_angles(coords, box):
    """
    Compute angle of vector between two atoms with PBC correction.

    Parameters
    ----------
    coords : (n_frames, 6) or (n_frames, 2, 3)
        Flattened or structured coordinates of 2 atoms per frame.
    box : scalar, (3,), or (n_frames, 3)
        Box lengths in x, y, z.

    Returns
    -------
    angles in degrees
    """
    coords = np.asarray(coords)
    n_frames = coords.shape[0]
    coords = coords.reshape(n_frames, 2, 3)
    vecs = coords[:, 1, :] - coords[:, 0, :]

    box = np.asarray(box)
    if box.ndim == 0:
        box = np.full((n_frames, 3), box)
    elif box.ndim == 1:
        if box.shape[0] == 3:
            box = np.tile(box, (n_frames, 1))
        else:
            raise ValueError("box must be scalar or shape (3,) or (n_frames, 3)")
    elif box.shape != (n_frames, 3):
        raise ValueError("box must have shape (n_frames, 3)")

    vecs = vecs - box * np.round(vecs / box)

    norms = np.linalg.norm(vecs, axis=1)
    safe = norms > 1e-12
    vecs[safe] /= norms[safe, None]

    cos_theta = np.clip(vecs[:, 2], -1.0, 1.0)
    angles = np.zeros(n_frames)
    angles[safe] = np.degrees(np.arccos(cos_theta[safe]))

    return angles


def compute_ring_plane_angle_continuous(coords, box):
    """
    Ring plane angle with:
    - full 3D PBC
    - consistent unwrapping
    - PCA-based normal
    - continuous sign tracking
    """
    coords = np.asarray(coords)
    n_frames = coords.shape[0]
    ring = coords.reshape(n_frames, 5, 3)

    box = np.asarray(box)
    if box.ndim == 0:
        box = np.full((n_frames, 3), box)
    elif box.ndim == 1:
        if box.shape[0] == 3:
            box = np.tile(box, (n_frames, 1))
        else:
            raise ValueError("box must be scalar or shape (3,) or (n_frames, 3)")
    elif box.shape != (n_frames, 3):
        raise ValueError("box must have shape (n_frames, 3)")

    def min_image(vec):
        return vec - box[:, None, :] * np.round(vec / box[:, None, :])

    ref = ring[:, 0:1, :]
    ring_unwrapped = ref + min_image(ring - ref)

    centroid = np.mean(ring_unwrapped, axis=1)

    ring_centered = ring_unwrapped - centroid[:, None, :]
    cov = np.einsum('fni,fnj->fij', ring_centered, ring_centered) / 5.0
    eigvals, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]

    norms = np.linalg.norm(normals, axis=1)
    safe = norms > 1e-12
    normals[safe] /= norms[safe, None]

    for i in range(1, n_frames):
        if np.dot(normals[i], normals[i - 1]) < 0:
            normals[i] *= -1.0

    cos_theta = np.clip(normals[:, 2], -1.0, 1.0)
    angles = np.zeros(n_frames)
    angles[safe] = np.degrees(np.arccos(cos_theta[safe]))

    return angles


def compute_ring_plane_angle(coords, box):
    """
    Ring plane angle with full 3D PBC.

    Parameters
    ----------
    coords : (n_frames, 15) or (n_frames, 5, 3)
    box : scalar, (3,), or (n_frames, 3)
    """
    coords = np.asarray(coords)
    n_frames = coords.shape[0]
    ring = coords.reshape(n_frames, 5, 3)

    box = np.asarray(box)
    if box.ndim == 0:
        box = np.full((n_frames, 3), box)
    elif box.ndim == 1:
        if box.shape[0] == 3:
            box = np.tile(box, (n_frames, 1))
        else:
            raise ValueError("box must be scalar or shape (3,) or (n_frames, 3)")
    elif box.shape != (n_frames, 3):
        raise ValueError("box must have shape (n_frames, 3)")

    def min_image(vec):
        return vec - box[:, None, :] * np.round(vec / box[:, None, :])

    ref = ring[:, 0:1, :]
    ring_unwrapped = ref + min_image(ring - ref)

    centroid = np.mean(ring_unwrapped, axis=1)

    ring_centered = ring_unwrapped - centroid[:, None, :]
    cov = np.einsum('fni,fnj->fij', ring_centered, ring_centered) / 5.0
    eigvals, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]

    norms = np.linalg.norm(normals, axis=1)
    safe = norms > 1e-12
    normals[safe] /= norms[safe, None]

    cos_theta = np.clip(normals[:, 2], -1.0, 1.0)
    angles = np.zeros(n_frames)
    angles[safe] = np.degrees(np.arccos(cos_theta[safe]))

    return angles


def compute_ring_plane_angle_chiral(coords_6, box):
    """
    Compute the angle between a 5-membered ring's normal vector and the
    membrane normal (z-axis), with the normal oriented consistently using
    a chiral substituent as a reference.

    Parameters
    ----------
    coords_6 : np.ndarray, shape (n_frames, 18)
        Flattened XYZ coordinates of 6 atoms per frame.
        Atom order: [ substituent | ring_1 | ring_2 | ring_3 | ring_4 | ring_5 ]
    box : float or array-like

    Returns
    -------
    np.ndarray, shape (n_frames,)
        Angle in degrees in [0, 180].
    """
    coords_6 = np.asarray(coords_6)
    n_frames = coords_6.shape[0]

    substituent = coords_6[:, 0:3]
    ring = coords_6[:, 3:18].reshape(n_frames, 5, 3)

    box = np.asarray(box)
    if box.ndim == 0:
        box = np.full((n_frames, 3), box)
    elif box.ndim == 1:
        if box.shape[0] == 3:
            box = np.tile(box, (n_frames, 1))
        else:
            raise ValueError("box must be scalar, (3,), or (n_frames, 3)")
    elif box.shape != (n_frames, 3):
        raise ValueError("box must have shape (n_frames, 3)")

    def min_image(vec):
        return vec - box[:, None, :] * np.round(vec / box[:, None, :])

    ref = ring[:, 0:1, :]

    ring_unwrapped = ref + min_image(ring - ref)
    sub_unwrapped = ref[:, 0, :] + (
        substituent - ref[:, 0, :]
        - box * np.round((substituent - ref[:, 0, :]) / box)
    )

    centroid = np.mean(ring_unwrapped, axis=1)

    ring_centered = ring_unwrapped - centroid[:, None, :]
    cov = np.einsum('fni,fnj->fij', ring_centered, ring_centered) / 5.0

    eigvals, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]

    norms = np.linalg.norm(normals, axis=1)
    safe = norms > 1e-12
    normals[safe] /= norms[safe, None]

    to_sub = sub_unwrapped - centroid
    sub_norm = np.linalg.norm(to_sub, axis=1)
    safe2 = sub_norm > 1e-12
    to_sub[safe2] /= sub_norm[safe2, None]
    flip = np.einsum('fi,fi->f', normals, to_sub) < 0
    normals[flip] *= -1

    cos_theta = np.clip(normals[:, 2], -1.0, 1.0)

    angles = np.zeros(n_frames)
    angles[safe] = np.degrees(np.arccos(cos_theta[safe]))

    return angles


def compute_coordination_number(distances):
    d0, n, m = 0.5, 6, 12
    r_ratio = distances / d0
    r_over_d0_n = r_ratio ** n
    r_over_d0_m = r_ratio ** m
    numerator = 1 - r_over_d0_n
    denominator = 1 - r_over_d0_m
    singular = np.abs(denominator) < 1e-10
    with np.errstate(divide='ignore', invalid='ignore'):
        cn_values = np.where(singular, n / m, numerator / denominator)
    return np.sum(cn_values, axis=1)


def compute_vec_cent_angles(coords, box, pbc=(True, True, True)):
    """
    Computes angle between (center -> substituent centroid) vector and z-axis.

    Parameters
    ----------
    coords : (n_frames, 12) array
        Flattened coordinates: 1 center atom + 3 substituents
    box : array-like
    pbc : tuple of bool
    """
    coords = np.asarray(coords)
    n_frames = coords.shape[0]
    center = coords[:, 0:3]
    subs = coords[:, 3:12].reshape(n_frames, 3, 3)

    box = np.asarray(box)
    if box.ndim == 0:
        box = np.full((n_frames, 3), box)
    elif box.ndim == 1:
        if box.shape[0] == 3:
            box = np.tile(box, (n_frames, 1))
        else:
            raise ValueError("box must be scalar, (3,), or (n_frames, 3)")
    elif box.shape != (n_frames, 3):
        raise ValueError("box must have shape (n_frames, 3)")

    pbc = np.asarray(pbc, dtype=bool)
    if pbc.shape != (3,):
        raise ValueError("pbc must be a tuple of length 3")

    # Unwrap each (bonded) substituent relative to the center atom BEFORE
    # averaging -- these trajectories are not pre-processed with -pbc mol, so
    # a naive mean of raw, possibly independently-wrapped positions would be
    # wrong exactly when the molecule straddles a periodic boundary.
    rel = subs - center[:, None, :]
    rel_shift = np.zeros_like(rel)
    rel_shift[:, :, pbc] = box[:, None, pbc] * np.round(rel[:, :, pbc] / box[:, None, pbc])
    subs_unwrapped = center[:, None, :] + (rel - rel_shift)
    centroid = subs_unwrapped.mean(axis=1)
    vecs = centroid - center

    shift = np.zeros_like(vecs)
    shift[:, pbc] = box[:, pbc] * np.round(vecs[:, pbc] / box[:, pbc])
    vecs -= shift

    norms = np.linalg.norm(vecs, axis=1)
    safe = norms > 1e-12
    vecs[safe] /= norms[safe, None]

    cos_theta = np.clip(vecs[:, 2], -1.0, 1.0)
    angles = np.zeros(n_frames)
    angles[safe] = np.degrees(np.arccos(cos_theta[safe]))

    return angles


def compute_acsf(coordinates, box, center_index=0, Rc=6.0, eta=1.0, Rs=0.0, zeta=1.0, lambd=1.0):
    """
    Atom centered symmetry functions (ACSF) (for ML potentials).
    Jorg Behler, J. Chem. Phys. 134, 074106 (2011). doi:10.1063/1.3553717.
    """
    coordinates = np.asarray(coordinates)
    box = np.asarray(box)
    n_frames = coordinates.shape[0]
    n_atoms = coordinates.shape[1] // 3
    coords = coordinates.reshape(n_frames, n_atoms, 3)

    if box.ndim == 0:
        box = np.full((n_frames, 3), box)
    elif box.ndim == 1:
        if box.shape[0] == 3:
            box = np.tile(box, (n_frames, 1))
        else:
            raise ValueError("box must be scalar or shape (3,)")
    elif box.shape != (n_frames, 3):
        raise ValueError(f"box must have shape (n_frames, 3), got {box.shape}")

    def min_image_vec(vec):
        return vec - box[:, None, :] * np.round(vec / box[:, None, :])

    def min_image_pair(vec):
        return vec - box[:, None, None, :] * np.round(vec / box[:, None, None, :])

    rij_vecs = coords - coords[:, center_index:center_index+1, :]
    rij_vecs = min_image_vec(rij_vecs)
    rij = np.linalg.norm(rij_vecs, axis=2)
    fc = np.where(rij <= Rc, 0.5 * (np.cos(np.pi * rij / Rc) + 1.0), 0.0)

    rij[:, center_index] = 1.0
    fc[:, center_index] = 0.0
    G2 = np.sum(np.exp(-eta * (rij - Rs)**2) * fc, axis=1)

    rij_i = rij[:, :, None]
    rij_k = rij[:, None, :]
    vec_j = rij_vecs[:, :, None, :]
    vec_k = rij_vecs[:, None, :, :]
    dot = np.sum(vec_j * vec_k, axis=-1)
    denom = rij_i * rij_k
    denom = np.where(denom < 1e-12, 1e-12, denom)
    cos_theta = np.clip(dot / denom, -1.0, 1.0)

    rjk_vec = coords[:, :, None, :] - coords[:, None, :, :]
    rjk_vec = min_image_pair(rjk_vec)
    rjk = np.linalg.norm(rjk_vec, axis=-1)
    fc_jk = np.where(rjk <= Rc, 0.5 * (np.cos(np.pi * rjk / Rc) + 1.0), 0.0)

    fc_ij = fc[:, :, None]
    fc_ik = fc[:, None, :]
    mask = (fc_ij > 0) & (fc_ik > 0) & (fc_jk > 0)

    idx = np.arange(n_atoms)
    not_center = idx != center_index
    mask &= not_center[None, :, None]
    mask &= not_center[None, None, :]
    mask &= (idx[None, :, None] != idx[None, None, :])

    G4_term = (
        2**(1 - zeta)
        * (1 + lambd * cos_theta)**zeta
        * np.exp(-eta * (rij_i**2 + rij_k**2 + rjk**2))
        * fc_ij * fc_ik * fc_jk
    )
    G4_term *= mask
    G4 = 0.5 * np.sum(G4_term, axis=(1, 2))

    return G2, G4


def compute_signed_volume_normalized(coords, box):
    """
    Compute normalized signed volume (scalar triple product) with 3D PBC.

    Parameters
    ----------
    coords : (n_frames, 15)  1 central atom + 4 surrounding atoms
    box : scalar, (3,), or (n_frames, 3)
    """
    coords = np.asarray(coords)
    n_frames = coords.shape[0]
    if coords.shape[1] != 15:
        raise ValueError("Each frame must have 15 numbers (1 center + 4 atoms)")
    coords = coords.reshape(n_frames, 5, 3)

    box = np.asarray(box)
    if box.ndim == 0:
        box = np.full((n_frames, 3), box)
    elif box.ndim == 1:
        if box.shape[0] == 3:
            box = np.tile(box, (n_frames, 1))
        else:
            raise ValueError("box must be scalar or shape (3,) or (n_frames, 3)")
    elif box.shape != (n_frames, 3):
        raise ValueError("box must have shape (n_frames, 3)")

    def min_image(vec):
        return vec - box[:, None, :] * np.round(vec / box[:, None, :])

    r0 = coords[:, 0:1, :]

    coords_unwrapped = r0 + min_image(coords - r0)

    r1 = coords_unwrapped[:, 1, :] - coords_unwrapped[:, 0, :]
    r2 = coords_unwrapped[:, 2, :] - coords_unwrapped[:, 0, :]
    r3 = coords_unwrapped[:, 3, :] - coords_unwrapped[:, 0, :]

    numerator = np.einsum('ij,ij->i', r1, np.cross(r2, r3))

    denom = (
        np.linalg.norm(r1, axis=1)
        * np.linalg.norm(r2, axis=1)
        * np.linalg.norm(r3, axis=1)
    )
    volumes = np.zeros(n_frames)
    mask = denom > 1e-12
    volumes[mask] = numerator[mask] / denom[mask]

    return volumes


def compute_tetrahedrality(coords, box):
    """
    Compute tetrahedral distortion parameter with 3D PBC.

    Parameters
    ----------
    coords : (n_frames, 15)  1 central atom + 4 surrounding atoms
    box : scalar, (3,), or (n_frames, 3)

    Returns
    -------
    q_values : (n_frames,)  q = 0 is ideal tetrahedral geometry
    """
    coords = np.asarray(coords)
    n_frames = coords.shape[0]

    if coords.shape[1] != 15:
        raise ValueError("Each frame must have 15 numbers (1 center + 4 atoms)")

    coords = coords.reshape(n_frames, 5, 3)
    box = np.asarray(box)
    if box.ndim == 0:
        box = np.full((n_frames, 3), box)
    elif box.ndim == 1:
        if box.shape[0] == 3:
            box = np.tile(box, (n_frames, 1))
        else:
            raise ValueError("box must be scalar or shape (3,) or (n_frames,3)")
    elif box.shape != (n_frames, 3):
        raise ValueError("box must have shape (n_frames,3)")

    def min_image(vec):
        return vec - box[:, None, :] * np.round(vec / box[:, None, :])

    r0 = coords[:, 0:1, :]
    coords_unwrapped = r0 + min_image(coords - r0)

    vectors = coords_unwrapped[:, 1:, :] - coords_unwrapped[:, 0:1, :]

    norms = np.linalg.norm(vectors, axis=2, keepdims=True)
    valid = np.all(norms > 1e-12, axis=(1, 2))
    unit_vectors = np.zeros_like(vectors)
    unit_vectors[valid] = vectors[valid] / norms[valid]

    cos_matrix = np.einsum('fik,fjk->fij', unit_vectors, unit_vectors)

    target = -1.0 / 3.0
    q_values = np.zeros(n_frames)

    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

    for i, j in pairs:
        q_values += (cos_matrix[:, i, j] - target)**2

    q_values *= 3.0 / 8.0
    q_values[~valid] = np.nan

    return q_values


def _normalize_box(box, n_frames):
    """Broadcast a scalar / (3,) / (n_frames, 3) box to (n_frames, 3)."""
    box = np.asarray(box, dtype=float)
    if box.ndim == 0:
        return np.full((n_frames, 3), box)
    if box.ndim == 1:
        if box.shape[0] != 3:
            raise ValueError("box must be scalar, (3,), or (n_frames, 3)")
        return np.tile(box, (n_frames, 1))
    if box.shape != (n_frames, 3):
        raise ValueError(f"box must have shape ({n_frames}, 3), got {box.shape}")
    return box


def _min_image(vec, box):
    """
    Minimum-image convention. `vec` has shape (n_frames, 3) or (n_frames, n, 3);
    `box` is (n_frames, 3) and is broadcast along the leading frame axis.
    """
    shape = [box.shape[0]] + [1] * (vec.ndim - 2) + [3]
    b = box.reshape(shape)
    return vec - b * np.round(vec / b)


def _unit(vecs):
    """Normalise along the last axis, leaving near-zero vectors at zero."""
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    out = np.zeros_like(vecs)
    np.divide(vecs, norms, out=out, where=norms > 1e-12)
    return out


def compute_body_frame(coords_tetra, box):
    """
    Right-handed body frame anchored on the proline stereocenter.

    Parameters
    ----------
    coords_tetra : (n_frames, 15)  [CA, N, C, CB, HA]
    box : scalar, (3,), or (n_frames, 3)

    Returns
    -------
    ca : (n_frames, 3)      position of CA, the stereocenter
    normal : (n_frames, 3)  unit PSEUDOVECTOR n = (N - CA) x (C - CA)
    axis : (n_frames, 3)    unit molecular axis (C - N), a true vector
    """
    coords = np.asarray(coords_tetra, dtype=float)
    n_frames = coords.shape[0]
    if coords.shape[1] != 15:
        raise ValueError("Each frame must have 15 numbers (CA, N, C, CB, HA)")
    coords = coords.reshape(n_frames, 5, 3)
    box = _normalize_box(box, n_frames)

    ca = coords[:, 0, :]
    rel = _min_image(coords - ca[:, None, :], box)

    e1 = rel[:, 1, :]
    e2 = rel[:, 2, :]
    normal = _unit(np.cross(e1, e2))
    axis = _unit(e2 - e1)
    return ca, normal, axis


#: Radial shell edges (nm) for the shell-resolved handed coordination number.
#: Chosen to bracket the sign crossover described in `compute_handed_cn`:
#: close contact, the intermediate range where the preference reverses, and the
#: outer range where discrimination dies away (Nandi's dU vanishes past ~1 nm).
HCN_SHELL_EDGES = (0.0, 0.5, 0.8, 1.2)

#: Column-name suffixes for the shells above, in the same order.
HCN_SHELL_NAMES = ('s1', 's2', 's3')

#: Choline N+ within this distance (nm) of a permeant acceptor counts as a
#: contact (PRO_chol_O, PRO_chol_N).  The methyls keep N+ about 0.35-0.45 nm
#: from an oxygen it touches, so this takes the first shell and no more.
CHOLINE_CUTOFF = 0.45


def compute_handed_cn(coords_tetra, coords_lipid, box, d0=0.5, n_exp=6, m_exp=12,
                      shell_edges=None):
    """
    Handed (pseudoscalar) coordination number.

        hCN = sum_j  w(r_j) * (n . d_j) / r_j

    For the default n_exp=6, m_exp=12 the switching function collapses exactly
    to w(r) = 1 / (1 + (r/d0)^6) - the special case below is that expression's
    value at r = d0 - so hCN is dominated by the closest contacts: w is 0.50 at
    r = d0, 0.081 at 1.5*d0 and 0.015 at 2*d0.

    That weighting matters more than it looks. The chiral discrimination this
    CV exists to detect *changes sign* with separation: homochiral preference
    at close contact, heterochiral at intermediate separation (Nandi &
    Vollhardt, Curr Opin Colloid Interface Sci 13 (2008) 40-46). An
    r-integrated sum therefore averages across the crossover and partially
    cancels itself - which is consistent with Nandi's own numbers for
    carvone:DPPC, where the pointwise discrimination spans +15 to -10 kT over
    separation and mutual azimuth but is only 0.1 kT at the potential minimum
    (J Phys Chem A 107 (2003) 4588).

    Passing `shell_edges` returns the same signed cosines resolved into radial
    shells, which leaves the crossover visible instead of integrating over it.
    The shell sums are deliberately *unweighted*: suppressing the intermediate
    range is exactly what the switching function does wrong here.

    Returns
    -------
    handed      : (n_frames,)  switching-weighted signed sum (unchanged)
    nearest_cos : (n_frames,)  signed cosine of the closest neighbour
    nearest_r   : (n_frames,)  distance to that closest neighbour, NaN if none
    shells      : (n_frames, len(shell_edges) - 1) unweighted signed sums, or
                  None when shell_edges is None. An empty shell gives 0.0,
                  which reads correctly as "no handed bias from this range".
    """
    ca, normal, _ = compute_body_frame(coords_tetra, box)

    lip = np.asarray(coords_lipid, dtype=float)
    n_frames = lip.shape[0]
    lip = lip.reshape(n_frames, -1, 3)
    box = _normalize_box(box, n_frames)

    if lip.shape[1] == 0:
        # An empty selection has no nearest neighbour to argmin over.
        empty = np.full(n_frames, np.nan)
        n_shells = 0 if shell_edges is None else len(shell_edges) - 1
        return (np.zeros(n_frames), empty, empty,
                None if shell_edges is None else np.zeros((n_frames, n_shells)))

    d = _min_image(lip - ca[:, None, :], box)
    r = np.linalg.norm(d, axis=-1)

    ratio = r / d0
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        numerator = 1.0 - ratio ** n_exp
        denominator = 1.0 - ratio ** m_exp
        w = np.where(np.abs(denominator) < 1e-10, n_exp / m_exp, numerator / denominator)
    w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)

    safe = r > 1e-12
    cos_signed = np.zeros_like(r)
    np.divide(np.einsum('fi,fji->fj', normal, d), r, out=cos_signed, where=safe)

    handed = np.sum(w * cos_signed, axis=1)

    has_any = np.any(safe, axis=1)
    nearest = np.argmin(np.where(safe, r, np.inf), axis=1)
    rows = np.arange(n_frames)
    nearest_cos = np.where(has_any, cos_signed[rows, nearest], np.nan)
    nearest_r = np.where(has_any, r[rows, nearest], np.nan)

    shells = None
    if shell_edges is not None:
        edges = np.asarray(shell_edges, dtype=float)
        shells = np.empty((n_frames, len(edges) - 1))
        for k in range(len(edges) - 1):
            in_shell = safe & (r >= edges[k]) & (r < edges[k + 1])
            shells[:, k] = np.sum(np.where(in_shell, cos_signed, 0.0), axis=1)

    return handed, nearest_cos, nearest_r, shells


def compute_signed_azimuth(coords_tetra, coords_lipid, box):
    """
    Signed azimuthal angle about the membrane normal between the proline
    molecular axis (N -> C) and the vector from the stereocenter to the
    nearest lipid phosphorus, both projected into the membrane plane.

    The sense of rotation is taken about lab +z, so the sign is odd under
    two operations: the mirror image (the other enantiomer) and a run that
    entered from the other face (a 180-degree turn about x sends +z to -z).
    Between enantiomers that entered from the SAME face, negate one of them;
    between enantiomers that entered from OPPOSITE faces the two sign changes
    cancel, and the leaflet-swapped columns compare as they are.
    """
    ca, _, axis = compute_body_frame(coords_tetra, box)

    lip = np.asarray(coords_lipid, dtype=float)
    n_frames = lip.shape[0]
    lip = lip.reshape(n_frames, -1, 3)
    box = _normalize_box(box, n_frames)

    d = _min_image(lip - ca[:, None, :], box)
    r = np.linalg.norm(d, axis=-1)
    nearest = np.argmin(np.where(r > 1e-12, r, np.inf), axis=1)
    lvec = d[np.arange(n_frames), nearest]

    px, py = axis[:, 0], axis[:, 1]
    lx, ly = lvec[:, 0], lvec[:, 1]
    cross_z = px * ly - py * lx
    dot = px * lx + py * ly

    return np.degrees(np.arctan2(cross_z, dot))


def compute_local_chain_tilt(pro_xy, coords_c2, coords_cc, z_mid, box, radius=1.0):
    """
    Tilt of the acyl-chain region relative to the glycerol region, locally.

    Nandi's effective-pair-potential geometry has two orientational
    coordinates, not one: the mutual azimuth (see `compute_signed_azimuth`) and
    the tilt mu of the lipid tail with respect to the surface normal, which he
    fixes at the GIXD value of 24.91 deg. In a simulation mu fluctuates and can
    be measured - but only as a *local average*, not per lipid, because the
    CN_*.ndx groups cannot be paired by index (see below). A local average is
    in any case the closer analogue of what Nandi uses, since the GIXD tilt is
    a collective monolayer property rather than a single-molecule one.

    Chain carbons are selected geometrically rather than by leaflet label, and
    `coords_cc` is therefore expected to hold *both* leaflets' chain atoms
    pooled. The CN_*.ndx leaflet groups are cut by a static z threshold at
    frame 0, which is exact for the headgroup and glycerol markers (C2, P, N,
    O22, O32 all split 55/55 in DOPC) but not for the deep chain carbons: C210
    splits 54/56 and C310 51/59, because chains from opposing leaflets
    interdigitate across the midplane. Trusting those labels here would let a
    handful of far-leaflet carbons into the mean and tilt it. Instead a chain
    atom counts toward this leaflet only if it lies in the z band between the
    midplane and the local glycerol layer, which is where that leaflet's chains
    are by construction and where the other leaflet's are not.

    Both means are taken over atoms within `radius` of the permeant *in the
    membrane plane*, so the same local patch contributes to each and the tilt
    reported is the one the permeant actually sits in. Selecting laterally
    rather than in 3D is deliberate: the chain extends along z, so a 3D cutoff
    would pick the C2 and C210 of different lipids.

    Parameters
    ----------
    z_mid : (n_frames,) local bilayer midplane, e.g. the mean of the two
            leaflet phosphorus z values from `compute_local_deformation`.

    Returns
    -------
    cos_tilt : (n_frames,)  cosine between the mean-C2 -> mean-CC vector and
               +z. Where fewer than `min_count` atoms of either group qualify,
               the whole-leaflet tilt is substituted rather than NaN, which
               keeps a sparse patch from voiding the frame for every
               downstream analysis that requires all-finite rows.
    count    : (n_frames,)  number of C2 atoms in range, as a float, so the
               substituted frames can be identified after the fact.
    """
    min_count = 3

    c2 = np.asarray(coords_c2, dtype=float)
    n_frames = c2.shape[0]
    c2 = c2.reshape(n_frames, -1, 3)
    cc = np.asarray(coords_cc, dtype=float).reshape(n_frames, -1, 3)
    box = _normalize_box(box, n_frames)
    z_mid = np.asarray(z_mid, dtype=float).reshape(n_frames)

    pro_xy = np.asarray(pro_xy, dtype=float).reshape(n_frames, -1)[:, :2]
    bxy = box[:, None, :2]

    def _in_range(group):
        dxy = group[:, :, :2] - pro_xy[:, None, :]
        dxy = dxy - bxy * np.round(dxy / bxy)
        return np.linalg.norm(dxy, axis=-1) < radius

    def _mean_pos(group, mask):
        count = mask.sum(axis=1)
        total = np.where(mask[:, :, None], group, 0.0).sum(axis=1)
        return total / np.maximum(count, 1)[:, None], count

    lat_c2 = _in_range(c2)
    n_c2 = lat_c2.sum(axis=1)

    # The glycerol layer this tilt belongs to, from the local patch where there
    # is one and from the whole leaflet otherwise.
    z_ref_local, _ = _mean_pos(c2, lat_c2)
    z_ref = np.where(n_c2 >= min_count, z_ref_local[:, 2], c2[:, :, 2].mean(axis=1))

    # Chain atoms of *this* leaflet: between the midplane and its glycerols.
    lo = np.minimum(z_mid, z_ref)[:, None]
    hi = np.maximum(z_mid, z_ref)[:, None]
    band = (cc[:, :, 2] >= lo) & (cc[:, :, 2] <= hi)
    m_cc = _in_range(cc) & band

    # Means are taken on raw coordinates: both groups sit in the same periodic
    # image as the permeant by construction of the lateral cutoff, and the
    # difference below is what carries the tilt.
    mean_cc, n_cc = _mean_pos(cc, m_cc)
    mean_c2, _ = _mean_pos(c2, lat_c2)
    vec_local = mean_cc - mean_c2

    mean_cc_all, n_cc_all = _mean_pos(cc, band)
    vec_global = mean_cc_all - c2.mean(axis=1)
    vec_global = np.where((n_cc_all >= 1)[:, None], vec_global, 0.0)

    ok = (n_c2 >= min_count) & (n_cc >= min_count)
    vec = np.where(ok[:, None], vec_local, vec_global)
    return _unit(vec)[:, 2], n_c2.astype(float)


def compute_local_swirl(pro_xy, coords_base, coords_tip, box, radius=1.0, min_count=3):
    """
    How far the lipids around the permeant are turned about it, one way or
    the other.

    For each lipid whose `base` atom lies within `radius` of the permeant in
    the membrane plane: r_hat, the in-plane unit vector from the permeant to
    that atom, and t_hat, the unit base -> tip vector of the same lipid
    (P -> N for the headgroup, P -> C2 for the glycerol).  The swirl is the
    mean of (r_hat x t_hat) . z over those lipids: +1 if every vector points
    anticlockwise about the permeant seen from +z, -1 clockwise, 0 for no
    net turn - which is what a radial or random arrangement gives, and what
    any arrangement around an achiral permeant in an achiral membrane gives
    on average.

    It is a pseudoscalar about lab +z, so it changes sign under a mirror
    image and under the face flip (a 180-degree turn about x sends +z to
    -z): between enantiomers that entered from opposite faces the two cancel,
    as for PRO_azim_*.  `coords_base` and `coords_tip` must list the same
    lipids in the same order.  Fewer than `min_count` lipids in range give
    0, so the column stays finite for the analyses that drop rows with NaN.

    Returns (n_frames,) swirl.
    """
    base = np.asarray(coords_base, dtype=float)
    n_frames = base.shape[0]
    base = base.reshape(n_frames, -1, 3)
    tip = np.asarray(coords_tip, dtype=float).reshape(n_frames, -1, 3)
    if tip.shape != base.shape:
        raise ValueError("base and tip must hold the same lipids")
    box = _normalize_box(box, n_frames)
    pro_xy = np.asarray(pro_xy, dtype=float).reshape(n_frames, -1)[:, :2]

    d = base[:, :, :2] - pro_xy[:, None, :]
    d = d - box[:, None, :2] * np.round(d / box[:, None, :2])
    r = np.linalg.norm(d, axis=-1)
    near = (r < radius) & (r > 1e-9)
    r_hat = d / np.where(r > 1e-9, r, 1.0)[..., None]
    t = _min_image(tip - base, box)
    t_hat = _unit(t)
    turn = r_hat[..., 0] * t_hat[..., 1] - r_hat[..., 1] * t_hat[..., 0]
    count = near.sum(axis=1)
    mean = np.where(near, turn, 0.0).sum(axis=1) / np.maximum(count, 1)
    return np.where(count >= min_count, mean, 0.0)


def intramolecular_distance(coords, i, j, box):
    """Distance (nm) between atoms i and j of a small group (n_frames, k*3)."""
    xyz = np.asarray(coords, dtype=float)
    n_frames = xyz.shape[0]
    xyz = xyz.reshape(n_frames, -1, 3)
    v = _min_image(xyz[:, j, :] - xyz[:, i, :], _normalize_box(box, n_frames))
    return np.linalg.norm(v, axis=1)


def compute_group_orientations(coords_cn_ref, coords_ring, box):
    """
    Which face of the permeant is turned along the membrane normal.

    Nandi enumerates four discrete 'modes' of the odorant relative to the
    lipid, differing in which molecular group is directed toward the interface,
    and finds that the *sign* of the chiral discrimination differs between them
    - modes I and II favour one enantiomer, III and IV the other (Table 2 of
    J Phys Chem A 107 (2003) 4588). Averaging over modes therefore cancels much
    of the effect; these cosines let an analysis condition on the mode instead.

    Each is the cosine between +z and a vector from the stereocentre CA to one
    group: the pyrrolidine ring centroid, the carboxyl oxygen O01, and the ring
    nitrogen N.

    Like `compute_signed_azimuth`, the sign is taken about the lab +z axis, so
    these are leaflet-conventioned: a configuration and its mirror image across
    the bilayer midplane give opposite values. Compare them within a leaflet.

    Parameters
    ----------
    coords_cn_ref : (n_frames, 5, 3) or (n_frames, 15)  CA, O01, N, HA, CD
    coords_ring   : (n_frames, 15)                      CA, CB, CG, CD, N

    Returns
    -------
    (cos_ring, cos_O, cos_N) : each (n_frames,)
    """
    ref = np.asarray(coords_cn_ref, dtype=float)
    n_frames = ref.shape[0]
    ref = ref.reshape(n_frames, -1, 3)
    ring = np.asarray(coords_ring, dtype=float).reshape(n_frames, -1, 3)
    box = _normalize_box(box, n_frames)

    ca = ref[:, 0, :]
    # The ring is a bonded group that may straddle a periodic boundary, so it
    # is unwrapped relative to its own first atom before the centroid is taken.
    ring_rel = _min_image(ring - ring[:, 0:1, :], box)
    v_ring = ring_rel.mean(axis=1)

    v_o = _min_image(ref[:, 1, :] - ca, box)
    v_n = _min_image(ref[:, 2, :] - ca, box)

    return tuple(_unit(v)[:, 2] for v in (v_ring, v_o, v_n))


def compute_cremer_pople(coords_ring, box):
    """
    Cremer-Pople puckering coordinates of the 5-membered pyrrolidine ring.
    Reference: Cremer, D.; Pople, J. A. J. Am. Chem. Soc. 1975, 97, 1354.
    """
    coords = np.asarray(coords_ring, dtype=float)
    n_frames = coords.shape[0]
    if coords.shape[1] != 15:
        raise ValueError("Each frame must have 15 numbers (5 ring atoms)")
    coords = coords.reshape(n_frames, 5, 3)
    box = _normalize_box(box, n_frames)

    ref = coords[:, 0:1, :]
    ring = ref + _min_image(coords - ref, box)
    centroid = ring.mean(axis=1)
    rel = ring - centroid[:, None, :]

    j = np.arange(5)
    r1 = np.einsum('fjc,j->fc', rel, np.sin(2.0 * np.pi * j / 5.0))
    r2 = np.einsum('fjc,j->fc', rel, np.cos(2.0 * np.pi * j / 5.0))
    normal = _unit(np.cross(r1, r2))

    z = np.einsum('fjc,fc->fj', rel, normal)

    scale = np.sqrt(2.0 / 5.0)
    a = scale * np.sum(z * np.cos(4.0 * np.pi * j / 5.0), axis=1)
    b = -scale * np.sum(z * np.sin(4.0 * np.pi * j / 5.0), axis=1)

    q2 = np.hypot(a, b)
    phi2 = np.degrees(np.arctan2(b, a))
    return q2, phi2


def compute_local_deformation(pro_xy, coords_p, box, z_mid, radius=1.0, min_count=3):
    """
    Local height of one leaflet's phosphate layer around the permeant.

    The local patch is every phosphate within `radius` of the permeant in the
    membrane plane, topped up with the laterally nearest ones until it holds
    `min_count`. An earlier version had no top-up and fell back to the leaflet
    mean when the disc was empty, so the deformation read exactly 0 - and an
    empty disc is what a permeant that has pushed the headgroups aside
    produces. The distortion being measured was reported as its absence, and
    the frames could not be identified afterwards because the count was
    discarded.

    Parameters
    ----------
    z_mid : (n_frames,) bilayer midplane, used only to tell which way is
            "into the membrane" for `deepest`.

    Returns
    -------
    deformation : (n_frames,) local mean z minus the leaflet mean z.
    local_z     : (n_frames,) local mean z.
    deepest     : (n_frames,) z of the patch phosphate furthest toward the
                  midplane, minus the leaflet mean z. Same raw-z sign as
                  `deformation`: negative for an upper leaflet pulled down,
                  positive for a lower one pulled up. A single headgroup
                  dragged in by the permeant shows here undiluted, where the
                  patch mean averages it with its neighbours.
    count       : (n_frames,) phosphates inside `radius`, as a float. Below
                  `min_count` the patch was topped up from further out.
    """
    p = np.asarray(coords_p, dtype=float)
    n_frames = p.shape[0]
    p = p.reshape(n_frames, -1, 3)
    box = _normalize_box(box, n_frames)
    z_mid = np.asarray(z_mid, dtype=float).reshape(n_frames)

    pro_xy = np.asarray(pro_xy, dtype=float).reshape(n_frames, -1)[:, :2]

    dxy = p[:, :, :2] - pro_xy[:, None, :]
    bxy = box[:, None, :2]
    dxy = dxy - bxy * np.round(dxy / bxy)
    r_xy = np.linalg.norm(dxy, axis=-1)

    k = min(min_count, p.shape[1])
    kth = np.partition(r_xy, k - 1, axis=1)[:, k - 1]
    inside = r_xy < radius
    mask = inside | (r_xy <= kth[:, None])

    z = p[:, :, 2]
    global_z = z.mean(axis=1)
    local_z = np.where(mask, z, 0.0).sum(axis=1) / mask.sum(axis=1)

    lowest = np.where(mask, z, np.inf).min(axis=1)
    highest = np.where(mask, z, -np.inf).max(axis=1)
    deepest = np.where(z_mid < global_z, lowest, highest)

    return (local_z - global_z, local_z, deepest - global_z,
            inside.sum(axis=1).astype(float))


#: Shortest membrane undulation, in nm, that counts as curvature rather than
#: single-lipid protrusion; membrane-spatial's -curvature-wavelength default.
CURV_WAVELENGTH = 2.0


def compute_local_curvature(pro_xy, coords_p, box, wavelength=CURV_WAVELENGTH):
    """
    Mean curvature H of one leaflet's phosphate surface, under the permeant.

    Each frame's leaflet is fitted with the same low-pass periodic Fourier
    surface membrane-spatial uses for `-curvature-method fourier` (modes of
    wavelength >= `wavelength` only), and H is evaluated analytically at the
    permeant's lateral position. That is a curvature *of the membrane* at the
    permeant, not of whichever phosphates happen to be closest, so it stays
    defined when the permeant has cleared its own patch.

    A leaflet with fewer phosphates than the series has coefficients cannot
    determine the fit; rather than write NaN (which voids the frame for every
    analysis that needs all-finite rows) the cutoff is lengthened until it
    can. With no mode left the fitted surface is flat and H is 0, which is
    then the honest answer at that resolution.

    Sign follows the raw z axis (Monge gauge, z up): a dimple in the upper
    leaflet under the permeant is H > 0, the matching bulge of the lower
    leaflet toward the core H < 0. Units are 1/nm.
    """
    # membrane_spatial imports MDAnalysis at module level; by the time any
    # CV is computed it has been loaded already, so this costs nothing.
    from .membrane_spatial import _fourier_modes, _monge_curvature

    p = np.asarray(coords_p, dtype=float)
    n_frames = p.shape[0]
    p = p.reshape(n_frames, -1, 3)
    box = _normalize_box(box, n_frames)
    pro_xy = np.asarray(pro_xy, dtype=float).reshape(n_frames, -1)[:, :2]
    n_p = p.shape[1]

    H = np.zeros(n_frames)
    for f in range(n_frames):
        lx, ly = box[f, 0], box[f, 1]
        cut = wavelength
        q = _fourier_modes(lx, ly, cut)
        while len(q) and n_p < 1 + 2 * len(q):
            cut *= 1.25
            q = _fourier_modes(lx, ly, cut)
        if not len(q):
            continue

        phase = p[f, :, :2] @ q.T
        A = np.hstack([np.ones((n_p, 1)), np.cos(phase), np.sin(phase)])
        coef, *_ = np.linalg.lstsq(A, p[f, :, 2], rcond=None)
        a, b = coef[1:1 + len(q)], coef[1 + len(q):]

        ph = q @ pro_xy[f]
        d1 = -np.sin(ph) * a + np.cos(ph) * b
        d2 = -np.cos(ph) * a - np.sin(ph) * b
        qx, qy = q[:, 0], q[:, 1]
        H[f], _ = _monge_curvature(d1 @ qx, d1 @ qy, d2 @ qx**2, d2 @ qy**2,
                                   d2 @ (qx * qy))
    return H


#: Water O-O distance (nm) for two waters to count as hydrogen-bonded in a
#: wire: the first minimum of the TIP3P oxygen-oxygen g(r).
WIRE_OO_CUTOFF = 0.35


def compute_water_wire(orp_pos, water_o, z_top, z_bot, box3, cutoff=WIRE_OO_CUTOFF):
    """
    Whether a chain of water links the permeant to water outside the core.

    Water counts near the permeant (Water, Water_06, Water_10) cannot tell a
    hydrated pocket that is cut off from the solvent from a wire that reaches
    it, and a connected wire is what lets a polar permeant stay hydrated on
    its way in. This follows the hydrogen-bond network instead: waters whose
    oxygens lie within `cutoff` are linked, the permeant's own first shell
    (any permeant atom within `cutoff`) is the start, and the search runs
    through core waters only.

    The core is the slab between the two leaflets' glycerol planes, `z_top`
    and `z_bot`. Water beyond them hydrates the headgroups and is joined to
    the bulk in practice, so it is where a wire ends; placing the boundary at
    the phosphates instead would count the headgroup water network as part of
    the defect, and every permeant in the headgroup region would sit in one
    huge "cluster". With the permeant itself outside the core, any water
    contact is a wire.

    Returns
    -------
    wire    : 1.0 if the permeant's water reaches a non-core water, else 0.0.
    cluster : number of core waters connected to the permeant through core
              waters - the size of the water defect it carries.
    """
    from scipy.spatial import cKDTree

    box3 = np.asarray(box3, dtype=float)[:3]
    water_o = np.asarray(water_o, dtype=float)
    mid = 0.5 * (z_top + z_bot)
    half = 0.5 * abs(z_top - z_bot)
    dz = water_o[:, 2] - mid
    dz -= box3[2] * np.round(dz / box3[2])
    core = np.abs(dz) < half

    def _wrap(pos):
        w = np.mod(pos, box3)
        # float `%` can round a tiny negative coordinate up to exactly L,
        # which cKDTree's periodic box rejects.
        return np.where(w >= box3, w - box3, w)

    tree = cKDTree(_wrap(water_o), boxsize=box3)
    shell = set()
    for hits in tree.query_ball_point(_wrap(np.asarray(orp_pos, dtype=float)), cutoff):
        shell.update(hits)

    wire = any(not core[i] for i in shell)
    seen = {i for i in shell if core[i]}
    frontier = list(seen)
    while frontier:
        nxt = []
        for hits in tree.query_ball_point(_wrap(water_o[frontier]), cutoff):
            for j in hits:
                if not core[j]:
                    wire = True
                elif j not in seen:
                    seen.add(j)
                    nxt.append(j)
        frontier = nxt
    return float(wire), float(len(seen))


# ── New helpers replacing the gmx-specific machinery ──────────────────────────

def compute_com_unwrapped(coords, masses, box):
    """
    Mass-weighted center of mass of a single, bonded (small) group of atoms,
    unwrapping every atom relative to the group's own first atom before
    averaging. These trajectories are not pre-processed with -pbc mol/whole,
    so a naive mean of raw positions is wrong exactly when the group
    straddles a periodic boundary -- rare for a group this size, but not
    impossible, and unwrapping first costs nothing.

    Only meaningful for atoms belonging to ONE molecule (there is a single
    "first atom" to anchor to); do not use this for a COM built from many
    unrelated molecules (e.g. one marker atom per lipid) -- see the note in
    gather_path_arrays' zcom handling for why that case has no equivalent
    fix.
    """
    n_frames = coords.shape[0]
    box = _normalize_box(box, n_frames)
    ref = coords[:, 0:1, :]
    unwrapped = ref + _min_image(coords - ref, box)
    w = masses / masses.sum()
    com = np.einsum('a,fac->fc', w, unwrapped)
    return com, unwrapped


def compute_rg(coords, masses, box):
    """Mass-weighted radius of gyration, matching gmx gyrate's default."""
    com, unwrapped = compute_com_unwrapped(coords, masses, box)
    disp = unwrapped - com[:, None, :]
    rg2 = np.einsum('a,fa->f', masses, np.sum(disp**2, axis=-1)) / masses.sum()
    return np.sqrt(rg2)


def compute_rmsd_series(coords, ref_coords, box):
    """
    Least-squares-superposition RMSD per frame, matching gmx rms's default.

    Unwraps the (few, bonded) moving atoms relative to their own first atom
    first: gmx rms itself does no such reconstruction either, so this is a
    deliberate hardening over the original rather than parity with it --
    ORP's 3-atom backbone is small enough that a PBC split is rare, but not
    impossible over a long trajectory, and the fix is nearly free here.
    """
    n = coords.shape[0]
    b = _normalize_box(box, n)
    ref0 = coords[:, 0:1, :]
    coords_unwrapped = ref0 + _min_image(coords - ref0, b)
    return np.array([mda_rmsd(coords_unwrapped[i], ref_coords, superposition=True)
                      for i in range(n)])


def compute_bonded_angle(coords, box):
    """Angle a-b-c (degrees) for 3 explicit atoms, PBC-corrected bond vectors."""
    n = coords.shape[0]
    xyz = coords.reshape(n, 3, 3)
    b = _normalize_box(box, n)
    v1 = _min_image(xyz[:, 0, :] - xyz[:, 1, :], b)
    v2 = _min_image(xyz[:, 2, :] - xyz[:, 1, :], b)
    cos = (np.einsum('fi,fi->f', v1, v2)
           / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def compute_dihedral_series(coords, box):
    """Standard (IUPAC-convention) dihedral a-b-c-d in degrees, PBC-corrected."""
    n = coords.shape[0]
    xyz = coords.reshape(n, 4, 3)
    b = _normalize_box(box, n)
    b0 = _min_image(xyz[:, 0, :] - xyz[:, 1, :], b)
    b1 = _min_image(xyz[:, 2, :] - xyz[:, 1, :], b)
    b2 = _min_image(xyz[:, 3, :] - xyz[:, 2, :], b)
    b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - np.einsum('fi,fi->f', b0, b1n)[:, None] * b1n
    w = b2 - np.einsum('fi,fi->f', b2, b1n)[:, None] * b1n
    x = np.einsum('fi,fi->f', v, w)
    y = np.einsum('fi,fi->f', np.cross(b1n, v), w)
    return np.degrees(np.arctan2(y, x))


def group_distances(ref_pos, sel_pos, box):
    """Per-frame distances from one reference atom to each of several selection
    atoms, PBC-corrected -- the same array shape gmx pairdist's -o used to give."""
    diff = sel_pos - ref_pos[:, None, :]
    diff = _min_image(diff, _normalize_box(box, diff.shape[0]))
    return np.linalg.norm(diff, axis=-1)


def count_atoms_within(orp_pos, target_pos, box6, radius):
    """
    Number of target atoms with at least one ORP atom within `radius` --
    matches gmx select's atom-based (not residue/COM-based) "within R of SEL".
    """
    pairs = capped_distance(orp_pos, target_pos, max_cutoff=radius, box=box6,
                             return_distances=False)
    if pairs.shape[0] == 0:
        return 0
    return len(np.unique(pairs[:, 1]))


def _hbond_angle_deg(h_pos, d_pos, a_pos, box3):
    """Hydrogen-Donor-Acceptor angle (degrees) for one donor/H and several
    candidate acceptors, orthorhombic minimum image (consistent with the rest
    of this file's PBC handling).

    The D->H bond is minimum-imaged too: the xtc frames are not made whole,
    so a donor and its hydrogen can sit on opposite faces of the box, and the
    raw difference then points across the box instead of along the bond."""
    v1 = h_pos - d_pos
    v1 = v1 - box3 * np.round(v1 / box3)
    v1 = v1 / np.linalg.norm(v1)
    v2 = a_pos - d_pos[None, :]
    v2 = v2 - box3 * np.round(v2 / box3)
    v2n = v2 / np.linalg.norm(v2, axis=1, keepdims=True)
    cos = np.clip(v2n @ v1, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def count_hbonds(h_pos, d_pos, acc_pos, box6, cutoff, angle_cutoff_deg=30.0):
    """
    Replica of gmx hbond's default criterion: donor-acceptor heavy-atom
    distance <= cutoff AND Hydrogen-Donor-Acceptor angle <= 30 degrees.
    """
    pairs = capped_distance(d_pos[None, :], acc_pos, max_cutoff=cutoff, box=box6,
                             return_distances=False)
    if pairs.shape[0] == 0:
        return 0
    acc_idx = pairs[:, 1]
    ang = _hbond_angle_deg(h_pos, d_pos, acc_pos[acc_idx], box6[:3])
    return int(np.count_nonzero(ang <= angle_cutoff_deg))


# ── System context, resolved on first use ─────────────────────────────────────
# The original script resolved all of the below at IMPORT time, which made the
# module unimportable unless the process happened to be sitting in a simulation
# directory containing ../gromacs_input/. As a package module it has to be
# importable anywhere - `chiroflux generate-cvs --help` must not need a .tpr -
# so the identical work is deferred into this initialiser and run once, on the
# first call that actually needs the atom indices.
#
# The body is the original block verbatim; only the hardcoded '../gromacs_input'
# prefix became a parameter, and the assignments became globals so every
# function below still reads them exactly as it did before.

_SYSTEM_READY = False


def _init_system(gromacs_input="../gromacs_input"):
    """Resolve topology, .ndx groups and atom indices. Idempotent."""
    global _SYSTEM_READY
    global topol_file, conf_gro_file, rmsd_index_file, rg_index_file, angle_index_file
    global angle_OH_index_file, ring_plane_index_file, ring_plane_chiral_index_file, dihedral_index_file, dihedral_OH_index_file
    global tetrahedral_index_file, CN_DOPC_index_file, CN_POPC_index_file, ZCOM_index_file, lipid_per_leaflet
    global atom_per_lipid_dopc, atom_per_lipid_popc, IDX_BACKBONE, IDX_HEAVY, IDX_C_CG
    global IDX_ANG_OH, IDX_RING5, IDX_RING6, IDX_DIH_CHIRAL, IDX_DIH_OH
    global IDX_CHI1, IDX_CHI2, IDX_NH, IDX_IHB, IDX_ORP_ACC_O, SWIRL_PAIRS
    global IDX_TETRA5, CN_DOPC_GROUPS, CN_POPC_GROUPS, IDX_CN_REF, IDX_CN_REF_COMBINED
    global ZCOM_GROUPS, ZCOM_SCALAR_GROUPS, _ref_u, IDX_ORP_ALL, IDX_ORP_N
    global IDX_ORP_H01, IDX_ORP_O01, IDX_ORP_H02, IDX_PHOSPHATE, IDX_CARBONYL
    global IDX_NITROGEN, IDX_WATER, IDX_WATER_O, IDX_DOPC_ALL, IDX_POPC_ALL, HEAVY_MASSES
    global ORP_MASSES, ZCOM_MASSES, REF_BACKBONE_POS, COORD_NUM_SPECS_MAIN, COORD_NUM_SPECS_EXTRA
    global COORD_NUM_SPECS, _SEL_IDX_DOPC, _SEL_IDX_POPC
    if _SYSTEM_READY:
        return
    _require_mdanalysis()

    # ── Static config ─────────────────────────────────────────────────────────────
    topol_file                   = f'{gromacs_input}/topol.tpr'
    conf_gro_file                 = f'{gromacs_input}/conf.gro'
    rmsd_index_file               = f"{gromacs_input}/PRO_backbone.ndx"
    rg_index_file                 = f"{gromacs_input}/PRO_Non_H.ndx"
    angle_index_file              = f"{gromacs_input}/PRO_C_CG.ndx"
    angle_OH_index_file           = f"{gromacs_input}/PRO_C_O_H.ndx"
    ring_plane_index_file         = f"{gromacs_input}/PRO_ring_plane.ndx"
    ring_plane_chiral_index_file  = f"{gromacs_input}/PRO_ring_plane_chiral.ndx"
    dihedral_index_file           = f"{gromacs_input}/PRO_dihedral.ndx"
    dihedral_OH_index_file        = f"{gromacs_input}/PRO_dihedral_OH.ndx"
    tetrahedral_index_file        = f"{gromacs_input}/PRO_tetrahedral.ndx"
    CN_DOPC_index_file            = f"{gromacs_input}/CN_DOPC.ndx"
    CN_POPC_index_file            = f"{gromacs_input}/CN_POPC.ndx"
    ZCOM_index_file               = f'{gromacs_input}/ZCOM_index.ndx'
    lipid_per_leaflet     = 66
    atom_per_lipid_dopc   = 138
    atom_per_lipid_popc   = 134

    # ── Atom-group indices (0-based), resolved once at import time ───────────────
    # Small/frozen intramolecular groups come straight from the .ndx files gmx already
    # used (identical semantics, no reinterpretation needed).
    IDX_BACKBONE   = ndx_group_list(rmsd_index_file)[0]                 # N, CA, C
    IDX_HEAVY      = ndx_group_list(rg_index_file)[0]                   # 8 heavy atoms
    IDX_C_CG       = ndx_group_list(angle_index_file)[0]                # C, CG
    IDX_ANG_OH     = ndx_group_list(angle_OH_index_file)[0]             # C, O, H02
    IDX_RING5      = ndx_group_list(ring_plane_index_file)[0]           # CA,CB,CG,CD,N
    IDX_RING6      = ndx_group_list(ring_plane_chiral_index_file)[0]    # C,CA,CB,CG,CD,N
    IDX_DIH_CHIRAL = ndx_group_list(dihedral_index_file)[0]             # CB,CA,C,O
    IDX_DIH_OH     = ndx_group_list(dihedral_OH_index_file)[0]          # O,C,O01,H02
    IDX_TETRA5     = ndx_group_list(tetrahedral_index_file)[0]          # CA,N,C,CB,HA

    CN_DOPC_GROUPS = ndx_group_list(CN_DOPC_index_file)  # 19 groups, 0..18
    CN_POPC_GROUPS = ndx_group_list(CN_POPC_index_file)  # 19 groups, 0..18
    IDX_CN_REF     = CN_DOPC_GROUPS[0:5]                 # CA, O01, N, HA, CD (same in both files)
    IDX_CN_REF_COMBINED = np.concatenate(IDX_CN_REF)     # same 5 atoms as one group, in order

    ZCOM_GROUPS = ndx_group_list(ZCOM_index_file)  # 14 groups, 0..13
    # 0=ORP 1=N_top 2=N_bot 3=P_top 4=P_bot 5=O2_top 6=O2_bot 7=O3_top 8=O3_bot
    # 9=C2_top 10=C2_bot 11=C3_top 12=C3_bot 13=whole membrane
    # (the "C2"/"C3" groups hold the sn-2/sn-1 ester and first chain carbons,
    # C21-C23 / C31-C33, three per lipid - not the glycerol C2 and C3; checked
    # in the PRO_neutral gromacs_input files)
    ZCOM_SCALAR_GROUPS = [1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13]  # stored as scalar COM-z only
    # groups 0 (ORP), 3 (P_top), 4 (P_bot) are stored as full per-atom positions:
    # ORP's own COM needs x,y too (pro_xy), and P_top/P_bot feed the chirality CVs.

    # ORP donor/acceptor atoms and the resname-based bulk selections are resolved by
    # NAME rather than by .ndx group, since none of gmx's leaflet-splitting applies to
    # them -- a plain "resname ORP and name X" is unambiguous and self-documenting.
    # ORP is the neutral (COOH + secondary-amine) form of proline permeating the
    # bilayer: N1-H01 and O01-H02 are its only two polar-hydrogen donor sites; the
    # membrane-side acceptor sets (phosphate O's, ester O's, choline N) were
    # identified from the real topol.tpr (see PRO_HB.ndx / atom-name lookup).
    #
    # A bare mda.Universe(tpr) (no trajectory reader attached) is only used here
    # for topology (atom selections, masses) -- that never needs coordinates and
    # works everywhere. Getting the tpr's own embedded reference COORDINATES back
    # out reliably is a separate, harder problem: locally this returned real
    # positions (oddly already in nm, unlike every real trajectory reader, which
    # gives Angstrom), but on another machine/MDAnalysis version the exact same
    # call raised "NoDataError: This Universe has no coordinates". That
    # inconsistency isn't something to build on, so the reference structure's
    # coordinates are instead read from conf_gro_file -- the same initial
    # structure, in a format (.gro) MDAnalysis reads through a real, consistent
    # Reader -- rather than trusted to a bare Universe(tpr).
    _ref_u = mda.Universe(topol_file)
    IDX_ORP_ALL  = _ref_u.select_atoms("resname ORP").indices
    IDX_ORP_N    = _ref_u.select_atoms("resname ORP and name N").indices[0]
    IDX_ORP_H01  = _ref_u.select_atoms("resname ORP and name H01").indices[0]
    IDX_ORP_O01  = _ref_u.select_atoms("resname ORP and name O01").indices[0]
    IDX_ORP_H02  = _ref_u.select_atoms("resname ORP and name H02").indices[0]
    # The pyrrolidine torsions chi1 = N-CA-CB-CG and chi2 = CA-CB-CG-CD (see
    # PRO_dih_chi1 below), by atom NAME as well, so they do not depend on the
    # order the ring .ndx happens to list its atoms in.
    ring = {}
    for name in ("N", "CA", "CB", "CG", "CD", "C", "O", "O01", "H01", "H02"):
        found = _ref_u.select_atoms(f"resname ORP and name {name}").indices
        if len(found) != 1:
            raise ValueError(f"{topol_file}: expected one ORP atom named {name} for the "
                             f"ring and carboxyl geometry, found {len(found)}")
        ring[name] = found[0]
    IDX_CHI1 = np.array([ring[n] for n in ("N", "CA", "CB", "CG")])
    IDX_CHI2 = np.array([ring[n] for n in ("CA", "CB", "CG", "CD")])
    # Which side of the ring the N-H points to (H01-N-CA-C, see PRO_dih_NH)
    # and the atoms of the two intramolecular H-bonds, N-H...O=C and O-H...N.
    IDX_NH = np.array([ring[n] for n in ("H01", "N", "CA", "C")])
    IDX_IHB = np.array([ring[n] for n in ("H01", "O", "O01", "H02", "N")])
    IDX_ORP_ACC_O = np.array([ring["O"], ring["O01"]])
    # The swirl needs, for every phosphorus of a leaflet's P group (ZCOM 3
    # upper, 4 lower), the same lipid's choline N (P -> N, headgroup) and
    # glycerol C2 (P -> C2).  They are found by residue, not taken from the
    # ZCOM N/C2 groups by position: those need not list the lipids in the
    # same order, and the "C2" groups (9, 10) hold the sn-2 ester carbons
    # C21-C23, three per lipid, not the glycerol C2.  SWIRL_PAIRS maps
    # (tag, leaf) to the tip atoms, in the order of the P group; a lipid
    # without exactly one such atom leaves that swirl at 0, with a warning.
    SWIRL_PAIRS = {}
    for leaf, gb in (("u", 3), ("l", 4)):
        p_atoms = _ref_u.atoms[ZCOM_GROUPS[gb]]
        for tag, tip_name in (("PN", "N"), ("PC", "C2")):
            tips = [a.residue.atoms.select_atoms(f"name {tip_name}").indices for a in p_atoms]
            if p_atoms.n_atoms and all(len(t) == 1 for t in tips):
                SWIRL_PAIRS[(tag, leaf)] = np.array([t[0] for t in tips])
            else:
                warnings.warn(f"swirl {tag} ({leaf}): not every lipid of ZCOM group {gb} has "
                              f"exactly one atom named {tip_name}; Mem_{leaf}_swirl{tag} is 0")
    IDX_PHOSPHATE = _ref_u.select_atoms("resname DOPC POPC and name O11 O12 O13 O14").indices
    IDX_CARBONYL  = _ref_u.select_atoms("resname DOPC POPC and name O21 O22 O31 O32").indices
    IDX_NITROGEN  = _ref_u.select_atoms("resname DOPC POPC and name N").indices
    IDX_WATER    = _ref_u.select_atoms("resname TIP3").indices
    IDX_WATER_O  = _ref_u.select_atoms("resname TIP3 and name OH2").indices
    IDX_DOPC_ALL = _ref_u.select_atoms("resname DOPC").indices
    IDX_POPC_ALL = _ref_u.select_atoms("resname POPC").indices
    HEAVY_MASSES = _ref_u.atoms[IDX_HEAVY].masses.copy()
    ORP_MASSES = _ref_u.atoms[IDX_ORP_ALL].masses.copy()
    ZCOM_MASSES = [_ref_u.atoms[g].masses.copy() for g in ZCOM_GROUPS]
    del _ref_u


    _ref_u = mda.Universe(topol_file, conf_gro_file)
    # A real Reader (GRO here) always converts to MDAnalysis's internal Angstrom,
    # same as every trajectory frame read elsewhere in this file -- verified
    # directly: reading this exact atom through the GRO reader gives (34.99,
    # 61.84, 25.64), matching the XTC-read value to rounding, both Angstrom.
    REF_BACKBONE_POS = _ref_u.atoms[IDX_BACKBONE].positions.copy() * 0.1  # Angstrom -> nm
    del _ref_u

    # ── Coordination-number (ref, sel) pairs, transcribed verbatim from the
    #    original process_single_path's `params` OrderedDict (lines ~2075-2140). ──
    # ref indexes IDX_CN_REF (0=CA, 1=O01, 2=N, 3=HA, 4=CD); sel indexes the 19
    # CN_DOPC_GROUPS / CN_POPC_GROUPS (5..18 are lipid leaflet markers).
    # Split in two exactly where the original put 'PRO_tetra' (right after
    # CD_O32_l_POPC, before the "Additional CVs" block) so the output column order
    # matches the original ML.txt schema exactly, not just its column names.
    COORD_NUM_SPECS_MAIN = [
        ('CA_C2_u_DOPC', 'DOPC', 0, 5),   ('CA_C2_l_DOPC', 'DOPC', 0, 6),
        ('CA_P_u_DOPC',  'DOPC', 0, 7),   ('CA_P_l_DOPC',  'DOPC', 0, 8),
        ('O_N_u_DOPC',   'DOPC', 1, 9),   ('O_N_l_DOPC',   'DOPC', 1, 10),
        ('N_P_u_DOPC',   'DOPC', 2, 7),   ('N_P_l_DOPC',   'DOPC', 2, 8),
        ('CA_CC2_u_DOPC','DOPC', 0, 11),  ('CA_CC2_l_DOPC','DOPC', 0, 12),
        ('CA_CC3_u_DOPC','DOPC', 0, 13),  ('CA_CC3_l_DOPC','DOPC', 0, 14),
        ('CA_C2_u_POPC', 'POPC', 0, 5),   ('CA_C2_l_POPC', 'POPC', 0, 6),
        ('CA_P_u_POPC',  'POPC', 0, 7),   ('CA_P_l_POPC',  'POPC', 0, 8),
        ('O_N_u_POPC',   'POPC', 1, 9),   ('O_N_l_POPC',   'POPC', 1, 10),
        ('N_P_u_POPC',   'POPC', 2, 7),   ('N_P_l_POPC',   'POPC', 2, 8),
        ('CA_CC2_u_POPC','POPC', 0, 11),  ('CA_CC2_l_POPC','POPC', 0, 12),
        ('CA_CC3_u_POPC','POPC', 0, 13),  ('CA_CC3_l_POPC','POPC', 0, 14),
        ('HA_P_u_DOPC',  'DOPC', 3, 7),   ('HA_P_l_DOPC',  'DOPC', 3, 8),
        ('HA_O22_u_DOPC','DOPC', 3, 15),  ('HA_O22_l_DOPC','DOPC', 3, 16),
        ('HA_O32_u_DOPC','DOPC', 3, 17),  ('HA_O32_l_DOPC','DOPC', 3, 18),
        ('CD_P_u_DOPC',  'DOPC', 4, 7),   ('CD_P_l_DOPC',  'DOPC', 4, 8),
        ('CD_O22_u_DOPC','DOPC', 4, 15),  ('CD_O22_l_DOPC','DOPC', 4, 16),
        ('CD_O32_u_DOPC','DOPC', 4, 17),  ('CD_O32_l_DOPC','DOPC', 4, 18),
        ('HA_P_u_POPC',  'POPC', 3, 7),   ('HA_P_l_POPC',  'POPC', 3, 8),
        ('HA_O22_u_POPC','POPC', 3, 15),  ('HA_O22_l_POPC','POPC', 3, 16),
        ('HA_O32_u_POPC','POPC', 3, 17),  ('HA_O32_l_POPC','POPC', 3, 18),
        ('CD_P_u_POPC',  'POPC', 4, 7),   ('CD_P_l_POPC',  'POPC', 4, 8),
        ('CD_O22_u_POPC','POPC', 4, 15),  ('CD_O22_l_POPC','POPC', 4, 16),
        ('CD_O32_u_POPC','POPC', 4, 17),  ('CD_O32_l_POPC','POPC', 4, 18),
    ]
    COORD_NUM_SPECS_EXTRA = [
        ('N_CC2_u_DOPC', 'DOPC', 1, 11),  ('N_CC2_l_DOPC', 'DOPC', 1, 12),
        ('N_CC3_u_DOPC', 'DOPC', 1, 13),  ('N_CC3_l_DOPC', 'DOPC', 1, 14),
        ('O_CC2_u_DOPC', 'DOPC', 2, 11),  ('O_CC2_l_DOPC', 'DOPC', 2, 12),
        ('O_CC3_u_DOPC', 'DOPC', 2, 13),  ('O_CC3_l_DOPC', 'DOPC', 2, 14),
        ('N_CC2_u_POPC', 'POPC', 1, 11),  ('N_CC2_l_POPC', 'POPC', 1, 12),
        ('N_CC3_u_POPC', 'POPC', 1, 13),  ('N_CC3_l_POPC', 'POPC', 1, 14),
        ('O_CC2_u_POPC', 'POPC', 2, 11),  ('O_CC2_l_POPC', 'POPC', 2, 12),
        ('O_CC3_u_POPC', 'POPC', 2, 13),  ('O_CC3_l_POPC', 'POPC', 2, 14),
    ]
    COORD_NUM_SPECS = COORD_NUM_SPECS_MAIN + COORD_NUM_SPECS_EXTRA

    # Every lipid-side sel group index actually referenced above, per species.
    _SEL_IDX_DOPC = sorted({sel for _, sp, _, sel in COORD_NUM_SPECS if sp == 'DOPC'})
    _SEL_IDX_POPC = sorted({sel for _, sp, _, sel in COORD_NUM_SPECS if sp == 'POPC'})


    # ── One-pass-per-segment trajectory reader ────────────────────────────────────


    _SYSTEM_READY = True


def open_segment(topology, xtc):
    """A Universe on one trajectory segment, its frame offsets rebuilt.

    MDAnalysis otherwise loads the offset index saved next to the .xtc
    (.<name>_offsets.npz). A process killed while writing one - a job time
    limit, the OOM killer, a full quota - leaves it empty, and MDAnalysis only
    survives a corrupt index that raises ValueError/IOError: an empty one
    raises EOFError from np.load, and every later run of that path fails the
    same way. The saved index is no use here anyway: each path's offset files
    are deleted once it is read (remove_offset_files), so the index is built
    from the frame headers either way.
    """
    _require_mdanalysis()
    return mda.Universe(topology, xtc, refresh_offsets=True)


def gather_path_arrays(plan, path_folder):
    """
    Read exactly the frames `plan` names, in path order, and return every raw
    quantity the CVs below need.

    `plan` is the (xtc filename, frame index) list from extract_traj_plan, one
    entry per phase point. Frames are written straight to their output row, so
    the result has one row per phase point by construction - there is nothing
    to de-duplicate afterwards and nothing to trim. Reading whole segments
    instead silently mixes in frames that are not part of the path; see
    extract_traj_plan for what that costs.

    Each file is opened once and its frames visited in ascending index order,
    which is what .xtc seeking is cheap at, then scattered to the right output
    rows. Small atom-group positions are kept as full (n_frames, n_atoms, 3)
    arrays (cheap); bulk quantities (water/lipid contact counts, hydrogen
    bonds, whole-membrane COM) are reduced to a scalar immediately, frame by
    frame, so the large atom sets are never stored.
    """
    small_keys = (['backbone', 'heavy', 'c_cg', 'ang_oh', 'ring5', 'ring6',
                   'dih_chiral', 'dih_oh', 'tetra5', 'orp_all', 'lipPu', 'lipPl',
                   'cn_ref', 'chi1', 'chi2', 'nh', 'ihb']
                  + [f'swirl_{tag}_{leaf}' for tag in ('PN', 'PC') for leaf in ('u', 'l')]
                  + [f'dopc_{i}' for i in _SEL_IDX_DOPC]
                  + [f'popc_{i}' for i in _SEL_IDX_POPC])

    small_idx = {
        'backbone': IDX_BACKBONE, 'heavy': IDX_HEAVY, 'c_cg': IDX_C_CG,
        'ang_oh': IDX_ANG_OH, 'ring5': IDX_RING5, 'ring6': IDX_RING6,
        'dih_chiral': IDX_DIH_CHIRAL, 'dih_oh': IDX_DIH_OH, 'tetra5': IDX_TETRA5,
        'orp_all': IDX_ORP_ALL, 'lipPu': ZCOM_GROUPS[3], 'lipPl': ZCOM_GROUPS[4],
        'cn_ref': IDX_CN_REF_COMBINED, 'chi1': IDX_CHI1, 'chi2': IDX_CHI2,
        'nh': IDX_NH, 'ihb': IDX_IHB,
    }
    # The swirl tips, one per phosphorus of lipPu / lipPl, in that order.
    for tag in ('PN', 'PC'):
        for leaf in ('u', 'l'):
            small_idx[f'swirl_{tag}_{leaf}'] = SWIRL_PAIRS.get((tag, leaf),
                                                               np.zeros(0, dtype=int))
    for i in _SEL_IDX_DOPC:
        small_idx[f'dopc_{i}'] = CN_DOPC_GROUPS[i]
    for i in _SEL_IDX_POPC:
        small_idx[f'popc_{i}'] = CN_POPC_GROUPS[i]

    scalar_keys = (['water_03', 'dopc_05', 'popc_05', 'water_06', 'water_10',
                    'hb_po', 'hb_co', 'hb_n', 'wire', 'wire_n', 'chol_o', 'chol_n']
                   + [f'zcom_{gi}' for gi in ZCOM_SCALAR_GROUPS])

    n_frames = len(plan)
    box = np.empty((n_frames, 3))
    small = {k: np.empty((n_frames, len(small_idx[k]), 3)) for k in small_keys}
    scalars = {k: np.empty(n_frames) for k in scalar_keys}

    # Segments in path order; each file is opened once and its frames are
    # consecutive, so out_i simply advances across the whole path.
    out_i = -1
    for fname, frame_indices in traj_plan_segments(plan):
        u = open_segment(topol_file, os.path.join(path_folder, fname))
        n_avail = len(u.trajectory)

        for frame_i in frame_indices:
            out_i += 1
            if not 0 <= frame_i < n_avail:
                raise ValueError(
                    f"{fname}: traj.txt asks for frame {frame_i}, but the file "
                    f"holds {n_avail} frames. The trajectory and traj.txt "
                    f"disagree; the path cannot be assembled."
                )
            ts = u.trajectory[frame_i]
            # MDAnalysis's native length unit is Angstrom regardless of the
            # source file (GROMACS itself is nm-native) -- every distance
            # constant in this file (0.3/0.5/0.6/1.0/0.35 nm cutoffs, d0=0.5
            # in compute_coordination_number, Rc=6.0 in compute_acsf, ...) was
            # transcribed from the nm-native gmx original, so convert to nm
            # here, once, rather than rescale every constant individually.
            pos = ts.positions * 0.1
            dims = ts.dimensions.copy()
            dims[:3] *= 0.1                 # lengths only; dims[3:6] are angles
            box3 = dims[:3]
            box[out_i] = box3

            for k in small_keys:
                small[k][out_i] = pos[small_idx[k]]

            orp_pos = pos[IDX_ORP_ALL]
            scalars['water_03'][out_i] = count_atoms_within(orp_pos, pos[IDX_WATER], dims, 0.3)
            scalars['dopc_05'][out_i]  = count_atoms_within(orp_pos, pos[IDX_DOPC_ALL], dims, 0.5)
            scalars['popc_05'][out_i]  = count_atoms_within(orp_pos, pos[IDX_POPC_ALL], dims, 0.5)
            scalars['water_06'][out_i] = count_atoms_within(orp_pos, pos[IDX_WATER], dims, 0.6)
            scalars['water_10'][out_i] = count_atoms_within(orp_pos, pos[IDX_WATER], dims, 1.0)

            h01, n1, o01, h02 = pos[IDX_ORP_H01], pos[IDX_ORP_N], pos[IDX_ORP_O01], pos[IDX_ORP_H02]
            scalars['hb_po'][out_i] = (
                count_hbonds(h01, n1, pos[IDX_PHOSPHATE], dims, 0.35)
                + count_hbonds(h02, o01, pos[IDX_PHOSPHATE], dims, 0.35)
            )
            scalars['hb_co'][out_i] = (
                count_hbonds(h01, n1, pos[IDX_CARBONYL], dims, 0.35)
                + count_hbonds(h02, o01, pos[IDX_CARBONYL], dims, 0.35)
            )
            scalars['hb_n'][out_i] = (
                count_hbonds(h01, n1, pos[IDX_NITROGEN], dims, 0.35)
                + count_hbonds(h02, o01, pos[IDX_NITROGEN], dims, 0.35)
            )
            # The permeant as an acceptor: choline N+ next to its carboxyl
            # oxygens or its ring N lone pair (a cation-dipole contact, which
            # the H-bond counts above cannot see: the lipids have no donors).
            scalars['chol_o'][out_i] = count_atoms_within(
                pos[IDX_ORP_ACC_O], pos[IDX_NITROGEN], dims, CHOLINE_CUTOFF)
            scalars['chol_n'][out_i] = count_atoms_within(
                pos[[IDX_ORP_N]], pos[IDX_NITROGEN], dims, CHOLINE_CUTOFF)

            # NOTE on PBC here: unlike ORP (one bonded molecule -- see
            # compute_com_unwrapped), each of these zcom groups is one marker
            # atom per lipid, drawn from up to 66 DIFFERENT molecules with no
            # bond connecting them, so there is no single reference atom to
            # unwrap the rest relative to before averaging. A raw z-mean is
            # only safe because these are leaflet phosphate/choline/whole-
            # membrane atoms, which sit in a narrow z-band with a solvent
            # buffer on both sides in a normal bilayer setup -- they aren't
            # expected to be near the z-periodic boundary. gmx traj -com
            # (what the original script used here) makes the same assumption:
            # it does not reconstruct a group spanning unrelated molecules
            # either without an explicit -pbc flag, which the original never
            # passed. If the membrane genuinely drifts to the box edge in z
            # this would need trajectory-level (nojump-style) unwrapping,
            # which is a materially bigger change than a per-frame fix.
            for gi, masses in zip(ZCOM_SCALAR_GROUPS, [ZCOM_MASSES[g] for g in ZCOM_SCALAR_GROUPS]):
                idx = ZCOM_GROUPS[gi]
                scalars[f'zcom_{gi}'][out_i] = np.average(pos[idx, 2], weights=masses)

            # Needs the whole water set, so it is reduced here like the counts
            # above; the core boundary is each leaflet's sn-2 ester plane
            # (zcom 9/10: C21-C23, close below the glycerol).
            scalars['wire'][out_i], scalars['wire_n'][out_i] = compute_water_wire(
                orp_pos, pos[IDX_WATER_O],
                scalars['zcom_9'][out_i], scalars['zcom_10'][out_i], box3,
            )

    return box, small, scalars


def write_ML_txt(path_number, reactive, ensemble, lambda_A, lambda_minus_one, **arrays):
    print("=" * 40)
    print("Writing the final file started ...")
    names = list(arrays.keys())
    arrays = list(arrays.values())

    print("Array shapes before stacking:")
    for i, arr in enumerate(arrays):
        print(f"{names[i]:7s}: {arr.shape}")

    data = np.column_stack(arrays[1:])
    n_op = arrays[0].shape[0]

    # No de-duplication and no trimming: gather_path_arrays visits exactly the
    # frames traj.txt assigns to this path's phase points, in order, so row i
    # of the feature block is phase point i by construction.
    #
    # Earlier versions tried to repair a mismatch here instead, and could not:
    # the surplus frames are not duplicates of their neighbours but distinct
    # frames the .xtc files carry outside the path, so no value comparison
    # finds them. Whatever was then removed - random rows in the first version,
    # the last few rows in the second - left the intruders in place and shifted
    # every row after the first segment boundary against its order parameter.
    # A length mismatch now means the inputs genuinely disagree, so say so
    # rather than produce a well-formed file whose rows are misaligned.
    if data.shape[0] != n_op:
        raise ValueError(
            f"path {path_number}: {data.shape[0]} feature rows against {n_op} "
            f"order-parameter rows. traj.txt and order.txt disagree about this "
            f"path; not writing a file whose rows cannot be trusted."
        )

    data = np.column_stack((arrays[0], data))
    deleted = []
    first, last = arrays[0][0], arrays[0][-1]

    if (ensemble == "plus" and first < lambda_A) or \
       (ensemble == "minus" and (first < lambda_minus_one or first > lambda_A)):
        data = np.delete(data, 0, axis=0)
        print(f"The first phase point was removed: {first}")
        deleted.append("first")

    if (ensemble == "plus" and last < lambda_A) or \
       (ensemble == "minus" and (last < lambda_minus_one or last > lambda_A)):
        data = np.delete(data, -1, axis=0)
        print(f"The last phase point was removed: {last}")
        deleted.append("last")

    print(f"Deleted points: {', '.join(deleted) if deleted else 'none'}")

    df = pd.DataFrame(data, columns=names)
    output_path = f"{ML}/{path_number}.txt"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"# {'reactive' if reactive else 'non-reactive'}\n")
        f.write(f"# {ensemble} ensemble\n")
        # Deliberately worded unlike either earlier version, whose line 3 read
        # "... randomly removed ..." or "... trimmed from the end ...". Grepping
        # this line is how a file generated before the frame-mapping fix - and
        # so carrying rows shifted against the order parameter - is identified.
        f.write(
            f"# {n_op} phase points mapped from traj.txt, "
            f"deleted phase points: {', '.join(deleted) if deleted else 'none'}\n"
        )
        df.to_csv(f, sep=' ', index=False, float_format='%.5f')

    print(f"Arrays written to '{output_path}' successfully.")
    print("=" * 80)


def process_single_path(path_number, overwrite, lambda_A, lambda_B, lambda_minus_one):
    """
    Process a single path number -- the unit of parallelism, one call per path,
    runs in its own worker process. Everything is computed in one MDAnalysis
    pass over the path's trajectory segments; there is no per-feature cache, so
    a re-run either fully recomputes a path or (without --overwrite) skips it
    outright if ML/{path}.txt already exists.

    Returns:
        (path_number, "ok")
        (path_number, "skipped", msg)
        (path_number, "error", msg)
    """
    output_path = f"{ML}/{path_number}.txt"
    if not overwrite and os.path.isfile(output_path):
        return (path_number, "skipped", f"{output_path} already exists.")

    path_folder = f"../load/{path_number}/accepted/"
    if not os.path.exists(path_folder):
        return (path_number, "skipped", f"Path folder does not exist: {path_folder}")

    try:
        order = np.loadtxt(f"../load/{path_number}/order.txt", comments=('#', '@'))
        traj = np.loadtxt(f"../load/{path_number}/traj.txt", comments=('#', '@'), usecols=(2,))
        order_parameter = np.column_stack((order, traj))

        if ((lambda_minus_one < order_parameter[0, 1] < lambda_A) or
                (lambda_minus_one < order_parameter[-1, 1] < lambda_A)):
            ensemble = "plus"
        else:
            ensemble = "minus"

        reactive = get_reactive_paths(path_number, infretis_data_file, lambda_B)
        if reactive is None:
            return (path_number, "skipped", "Path not found in infretis_data.txt")

        status = 'reactive' if reactive else 'non-reactive'
        print("=" * 80)
        print(f"[Worker] Path: {path_number}, {status}")

        plan, g96_index = read_traj_plan(f"../load/{path_number}/traj.txt")
        print(f"g96_index: {g96_index}")
        segments = sorted({fname for fname, _ in plan})
        print(f"{len(segments)} xtc files found: {segments}")
        print(f"{len(plan)} phase points mapped to frames")

        if g96_index is not None:
            order_parameter = np.delete(order_parameter, int(g96_index), axis=0)

        if not plan:
            return (path_number, "skipped", "No xtc frames found")

        if len(plan) != order_parameter.shape[0]:
            return (path_number, "error",
                    f"traj.txt maps {len(plan)} phase points but order.txt has "
                    f"{order_parameter.shape[0]} rows after the g96 deletion; "
                    "refusing to guess the correspondence.")

        # ── Exactly the frames traj.txt names, in path order ──────────────────
        try:
            box, small, scalars = gather_path_arrays(plan, path_folder)
        finally:
            # Done with this path's xtc files: drop the offset index MDAnalysis
            # saved next to each of them (see remove_offset_files).
            remove_offset_files(os.path.join(path_folder, f) for f, _ in plan)
        n_frames = box.shape[0]

        lx, ly, lz = box[:, 0], box[:, 1], box[:, 2]
        # Kept as (Lx, Lx, Lz) -- i.e. the same semi-isotropic-NPT approximation
        # (box X == box Y) the original script used for Mem_APL/BoxXY, so this
        # column stays numerically comparable to historical ML.txt output. The
        # true Ly is available in `ly` above if that approximation is ever
        # dropped in favour of Mem_APL = Lx*Ly / lipid_per_leaflet.
        pbc_box = np.column_stack([lx, lx, lz])
        Mem_APL = (lx ** 2) / lipid_per_leaflet

        tetra_coords = small['tetra5'].reshape(n_frames, -1)
        ring_coords = small['ring5'].reshape(n_frames, -1)
        lip_Pu = small['lipPu'].reshape(n_frames, -1)
        lip_Pl = small['lipPl'].reshape(n_frames, -1)
        lip_C2u_DOPC = small['dopc_5'].reshape(n_frames, -1)
        lip_C2l_DOPC = small['dopc_6'].reshape(n_frames, -1)
        lip_O22u_DOPC = small['dopc_15'].reshape(n_frames, -1)
        lip_O22l_DOPC = small['dopc_16'].reshape(n_frames, -1)
        lip_C2u_POPC = small['popc_5'].reshape(n_frames, -1)
        lip_C2l_POPC = small['popc_6'].reshape(n_frames, -1)

        # (column tag, lipid atom positions). The tag orders the hCN columns
        # exactly as the original schema had them, so the shell/rMin/nCos
        # columns appended later stay in a predictable order too.
        #
        # Leaflet is spelled as a *medial* "_u_"/"_l_" field - <quantity>_<
        # leaflet>_<target> - never trailing. That is what lets one -exclude /
        # -name-cv-cols pattern ("_u_") reach every leaflet-marked column in
        # the file, the coordination numbers (CA_C2_u_DOPC) included, when two
        # simulations entered the membrane from opposite leaflets. A trailing
        # "_u" cannot be matched that way without a bare "_l", which also hits
        # Mem_thick_loc.
        HCN_TARGETS = [
            ('u_C2_DOPC', lip_C2u_DOPC), ('l_C2_DOPC', lip_C2l_DOPC),
            ('u_O22_DOPC', lip_O22u_DOPC), ('l_O22_DOPC', lip_O22l_DOPC),
            ('u_C2_POPC', lip_C2u_POPC), ('l_C2_POPC', lip_C2l_POPC),
            ('u_P', lip_Pu), ('l_P', lip_Pl),
        ]
        hcn = {}
        for tag, lip_pos in HCN_TARGETS:
            hcn[tag] = compute_handed_cn(
                tetra_coords, lip_pos, pbc_box, shell_edges=HCN_SHELL_EDGES
            )

        # Split by leaflet rather than pooled. The azimuth's sense is taken
        # about lab +z, so a lower-leaflet contact carries the mirror-image
        # sign of the equivalent upper-leaflet one; pooling the two phosphorus
        # groups and taking the single nearest P (as this did) mixed the two
        # conventions in one column. Each column is now internally consistent.
        azim_Pu = compute_signed_azimuth(tetra_coords, lip_Pu, pbc_box)
        azim_Pl = compute_signed_azimuth(tetra_coords, lip_Pl, pbc_box)

        cp_q2, cp_phi2 = compute_cremer_pople(ring_coords, pbc_box)

        # ORP is a single, small, bonded molecule, so -- unlike the lipid
        # leaflet-marker groups below -- there is a well-defined reference
        # atom to unwrap the other 16 relative to before averaging.
        orp_com, _ = compute_com_unwrapped(small['orp_all'], ORP_MASSES, pbc_box)
        pro_xy = orp_com[:, :2]
        z_PRO = orp_com[:, 2]

        z_mid_P = 0.5 * (lip_Pu.reshape(n_frames, -1, 3)[:, :, 2].mean(axis=1)
                         + lip_Pl.reshape(n_frames, -1, 3)[:, :, 2].mean(axis=1))
        def_u, locz_u, deep_u, nP_u = compute_local_deformation(
            pro_xy, lip_Pu, pbc_box, z_mid_P, radius=1.0
        )
        def_l, locz_l, deep_l, nP_l = compute_local_deformation(
            pro_xy, lip_Pl, pbc_box, z_mid_P, radius=1.0
        )
        curvH_u = compute_local_curvature(pro_xy, lip_Pu, pbc_box)
        curvH_l = compute_local_curvature(pro_xy, lip_Pl, pbc_box)

        # Nandi's second orientational coordinate: the tilt of the acyl chain
        # relative to the surface normal. C210 is the sn-2 chain carbon, i.e.
        # the tail attached to the glycerol stereocentre C2 through the ester,
        # so C2 -> C210 is the closest available analogue of his "first tail"
        # vector. Both species contribute, since the local patch is mixed.
        #
        # The C210 groups are pooled across leaflets on purpose: their .ndx
        # split is a frame-0 z cutoff and the chains interdigitate through it
        # (54/56 for DOPC C210, 51/59 for C310), so the label is not reliable
        # at that depth. compute_local_chain_tilt reassigns them by geometry.
        # The C2 groups, which do split exactly 55/55, are used as given.
        c2_u = np.hstack([lip_C2u_DOPC, lip_C2u_POPC])
        c2_l = np.hstack([lip_C2l_DOPC, lip_C2l_POPC])
        cc_all = np.hstack([small['dopc_11'].reshape(n_frames, -1),
                            small['dopc_12'].reshape(n_frames, -1),
                            small['popc_11'].reshape(n_frames, -1),
                            small['popc_12'].reshape(n_frames, -1)])
        z_mid = 0.5 * (locz_u + locz_l)
        tilt_u, ntilt_u = compute_local_chain_tilt(
            pro_xy, c2_u, cc_all, z_mid, pbc_box, radius=1.0
        )
        tilt_l, ntilt_l = compute_local_chain_tilt(
            pro_xy, c2_l, cc_all, z_mid, pbc_box, radius=1.0
        )

        mode_ring, mode_O, mode_N = compute_group_orientations(
            small['cn_ref'], ring_coords, pbc_box
        )

        rmsd_vals = compute_rmsd_series(small['backbone'], REF_BACKBONE_POS, pbc_box)
        rg_vals = compute_rg(small['heavy'], HEAVY_MASSES, pbc_box)

        # z-COM of the P_top/P_bot marker groups: these two zcom groups are
        # stored as full positions (lip_Pu/lip_Pl, reused by the chirality CVs
        # above) rather than reduced to a scalar in gather_path_arrays, so their
        # mass-weighted COM-z is computed here instead of read from `scalars`.
        z_PTop = np.average(lip_Pu.reshape(n_frames, -1, 3)[:, :, 2], axis=1, weights=ZCOM_MASSES[3])
        z_PBot = np.average(lip_Pl.reshape(n_frames, -1, 3)[:, :, 2], axis=1, weights=ZCOM_MASSES[4])

        params = OrderedDict([
            ('OP_Lamb', np.squeeze(order_parameter[:, 1])),
            ('Mem_APL', np.squeeze(Mem_APL)),
            ('PRO_RMS', np.squeeze(rmsd_vals)),
            ('Water', np.squeeze(scalars['water_03'] / 3)),
            ('DOPC', np.squeeze(scalars['dopc_05'] / atom_per_lipid_dopc)),
            ('POPC', np.squeeze(scalars['popc_05'] / atom_per_lipid_popc)),
            ('BoxXY', np.squeeze(lx)),
            ('BoxZ', np.squeeze(lz)),
            ('z_PRO', np.squeeze(z_PRO)),
            ('z_NTop', np.squeeze(scalars['zcom_1'])),
            ('z_NBot', np.squeeze(scalars['zcom_2'])),
            ('z_PTop', np.squeeze(z_PTop)),
            ('z_PBot', np.squeeze(z_PBot)),
            ('z_O2_T', np.squeeze(scalars['zcom_5'])),
            ('z_O2_B', np.squeeze(scalars['zcom_6'])),
            ('z_O3_T', np.squeeze(scalars['zcom_7'])),
            ('z_O3_B', np.squeeze(scalars['zcom_8'])),
            ('z_C2_T', np.squeeze(scalars['zcom_9'])),
            ('z_C2_B', np.squeeze(scalars['zcom_10'])),
            ('z_C3_T', np.squeeze(scalars['zcom_11'])),
            ('z_C3_B', np.squeeze(scalars['zcom_12'])),
            ('z_Memb', np.squeeze(scalars['zcom_13'])),
            ('PRO_rg', np.squeeze(rg_vals)),
            ('PRO_PO_hb', np.squeeze(scalars['hb_po'])),
            ('PRO_CO_hb', np.squeeze(scalars['hb_co'])),
            ('PRO_N_hb', np.squeeze(scalars['hb_n'])),
            ('PRO_dih_chiral', np.squeeze(compute_dihedral_series(small['dih_chiral'].reshape(n_frames, -1), pbc_box))),
            ('PRO_dih_OH', np.squeeze(compute_dihedral_series(small['dih_oh'].reshape(n_frames, -1), pbc_box))),
            ('PRO_ang_OH', np.squeeze(compute_bonded_angle(small['ang_oh'].reshape(n_frames, -1), pbc_box))),
            ('PRO_ang_C_CG', np.squeeze(compute_angles(small['c_cg'].reshape(n_frames, -1), pbc_box))),
            ('PRO_r_plane', np.squeeze(compute_ring_plane_angle_continuous(ring_coords, pbc_box))),
            ('PRO_r_plane_arccos', np.squeeze(compute_ring_plane_angle(ring_coords, pbc_box))),
            ('PRO_r_plane_chiral', np.squeeze(compute_ring_plane_angle_chiral(small['ring6'].reshape(n_frames, -1), pbc_box))),
            ('PRO_cen_vec', np.squeeze(compute_vec_cent_angles(tetra_coords, pbc_box))),
            ('PRO_sign_vol', np.squeeze(compute_signed_volume_normalized(tetra_coords, pbc_box))),
            ('G2_ACSF', None),   # filled in below (needs both G2 and G4 at once)
            ('G4_ACSF', None),
        ])

        G2, G4 = compute_acsf(tetra_coords, pbc_box)
        params['G2_ACSF'] = np.squeeze(G2)
        params['G4_ACSF'] = np.squeeze(G4)

        for name, species, ref_i, sel_i in COORD_NUM_SPECS_MAIN:
            sel_key = f"{'dopc' if species == 'DOPC' else 'popc'}_{sel_i}"
            ref_pos = small['cn_ref'][:, ref_i, :]
            distances = group_distances(ref_pos, small[sel_key], pbc_box)
            params[name] = np.squeeze(compute_coordination_number(distances))

        # 'PRO_tetra' sits here in the column order to match the original
        # script's params dict (it inserted it right before the "Additional
        # CVs" coord_num block).
        params['PRO_tetra'] = np.squeeze(compute_tetrahedrality(tetra_coords, pbc_box))

        for name, species, ref_i, sel_i in COORD_NUM_SPECS_EXTRA:
            sel_key = f"{'dopc' if species == 'DOPC' else 'popc'}_{sel_i}"
            ref_pos = small['cn_ref'][:, ref_i, :]
            distances = group_distances(ref_pos, small[sel_key], pbc_box)
            params[name] = np.squeeze(compute_coordination_number(distances))

        for tag, _ in HCN_TARGETS:
            params[f'PRO_hCN_{tag}'] = np.squeeze(hcn[tag][0])
        params['PRO_azim_u_P'] = np.squeeze(azim_Pu)
        params['PRO_azim_l_P'] = np.squeeze(azim_Pl)
        params['PRO_CP_phi2'] = np.squeeze(cp_phi2)
        params['PRO_CP_q2'] = np.squeeze(cp_q2)
        params['Mem_u_def'] = np.squeeze(def_u)
        params['Mem_l_def'] = np.squeeze(def_l)
        params['Mem_thick_loc'] = np.squeeze(locz_u - locz_l)
        params['Water_06'] = np.squeeze(scalars['water_06'] / 3)
        params['Water_10'] = np.squeeze(scalars['water_10'] / 3)

        # ── Geometry-resolved chirality CVs (appended) ────────────────────────
        # Appended after Water_10 so the columns above keep their positions in
        # the historical ML.txt schema.
        #
        # These exist because an r-integrated hCN averages across the sign
        # crossover in the chiral pair interaction (see compute_handed_cn).
        # rMin + nCos give the (separation, mutual orientation) pair that
        # Nandi's effective pair potential is a surface over; the shell columns
        # give the same signed cosines resolved in r.
        #
        # Every kind is emitted for all eight targets, so each hCN column has a
        # matching rMin and nCos - POPC and O22 and P included. The two DOPC
        # nCos columns used to sit up in the hCN block to hold their historical
        # position; renaming them to the medial-leaflet convention gave that up
        # anyway, so all eight now live together.
        for tag, _ in HCN_TARGETS:
            params[f'PRO_rMin_{tag}'] = np.squeeze(hcn[tag][2])
        for tag, _ in HCN_TARGETS:
            params[f'PRO_nCos_{tag}'] = np.squeeze(hcn[tag][1])
        for tag, _ in HCN_TARGETS:
            for k, shell in enumerate(HCN_SHELL_NAMES):
                params[f'PRO_hCN_{tag}_{shell}'] = np.squeeze(hcn[tag][3][:, k])

        params['Mem_u_tilt'] = np.squeeze(tilt_u)
        params['Mem_l_tilt'] = np.squeeze(tilt_l)
        # Diagnostics: how many glycerols were in the local patch, so the
        # frames where the whole-leaflet tilt was substituted stay identifiable.
        # These counts are true scalars and must never be caught by a
        # -flip-*/-mirror-* aimed at the tilt itself. The naming does NOT
        # guarantee that: patterns match substrings, and "_tilt" is a
        # substring of "Mem_u_tiltN". Anchor the pattern to the end of the
        # name instead ('_tilt$'), or exclude tiltN.
        params['Mem_u_tiltN'] = np.squeeze(ntilt_u)
        params['Mem_l_tiltN'] = np.squeeze(ntilt_l)
        params['PRO_mode_ring'] = np.squeeze(mode_ring)
        params['PRO_mode_O'] = np.squeeze(mode_O)
        params['PRO_mode_N'] = np.squeeze(mode_N)

        # ── Membrane distortion around the permeant (appended) ─────────────
        # nP counts the phosphates inside the 1 nm disc behind Mem_*_def;
        # below 3 the patch was topped up with the nearest ones from further
        # out. It is a count, not a z-signed quantity, and is named so that a
        # "_def" pattern does not catch it. defDeep is z-signed like def.
        params['Mem_u_nP'] = np.squeeze(nP_u)
        params['Mem_l_nP'] = np.squeeze(nP_l)
        params['Mem_u_defDeep'] = np.squeeze(deep_u)
        params['Mem_l_defDeep'] = np.squeeze(deep_l)
        params['Mem_u_curvH'] = np.squeeze(curvH_u)
        params['Mem_l_curvH'] = np.squeeze(curvH_l)
        params['Water_wire'] = np.squeeze(scalars['wire'])
        params['Water_cluster'] = np.squeeze(scalars['wire_n'])

        # ── Ring pucker as torsions (appended) ─────────────────────────────
        # chi1 = N-CA-CB-CG and chi2 = CA-CB-CG-CD, the proline side-chain
        # torsions, IUPAC sign. Their sign names the pucker directly, which
        # PRO_CP_phi2 does not: for L-proline (S) chi1 > 0, chi2 < 0 is
        # Cg-endo (CG on the same side of the plane through CA, CB, CD and N
        # as the carboxyl carbon C) and chi1 < 0, chi2 > 0 is Cg-exo. The
        # three-atom plane CD-N-CA gives the opposite answer for the twisted
        # CB/CG forms, so it is not the definition; tests/test_cv_chirality
        # pins this down. Endo/exo is defined against the
        # carboxyl, so it is the same in both mirror images, but the torsions
        # change sign: for D-proline chi1 < 0 is Cg-endo. Named PRO_dih_* so
        # the -mirror-* pattern for the other torsions catches them; once D is
        # mirrored, chi1 > 0 means Cg-endo for both (cv-compare -indicators
        # 'PRO_endo=PRO_dih_chi1>0').
        params['PRO_dih_chi1'] = np.squeeze(compute_dihedral_series(small['chi1'].reshape(n_frames, -1), pbc_box))
        params['PRO_dih_chi2'] = np.squeeze(compute_dihedral_series(small['chi2'].reshape(n_frames, -1), pbc_box))

        # ── Ring nitrogen, intramolecular H-bonds, acceptor contacts ─────────
        # PRO_dih_NH = H01-N-CA-C: the secondary amine N inverts, and its two
        # forms put the N-H on the carboxyl's side of the ring (|tau| < 90)
        # or on the other (|tau| > 90). Odd under the mirror, like every
        # PRO_dih_*; the side itself is not.
        # PRO_rHB_*: H...acceptor distances (nm) of the intramolecular H-bonds
        # N-H...O=C, N-H...O(H) and O-H...N; below ~0.25 nm the bond is made.
        # The last one needs the anti COOH.
        # PRO_chol_O / PRO_chol_N: choline N+ within CHOLINE_CUTOFF of the
        # carboxyl oxygens / of the ring N.
        ihb = small['ihb'].reshape(n_frames, -1)      # H01, O, O01, H02, N
        params['PRO_dih_NH'] = np.squeeze(compute_dihedral_series(small['nh'].reshape(n_frames, -1), pbc_box))
        params['PRO_rHB_NH_O'] = np.squeeze(intramolecular_distance(ihb, 0, 1, pbc_box))
        params['PRO_rHB_NH_O01'] = np.squeeze(intramolecular_distance(ihb, 0, 2, pbc_box))
        params['PRO_rHB_OH_N'] = np.squeeze(intramolecular_distance(ihb, 3, 4, pbc_box))
        params['PRO_chol_O'] = np.squeeze(scalars['chol_o'])
        params['PRO_chol_N'] = np.squeeze(scalars['chol_n'])

        # ── Swirl of the lipids around the permeant (appended) ─────────────
        # Mean (r_hat x t_hat) . z over the lipids within 1 nm in the plane,
        # t the P -> N (headgroup) or P -> C2 (glycerol) vector of each; see
        # compute_local_swirl. A pseudoscalar about lab +z, like PRO_azim_*.
        for tag in ("PN", "PC"):
            for leaf, base in (("u", lip_Pu), ("l", lip_Pl)):
                if (tag, leaf) in SWIRL_PAIRS:
                    swirl = compute_local_swirl(pro_xy, base,
                                                small[f'swirl_{tag}_{leaf}'].reshape(n_frames, -1),
                                                pbc_box, radius=1.0)
                else:
                    swirl = np.zeros(n_frames)
                params[f'Mem_{leaf}_swirl{tag}'] = np.squeeze(swirl)

        write_ML_txt(path_number, reactive, ensemble, lambda_A, lambda_minus_one, **params)
        return (path_number, "ok")

    except Exception:
        tb = traceback.format_exc()
        return (path_number, "error", tb)


def loop_over_paths_parallel(path_start, path_end, overwrite, lambda_A, lambda_B, lambda_minus_one):
    """
    Dispatch path processing across N_WORKERS parallel processes.
    """
    os.makedirs(ML, exist_ok=True)

    end = path_start + 1 if path_end is None else path_end + 1
    path_numbers = list(range(path_start, end))

    print(f"Processing paths {path_start} - {path_end} with {N_WORKERS} workers.")
    print("=" * 80)

    results = {"ok": [], "skipped": [], "error": []}

    with ProcessPoolExecutor(max_workers=N_WORKERS) as executor:
        future_to_path = {
            executor.submit(
                process_single_path, pn, overwrite, lambda_A, lambda_B, lambda_minus_one
            ): pn
            for pn in path_numbers
        }

        for future in as_completed(future_to_path):
            pn = future_to_path[future]
            try:
                result = future.result()
            except Exception:
                tb = traceback.format_exc()
                result = (pn, "error", tb)

            status = result[1]
            results[status].append(pn)

            if status == "ok":
                print(f"  Path {pn} completed successfully.")
            elif status == "skipped":
                print(f"  [-] Path {pn} skipped: {result[2]}")
            elif status == "error":
                msg = result[2]
                print(f"  Path {pn} FAILED - see {ERROR_LOG}")
                with open(ERROR_LOG, "a") as ef:
                    ef.write(f"\n{'='*60}\n")
                    ef.write(f"PATH {pn} FAILED\n")
                    ef.write(f"{'='*60}\n")
                    ef.write(msg)
                    ef.write("\n")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print(f"  Completed : {len(results['ok'])}   {results['ok']}")
    print(f"  Skipped   : {len(results['skipped'])}   {results['skipped']}")
    print(f"  Failed    : {len(results['error'])}   {results['error']}")
    if results["error"]:
        print(f"  Error details written to: {ERROR_LOG}")
    print("=" * 80)


def generate_cvs(
    # ── Input data ────────────────────────────────────────────────────────
    data: Annotated[str, typer.Option("-data", help="The infretis_data.txt file listing the paths to process.", rich_help_panel=panels.INPUT)] = "infretis_data.txt",
    toml: Annotated[str, typer.Option("-toml", help="The infretis .toml config, read for the interface positions.", rich_help_panel=panels.INPUT)] = "infretis.toml",
    gromacs_input: Annotated[str, typer.Option("-gromacs-input", help="Directory holding topol.tpr, conf.gro and the .ndx index files that define the atom groups.", rich_help_panel=panels.INPUT)] = "../gromacs_input",

    # ── Dataset construction ──────────────────────────────────────────────
    start: Annotated[Optional[int], typer.Option("-start", help="First path number to process; default = from the beginning.", rich_help_panel=panels.DATASET)] = None,
    end: Annotated[Optional[int], typer.Option("-end", help="Last path number to process; default = to the end.", rich_help_panel=panels.DATASET)] = None,

    # ── Model and training (parallelism) ──────────────────────────────────
    workers: Annotated[int, typer.Option("-workers", help="Worker processes; each handles one path at a time.", rich_help_panel=panels.MODEL)] = 32,

    # ── Output ────────────────────────────────────────────────────────────
    out_dir: Annotated[str, typer.Option("-out-dir", help="Directory for the per-path <path_nr>.txt CV files.", rich_help_panel=panels.OUTPUT)] = ML,
    overwrite: Annotated[bool, typer.Option("-O", help="Recompute paths whose output file already exists.", rich_help_panel=panels.OUTPUT)] = False,
):
    """Compute per-frame CVs from MD trajectories into per-path .txt files.

    Reads each path's .xtc segments once with MDAnalysis and writes the
    per-frame CV table that every other chiroflux command consumes. Needs the
    .xtc, .gro and ndx files. Is the only command that works with simulation
    data rather than the .txt files produced from it.
    """
    global N_WORKERS, infretis_data_file, ML

    _require_mdanalysis()
    _init_system(gromacs_input)

    N_WORKERS = workers
    infretis_data_file = data
    ML = out_dir
    os.makedirs(ML, exist_ok=True)

    lambda_A, lambda_B, lambda_minus_one = read_toml(toml)
    loop_over_paths_parallel(start, end, overwrite,
                             lambda_A, lambda_B, lambda_minus_one)
