(usage-zooms)=
# Zooms

Zoom simulations resolve one region (e.g. a galaxy cluster and its surroundings) at high resolution inside a much larger box filled with low-resolution background particles. In SWIFT snapshots, the background particles are `PartType2`. Octavius reads only gas, high-resolution DM, stars and black holes (`PartType0`, `PartType1`, `PartType4` and `PartType5`), so the background particles never enter haloes or galaxies. A few settings need changing for zooms, and haloes near the edge of the high-resolution region should be checked for contamination.

## Linking lengths

By default, the linking lengths are fractions of the mean interparticle separation, which Octavius derives from the box size and the particle count. In a zoom the particles fill only a small part of the box, so this separation is many times the high-resolution spacing: around 23 times for a 300-Project cluster zoom, which links the whole region into one halo.

Instead, set the linking lengths directly in comoving $\mathrm{kpc}$:

```yaml
fof6d:
  linking_length_ckpc:      7.69    # 0.02 x high-resolution spacing
fof_haloes:
  halo_linking_length_ckpc: 76.9    # 0.2 x high-resolution spacing
```

These override `b` and `halo_b`. The high-resolution spacing follows from the particle masses: for DM, $\lambda = (m_\mathrm{DM} / \Omega_\mathrm{cdm} \rho_\mathrm{crit,0})^{1/3}$ (or with $m_\mathrm{gas}$ and $\Omega_\mathrm{b}$ for gas, which gives the same value for one gas particle per DM particle), where $\rho_\mathrm{crit,0}$ is the comoving critical density today. Equivalently, it is the box size divided by the effective resolution of the initial conditions (e.g. $1.476 \, \mathrm{Gpc} / 3840 = 384 \, \mathrm{kpc}$ for a "3k" 300-Project zoom). The built-in FOF halo finder (`halo_id_source: FOF`) links only the high-resolution DM, so every halo contains at least `min_dm_per_halo` high-resolution particles.

## Halo centres

Use `halo_centre: SHRINKING_SPHERE`:

```yaml
properties:
  halo_centre: SHRINKING_SPHERE
```

SWIFT's particle potentials include the potential of neighbouring structures. Around a massive halo such as a cluster, the particle at the minimum potential of a smaller nearby halo is then the member closest to the cluster, at the edge of the halo, so its radii and virial quantities are measured from the wrong place, and often no $r_\mathrm{200c}$ is found at all. The centre of mass avoids this but lies between the clumps of a merging pair. The shrinking sphere settles on a halo's main clump in both cases. For a 300-Project cluster zoom at $z = 0$, the number of haloes without an $r_\mathrm{200c}$ dropped from 1136 (`MIN_POT`) and 532 (`COM`) to 127 (`SHRINKING_SPHERE`), none of them with more than 200 DM particles, while the masses of isolated haloes were unchanged. The centre used is stored in the catalogue as `centre_pos` and `centre_vel`.

## Contamination

Haloes near the edge of the high-resolution region can contain background particles, which Octavius leaves out of their masses. The `OctaviusAnalyser` method `count_background_particles()` returns the number of background particles within `radius` (default: `r200c`) of each halo's centre, or -1 for haloes without that radius:

```python
analyser = oc.build_analyser(catalogue=catalogue)

n_background = analyser.count_background_particles()  # every halo
clean = n_background == 0

n_background_r500c = analyser.count_background_particles(halo_indices=[0, 1, 2], radius="r500c")
```

Any catalogue radius can be used (e.g. `r500c` or `r200m`), and `hdf5_group` selects a snapshot particle group other than `PartType2`. Excluding haloes with background particles inside $r_\mathrm{200c}$ is a sensible default for analyses of the high-resolution region.
