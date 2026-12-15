# Third-party sources

The [MIT license](LICENSE) covers TerraSense source code. The following sources have their own terms.

## Motion data

- [Gait120 v1](https://doi.org/10.6084/m9.figshare.27677016.v1) by Seungbum Koo, Junyo Boo, Dongwook Seo and Minseung Kim, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). TerraSense aggregates gait and trunk waveforms into motion priors and uses participant measurements and walking windows to configure 65 simulated trajectories.
- [Baetens v2](https://doi.org/10.25452/figshare.plus.30294658.v2) by Robben Baetens, Tom Turcksin, Mia Loccufier, Amélie Chevalier and Tom Verstraten, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Five simulated trajectories use participant and trial parameters.
- [Camargo, part 1 v1](https://doi.org/10.17632/fcgm3chfff.1) by Jonathan Camargo, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Residuals from AB06, Gait120 S083 and S084, and Baetens Subj1 and Subj2 contribute to the pooled center-of-mass scale.

[Trial mapping](src/TerraSense/examples/datasets/README.md) · [Calibration](src/TerraSense/assets/motion_priors/com_soft_scale_v1.json)

## Human model

The procedural body uses dimensions, joint limits and inertial parameters derived from the [Rajagopal 2016 model](https://github.com/opensim-org/opensim-models/tree/master/Models/Rajagopal) by A. Rajagopal, C. L. Dembia, M. S. DeMers, D. D. Delp, J. L. Hicks and S. L. Delp. See the [model paper](https://doi.org/10.1109/TBME.2016.2586891) and [body specification](docs/02_human_model.md).

## Textures and rendering

[Poly Haven](https://polyhaven.com/license) and [ambientCG](https://docs.ambientcg.com/license/) provide CC0 textures. The [asset manifest](src/TerraSense/assets/materials/provenance.json) lists source images and conversion to 512 × 512 PNG.

Windows software rendering uses [Mesa 26.3.1](https://github.com/pal1000/mesa-dist-win/releases/tag/26.3.1). [License](https://docs.mesa3d.org/license.html).
