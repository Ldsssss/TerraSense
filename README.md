# TerraSense

[简体中文](README.zh-CN.md) · [CLI and Python SDK](docs/07_sdk_cli.md) · [Example trajectories](src/TerraSense/examples/datasets/README.md)

**TerraSense** is an open-source MuJoCo simulator for lower-limb exoskeletons and smart wearable devices. It generates labeled multimodal data for terrain recognition, scene recognition and wearable sensing research.

Replay the same walk across level ground, ramps and stairs while varying lighting, surface materials or sensor placement. Each HDF5 episode pairs RGB-D images, single-beam ToF distances and IMU measurements with terrain labels on a shared simulation clock.

![Eight-segment route with RGB-D, ToF and waist and leg IMU traces](media/workbench.gif)

## Quick start

x86-64 · Python 3.11 with venv or uv · [Dependencies](manifests/environment.freeze.txt)

### Linux (OpenGL/EGL)

```bash
./install.sh
export PATH="$PWD/env/bin:$PATH"
mkdir -p ~/terrasense-task
cd ~/terrasense-task
```

### Windows PowerShell

```powershell
./install.ps1
$env:Path = "$PWD\env\Scripts;$env:Path"
New-Item -ItemType Directory -Force ~/terrasense-task | Out-Null
Set-Location ~/terrasense-task
```

### Record an episode

```sh
terrasense new
terrasense record
terrasense render-frame 1001 --only waist.rgb,imu.waist
```

`new` creates four annotated JSONC configurations and a recording manifest. `record` solves or reuses a trajectory and writes `output/<batch>/<id>/episode.h5` under the project root. The workbench and CLI show the current stage, progress, estimated time remaining and [output path](docs/07_sdk_cli.md#english). The last command writes a separate HDF5 frame at 1000 ms, the earlier of two equally close physics ticks.

For interactive use, launch `terrasense run` and select **Record data** below the preview. For batch jobs, use `terrasense solve` followed by `terrasense render`. List the 70 dataset examples with `terrasense examples` or replay one directly with `terrasense run gait120-stable terrain_S081_flat`.

## From route to observations

![Footstep planning, gait curves, whole-body solution and checks with the first stair ascent](media/trajectory-generation-en.png)

The stair example uses the walking conditions of Baetens participant Subj11 and eight personal features from a separate ascent. Dashed lines show the pose reference. Solid lines show the solution. At right forefoot contact on the first step, right knee flexion changes from 57.5° in the reference to 70.2° in the solution.

1. Combine [terrain](docs/01_terrain.md), [body dimensions](docs/02_human_model.md) and [walking preferences](docs/03_motion_preference.md). Speed in m/s and cadence in steps/min give a nominal step length of `60 × speed / cadence`. The planner fits footfalls to walkable surfaces.
2. The solver aligns gait priors to contact times and optimizes whole-body poses under contact and joint constraints. It checks contact and clearance every 2 ms and saves accepted poses, foot targets and timestamps in [NPZ](docs/06_trajectory_generation_and_cache_protocol.md).
3. Adjust [sensor mounts](docs/04_sensor_configuration.md), walls, fences, materials or lighting and reuse the walk. Each stream samples the pose at its own timestamps. The [HDF5 schema](docs/05_recording_data_protocol.md) defines coordinates, units and terrain labels.

| Default streams | Rate | Output |
| --- | ---: | --- |
| Waist and right knee RGB + depth | 30 Hz | 640 × 480 color and optical-axis depth in meters |
| Waist and right knee ToF | 50 Hz | Ray distance in meters |
| Waist IMU and bilateral thigh, shank and foot IMUs | 100 Hz | Specific force, angular velocity and orientation |

The default recording has 13 streams. The waist IMU shares the waist RGB camera’s optical center and axes and samples on its own clock.

## Personal gait settings

`step_width_m` measures the lateral distance between the heels in every configuration. The planner uses foot length and toe-out to locate the sole centers. Each terrain has a shared gait profile. Override any of the [eight hip, knee, ankle and pelvis features](docs/03_motion_preference.md) and set double support and speed limits separately.

The package includes a [5 m level walk](src/TerraSense/examples/trajectories/level-ground.npz) and a [23.42 s route with eight segments](src/TerraSense/examples/trajectories/example.npz). The 70 dataset examples replay their archived trajectories by name. Automatic reuse requires the current solver and the same effective motion settings.

## Comparison with human measurements

**Eight personal features reduced joint angle error by 28.6% relative to the shared gait curves.** Across 108 strides from 33 participants, mean hip, knee and ankle RMSE was 8.93° with shared curves, 8.55° with another participant’s features under similar conditions and 6.37° with the walker’s own features. The mean difference from the shared curves was −2.56° (95% CI −2.99° to −2.12°). Of 115 targets with an accepted personal trajectory, 108 could be scored under all three settings. Changes in raw IMU error varied by channel.

### Motion and timing

We rechecked the fixed method on the Baetens and Camargo datasets. Among 1,055 target strides from 33 participants, six failed trajectory checks, four lacked a complete event window and 52 lacked an independent repeat. The table covers the remaining **993 strides** with equal weight per participant. Both columns use the target measurement as the reference. The target stride supplied step length, heel spacing, cadence and toe-out. Separate walks under the same conditions supplied personal features and repeat measurements.

| Quantity | Generated walk | Repeat walk |
| --- | ---: | ---: |
| Mean bilateral hip, knee and ankle RMSE | 6.33° | 3.74° |
| Hip, knee and ankle waveform correlation *r* | 0.965 / 0.960 / 0.840 | 0.982 / 0.978 / 0.946 |
| Pelvis displacement RMSE | 47.72 mm | 41.27 mm |
| Heel trajectory RMSE | 65.21 mm | 51.07 mm |
| Opposite foot contact MAE at equal stride duration | 22.05 ms | 21.23 ms |
| Toe-off MAE at equal stride duration | 25.72 ms | 19.73 ms |
| Double-support duration MAE at equal stride duration | 23.22 ms | 18.99 ms |

On the original clocks, mean absolute error (MAE) in contact time was 16.91 ms for generated walks and 54.34 ms for repeat walks. Since target cadence is an input, the table scales each stride to the target duration before comparing events. Opposite foot contact error was close to the repeat value. Toe-off and double-support errors were higher.

![Left hip, knee, ankle, pelvis, heel and forefoot traces over a level stride](media/joint-angles.png)

One normal-speed level stride from Baetens. Black shows measured motion, green shows a repeat walk and orange shows generated motion. Foot heights are relative to the heel at initial contact.

### Raw six-axis foot IMU

We drove the virtual IMU with either same-trial optical foot motion or the generated trajectory and compared both with the measured foot IMU. A separate recording supplied sensor position, orientation and timing offset. We used the entire Baetens calibration recording. Anomalous signals during initial standing in some Camargo recordings led to a post hoc change to the longest continuous walking segment of the same calibration recording. We kept the native bandwidth and sampling clocks and averaged errors and Pearson correlations across axes.

| Quantity | Optical motion | Generated motion | Repeat walk |
| --- | ---: | ---: | ---: |
| Acceleration RMSE (m/s²) | 5.022 | 7.387 | 6.971 |
| Acceleration waveform *r* | 0.694 | 0.339 | 0.436 |
| Angular velocity RMSE (rad/s) | 0.795 | 1.320 | 1.325 |
| Angular velocity waveform *r* | 0.783 | 0.511 | 0.627 |

Generated angular velocity had a mean RMSE close to the repeat value and a lower waveform correlation. With full-record calibration in both datasets, generated acceleration and angular velocity RMSE were 7.62 m/s² and 1.37 rad/s, compared with 6.96 m/s² and 1.33 rad/s for repeat walks.

[Scene preview](media/workbench-scene-en.png) · [Sensor panel](media/workbench-sensors-en.png) · [Citation](CITATION.cff) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE) · [Third-party sources](THIRD_PARTY_NOTICES.md)
