# TerraSense

[简体中文](README.zh-CN.md) · [CLI and Python SDK](docs/07_sdk_cli.md) · [Example trajectories](src/TerraSense/examples/datasets/README.md)

TerraSense simulates wearable sensing for lower-limb exoskeletons in MuJoCo. Replay the same walk across level ground, ramps and stairs while changing the lighting, surface material or sensor placement. Each HDF5 episode ties the observations to the route, body model, sensor calibration and simulation clock.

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

1. Combine [terrain](docs/01_terrain.md), [body dimensions](docs/02_human_model.md) and [walking preferences](docs/03_motion_preference.md). Speed in m/s and cadence in steps/min give a nominal step length of `60 × speed / cadence`. The planner fits footfalls to walkable surfaces.
2. The solver aligns gait priors to contact times and optimizes whole-body poses under contact and joint constraints. It checks contact and clearance every 2 ms and saves accepted poses, foot targets and timestamps in [NPZ](docs/06_trajectory_generation_and_cache_protocol.md).
3. Adjust [sensor mounts](docs/04_sensor_configuration.md), walls, fences, materials or lighting and reuse the walk. Each stream samples the pose at its own timestamps. The [HDF5 schema](docs/05_recording_data_protocol.md) defines coordinates, units and terrain labels.

| Default streams | Rate | Output |
| --- | ---: | --- |
| Waist and right knee RGB + depth | 30 Hz | 640 × 480 color and optical-axis depth in meters |
| Waist and right knee ToF | 50 Hz | Ray distance in meters |
| Waist IMU and bilateral thigh, shank and foot IMUs | 100 Hz | Specific force, angular velocity and orientation |

The default recording has 13 streams. The waist IMU shares the waist RGB camera’s optical center and axes and samples on its own clock.

## Reference results

We paired each simulated walk with its [Gait120 or Baetens trial](src/TerraSense/examples/datasets/README.md) by participant, trial and terrain. Each of the five terrains has nine pairs. We selected the middle complete stride on the simulated segment and linearly interpolated both traces to 101 equally spaced points between successive right foot contacts. Across all 45 pairs, median per-trial root mean square error (RMSE) was **7.36° for hip flexion, 11.84° for knee flexion and 8.40° for ankle dorsiflexion**.

![Right leg joint angles on five terrains. Solid blue lines show measurements and dashed orange lines show simulations.](media/joint-angles.png)

Each panel shows the pointwise median curves and the median of nine trial RMSEs. Knee flexion errors were largest during stair ascent (17.22°) and ramp descent (16.26°).

Contact checks at 2 ms intervals matched all 604 planned contacts. Maximum sole penetration was 0.669 mm and maximum support anchor error was 0.564 mm.

The [eight-segment route](src/TerraSense/examples/terrains/example.json) lasts 23.42 s. Its [example.npz](src/TerraSense/examples/trajectories/example.npz) produces 703 RGB frames, 703 depth frames and 1,171 ToF samples per rig, plus 2,342 samples per IMU at default rates. A [5 m level walk](src/TerraSense/examples/trajectories/level-ground.npz) is also included.

[Scene preview](docs/images/workbench-scene.png) · [Sensor panel](docs/images/workbench-sensors.png) · [Citation](CITATION.cff) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE) · [Third-party sources](THIRD_PARTY_NOTICES.md)
