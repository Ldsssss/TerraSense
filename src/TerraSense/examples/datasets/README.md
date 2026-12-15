# 数据集轨迹

| 清单名 | 随包轨迹 | 配置与来源 |
| --- | ---: | --- |
| `baetens` | 5 | Baetens v2，Subj11，五类地形，各一条。[清单](baetens/recording.json) · [来源与采样时窗](baetens/source.json) |
| `gait120` | 40 | Gait120 v1，S041–S044，五类地形，每人每类两个试次。[清单](gait120/recording.json) · [来源与采样时窗](gait120/source.json) |
| `gait120-stable` | 25 | Gait120 v1，S081、S083、S084、S085、S087，各五类地形。[清单](gait120-stable/recording.json) · [原生成版本与路段映射](gait120-stable/source.json) |

70 条模拟轨迹按参与者、试次和地形组织。各组的 `source.json` 记录参数来源与路段映射。三组清单都显式指定 NPZ，按 `replay_conditions` 核对配置并回放原始时间、姿态和足部数组。自动求解仅复用当前方法和生效配置一致的轨迹。详见[轨迹复用规则](../../../../docs/06_trajectory_generation_and_cache_protocol.md)。

```bash
terrasense examples
terrasense run gait120-stable terrain_S081_flat
terrasense render-frame 1001 baetens frames
```

Gait120 v1 来自 Seungbum Koo、Junyo Boo、Dongwook Seo、Minseung Kim，使用 CC BY 4.0。TerraSense 从公开记录提取配置并计算仿真轨迹。[原数据](https://doi.org/10.6084/m9.figshare.27677016.v1) · [许可](https://creativecommons.org/licenses/by/4.0/)

Baetens v2 来自 Robben Baetens、Tom Turcksin、Mia Loccufier、Amélie Chevalier、Tom Verstraten，使用 CC0 1.0。[原数据](https://doi.org/10.25452/figshare.plus.30294658.v2) · [许可](https://creativecommons.org/publicdomain/zero/1.0/)
