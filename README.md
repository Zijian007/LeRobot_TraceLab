# LeRobot TraceLab

独立的 LeRobot v2.1 轨迹、局部坐标轴与多路视频质检工作台。

## 特性

- **统一配置**：通过 [profiles.yaml](profiles.yaml) 声明不同机器人的视频键、位姿列、XYZ 索引/方向、夹爪索引与坐标系名称；开启 `auto_detect_meta: true` 时优先从数据集 `meta/info.json` 自动识别列名与已录相机。
- **能力驱动 UI**：配置了 `action_arms_key` 的类别自动开放 `State / Action / Both` 轨迹叠加；自动渲染当前帧局部坐标轴（支持 `rot6d` 与四元数）、多路相机同步、速度与夹爪曲线。
- **通用数据集发现**：递归扫描 `--data-root` 下所有含 `meta/info.json` 的 LeRobot v2.1 目录（最多 4 层，兼容任意目录结构），并将列表、加载与删除限制在 `--data-root` 沙盒内。
- **硬删单集**：支持网页端或 CLI 硬删指定 `episode_index` 并顺延重编号后续集（与 `episode_recorder` 共用文件写锁）。

## 快速启动

```bash
# 最简方式：直接把数据根目录作为第一个参数传给 run.sh
bash run.sh /path/to/datasets

# 指定端口 / 配置 / 默认类别
bash run.sh /path/to/datasets --port 9091 --profile g2
bash run.sh --data-root /path/to/datasets --config /path/to/profiles.yaml

# 或直接以 Python 模块启动（支持源码运行，无需安装）
PYTHONPATH=src python -m lerobot_tracelab --data-root /path/to/datasets --port 9090

# 若已可编辑安装（pip install -e .）
tracelab --data-root /path/to/datasets
```

也可以直接修改 [run.sh](run.sh) 顶部的 `DATA_ROOT` / `PORT` 等变量后执行 `bash run.sh`。

打开浏览器访问 `http://localhost:9090`，点击「选场景」或填入数据集目录即可查看。

## 硬删单集 CLI

```bash
PYTHONPATH=src python -m lerobot_tracelab.delete_v21 /path/to/dataset --episode 3 --dry-run
```

## 开发与测试

```bash
pytest -q
ruff check src tests
```
