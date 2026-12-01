# LeRobot TraceLab

统一的 LeRobot v2.1 轨迹与多路视频质检工作台（fork of [Peaceful-World-X/LeRobot_TraceLab](https://github.com/Peaceful-World-X/LeRobot_TraceLab)）。

同时支持：

- **Wholebody / G2 数据集**：内置 `Wholebody` 类别，优先从数据集 `meta/info.json` 的 `wholebody_export` 自动识别字段与多路相机（缺省时回退到 G2 契约）；支持 State / Action / Both 轨迹切换、法兰局部坐标轴、场景/Episode 选择器与硬删 Episode。
- **通用 LeRobot v2.1 数据集**：通过 `ee_video_viewer.yaml` 配置的 `H01` / `H01_v1` / `RoboDojo` / `Ebench` / `Robocasa365` / `RoboTwin2` 等类别，以及网页端「自定义」配置。
- **H01 洗碗任务抽帧**：`tools/reconstruct_dataset.py`。
- **GitHub Pages 公开演示页**：`public-src/`、`public/`。

本 fork 远程：https://github.com/Zijian007/LeRobot_TraceLab

---

## 快速启动

依赖见 `pyproject.toml`（核心：`fastapi`、`pydantic>=2`、`uvicorn`、`pyarrow`、`numpy`、`plotly`、`pyyaml`；可选：`g2_policy_protocol`、`episode_recorder`）。

```bash
# 直接运行（自动读取本仓 src/ 与 ee_video_viewer.yaml）
python ee_video_viewer.py --data-root /path/to/recorded --port 9090

# 或以模块方式运行
PYTHONPATH=src python -m lerobot_tracelab.server --data-root /path/to/recorded --port 9090

# 指定默认类别（如 H01）
python ee_video_viewer.py --profile H01
```

打开 http://localhost:9090，选类别、填或选数据集目录（如 `.../lerobot_v21`）与 episode。

### Wholebody 快捷入口

在 `wholebody` 仓内保留了薄转发脚本，默认将 `--data-root` 指向 `<wholebody>/recorded`：

```bash
bash wholebody/launcher/real/start_tracelab.sh
```

### 硬删单集 CLI

```bash
PYTHONPATH=src python -m lerobot_tracelab.delete_v21 /path/to/lerobot_v21 --episode 3 --dry-run
```

---

## 开发与测试

```bash
pytest -q
ruff check src tests ee_video_viewer.py
```

---

## H01 数据集重构

```bash
python tools/reconstruct_dataset.py \
    --source-root /path/to/H01_dataset \
    --all-episodes \
    --target-duration 24 \
    --workers 16
```

规则针对 H01 洗碗五阶段（右—左—右—左—右），与 G2 Wholebody 采数无关。
