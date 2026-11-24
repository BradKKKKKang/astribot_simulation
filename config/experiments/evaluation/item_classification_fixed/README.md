# 物品分类固定布局

[00.yaml](pi05_sync-id/00.yaml) 至 [09.yaml](pi05_sync-id/09.yaml) 分别对应 `pi05_sync-id` 录像的第 0–9 集。[批量入口](pi05_sync-id/batch.json) 按录像顺序运行，每局最多 6500 步。成功判据为空。

每次 reset 恢复蒸笼、盘子和五个待分类物体的位置与朝向。首帧中被夹爪遮住的物体，通过同集稍后的头部画面定位。[摆放标注](review/annotations.json) 记录了源文件、首帧摘要、图像坐标和使用的后续帧时间。

```bash
python astribot_simulation_integrate.py --config config/experiments/evaluation/item_classification_fixed/pi05_sync-id/batch.json --managed-evaluation --check-config
```

在 Atlas 选择 `simulation/item_classification_fixed_batch` 连测十局。单局选择器沿用 01–10，依次对应录像 00–09。
