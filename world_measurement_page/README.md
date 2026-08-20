# 世界坐标测量页面

独立页面 `/world-measurement/` 提供相机内参状态、缓存去畸变、摄像头安装外参、地面单应性、像素到车辆/场地坐标、通用 `solvePnP`、已知尺寸近似测距和坐标系可视化。

页面是 `output_only` 调试工具，不连接车辆、云台或激光执行器。现有页面的 URL 和 API 不会因本页改变。

## 坐标约定

- 原始像素：`pixel_raw`。
- 去畸变像素：`pixel_rectified`。
- OpenCV 相机坐标：X 向右、Y 向下、Z 向前。
- 默认 `base` 坐标：X 向前、Y 向左、Z 向上。
- 刚体变换使用 `T_target_source`，配置中的 `camera_to_target` 表示 `T_target_camera`。

## 使用

在 `common-vision-studio` 目录启动主服务，浏览器访问：

```text
http://127.0.0.1:5000/world-measurement/
```

推荐顺序：

1. 先在 `/camera-calibration/` 按实际运行分辨率完成内参标定。
2. 重新加载标定并确认当前画面分辨率匹配。
3. 将矩形板平放在地面，按页面约定点击四角，计算摄像头高度和安装姿态。
4. 点击地面像素检查车辆坐标、距离和角度。
5. 如需直接使用已知场地点，采集至少四组像素/场地对应点计算单应性。

设备本地配置默认写入 `world_measurement_page/profiles/default.json`，不应把不同设备的安装外参混用。

## API

- `GET /world-measurement/api/status`
- `POST /world-measurement/api/start`
- `POST /world-measurement/api/stop`
- `POST /world-measurement/api/measure`
- `POST /world-measurement/api/range`
- `POST /world-measurement/api/pose`
- `POST /world-measurement/api/calibrate/mount`
- `POST /world-measurement/api/calibrate/ground`
- `POST /world-measurement/api/profile/reload`

分辨率不匹配、射线不能与地面相交或缺少标定时，米制坐标保持为空并返回明确原因。
