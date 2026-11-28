# 史河 CogNav 接口参考

根据史河仓库 `shihe/main` 的 `2012864` 版接口定义，以及当时的接入方案和开发指南整理。此处记录历史协议，供维护同一套 R1 导航源码时核对对接要求。接口是否可用以共用仓库实际构建和启动的 profile 为准。

## 史河原有外部契约

| ROS 入口 | 历史类型 | 用途 |
| --- | --- | --- |
| `/cognav/map_snapshot` | `shihe_cognav_interfaces/msg/MapSnapshot` | 供应方提交带版本的未膨胀占据栅格 |
| `/cognav/provider_status` | `shihe_cognav_interfaces/msg/ProviderStatus` | 发布就绪、观察时间和所支持的地图版本 |
| `/cognav/plan_global_path` | `shihe_cognav_interfaces/srv/PlanGlobalPath` | 接收起点、必经点、足迹与预算，返回同一地图版本的全局路径 |
| `/navigate_to_pose` 与 `/navigate_through_poses` | Nav2 标准 Action | 提交导航目标，由导航执行和报告取消、抢占、完成或失败 |

- `MapSnapshot` 字段包括 `api_version`、`provider_id`、`map_epoch`、`map_revision` 和类型为 `nav_msgs/OccupancyGrid` 的 `map`。
- `ProviderStatus` 字段包括 `header`、`api_version`、`provider_id`、`sequence`、`map_epoch`、`map_revision`、`observation_stamp`、`ready`、`status` 和 `message`。状态依序为 `OK=0`、`STARTING=1`、`MAP_UNAVAILABLE=2`、`SENSOR_STALE=3`、`PLANNER_UNAVAILABLE=4`、`INTERNAL_ERROR=5`。
- `PlanGlobalPath` 请求标识包含 `api_version`、`client_id`、`request_id`、`provider_id`、`map_epoch` 和 `map_revision`。其余字段包括 `start`、有序的 `goals`、`footprint`、`allow_unknown`、`allow_reverse` 和 `budget`。响应回显上述六个标识并返回 `status`、`message` 和 `nav_msgs/Path` 类型的 `path`。状态依序为 `OK=0`、`NO_PATH=1`、`MAP_MISMATCH=2`、`NOT_READY=3`、`INVALID_REQUEST=4`、`TIMEOUT=5`、`BUSY=6`、`INTERNAL_ERROR=7`。

栅格和路径使用 `map` 坐标系。未知单元保留为未知，底盘与机械臂的组合足迹由导航侧提供。地图变更时推进版本，提供者重启或地图坐标基准更换时使用新的身份或地图 epoch。地图内容未变时，可用实际新观测确认同一版本，新心跳不能代替新观测。规划响应应对应请求所绑定的已应用地图、供应方身份和任务。请求超时、取消、数据过期或返回版本不符时，杜绝重用上一条路径充当本次结果。一次规划查询本身不产生运动任务。

史河旧实现曾在隔离 ROS 环境验证导航侧流程，真实 CogNav 算法和实车未完成验收。共用仓库以当前 R1 导航的身份绑定、续接、停止与取消语义为准。

## 共用仓库的接入判断

| CogNav 负责的工作 | 共用仓库的建议 |
| --- | --- |
| 发送目标和读取结果 | 复用现有 Nav2 Action。按需要提供一个项目侧调用脚本，使用标准取消和结果接口。 |
| 计算路径并交给 NeuPAN 执行 | 复用 `FollowPath`，必要时通过已有 `UpdatePath` 更新当前任务路径。将现有 CogNav 桥接整理为可选安装入口，适配部署版本的 Worker 健康 v2 和当前控制授权状态。 |
| 提供实时全局地图并响应规划请求 | 在可选项目 profile 中新增专用 ROS 接口包、地图接入与版本配对、全局规划适配器及启动入口。保留共用 NeuPAN 控制链。 |

`integrations/cognav/robot_live` 中已有将本地 spool 的路径转发到 `FollowPath` 的试验桥接，含执行归属确认和取消逻辑。它目前只识别 Worker 健康 v1，而当前发布协议使用 v2。现有发布工具也明确排除 CogNav。故路径模式的首要工作是适配并安装这一桥接，提供显式启用的启动脚本，并对失联、取消和旧消息做隔离 ROS 验证。现有 RoboCup 启动入口继续选用 Smac。是否构建历史外部地图与规划 RPC，取决于 CogNav 是否确实承担全局地图及规划，避免把外部供应方设成普通导航的启动依赖。
