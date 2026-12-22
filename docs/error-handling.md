# RoboSandbox API 错误处理与反馈设计

本文说明 `BaseEnv`、RPC、`SessionLink` 和 `AsyncPodPool` 的错误契约。Provider 接入示例见 [Provider Guide](provider-guide.md)，调用签名见 [API Reference](base-env-api.md#errors)。

## 先看这三条

1. **默认保留 Episode。** 一次调用失败只说明这次请求有问题。确认状态一致就继续，写入结果不明就暂停相关写入，只有确认无法安全恢复才作废受影响的回合。
2. **错误只定义一次。** 调用失败抛 `SandboxError`，结果有效但有局部问题时返回可选 `info`。两条路径共用 `code`、`message`、`details`。
3. **SessionLink 只做权限隔离。** 按错误码公开或隐藏，极少数裁剪字段。它不重新归因、不决定重试、不改变回合状态。

```mermaid
flowchart TD
    A[SDK / Provider / RPC 发现问题] --> B{是否仍有可信的调用结果}
    B -->|有| C[正常结果 + info]
    B -->|无| D[SandboxError]
    C --> E[记录原始事件一次]
    D --> E
    E --> F[控制端获得诊断]
    E --> G[Access 按错误码过滤] --> H[SessionLink]
    C --> I[按已确认的进度更新状态]
    D --> J{写入效果与环境状态}
    J -->|未执行或状态一致| K[保留本局]
    J -->|尚未确认| L[暂停相关写入并查证]
    L -->|确认进度| I
    L -->|确认未执行| K
    L -->|确认不可恢复| M[仅作废受影响的回合]
    J -->|状态已丢失| M
```

## 1. 先定结果语义，再定错误码

下面的示例适用于允许部分部件继续运动的 Provider。WonderSim 的行为见[第六节](#6-原生反馈边界)。以 `take_action_chunk` 为例。环境 0 已完成 10 步，本次执行第 11 至 13 步。第 12 步左臂逆解失败，右臂正常运动。如果 Provider 能确认这三步的进度，调用应正常返回，本局继续。

```json
{
  "step_counts": [13], "dones": [false], "executed_steps": [3], "cancelled": false,
  "info": [{
    "code": "TargetNotApplied",
    "message": "Inverse kinematics failed",
    "details": {"env_id": 0, "step": 12, "parts": ["left_arm"], "reason": "ik_failed"}
  }]
}
```

- `executed` / `executed_steps` 表示控制步是否推进及实际推进数。部件是否完成目标由诊断补充。`env_id` 用实际环境编号，`step` 用本局从 1 开始的累计控制步。联合求解失败只标明参与部件，不推测责任臂。
- 单步和 chunk 共用格式，chunk 保留全部已发生的问题。若中途停止且进度可信，返回实际执行量和原因。只在确实取消时设置 `cancelled`。进度不可信时抛异常，不能编造成功结果。
- 所有接口共用失败协议。结构化结果需要反馈局部问题时可使用 `info: list[Diagnostic]`，无诊断则省略。首先用于两个动作接口，不给其他接口强加空字段，不为每种故障增加顶层字段。任务成功、超出步数等仍归 `terminal_reason`。
- 诊断由掌握事实的一层提供。SDK 不额外求解 IK，不按手臂是否移动推断失败。正常动作和明确的 `RequestRejected` 都不会补读观测或评分。

## 2. 错误分类与后续处理

沿用 [errors.py](../src/robosandbox_api/base_env/errors.py) 的 `ErrorCode`、`SandboxError` 和 `ErrorClassification`。用一份定义维护每个码的含义、默认归因和整局重试建议。权限表只引用错误码。内部保留异常链，跨层传递已知归因，避免按异常类型或消息重新判断。

| 信息 | 用途 | 例子 |
|---|---|---|
| `code` | 发生什么，供调用方判断和统计 | `INVALID_ACTION` |
| `source` | 哪一层发现问题 | `provider`、`sdk`、`server`、`transport` |
| `fault_owner` | 评测责任归属 | Provider 拒绝非法输入可归 `policy`，返回格式违规归 `sim` |
| `message` / `details` | 人类可读原因和可定位的结构化上下文 | 参数路径、期望维度、环境、步数、部件 |

表中使用 Python 枚举名。RPC 和 `Diagnostic.code` 使用 `ErrorCode` 的字符串值，例如 `ErrorCode.TARGET_NOT_APPLIED.value` 为 `"TargetNotApplied"`。`source` 只记录发现问题的位置，单凭客户端超时无法确定根因。没有明确归因的普通异常保留未知责任方，调度器不自动重跑。

| 类别 | 错误码 | 默认处理 |
|---|---|---|
| 请求与能力 | `INVALID_ACTION`、`INVALID_FRAME`、`UNKNOWN_MESSAGE_TYPE`、`TASK_NOT_FOUND`、`UNSUPPORTED_OPERATION` | 确认执行前拒绝时，修正请求后继续。单凭错误码无法判断已执行步数 |
| 权限与引用 | `UNAUTHORIZED`、`STALE_EPISODE`、`SESSION_NOT_FOUND` | 停止使用无效凭证或旧引用。不能因此结束当前有效回合 |
| 容量与排队 | `SLOT_BUSY`、`CAPACITY_EXCEEDED`、`QUEUE_TIMEOUT` | 未派发时可等待、换槽或调整批量。重试前确认回合和请求顺序仍有效 |
| RPC 通信 | `CONNECT_FAILED`、`CONNECTION_LOST`、`TIMEOUT` | 根据是否已发送和操作副作用决定恢复方式，见下节 |
| 实现与仿真 | `INVALID_PROVIDER_RESULT`、`INTERNAL`、`ENV_TIMEOUT`、`RESET_FAILED`、`SIMULATOR_CRASHED` | 读失败保留本局，写失败按实际进度判断。确认仿真状态丢失才重建 |
| 局部执行 | `TARGET_NOT_APPLIED` | 进度可信时附 `info`，继续本局。IK 等具体原因放入 `details.reason` |
| 公开失败 | `OPERATION_FAILED` | 链接隐藏内部错误时使用。仅保留必要的写入状态 |

`retryable` 只给调度器判断是否值得重新跑一局。单次请求能否重发取决于执行事实。错误码、`fault_owner` 和 `has_valid_reward` 都不能单独触发 `abort`。正常任务结束、用户主动 `finish` 或 `abort` 沿用原有语义。

## 3. RpcEnv 与 Episode 恢复

| 已知事实 | 下一步 |
|---|---|
| `get_obs` 等无副作用读取失败 | 保留回合。可在同一回合重新读取，读到的可能是新时刻的状态。若另有明确的环境失效信号，按该信号处理 |
| 确认没发出、服务端等锁超时、Provider 执行前拒绝整批动作 | 保留回合和步数。可重连或修正动作后提交。相同非法输入不自动循环重发 |
| 收到有效结果，包括部分执行、取消及局部诊断 | 只提交一次真实进度，从下一步继续。不能重发已完成的前缀 |
| 写请求发出后断连、等待回复超时，或服务端执行超时 | 保留回合，暂停冲突写入。优先等原请求完成或取回结果。超时、取消请求、缓存未命中都不能证明动作未执行 |
| 已确认模拟器崩溃、状态丢失，或操作停止后仍无法建立可信进度 | 由控制端显式清理或重建。支持独立恢复时仅处理受影响的环境，共享时钟或整批状态不可信时才扩大范围 |

### Provider 怎样报告执行事实

校验整个请求，确认没有改变任何槽位后，才可以抛 `RequestRejected`。例如，下面的检查应放在移动第一个部件之前。

```python
from robosandbox_api import ErrorCode, RequestRejected

if len(actions) != num_envs:
    raise RequestRejected(ErrorCode.INVALID_ACTION, f"expected {num_envs} actions, got {len(actions)}")
```

`SandboxError.write_state` 表示这次调用对状态的影响。

| 值 | 含义与处理 |
|---|---|
| `"unchanged"` | 确认本次没有写入。可修正后重新提交。`RequestRejected` 自带此状态 |
| `"pending"` | 写入效果尚未确认。暂停动作和结算，保留读取、取消和显式清理能力 |
| `"lost"` | 进度已不可信。只有明确标出 `details.env_ids` 且支持独立步进和独立重置时才隔离这些槽位。其余情况整局只保留清理入口 |
| `None` | 没有声明写入效果。普通读取错误保留回合。动作失败后，只有进度仍可信才能继续 |

动作 hook 抛出 `INVALID_ACTION`、`INVALID_FRAME` 或 `UNSUPPORTED_OPERATION` 且未声明 `write_state` 时，[BaseEnv](../src/robosandbox_api/base_env/source.py) 用 `_on_score(final_check=False)` 核对所有槽位的 `step_counts` 和 `dones`。与已提交快照一致就保留本局，仍向调用方抛出原错误。进度不一致或无法核实时，回合标记为 `lost`。已提交的 chunk 前缀只计一次。

返回的进度、维度或诊断不符合约定会触发 `INVALID_PROVIDER_RESULT`。`reset` 在执行前明确拒绝会恢复原回合，开始改动场景后失败则需重新完整重置。

### RPC 怎样查回动作

[客户端](../src/robosandbox_api/base_env/rpc/client.py) 对断线、等待超时或服务端报告的未确认动作自动查询一次。原调用和查询共用 `request_id`。查询设置 `replay_only`，只等待原任务或读取原结果。仍未确认时，调用方可以在同一个客户端或链接上显式查回。

```python
from robosandbox_api import SandboxError

try:
    result = env.take_action_chunk(chunks)
except SandboxError as exc:
    if exc.write_state != "pending" or "request_id" not in exc.details:
        raise
    result = env.recover_action(exc.details["request_id"])
```

异步客户端对两个调用都使用 `await`。再次查回仍可能抛出 `pending`，此时交由控制端处理。不得重新提交动作或已执行的前缀。

- [服务端](../src/robosandbox_api/base_env/rpc/server.py) 按实例、授权、会话、回合和请求内容核对身份。执行超时先发临时结果，原任务继续持有仿真锁，完成后缓存最终回复。其他写入方在等待超时后收到 `QUEUE_TIMEOUT`。迟到的动作回复不能覆盖新回合，即使两次使用相同 `batch_id`。
- 回复缓存有容量上限。服务端在回合内保留已推进动作的请求标识和内容摘要。命中这类记录但回复已淘汰时暂停该回合的冲突写入，控制端可显式 `abort` 或完整重置。未知 ID 不能冻结无关回合。服务重启不会跨实例重放。
- Provider 自己报告 `pending` 且没有后台结果来源时，RPC 查询无法还原缺失进度。只读的 `get_obs` 等请求断线后可重连再读一次。`create_session`、`reset`、`finish`、`abort` 等生命周期调用没有动作查回接口。重置结果不明时需完整重置。

## 4. SessionLink 权限只写一处

[SessionGateway](../src/robosandbox_api/access/gateway.py) 继续检查方法、授权范围和回合。已授权调用产生的 `SandboxError` 与 `info` 共用 [access/policy.py](../src/robosandbox_api/access/policy.py) 的错误码可见性规则，本地和远程走同一份。无需给每个场景设计一套 SessionLink 行为。

| 可见性 | 适用范围 | 对外反馈 |
|---|---|---|
| 公开 | 安全的请求错误、能力限制、公开的链接状态，如 `UNSUPPORTED_OPERATION`、`STALE_EPISODE` | 公开错误码及已审核的固定含义，不逐码改写业务逻辑 |
| 隐藏，默认 | 未声明的码、后端故障、评分细节、其他会话及内部调度信息 | 失败仍返回统一的公开失败信号，隐藏内部码和原因。正常结果中的私有诊断直接不展示 |
| 裁剪，例外 | `INVALID_ACTION` | 仅公开动作规格中的字段路径、预期与实际维度 |
| 裁剪，例外 | `TARGET_NOT_APPLIED` | 仅公开授权环境、步数、公开部件名和允许公开的原因 |

- 可见性只改变公开内容。写入是否已确认、是否允许继续等必要控制状态独立传递，隐藏详情也不能让调用方误以为执行成功或可以重发。原始归因只在可信链路消费，不从公开码反推。
- 公开消息来自受控定义，不直接传出任意异常文本、堆栈、令牌、奖励或求解器内部数据。对外过滤必须在发送和缓存公开响应前完成，不能复用控制端的未过滤响应。
- SessionLink 自己遇到的本地连接失败、等待超时按同一 RPC 客户端机制报告，无需为其增加服务端权限分支。

## 5. 日志、统计与验证

使用 Python `logging` 的 `robosandbox_api` 命名空间。调用日志通过 `extra` 提供 `operation`、`request_id`、`session_id`、`episode_id` 和 `elapsed_s`。失败日志补充 `code`、`source`、`write_state` 和异常链类型。动作诊断按条记录环境、步数和部件。公开投影及读取缓存不会重复记录 Provider 事件。日志不打印凭证、观测帧、完整动作或求解器原文。

[AsyncPodPool](../src/robosandbox_api/base_env/rpc/pool.py) 保留可继续的回合，在 `RolloutOutcome` 中返回 `info`、`source`、`write_state` 和可用的 `request_id`。正常动作中的诊断不作废奖励。终局 `sim_crash` 按模拟器故障处理，不能作为策略得零分的样本。`PoolStats` 按 rollout 统计 `succeeded`、`pending`、`retained_episodes`、无效奖励和重试次数，`diagnostics` 按诊断条数累计。通信超时与查回记录在 RPC 日志中。返回后手动查回不会追改先前的统计。

[端到端测试](../tests/base_env/test_feedback.py) 模拟动作执行后回复丢失。按同一个请求 ID 能看到一次真实执行、一次通信超时、一条局部诊断和一次查回，训练奖励仍然有效。[权限测试](../tests/access/test_session_access.py) 覆盖本地、远程、同步、异步及查回后的数据裁剪。[终局测试](../tests/base_env/test_rollout_faults.py) 区分 `sim_crash` 与正常零分。

## 6. 原生反馈边界

- [RoboTwin](../adapters/robotwin/env.py) 原生评测中途崩溃会停止执行并上报 `SIMULATOR_CRASHED`。`details.completed_steps` 记录已完成的控制步。即使某个物理子步已触发成功，也不会把剩余控制步补齐后返回分数。
- [RoboDojo](../third_party/RoboDojo/src/eval_client/eval_env.py) 只把逆解成功的手臂加入指令，当前原生接口没有向适配器返回逐臂失败信号。

### WonderSim 镜像

`open_docker()` 启动镜像，宿主机使用 `RpcEnv` 交互。旧镜像保持原样，宿主机通过 RPC 3.0 连接。新版客户端无法补出镜像没有返回的错误信息，也不会改变旧版 IK 的执行行为。旧服务端只有声明支持 `replay_only` 才能查回原回复，缓存淘汰可能返回 `STALE_EPISODE`。旧服务端的执行超时没有新版后台查回保证。遇到进度不明的情况，停止写入并由控制端处理。

新镜像可将同一份 SDK wheel 与 [WonderSim 官方样例](https://github.com/WondayAI/WonderSim/tree/fca219be192afd5870db6eece967d9e1006cd4bb/src/Maniverse_SimServer) 一起打包，无需修改 WonderSim 源码。该版本在整批求解 IK 通过后才推进控制步。求解失败会停止整个控制步并抛出 `INVALID_ACTION`。

- 单步或 chunk 首步 IK 失败时，本次未推进。可在原回合修正动作。
- chunk 第三步 IK 失败时，控制端 `RpcEnv` 收到的 `SandboxError.details["executed_steps"]` 为 `[2]`（单环境）。前两步已经执行，应从第三步继续。此规则仅适用于已确认的 IK 拒绝，其他 `INVALID_ACTION` 也可能发生在物理推进之后。
- `SessionLink` 隐藏原始错误详情。失败后，`link.step_counts` 仍可能是上次成功调用的值。需要核实进度时，显式读取 `link.get_obs()` 返回的 `step_counts` 和 `dones`。若回合已失效，由控制端重置。
