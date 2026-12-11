# 问: LangGraph 状态图比 while 循环多了什么? checkpoint、interrupt、reducer 怎么用, 有哪些坑?

## 一句话

Agent 的循环本身没变(模型 → 工具 → 模型), 状态图把"状态"和"下一步去哪"都显式写出来, 于是暂停等人、进程挂了接着跑、回到某一步重来、加分支, 都有地方挂。
`create_agent` 就是一张只有 model 和 tools 两个节点的图; 需要规划、审批、校验这类自定义步骤时, 自己画图。

## 四个概念

| 概念 | 是什么 | 要注意 |
|---|---|---|
| State | 整张图共享的 TypedDict | 节点只返回要更新的字段, 不返回整个 State |
| Node | 普通函数: 输入 State, 返回更新 | 重试、超时、缓存都按节点配(RetryPolicy / TimeoutPolicy / CachePolicy) |
| Edge / Conditional Edge | 固定下一步 / 路由函数看 State 决定下一步 | 路由函数是 lambda 时要传 path_map, 否则画出来的图是错的 |
| reducer(归并函数) | 字段上的 `Annotated[list, add_messages]` 决定多次写入怎么合并 | 没有 reducer 就是覆盖; 两个并行节点写同一个没有 reducer 的字段直接报错 |

路由的另一种写法: 节点返回 `Command(goto=..., update=...)`, 要写返回类型 `Command[Literal[...]]`。
运行时才知道要分几路时, 路由函数返回多个 `Send("节点", 子任务输入)`, 每一路只拿到自己那份输入(map-reduce)。

## checkpoint 与 interrupt

- checkpointer(检查点保存器) + thread_id: 每个超步(super-step: 同一批并行执行的节点)之后整个 State 存一份。InMemorySaver 只活在进程里, SqliteSaver / Postgres 写到外部
- `interrupt(value)` 在节点里暂停整张图, 调用方用 `Command(resume=...)` 和同一个 thread_id 继续
- **恢复时被中断的节点从头重新执行**: `interrupt()` 之前的代码会跑两次, 有副作用的操作(发通知、写文件)要放在它之后或单独一个节点
- 没有 checkpointer 时 interrupt 不报错, 结果里照样有 `__interrupt__`, 但恢复时直接报错 —— 一定要测完整的"暂停 → 恢复"
- 审批的三种决定: 批准 / 改参数后执行 / 拒绝(不执行, 但要补一条 tool 消息写明理由, 否则工具协议不完整, 模型也不知道发生了什么)
- 进程挂了: 新进程用同一个 thread_id `invoke(None)` 从最后一个检查点接着跑, 已完成的模型和工具调用不重做
- 时间回溯(time travel): `get_state_history` 列出所有检查点, `update_state` 在旧检查点上改状态再继续, 得到一条新分支, 原分支还在

## 三种"记忆"

| | 范围 | 用途 |
|---|---|---|
| State(经 checkpointer) | 一个 thread(一次对话) | 工作记忆, 每轮只传新消息 |
| Store | 跨 thread, 按 namespace | 用户偏好、长期事实、归档的旧对话 |
| 上下文窗口 | 一次模型调用 | 由压缩节点决定 State 里哪些发给模型 |

## 常见的坑

- 默认 RetryPolicy 只排除一批 Python 内置异常, 自定义的业务异常和 SDK 的 4xx 异常都会被重试; 要自己写 `retry_on`, 只重试连接错误、请求频率限流这类暂时性错误
- TimeoutPolicy 只支持 async 节点, 挂在同步节点上 compile 就报错
- 节点里用普通 ThreadPoolExecutor 并行, 子线程拿不到 LangGraph 的上下文, 流式进度、回调和追踪都会丢; 用 langchain_core 的 ContextThreadPoolExecutor
- 一个节点里"先调模型再调工具", 工具失败时重试会把模型调用也重做一遍; 贵的步骤和可能失败的步骤拆成不同节点
- 子图: 父子 State 有同名字段时可以直接当节点; 结构不同就在节点里 invoke 并转换。`stream(subgraphs=True)` 才能看到子图内部的事件
