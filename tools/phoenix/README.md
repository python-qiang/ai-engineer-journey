# Phoenix（本机 trace 界面，第 14 周）

Phoenix 服务端依赖很多（pydantic-ai、fastmcp 等，和主环境的 `mcp==1.30.0` 冲突），所以单独一个 pipenv 环境；
主环境只装 OpenTelemetry SDK + OTLP 导出器 + OpenInference 埋点，通过 HTTP 把 span 发给它。和生产里"应用只管导出，收集和界面是单独的服务"一样。

```bash
cd tools/phoenix
PIPENV_PIPFILE=$PWD/Pipfile PIPENV_VENV_IN_PROJECT=1 PIPENV_IGNORE_VIRTUALENVS=1 pipenv sync   # 第一次
PHOENIX_HOST=127.0.0.1 PHOENIX_PORT=6006 PHOENIX_GRPC_PORT=14317 PHOENIX_TELEMETRY_ENABLED=false \
  PHOENIX_WORKING_DIR=../../devenv_temp/phoenix .venv/bin/phoenix serve
```

- 界面: http://127.0.0.1:6006 ，OTLP HTTP 接收地址: http://127.0.0.1:6006/v1/traces
- 只监听 127.0.0.1、没有认证: 不要改成 0.0.0.0
- `PHOENIX_TELEMETRY_ENABLED=false`: Phoenix 默认会上报匿名使用统计, 关掉
- 数据（SQLite）在 `devenv_temp/phoenix/`，不入库
- `PHOENIX_GRPC_PORT=14317`: 这台机器上 127.0.0.1:4317(OTLP gRPC 默认端口)已经被别的进程占用(不是本项目的), 改端口;
  本项目的导出器显式发到 6006 的 HTTP 地址, 不会把 span 发给那个进程
- 127.0.0.1 只挡住外部网络, 同一台机器上的其他用户仍然能访问这个端口; trace 里只有 httpx 公开代码和自己写的 prompt,
  可以接受, 换成敏感数据前要加认证(Phoenix 支持 `PHOENIX_ENABLE_AUTH`)
