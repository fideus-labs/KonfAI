# Environment variables

## The ones you may set

| Variable | Effect |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | Which GPUs are visible. KonfAI sets it from `--gpu`; GPUs named by UUID are refused. |
| `KONFAI_API_CA_CERT` | The certificate `konfai-apps --https` checks a self-signed server against. |
| `KONFAI_API_TOKEN` | Bearer token of `konfai-apps` in remote mode and of `konfai-apps-server`. |
| `KONFAI_APPS_INSTALL_REQUIREMENTS` | `0` stops `konfai-apps` from installing an app's `requirements.txt` ({doc}`../usage/apps`). |
| `KONFAI_APPS_MAX_DATASET_BYTES` | Largest fine-tune dataset `konfai-apps-server` accepts (default 64 GiB; above, HTTP 413). |
| `KONFAI_APPS_MAX_SESSIONS` | Interactive sessions `konfai-apps-server` holds at once (default 4; above, HTTP 429). |
| `KONFAI_APPS_RESULT_RETENTION` | Seconds `konfai-apps-server` keeps a finished job's results (default 600). |
| `KONFAI_APPS_SESSION_IDLE_SECONDS` | Seconds without a request after which `konfai-apps-server` closes an interactive session (default 900). |
| `KONFAI_DECOMPRESSED_DIRECTORY` | Where compressed images are decompressed for region reads (default `~/.cache/konfai/decompressed`). |
| `KONFAI_TENSORBOARD_HOST` | The address TensorBoard binds (default `127.0.0.1`). TensorBoard has no authentication: from another machine, forward the port with `ssh -N -L <port>:127.0.0.1:<port> user@server`. |
| `KONFAI_DEBUG` | `1` shows the full traceback of a KonfAI refusal, and of an app that runs out of GPU memory. |
| `KONFAI_STREAMED_WRITES` | `0` turns off streamed prediction writes, to compare against. |
| `KONFAI_STREAM_WORTH_THRESHOLD` | The output size above which prediction streams, as a share of the budget (`0` always streams). |
| `KONFAI_ASYNC_WRITES` | Turns the background writer on or off. |
| `KONFAI_INLINE_SINGLE_RANK` | `0` runs a single process through the multi-process path, for a host that keeps its own CUDA context. |

Hugging Face's own variables (`HF_TOKEN`, `HF_HUB_OFFLINE`, …) apply to app downloads.

## The ones KonfAI sets

KonfAI sets these for its own runs. You do not set them yourself.

| Variable | Purpose |
| --- | --- |
| `KONFAI_config_file`, `KONFAI_ROOT`, `KONFAI_STATE` | The config file, its root key and the command. |
| `KONFAI_CHECKPOINTS_DIRECTORY`, `KONFAI_STATISTICS_DIRECTORY`, `KONFAI_PREDICTIONS_DIRECTORY`, `KONFAI_EVALUATIONS_DIRECTORY`, `KONFAI_TRANSFORMS_DIRECTORY` | The output directories. |
| `KONFAI_OVERWRITE`, `KONFAI_VERBOSE` | `-y` and the inverse of `-q`. |
| `KONFAI_TENSORBOARD_PORT` | The TensorBoard port. |
| `KONFAI_CLUSTER` | Set under `konfai-cluster`. |
| `KONFAI_CONFIG_MODE`, `KONFAI_CONFIG_PATH` | The config binder's state. |
| `KONFAI_APPS_CONFIG` | The config an app runs. |
| `KONFAI_MASTER_PORT` | The port processes meet on. |
| `KONFAI_LOCAL_RANKS` | How many processes share the machine's memory budget. |
| `KONFAI_DECOMPRESSED_RUN` | This run's folder of decompressed images, removed at the end. |
| `KONFAI_DENSE_TRANSFORMS` | Set by a run that averages or composes the predictions it starts (an ensemble of apps, a tiled registration): each writes its displacement field, never an affine or a transform file. |
| `KONFAI_HOST_REPLACED_DATA_LIMIT` | The memory limit a run replaced with its own, for the processes it starts under it. |

## konfai-mcp variables

| Variable | Option | Effect |
| --- | --- | --- |
| `KONFAI_MCP_WORKSPACES_ROOT` | `--workspace-root` | Where sessions and datasets live. |
| `KONFAI_MCP_SESSION` | `--session` | Default session name. |
| `KONFAI_MCP_TRANSPORT` | `--transport` | `stdio`, `sse` or `streamable-http`. |
| `KONFAI_MCP_HOST`, `KONFAI_MCP_PORT` | `--host`, `--port` | Bind address and port. |
| `KONFAI_MCP_PATH` | `--path` | HTTP path. |
| `KONFAI_MCP_BEARER_TOKEN` | `--bearer-token` | Token over SSE and HTTP. |
| `KONFAI_MCP_LOG_LEVEL` | `--log-level` | Log level. |
| `KONFAI_MCP_LOG_TAIL_LINES` | `--log-tail-lines` | Default number of log lines. |
| `KONFAI_MCP_STATELESS_HTTP`, `KONFAI_MCP_JSON_RESPONSE` | `--stateless-http`, `--json-response` | `1` turns them on. |
| `KONFAI_MCP_APP_CATALOG` | | A JSON file of app sources added to the catalogue ({doc}`../usage/mcp`). |
| `KONFAI_MCP_SUBPROCESS_TIMEOUT` | | Seconds a validation or plan may take (default `1800`, `0` for no limit). |

The option wins over the variable.

## KonfAI Studio variables

| Variable | Effect |
| --- | --- |
| `KONFAI_STUDIO_TOKEN` | Shared bearer token. Unset means no authentication, so a network address is refused. |
| `KONFAI_STUDIO_INSECURE_COOKIE` | Drop the cookie's `Secure` flag, for plain-HTTP tests. |
| `KONFAI_STUDIO_LLM` | Model backend: `claude-code` (default), `anthropic`, or `openai` for a compatible endpoint. |
| `KONFAI_STUDIO_LLM_API_KEY` | Its key. |
| `KONFAI_STUDIO_LLM_BASE_URL` | The URL of an OpenAI-compatible server (vLLM, Ollama, LM Studio). |
| `KONFAI_STUDIO_MODEL`, `KONFAI_STUDIO_SIDE_MODEL` | The main model and the one for cheaper side calls. |
| `KONFAI_STUDIO_MAX_TOKENS`, `KONFAI_STUDIO_MAX_TURNS` | Limits per answer and per tool loop. |
| `KONFAI_STUDIO_TERMINAL` | Turn on the in-app terminal. |
| `KONFAI_STUDIO_SLICER` | The 3D Slicer executable to launch (default: `Slicer` on `PATH`). |
| `KONFAI_STUDIO_FIDLAB` | A FidLab checkout. Set, the FidLab button of the top bar opens its experiments. Unset, it says how to connect one. |
| `KONFAI_STUDIO_PROXY_HEADERS`, `KONFAI_STUDIO_LOOPBACK` | Set by `konfai-studio` itself from its options. |
