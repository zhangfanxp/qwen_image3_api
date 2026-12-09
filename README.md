# Qwen Image 3.0 Batch API

在 macOS（Apple Silicon / Intel）使用 uv 部署的 FastAPI 图片生成服务。通过阿里云百炼原生 DashScope 同步接口生成图像，本机服务负责任务调度、项目人物参考图、图片保存和进度查询，不在 Mac 本地推理模型。

## 1. 功能与设计

- 单个批次 1–6 张，支持一个提示词生成多张，也支持逐张不同场景提示词。
- 新项目可上传 1–3 张人物参考图；没有参考图时，先生成首张场景图，并将其作为固定人物参考图（该图计入本批次）。后续场景全部引用同一组原始参考图，不逐张链式引用，减少身份漂移。
- 复用 `project_id` 可在多个批次沿用同一人物设定；不同项目隔离。
- 提交接口立即返回 HTTP 202 和任务 ID，客户端轮询进度；支持部分失败、逐张结果、种子、百炼 request_id 和 usage。
- 默认全局 2 个上游请求并发；连接失败和 HTTP 429 有限退避重试；不对结果不确定的生成请求自动重提，降低重复计费风险。
- 默认使用 Base64 返回图像，不依赖临时 OSS URL；若上游实际返回 HTTPS URL，则立即下载保存。所有输出为本地 PNG。
- 阿里云原生 API 单次最多 6 张；此服务每个上游调用只生成 1 张，以便独立场景和失败追踪。本地每批严格限制 1–6 张，超过 6 张返回 HTTP 422。一个批次最多发起 6 个单图生成请求（不含限流或连接失败重试），费用按上游计量。

**一致性边界：** 此策略为参考图约束，不是人脸身份锁定或一致性评分。无法保证每张脸完全相同；首图应当清楚展示角色面部，最好提供正脸及不同角度的清晰参考图。多人场景需明确每个角色及图序。首图没有人物、人物遮挡或极小、剧情要求变化过大时效果可能较差。首次没有参考图的批次必须先等首图成功，后续才可并发。

升级说明：新版本仅限制新批次的生成数量；此前已保存的 7–10 号图片仍可下载。

## 2. 文件结构

```text
qwen_image_api/
├── server.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
├── example_batch.json
├── example_reference.py
└── test_server.py
```

运行后创建 `output/projects/<project_id>/`（参考图 JPEG、人物设定）与 `output/jobs/<job_id>/`（status.json 和 01.png … 06.png）。相对路径以 server.py 所在目录为基准。输出不会自动清理，按需备份或在服务停止时删除不用的项目/任务。

## 3. 在 Mac 下部署

已安装 uv 可跳过第一步。使用 Python 3.12；不需要下载模型、安装 PyTorch 或 GPU 框架。

```bash
brew install uv
cd qwen_image_api
uv python install 3.12
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

解压发行包时已经包含 `.env`。如果从 GitHub 克隆，先执行：

```bash
cp .env.example .env
```

编辑 `.env`：

```dotenv
DASHSCOPE_API_KEY=sk-your-api-key
DASHSCOPE_MODEL=qwen-image-3.0
DASHSCOPE_API_URL=https://llm-0nr9mznstg4wrz4h.cn-beijing.maas.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation
HOST=127.0.0.1
PORT=7863
MAX_CONCURRENCY=2
MAX_ACTIVE_JOBS=8
REQUEST_TIMEOUT=600
MAX_RETRIES=2
DATA_DIR=output
LOCAL_API_KEY=
```

替换自己的真实 API Key。默认端口 7863 可修改；更改后重启。可将模型改成 `qwen-image-3.0-pro`（需要有对应权限，费用可能不同）。保持同一项目的模型不变通常更有利于一致性。并发数取决于账户配额，从 2 开始调优（程序允许 1–6）；超时是单次上游 HTTP 读写超时配置，不是整个批次耗时上限。环境变量可覆盖 `.env`。

## 4. 启动服务

```bash
uv run --no-project python server.py
```

或者在已激活虚拟环境时运行 `python server.py`。

```bash
curl http://127.0.0.1:7863/health
```

API 文档：http://127.0.0.1:7863/docs 。本机其他服务通过 `http://127.0.0.1:7863` 调用。健康检查只检查本地服务及 Key 是否填入，不验证百炼授权。

必须保持单进程、单 worker；项目互斥和队列在本进程维护。不要使用 `--reload` 跑正式任务。需要开机自启可用 macOS LaunchAgent，工作目录为项目目录，执行 `.venv/bin/python server.py`。

## 5. API 调用

### 5.1 单提示词，批量生成 6 张

```bash
curl -sS -X POST http://127.0.0.1:7863/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"一位年轻成年女性在午后街头手捧玫瑰花，自然微笑，电影摄影", "count":6, "size":"1024*1536", "character_description":"黑色长卷发，鹅蛋脸，小巧耳饰"}'
```

### 5.2 不同场景，生成连续故事图片

```bash
curl -sS -X POST http://127.0.0.1:7863/api/generate \
  -H 'Content-Type: application/json' \
  --data-binary @example_batch.json
```

首次不提供参考图时，第 1 个提示词应能生成清晰的人物。提交成功返回示例（UUID 为示意）：

```json
{
  "job_id": "00000000-0000-4000-8000-000000000001",
  "project_id": "00000000-0000-4000-8000-000000000002",
  "status": "queued",
  "total": 6,
  "status_url": "/api/jobs/00000000-0000-4000-8000-000000000001"
}
```

### 5.3 查询任务状态、进度与下载

```bash
JOB_ID='替换为真实job_id'
curl -sS "http://127.0.0.1:7863/api/jobs/$JOB_ID"
curl -f -o first.png "http://127.0.0.1:7863/api/jobs/$JOB_ID/images/01.png"
```

`status`：`queued`、`running`、`succeeded`、`partial_failed`、`failed`、`interrupted`。后四个为终态。`progress` 表示已处理（成功或失败）图片占总数百分比，并非单张模型推理的实时进度；`completed` 为成功数，`failed` 为失败数。`images` 包含每张图的 index、prompt、seed、status，成功时含 url、request_id、usage，失败时含 error。已完成的图可立即下载。

### 5.4 使用本地人物参考图

将 1–3 张参考图放在本地任意目录，使用示例客户端转换为 Data URL：

```bash
uv run --no-project python example_reference.py ./input/person.jpg
# 或传入同一人物多个角度
uv run --no-project python example_reference.py ./input/front.jpg ./input/side.jpg
```

JSON 参数 `reference_images` 为 Data URL 字符串数组，如 `data:image/jpeg;base64,...`，不是 Mac 路径。服务不接收任意远程 URL，以避免通过服务器访问内网。输入图每张不超过 10 MB，本服务自动校正方向并缩放至最长边不超过 1536 像素后保存 JPEG。参考图片由百炼云端处理，请确认有权上传。

### 5.5 在后续批次延续同一人物

```bash
PROJECT_ID='替换为上次返回的真实project_id'
curl -sS -X POST http://127.0.0.1:7863/api/generate \
  -H 'Content-Type: application/json' \
  -d "{\"project_id\":\"$PROJECT_ID\",\"prompts\":[\"同一位女性在咖啡馆阅读\",\"同一位女性在海边散步\"],\"size\":\"1536*1024\"}"
curl -sS "http://127.0.0.1:7863/api/projects/$PROJECT_ID"
```

现有项目自动继承参考图和人物描述，不再提交 `reference_images` 或 `character_description`。若要换人物或参考图，创建新项目。不支持并行提交同一项目的多个批次（HTTP 409），待上个批次结束后提交。

### 5.6 Python 服务端客户端示例

```python
import time
import httpx

base = 'http://127.0.0.1:7863'
with httpx.Client(timeout=60) as client:
    r = client.post(base + '/api/generate', json={
        'character_description': '成年女性，黑色长发，鹅蛋脸',
        'prompts': ['正面清晰半身肖像', '街边咖啡店阅读', '夕阳下海边漫步'],
        'size': '1024*1536',
    })
    r.raise_for_status()
    task = r.json()
    while True:
        r = client.get(base + task['status_url'])
        r.raise_for_status()
        result = r.json()
        print(f"{result['progress']}% 成功 {result['completed']}/{result['total']}")
        if result['status'] in {'succeeded', 'partial_failed', 'failed', 'interrupted'}:
            break
        time.sleep(2)
    for item in result['images']:
        if item['status'] == 'succeeded':
            print(base + item['url'])
        else:
            print(item.get('error'))
```

调用方应持久保存 job_id 和 project_id，轮询异常时重试 GET 而非重新 POST。对未确认是否已被受理的 POST，不应盲目重发；当前版本没有客户端幂等键。

## 6. 请求参数

| 参数 | 类型 | 默认 | 含义 |
|---|---|---|---|
| `prompt` | string | — | 与 prompts 二选一 |
| `prompts` | string[] | — | 1–6 个独立场景 |
| `count` | integer | 1 | prompt 模式下 1–6，不能与 prompts 同用 |
| `project_id` | UUID | 新建 | 复用固定参考图和设定 |
| `character_description` | string | 空 | 创建新项目时使用的固定角色描述 |
| `reference_images` | string[] | [] | 新项目参考图，最多 3 张 Data URL |
| `size` | string | 1024*1024 | 宽*高，也接受 x；面积和比例由代码校验 |
| `seed` | integer | 随机 | 范围 0–2147483647；按图序递增，种子并非身份锁 |
| `prompt_extend` | boolean | true | 百炼提示词增强 |
| `enable_thinking` | boolean | false | 默认关闭以降低耗时；仅增强开启时生效 |
| `negative_prompt` | string | 空 | 反向提示词 |
| `watermark` | boolean | false | 是否启用上游水印参数 |

## 7. 稳定性、安全与排错

- 默认仅本机访问，不要直接把接口暴露给公网。如确需局域网，将 HOST 改为 `0.0.0.0`，设置强随机 `LOCAL_API_KEY`，调用全部 `/api/` 接口时增加 `X-API-Key` 请求头，并配置防火墙。健康检查和 Swagger 不受该 Key 限制；正式外部使用还需网关、请求体限制、配额、TLS 和用户隔离。
- `.env`、参考图、生成图、运行日志均不提交 GitHub；仅提交 `.env.example`。项目 metadata 含用户提示词，请保护输出目录。
- HTTP 422：检查 count、prompts、参考图大小和 size。503：本地未填写 Key 或模型配置错误。409：同一项目正在运行。429：本地任务队列满或上游限流（查看逐图错误）。百炼 401/403：检查 API Key、业务空间、模型权限。
- 首张参考图生成失败时，后续任务不会继续，以免人物不一致；请检查错误再创建批次。部分失败时可用同一项目 ID 只重新提交失败场景。对上游读超时等结果不确定的场景，先核实调用记录和计费，再手动重提。
- 任务状态与图片保存在本地，但执行队列不是持久化队列。重启时未结束任务标记 interrupted，不自动恢复生成，已经成功保存的图片保留。不要多进程或让多个服务实例共用 output 目录。
- 无自动人脸相似度打分、无强制审核、无客户端幂等键；不承诺像素级人脸一致或 exactly-once 计费。

## 8. 本地测试

```bash
uv pip install pytest
uv run --no-project python -m pytest -q
```

测试用 MockTransport 模拟百炼响应，不消耗 API 额度。真实出图、账号配额和人物一致性需填写 Key 后实际验证。

官方 API 文档：<https://help.aliyun.com/zh/model-studio/qwen-image-generation-and-editing-api-reference>
