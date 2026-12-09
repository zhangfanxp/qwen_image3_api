"""Local Qwen Image 3.0 batch API. Run with one Uvicorn worker."""
from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import logging
import os
import random
import re
import secrets
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / '.env')
DATA = Path(os.getenv('DATA_DIR', 'output')).expanduser()
if not DATA.is_absolute():
    DATA = ROOT / DATA
PROJECTS, JOBS = DATA / 'projects', DATA / 'jobs'
API_KEY = os.getenv('DASHSCOPE_API_KEY', '').strip()
MODEL = os.getenv('DASHSCOPE_MODEL', 'qwen-image-3.0').strip()
ENDPOINT = os.getenv('DASHSCOPE_API_URL', 'https://llm-0nr9mznstg4wrz4h.cn-beijing.maas.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation')
MAX_BATCH = 6  # Hard limit per local generation job.
CONCURRENCY = max(1, min(MAX_BATCH, int(os.getenv('MAX_CONCURRENCY', '2'))))
MAX_JOBS = max(1, int(os.getenv('MAX_ACTIVE_JOBS', '8')))
TIMEOUT = float(os.getenv('REQUEST_TIMEOUT', '600'))
RETRIES = max(0, min(5, int(os.getenv('MAX_RETRIES', '2'))))
LOCAL_KEY = os.getenv('LOCAL_API_KEY', '').strip()
MAX_REF = 10 * 1024 * 1024
MAX_OUTPUT = 50 * 1024 * 1024
LOG = logging.getLogger('uvicorn.error')
Image.MAX_IMAGE_PIXELS = 64_000_000

Prompt = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    project_id: UUID | None = None
    prompt: Prompt | None = None
    prompts: list[Prompt] | None = Field(default=None, min_length=1, max_length=MAX_BATCH)
    count: int | None = Field(default=None, ge=1, le=MAX_BATCH)
    character_description: str = Field(default='', max_length=3000)
    reference_images: list[str] = Field(default_factory=list, max_length=3)
    size: str = '1024*1024'
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    prompt_extend: bool = True
    enable_thinking: bool = False
    negative_prompt: str = Field(default='', max_length=3000)
    watermark: bool = False

    @model_validator(mode='after')
    def validate_request(self):
        if (self.prompt is None) == (self.prompts is None):
            raise ValueError('Provide exactly one of prompt or prompts')
        if self.prompts is not None and self.count is not None:
            raise ValueError('count is only used with prompt')
        if self.project_id is not None and (self.reference_images or self.character_description):
            raise ValueError('Existing project uses its stored references and description; omit both fields')
        m = re.fullmatch(r'(\d{1,5})[xX*×](\d{1,5})', self.size)
        if not m:
            raise ValueError('size must be WIDTH*HEIGHT')
        w, h = map(int, m.groups())
        if not 512**2 <= w*h <= 2048**2 or min(w,h) <= 0 or max(w,h) > 8*min(w,h):
            raise ValueError('size area must be 512²–2048² pixels and aspect ratio within 1:8–8:1')
        self.size = f'{w}*{h}'
        for value in self.reference_images:
            if len(value) > (MAX_REF * 4 // 3 + 1024):
                raise ValueError('Reference image exceeds 10 MB')
        return self

    def scenes(self):
        return self.prompts if self.prompts is not None else [self.prompt] * (self.count or 1)


def now():
    return datetime.now(timezone.utc).isoformat()


def write_bytes(path: Path, data: bytes):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def write_json(path: Path, obj):
    write_bytes(path, json.dumps(obj, ensure_ascii=False, indent=2).encode('utf-8'))


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def decode_data_url(value: str, limit: int) -> bytes:
    prefix, sep, encoded = value.partition(',')
    if not sep or not re.fullmatch(r'data:image/[a-zA-Z0-9.+-]+;base64', prefix):
        raise ValueError('Use image Data URL: data:image/jpeg;base64,...')
    if len(encoded) > (limit * 4 // 3 + 8):
        raise ValueError('Image exceeds size limit')
    try:
        raw = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise ValueError('Invalid Base64 image') from exc
    if len(raw) > limit:
        raise ValueError('Image exceeds size limit')
    return raw


def as_reference(raw: bytes) -> bytes:
    """Validate and reduce reference payload; keep face detail at up to 1536 px."""
    with Image.open(io.BytesIO(raw)) as im:
        if max(im.size) > 8000 or max(im.size) > 10 * min(im.size):
            raise ValueError('Reference dimensions exceed supported range')
        im = ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        im.save(out, 'JPEG', quality=92)
        return out.getvalue()


def as_png(raw: bytes) -> bytes:
    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        out = io.BytesIO()
        im.save(out, 'PNG')
        return out.getvalue()


def data_url(path: Path):
    return 'data:image/jpeg;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')


class UpstreamError(Exception):
    pass


def upstream_error(response: httpx.Response, payload: dict | None = None):
    payload = payload or {}
    # Do not expose arbitrary upstream messages (which can echo request data).
    code = str(payload.get('code', 'unknown'))[:100]
    rid = str(payload.get('request_id') or response.headers.get('x-request-id', 'unknown'))[:100]
    return UpstreamError(f'百炼 HTTP {response.status_code}, code={code}, request_id={rid}')


async def generate_image(app: FastAPI, req: GenerateRequest, prompt: str, refs: list[str], seed: int):
    content = [{'image': r} for r in refs] + [{'text': prompt}]
    params = {'n': 1, 'size': req.size, 'seed': seed, 'prompt_extend': req.prompt_extend,
              'watermark': req.watermark, 'response_format': 'b64_json'}
    if req.prompt_extend:
        params.update(prompt_extend_mode='direct', enable_thinking=req.enable_thinking)
    if req.negative_prompt:
        params['negative_prompt'] = req.negative_prompt
    payload = {'model': MODEL, 'input': {'messages': [{'role': 'user', 'content': content}]}, 'parameters': params}
    client = app.state.client
    for attempt in range(RETRIES + 1):
        try:
            async with app.state.upstream_limit:
                response = await client.post(ENDPOINT, json=payload, headers={'Authorization': f'Bearer {API_KEY}'})
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            if attempt == RETRIES:
                raise UpstreamError(f'连接百炼失败：{type(exc).__name__}') from exc
            await asyncio.sleep(2**attempt + random.random())
            continue
        except httpx.RequestError as exc:
            # A read/write timeout may mean generation already happened and was billed.
            raise UpstreamError(f'百炼请求结果不确定：{type(exc).__name__}；未自动重新提交，以避免重复计费') from exc
        try:
            body = response.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        if response.status_code == 429 and attempt < RETRIES:
            try:
                delay = max(0, min(60, float(response.headers.get('Retry-After', '0'))))
            except ValueError:
                delay = 0
            await asyncio.sleep(max(delay, 2**attempt + random.random()))
            continue
        if response.is_error or body.get('code'):
            raise upstream_error(response, body)
        try:
            images = [item['image'] for choice in body['output']['choices']
                      for item in choice['message']['content'] if 'image' in item]
            result = images[0]
        except (KeyError, IndexError, TypeError) as exc:
            raise UpstreamError('百炼响应未包含图片；未自动重新生成') from exc
        if not isinstance(result, str):
            raise UpstreamError('百炼图片响应格式错误')
        try:
            if result.startswith('data:'):
                raw = decode_data_url(result, MAX_OUTPUT)
            elif result.startswith('https://'):
                # Fallback for a gateway returning URL despite response_format.
                # No API key is sent to the image host; retries only download, never regenerate.
                for d in range(3):
                    try:
                        async with client.stream('GET', result, follow_redirects=True) as download:
                            download.raise_for_status()
                            buf = bytearray()
                            async for chunk in download.aiter_bytes():
                                buf.extend(chunk)
                                if len(buf) > MAX_OUTPUT:
                                    raise ValueError('Output image too large')
                            raw = bytes(buf)
                        break
                    except httpx.HTTPError:
                        if d == 2:
                            raise
                        await asyncio.sleep(2**d)
            else:
                raise ValueError('Unsupported output format')
            png = await asyncio.to_thread(as_png, raw)
        except Exception as exc:
            raise UpstreamError(f'图片解码或下载失败：{type(exc).__name__}；未重新提交生成') from exc
        return png, str(body.get('request_id', '')), body.get('usage', {})
    raise UpstreamError('重试次数耗尽')


def snapshot(job: dict):
    job['updated_at'] = now()
    job['completed'] = sum(i['status'] == 'succeeded' for i in job['images'])
    job['failed'] = sum(i['status'] == 'failed' for i in job['images'])
    job['progress'] = round(100 * (job['completed'] + job['failed']) / job['total'])
    write_json(JOBS / job['job_id'] / 'status.json', job)


def describe_scene(scene: str, description: str, has_reference: bool):
    parts = []
    if has_reference:
        parts.append('参考图是本项目固定的人物身份依据。保持对应人物的面部结构、五官、肤色、年龄观感和身份可辨识特征一致，不替换成其他人。按本次场景要求改变动作、表情、服装、环境和构图；除非场景明确要求，不复制参考图的背景和姿势。多人物时保持各自身份对应，不混合五官。')
    if description:
        parts.append('固定人物设定：' + description)
    parts.append('本次场景：' + scene)
    return '\n'.join(parts)


async def run_job(app: FastAPI, req: GenerateRequest, job: dict):
    pdir = PROJECTS / job['project_id']
    jdir = JOBS / job['job_id']
    try:
        job['status'] = 'running'
        snapshot(job)
        meta = read_json(pdir / 'project.json')
        paths = sorted(pdir.glob('reference_*.jpg'))
        refs = [data_url(p) for p in paths]
        description = meta['character_description']
        scenes = req.scenes()

        async def one(index: int, references: list[str], anchor: bool = False):
            item = job['images'][index]
            item['status'] = 'running'
            snapshot(job)
            try:
                png, rid, usage = await generate_image(app, req, describe_scene(scenes[index], description, bool(references)), references, item['seed'])
                fname = f'{index+1:02d}.png'
                write_bytes(jdir / fname, png)
                if anchor:
                    ref = await asyncio.to_thread(as_reference, png)
                    write_bytes(pdir / 'reference_01.jpg', ref)
                item.update(status='succeeded', url=f"/api/jobs/{job['job_id']}/images/{fname}", request_id=rid, usage=usage)
                return True
            except Exception as exc:
                item.update(status='failed', error=str(exc) if isinstance(exc, UpstreamError) else f'本地处理失败：{type(exc).__name__}')
                return False
            finally:
                snapshot(job)

        start = 0
        if not refs:
            # First requested scene doubles as identity anchor; no extra charged generation.
            if not await one(0, [], anchor=True):
                for item in job['images'][1:]:
                    item.update(status='failed', error='首张人物参考图生成失败；为避免人物漂移，未提交此场景')
                job['status'] = 'failed'
                snapshot(job)
                return
            refs = [data_url(pdir / 'reference_01.jpg')]
            start = 1
        # All later scenes use the exact same original reference(s), never chained outputs.
        await asyncio.gather(*(one(i, refs) for i in range(start, len(scenes))))
        job['status'] = 'succeeded' if job['completed'] == job['total'] else ('partial_failed' if job['completed'] else 'failed')
        snapshot(job)
    except asyncio.CancelledError:
        for item in job['images']:
            if item['status'] in ('queued', 'running'):
                item.update(status='failed', error='服务停止，可能有未确认的上游请求')
        job['status'] = 'interrupted'
        snapshot(job)
        raise
    except Exception as exc:
        LOG.error('Job %s failed: %s', job['job_id'], type(exc).__name__)
        for item in job['images']:
            if item['status'] in ('queued', 'running'):
                item.update(status='failed', error=f'任务处理失败：{type(exc).__name__}')
        job['status'] = 'partial_failed' if any(i['status'] == 'succeeded' for i in job['images']) else 'failed'
        snapshot(job)
    finally:
        app.state.active_projects.discard(job['project_id'])


@asynccontextmanager
async def lifespan(app: FastAPI):
    PROJECTS.mkdir(parents=True, exist_ok=True)
    JOBS.mkdir(parents=True, exist_ok=True)
    for path in JOBS.glob('*/status.json'):
        try:
            job = read_json(path)
            if job['status'] in ('queued', 'running'):
                job['status'] = 'interrupted'
                for item in job['images']:
                    if item['status'] in ('queued', 'running'):
                        item.update(status='failed', error='服务重启；上游执行状态未知，未自动重复提交')
                snapshot(job)
        except (OSError, ValueError, KeyError):
            LOG.warning('Cannot recover job %s', path.parent.name)
    app.state.tasks = set()
    app.state.active_projects = set()
    app.state.upstream_limit = asyncio.Semaphore(CONCURRENCY)
    app.state.client = httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT, connect=15, pool=30), limits=httpx.Limits(max_connections=CONCURRENCY+4, max_keepalive_connections=CONCURRENCY+4))
    try:
        yield
    finally:
        tasks = list(app.state.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await app.state.client.aclose()


app = FastAPI(title='Qwen Image Batch API', version='1.1.0', lifespan=lifespan)


@app.middleware('http')
async def authenticate(request: Request, call_next):
    if LOCAL_KEY and request.url.path.startswith('/api/'):
        from fastapi.responses import JSONResponse
        supplied = request.headers.get('X-API-Key', '')
        if not secrets.compare_digest(supplied.encode(), LOCAL_KEY.encode()):
            return JSONResponse({'detail': 'Invalid X-API-Key'}, status_code=401)
    return await call_next(request)


@app.get('/health')
async def health():
    return {'status': 'ok', 'model': MODEL, 'api_key_configured': bool(API_KEY and API_KEY != 'sk-your-api-key'), 'max_batch': MAX_BATCH, 'max_concurrency': CONCURRENCY, 'active_jobs': len(app.state.tasks)}


@app.post('/api/generate', status_code=202)
async def submit(req: GenerateRequest):
    if not API_KEY or API_KEY == 'sk-your-api-key':
        raise HTTPException(503, '请在 .env 中设置 DASHSCOPE_API_KEY 并重启')
    if MODEL not in ('qwen-image-3.0', 'qwen-image-3.0-pro'):
        raise HTTPException(503, 'DASHSCOPE_MODEL 必须为 Qwen Image 3.0 系列')
    if len(app.state.tasks) >= MAX_JOBS:
        raise HTTPException(429, '任务队列已满，请稍后提交')
    pid = str(req.project_id or uuid4())
    pdir = PROJECTS / pid
    if pid in app.state.active_projects:
        raise HTTPException(409, '同一项目已有生成任务，请待其完成再提交')
    if req.project_id is not None:
        if not (pdir / 'project.json').is_file():
            raise HTTPException(404, '项目不存在')
        if read_json(pdir / 'project.json')['model'] != MODEL:
            raise HTTPException(409, '项目模型与当前配置不同；请恢复原模型或创建新项目')
    else:
        # Prepare references before committing project. No user-supplied remote URLs/paths.
        try:
            refs = [as_reference(decode_data_url(v, MAX_REF)) for v in req.reference_images]
        except Exception as exc:
            raise HTTPException(422, f'参考图无效：{type(exc).__name__}') from exc
        pdir.mkdir(parents=True, exist_ok=False)
        for index, ref in enumerate(refs, 1):
            write_bytes(pdir / f'reference_{index:02d}.jpg', ref)
        write_json(pdir / 'project.json', {'project_id': pid, 'character_description': req.character_description, 'created_at': now(), 'model': MODEL})
    jid = str(uuid4())
    (JOBS / jid).mkdir(parents=True)
    seed = req.seed if req.seed is not None else secrets.randbelow(2**31)
    scenes = req.scenes()
    job = {'job_id': jid, 'project_id': pid, 'status': 'queued', 'model': MODEL, 'size': req.size,
           'created_at': now(), 'total': len(scenes), 'images': [
               {'index': i+1, 'prompt': scene, 'seed': (seed+i) % 2**31, 'status': 'queued'} for i, scene in enumerate(scenes)]}
    snapshot(job)
    app.state.active_projects.add(pid)
    task = asyncio.create_task(run_job(app, req, job))
    app.state.tasks.add(task)
    task.add_done_callback(app.state.tasks.discard)
    return {'job_id': jid, 'project_id': pid, 'status': 'queued', 'total': len(scenes), 'status_url': f'/api/jobs/{jid}'}


@app.get('/api/jobs/{job_id}')
async def job_status(job_id: UUID):
    path = JOBS / str(job_id) / 'status.json'
    if not path.is_file():
        raise HTTPException(404, '任务不存在')
    return read_json(path)


@app.get('/api/jobs/{job_id}/images/{filename}')
async def image_file(job_id: UUID, filename: str):
    # Keep existing images from the previous version accessible; new jobs cannot exceed 6.
    if not re.fullmatch(r'(0[1-9]|10)\.png', filename):
        raise HTTPException(404, '图片不存在')
    path = JOBS / str(job_id) / filename
    if not path.is_file():
        raise HTTPException(404, '图片尚未生成或不存在')
    return FileResponse(path, media_type='image/png')


@app.get('/api/projects/{project_id}')
async def project_status(project_id: UUID):
    pdir = PROJECTS / str(project_id)
    if not (pdir / 'project.json').is_file():
        raise HTTPException(404, '项目不存在')
    return {**read_json(pdir / 'project.json'), 'reference_count': len(list(pdir.glob('reference_*.jpg'))), 'active': str(project_id) in app.state.active_projects}


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host=os.getenv('HOST', '127.0.0.1'), port=int(os.getenv('PORT', '7863')), workers=1)
