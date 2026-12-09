import base64
import io
import json
import time

import httpx
from fastapi.testclient import TestClient
from PIL import Image
import server


def test_batch_and_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(server, 'PROJECTS', tmp_path / 'projects')
    monkeypatch.setattr(server, 'JOBS', tmp_path / 'jobs')
    monkeypatch.setattr(server, 'API_KEY', 'mock-key')
    monkeypatch.setattr(server, 'LOCAL_KEY', '')
    monkeypatch.setattr(server, 'MODEL', 'qwen-image-3.0')
    raw = io.BytesIO()
    Image.new('RGB', (512, 512), 'red').save(raw, 'PNG')
    url = 'data:image/png;base64,' + base64.b64encode(raw.getvalue()).decode()
    payloads = []

    def upstream(request):
        assert request.headers['Authorization'] == 'Bearer mock-key'
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json={'request_id': 'mock-id', 'output': {'choices': [{'message': {'content': [{'image': url}]}}]}})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(server.httpx, 'AsyncClient', lambda **kwargs: real_client(transport=httpx.MockTransport(upstream), **kwargs))

    def finished(client, submitted):
        assert submitted.status_code == 202, submitted.text
        for _ in range(300):
            job = client.get(submitted.json()['status_url']).json()
            if job['status'] not in ('queued', 'running'):
                return job
            time.sleep(.02)
        raise AssertionError('mock job did not finish')

    with TestClient(server.app) as client:
        assert client.get('/health').json()['max_batch'] == 6
        for count in (0, 7, 10, 11):
            assert client.post('/api/generate', json={'prompt':'test','count':count}).status_code == 422
        assert client.post('/api/generate', json={'prompts':['scene'] * 7}).status_code == 422
        assert not payloads  # invalid requests must never call the billable API
        first = finished(client, client.post('/api/generate', json={'prompts':[f'scene {i}' for i in range(6)], 'seed':123}))
        assert first['status'] == 'succeeded', first
        assert first['completed'] == 6 and first['progress'] == 100
        assert len(payloads) == 6
        assert len(payloads[0]['input']['messages'][0]['content']) == 1
        ref = payloads[1]['input']['messages'][0]['content'][0]['image']
        assert all(p['input']['messages'][0]['content'][0]['image'] == ref for p in payloads[1:])
        assert all(p['parameters']['n'] == 1 for p in payloads)
        assert client.get(first['images'][0]['url']).content.startswith(b'\x89PNG')
        assert client.get(first['images'][5]['url']).content.startswith(b'\x89PNG')
        assert client.get(f"/api/jobs/{first['job_id']}/images/07.png").status_code == 404
        second = finished(client, client.post('/api/generate', json={'project_id':first['project_id'],'prompt':'new scene'}))
        assert second['status'] == 'succeeded'
        assert payloads[-1]['input']['messages'][0]['content'][0]['image'] == ref
        third = finished(client, client.post('/api/generate', json={'reference_images':[url],'prompt':'from uploaded reference'}))
        assert third['status'] == 'succeeded'
        assert 'image' in payloads[-1]['input']['messages'][0]['content'][0]
        fourth = finished(client, client.post('/api/generate', json={'project_id':first['project_id'],'prompt':'same prompt','count':6}))
        assert fourth['status'] == 'succeeded' and fourth['completed'] == 6
        assert len(payloads) == 14


def test_anchor_failure_stops_remaining(tmp_path, monkeypatch):
    monkeypatch.setattr(server, 'PROJECTS', tmp_path / 'projects')
    monkeypatch.setattr(server, 'JOBS', tmp_path / 'jobs')
    monkeypatch.setattr(server, 'API_KEY', 'mock-key')
    monkeypatch.setattr(server, 'LOCAL_KEY', '')
    calls = []
    async def reject(*args):
        calls.append(1)
        raise server.UpstreamError('mock rejection')
    monkeypatch.setattr(server, 'generate_image', reject)
    with TestClient(server.app) as client:
        r = client.post('/api/generate', json={'prompt':'test','count':3})
        assert r.status_code == 202
        for _ in range(100):
            job = client.get(r.json()['status_url']).json()
            if job['status'] == 'failed':
                break
            time.sleep(.02)
        assert job['status'] == 'failed' and job['failed'] == 3 and job['progress'] == 100
        assert len(calls) == 1
