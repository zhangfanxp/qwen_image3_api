"""Submit a new project with 1–3 local reference images."""
import base64
import io
import os
import sys
from pathlib import Path
import httpx
from PIL import Image, ImageOps
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / '.env')
if not 1 <= len(sys.argv[1:]) <= 3:
    raise SystemExit('Usage: python example_reference.py photo1.jpg [photo2.jpg photo3.jpg]')
refs = []
for filename in sys.argv[1:]:
    with Image.open(filename) as im:
        im = ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((1536, 1536))
        out = io.BytesIO()
        im.save(out, 'JPEG', quality=92)
        refs.append('data:image/jpeg;base64,' + base64.b64encode(out.getvalue()).decode())
headers = {'X-API-Key': os.environ['LOCAL_API_KEY']} if os.getenv('LOCAL_API_KEY') else {}
response = httpx.post(f"http://127.0.0.1:{os.getenv('PORT', '7863')}/api/generate", headers=headers, json={
    'reference_images': refs,
    'prompts': ['参考人物在街头漫步，写实电影感', '参考人物在咖啡店阅读，柔和自然光', '参考人物在海边欣赏夕阳'],
    'size': '1024*1536',
}, timeout=60)
response.raise_for_status()
print(response.text)
