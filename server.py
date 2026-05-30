"""
AI 图像生成企业平台 - 后端服务
双击 一键启动.bat 即可运行，员工通过浏览器访问。
"""
import os, sys, json, time, uuid, asyncio, base64
from datetime import datetime, date, timedelta
from pathlib import Path
from contextlib import asynccontextmanager

import bcrypt

from fastapi import FastAPI, HTTPException, Depends, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from jose import jwt
from openai import AsyncOpenAI
import aiosqlite

# === 配置 ===
BASE_DIR = Path(__file__).parent
STORAGE_DIR = BASE_DIR / "storage"
DB_PATH = BASE_DIR / "data.db"
STORAGE_DIR.mkdir(exist_ok=True)

from dotenv import load_dotenv
load_dotenv(BASE_DIR / ".env")

SECRET_KEY = os.getenv("SECRET_KEY", "ai-card-tool-secret-2024")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip() or None
DEFAULT_DAILY_QUOTA = int(os.getenv("DEFAULT_DAILY_QUOTA", "50"))

# 并发控制：同时最多几个请求调用 OpenAI
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT", "5"))
semaphore = asyncio.Semaphore(MAX_CONCURRENT)

# OpenAI 客户端 - 初始化为 None，由 lifespan 负责加载
openai_client = None

# === 数据库初始化 ===
DB_INIT_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    display_name TEXT DEFAULT '',
    role TEXT DEFAULT 'user',
    daily_quota INTEGER DEFAULT 50,
    monthly_quota INTEGER DEFAULT 1000,
    is_active INTEGER DEFAULT 1,
    created_at TEXT DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS generations (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    preset TEXT DEFAULT '',
    white_bg INTEGER DEFAULT 0,
    ratio TEXT DEFAULT '1:1',
    file_path TEXT,
    status TEXT DEFAULT 'pending',
    error_msg TEXT DEFAULT '',
    created_at TEXT DEFAULT (datetime('now','localtime')),
    FOREIGN KEY (user_id) REFERENCES users(id)
);
CREATE TABLE IF NOT EXISTS templates (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT DEFAULT '',
    prompt_template TEXT NOT NULL,
    created_at TEXT DEFAULT (datetime('now','localtime'))
);
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS providers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    api_key TEXT NOT NULL,
    base_url TEXT DEFAULT '',
    model TEXT NOT NULL DEFAULT 'gpt-image-1',
    is_active INTEGER DEFAULT 1,
    is_default INTEGER DEFAULT 0,
    sort_order INTEGER DEFAULT 0,
    created_at TEXT DEFAULT (datetime('now','localtime'))
);
"""

async def init_db():
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executescript(DB_INIT_SQL)
        # 创建默认管理员 admin/admin123
        admin_hash = hash_password("admin123")
        await db.execute(
            "INSERT OR IGNORE INTO users (id, username, password_hash, display_name, role, daily_quota, monthly_quota) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("admin-001", "admin", admin_hash, "管理员", "admin", 999, 99999)
        )
        await db.commit()
        # 预置模板
        templates = [
            ("tpl-01", "端午节-粽子卡通", "节日", "A cute cartoon zongzi (rice dumpling) character with a happy face, holding a dragon boat paddle, festive Dragon Boat Festival atmosphere, traditional Chinese style, vibrant colors"),
            ("tpl-02", "端午节-龙舟", "节日", "A colorful dragon boat racing scene, traditional Chinese Dragon Boat Festival, splashing water, team of rowers, festive atmosphere, bright sunny day"),
            ("tpl-03", "中秋节-月饼", "节日", "Elegant mooncakes arrangement with a full moon background, Mid-Autumn Festival theme, traditional Chinese lanterns, warm golden lighting, premium food photography style"),
            ("tpl-04", "双11大促", "活动", "Dynamic shopping festival promotional visual, bold red and gold colors, gift boxes flying, confetti, celebration atmosphere, modern e-commerce style"),
            ("tpl-05", "产品展示-食品", "产品", "Premium food product photography, elegant plating, soft natural lighting, shallow depth of field, clean minimalist background, commercial quality"),
            ("tpl-06", "产品展示-护肤品", "产品", "Luxury skincare product bottle on marble surface, soft diffused lighting, water droplets, botanical elements, high-end beauty brand aesthetic"),
        ]
        for t in templates:
            await db.execute("INSERT OR IGNORE INTO templates (id, name, category, prompt_template) VALUES (?, ?, ?, ?)", t)
        await db.commit()

# === FastAPI 应用 ===
@asynccontextmanager
async def lifespan(app):
    global openai_client, semaphore
    await init_db()

    # 优先从数据库加载已保存的设置
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute("SELECT key, value FROM settings")
        rows = await cur.fetchall()
        saved = {row[0]: row[1] for row in rows}

    # 尝试从数据库加载 API 配置
    api_key = saved.get("openai_api_key", "").strip() or (OPENAI_API_KEY if not OPENAI_API_KEY.startswith("sk-your") else "")
    base_url = saved.get("openai_base_url", "").strip() or OPENAI_BASE_URL

    if api_key:
        try:
            kwargs = {"api_key": api_key}
            if base_url:
                kwargs["base_url"] = base_url
            openai_client = AsyncOpenAI(**kwargs)
            app.state.openai_client = openai_client
            print(f"[INFO] OpenAI client initialized from {'database' if saved.get('openai_api_key') else '.env'}")
        except Exception as e:
            print(f"[WARNING] Failed to initialize OpenAI client: {e}")
            openai_client = None
            app.state.openai_client = None

    if saved.get("max_concurrent"):
        try:
            semaphore = asyncio.Semaphore(int(saved["max_concurrent"]))
        except Exception:
            pass

    yield

# CORS：前端由同一服务提供，正常情况下为同源请求。如需跨域访问，在 .env 中配置 ALLOWED_ORIGINS
ALLOWED_ORIGINS = [
    "http://localhost:8000",
    "http://localhost:7860",
    "http://127.0.0.1:8000",
    "http://127.0.0.1:7860",
]
extra_origins = os.getenv("ALLOWED_ORIGINS", "")
if extra_origins:
    ALLOWED_ORIGINS.extend(o.strip() for o in extra_origins.split(",") if o.strip())

app = FastAPI(title="AI Card Tool", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"], allow_credentials=True)
app.mount("/storage", StaticFiles(directory=str(STORAGE_DIR)), name="storage")

# === 工具函数 ===
def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()

def verify_password(pw: str, hashed: str) -> bool:
    return bcrypt.checkpw(pw.encode(), hashed.encode())

def create_token(user_id: str, role: str) -> str:
    # Token 有效期 24 小时（之前是 7 天，安全性较差）
    payload = {"sub": user_id, "role": role, "exp": time.time() + 86400}
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")

async def get_current_user(request: Request) -> dict:
    token = request.headers.get("Authorization", "").replace("Bearer ", "")
    if not token:
        raise HTTPException(401, "Not logged in")
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
    except Exception:
        raise HTTPException(401, "Session expired, please login again")
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM users WHERE id = ?", (payload["sub"],))
        user = await cur.fetchone()
    if not user or not user["is_active"]:
        raise HTTPException(403, "Account disabled")
    return dict(user)

async def get_today_usage(user_id: str) -> int:
    today = date.today().isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "SELECT COUNT(*) FROM generations WHERE user_id = ? AND status = 'done' AND created_at LIKE ?",
            (user_id, f"{today}%")
        )
        row = await cur.fetchone()
    return row[0] if row else 0

async def get_month_usage(user_id: str) -> int:
    """获取当月使用量"""
    month_prefix = date.today().strftime("%Y-%m")
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "SELECT COUNT(*) FROM generations WHERE user_id = ? AND status = 'done' AND created_at LIKE ?",
            (user_id, f"{month_prefix}%")
        )
        row = await cur.fetchone()
    return row[0] if row else 0

# === 请求模型 ===
class LoginReq(BaseModel):
    username: str
    password: str

class GenerateReq(BaseModel):
    prompt: str
    ratio: str = "1:1"
    white_bg: bool = False
    preset: str = ""
    provider_id: str = ""
    enhance: bool = True

class CreateUserReq(BaseModel):
    username: str
    password: str
    display_name: str = ""
    daily_quota: int = 50
    monthly_quota: int = 1000

class UpdateQuotaReq(BaseModel):
    daily_quota: int
    monthly_quota: int

class ChangePasswordReq(BaseModel):
    old_password: str
    new_password: str

class ResetPasswordReq(BaseModel):
    new_password: str

# === API 路由：认证 ===
@app.post("/api/login")
async def login(req: LoginReq):
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM users WHERE username = ?", (req.username,))
        user = await cur.fetchone()
    if not user or not verify_password(req.password, user["password_hash"]):
        raise HTTPException(401, "Invalid username or password")
    if not user["is_active"]:
        raise HTTPException(403, "Account disabled, contact admin")
    token = create_token(user["id"], user["role"])
    return {"token": token, "user": {"id": user["id"], "username": user["username"],
            "display_name": user["display_name"], "role": user["role"]}}

@app.get("/api/me")
async def get_me(request: Request):
    user = await get_current_user(request)
    user.pop("password_hash", None)
    today_used = await get_today_usage(user["id"])
    month_used = await get_month_usage(user["id"])
    return {
        "user": user,
        "today_used": today_used,
        "today_remaining": user["daily_quota"] - today_used,
        "month_used": month_used,
        "month_remaining": user["monthly_quota"] - month_used
    }

@app.post("/api/change-password")
async def change_password(req: ChangePasswordReq, request: Request):
    """用户修改自己的密码"""
    user = await get_current_user(request)
    # 验证旧密码
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT password_hash FROM users WHERE id = ?", (user["id"],))
        row = await cur.fetchone()
    if not row or not verify_password(req.old_password, row["password_hash"]):
        raise HTTPException(400, "旧密码错误")
    if len(req.new_password) < 6:
        raise HTTPException(400, "新密码至少6位")
    # 更新密码
    new_hash = hash_password(req.new_password)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, user["id"]))
        await db.commit()
    return {"ok": True, "message": "密码修改成功"}

# === 图像生成核心 ===
# 比例预设：宽:高 → OpenAI 支持的尺寸
RATIO_TO_SIZE = {
    "1:1": "1024x1024",
    "9:5.4": "1536x1024",   # 物理卡片比例，后处理裁切到 1620x972
    "16:9": "1536x1024",
    "9:16": "1024x1536",
    "3:2": "1536x1024",
    "2:3": "1024x1536",
}

WHITE_BG_PREFIX = "Product on a pure solid white background (#FFFFFF), studio lighting, clean isolated subject, no shadows on the background. "

ENHANCE_SYSTEM_PROMPT = """You are an expert AI image prompt engineer. Your job is to take a user's brief description (often in Chinese) and transform it into a highly detailed, professional English prompt for an AI image generator.

Rules:
- Translate any Chinese to English
- Add specific artistic details: lighting, composition, color palette, mood, style
- Add technical quality keywords: 8K, ultra-detailed, professional photography, cinematic lighting, etc.
- Keep the user's core intent intact
- If the user mentions a specific style (cartoon, realistic, etc.), respect it
- Output ONLY the enhanced prompt, nothing else
- Keep it under 300 words"""

async def enhance_prompt(raw_prompt: str, use_client: AsyncOpenAI) -> str:
    """Use GPT to enhance short descriptions into professional English prompts"""
    try:
        resp = await asyncio.wait_for(
            use_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": ENHANCE_SYSTEM_PROMPT},
                    {"role": "user", "content": raw_prompt}
                ],
                max_tokens=500,
                temperature=0.7,
            ),
            timeout=30
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"[Prompt enhancement failed, using original] {e}")
        return raw_prompt

async def generate_image_core(user_id: str, prompt: str, ratio: str, white_bg: bool, preset: str, provider_id: str = "", enhance: bool = False) -> dict:
    """Call AI to generate image, supports multiple providers/models"""
    gen_id = uuid.uuid4().hex
    size = RATIO_TO_SIZE.get(ratio, "1024x1024")

    # 获取服务商配置
    use_client = openai_client
    use_model = os.getenv("DEFAULT_MODEL", "dall-e-3")
    provider_info = "默认配置"

    if not use_client and not provider_id:
        # 未配置默认 API Key，尝试从数据库获取默认服务商
        async with aiosqlite.connect(DB_PATH) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute("SELECT * FROM providers WHERE is_default=1 AND is_active=1")
            prov = await cur.fetchone()
            if prov:
                kwargs = {"api_key": prov["api_key"]}
                if prov["base_url"]:
                    kwargs["base_url"] = prov["base_url"]
                use_client = AsyncOpenAI(**kwargs)
                use_model = prov["model"]
                provider_info = f"服务商: {prov['name']}, Model: {prov['model']}"

        if not use_client:
            raise HTTPException(500, "未配置 API Key，请联系管理员")

    if provider_id:
        async with aiosqlite.connect(DB_PATH) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute("SELECT * FROM providers WHERE id=? AND is_active=1", (provider_id,))
            prov = await cur.fetchone()
            if prov:
                kwargs = {"api_key": prov["api_key"]}
                if prov["base_url"]:
                    kwargs["base_url"] = prov["base_url"]
                use_client = AsyncOpenAI(**kwargs)
                use_model = prov["model"]
                provider_info = f"服务商: {prov['name']}, Base URL: {prov['base_url']}, Model: {prov['model']}"
            else:
                raise HTTPException(404, "服务商不存在或已禁用")
    elif not use_client:
        # 使用默认服务商
        async with aiosqlite.connect(DB_PATH) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute("SELECT * FROM providers WHERE is_default=1 AND is_active=1")
            prov = await cur.fetchone()
            if prov:
                kwargs = {"api_key": prov["api_key"]}
                if prov["base_url"]:
                    kwargs["base_url"] = prov["base_url"]
                use_client = AsyncOpenAI(**kwargs)
                use_model = prov["model"]
                provider_info = f"服务商: {prov['name']}, Base URL: {prov['base_url']}, Model: {prov['model']}"

        if not use_client:
            raise HTTPException(500, "未配置任何 API 服务，请联系管理员")

    print(f"[DEBUG] 使用配置 -> {provider_info}")

    # Prompt 增强
    if enhance:
        enhanced = await enhance_prompt(prompt, use_client)
        final_prompt = (WHITE_BG_PREFIX if white_bg else "") + enhanced
    else:
        final_prompt = (WHITE_BG_PREFIX if white_bg else "") + prompt

    # 写入 pending 记录
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO generations (id, user_id, prompt, preset, white_bg, ratio, status) VALUES (?, ?, ?, ?, ?, ?, 'pending')",
            (gen_id, user_id, prompt, preset, 1 if white_bg else 0, ratio)
        )
        await db.commit()

    try:
        async with semaphore:
            # 根据模型调整参数
            gen_params = {
                "model": use_model,
                "prompt": final_prompt,
                "size": size,
                "n": 1,
            }
            # dall-e-3 支持 quality 参数，某些模型可能不支持
            if use_model in ["dall-e-3"]:
                gen_params["quality"] = "hd"
            elif use_model in ["gpt-image-1"]:
                gen_params["quality"] = "high"

            print(f"[DEBUG] 调用参数: model={use_model}, size={size}")
            resp = await use_client.images.generate(**gen_params)
            print(f"[DEBUG] 响应类型: {type(resp)}")
            print(f"[DEBUG] 响应内容: {str(resp)[:1000]}")

        # 处理不同 API 返回格式
        img_bytes = None

        # 情况1: 标准 OpenAI 响应对象
        if hasattr(resp, 'data') and resp.data:
            img_data = resp.data[0]
            print(f"[DEBUG] data[0] 类型: {type(img_data)}")
            # base64 格式
            if hasattr(img_data, 'b64_json') and img_data.b64_json:
                img_bytes = base64.b64decode(img_data.b64_json)
                print("[DEBUG] 使用 b64_json 格式")
            # URL 格式
            elif hasattr(img_data, 'url') and img_data.url:
                print(f"[DEBUG] 使用 URL 格式: {img_data.url[:100]}")
                import httpx
                async with httpx.AsyncClient(timeout=60) as http_client:
                    img_resp = await http_client.get(img_data.url)
                    img_bytes = img_resp.content

        # 情况2: 某些代理返回字典
        elif isinstance(resp, dict):
            print(f"[DEBUG] 响应是字典: {list(resp.keys())}")
            if 'data' in resp and resp['data']:
                img_data = resp['data'][0]
                if isinstance(img_data, dict):
                    if 'b64_json' in img_data:
                        img_bytes = base64.b64decode(img_data['b64_json'])
                    elif 'url' in img_data:
                        import httpx
                        async with httpx.AsyncClient(timeout=60) as http_client:
                            img_resp = await http_client.get(img_data['url'])
                            img_bytes = img_resp.content

        # 情况3: 响应是字符串（可能是 JSON 字符串）
        elif isinstance(resp, str):
            print(f"[DEBUG] 响应是字符串，尝试解析 JSON")
            try:
                resp_dict = json.loads(resp)
                if 'data' in resp_dict and resp_dict['data']:
                    img_data = resp_dict['data'][0]
                    if 'b64_json' in img_data:
                        img_bytes = base64.b64decode(img_data['b64_json'])
                    elif 'url' in img_data:
                        import httpx
                        async with httpx.AsyncClient(timeout=60) as http_client:
                            img_resp = await http_client.get(img_data['url'])
                            img_bytes = img_resp.content
            except json.JSONDecodeError:
                print(f"[DEBUG] 不是有效 JSON: {resp[:200]}")

        if not img_bytes:
            error_detail = f"响应类型: {type(resp).__name__}"
            if hasattr(resp, '__dict__'):
                error_detail += f", 属性: {list(resp.__dict__.keys())}"
            raise Exception(f"无法解析 API 响应。{error_detail}。请查看服务器日志获取详细信息。")

        # Save image directly (post-processing disabled for debugging)
        user_dir = STORAGE_DIR / user_id
        user_dir.mkdir(exist_ok=True)
        final_path = user_dir / f"{gen_id}.png"
        final_path.write_bytes(img_bytes)

        rel_path = f"{user_id}/{gen_id}.png"
        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute(
                "UPDATE generations SET status='done', file_path=? WHERE id=?",
                (rel_path, gen_id)
            )
            await db.commit()

        return {"id": gen_id, "url": f"/storage/{rel_path}", "status": "done"}

    except Exception as e:
        err = str(e)[:500]
        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute("UPDATE generations SET status='failed', error_msg=? WHERE id=?", (err, gen_id))
            await db.commit()
        raise HTTPException(500, f"Generation failed: {err}")

def post_process(raw_path: str, out_path: str, ratio: str):
    """Upscale to 2K, crop to target ratio, and sharpen"""
    from PIL import Image, ImageEnhance, ImageFilter
    import io
    from pathlib import Path

    raw_p = Path(raw_path)
    out_p = Path(out_path)

    # Read as binary to avoid Unicode path issues on Windows
    img_data = raw_p.read_bytes()
    img = Image.open(io.BytesIO(img_data))
    if img.mode != 'RGB':
        img = img.convert('RGB')

    # 9:5.4 card ratio: crop to exact proportions
    if ratio == "9:5.4":
        target_w, target_h = 1620, 972
        cur_w, cur_h = img.size
        cur_ratio = cur_w / cur_h
        target_ratio = target_w / target_h
        if cur_ratio > target_ratio:
            new_w = int(cur_h * target_ratio)
            left = (cur_w - new_w) // 2
            img = img.crop((left, 0, left + new_w, cur_h))
        else:
            new_h = int(cur_w / target_ratio)
            top = (cur_h - new_h) // 2
            img = img.crop((0, top, cur_w, top + new_h))

    # Upscale to 2K (longest side 2048)
    cur_w, cur_h = img.size
    max_side = max(cur_w, cur_h)
    if max_side < 2048:
        scale = 2048 / max_side
        new_size = (int(cur_w * scale), int(cur_h * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    # Print-quality sharpening and enhancement
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    img = ImageEnhance.Contrast(img).enhance(1.10)
    img = ImageEnhance.Sharpness(img).enhance(1.3)

    # Write as binary to avoid Unicode path issues on Windows
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    out_p.write_bytes(buf.getvalue())

@app.post("/api/generate")
async def generate(req: GenerateReq, request: Request):
    user = await get_current_user(request)
    # 检查日额度
    today_used = await get_today_usage(user["id"])
    if today_used >= user["daily_quota"]:
        raise HTTPException(403, f"今日额度已用完（{user['daily_quota']} 张/天）")
    # 检查月额度
    month_used = await get_month_usage(user["id"])
    if month_used >= user["monthly_quota"]:
        raise HTTPException(403, f"本月额度已用完（{user['monthly_quota']} 张/月）")
    if not req.prompt.strip():
        raise HTTPException(400, "Please enter a description")
    result = await generate_image_core(user["id"], req.prompt, req.ratio, req.white_bg, req.preset, req.provider_id, req.enhance)
    today_used += 1
    month_used += 1
    result["today_used"] = today_used
    result["today_remaining"] = user["daily_quota"] - today_used
    result["month_used"] = month_used
    result["month_remaining"] = user["monthly_quota"] - month_used
    return result

# === 图片编辑（基于已有图片修改） ===
@app.post("/api/edit-image")
async def edit_image(request: Request):
    """基于已有图片 + 新 prompt 进行修改"""
    user = await get_current_user(request)
    # 检查额度
    today_used = await get_today_usage(user["id"])
    if today_used >= user["daily_quota"]:
        raise HTTPException(403, f"今日额度已用完（{user['daily_quota']} 张/天）")

    form = await request.form()
    prompt = form.get("prompt", "").strip()
    image_file = form.get("image")
    provider_id = form.get("provider_id", "")

    if not prompt:
        raise HTTPException(400, "请输入修改描述")
    if not image_file:
        raise HTTPException(400, "请上传参考图片")

    # 读取上传的图片
    img_content = await image_file.read()

    # 获取服务商配置
    use_client = openai_client
    use_model = "gpt-image-1"
    if provider_id:
        async with aiosqlite.connect(DB_PATH) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute("SELECT * FROM providers WHERE id=? AND is_active=1", (provider_id,))
            prov = await cur.fetchone()
            if prov:
                kwargs = {"api_key": prov["api_key"]}
                if prov["base_url"]:
                    kwargs["base_url"] = prov["base_url"]
                use_client = AsyncOpenAI(**kwargs)
                use_model = prov["model"]
    else:
        async with aiosqlite.connect(DB_PATH) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute("SELECT * FROM providers WHERE is_default=1 AND is_active=1")
            prov = await cur.fetchone()
            if prov:
                kwargs = {"api_key": prov["api_key"]}
                if prov["base_url"]:
                    kwargs["base_url"] = prov["base_url"]
                use_client = AsyncOpenAI(**kwargs)
                use_model = prov["model"]

    if not use_client:
        raise HTTPException(500, "未配置任何 API 服务，请联系管理员")

    gen_id = uuid.uuid4().hex

    # 写入记录
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO generations (id, user_id, prompt, preset, white_bg, ratio, status) VALUES (?, ?, ?, ?, ?, ?, 'pending')",
            (gen_id, user["id"], f"[编辑] {prompt}", "edit", 0, "1:1")
        )
        await db.commit()

    try:
        async with semaphore:
            resp = await use_client.images.edit(
                model=use_model,
                image=img_content,
                prompt=prompt,
            )

        # 解析响应
        img_bytes = None
        if hasattr(resp, 'data') and resp.data:
            img_data = resp.data[0]
            if hasattr(img_data, 'b64_json') and img_data.b64_json:
                img_bytes = base64.b64decode(img_data.b64_json)
            elif hasattr(img_data, 'url') and img_data.url:
                import httpx
                async with httpx.AsyncClient(timeout=60) as http_client:
                    img_resp = await http_client.get(img_data.url)
                    img_bytes = img_resp.content

        if not img_bytes:
            raise Exception("无法解析编辑结果")

        # 保存
        user_dir = STORAGE_DIR / user["id"]
        user_dir.mkdir(exist_ok=True)
        final_path = user_dir / f"{gen_id}.png"
        final_path.write_bytes(img_bytes)

        rel_path = f"{user['id']}/{gen_id}.png"
        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute("UPDATE generations SET status='done', file_path=? WHERE id=?", (rel_path, gen_id))
            await db.commit()

        return {"id": gen_id, "url": f"/storage/{rel_path}", "status": "done"}

    except Exception as e:
        err = str(e)[:500]
        async with aiosqlite.connect(DB_PATH) as db:
            await db.execute("UPDATE generations SET status='failed', error_msg=? WHERE id=?", (err, gen_id))
            await db.commit()
        raise HTTPException(500, f"编辑失败：{err}")

# === 历史记录 ===
@app.get("/api/history")
async def get_history(request: Request, page: int = 1, limit: int = 20):
    user = await get_current_user(request)
    offset = (page - 1) * limit
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute(
            "SELECT * FROM generations WHERE user_id = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
            (user["id"], limit, offset)
        )
        rows = [dict(r) for r in await cur.fetchall()]
        cur2 = await db.execute("SELECT COUNT(*) FROM generations WHERE user_id = ?", (user["id"],))
        total = (await cur2.fetchone())[0]
    return {"items": rows, "total": total, "page": page}

# === 模板管理 ===
@app.get("/api/templates")
async def get_templates(request: Request):
    await get_current_user(request)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM templates ORDER BY category, name")
        rows = [dict(r) for r in await cur.fetchall()]
    return {"templates": rows}

# === 管理后台 API ===
async def require_admin(request: Request) -> dict:
    user = await get_current_user(request)
    if user["role"] != "admin":
        raise HTTPException(403, "Admin access required")
    return user

@app.get("/api/admin/users")
async def admin_list_users(request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM users ORDER BY created_at DESC")
        users = [dict(r) for r in await cur.fetchall()]
    # 附加今日用量
    today = date.today().isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        for u in users:
            cur = await db.execute(
                "SELECT COUNT(*) FROM generations WHERE user_id=? AND status='done' AND created_at LIKE ?",
                (u["id"], f"{today}%")
            )
            u["today_used"] = (await cur.fetchone())[0]
    return {"users": users}

@app.post("/api/admin/users")
async def admin_create_user(req: CreateUserReq, request: Request):
    await require_admin(request)
    user_id = uuid.uuid4().hex[:12]
    async with aiosqlite.connect(DB_PATH) as db:
        try:
            await db.execute(
                "INSERT INTO users (id, username, password_hash, display_name, role, daily_quota, monthly_quota) VALUES (?, ?, ?, ?, 'user', ?, ?)",
                (user_id, req.username, hash_password(req.password), req.display_name, req.daily_quota, req.monthly_quota)
            )
            await db.commit()
        except Exception:
            raise HTTPException(400, f"Username {req.username} already exists")
    return {"id": user_id, "username": req.username}

@app.post("/api/admin/users/batch")
async def admin_batch_create(request: Request):
    """批量创建用户，body: {"users": [{"username":"...", "password":"...", "display_name":"..."}]}"""
    await require_admin(request)
    body = await request.json()
    created = []
    failed = []
    async with aiosqlite.connect(DB_PATH) as db:
        for u in body.get("users", []):
            uid = uuid.uuid4().hex[:12]
            username = u.get("username", "").strip()
            if not username:
                failed.append({"username": "(空)", "reason": "用户名不能为空"})
                continue
            try:
                await db.execute(
                    "INSERT INTO users (id, username, password_hash, display_name, role, daily_quota, monthly_quota) VALUES (?, ?, ?, ?, 'user', ?, ?)",
                    (uid, username, hash_password(u.get("password", "123456")),
                     u.get("display_name", username), DEFAULT_DAILY_QUOTA, 1000)
                )
                created.append(username)
            except Exception as e:
                failed.append({"username": username, "reason": "用户名已存在"})
        await db.commit()
    return {"created": created, "failed": failed, "success_count": len(created), "fail_count": len(failed)}

@app.put("/api/admin/users/{user_id}/quota")
async def admin_update_quota(user_id: str, req: UpdateQuotaReq, request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("UPDATE users SET daily_quota=?, monthly_quota=? WHERE id=?",
                         (req.daily_quota, req.monthly_quota, user_id))
        await db.commit()
    return {"ok": True}

@app.put("/api/admin/users/{user_id}/toggle")
async def admin_toggle_user(user_id: str, request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute("SELECT is_active FROM users WHERE id=?", (user_id,))
        row = await cur.fetchone()
        if not row:
            raise HTTPException(404, "User not found")
        new_status = 0 if row[0] else 1
        await db.execute("UPDATE users SET is_active=? WHERE id=?", (new_status, user_id))
        await db.commit()
    return {"is_active": new_status}

@app.put("/api/admin/users/{user_id}/reset-password")
async def admin_reset_password(user_id: str, req: ResetPasswordReq, request: Request):
    """管理员重置用户密码"""
    await require_admin(request)
    if len(req.new_password) < 6:
        raise HTTPException(400, "密码至少6位")
    new_hash = hash_password(req.new_password)
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute("SELECT id FROM users WHERE id=?", (user_id,))
        if not await cur.fetchone():
            raise HTTPException(404, "用户不存在")
        await db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, user_id))
        await db.commit()
    return {"ok": True, "message": "密码已重置"}

@app.delete("/api/admin/users/{user_id}")
async def admin_delete_user(user_id: str, request: Request):
    """管理员删除用户（保留生成记录用于统计）"""
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        # 检查用户是否存在
        cur = await db.execute("SELECT role FROM users WHERE id=?", (user_id,))
        row = await cur.fetchone()
        if not row:
            raise HTTPException(404, "用户不存在")
        if row[0] == "admin":
            raise HTTPException(400, "不能删除管理员账号")
        # 删除用户（生成记录保留）
        await db.execute("DELETE FROM users WHERE id=?", (user_id,))
        await db.commit()
    return {"ok": True, "message": "用户已删除"}

# === API 配置管理 ===
@app.get("/api/admin/settings")
async def admin_get_settings(request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT key, value FROM settings")
        rows = {r["key"]: r["value"] for r in await cur.fetchall()}
    return {
        "openai_api_key": rows.get("openai_api_key", OPENAI_API_KEY)[:8] + "***" if rows.get("openai_api_key", OPENAI_API_KEY) else "",
        "openai_base_url": rows.get("openai_base_url", OPENAI_BASE_URL or ""),
        "max_concurrent": rows.get("max_concurrent", str(MAX_CONCURRENT)),
        "default_daily_quota": rows.get("default_daily_quota", str(DEFAULT_DAILY_QUOTA)),
    }

@app.post("/api/admin/settings")
async def admin_save_settings(request: Request):
    await require_admin(request)
    body = await request.json()
    global openai_client, semaphore
    async with aiosqlite.connect(DB_PATH) as db:
        for key, value in body.items():
            if key in ("openai_api_key", "openai_base_url", "max_concurrent", "default_daily_quota"):
                await db.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, value))
        await db.commit()
    # 热更新 OpenAI 客户端
    if "openai_api_key" in body and body["openai_api_key"]:
        kwargs = {"api_key": body["openai_api_key"]}
        base_url = body.get("openai_base_url", "")
        if base_url:
            kwargs["base_url"] = base_url
        openai_client = AsyncOpenAI(**kwargs)
    if "max_concurrent" in body:
        semaphore = asyncio.Semaphore(int(body["max_concurrent"]))
    return {"ok": True, "message": "Settings saved successfully"}

# === 服务商管理 ===
@app.get("/api/admin/providers")
async def admin_list_providers(request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT * FROM providers ORDER BY sort_order, created_at")
        providers = [dict(r) for r in await cur.fetchall()]
    for p in providers:
        p["api_key_display"] = p["api_key"][:8] + "***" if p["api_key"] else ""
        del p["api_key"]
    return {"providers": providers}

@app.post("/api/admin/providers")
async def admin_add_provider(request: Request):
    await require_admin(request)
    body = await request.json()
    pid = uuid.uuid4().hex[:12]
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO providers (id, name, api_key, base_url, model, is_default, sort_order) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (pid, body["name"], body["api_key"], body.get("base_url", ""),
             body.get("model", "gpt-image-1"), body.get("is_default", 0), body.get("sort_order", 0))
        )
        if body.get("is_default"):
            await db.execute("UPDATE providers SET is_default=0 WHERE id != ?", (pid,))
        await db.commit()
    return {"id": pid}

@app.put("/api/admin/providers/{pid}")
async def admin_update_provider(pid: str, request: Request):
    await require_admin(request)
    body = await request.json()
    allowed_fields = {
        "name": "name",
        "api_key": "api_key",
        "base_url": "base_url",
        "model": "model",
        "is_active": "is_active",
        "is_default": "is_default",
        "sort_order": "sort_order"
    }
    async with aiosqlite.connect(DB_PATH) as db:
        for key, value in body.items():
            if key in allowed_fields:
                safe_field = allowed_fields[key]
                await db.execute(
                    f"UPDATE providers SET {safe_field} = ? WHERE id = ?",
                    (value, pid)
                )
        if body.get("is_default"):
            await db.execute("UPDATE providers SET is_default=0 WHERE id != ?", (pid,))
        await db.commit()
    return {"ok": True}

@app.delete("/api/admin/providers/{pid}")
async def admin_delete_provider(pid: str, request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM providers WHERE id=?", (pid,))
        await db.commit()
    return {"ok": True}

@app.get("/api/providers")
async def list_active_providers(request: Request):
    """员工端获取可用模型列表"""
    await get_current_user(request)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("SELECT id, name, model, is_default FROM providers WHERE is_active=1 ORDER BY sort_order")
        providers = [dict(r) for r in await cur.fetchall()]
    return {"providers": providers}

@app.get("/api/admin/stats")
async def admin_stats(request: Request, days: int = 7):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        # 每日消耗
        cur = await db.execute("""
            SELECT DATE(created_at) as day, COUNT(*) as count
            FROM generations WHERE status='done'
            AND created_at >= date('now', 'localtime', ?)
            GROUP BY DATE(created_at) ORDER BY day
        """, (f"-{days} days",))
        daily = [dict(r) for r in await cur.fetchall()]
        # 每用户消耗
        cur = await db.execute("""
            SELECT u.display_name, u.username, COUNT(g.id) as count
            FROM generations g JOIN users u ON g.user_id = u.id
            WHERE g.status='done' AND g.created_at >= date('now','localtime', ?)
            GROUP BY g.user_id ORDER BY count DESC
        """, (f"-{days} days",))
        by_user = [dict(r) for r in await cur.fetchall()]
        # 总计
        cur = await db.execute("SELECT COUNT(*) FROM generations WHERE status='done'")
        total = (await cur.fetchone())[0]
    return {"daily": daily, "by_user": by_user, "total_all_time": total}

# === 企业素材库（管理员可看全部） ===
@app.get("/api/admin/gallery")
async def admin_gallery(request: Request, page: int = 1, limit: int = 40):
    await require_admin(request)
    offset = (page - 1) * limit
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        cur = await db.execute("""
            SELECT g.*, u.display_name, u.username
            FROM generations g JOIN users u ON g.user_id = u.id
            WHERE g.status='done' ORDER BY g.created_at DESC LIMIT ? OFFSET ?
        """, (limit, offset))
        rows = [dict(r) for r in await cur.fetchall()]
        cur2 = await db.execute("SELECT COUNT(*) FROM generations WHERE status='done'")
        total = (await cur2.fetchone())[0]
    return {"items": rows, "total": total, "page": page}

# === 模板管理（管理员） ===
@app.post("/api/admin/templates")
async def admin_create_template(request: Request):
    await require_admin(request)
    body = await request.json()
    tid = uuid.uuid4().hex[:12]
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO templates (id, name, category, prompt_template) VALUES (?, ?, ?, ?)",
            (tid, body["name"], body.get("category", ""), body["prompt_template"])
        )
        await db.commit()
    return {"id": tid}

@app.delete("/api/admin/templates/{tid}")
async def admin_delete_template(tid: str, request: Request):
    await require_admin(request)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM templates WHERE id=?", (tid,))
        await db.commit()
    return {"ok": True}

# === 静态页面 ===
@app.get("/")
async def index_page():
    return FileResponse(BASE_DIR / "index.html")

@app.get("/admin")
async def admin_page():
    return FileResponse(BASE_DIR / "admin.html")

@app.get("/api/test-connection")
async def test_api_connection():
    """测试 API 连接是否正常"""
    if not openai_client:
        return {
            "status": "error",
            "message": "未配置 OpenAI API Key，请在管理后台设置"
        }
    try:
        models = await openai_client.models.list()
        model_list = [m.id for m in models.data[:10]] if hasattr(models, 'data') else []
        return {
            "status": "ok",
            "message": "API 连接成功",
            "base_url": str(openai_client.base_url) if hasattr(openai_client, 'base_url') else "default",
            "models": model_list
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "base_url": str(openai_client.base_url) if hasattr(openai_client, 'base_url') else "default"
        }

# === 启动 ===
if __name__ == "__main__":
    import uvicorn
    import socket
    # 获取局域网 IP
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
    except Exception:
        local_ip = "127.0.0.1"
    finally:
        s.close()

    port = int(os.getenv("PORT", "8000"))

    # 如果默认端口被占用，自动尝试下一个端口
    def find_free_port(start_port):
        for p in range(start_port, start_port + 100):
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.bind(('0.0.0.0', p))
                sock.close()
                return p
            except OSError:
                continue
        return start_port

    port = find_free_port(port)

    print("=" * 60)
    print("  AI Image Generation Platform Started!")
    print(f"  Employee: http://{local_ip}:{port}")
    print(f"  Admin:    http://{local_ip}:{port}/admin")
    print(f"  Default:  admin / admin123")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=port)
