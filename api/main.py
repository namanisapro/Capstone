from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routes.ask import router as ask_router
from api.routes.utility import router as utility_router

app = FastAPI(
    title="ShopSense AI API",
    description="Multi-agent Amazon review intelligence system.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ask_router)
app.include_router(utility_router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    import traceback
    msg = str(exc)
    print(f"[ERROR] {type(exc).__name__}: {msg}")
    traceback.print_exc()
    if "429" in msg or "too many requests" in msg.lower():
        return JSONResponse(
            status_code=503,
            content={"error": "The AI service is temporarily rate-limited. Please try again in a moment."},
        )
    return JSONResponse(
        status_code=500,
        content={"error": msg},
    )
