from fastapi import FastAPI

app = FastAPI(title="SentinelScore", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model_version": "not-loaded"}
