def main() -> None:
    """Run the FastAPI backend with uvicorn."""
    import os

    import uvicorn

    uvicorn.run(
        "askmydocs.endpoints:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=bool(os.getenv("RELOAD")),
    )
