"""Prepare missing demo artifacts, then serve on loopback."""

import uvicorn

from semantic import download

if __name__ == "__main__":
    download()
    uvicorn.run("api:app", host="127.0.0.1", port=18101)
