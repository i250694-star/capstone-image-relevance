"""Vision providers: Gemini Flash (cloud), Ollama (local), and Fixture (replay).

All return a raw dict + Usage; schema validation happens in the ingestion
service so the 'never trust invalid output' rule lives in one place.
"""
from __future__ import annotations

import base64
import json
import os

import httpx

from app.core.config import Settings
from app.providers import pricing
from app.providers.base import Usage, VisionResult
from app.schemas.vision import VISION_JSON_SCHEMA

_PROMPT = (
    "You are an image cataloguer. Look at the image and return JSON describing "
    "it: subject (the main thing), category (one of animal, landscape, food, "
    "architecture, plant, vehicle, person, object), attributes (short visual "
    "descriptors), caption (one sentence), and confidence (0-1, your honest "
    "certainty). Be conservative with confidence when the image is ambiguous."
)


class FixtureVisionProvider:
    """Replays committed data/vision_fixtures.json keyed by filename.

    Lets the full pipeline — validation, retries, flagging, cost logging —
    run offline and reproducibly with no API key. Also used by the test suite
    to inject a deliberately-invalid response.
    """

    name = "fixture"

    def __init__(self, fixtures_path: str = "data/vision_fixtures.json"):
        self._path = fixtures_path
        self._data: dict[str, dict] = {}
        if os.path.exists(fixtures_path):
            with open(fixtures_path, encoding="utf-8") as f:
                self._data = json.load(f)

    def classify(self, image_path: str, filename: str) -> VisionResult:
        raw = self._data.get(filename)
        if raw is None:
            raise KeyError(f"no vision fixture for '{filename}'")
        return VisionResult(
            raw=dict(raw),
            usage=Usage("fixture", "replay", "vision", input_units=1, cost_usd=pricing.ZERO),
        )


class GeminiVisionProvider:
    """Google AI Studio (free tier). Uses structured output so the model
    returns schema-conforming JSON instead of prose."""

    name = "gemini"

    def __init__(self, settings: Settings):
        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is required for VISION_PROVIDER=gemini")
        from google import genai  # imported lazily so offline runs don't need it

        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.gemini_vision_model

    def classify(self, image_path: str, filename: str) -> VisionResult:
        from google.genai import types

        with open(image_path, "rb") as f:
            image_bytes = f.read()
        mime = "image/png" if filename.lower().endswith(".png") else "image/jpeg"

        resp = self._client.models.generate_content(
            model=self._model,
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime),
                _PROMPT,
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=VISION_JSON_SCHEMA,
            ),
        )
        raw = json.loads(resp.text)

        um = getattr(resp, "usage_metadata", None)
        in_tok = getattr(um, "prompt_token_count", None) or pricing.GEMINI_IMAGE_TOKENS
        out_tok = getattr(um, "candidates_token_count", None) or 60
        usage = Usage(
            "gemini", self._model, "vision",
            input_units=in_tok, output_units=out_tok,
            cost_usd=pricing.gemini_vision_cost(in_tok, out_tok),
        )
        return VisionResult(raw=raw, usage=usage)


class OllamaVisionProvider:
    """Fully local, offline, no API key (e.g. llava / moondream)."""

    name = "ollama"

    def __init__(self, settings: Settings):
        self._host = settings.ollama_host.rstrip("/")
        self._model = settings.ollama_vision_model

    def classify(self, image_path: str, filename: str) -> VisionResult:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()

        resp = httpx.post(
            f"{self._host}/api/generate",
            json={
                "model": self._model,
                "prompt": _PROMPT + "\nRespond with only the JSON object.",
                "images": [b64],
                "format": "json",
                "stream": False,
            },
            timeout=120,
        )
        resp.raise_for_status()
        raw = json.loads(resp.json()["response"])
        return VisionResult(
            raw=raw,
            usage=Usage("ollama", self._model, "vision", input_units=1, cost_usd=pricing.ZERO),
        )


def build_vision_provider(settings: Settings):
    provider = settings.vision_provider.lower()
    if provider == "gemini":
        return GeminiVisionProvider(settings)
    if provider == "ollama":
        return OllamaVisionProvider(settings)
    if provider == "fixture":
        return FixtureVisionProvider()
    raise ValueError(f"unknown VISION_PROVIDER '{settings.vision_provider}'")
