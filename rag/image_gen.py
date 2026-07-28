"""Text-to-image generation and photo editing via the Hugging Face Inference
API. Uses open-weight models (default: FLUX.1-schnell for generation,
InstructPix2Pix for prompt-based editing).

Both functions go through huggingface_hub's InferenceClient with
provider="auto" rather than a hand-rolled HTTP request to a specific URL.
Hugging Face's router now splits models across multiple backend providers
(fal-ai, together, hf-inference, etc.) and which provider serves a given
model changes over time -- "auto" lets the client pick whichever provider
currently serves the requested model instead of us hardcoding one that can
go stale (as the legacy hf-inference-only path did).

Requires a free Hugging Face account + token with the "Make calls to
Inference Providers" permission (https://huggingface.co/settings/tokens).
"""
import time
from io import BytesIO
from urllib.parse import quote

import httpx
from huggingface_hub import InferenceClient
from PIL import Image


def _is_loading_error(message: str) -> bool:
    lowered = message.lower()
    return "loading" in lowered or "503" in message


def _is_auth_error(message: str) -> bool:
    lowered = message.lower()
    return "401" in message or "authoriz" in lowered or "permission" in lowered


def generate_image(hf_token: str, model: str, prompt: str, max_retries: int = 3) -> bytes:
    """Generate an image from a text prompt. Returns raw PNG bytes.

    Free-tier models can "cold start" -- if a model hasn't been called
    recently, the first request may fail while it loads onto a worker. We
    retry with a short wait instead of failing immediately.
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    client = InferenceClient(token=hf_token, provider="auto")

    last_error = "Image generation failed."
    for attempt in range(max_retries):
        try:
            result_image = client.text_to_image(prompt, model=model)
            buf = BytesIO()
            result_image.save(buf, format="PNG")
            return buf.getvalue()
        except Exception as e:
            message = str(e)
            if _is_loading_error(message):
                time.sleep(15)
                last_error = "The model is still loading. Please try again in a moment."
                continue
            if _is_auth_error(message):
                raise RuntimeError(
                    "Your Hugging Face token doesn't have permission to call "
                    "Inference Providers. Create a token with that permission at "
                    "https://huggingface.co/settings/tokens."
                )
            last_error = message
            break

    raise RuntimeError(last_error)


def edit_image(
    hf_token: str, model: str, image_bytes: bytes, prompt: str, max_retries: int = 3
) -> bytes:
    """Edit an uploaded image according to a text instruction (e.g. "turn this
    into a watercolor painting") using an instruction-editing model like
    InstructPix2Pix. Returns raw PNG bytes of the edited image.
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    try:
        input_image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        raise ValueError(f"Could not read the uploaded image: {e}")

    client = InferenceClient(token=hf_token, provider="auto")

    last_error = "Image editing failed."
    for attempt in range(max_retries):
        try:
            result_image = client.image_to_image(input_image, prompt=prompt, model=model)
            buf = BytesIO()
            result_image.save(buf, format="PNG")
            return buf.getvalue()
        except Exception as e:
            message = str(e)
            if _is_loading_error(message):
                time.sleep(15)
                last_error = "The model is still loading. Please try again in a moment."
                continue
            if _is_auth_error(message):
                raise RuntimeError(
                    "Your Hugging Face token doesn't have permission to call "
                    "Inference Providers. Create a token with that permission at "
                    "https://huggingface.co/settings/tokens."
                )
            last_error = message
            break

    raise RuntimeError(last_error)


def generate_video(
    hf_token: str, model: str, image_bytes: bytes, prompt: str, max_retries: int = 2
) -> bytes:
    """Generate a short video from an uploaded image plus a motion/action
    prompt (e.g. "the cat starts running") using an image-to-video model.
    Returns raw MP4 bytes.

    Video generation is much heavier than image generation -- it commonly
    takes a minute or more and uses a longer client timeout accordingly.
    Retries are capped lower than image generation since each attempt is
    expensive both in time and in the free-tier credits it consumes.
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    try:
        Image.open(BytesIO(image_bytes)).verify()
    except Exception as e:
        raise ValueError(f"Could not read the uploaded image: {e}")

    # Long timeout: video generation can easily take past typical HTTP
    # client defaults (which are often 30-60s).
    client = InferenceClient(token=hf_token, provider="auto", timeout=300)

    last_error = "Video generation failed."
    for attempt in range(max_retries):
        try:
            return client.image_to_video(image_bytes, model=model, prompt=prompt)
        except Exception as e:
            message = str(e)
            if _is_loading_error(message):
                time.sleep(15)
                last_error = "The model is still loading. Please try again in a moment."
                continue
            if _is_auth_error(message):
                raise RuntimeError(
                    "Your Hugging Face token doesn't have permission to call "
                    "Inference Providers. Create a token with that permission at "
                    "https://huggingface.co/settings/tokens."
                )
            last_error = message
            break

    raise RuntimeError(last_error)


def generate_image_pollinations(prompt: str, max_retries: int = 3) -> bytes:
    """Generate an image from a text prompt via Pollinations.ai -- a free,
    open-source image API that needs no account or API key. Anonymous use is
    rate-limited (roughly one request per 15 seconds), so we retry with a
    short wait if we get rate-limited rather than failing immediately.
    Returns raw image bytes (JPEG).
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    url = f"https://image.pollinations.ai/prompt/{quote(prompt)}"
    params = {"model": "flux", "width": "1024", "height": "1024"}

    last_error = "Image generation failed."
    for attempt in range(max_retries):
        try:
            with httpx.Client(timeout=90, follow_redirects=True) as client:
                response = client.get(url, params=params)
        except httpx.RequestError as e:
            last_error = f"Could not reach the image service: {e}"
            time.sleep(5)
            continue

        if response.status_code == 200 and response.headers.get("content-type", "").startswith("image/"):
            return response.content

        if response.status_code == 429:
            last_error = "Rate limited by the free image service. Please try again shortly."
            time.sleep(15)
            continue

        last_error = f"HTTP {response.status_code} from the image service."
        break

    raise RuntimeError(last_error)
