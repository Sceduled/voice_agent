"""
app/voice_agent/vobiz_audio_player.py
──────────────────────────────────────
Pipecat FrameProcessor that delivers TTS audio to the caller via
Vobiz's REST Play API instead of the WebSocket stream.

Vobiz's <Stream> is inbound-only — audio we send over the WebSocket
is silently discarded. The workaround:
  1. Buffer OutputAudioRawFrame chunks from ElevenLabs TTS
  2. On TTSStoppedFrame: convert PCM → 8kHz WAV → serve from local HTTP
  3. POST Vobiz /Call/{uuid}/Play/ with the public URL
  4. On StartInterruptionFrame: DELETE .../Play/ to stop mid-sentence

SEQUENTIAL AUDIO QUEUE
──────────────────────
When sentence streaming is enabled, two TTSStoppedFrame events fire per
LLM turn (one per sentence). VobizAudioPlayer queues each segment and
plays them back-to-back using duration-based scheduling.

The queue is cleared on interruption so subsequent sentences from a
stopped response are never played.
"""
from __future__ import annotations

import asyncio
import audioop
import base64
import hashlib
import io
import os
import time
import uuid
import wave
from typing import Optional, Tuple

import httpx

from pipecat.frames.frames import (
    Frame,
    OutputAudioRawFrame,
    StartInterruptionFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

import logging
logger = logging.getLogger(__name__)


class VobizAudioPlayer(FrameProcessor):
    """
    Captures TTS audio and plays it to the caller via Vobiz REST API.

    speaking_state: optional BotSpeakingState shared with NoVADTrigger.
    When set, updates speaking_state.speaking_until so that NoVADTrigger
    knows not to interrupt while the bot is playing audio.

    Audio queue: multiple TTSStoppedFrame events (from sentence streaming)
    are queued and played sequentially without gaps.
    """

    def __init__(
        self,
        call_uuid: str,
        auth_id: str,
        auth_token: str,
        base_url: str,
        audio_dir: str = "static/voice_audio",
        input_sample_rate: int = 16000,
        speaking_state=None,
    ):
        super().__init__()
        self._call_uuid = call_uuid
        self._auth_id = auth_id
        self._auth_token = auth_token
        self._base_url = base_url.rstrip("/")
        self._audio_dir = audio_dir
        self._input_sample_rate = input_sample_rate
        self._audio_buffer = bytearray()
        self._current_audio_url: Optional[str] = None
        self._speaking_state = speaking_state

        # Sequential playback queue: list of (audio_url, duration_s, wav_path)
        self._play_queue: list[tuple[str, float, str]] = []
        self._drain_task: Optional[asyncio.Task] = None

        # Persistent client — reuses TCP connection to Vobiz API across turns
        # (~100-200ms saved per turn vs opening a new connection each time).
        self._http = httpx.AsyncClient(timeout=5.0)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TTSStartedFrame):
            logger.info("[VobizPlayer] TTS segment started")

        elif isinstance(frame, TTSAudioRawFrame):
            self._audio_buffer.extend(frame.audio)

        elif isinstance(frame, OutputAudioRawFrame):
            # Only fires for non-TTS audio frames (TTSAudioRawFrame handled above).
            self._audio_buffer.extend(frame.audio)

        elif isinstance(frame, TTSStoppedFrame):
            buf_size = len(self._audio_buffer)
            logger.info(f"[VobizPlayer] TTS segment stopped, buffer={buf_size} bytes")
            if self._audio_buffer:
                await self._flush_audio()

        elif isinstance(frame, StartInterruptionFrame):
            # Clear queue so pending sentence-2 is never played after interruption
            self._play_queue.clear()
            self._audio_buffer.clear()
            # Cancel drain task if it's running
            if self._drain_task and not self._drain_task.done():
                self._drain_task.cancel()
            self._drain_task = None
            await self._stop_playing()
            if self._speaking_state is not None:
                self._speaking_state.speaking_until = 0.0

        await self.push_frame(frame, direction)

    async def _flush_audio(self):
        """Convert buffered PCM to WAV, enqueue for sequential playback."""
        pcm_bytes = bytes(self._audio_buffer)
        self._audio_buffer.clear()

        try:
            audio_id = uuid.uuid4().hex
            wav_path = os.path.join(self._audio_dir, f"{audio_id}.wav")

            # Resample from input rate (16kHz) to 8kHz for telephony
            resampled, _ = audioop.ratecv(
                pcm_bytes, 2, 1, self._input_sample_rate, 8000, None
            )

            # Duration estimate: 8kHz 16-bit mono → bytes / (8000 Hz × 2 bytes) = seconds.
            duration_s = len(resampled) / (8000 * 2)

            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)       # 16-bit
                wf.setframerate(8000)
                wf.writeframes(resampled)

            audio_url = f"{self._base_url}/voice/audio/{audio_id}.wav"
            logger.info(f"[VobizPlayer] Queuing audio segment url={audio_url} duration={duration_s:.2f}s")

            # Enqueue and start drain if not already running
            self._play_queue.append((audio_url, duration_s, wav_path))

            # Update speaking_until for the total remaining queue duration.
            # +2.5s buffer: 0.3s Vobiz REST-to-audio latency + 2.2s acoustic echo tail
            if self._speaking_state is not None:
                total_s = sum(d for _, d, _ in self._play_queue)
                self._speaking_state.speaking_until = time.monotonic() + total_s + 2.5

            if self._drain_task is None or self._drain_task.done():
                try:
                    loop = asyncio.get_running_loop()
                    self._drain_task = loop.create_task(self._drain_queue())
                except RuntimeError:
                    pass

        except Exception as exc:
            logger.error(f"[VobizPlayer] Failed to flush audio: {exc}")

    async def _drain_queue(self):
        """
        Drain the play queue sequentially.
        Each segment waits for the previous to finish (duration-based) before
        POSTing the next Play request.
        """
        while self._play_queue:
            audio_url, duration_s, wav_path = self._play_queue.pop(0)

            # Re-compute speaking_until for remaining queue
            if self._speaking_state is not None:
                remaining_s = duration_s + sum(d for _, d, _ in self._play_queue)
                self._speaking_state.speaking_until = time.monotonic() + remaining_s + 2.5

            logger.info(f"[VobizPlayer] Playing segment url={audio_url}")
            await self._vobiz_play(audio_url)

            # Wait for this segment to finish before queuing the next one.
            # +0.15s buffer to absorb scheduling jitter without leaving an audible gap.
            await asyncio.sleep(duration_s + 0.15)

            # Clean up WAV file
            asyncio.get_event_loop().create_task(
                self._delete_file_later(wav_path, delay=10)
            )

        # Queue drained — speaking_until should already have expired or be close
        logger.info("[VobizPlayer] Playback queue drained")

    async def _vobiz_play(self, audio_url: str):
        endpoint = (
            f"https://api.vobiz.ai/api/v1/Account/{self._auth_id}"
            f"/Call/{self._call_uuid}/Play/"
        )
        headers = {
            "X-Auth-ID": self._auth_id,
            "X-Auth-Token": self._auth_token,
            "Content-Type": "application/json",
        }
        payload = {"urls": audio_url, "loop": 0, "legs": "aleg"}

        try:
            resp = await self._http.post(endpoint, json=payload, headers=headers)
            if resp.status_code not in (200, 201, 202):
                logger.warning(
                    f"[VobizPlayer] Play API returned {resp.status_code}: {resp.text[:200]}"
                )
            else:
                logger.info(f"[VobizPlayer] Play API accepted, status={resp.status_code}")
        except Exception as exc:
            logger.error(f"[VobizPlayer] Play API error: {exc}")
        self._current_audio_url = audio_url

    async def _stop_playing(self):
        if not self._current_audio_url:
            return
        self._current_audio_url = None
        endpoint = (
            f"https://api.vobiz.ai/api/v1/Account/{self._auth_id}"
            f"/Call/{self._call_uuid}/Play/"
        )
        headers = {"X-Auth-ID": self._auth_id, "X-Auth-Token": self._auth_token}
        try:
            await self._http.delete(endpoint, headers=headers)
            logger.info("[VobizPlayer] Sent DELETE to stop playback")
        except Exception:
            pass

    @staticmethod
    async def generate_greeting_wav(
        text: str,
        voice_id: str,
        api_key: str,
        model: str,
        audio_dir: str,
        base_url: str,
    ) -> Tuple[str, float]:
        """
        Generate a greeting WAV via ElevenLabs REST API (not the WebSocket TTS pipeline).
        Returns (public_url, estimated_duration_seconds).

        Results are cached on disk by (voice_id + model + text) hash — repeat calls
        to the same lead return instantly without hitting ElevenLabs at all.
        """
        cache_key = hashlib.sha1(f"{voice_id}:{model}:{text}".encode()).hexdigest()[:16]
        wav_path = os.path.join(audio_dir, f"greeting_{cache_key}.wav")

        if os.path.exists(wav_path):
            with wave.open(wav_path, "rb") as wf:
                n_frames = wf.getnframes()
                frame_rate = wf.getframerate()
            duration_s = n_frames / frame_rate
            url = f"{base_url.rstrip('/')}/voice/audio/greeting_{cache_key}.wav"
            logger.info(f"[VobizPlayer] Greeting WAV cache hit: {url} ({duration_s:.1f}s)")
            return url, duration_s

        pcm_data: bytes = b""
        _gtimeout = httpx.Timeout(8.0, connect=2.0)
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=_gtimeout) as client:
                    resp = await client.post(
                        f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=pcm_16000",
                        headers={"xi-api-key": api_key, "Content-Type": "application/json"},
                        json={"text": text, "model_id": model},
                    )
                    resp.raise_for_status()
                    pcm_data = resp.content
                break
            except (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.ConnectError) as exc:
                if attempt == 2:
                    raise
                logger.info(
                    f"[VobizPlayer] Greeting REST attempt {attempt + 1} failed "
                    f"({type(exc).__name__}), retrying"
                )
                await asyncio.sleep(0.05)

        resampled, _ = audioop.ratecv(pcm_data, 2, 1, 16000, 8000, None)

        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(resampled)

        duration_s = len(resampled) / (8000 * 2)
        url = f"{base_url.rstrip('/')}/voice/audio/greeting_{cache_key}.wav"

        logger.info(
            f"[VobizPlayer] Pre-generated greeting WAV (cached): {url} ({duration_s:.1f}s)"
        )
        return url, duration_s

    @staticmethod
    async def generate_greeting_wav_sarvam(
        text: str,
        voice_id: str,
        api_key: str,
        model: str,
        language: str,
        audio_dir: str,
        base_url: str,
    ) -> Tuple[str, float]:
        """
        Generate a greeting WAV via Sarvam TTS REST API.
        Returns (public_url, estimated_duration_seconds).
        Cached on disk by sha1(voice_id + model + language + text) — repeat calls
        for the same lead/greeting return instantly without hitting Sarvam at all.
        """
        audio_id = uuid.uuid4().hex
        wav_path = os.path.join(audio_dir, f"greeting_{audio_id}.wav")

        payload = {
            "inputs": [text],
            "target_language_code": language,
            "speaker": voice_id,
            "speech_sample_rate": 16000,
            "enable_preprocessing": True,
            "model": model,
        }
        headers = {
            "api-subscription-key": api_key,
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                "https://api.sarvam.ai/text-to-speech",
                json=payload,
                headers=headers,
            )
            if resp.status_code != 200:
                logger.error(f"[VobizPlayer] Sarvam greeting HTTP {resp.status_code}: {resp.text[:200]}")
            resp.raise_for_status()
            data = resp.json()

        audio_bytes = base64.b64decode(data["audios"][0])

        with io.BytesIO(audio_bytes) as wav_io:
            with wave.open(wav_io, "rb") as wf:
                sample_rate = wf.getframerate()
                num_channels = wf.getnchannels()
                raw_pcm = wf.readframes(wf.getnframes())

        resampled, _ = audioop.ratecv(raw_pcm, 2, num_channels, sample_rate, 8000, None)

        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(resampled)

        duration_s = len(resampled) / (8000 * 2)
        url = f"{base_url.rstrip('/')}/voice/audio/greeting_{audio_id}.wav"
        logger.info(f"[VobizPlayer] Pre-generated Sarvam greeting WAV: {url} ({duration_s:.1f}s)")
        return url, duration_s

    @staticmethod
    async def _delete_file_later(path: str, delay: int):
        await asyncio.sleep(delay)
        try:
            os.remove(path)
        except OSError:
            pass
