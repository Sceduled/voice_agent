"""
app/voice_agent/provider_factory.py
────────────────────────────────────
Bolna-style provider factory for Pipecat services.

Reads the `voice` block from client_config.json and instantiates
the correct Pipecat STT, LLM, and TTS service — no code changes needed
to switch providers. Just edit client_config.json:

    "tts": {
        "provider": "elevenlabs",
        "model": "eleven_turbo_v2_5",
        "voice_id": "YOUR_VOICE_ID"
    }

Supported providers:
  STT: deepgram, google, azure
  TTS: elevenlabs, cartesia, azure, google
  LLM: groq (via OpenAI-compatible endpoint)
"""
from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

# Eager imports — Deepgram cold-import takes ~1.8s; importing at module load time
# (server startup) means the first call pays no extra init cost.
try:
    from pipecat.services.deepgram import DeepgramSTTService, LiveOptions as _DeepgramLiveOptions
    _DEEPGRAM_AVAILABLE = True
except ImportError:
    _DEEPGRAM_AVAILABLE = False

try:
    from pipecat.services.openai import OpenAILLMService as _OpenAILLMService
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False


# ── STT Factory ───────────────────────────────────────────────────────────────

def create_stt_service(stt_config: Dict[str, Any], api_keys: Dict[str, str]):
    """
    Instantiate the correct Pipecat STT service from config.

    Args:
        stt_config: The `voice.stt` block from client_config.json
        api_keys:   Dict of env var values keyed by name

    Returns:
        A Pipecat BaseSTTService instance
    """
    provider = stt_config.get("provider", "deepgram").lower()
    language  = stt_config.get("language", "en-US")
    model     = stt_config.get("model", "nova-2")

    logger.info(f"[VoiceFactory] STT → provider={provider} model={model} lang={language}")

    if provider == "deepgram":
        raw_keywords = stt_config.get("keywords", [])
        endpointing  = stt_config.get("endpointing", 150)

        # nova-3 replaced `keywords` (with ":boost" suffix) with `keyterm`
        # (plain strings, no boost). Passing `keywords` to nova-3 causes
        # the server to reject the WebSocket handshake with HTTP 400.
        is_nova3 = model.startswith("nova-3")
        if is_nova3:
            keyterms = [kw.split(":")[0] for kw in raw_keywords] if raw_keywords else None
            keywords = None
        else:
            keyterms = None
            keywords = raw_keywords if raw_keywords else None

        return DeepgramSTTService(
            api_key=api_keys["DEEPGRAM_API_KEY"],
            live_options=_DeepgramLiveOptions(
                model=model,
                language=language,
                smart_format=True,
                punctuate=True,
                encoding="linear16",
                sample_rate=16000,
                channels=1,
                interim_results=True,
                endpointing=endpointing,
                keywords=keywords,
                keyterm=keyterms,
            ),
        )

    if provider == "google":
        try:
            from pipecat.services.google import GoogleSTTService
            return GoogleSTTService(
                credentials=api_keys.get("GOOGLE_APPLICATION_CREDENTIALS", ""),
                language_code=language,
            )
        except ImportError:
            raise ImportError(
                "Google STT requires: pip install pipecat-ai[google]"
            )

    if provider == "azure":
        try:
            from pipecat.services.azure import AzureSTTService
            return AzureSTTService(
                api_key=api_keys["AZURE_SPEECH_KEY"],
                region=api_keys.get("AZURE_SPEECH_REGION", "eastus"),
                language=language,
            )
        except ImportError:
            raise ImportError(
                "Azure STT requires: pip install pipecat-ai[azure]"
            )

    raise ValueError(
        f"Unknown STT provider '{provider}'. Supported: deepgram, google, azure"
    )


# ── TTS Factory ───────────────────────────────────────────────────────────────

def create_tts_service(tts_config: Dict[str, Any], api_keys: Dict[str, str]):
    """
    Instantiate the correct Pipecat TTS service from config.

    Args:
        tts_config: The `voice.tts` block from client_config.json
        api_keys:   Dict of env var values keyed by name

    Returns:
        A Pipecat BaseTTSService instance
    """
    provider         = tts_config.get("provider", "elevenlabs").lower()
    voice_id         = tts_config.get("voice_id", "EXAVITQu4vr4xnSDxMaL")
    model            = tts_config.get("model", "eleven_turbo_v2_5")
    stability        = tts_config.get("stability", 0.5)
    similarity_boost = tts_config.get("similarity_boost", 0.8)

    logger.info(f"[VoiceFactory] TTS → provider={provider} model={model} voice_id={voice_id}")

    if provider == "elevenlabs":
        from voice_agent.elevenlabs_patched import ElevenLabsRestTTSService
        return ElevenLabsRestTTSService(
            api_key=api_keys["ELEVENLABS_API_KEY"],
            voice_id=voice_id,
            model=model,
            stability=stability,
            similarity_boost=similarity_boost,
        )

    if provider == "sarvam":
        from voice_agent.sarvam_tts import SarvamTTSService
        return SarvamTTSService(
            api_key=api_keys["SARVAM_API_KEY"],
            voice_id=voice_id,
            model=model,
            language=tts_config.get("language", "hi-IN")
        )

    if provider == "cartesia":
        try:
            from pipecat.services.cartesia import CartesiaTTSService
            cartesia_voice_id = voice_id or "a0e99841-438c-4a64-b679-ae501e7d6091"
            return CartesiaTTSService(
                api_key=api_keys["CARTESIA_API_KEY"],
                voice_id=cartesia_voice_id,
                model_id=model or "sonic-english",
            )
        except ImportError:
            raise ImportError(
                "Cartesia TTS requires: pip install pipecat-ai[cartesia]"
            )

    if provider == "azure":
        try:
            from pipecat.services.azure import AzureTTSService
            return AzureTTSService(
                api_key=api_keys["AZURE_SPEECH_KEY"],
                region=api_keys.get("AZURE_SPEECH_REGION", "eastus"),
                voice=voice_id or "en-US-JennyNeural",
            )
        except ImportError:
            raise ImportError(
                "Azure TTS requires: pip install pipecat-ai[azure]"
            )

    if provider == "google":
        try:
            from pipecat.services.google import GoogleTTSService
            return GoogleTTSService(
                credentials=api_keys.get("GOOGLE_APPLICATION_CREDENTIALS", ""),
                voice_name=voice_id or "en-US-Neural2-F",
            )
        except ImportError:
            raise ImportError(
                "Google TTS requires: pip install pipecat-ai[google]"
            )

    raise ValueError(
        f"Unknown TTS provider '{provider}'. Supported: elevenlabs, cartesia, azure, google"
    )


# ── LLM Factory ───────────────────────────────────────────────────────────────

def create_llm_service(llm_config: Dict[str, Any], api_keys: Dict[str, str]):
    """
    Instantiate the correct Pipecat LLM service from config.

    Args:
        llm_config: The `voice.llm` block from client_config.json
        api_keys:   Dict of env var values keyed by name

    Returns:
        A Pipecat BaseLLMService instance
    """
    provider = llm_config.get("provider", "groq").lower()
    model    = llm_config.get("model", "llama-3.1-8b-instant")

    logger.info(f"[VoiceFactory] LLM → provider={provider} model={model}")

    if provider == "groq":
        max_tokens   = llm_config.get("max_tokens", 80)
        temperature  = llm_config.get("temperature", 0.7)
        return _OpenAILLMService(
            api_key=api_keys["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    raise ValueError(
        f"Unknown LLM provider '{provider}'. Supported: groq"
    )


# ── Config Loader ─────────────────────────────────────────────────────────────

def load_voice_config(config_path: str = "client_config.json", language: str = None) -> Dict[str, Any]:
    """
    Load and validate the voice config block from client_config.json.
    Falls back to sensible defaults if the file or block is missing.
    If language is provided, fetches the STT/TTS overrides for that language.
    """
    import json
    import os

    defaults = {
        "stt": {"provider": "deepgram", "model": "nova-2", "language": "en-IN"},
        "llm": {"provider": "groq", "model": "llama-3.1-8b-instant"},
        "tts": {"provider": "elevenlabs", "model": "eleven_turbo_v2_5",
                "voice_id": "EXAVITQu4vr4xnSDxMaL", "stability": 0.5,
                "similarity_boost": 0.8},
        "behaviour": {
            "allow_interruptions": True,
            "max_call_duration_seconds": 600,
            "greeting": "auto",
            "welcome_delay_ms": 0,
            "ignore_early_speech": False
        },
    }

    if not os.path.exists(config_path):
        logger.warning(f"[VoiceFactory] {config_path} not found — using defaults")
        return defaults

    with open(config_path, "r") as f:
        full_config = json.load(f)

    voice_block = full_config.get("voice", {})
    merged = {}
    
    # Process language configs to emulate flat structure
    if "language_configs" in voice_block:
        target_lang = language or voice_block.get("primary_language", "en-IN")
        if target_lang in voice_block["language_configs"]:
            lang_cfg = voice_block["language_configs"][target_lang]
            if "stt" in lang_cfg:
                voice_block["stt"] = lang_cfg["stt"]
            if "tts" in lang_cfg:
                voice_block["tts"] = lang_cfg["tts"]
        else:
            logger.warning(f"[VoiceFactory] Language {target_lang} not found in configs, falling back to defaults")
            # Fallback to primary_language if target is missing
            fallback_lang = voice_block.get("primary_language", "en-IN")
            if fallback_lang in voice_block["language_configs"]:
                lang_cfg = voice_block["language_configs"][fallback_lang]
                if "stt" in lang_cfg:
                    voice_block["stt"] = lang_cfg["stt"]
                if "tts" in lang_cfg:
                    voice_block["tts"] = lang_cfg["tts"]
    
    for key, default_val in defaults.items():
        if key in voice_block:
            if isinstance(default_val, dict):
                merged[key] = {**default_val, **voice_block[key]}
            else:
                merged[key] = voice_block[key]
        else:
            merged[key] = default_val

    # Also expose top-level brand config
    merged["_agent_name"] = full_config.get("agent_name", "Alex")
    merged["_brand_name"] = full_config.get("brand_name", "Real Estate")
    merged["_agent_intro"] = full_config.get("agent_intro", "")
    merged["_system_prompt"] = full_config.get("system_prompt", "")

    return merged
