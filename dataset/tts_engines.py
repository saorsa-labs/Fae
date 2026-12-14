#!/usr/bin/env python3
"""Multi-engine TTS registry, speaker/accent catalog, holdout splitter, and waveform synthesizers.

Engines & families:
1. kokoro (family: kokoro) — Kokoro-82M neural TTS (28 English voices, en_US / en_GB)
2. piper_vctk (family: piper_vits) — Piper VITS en_GB-vctk-medium via sherpa-onnx (109 speakers)
3. piper_libritts (family: piper_vits) — Piper VITS en_US-libritts_r-medium via sherpa-onnx (120 speakers)
4. macos_say (family: macos_say) — Apple macOS Speech Synthesis (27 curated voices, 6 accents)
5. espeak_ng (family: espeak_ng) — eSpeak NG formant synthesizer (8 English accent voices)
"""

from __future__ import annotations

import json
import random
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

TARGET_SR = 16000

PIPER_VCTK_REPO = "csukuangfj/vits-piper-en_GB-vctk-medium"
PIPER_LIBRITTS_REPO = "csukuangfj/vits-piper-en_US-libritts_r-medium"
KOKORO_SAFETENSORS_REPO = "prince-canuma/Kokoro-82M"
KOKORO_DEFAULT_REPO = "hexgrad/Kokoro-82M"

HELD_OUT_ENGINE = "piper_vctk"

ENGINE_FAMILIES: dict[str, str] = {
    "kokoro": "kokoro",
    "piper_vctk": "piper_vits",
    "piper_libritts": "piper_vits",
    "macos_say": "macos_say",
    "espeak_ng": "espeak_ng",
}

TRAIN_ENGINE_WEIGHTS: dict[str, float] = {
    "kokoro": 0.35,
    "piper_libritts": 0.35,
    "macos_say": 0.24,
    "espeak_ng": 0.06,
}

EVAL_ENGINE_WEIGHTS: dict[str, float] = {
    "piper_vctk": 0.45,
    "kokoro": 0.20,
    "piper_libritts": 0.20,
    "macos_say": 0.12,
    "espeak_ng": 0.03,
}

# Curated built-in macOS English voice base names (includes MacinTalk & Eloquence; excludes novelty effects).
CURATED_MACOS_BASE_NAMES: frozenset[str] = frozenset({
    "Aman",
    "Daniel",
    "Eddy",
    "Flo",
    "Fred",
    "Grandma",
    "Grandpa",
    "Junior",
    "Karen",
    "Kathy",
    "Moira",
    "Ralph",
    "Reed",
    "Rishi",
    "Rocko",
    "Samantha",
    "Sandy",
    "Shelley",
    "Tara",
    "Tessa",
})

KOKORO_ENGLISH_VOICES: tuple[tuple[str, str], ...] = (
    ("af_alloy", "en_US"),
    ("af_aoede", "en_US"),
    ("af_bella", "en_US"),
    ("af_heart", "en_US"),
    ("af_jessica", "en_US"),
    ("af_kore", "en_US"),
    ("af_nicole", "en_US"),
    ("af_nova", "en_US"),
    ("af_river", "en_US"),
    ("af_sarah", "en_US"),
    ("af_sky", "en_US"),
    ("am_adam", "en_US"),
    ("am_echo", "en_US"),
    ("am_eric", "en_US"),
    ("am_fenrir", "en_US"),
    ("am_liam", "en_US"),
    ("am_michael", "en_US"),
    ("am_onyx", "en_US"),
    ("am_puck", "en_US"),
    ("am_santa", "en_US"),
    ("bf_alice", "en_GB"),
    ("bf_emma", "en_GB"),
    ("bf_isabella", "en_GB"),
    ("bf_lily", "en_GB"),
    ("bm_daniel", "en_GB"),
    ("bm_fable", "en_GB"),
    ("bm_george", "en_GB"),
    ("bm_lewis", "en_GB"),
)

ESPEAK_ENGLISH_VOICES: tuple[tuple[str, str], ...] = (
    ("en-us", "en_US"),
    ("en-us-nyc", "en_US"),
    ("en-gb", "en_GB"),
    ("en-gb-x-rp", "en_GB"),
    ("en-gb-x-gbclan", "en_GB"),
    ("en-gb-x-gbcwmd", "en_GB"),
    ("en-gb-scotland", "en_SC"),
    ("en-029", "en_029"),
)


@dataclass(frozen=True)
class SpeakerSpec:
    """Unique synthetic speaker profile tied to a specific TTS engine and accent."""

    engine: str
    engine_family: str
    speaker_id: str
    voice_ref: str
    accent: str
    sid: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SplitSpeakerPlan:
    """Engine and speaker holdout partitioning guaranteeing zero leakage."""

    held_out_engine: str
    speaker_holdout_frac: float
    train_speakers: dict[str, list[SpeakerSpec]]
    heldout_speakers: dict[str, list[SpeakerSpec]]

    def all_train_speaker_ids(self) -> set[str]:
        return {s.speaker_id for specs in self.train_speakers.values() for s in specs}

    def all_heldout_speaker_ids(self) -> set[str]:
        return {s.speaker_id for specs in self.heldout_speakers.values() for s in specs}


def resolve_hf_snapshot(repo_id: str) -> Path | None:
    """Resolve a locally cached Hugging Face Hub snapshot directory if available."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    repo_dir = hub_dir / ("models--" + repo_id.replace("/", "--"))
    ref_main = repo_dir / "refs" / "main"
    if ref_main.exists():
        commit = ref_main.read_text(encoding="utf-8").strip()
        snap = repo_dir / "snapshots" / commit
        if snap.exists():
            return snap
    snaps = sorted((repo_dir / "snapshots").glob("*")) if (repo_dir / "snapshots").exists() else []
    return snaps[-1] if snaps else None


def _resample_to_16k(wav: np.ndarray, orig_sr: int) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    if orig_sr == TARGET_SR or len(arr) == 0:
        return arr
    if orig_sr == 24000:
        return signal.resample_poly(arr, 2, 3).astype(np.float32)
    try:
        import soxr

        return soxr.resample(arr, orig_sr, TARGET_SR).astype(np.float32)
    except Exception:
        gcd = int(np.gcd(orig_sr, TARGET_SR))
        return signal.resample_poly(arr, TARGET_SR // gcd, orig_sr // gcd).astype(np.float32)


def discover_macos_voices() -> dict[str, str]:
    """Query `say -v '?'` for installed curated English voices and accents."""
    if not shutil.which("say"):
        return {}
    proc = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True)
    found: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        m = re.match(r"^(.*?)\s+(en[_-][A-Za-z0-9]+)\s+#", line)
        if not m:
            continue
        voice_name = m.group(1).strip()
        locale = m.group(2).replace("-", "_")
        base_name = voice_name.split(" (English (", 1)[0].strip()
        if base_name in CURATED_MACOS_BASE_NAMES and voice_name not in found:
            found[voice_name] = locale
    return found


def build_kokoro_speakers() -> list[SpeakerSpec]:
    return [
        SpeakerSpec(
            engine="kokoro",
            engine_family=ENGINE_FAMILIES["kokoro"],
            speaker_id=f"kokoro:{voice}",
            voice_ref=voice,
            accent=accent,
        )
        for voice, accent in KOKORO_ENGLISH_VOICES
    ]


def build_piper_speakers(
    engine: str,
    config_path: Path,
    default_accent: str,
    max_speakers: int | None = None,
) -> list[SpeakerSpec]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    spk_map: dict[str, int] = cfg.get("speaker_id_map", {})
    items = sorted(spk_map.items(), key=lambda kv: int(kv[1]))
    if max_speakers is not None and len(items) > max_speakers:
        indices = np.linspace(0, len(items) - 1, max_speakers, dtype=int)
        items = [items[i] for i in indices]
    return [
        SpeakerSpec(
            engine=engine,
            engine_family=ENGINE_FAMILIES[engine],
            speaker_id=f"{engine}:{name}",
            voice_ref=name,
            accent=default_accent,
            sid=int(sid),
        )
        for name, sid in items
    ]


def build_macos_say_speakers(voice_map: dict[str, str] | None = None) -> list[SpeakerSpec]:
    voices = voice_map if voice_map is not None else discover_macos_voices()
    return [
        SpeakerSpec(
            engine="macos_say",
            engine_family=ENGINE_FAMILIES["macos_say"],
            speaker_id=f"macos_say:{voice}",
            voice_ref=voice,
            accent=accent,
        )
        for voice, accent in sorted(voices.items())
    ]


def build_espeak_ng_speakers() -> list[SpeakerSpec]:
    if not shutil.which("espeak-ng"):
        return []
    return [
        SpeakerSpec(
            engine="espeak_ng",
            engine_family=ENGINE_FAMILIES["espeak_ng"],
            speaker_id=f"espeak_ng:{voice}",
            voice_ref=voice,
            accent=accent,
        )
        for voice, accent in ESPEAK_ENGLISH_VOICES
    ]


def build_speaker_catalog(
    piper_libritts_max_speakers: int = 120,
    include_engines: set[str] | None = None,
) -> dict[str, list[SpeakerSpec]]:
    """Discover and build speaker specifications across all available TTS engines."""
    catalog: dict[str, list[SpeakerSpec]] = {}

    def want(name: str) -> bool:
        return include_engines is None or name in include_engines

    if want("kokoro"):
        catalog["kokoro"] = build_kokoro_speakers()

    if want("piper_vctk"):
        snap = resolve_hf_snapshot(PIPER_VCTK_REPO)
        if snap and (snap / "en_GB-vctk-medium.onnx").exists() and (snap / "en_GB-vctk-medium.onnx.json").exists():
            catalog["piper_vctk"] = build_piper_speakers(
                "piper_vctk", snap / "en_GB-vctk-medium.onnx.json", default_accent="en_GB"
            )

    if want("piper_libritts"):
        snap = resolve_hf_snapshot(PIPER_LIBRITTS_REPO)
        if (
            snap
            and (snap / "en_US-libritts_r-medium.onnx").exists()
            and (snap / "en_US-libritts_r-medium.onnx.json").exists()
        ):
            catalog["piper_libritts"] = build_piper_speakers(
                "piper_libritts",
                snap / "en_US-libritts_r-medium.onnx.json",
                default_accent="en_US",
                max_speakers=piper_libritts_max_speakers,
            )

    if want("macos_say"):
        macos_specs = build_macos_say_speakers()
        if macos_specs:
            catalog["macos_say"] = macos_specs

    if want("espeak_ng"):
        espeak_specs = build_espeak_ng_speakers()
        if espeak_specs:
            catalog["espeak_ng"] = espeak_specs

    return catalog


def speaker_group_key(spec: SpeakerSpec) -> str:
    """Group locale variants of the same underlying voice so they stay on one side of holdout."""
    if spec.engine == "macos_say":
        return f"macos_say:{spec.voice_ref.split(' (', 1)[0].strip()}"
    return spec.speaker_id


def partition_speakers_and_engines(
    catalog: dict[str, list[SpeakerSpec]],
    held_out_engine: str = HELD_OUT_ENGINE,
    speaker_holdout_frac: float = 0.20,
    seed: int = 42,
) -> SplitSpeakerPlan:
    """Hold out 1 full TTS engine + ~20% of voice groups from every remaining engine."""
    if held_out_engine not in catalog or not catalog[held_out_engine]:
        raise ValueError(f"Held-out engine {held_out_engine!r} is missing from catalog: {sorted(catalog)}")

    rng = random.Random(seed)
    train_speakers: dict[str, list[SpeakerSpec]] = {}
    heldout_speakers: dict[str, list[SpeakerSpec]] = {held_out_engine: list(catalog[held_out_engine])}

    for engine, specs in sorted(catalog.items()):
        if engine == held_out_engine:
            continue
        grouped_map: dict[str, list[SpeakerSpec]] = defaultdict(list)
        for s in specs:
            grouped_map[speaker_group_key(s)].append(s)
        groups = [sorted(g, key=lambda x: x.speaker_id) for _, g in sorted(grouped_map.items())]
        if len(groups) < 2:
            raise ValueError(f"Train engine {engine!r} needs >=2 speaker groups to allow speaker holdout")

        target_holdout = max(1, int(round(len(specs) * speaker_holdout_frac)))

        # Keep singleton-accent groups in train so train retains full accent breadth.
        accent_group_counts: dict[str, int] = defaultdict(int)
        for g in groups:
            for acc in {s.accent for s in g}:
                accent_group_counts[acc] += 1

        multi_groups: list[list[SpeakerSpec]] = []
        trn: list[SpeakerSpec] = []
        for g in groups:
            g_accents = {s.accent for s in g}
            if len(g_accents) == 1 and accent_group_counts[next(iter(g_accents))] == 1:
                trn.extend(g)
            else:
                multi_groups.append(g)

        if sum(len(g) for g in multi_groups) < target_holdout:
            multi_groups = list(groups)
            trn = []

        rng.shuffle(multi_groups)
        held_groups: list[list[SpeakerSpec]] = []
        trn_groups: list[list[SpeakerSpec]] = []
        held_count = 0
        for g in multi_groups:
            if held_count < target_holdout and (len(trn) + sum(len(x) for x in trn_groups) + len(multi_groups) - len(held_groups) > 1):
                held_groups.append(g)
                held_count += len(g)
            else:
                trn_groups.append(g)

        # Guarantee at least one train group remains
        if not trn and not trn_groups and len(held_groups) > 1:
            trn_groups.append(held_groups.pop())

        held = [s for g in held_groups for s in g]
        for g in trn_groups:
            trn.extend(g)

        assert {s.speaker_id for s in trn}.isdisjoint({s.speaker_id for s in held})
        assert {speaker_group_key(s) for s in trn}.isdisjoint({speaker_group_key(s) for s in held})
        train_speakers[engine] = sorted(trn, key=lambda s: s.speaker_id)
        heldout_speakers[engine] = sorted(held, key=lambda s: s.speaker_id)

    return SplitSpeakerPlan(
        held_out_engine=held_out_engine,
        speaker_holdout_frac=speaker_holdout_frac,
        train_speakers=train_speakers,
        heldout_speakers=heldout_speakers,
    )


def _weighted_engine_schedule(
    engines: list[str],
    weights: dict[str, float],
    count: int,
    rng: random.Random,
) -> list[str]:
    if count <= 0:
        return []
    w_raw = [max(0.01, weights.get(e, 1.0 / len(engines))) for e in engines]
    w_sum = sum(w_raw)
    counts = [int(round(count * w / w_sum)) for w in w_raw]
    # Ensure every selected engine gets >=1 utterance when count >= len(engines)
    if count >= len(engines):
        for i in range(len(counts)):
            if counts[i] == 0:
                counts[i] = 1
    diff = count - sum(counts)
    idx = 0
    while diff != 0:
        pos = idx % len(counts)
        if diff > 0:
            counts[pos] += 1
            diff -= 1
        elif counts[pos] > 1 or count < len(engines):
            counts[pos] -= 1
            diff += 1
        idx += 1

    schedule: list[str] = []
    for eng, c in zip(engines, counts):
        schedule.extend([eng] * c)
    rng.shuffle(schedule)
    return schedule


def assign_speakers_for_split(
    split_name: str,
    count: int,
    plan: SplitSpeakerPlan,
    seed: int = 42,
) -> list[SpeakerSpec]:
    """Assign a SpeakerSpec to each utterance index in `split_name` respecting holdouts.

    `train` and `val` use train engines & train speakers only so checkpoint selection
    never leaks held-out speakers or the held-out engine. `test` and `stress_10db_codec`
    use the held-out pool (`held_out_engine` + 20% held-out speakers).
    """
    rng = random.Random(f"{seed}:{split_name}")
    if split_name in ("train", "val"):
        pool_map = {k: v for k, v in plan.train_speakers.items() if v}
        weights = TRAIN_ENGINE_WEIGHTS
    else:
        pool_map = {k: v for k, v in plan.heldout_speakers.items() if v}
        weights = EVAL_ENGINE_WEIGHTS

    engines = sorted(pool_map.keys())
    engine_schedule = _weighted_engine_schedule(engines, weights, count, rng)

    # Round-robin across shuffled speakers within each engine so every speaker & accent is covered evenly
    cursors: dict[str, int] = {e: 0 for e in engines}
    shuffled_pools: dict[str, list[SpeakerSpec]] = {}
    for e in engines:
        p = list(pool_map[e])
        rng.shuffle(p)
        shuffled_pools[e] = p

    assignments: list[SpeakerSpec] = []
    for eng in engine_schedule:
        pool = shuffled_pools[eng]
        c = cursors[eng]
        assignments.append(pool[c % len(pool)])
        cursors[eng] = c + 1
    return assignments


# ---------------------------------------------------------------------------
# Runtime Synthesis Engines (lazy-initialized per worker process)
# ---------------------------------------------------------------------------


def _load_kokoro_from_cache(device: str = "cpu") -> tuple[Any, dict[str, Any], dict[str, Any]]:
    import spacy
    import torch

    torch.set_num_threads(1)

    if not spacy.util.is_package("en_core_web_sm"):
        orig_is_pkg = spacy.util.is_package
        orig_load = spacy.load
        spacy.util.is_package = lambda name: True if name == "en_core_web_sm" else orig_is_pkg(name)
        spacy.load = lambda name, **kw: spacy.blank("en") if name == "en_core_web_sm" else orig_load(name, **kw)

    from kokoro import KModel, KPipeline
    from safetensors import safe_open

    snap = resolve_hf_snapshot(KOKORO_SAFETENSORS_REPO)
    if snap and (snap / "kokoro-v1_0.safetensors").exists() and (snap / "config.json").exists():
        cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
        grouped: dict[str, dict[str, Any]] = {}
        with safe_open(str(snap / "kokoro-v1_0.safetensors"), framework="pt") as f:
            for key in f.keys():
                top, rest = key.split(".", 1)
                grouped.setdefault(top, {})[rest] = f.get_tensor(key)
        with tempfile.NamedTemporaryFile(suffix=".pth") as tf:
            torch.save(grouped, tf.name)
            model = KModel(repo_id=KOKORO_DEFAULT_REPO, config=cfg, model=tf.name).to(device).eval()

        voices: dict[str, Any] = {}
        for vfile in (snap / "voices").glob("*.safetensors"):
            with safe_open(str(vfile), framework="pt") as vf:
                voices[vfile.stem] = vf.get_tensor("voice")

        pipes = {
            "a": KPipeline(lang_code="a", repo_id=KOKORO_DEFAULT_REPO, model=model),
            "b": KPipeline(lang_code="b", repo_id=KOKORO_DEFAULT_REPO, model=model),
        }
        return model, pipes, voices

    # Fallback to standard hexgrad/Kokoro-82M repo
    model = KModel(repo_id=KOKORO_DEFAULT_REPO).to(device).eval()
    pipes = {
        "a": KPipeline(lang_code="a", repo_id=KOKORO_DEFAULT_REPO, model=model),
        "b": KPipeline(lang_code="b", repo_id=KOKORO_DEFAULT_REPO, model=model),
    }
    return model, pipes, {}


def _load_sherpa_piper_tts(repo_id: str, onnx_name: str, num_threads: int = 2) -> Any:
    import sherpa_onnx

    snap = resolve_hf_snapshot(repo_id)
    if snap is None:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(repo_id))

    model_path = snap / onnx_name
    tokens_path = snap / "tokens.txt"
    data_dir = snap / "espeak-ng-data"
    if not model_path.exists() or model_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty Piper ONNX model: {model_path}")
    if not tokens_path.exists():
        raise FileNotFoundError(f"Missing Piper tokens.txt: {tokens_path}")

    tts_config = sherpa_onnx.OfflineTtsConfig(
        model=sherpa_onnx.OfflineTtsModelConfig(
            vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                model=str(model_path),
                tokens=str(tokens_path),
                data_dir=str(data_dir) if data_dir.exists() else "",
            ),
            provider="cpu",
            num_threads=num_threads,
        ),
        max_num_sentences=2,
    )
    if not tts_config.validate():
        raise RuntimeError(f"Invalid sherpa_onnx OfflineTtsConfig for {repo_id}")
    return sherpa_onnx.OfflineTts(tts_config)


class WorkerTtsPool:
    """Lazy per-process TTS engine holder supporting all 5 engines."""

    def __init__(self, sherpa_threads: int = 2) -> None:
        self.sherpa_threads = sherpa_threads
        self._kokoro_pipes: dict[str, Any] | None = None
        self._kokoro_voices: dict[str, Any] = {}
        self._piper_vctk: Any = None
        self._piper_libritts: Any = None

    def _ensure_kokoro(self) -> None:
        if self._kokoro_pipes is None:
            _, self._kokoro_pipes, self._kokoro_voices = _load_kokoro_from_cache()

    def _ensure_piper_vctk(self) -> None:
        if self._piper_vctk is None:
            self._piper_vctk = _load_sherpa_piper_tts(
                PIPER_VCTK_REPO, "en_GB-vctk-medium.onnx", num_threads=self.sherpa_threads
            )

    def _ensure_piper_libritts(self) -> None:
        if self._piper_libritts is None:
            self._piper_libritts = _load_sherpa_piper_tts(
                PIPER_LIBRITTS_REPO, "en_US-libritts_r-medium.onnx", num_threads=self.sherpa_threads
            )

    def synthesize_raw_16k(self, text: str, speaker: SpeakerSpec, seed: int) -> np.ndarray:
        """Synthesize clean 16 kHz mono float32 waveform for `text` using `speaker`."""
        rng = np.random.default_rng(seed)

        if speaker.engine == "kokoro":
            self._ensure_kokoro()
            assert self._kokoro_pipes is not None
            lang = "b" if speaker.voice_ref.startswith("b") else "a"
            voice_arg = self._kokoro_voices.get(speaker.voice_ref, speaker.voice_ref)
            base_speed = float(rng.uniform(0.92, 1.08))
            chunks = [audio for _, _, audio in self._kokoro_pipes[lang](text, voice=voice_arg, speed=base_speed)]
            wav24 = np.concatenate(chunks) if chunks else np.zeros(24000, dtype=np.float32)
            return _resample_to_16k(wav24, 24000)

        if speaker.engine == "piper_vctk":
            self._ensure_piper_vctk()
            sid = int(speaker.sid or 0)
            audio = self._piper_vctk.generate(text, sid=sid, speed=float(rng.uniform(0.92, 1.08)))
            return _resample_to_16k(np.asarray(audio.samples, dtype=np.float32), int(audio.sample_rate))

        if speaker.engine == "piper_libritts":
            self._ensure_piper_libritts()
            sid = int(speaker.sid or 0)
            audio = self._piper_libritts.generate(text, sid=sid, speed=float(rng.uniform(0.92, 1.08)))
            return _resample_to_16k(np.asarray(audio.samples, dtype=np.float32), int(audio.sample_rate))

        if speaker.engine == "macos_say":
            rate_wpm = int(rng.integers(160, 215))
            with tempfile.TemporaryDirectory(prefix="fae_say_") as td:
                aiff_path = Path(td) / "utt.aiff"
                wav_path = Path(td) / "utt.wav"
                subprocess.run(
                    ["say", "-v", speaker.voice_ref, "-r", str(rate_wpm), "-o", str(aiff_path), text],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                subprocess.run(
                    ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff_path), str(wav_path)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                data, sr = sf.read(str(wav_path), dtype="float32")
            return _resample_to_16k(data, sr)

        if speaker.engine == "espeak_ng":
            wpm = int(rng.integers(150, 195))
            with tempfile.TemporaryDirectory(prefix="fae_espeak_") as td:
                wav_path = Path(td) / "utt.wav"
                subprocess.run(
                    ["espeak-ng", "-v", speaker.voice_ref, "-s", str(wpm), "-w", str(wav_path), text],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                data, sr = sf.read(str(wav_path), dtype="float32")
            return _resample_to_16k(data, sr)

        raise ValueError(f"Unsupported TTS engine: {speaker.engine!r}")
