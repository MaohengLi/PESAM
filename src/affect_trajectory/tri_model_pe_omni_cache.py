"""Build and verify independent frozen text, audio and vision routing states."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from .text_route_cache import file_sha256, text_fingerprint
from .tri_model_pe_cache import (
    ORDINAL_BINS,
    _feature_signature,
    _fit_one,
    _read_masks,
    _row_ids_and_splits,
    _state_fit_options,
)


FORMAT = "tri_model_pe_omni_text_vision_ordinal_v1"
OMNI_MODEL_ID = "Qwen/Qwen2.5-Omni-3B"
MODALITIES = ("text", "audio", "vision")
STATE_SOURCES = {
    "text": "omni_current_transcript_only",
    "audio": "wav2vec2_native_audio_features",
    "vision": "omni_current_silent_frames_only",
}
TRAINING_PROTOCOL = {
    "labels_scale": [-1, 1],
    "logits_row_centered": True,
    "normalization_fit_split": "train",
    "supervision_split": "train",
    "checkpoint_selection_split": "valid",
    "checkpoint_selection_metric": "expected_score_mae",
    "test_labels_used": False,
    "source_disjoint_splits": True,
    "complete": True,
}


def _model_path_identity(value):
    return str(value).replace("\\", "/").rstrip("/")


def _validate_encoder_provenance(provenance, cfg):
    if not isinstance(provenance, dict) or set(provenance) != {"encoder", "video"}:
        raise ValueError("The Omni state cache needs independent text/video encoder and video-source provenance")
    encoder, video = provenance["encoder"], provenance["video"]
    if not isinstance(encoder, dict) or not isinstance(video, dict):
        raise ValueError("Invalid Omni encoder or video provenance object")
    expected_encoder = {
        "model_id": OMNI_MODEL_ID,
        "pooling": "last_active_prompt_token",
        "max_text_tokens": int(cfg.get("tri_omni_max_text_tokens", 384)),
        "video_audio": False,
    }
    requested_revision = cfg.get("tri_omni_revision")
    if encoder.get("requested_revision", encoder.get("revision")) != requested_revision:
        raise ValueError("Omni state cache was generated with a different requested revision")
    expected_model = _model_path_identity(cfg.get("tri_omni_model", OMNI_MODEL_ID))
    if _model_path_identity(encoder.get("model_path")) != expected_model:
        raise ValueError("Omni state cache model path differs from tri_omni_model")
    expected_video = {
        "max_frames": int(cfg.get("tri_omni_max_frames", 8)),
        "timestamp_scope": "clip_relative",
        "video_source": "whisper_half_open_windows",
        "decoder": "pyav_rgb_pts",
    }
    if cfg.get("tri_omni_aligned_manifest"):
        expected_video["aligned_manifest_sha256"] = file_sha256(cfg["tri_omni_aligned_manifest"])
    if mismatches := [key for actual, expected in ((encoder, expected_encoder), (video, expected_video))
                      for key, value in expected.items() if actual.get(key) != value]:
        raise ValueError(f"Omni state cache encoder provenance mismatch: {', '.join(mismatches)}")
    hidden = encoder.get("hidden_size")
    if type(hidden) is not int or hidden < 1:
        raise ValueError("The Omni encoder must report a positive hidden size")
    if not all(isinstance(encoder.get(key), str) and encoder[key].strip()
               for key in ("transformers_version", "dtype", "text_prompt", "video_prompt")):
        raise ValueError("Missing Omni encoder version, dtype, or prompt provenance")
    sha = video.get("aligned_manifest_sha256")
    if not isinstance(sha, str) or len(sha) != 64 or set(sha) - set("0123456789abcdef"):
        raise ValueError("The Omni video provenance must contain the alignment manifest SHA-256")
    return hidden


def _view(values, present, width, encode, sample_ids, modality):
    features = np.zeros((len(sample_ids), width), dtype=np.float32)
    for index in np.flatnonzero(present):
        try:
            features_at_index = np.asarray(encode(values[index]), dtype=np.float32)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Omni {modality} extraction failed for {sample_ids[index]}: {exc}") from exc
        if features_at_index.shape != (width,) or not np.isfinite(features_at_index).all():
            raise ValueError(f"Invalid Omni {modality} representation for {sample_ids[index]}")
        features[index] = features_at_index
    return features


def _transcript(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A sample with an active text mask has no transcript for the Omni text encoder")
    return value


def _video_identity(row):
    identity = {key: row[key] for key in ("sample_id", "source_id", "clip_id", "split", "timestamp_scope")
                if key in row}
    if "windows" in row:
        identity["windows"] = [{"start": window["start"], "end": window["end"]} for window in row["windows"]]
    return identity


def _omni_feature_signature(feature_cache, cfg):
    signature = _feature_signature(feature_cache, cfg)
    metadata = json.loads((Path(feature_cache) / "metadata.json").read_text(encoding="utf-8"))
    audio_model = metadata.get("audio_model")
    if not isinstance(audio_model, str) or "wav2vec2" not in audio_model.lower():
        raise ValueError("The Omni route audio head requires native Wav2Vec2 features in the feature cache")
    return {**signature, "audio_model": audio_model}


def _state_metadata(signature, rows, splits):
    return {
        **signature,
        **TRAINING_PROTOCOL,
        "format": FORMAT,
        "modalities": list(MODALITIES),
        "state_sources": STATE_SOURCES,
        "class_count": ORDINAL_BINS,
        "rows": len(rows),
        "split_rows": {name: int(indices.size) for name, indices in splits.items()},
        "text_fingerprint": text_fingerprint(rows),
    }


def build_tri_model_pe_omni_cache(
    path, feature_cache, cfg, *, encode_text, encode_video, encoder_provenance, device="cpu",
):
    """Fit separate train-only ordinal heads for Omni text, Wav2Vec2 and Omni vision.

    The callbacks receive a single current transcript or a row's clip identity.
    Their outputs are 1-D frozen encoder vectors. Availability follows the native
    feature masks. Extraction errors on available rows prevent publication.
    """
    path, feature_cache = Path(path), Path(feature_cache)
    if path.suffix != ".npz":
        raise ValueError("Omni routing cache path must have the .npz extension")
    hidden = _validate_encoder_provenance(encoder_provenance, cfg)
    options = _state_fit_options(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_suffix(".lock")
    with lock.open("x"):
        pass
    published = []
    try:
        outputs = (path, path.with_suffix(".pt"), path.with_suffix(".json"))
        if any(output.exists() for output in outputs):
            raise FileExistsError(f"Omni routing state artifacts already exist at {path}")
        signature = _omni_feature_signature(feature_cache, cfg)
        rows = [json.loads(line) for line in (feature_cache / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        sample_ids, splits = _row_ids_and_splits(rows)
        with np.load(feature_cache / "features.npz", allow_pickle=False) as archive:
            features = archive["features"].astype(np.float32, copy=False)
            present = _read_masks(archive, len(rows), start_modality=0)
        text_width, audio_width, vision_width = signature["feature_dims"]
        if features.shape != (len(rows), text_width + audio_width + vision_width):
            raise ValueError("Feature cache matrix does not match the manifest size or modality widths")
        audio = features[:, text_width:text_width + audio_width].copy()
        del features
        text_inputs = [row.get("text", "") for row in rows]
        video_inputs = [_video_identity(row) for row in rows]
        text = _view(text_inputs, present[:, 0], hidden,
                     lambda transcript: encode_text(_transcript(transcript)), sample_ids, "text")
        vision = _view(video_inputs, present[:, 2], hidden, encode_video, sample_ids, "vision")
        logits, weights, metrics = [], {}, {}
        # Keep the existing audio head's seed offset and use distinct offsets for the two Omni heads.
        for index, (name, values, seed_offset) in enumerate(zip(MODALITIES, (text, audio, vision), (2, 0, 1))):
            cached, weights[name], metrics[name] = _fit_one(
                values, present[:, index], rows, splits, options, seed_offset, torch.device(device),
                modality_name=name,
            )
            logits.append(cached)

        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            archive_path, weights_path, metadata_path = [Path(staging) / out.name for out in outputs]
            np.savez_compressed(archive_path, logits=np.stack(logits, axis=1), present=present,
                                sample_ids=np.asarray(sample_ids))
            torch.save({"heads": weights, "options": options, "feature_signature": signature,
                        "encoder_provenance": encoder_provenance}, weights_path)
            metadata = {
                **_state_metadata(signature, rows, splits),
                "encoder_provenance": encoder_provenance,
                "options": options,
                "heads": metrics,
                "cache_sha256": file_sha256(archive_path),
                "heads_sha256": file_sha256(weights_path),
            }
            metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
            # Publish metadata last so concurrent readers see only a complete cache.
            for source, output in zip((archive_path, weights_path, metadata_path), outputs):
                source.replace(output)
                published.append(output)
        return metadata
    except BaseException:
        for output in published:
            output.unlink(missing_ok=True)
        raise
    finally:
        lock.unlink()


def load_tri_model_pe_omni_cache(path, rows, feature_cache, cfg):
    """Return verified `[N, 3, 11]` frozen states in text, audio, vision order."""
    path = Path(path)
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    sample_ids, splits = _row_ids_and_splits(rows)
    expected = {
        **_state_metadata(_omni_feature_signature(feature_cache, cfg), rows, splits),
        "cache_sha256": file_sha256(path),
        "heads_sha256": file_sha256(path.with_suffix(".pt")),
        "options": _state_fit_options(cfg),
    }
    if mismatches := [key for key, value in expected.items() if metadata.get(key) != value]:
        raise ValueError(f"Omni route state cache provenance mismatch: {', '.join(mismatches)}")
    _validate_encoder_provenance(metadata.get("encoder_provenance"), cfg)
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["sample_ids"].tolist()
        logits = archive["logits"]
        present = archive["present"]
    with np.load(Path(feature_cache) / "features.npz", allow_pickle=False) as archive:
        feature_presence = _read_masks(archive, len(rows), start_modality=0)
    if ids != sample_ids or logits.shape != (len(rows), len(MODALITIES), ORDINAL_BINS) or logits.dtype != np.float32:
        raise ValueError("Omni route logits do not match the sample IDs, their row order, or the expected shape")
    if present.dtype != np.bool_ or not np.array_equal(present, feature_presence):
        raise ValueError("Omni route availability differs from the native modality masks")
    if not np.isfinite(logits).all() or np.any(logits[~present] != 0):
        raise ValueError("Omni route logits must be finite and zero for unavailable modalities")
    if not np.allclose(logits.mean(axis=-1), 0.0, rtol=0, atol=1e-5):
        raise ValueError("Omni route logits must be centered over the ordinal dimension")
    return logits, metadata
