"""Reads and validates the config of a features run (``scripts/run_features.py``).

A config is checked once, here. A key that is not a field of the block it appears in, a missing
key, a value of the wrong type or a value outside its allowed set is an error.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import typing
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from pyali import output_layout
from pyali.features.config import PROFILES, get_config

BASELINES = ("pyali",)


class ConfigError(ValueError):
    """A config that does not satisfy its schema."""


@dataclass(frozen=True)
class BucketMount:
    """A read-only local mount of an S3 bucket.

    Attributes:
        bucket: bucket name.
        path: absolute local path the bucket is mounted at.
    """
    bucket: str
    path: str


@dataclass(frozen=True)
class FeatureSettings:
    """How fields are featurized.

    Attributes:
        profile: name in :data:`pyali.features.config.PROFILES`; it names the output folder.
        jobs: fields featurized at a time.
        baseline: source of the baseline windows, one of :data:`BASELINES`.
        stimulus_channel: DAQ channel of the stimulus command.
        illumination_channel: DAQ channel of the imaging illumination, or ``None`` when not read.
        trigger_channel: DAQ channel with one pulse per camera frame.
        frames_per_recording: frames a field must have been analysed with (the inventory's
            ``n_frames_analyzed``); a field with another count is left out of its well.
        settings: every field of the profile with its value; must equal the profile.
    """
    profile: str
    jobs: int
    baseline: str
    stimulus_channel: str
    illumination_channel: Optional[str]
    trigger_channel: str
    frames_per_recording: int
    settings: Dict[str, Any]


@dataclass(frozen=True)
class AcceptanceWell:
    """A published well that the code must reproduce before any plate is featurized.

    Attributes:
        plate: plate of the published well.
        well: well name.
    """
    plate: int
    well: str


@dataclass(frozen=True)
class FeaturesRunConfig:
    """A features run over the extracted plates of one experiment.

    Attributes:
        experiment_id: experiment name; it names the master inventory.
        out_root: ``s3://`` URI of the experiment's ``analysis_outputs``.
        variant: extraction variant the features are computed from.
        mount: mount the inputs are read through.
        inventory_src_prefix: local prefix of the inventory's ``src_dir`` values that stands for ``s3://<bucket>/``.
        scratch: local scratch directory.
        min_free_scratch_gb: free space the scratch disk must have before a plate starts.
        plates: plates to featurize, in order.
        acceptance: the published well recomputed first.
        features: how fields are featurized.
    """
    experiment_id: str
    out_root: str
    variant: str
    mount: BucketMount
    inventory_src_prefix: str
    scratch: str
    min_free_scratch_gb: int
    plates: Tuple[int, ...]
    acceptance: AcceptanceWell
    features: FeatureSettings

    def inventory(self) -> str:
        """``s3://`` URI of the experiment's master inventory."""
        return output_layout.inventory_path(self.out_root, output_layout.inventory_file(self.experiment_id))

    def sha256(self) -> str:
        """Hash of the config's values."""
        return hashlib.sha256(json.dumps(dataclasses.asdict(self), sort_keys=True).encode()).hexdigest()


def _read_value(annotation: Any, value: Any, where: str) -> Any:
    origin = typing.get_origin(annotation)
    arguments = typing.get_args(annotation)
    if dataclasses.is_dataclass(annotation):
        return read_block(annotation, value, where)
    if origin is typing.Union:
        if value is None and type(None) in arguments:
            return None
        return _read_value(next(a for a in arguments if a is not type(None)), value, where)
    if origin is tuple:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list, got {value!r}")
        return tuple(_read_value(arguments[0], v, f"{where}[{i}]") for i, v in enumerate(value))
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected an object, got {value!r}")
        return dict(value)
    if isinstance(value, bool) or not isinstance(value, annotation):
        raise ConfigError(f"{where}: expected {annotation.__name__}, got {value!r}")
    return value


def read_block(block: type, data: Any, where: str) -> Any:
    """``data`` as an instance of the dataclass ``block``.

    Raises:
        ConfigError: on an unknown key, a missing key or a value of the wrong type.
    """
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: expected an object, got {data!r}")
    annotations = typing.get_type_hints(block)
    unknown, missing = sorted(set(data) - set(annotations)), sorted(set(annotations) - set(data))
    if unknown or missing:
        raise ConfigError(f"{where}: unknown keys {unknown}, missing keys {missing}")
    return block(**{name: _read_value(annotation, data[name], f"{where}.{name}" if where else name)
                    for name, annotation in annotations.items()})


def validate_feature_settings(features: FeatureSettings) -> None:
    """Checks the values of a ``features`` block.

    Raises:
        ConfigError: when a value is outside its allowed set or ``settings`` differs from the profile.
    """
    if features.profile not in PROFILES:
        raise ConfigError(f"features.profile {features.profile!r} is not one of {sorted(PROFILES)}")
    if features.baseline not in BASELINES:
        raise ConfigError(f"features.baseline {features.baseline!r} is not one of {list(BASELINES)}")
    if features.jobs < 1:
        raise ConfigError(f"features.jobs must be at least 1, got {features.jobs}")
    if features.frames_per_recording < 1:
        raise ConfigError(f"features.frames_per_recording must be at least 1, got {features.frames_per_recording}")
    profile_settings = json.loads(json.dumps(get_config(features.profile).as_dict()))
    profile_settings.pop("profile")
    unknown = sorted(set(features.settings) - set(profile_settings))
    missing = sorted(set(profile_settings) - set(features.settings))
    differing = sorted(k for k in set(profile_settings) & set(features.settings)
                       if features.settings[k] != profile_settings[k])
    if unknown or missing or differing:
        raise ConfigError(f"features.settings must equal profile {features.profile!r}: unknown {unknown}, "
                          f"missing {missing}, differing {differing}; a new value is a new profile in "
                          f"pyali.features.config.PROFILES")


def read_feature_settings(data: Any, where: str = "features") -> FeatureSettings:
    """A validated ``features`` block."""
    features = read_block(FeatureSettings, data, where)
    validate_feature_settings(features)
    return features


def validate(config: FeaturesRunConfig) -> None:
    """Checks the values of a features run config.

    Raises:
        ConfigError: when a value is outside its allowed set or two values disagree.
    """
    validate_feature_settings(config.features)
    if not output_layout.is_s3_uri(config.out_root):
        raise ConfigError(f"out_root must be an s3:// URI, got {config.out_root!r}")
    if config.variant not in output_layout.VARIANTS:
        raise ConfigError(f"variant {config.variant!r} is not one of {list(output_layout.VARIANTS)}")
    if output_layout.split_s3_uri(config.out_root)[0] != config.mount.bucket:
        raise ConfigError(f"mount.bucket {config.mount.bucket!r} is not the bucket of out_root")
    for name in ("scratch", "inventory_src_prefix"):
        if not os.path.isabs(getattr(config, name)):
            raise ConfigError(f"{name} must be an absolute path, got {getattr(config, name)!r}")
    if not os.path.isabs(config.mount.path):
        raise ConfigError(f"mount.path must be an absolute path, got {config.mount.path!r}")
    if not config.plates or len(set(config.plates)) != len(config.plates):
        raise ConfigError(f"plates must be a non-empty list without repeats, got {list(config.plates)}")
    if config.acceptance.plate in config.plates:
        raise ConfigError(f"acceptance.plate {config.acceptance.plate} is a published plate and cannot be in plates")
    if config.min_free_scratch_gb < 1:
        raise ConfigError(f"min_free_scratch_gb must be at least 1, got {config.min_free_scratch_gb}")


def load(path: str) -> FeaturesRunConfig:
    """The validated config at ``path``.

    Raises:
        ConfigError: when the file does not satisfy the schema.
    """
    with open(path) as f:
        data = json.load(f)
    config = read_block(FeaturesRunConfig, data, "")
    validate(config)
    return config
