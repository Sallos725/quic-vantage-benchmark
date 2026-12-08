"""Thin lazy adapter around the real ``cesnet-datazoo`` 0.2.0 CESNET-QUIC22 API.

All ``cesnet_datazoo`` / ``cesnet_models`` imports are strictly lazy (performed
only inside :func:`load_cesnet_quic22`) so importing this module incurs zero
startup cost and never triggers dataset downloads.

CESNET-QUIC22 time periods (from ``cesnet_datazoo.datasets.CESNET_QUIC22``):
    - ``"W-2022-44"``: ``20221031`` .. ``20221106`` (default train period)
    - ``"W-2022-45"``: ``20221107`` .. ``20221113`` (default test period)
    - ``"W-2022-46"``: ``20221114`` .. ``20221120``
    - ``"W-2022-47"``: ``20221121`` .. ``20221127``
    - ``"W45-47"``:    ``20221107`` .. ``20221127`` (all three evaluation weeks)
    - Individual dates ``"20221031"`` .. ``"20221127"`` are also valid period names.

Dataset sizes supported by ``CESNET_QUIC22(data_root, size=...)``:
    - ``"XS"`` (10M flows), ``"S"`` (25M), ``"M"`` (50M), ``"L"`` (100M), ``"ORIG"`` (153M).

Batch format yielded by the returned DataLoaders (``return_tensors=True``):
    ``(other_fields_df, x_ppi, x_flowstats, labels)``
    - ``other_fields_df``: empty ``pd.DataFrame`` (when ``return_other_fields=False``)
    - ``x_ppi``: ``torch.float32`` tensor of shape ``[B, 3, 30]`` with channel
      order ``[IPT, DIR, SIZE]`` (raw unscaled unless ``use_cesnet_scalers=True``)
    - ``x_flowstats``: ``torch.float32`` tensor of shape ``[B, F]`` where
      ``F = 11`` (8 continuous + 3 boolean) when ``use_packet_histograms=False``
      (``DatasetConfig`` default), or ``F = 43`` (+ 4 x 8 histogram bins) when
      ``use_packet_histograms=True``
    - ``labels``: ``torch.int64`` tensor of shape ``[B]`` over ``num_classes``
      (up to 102 known application classes under ``AppSelection.ALL_KNOWN``)
"""

from __future__ import annotations

from typing import Any, Literal

from quic_p2s.data.synthetic import (
    DEFAULT_FLOWSTATS_DIM,
    DEFAULT_NUM_CLASSES,
    PHIST_FLOWSTATS_DIM,
    DataBundle,
)

CESNET_QUIC22_DEFAULT_TRAIN_PERIOD = "W-2022-44"
CESNET_QUIC22_DEFAULT_TEST_PERIOD = "W-2022-45"
CESNET_QUIC22_TIME_PERIODS: dict[str, list[str]] = {
    "W-2022-44": [
        "20221031",
        "20221101",
        "20221102",
        "20221103",
        "20221104",
        "20221105",
        "20221106",
    ],
    "W-2022-45": [
        "20221107",
        "20221108",
        "20221109",
        "20221110",
        "20221111",
        "20221112",
        "20221113",
    ],
    "W-2022-46": [
        "20221114",
        "20221115",
        "20221116",
        "20221117",
        "20221118",
        "20221119",
        "20221120",
    ],
    "W-2022-47": [
        "20221121",
        "20221122",
        "20221123",
        "20221124",
        "20221125",
        "20221126",
        "20221127",
    ],
    "W45-47": [
        "20221107",
        "20221108",
        "20221109",
        "20221110",
        "20221111",
        "20221112",
        "20221113",
        "20221114",
        "20221115",
        "20221116",
        "20221117",
        "20221118",
        "20221119",
        "20221120",
        "20221121",
        "20221122",
        "20221123",
        "20221124",
        "20221125",
        "20221126",
        "20221127",
    ],
}
CESNET_QUIC22_NUM_CLASSES = DEFAULT_NUM_CLASSES

# Supported cesnet-datazoo datasets: key -> (datazoo class name, default data root).
# Both share the PPI layout [IPT, DIR, SIZE] x 30 and the same 11 flow statistics.
CESNET_DATASETS: dict[str, tuple[str, str]] = {
    "quic22": ("CESNET_QUIC22", "data/cesnet-quic22"),
    "quicext25": ("CESNET_QUICEXT_25", "data/cesnet-quicext25"),
}
CESNET_BACKGROUND_CLASSES = ("default-background", "google-background", "facebook-background")


def default_data_root(cesnet_dataset: str = "quic22") -> str:
    """Default download directory for a supported cesnet-datazoo dataset."""
    return _dataset_entry(cesnet_dataset)[1]


def _dataset_entry(cesnet_dataset: str) -> tuple[str, str]:
    try:
        return CESNET_DATASETS[cesnet_dataset]
    except KeyError:
        raise ValueError(
            f"Unsupported cesnet dataset {cesnet_dataset!r}. Expected one of {sorted(CESNET_DATASETS)}."
        ) from None


def _dataset_class(cesnet_dataset: str) -> Any:
    """Lazily resolve the cesnet-datazoo dataset class for ``cesnet_dataset``."""
    import cesnet_datazoo.datasets as datazoo_datasets

    return getattr(datazoo_datasets, _dataset_entry(cesnet_dataset)[0])


def all_application_names(cesnet_dataset: str) -> list[str]:
    """All labelled (non-background) application names of a dataset, sorted.

    Used to pin the class set with ``AppSelection.FIXED`` when the default per-class
    minimum-sample filter would otherwise pick a different class set per training period.
    """
    enum = _dataset_class(cesnet_dataset)._tables_app_enum
    return sorted(str(name) for name in enum.values() if name not in CESNET_BACKGROUND_CLASSES)

CESNET_QUIC22_DEFAULT_FLOWSTATS_DIM = DEFAULT_FLOWSTATS_DIM
CESNET_QUIC22_PHIST_FLOWSTATS_DIM = PHIST_FLOWSTATS_DIM


def load_cesnet_quic22(
    data_root: str,
    size: str = "XS",
    batch_size: int = 256,
    test_batch_size: int = 2048,
    train_period_name: str = CESNET_QUIC22_DEFAULT_TRAIN_PERIOD,
    test_period_name: str = CESNET_QUIC22_DEFAULT_TEST_PERIOD,
    val_period_name: str = "",
    train_val_split_fraction: float = 0.2,
    use_packet_histograms: bool = False,
    use_cesnet_scalers: bool = False,
    train_workers: int = 4,
    val_workers: int = 1,
    test_workers: int = 1,
    train_size: int | Literal["all"] = "all",
    val_known_size: int | Literal["all"] = "all",
    test_known_size: int | Literal["all"] = "all",
    random_state: int = 42,
    silent: bool = False,
    fixed_class_names: list[str] | None = None,
    cesnet_dataset: str = "quic22",
    min_train_samples_per_app: int | None = None,
) -> DataBundle:
    """Instantiate and initialize ``CESNET_QUIC22`` via ``cesnet-datazoo``.

    Warning: Constructing ``CESNET_QUIC22`` will download the dataset into
    ``data_root/<size>`` if it is not already present locally.

    Parameters
    ----------
    data_root:
        Directory where CESNET-QUIC22 HDF5 files and servicemap are stored.
    size:
        Dataset size subset (default ``"XS"``; options: ``"XS"``, ``"S"``,
        ``"M"``, ``"L"``, ``"ORIG"``).
    train_period_name:
        Predefined period from :data:`CESNET_QUIC22_TIME_PERIODS` (default
        ``"W-2022-44"``).
    test_period_name:
        Predefined period from :data:`CESNET_QUIC22_TIME_PERIODS` (default
        ``"W-2022-45"``).
    val_period_name:
        Optional separate validation period name. If empty (default), uses
        ``ValidationApproach.SPLIT_FROM_TRAIN`` with ``train_val_split_fraction``.
    use_packet_histograms:
        Whether to include the 32 packet histogram features (``F=43`` vs ``F=11``).
    use_cesnet_scalers:
        If ``True``, attaches ``cesnet_models.transforms`` scalers
        (``ClipAndScalePPI``, ``ClipAndScaleFlowstats``, and optionally
        ``NormalizeHistograms``) to ``DatasetConfig`` and sets
        ``ppi_prescaled=True`` / ``flowstats_prescaled=True`` on the returned
        :class:`DataBundle` so models do not double-scale.
    fixed_class_names:
        If given, use exactly these applications as the known classes
        (``AppSelection.FIXED``) instead of letting the training period decide.
        Needed to compare runs across subset sizes, where the per-class minimum
        sample filter would otherwise select different class sets. Raises if the
        initialized dataset ends up with a different class list.
    cesnet_dataset:
        Which cesnet-datazoo dataset to load: ``"quic22"`` (default) or ``"quicext25"``.
    min_train_samples_per_app:
        cesnet-datazoo drops the training and validation flows of every class with fewer
        than this many training flows (its default is 100), even when the class list is
        fixed. ``None`` keeps that default; pass ``1`` to keep every class trainable.
    """
    from cesnet_datazoo.config import AppSelection, DatasetConfig, ValidationApproach

    dataset = _dataset_class(cesnet_dataset)(data_root=data_root, size=size, silent=silent)

    ppi_transform = None
    flowstats_transform = None
    flowstats_phist_transform = None
    if use_cesnet_scalers:
        from cesnet_models.transforms import (
            ClipAndScaleFlowstats,
            ClipAndScalePPI,
            NormalizeHistograms,
        )

        ppi_transform = ClipAndScalePPI()
        flowstats_transform = ClipAndScaleFlowstats()
        if use_packet_histograms:
            flowstats_phist_transform = NormalizeHistograms()

    if val_period_name:
        val_approach = ValidationApproach.VALIDATION_DATES
    else:
        val_approach = ValidationApproach.SPLIT_FROM_TRAIN

    apps_kwargs: dict[str, Any] = {}
    if fixed_class_names:
        apps_kwargs["apps_selection"] = AppSelection.FIXED
        apps_kwargs["apps_selection_fixed_known"] = list(fixed_class_names)
    if min_train_samples_per_app is not None:
        apps_kwargs["min_train_samples_per_app"] = int(min_train_samples_per_app)

    config = DatasetConfig(
        **apps_kwargs,
        dataset=dataset,
        train_period_name=train_period_name,
        test_period_name=test_period_name,
        val_approach=val_approach,
        val_period_name=val_period_name,
        train_val_split_fraction=train_val_split_fraction,
        batch_size=batch_size,
        test_batch_size=test_batch_size,
        train_workers=train_workers,
        val_workers=val_workers,
        test_workers=test_workers,
        train_size=train_size,
        val_known_size=val_known_size,
        test_known_size=test_known_size,
        random_state=random_state,
        return_tensors=True,
        use_packet_histograms=use_packet_histograms,
        use_tcp_features=False,
        use_push_flags=False,
        ppi_transform=ppi_transform,
        flowstats_transform=flowstats_transform,
        flowstats_phist_transform=flowstats_phist_transform,
    )
    dataset.set_dataset_config_and_initialize(config)

    if fixed_class_names:
        known_apps = list(dataset.get_known_apps())
        if known_apps != list(fixed_class_names):
            missing = sorted(set(fixed_class_names) - set(known_apps))
            extra = sorted(set(known_apps) - set(fixed_class_names))
            raise ValueError(
                f"Fixed class list not honored for size={size!r} period={train_period_name!r}: "
                f"expected {len(fixed_class_names)} classes, got {len(known_apps)} "
                f"(missing={missing}, extra={extra})."
            )

    train_loader = dataset.get_train_dataloader()
    val_loader = dataset.get_val_dataloader()
    test_loader = dataset.get_test_dataloader()

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_classes=dataset.get_num_classes(),
        num_flow_stats=config.get_flowstats_features_len(),
        ppi_prescaled=use_cesnet_scalers,
        flowstats_prescaled=use_cesnet_scalers,
        class_names=dataset.get_known_apps(),
    )


def load_cesnet_quic22_test_period(
    data_root: str,
    test_period_name: str,
    size: str = "XS",
    test_batch_size: int = 2048,
    test_workers: int = 1,
    test_known_size: int | Literal["all"] = "all",
    use_packet_histograms: bool = False,
    use_cesnet_scalers: bool = False,
    class_names: list[str] | None = None,
    train_period_name: str = CESNET_QUIC22_DEFAULT_TRAIN_PERIOD,
    random_state: int = 42,
    silent: bool = False,
    cesnet_dataset: str = "quic22",
) -> tuple[Any, list[str], int]:
    """Initialize a test-only CESNET-QUIC22 DataLoader for a single evaluation period.

    Uses ``need_train_set=False`` and ``AppSelection.FIXED`` whenever possible so
    the training split is not built and the exact class index mapping from
    training (``class_names``) is preserved. If ``use_cesnet_scalers=True``
    (whose transforms require fitting on training data) or ``class_names`` is
    omitted, ``train_period_name`` is passed to ``DatasetConfig`` for scaler
    fitting / class discovery without iterating the training DataLoader.

    Returns ``(test_loader, known_apps, num_flow_stats)``.
    """
    from cesnet_datazoo.config import AppSelection, DatasetConfig

    dataset = _dataset_class(cesnet_dataset)(data_root=data_root, size=size, silent=silent)

    ppi_transform = None
    flowstats_transform = None
    flowstats_phist_transform = None
    if use_cesnet_scalers:
        from cesnet_models.transforms import (
            ClipAndScaleFlowstats,
            ClipAndScalePPI,
            NormalizeHistograms,
        )

        ppi_transform = ClipAndScalePPI()
        flowstats_transform = ClipAndScaleFlowstats()
        if use_packet_histograms:
            flowstats_phist_transform = NormalizeHistograms()

    need_train_set = bool(use_cesnet_scalers or not class_names)
    config_kwargs: dict[str, Any] = {
        "dataset": dataset,
        "need_train_set": need_train_set,
        "need_val_set": False,
        "need_test_set": True,
        "test_period_name": test_period_name,
        "test_batch_size": test_batch_size,
        "test_workers": test_workers,
        "test_known_size": test_known_size,
        "random_state": random_state,
        "return_tensors": True,
        "use_packet_histograms": use_packet_histograms,
        "use_tcp_features": False,
        "use_push_flags": False,
        "ppi_transform": ppi_transform,
        "flowstats_transform": flowstats_transform,
        "flowstats_phist_transform": flowstats_phist_transform,
    }
    if need_train_set:
        config_kwargs["train_period_name"] = train_period_name
    if class_names:
        config_kwargs["apps_selection"] = AppSelection.FIXED
        config_kwargs["apps_selection_fixed_known"] = list(class_names)

    config = DatasetConfig(**config_kwargs)
    dataset.set_dataset_config_and_initialize(config)

    known_apps = list(dataset.get_known_apps())
    if class_names is not None and known_apps != list(class_names):
        raise ValueError(
            f"Class index mapping mismatch for period {test_period_name!r}: "
            f"expected {len(class_names)} classes matching checkpoint, got {len(known_apps)}."
        )

    return dataset.get_test_dataloader(), known_apps, config.get_flowstats_features_len()
