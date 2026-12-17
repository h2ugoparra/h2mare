"""
PipelineManager class to orchestrate the download and processing of datasets based on the provided configuration and registry
"""

from pathlib import Path
from typing import List, Optional, Type, Union

import pandas as pd
from loguru import logger

from h2mare import SYSTEM_VAR_KEYS, AppConfig, get_settings
from h2mare.format_converters.netcdf2zarr import Netcdf2Zarr
from h2mare.utils.files_io import prune_empty_dirs
from h2mare.utils.paths import store_root_for


class PipelineManager:
    """
    Orchestrates Download → Convert → Compile → Parquet for a set of variables.

    One instance runs the whole pipeline. Per-variable behaviour is not branched
    on here — it is selected through the registries (``DOWNLOADER_REGISTRY`` by
    source, ``processing.registry`` and ``compiler_registry`` by var_key), so
    adding a variable means registering it, not editing this class.

    Failures are contained per variable: a download or convert that raises is
    logged with its traceback, marks the run failed, and the next variable
    proceeds. :meth:`run` returns False if anything failed, which the CLI turns
    into a non-zero exit.

    The compile and parquet steps run once at the end, over all variables, and
    are skipped when the corresponding ``no_*`` flag is set or under ``dry_run``.
    """

    def __init__(
        self,
        app_config: AppConfig,
        registry: dict[str, Type],
        store_root: Union[str, Path],
        dry_run: bool = False,
        start_date: Union[pd.Timestamp, None] = None,
        end_date: Union[pd.Timestamp, None] = None,
        no_convert: bool = False,
        no_compile: bool = False,
        no_parquet: bool = False,
        h2ds_zarr_backup: bool = False,
        h2ds_parquet_backup: bool = False,
        zarr_backup_dir: Optional[Path] = None,
        parquet_backup_dir: Optional[Path] = None,
    ):

        self.app_config = app_config
        self.registry = registry
        self.store_root = Path(store_root)
        self.dry_run = dry_run
        self.start_date = start_date
        self.end_date = end_date
        self.no_convert = no_convert
        self.no_compile = no_compile
        self.no_parquet = no_parquet
        self.h2ds_zarr_backup = h2ds_zarr_backup
        self.h2ds_parquet_backup = h2ds_parquet_backup
        self.zarr_backup_dir = zarr_backup_dir
        self.parquet_backup_dir = parquet_backup_dir

    def _store_dir(self, var_config) -> Path:
        """
        This variable's own directory under the root that applies to it.

        ``store_root`` is a *root* holding one folder per variable, the shape
        ``STORE_ROOT`` has in ``.env``. The ``store_root`` argument taken by
        downloaders and converters means the opposite — one store's exact
        directory — so the two are not interchangeable, and handing the root
        straight to a downloader pointed every variable at the same place.

        The manager's own root is the *default*, not the answer: a variable may
        name its own root in config.yaml. Variables that name none resolve to
        ``self.store_root`` exactly as before.
        """
        return store_root_for(var_config, self.store_root) / var_config.local_folder

    def run(self, variables: Optional[List[str]] = None) -> bool:
        """Run the full pipeline. Returns True if all steps succeeded, False if any failed."""
        if variables is None:
            variables = list(self.app_config.variables.keys())

        # Pre-flight: fail fast if any variable's source has no registered downloader
        unregistered = {
            var_key: cfg.source
            for var_key in variables
            if var_key not in SYSTEM_VAR_KEYS
            and (cfg := self.app_config.variables.get(var_key)) is not None
            and cfg.source not in self.registry
        }
        if unregistered:
            for var_key, source in unregistered.items():
                logger.error(
                    f"No downloader registered for source '{source}' (variable {var_key.upper()}). "
                    f"Registered sources: {sorted(self.registry)}."
                )
            return False

        if missing := self._missing_store_roots(variables):
            for root, var_keys in missing.items():
                logger.error(
                    f"Store root {root} does not exist (needed by: "
                    f"{', '.join(v.upper() for v in var_keys)}). Is the drive connected? Create the "
                    f"directory first if this is a new store."
                )
            return False

        # What failed, upper-case, for the closing line: a run that fails
        # several variables should say which without a scroll back.
        _failed: list[str] = []

        for var_key in variables:
            if var_key in SYSTEM_VAR_KEYS:
                continue

            var_config = self.app_config.variables.get(var_key)
            if not var_config:
                logger.warning(
                    f"Variable {var_key.upper()} not found in config. Skipping."
                )
                _failed.append(var_key.upper())
                continue

            DownloaderClass = self.registry.get(var_config.source)
            if DownloaderClass is None:
                logger.warning(
                    f"No downloader registered for source '{var_config.source}' "
                    f"(variable {var_key.upper()}). Skipping."
                )
                _failed.append(var_key.upper())
                continue

            # Everything this variable logs — download and convert, including
            # inside the storage layer — carries var=<var_key> in the log file.
            with logger.contextualize(var=var_key):
                downloader = DownloaderClass(
                    var_key=var_key,
                    app_config=self.app_config,
                    store_root=self._store_dir(var_config),
                )

                try:
                    downloaded = downloader.run(
                        dry_run=self.dry_run,
                        start_date=self.start_date,
                        end_date=self.end_date,
                    )
                except Exception as e:
                    logger.opt(exception=True).error(f"Download failed: {e}")
                    _failed.append(var_key.upper())
                    continue
                finally:
                    # One downloader per variable, so its connection dies with
                    # the iteration. Must be a finally: every branch below can
                    # `continue`. No-op for the HTTP sources.
                    downloader.close()

                if self.no_convert or self.dry_run or not downloaded:
                    continue

                try:
                    Netcdf2Zarr(
                        var_key,
                        app_config=self.app_config,
                        store_root=self._store_dir(var_config),
                    ).run()
                except Exception as e:
                    logger.opt(exception=True).error(f"Conversion failed: {e}")
                    _failed.append(var_key.upper())

        if not self.no_compile and not self.no_convert and not self.dry_run:
            from h2mare.processing.compiler import Compiler

            try:
                with logger.contextualize(var="h2ds"):
                    Compiler(remote_store_root=self.store_root).run(
                        start_date=self.start_date,
                        end_date=self.end_date,
                        var_keys=variables,
                        zarr_backup=self.h2ds_zarr_backup,
                        zarr_backup_dir=self.zarr_backup_dir,
                    )
            except Exception as e:
                logger.opt(exception=True).error(f"Compile step failed: {e}")
                _failed.append("compile")

        _skip_parquet = (
            self.no_parquet or self.no_compile or self.no_convert or self.dry_run
        )
        if not _skip_parquet:
            from h2mare.format_converters.zarr2parquet import Zarr2Parquet

            try:
                with logger.contextualize(var="h2ds"):
                    converter = Zarr2Parquet(
                        var_key="h2ds",
                        parquet_root=get_settings().PARQUET_DIR,
                        store_root=self._store_dir(self.app_config.variables["h2ds"]),
                    )
                    converter.run(
                        start_date=self.start_date,
                        end_date=self.end_date,
                    )
                    if self.h2ds_parquet_backup:
                        converter.sync_data(remote_root=self.parquet_backup_dir)
            except Exception as e:
                logger.opt(exception=True).error(f"Parquet conversion step failed: {e}")
                _failed.append("parquet")

        self._cleanup_empty_download_dirs()

        if _failed:
            logger.warning(
                f"Pipeline finished with errors ({', '.join(_failed)}) — "
                "see messages above."
            )
        elif self.dry_run:
            logger.success("Dry run complete — no data written.")
        else:
            logger.success("Pipeline completed successfully.")
        return not _failed

    def _missing_store_roots(self, variables: List[str]) -> dict[Path, List[str]]:
        """
        Store roots this run would write under that do not exist, with the
        var_keys needing each.

        Checked up front because downloads land on the local downloads dir and
        succeed regardless: with the store drive unplugged, a run spent hours
        downloading before every convert failed at its first mkdir, and the
        compile step, seeing no stores, reported nothing to compile.

        The root, not the variable's own folder, must exist: a new variable's
        folder is created on its first write, but a missing root means the
        storage is absent. ``h2ds`` is included when compile or parquet runs.
        """
        compiles = not (self.no_compile or self.no_convert or self.dry_run)
        needed = [k for k in variables if k not in SYSTEM_VAR_KEYS]
        if compiles:
            needed.append("h2ds")

        missing: dict[Path, List[str]] = {}
        for var_key in needed:
            var_config = self.app_config.variables.get(var_key)
            if var_config is None:
                continue  # reported (and skipped) by the main loop
            root = store_root_for(var_config, self.store_root)
            if not root.exists():
                missing.setdefault(root, []).append(var_key)
        return missing

    def _cleanup_empty_download_dirs(self) -> None:
        """
        Prune empty directories left under the downloads root after a run.

        A bottom-up prune handles what a per-variable rmdir cannot: nested
        empty subfolders (eddies' rep/nrt staging dirs) and multi-level
        local_folder paths (e.g. CMEMS_2nd_productivity/mnkc) whose parent
        survives when only the leaf is removed.
        """
        downloads_root = get_settings().DOWNLOADS_DIR
        removed = prune_empty_dirs(downloads_root)
        if removed:
            logger.debug(
                f"Removed {removed} empty download director{'y' if removed == 1 else 'ies'} "
                f"under {downloads_root}"
            )
