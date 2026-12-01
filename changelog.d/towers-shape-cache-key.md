### Changed

- Key the TOWERS setup-trial `.shape` cache on device model name, SM count, driver version, pair specialization fingerprint (grid, cell capacity, height), cutoff, and feasible candidates instead of per-card UUID and exact box/tilt bits, and record `cache_source` (`device_name`, `device_uuid_hex`, `driver_version`, `box_nm`, `tilt_nm`, `same_device`, `same_box`) on `"grid cache"` hits (D[towers-shape-cache-key], #1098).
