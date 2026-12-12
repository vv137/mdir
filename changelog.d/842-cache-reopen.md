### Fixed

- **Reopen compile cache descriptors after external directory removal** (#842). `CacheDirectory` now detects unlinked root and subdirectory descriptors (`fstat` `st_nlink == 0`) and retries a store once on `ENOENT` after dropping and reopening descriptors (reapplying ownership, mode, and non-symlink checks for the default cache directory), and warns once if storing still fails.
