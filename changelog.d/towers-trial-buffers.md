### Fixed

- Allocate the full 432-byte triclinic geometry buffer in the TOWERS setup
  trial to prevent out-of-bounds device writes (#1059).
