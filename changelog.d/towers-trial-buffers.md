### Fixed

- Allocate the full 432-byte triclinic geometry buffer in the TOWERS setup
  trial to prevent out-of-bounds device writes (#1059).
- Size and clear the setup trial's virial accumulator using D457's shared
  limb count. Use the shared layout for the exclusion index, whose existing
  two-word fill matches dispatch after D457 restored two columns (#1059).
