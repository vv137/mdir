### Changed

- The TOWERS force loop on the GPU converts a central pair force with one
  selected and scaled radial factor and screens the three scaled components
  with one sum of squares; the endpoint comparisons run only when that screen
  fails. Force words and failure votes are unchanged (D[towers-pair-tail],
  #954).
