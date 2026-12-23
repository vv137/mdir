### Performance

- On an RTX 4090, PME grids in f32 of 300,000 points or more spread through tiles (500,000 before; every other device keeps 500,000). TYK2's grid of 343,000 points spreads in 22.1 to 22.4 µs a step instead of 24.5 to 24.7; JAC and DHFR keep the bricks. The tuning policies now take the model of the device (`device-class`) as well as its architecture (D[pme-tile-points-rtx4090], #1164).
