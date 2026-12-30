Fix the center of mass of MJCF bodies that have neither `<inertial>` nor geom mass and get their mass from the compiler `boundmass`. They now use the authored body position as MuJoCo does.
