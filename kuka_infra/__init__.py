"""kuka_infra: the real-robot stack of the KUKA LBR iiwa 7 R800 + Robotiq 2F-85 cell (D405 wrist, D455 environment).

  fri             the FRI client: joint-impedance controller (fri_imp), workspace guard, joint moves, teaching,
                  monitoring, UDP target / state protocols
  model           rigid-body dynamics of the arm and the tool payload model
  gripper         Robotiq 2F-85 over Modbus RTU / RS-485
  cameras         RealSense capture with locked exposure and white balance, rectification to the calibrated pinhole
  calibration     ChArUco hand-eye calibration, tool geometry for the guard
  identification  payload, rigid-body dynamics, friction, delays and rotor inertia of the real arm
  deploy          policy deployment: robot client, services, episode loop, recorder, placement view
  testing         fake pyfri, mock robot plants, fake fri_imp and fake policy server (no hardware)
  paths           shipped data records (kuka_infra/data) and output locations
"""
